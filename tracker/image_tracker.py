"""
ImageCriterionTracker — multimodal variant that sends raw images to Gemini
instead of pre-computed text descriptions.

Inherits from CriterionTracker; only overrides prompt-building to interleave
PIL images into the content list.  All state management, verifier, value pass,
and schema logic are reused unchanged.
"""

from __future__ import annotations
import json
import time
from pathlib import Path

from PIL import Image
from google.genai import types

from .tracker import CriterionTracker
from .prompt import (
    VERIFIER_PROMPT, VALUE_PROMPT,
    fmt_reference, fmt_geometry,
)


# ── Image-mode prompt templates (split at image insertion points) ────────────

_CRITERION_HEADER = """\
You analyze image-sorting behavior to infer the organizing criterion.

{reference_section}
== TRACKER STATE ==
{state_block}

== RECENT EVIDENCE ==
{history_block}

== INTERACTION ==
mode: {mode}  |  anchor joins new cluster: {joins_new}  |  anchor leaves old cluster: {escapes_old}
new-group distance vs global mean: {new_vs_global:.2f}  (< 0.5 = tight cluster → strong signal)

== DRAG ACTION ==
Anchor image:"""

_CRITERION_FOOTER = """\

== TASK ==
What criterion explains why the anchor was moved to the new group and away from the old group?

Analyze at TWO levels:

1. **Pixel-level (surface)**: color palette, brightness, texture, composition,
   background type, spatial layout — anything directly visible in the pixels.

2. **Semantic-level (deeper)**: mood/atmosphere, activity type, social context,
   intent/purpose, narrative theme, lifestyle category — abstract meaning that
   requires interpretation beyond raw pixels.

For each level, note what the new group shares and how it differs from the old group.
Then decide which level (and which specific criterion) best explains the sorting.

== EXAMPLES ==

Example A (pixel-level criterion):
  Anchor + new group: all show green outdoor backgrounds with natural lighting.
  Old group: indoor scenes with warm artificial lighting.
  → Pixel-level analysis reveals consistent background type difference.
  → Best criterion: "indoor vs outdoor setting" (pixel-level).

Example B (semantic-level criterion):
  Anchor + new group: people smiling, playful poses, bright expressions.
  Old group: people in focused/serious postures, neutral expressions.
  → Pixel-level: no consistent color or composition pattern.
  → Semantic-level: clear emotional tone difference.
  → Best criterion: "mood" (semantic-level).

A criterion is strong only if it explains:
  (1) why anchor fits the NEW group, AND
  (2) why it does NOT fit the OLD group.

Step 1. If an active criterion exists: does this drag support / conflict / unclear?
Step 2. Name the best-fitting criterion.
        - **Prefer a reference dimension name exactly as listed above** if it fits well.
        - Only use a novel name if the evidence clearly points to something not in the list.

Rules:
- sparse_placement → prefer "unclear" unless evidence is unambiguous.
- One conflict step is not enough to switch. Flag it in top_criteria.
- If check=conflict and selected differs from active, include active in top_criteria.
"""

_VALUE_HEADER = """\
Criterion: {criterion}
Allowed values: {allowed_values}

== DRAG ACTION ==
Anchor image:"""

_VALUE_FOOTER = """\

For each image, determine which value of the criterion best applies.
Consider both pixel-level cues and semantic interpretation.
Map anchor, new group, and old group to the allowed values.
If ambiguous, pick the closest match.
"""


def _load_image(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def _build_group_content(label: str, ids: list[str], image_paths: dict[str, Path]) -> list:
    """Build multimodal content list for a group: text label + numbered images."""
    if not ids:
        return [f"\n{label}:\n  (none)"]
    parts: list = [f"\n{label}:"]
    for i, nid in enumerate(ids, 1):
        parts.append(f"\n  [{i}] ")
        parts.append(_load_image(image_paths[nid]))
    return parts


class ImageCriterionTracker(CriterionTracker):
    """
    Drop-in replacement for CriterionTracker that sends actual images
    instead of text descriptions to Gemini.

    Usage:
        tracker = ImageCriterionTracker(gemini, reference_dims)
        # No need to call load_descriptions(); images are loaded on the fly.
    """

    def process_drag(
        self,
        step: int,
        anchor_id: str,
        anchor_image_path: Path,
        old_neighbor_ids: list[str],
        new_neighbor_ids: list[str],
        image_paths: dict[str, Path],
        geometry_summary: dict,
    ) -> dict:
        result = {
            "step": step,
            "prompt_text": None,
            "api_raw_response": None,
            "llm_output": None,
            "best": self.state.get_best(),
            "converged": self.state.is_converged(),
            "criteria_snapshot": self.state.snapshot(),
        }

        if step == 1:
            return result

        # 1. Build shared text context (include reference dims to guide LLM names)
        mode, joins_new, escapes_old, new_vs_global = fmt_geometry(geometry_summary)
        ref_sec = (
            "== REFERENCE DIMENSIONS ==\n"
            + self._ref_block
            + "\n"
        ) if self._ref_block else ""
        _prior = self._get_task_session_prior(step)
        if _prior:
            ref_sec = _prior + ref_sec

        header_text = _CRITERION_HEADER.format(
            reference_section=ref_sec,
            state_block=self.state.format_state(),
            history_block=self.state.format_history(limit=3),
            mode=mode,
            joins_new=joins_new,
            escapes_old=escapes_old,
            new_vs_global=new_vs_global,
        )

        # 2. Build multimodal criterion prompt: [header, anchor_img, groups, footer]
        crit_content: list = [header_text]
        crit_content.append(_load_image(anchor_image_path))
        crit_content.extend(_build_group_content(
            "Placed near (new group)", new_neighbor_ids, image_paths))
        crit_content.extend(_build_group_content(
            "Away from (old group)", old_neighbor_ids, image_paths))
        crit_content.append(_CRITERION_FOOTER)

        # 3. Criterion pass
        crit_raw, crit_out = self._call(crit_content, self._crit_cfg, self._crit_fallback())

        # 4. Verifier pass (conditional) — text-only, same as base class
        verif_raw = verif_out = None
        if self._needs_verifier(crit_out):
            _sel = crit_out.get("selected_criterion", "—")
            _ref_dim = self._resolve_to_ref_dim(_sel)
            _allowed = self._dim_values(_ref_dim) if _ref_dim else []

            # Build multimodal verifier content with old group images
            _conf = float(crit_out.get('selected_confidence', 0.0))
            _check = crit_out.get('active_criterion_check', 'unclear')
            _alts = ', '.join(
                f"{t['name']} ({t['confidence']:.2f})"
                for t in crit_out.get('top_criteria', [])[:2]
            )
            verif_header = (
                f"A criterion pass concluded:\n"
                f"  selected: {_sel}  (confidence {_conf:.2f})\n"
                f"  active criterion check: {_check}\n"
                f"  top alternatives: {_alts}\n\n"
            )
            if _allowed:
                verif_header += f"Reference categories for '{_ref_dim}': [{', '.join(_allowed)}]\n\n"
            verif_header += "Old group (the images the anchor was moved AWAY from):"

            verif_content: list = [verif_header]
            for i, nid in enumerate(old_neighbor_ids, 1):
                verif_content.append(f"\n  [{i}] ")
                verif_content.append(_load_image(image_paths[nid]))

            verif_footer = (
                f"\n\nThe old position may be an arbitrary initial placement — not necessarily the semantic opposite.\n\n"
                f"Step 1: If the selected criterion matches a reference dimension, first classify each\n"
                f"        old-group image into the reference categories ({', '.join(_allowed) if _allowed else 'N/A'}).\n"
                f"        Evaluate consistency at the CATEGORY level, not raw description wording.\n\n"
                f"Step 2: Is the old-group evidence reliable for this criterion decision?\n"
                f"- If old group maps to a SINGLE reference category (or consistently differs from the new group) → reliable.\n"
                f"- If old group genuinely spans MULTIPLE reference categories that don't form a coherent contrast to the new group → unreliable.\n"
                f"- If the criterion pass relied primarily on old-group departure → consider downgrade.\n"
                f"- If new-group evidence alone is strong → keep the decision as-is.\n\n"
                f"Respond with one of: keep | downgrade_to_unclear | revise"
            )
            verif_content.append(verif_footer)

            verif_raw, verif_out = self._call(verif_content, self._verif_cfg, self._verif_fallback())
            crit_out = self._apply_verifier(crit_out, verif_out)

        # 5. Value pass
        selected     = crit_out.get("selected_criterion") or (self._dim_names[0] if self._dim_names else "unknown")
        resolved_dim = self._resolve_to_ref_dim(selected)
        allowed      = self._dim_values(resolved_dim) if resolved_dim else []

        if allowed:
            val_cfg = types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
                response_schema=self._build_value_schema_cached(allowed),
            )
            # Multimodal value prompt
            val_header = _VALUE_HEADER.format(
                criterion=selected,
                allowed_values=", ".join(allowed),
            )
            val_content: list = [val_header]
            val_content.append(_load_image(anchor_image_path))
            val_content.extend(_build_group_content(
                "Placed near (new group)", new_neighbor_ids, image_paths))
            val_content.extend(_build_group_content(
                "Away from (old group)", old_neighbor_ids, image_paths))
            val_content.append(_VALUE_FOOTER)

            val_raw, val_out = self._call(val_content, val_cfg, self._val_fallback([]))
            val_prompt_text = f"(image mode) criterion={selected} allowed={allowed}"
        else:
            val_prompt_text = "(skipped — novel criterion not in reference dims)"
            val_raw    = "{}"
            val_out    = self._val_fallback([])

        # 6. Merge and update state
        # Use resolved_dim as canonical name so near-matches initialise state correctly.
        merged = self._merge(crit_out, val_out)
        state_name = resolved_dim if resolved_dim else merged["selected_criterion"]
        state_rec = self.state.update(
            step       = step,
            check      = merged["active_criterion_check"],
            selected   = state_name,
            confidence = float(merged["selected_confidence"]),
        )

        crit_prompt_text = f"(image mode) {len(new_neighbor_ids)} new, {len(old_neighbor_ids)} old images"
        combined_prompt = "\n\n".join([
            "=== CRITERION PASS ===", crit_prompt_text,
            *(["=== VERIFIER PASS ===", "(image mode verifier)"] if verif_raw else []),
            "=== VALUE PASS ===", val_prompt_text,
        ])
        combined_raw = "\n\n".join([
            "=== CRITERION PASS ===", crit_raw,
            *(["=== VERIFIER PASS ===", verif_raw] if verif_raw else []),
            "=== VALUE PASS ===", val_raw,
        ])

        result.update(
            prompt_text       = combined_prompt,
            api_raw_response  = combined_raw,
            llm_output        = merged,
            best              = self.state.get_best(),
            converged         = self.state.is_converged(),
            criteria_snapshot = self.state.snapshot(),
            state_update      = state_rec,
            resolved_dim      = resolved_dim,
        )
        return result

    def _build_value_schema_cached(self, allowed: list[str]) -> dict:
        """Wrapper to import and call build_value_schema."""
        from .prompt import build_value_schema
        return build_value_schema(allowed)
