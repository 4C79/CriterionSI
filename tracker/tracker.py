"""
Clean CriterionTracker — two-pass inference with conditional verifier.

Pipeline per drag step (step > 1):
  1. Describe anchor + neighbors via criterion-aware Gemini Vision call (cached)
  2. CRITERION PASS  → which dimension explains the drag?
  3. VERIFIER PASS   → (if low confidence) is old-group evidence reliable?
  4. VALUE PASS      → map anchor / groups to closed-set values
  5. Update CriterionState
"""

from __future__ import annotations
import copy
import json
import time
from pathlib import Path

from google import genai
from google.genai import types

from .state  import CriterionState
from .prompt import (
    CRITERION_PROMPT, VERIFIER_PROMPT, VALUE_PROMPT,
    build_criterion_schema, build_value_schema, build_verifier_schema,
    fmt_reference, fmt_group_str, fmt_geometry, fmt_task_session_prior,
)

# Verifier triggers when any of these conditions hold
_VERIFIER_CONF_THRESH  = 0.72
_VERIFIER_MARGIN_THRESH = 0.12


class CriterionTracker:
    def __init__(
        self,
        gemini_client,          # GeminiClient from criterion_tracker.gemini_client
        reference_dims: list[dict],
        call_delay: float = 1.5,
        task_prior_ref: str | None = None,       # e.g. "mood" when --attr mood
        task_prior_llm_steps: int = 0,           # e.g. 20 → drags with step 2..21 in process_drag
    ):
        self._gemini = gemini_client
        self._client = gemini_client._client
        self._model  = gemini_client._model_name
        self._delay  = call_delay

        self._dims    = reference_dims
        self._dim_names = [d["name"] for d in reference_dims]
        self._task_prior_ref = (task_prior_ref or "").strip() or None
        self._task_prior_llm_steps = int(task_prior_llm_steps)

        self.state = CriterionState(reference_dims)
        self._desc_cache: dict[str, dict] = {}   # image_id → desc dict

        self._ref_block = fmt_reference(reference_dims)

        # Pre-build Gemini configs
        self._crit_cfg = types.GenerateContentConfig(
            temperature=0.1,
            response_mime_type="application/json",
            response_schema=build_criterion_schema(self._dim_names),
        )
        self._verif_cfg = types.GenerateContentConfig(
            temperature=0.1,
            response_mime_type="application/json",
            response_schema=build_verifier_schema(self._dim_names),
        )
        # Value schema is per-criterion; built on demand

    def _get_task_session_prior(self, step: int) -> str:
        if not self._task_prior_ref or not self._task_prior_llm_steps:
            return ""
        if self._task_prior_ref not in self._dim_names:
            return ""
        # process_drag: step 1 = no LLM; first criterion pass is step 2. Cover N LLM steps: 2 .. 1+N
        if step <= 1 or step > 1 + self._task_prior_llm_steps:
            return ""
        return fmt_task_session_prior(
            self._task_prior_ref, self._task_prior_llm_steps
        )

    def reset(self) -> None:
        self.state.reset()
        self._desc_cache = {}

    # ── Main entry point ──────────────────────────────────────────────────────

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

        # 1. Descriptions (cached, short strings)
        anchor_desc = self._describe(anchor_id, anchor_image_path)
        old_descs   = [self._describe(nid, image_paths[nid]) for nid in old_neighbor_ids]
        new_descs   = [self._describe(nid, image_paths[nid]) for nid in new_neighbor_ids]

        # 2. Build shared context
        mode, joins_new, escapes_old, new_vs_global = fmt_geometry(geometry_summary)
        if self._ref_block:
            reference_section = f"== REFERENCE DIMENSIONS ==\n{self._ref_block}\n"
        else:
            reference_section = (
                "== NOTE ==\n"
                "No fixed set of criteria is provided. "
                "Infer the organizing criterion freely from the drag evidence. "
                "Name it precisely (2-5 words). Use the same name consistently across steps.\n"
            )
        _prior = self._get_task_session_prior(step)
        if _prior:
            reference_section = _prior + reference_section
        ctx = dict(
            reference_section = reference_section,
            state_block     = self.state.format_state(),
            history_block   = self.state.format_history(limit=3),
            mode            = mode,
            joins_new       = joins_new,
            escapes_old     = escapes_old,
            new_vs_global   = new_vs_global,
            anchor_desc     = anchor_desc,
            new_group_desc  = fmt_group_str(new_descs),
            old_group_desc  = fmt_group_str(old_descs),
        )

        # 3. Criterion pass
        crit_prompt  = CRITERION_PROMPT.format(**ctx)
        crit_raw, crit_out = self._call(crit_prompt, self._crit_cfg, self._crit_fallback())

        # 4. Verifier pass (conditional)
        verif_raw = verif_out = None
        if self._needs_verifier(crit_out):
            # resolve selected criterion to reference dim for verifier context
            _sel = crit_out.get("selected_criterion", "—")
            _ref_dim = self._resolve_to_ref_dim(_sel)
            _allowed = self._dim_values(_ref_dim) if _ref_dim else []
            verif_prompt = VERIFIER_PROMPT.format(
                selected     = _sel,
                conf         = float(crit_out.get("selected_confidence", 0.0)),
                check        = crit_out.get("active_criterion_check", "unclear"),
                alternatives = ", ".join(
                    f"{t['name']} ({t['confidence']:.2f})"
                    for t in crit_out.get("top_criteria", [])[:2]
                ),
                reference_section = (
                    f"Reference categories for '{_ref_dim}': [{', '.join(_allowed)}]\n\n"
                    if _allowed else ""
                ),
                allowed_values = ", ".join(_allowed) if _allowed else "N/A",
                old_group_desc = ctx["old_group_desc"],
            )
            verif_raw, verif_out = self._call(verif_prompt, self._verif_cfg, self._verif_fallback())
            crit_out = self._apply_verifier(crit_out, verif_out)

        # 5. Value pass — fuzzy-match selected criterion to a reference dim
        selected     = crit_out.get("selected_criterion") or (self._dim_names[0] if self._dim_names else "unknown")
        resolved_dim = self._resolve_to_ref_dim(selected)   # may be None for novel criteria
        allowed      = self._dim_values(resolved_dim) if resolved_dim else []

        if allowed:
            val_cfg = types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
                response_schema=build_value_schema(allowed),
            )
            val_prompt = VALUE_PROMPT.format(
                criterion      = selected,
                allowed_values = ", ".join(allowed),
                anchor_desc    = ctx["anchor_desc"],
                new_group_desc = ctx["new_group_desc"],
                old_group_desc = ctx["old_group_desc"],
            )
            val_raw, val_out = self._call(val_prompt, val_cfg, self._val_fallback([]))
        else:
            # Novel criterion: skip value pass, record as unknown
            val_prompt = "(skipped — novel criterion not in reference dims)"
            val_raw    = "{}"
            val_out    = self._val_fallback([])

        # 6. Merge and update state
        # Use resolved_dim as the canonical name for state tracking so that
        # near-matches (e.g. "Activity Intensity" → "activity_intensity") still
        # initialise the active criterion correctly.
        merged = self._merge(crit_out, val_out)
        state_name = resolved_dim if resolved_dim else merged["selected_criterion"]
        state_rec = self.state.update(
            step       = step,
            check      = merged["active_criterion_check"],
            selected   = state_name,
            confidence = float(merged["selected_confidence"]),
        )

        combined_prompt = "\n\n".join([
            "=== CRITERION PASS ===", crit_prompt,
            *(["=== VERIFIER PASS ===", verif_prompt] if verif_raw else []),
            "=== VALUE PASS ===", val_prompt,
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
            resolved_dim      = resolved_dim,   # matched reference dim (None if novel)
        )
        return result

    # ── Description ───────────────────────────────────────────────────────────

    def _describe(self, image_id: str, image_path: Path) -> str:
        """Return a short description string (cached)."""
        if image_id in self._desc_cache:
            return self._desc_cache[image_id]
        # Fallback: use GeminiClient.describe_image (returns old verbose dict)
        raw = self._gemini.describe_image(image_id, image_path)
        # Convert legacy dict to a compact string
        desc = self._legacy_desc_to_str(raw)
        self._desc_cache[image_id] = desc
        return desc

    def load_descriptions(self, descs: dict[str, str]) -> None:
        """Pre-load short descriptions (from ConciseDescriber)."""
        self._desc_cache.update(descs)

    # ── API helpers ───────────────────────────────────────────────────────────

    def _call(
        self,
        prompt,                 # str or list (multimodal: [text, img, text, ...])
        config,
        fallback: dict,
        max_retries: int = 8,
    ) -> tuple[str, dict]:
        # Extended retry/backoff for sustained 503 spikes. Waits grow
        # 30s, 60s, 90s, 120s, ... so one call can ride out a multi-minute outage.
        for attempt in range(max_retries):
            try:
                time.sleep(self._delay)
                resp = self._client.models.generate_content(
                    model=self._model, contents=prompt, config=config,
                )
                raw = resp.text or ""
                return raw, json.loads(raw)
            except Exception as exc:
                wait = 30 * (attempt + 1)
                print(
                    f"[tracker] API error ({exc.__class__.__name__}): {exc} "
                    f"— retry {attempt+1}/{max_retries} in {wait}s",
                    flush=True,
                )
                time.sleep(wait)
        return json.dumps(fallback), fallback

    def _needs_verifier(self, crit_out: dict) -> bool:
        conf   = float(crit_out.get("selected_confidence", 0.0))
        top    = crit_out.get("top_criteria", [])
        margin = (
            float(top[0]["confidence"]) - float(top[1]["confidence"])
            if len(top) >= 2 else float(top[0]["confidence"]) if top else 0.0
        )
        new_str = float(crit_out.get("new_evidence_strength", 0.0))
        old_str = float(crit_out.get("old_evidence_strength", 0.0))
        return (
            conf < _VERIFIER_CONF_THRESH
            or margin < _VERIFIER_MARGIN_THRESH
            or abs(new_str - old_str) < 0.15
        )

    def _apply_verifier(self, crit_out: dict, verif_out: dict) -> dict:
        out = copy.deepcopy(crit_out)
        decision = verif_out.get("decision", "keep")
        active_name = self.state.active["name"] if self.state.active else None

        if decision == "downgrade_to_unclear":
            out["active_criterion_check"] = "unclear"
            out["criterion_action"]       = "keep_active"

        elif decision == "revise":
            revised_crit = verif_out.get("revised_criterion", out.get("selected_criterion"))
            revised_conf = float(verif_out.get("revised_confidence", out.get("selected_confidence", 0.0)))
            # If verifier picks a different criterion, it's a conflict—not a support—for active
            if active_name and revised_crit and revised_crit != active_name:
                if out.get("active_criterion_check") == "support":
                    out["active_criterion_check"] = "conflict"
            out["selected_criterion"] = revised_crit
            out["selected_confidence"] = round(revised_conf, 3)

        return out

    # ── Schema fallbacks ──────────────────────────────────────────────────────

    def _crit_fallback(self) -> dict:
        active_name = (
            self.state.active["name"] if self.state.active
            else (self._dim_names[0] if self._dim_names else "unknown")
        )
        return {
            "active_criterion_check": "unclear",
            "criterion_action":       "keep_active",
            "selected_criterion":     active_name,
            "selected_confidence":    0.0,
            "top_criteria":           [],
            "new_evidence_strength":  0.0,
            "old_evidence_strength":  0.0,
        }

    def _verif_fallback(self) -> dict:
        return {
            "old_evidence_reliable": False,
            "decision":              "keep",
            "reason":                "API failed",
        }

    def _val_fallback(self, allowed: list[str]) -> dict:
        pick = allowed[0] if allowed else "unknown"
        group = {"dominant_value": pick, "consistency": "mixed"}
        return {
            "anchor_value": pick,
            "new_group":    group,
            "old_group":    group,
        }

    # ── Misc ──────────────────────────────────────────────────────────────────

    def _resolve_to_ref_dim(self, selected: str) -> str | None:
        """
        Fuzzy-match a free-text criterion to the closest reference dim name.
        Returns the matched dim name, or None if no good match.
        Used to bridge open-ended LLM output back to pre-classified labels.
        """
        sel = selected.lower().replace("_", " ").strip()
        for d in self._dims:
            ref = d["name"].lower().replace("_", " ")
            if ref == sel:
                return d["name"]
        # Word-overlap match (ignore stopwords)
        _stop = {"and", "or", "the", "a", "an", "of", "type", "mode", "style"}
        sel_words = set(sel.split()) - _stop
        best_match, best_overlap = None, 0
        for d in self._dims:
            ref_words = set(d["name"].lower().replace("_", " ").split()) - _stop
            overlap = len(sel_words & ref_words)
            if overlap > best_overlap:
                best_overlap = overlap
                best_match = d["name"]
        return best_match if best_overlap >= 1 else None

    def _dim_values(self, name: str) -> list[str]:
        for d in self._dims:
            if d["name"] == name:
                return list(d["values"])
        return []

    @staticmethod
    def _legacy_desc_to_str(raw: dict) -> str:
        """Convert old 5-field description dict to a compact string."""
        subject = raw.get("subject", "")
        traits  = raw.get("visual_traits", [])[:3]
        bg      = raw.get("background", "")
        parts   = [subject] + traits + ([bg] if bg else [])
        return ", ".join(p for p in parts if p)

    @staticmethod
    def _merge(crit: dict, val: dict) -> dict:
        return {
            "active_criterion_check": crit.get("active_criterion_check", "unclear"),
            "criterion_action":       crit.get("criterion_action", "keep_active"),
            "selected_criterion":     crit.get("selected_criterion", ""),
            "selected_confidence":    crit.get("selected_confidence", 0.0),
            "top_criteria":           crit.get("top_criteria", []),
            "new_evidence_strength":  crit.get("new_evidence_strength", 0.0),
            "old_evidence_strength":  crit.get("old_evidence_strength", 0.0),
            "anchor_value":           val.get("anchor_value", "unknown"),
            "new_group":              val.get("new_group", {}),
            "old_group":              val.get("old_group", {}),
        }
