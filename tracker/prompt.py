"""
Prompt templates and JSON schemas for the clean two-pass criterion tracker.

Three passes:
  1. CRITERION PASS  — which reference dimension explains this drag?
  2. VERIFIER PASS   — (conditional) is the old-group evidence reliable?
  3. VALUE PASS      — map anchor / groups to closed-set values.
"""

from __future__ import annotations


# ═══════════════════════════════════════════════════════════════════════════════
# Prompt templates
# ═══════════════════════════════════════════════════════════════════════════════

def fmt_task_session_prior(ref_name: str, n_llm: int) -> str:
    """Placed before REFERENCE DIMENSIONS when the run uses a task prior (first N drags)."""
    return (
        f"== PARTICIPANT INSTRUCTIONS (this study session) ==\n"
        f"The user was told to sort images by: **{ref_name}** (see reference dimensions below).\n"
        f"For the first {n_llm} tracker drags in this run: if several reference dimensions could plausibly "
        f"explain the drag, prefer **{ref_name}** unless the evidence clearly supports a different dimension.\n\n"
    )


CRITERION_PROMPT = """\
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
Anchor:
  {anchor_desc}

Placed near (new group):
{new_group_desc}

Away from (old group):
{old_group_desc}

== TASK ==
Which reference dimension best explains why the anchor was moved to the new group?
A criterion is strong only if it explains: (1) why anchor fits the NEW group, AND (2) why it does not fit the OLD.

Look beyond surface-level description similarity. Consider:
- Biological or ecological category
- Perceptual grouping
- Semantic role or behavior
The user may be grouping by a criterion not explicitly mentioned in any single description.

Step 1. If an active criterion exists: does this drag support / conflict / unclear?
Step 2. Name the best-fitting criterion.
        - Prefer a reference dimension name if it fits well.
        - If evidence clearly points to something not in the list, name it directly.

Rules:
- sparse_placement → prefer "unclear" unless evidence is unambiguous.
- One conflict step is not enough to switch. Flag it in top_criteria.
- If check=conflict and selected differs from active, include active in top_criteria.
"""

VERIFIER_PROMPT = """\
A criterion pass concluded:
  selected: {selected}  (confidence {conf:.2f})
  active criterion check: {check}
  top alternatives: {alternatives}

{reference_section}Old group (the images the anchor was moved AWAY from):
{old_group_desc}

The old position may be an arbitrary initial placement — not necessarily the semantic opposite.

Step 1: If the selected criterion matches a reference dimension, first classify each
        old-group image into the reference categories ({allowed_values}).
        Evaluate consistency at the CATEGORY level, not raw description wording.
        e.g. "relaxed" and "focused" are different words but may both map to the same
        reference category — that counts as consistent.

Step 2: Is the old-group evidence reliable for this criterion decision?
- If old group maps to a SINGLE reference category (or consistently differs from the new group) → reliable.
- If old group genuinely spans MULTIPLE reference categories that don't form a coherent contrast to the new group → unreliable.
- If the criterion pass relied primarily on old-group departure → consider downgrade.
- If new-group evidence alone is strong → keep the decision as-is.

Respond with one of: keep | downgrade_to_unclear | revise
"""

VALUE_PROMPT = """\
Criterion: {criterion}
Allowed values: {allowed_values}

== DRAG ACTION ==
Anchor:
  {anchor_desc}

Placed near (new group):
{new_group_desc}

Away from (old group):
{old_group_desc}

Map anchor, new group, and old group to the allowed values.
Each value must be one of the allowed labels; if visually ambiguous, pick the closest match.
"""


# ═══════════════════════════════════════════════════════════════════════════════
# JSON schemas (for Gemini structured output)
# ═══════════════════════════════════════════════════════════════════════════════

_ACTIVE_CHECKS  = ["support", "conflict", "unclear"]
_CRITERION_ACTS = ["keep_active", "stage_challenger", "switch_to_challenger"]
_CONSISTENCY    = ["consistent", "mixed", "single"]
_VERIFIER_DECS  = ["keep", "downgrade_to_unclear", "revise"]


def build_criterion_schema(dim_names: list[str]) -> dict:
    # selected_criterion and top_criteria names are free strings (open-ended).
    # Downstream code fuzzy-matches to reference dims for layout propagation.
    # The dim_names parameter is kept for verifier/value schema builders.
    return {
        "type": "object",
        "properties": {
            "active_criterion_check": {"type": "string", "enum": _ACTIVE_CHECKS},
            "criterion_action":       {"type": "string", "enum": _CRITERION_ACTS},
            "selected_criterion":     {"type": "string"},   # open-ended
            "selected_reason":        {"type": "string"},   # brief justification
            "selected_confidence":    {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "top_criteria": {
                "type": "array",
                "maxItems": 3,
                "items": {
                    "type": "object",
                    "properties": {
                        "name":       {"type": "string"},   # open-ended
                        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        "why":        {"type": "string"},
                    },
                    "required": ["name", "confidence", "why"],
                },
            },
            "new_evidence_strength": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "old_evidence_strength": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        },
        "required": [
            "active_criterion_check", "criterion_action",
            "selected_criterion", "selected_reason", "selected_confidence",
            "top_criteria", "new_evidence_strength", "old_evidence_strength",
        ],
    }


def build_value_schema(allowed_values: list[str]) -> dict:
    val_enum = {"type": "string", "enum": allowed_values}
    group_obj = {
        "type": "object",
        "properties": {
            "dominant_value": val_enum,
            "consistency":    {"type": "string", "enum": _CONSISTENCY},
        },
        "required": ["dominant_value", "consistency"],
    }
    return {
        "type": "object",
        "properties": {
            "anchor_value":  val_enum,
            "new_group":     group_obj,
            "old_group":     group_obj,
        },
        "required": ["anchor_value", "new_group", "old_group"],
    }


def build_verifier_schema(dim_names: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "old_evidence_reliable": {"type": "boolean"},
            "decision":              {"type": "string", "enum": _VERIFIER_DECS},
            "revised_criterion":     {"type": "string", "enum": dim_names},
            "revised_confidence":    {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "reason":                {"type": "string"},
        },
        "required": ["old_evidence_reliable", "decision", "reason"],
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Formatting helpers
# ═══════════════════════════════════════════════════════════════════════════════

def fmt_group_str(descs: list[str]) -> str:
    """Format a list of short description strings as a numbered group block."""
    if not descs:
        return "  (none)"
    return "\n".join(f"  [{i+1}] {d}" for i, d in enumerate(descs))


def fmt_reference(dims: list[dict]) -> str:
    lines = []
    for d in dims:
        vals = ", ".join(d["values"])
        lines.append(f'  {d["name"]}: [{vals}]')
    return "\n".join(lines)


def fmt_desc(desc: dict) -> str:
    """Format a criterion-aware description dict as a compact one-liner."""
    if not desc:
        return "(no description)"
    parts = [f"{k}: {v}" for k, v in desc.items() if v]
    return " | ".join(parts)


def fmt_group(descs: list[dict]) -> str:
    if not descs:
        return "  (none)"
    return "\n".join(f"  [{i+1}] {fmt_desc(d)}" for i, d in enumerate(descs))


def fmt_geometry(geo: dict) -> tuple[str, str, str, float]:
    """Return (mode, joins_new, escapes_old, new_vs_global)."""
    mode = geo.get("interaction_mode", "sparse_placement")
    joins = "yes" if geo.get("joins_new_cluster", False) else "no"
    escapes = "yes" if geo.get("escapes_old_cluster", False) else "no"
    nvg = float(geo.get("new_vs_global_ratio", 1.0))
    return mode, joins, escapes, nvg
