"""Prompt templates for CriterionTracker."""

PERCEPTION_PROMPT = """Carefully observe this image and describe what you see.
Focus on properties that could distinguish this image from others in a collection.

Output ONLY valid JSON (no markdown, no code blocks, no extra text):
{
  "subject": "the main animal or object shown",
  "visual_traits": ["observable traits: color, texture, pattern, shape, posture, size"],
  "background": "brief background/environment description",
  "image_properties": ["color photo or grayscale", "lighting condition"],
  "notable_details": ["any other visually distinctive features worth noting"]
}"""


INFERENCE_TEMPLATE = """You are an image organization assistant. A user is sorting images on a 2D canvas by dragging them. Your task: infer what criterion guides their sorting.

=== Analysis Summary from Previous Steps ===
{previous_summary}

=== New Drag Action (Step {step}) ===
Anchor image (the image that was moved):
{anchor_description}

Images near the ORIGINAL position — anchor was moved AWAY from these (weaker signal; initial layout may be arbitrary):
{old_neighbor_descriptions}

Images near the NEW position — user actively PLACED anchor here (strong signal of intended similarity):
{new_neighbor_descriptions}

=== Task ===
Update the running analysis and infer the sorting criterion.
Output ONLY valid JSON (no markdown, no code blocks):
{{
  "updated_summary": {{
    "step": {step},
    "criterion_candidates": [
      {{
        "name": "criterion name (e.g. 'mouth state', 'image color mode')",
        "values": ["category_value_1", "category_value_2"],
        "supporting_evidence": "concise evidence (max 2 sentences)",
        "contradicting_evidence": "evidence against, or null if none",
        "confidence": 0.75
      }}
    ],
    "total_anchors_moved": {total_anchors_moved},
    "images_touched": {images_touched_json}
  }},
  "best_criterion": {{
    "name": "name of highest-confidence candidate",
    "values": ["value_1", "value_2"],
    "confidence": 0.75
  }},
  "needs_more_evidence": false,
  "reasoning": "one sentence explaining your inference logic"
}}

Important rules:
- Keep at most 3 candidates; remove any with confidence below 0.15
- New-position neighbors signal STRONGER intended similarity than departures from old position
- Focus on VISUALLY OBSERVABLE attributes (color, shape, texture, pose, body part state)
- Set needs_more_evidence=true if confidence < 0.5 or evidence is ambiguous
- Images in images_touched must be strings
- Keep EVERY evidence string under 15 words. Total JSON response must be under 400 tokens."""
