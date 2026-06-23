"""LLM-based image classifier using cached perceptions."""

from __future__ import annotations
import json
import time
from pathlib import Path

import numpy as np
from google.genai import types


# ── Structured output schema ─────────────────────────────────────────────────

CLASSIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "category": {
            "type": "string",
            "description": "The most likely category name",
        },
        "probabilities": {
            "type": "array",
            "items": {"type": "number"},
            "description": (
                "Probability for each category in the same order as listed. "
                "All values between 0 and 1, must sum to 1.0."
            ),
        },
    },
    "required": ["category", "probabilities"],
}

CLASSIFY_PROMPT = """\
An image has been described as follows:
  Subject      : {subject}
  Visual traits: {traits}
  Background   : {background}
  Image props  : {image_props}
  Other details: {other_details}

The user is organizing images by the criterion: "{criterion_name}"
The possible categories are (in this exact order): {values_str}

For each category, estimate the probability that this image belongs to it.
Probabilities must sum to 1.0 and be listed in the same order as the categories above."""


class LLMClassifier:
    """
    Classify images by a named criterion using their cached perception descriptions.
    Results are cached to disk by (criterion_name, criterion_values, image_id).
    """

    def __init__(
        self,
        gemini_client,
        cache_path: Path,
        model_name: str | None = None,
        call_delay: float = 1.2,
    ):
        self._client = gemini_client._client
        # Per-criterion text classification can use a cheaper/faster model than the tracker.
        self._model = (model_name or gemini_client._model_name).strip()
        self._delay  = call_delay
        self._gen_config = types.GenerateContentConfig(
            temperature=0.1,
            response_mime_type="application/json",
            response_schema=CLASSIFY_SCHEMA,
        )
        self._cache_path = Path(cache_path)
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, list[float]] = {}
        self._load_cache()

    # ── Public API ────────────────────────────────────────────────────────────

    def classify_all(
        self,
        criterion_name: str,
        criterion_values: list[str],
        image_ids: list[str],
        perceptions: dict[str, dict],
    ) -> np.ndarray:
        """
        Classify all images.
        Returns (N, C) float32 array of probabilities.
        """
        C = len(criterion_values)
        probs = np.zeros((len(image_ids), C), dtype=np.float32)

        n_cached = n_new = 0
        for i, iid in enumerate(image_ids):
            key = self._make_key(criterion_name, criterion_values, iid)
            # Exact (model-specific) hit, else reuse any cached classification for
            # the same criterion/values/image regardless of which model made it.
            cached = self._cache.get(key)
            if cached is None:
                cached = self._base_index.get(
                    self._base_key(criterion_name, criterion_values, iid))
            if cached is not None:
                probs[i] = cached
                n_cached += 1
            else:
                if iid not in perceptions:
                    probs[i] = np.ones(C, dtype=np.float32) / C
                    continue
                p = self._classify_one(criterion_name, criterion_values,
                                       iid, perceptions[iid])
                probs[i] = p
                self._cache[key] = p.tolist()
                self._index_base(key, p.tolist())
                n_new += 1
                if n_new % 5 == 0:
                    self._save_cache()

        if n_new:
            self._save_cache()
        print(f"[classify] {criterion_name!r} ({criterion_values}): "
              f"{n_cached} cached, {n_new} new")
        return probs

    # ── Internal ──────────────────────────────────────────────────────────────

    def _classify_one(
        self,
        criterion_name: str,
        criterion_values: list[str],
        image_id: str,
        perception: dict,
    ) -> np.ndarray:
        C = len(criterion_values)
        prompt = CLASSIFY_PROMPT.format(
            subject=perception.get("subject", "unknown"),
            traits=", ".join(perception.get("visual_traits", [])[:5]),
            background=perception.get("background", "unknown"),
            image_props=", ".join(perception.get("image_properties", [])),
            other_details=", ".join(perception.get("notable_details", [])[:3]),
            criterion_name=criterion_name,
            values_str=str(criterion_values),
        )
        for attempt in range(3):
            try:
                time.sleep(self._delay)
                resp = self._client.models.generate_content(
                    model=self._model,
                    contents=prompt,
                    config=self._gen_config,
                )
                result = json.loads(resp.text)
                p = np.array(result["probabilities"], dtype=np.float32)
                if len(p) != C:
                    return np.ones(C, dtype=np.float32) / C
                p = np.clip(p, 1e-6, 1.0)
                p /= p.sum()
                return p
            except Exception as e:
                print(f"[classify] {image_id} attempt {attempt+1}: {e}")
                time.sleep(5 * (attempt + 1))
        return np.ones(C, dtype=np.float32) / C

    def _make_key(self, criterion_name: str, criterion_values: list[str],
                  image_id: str) -> str:
        vals = "|".join(sorted(v.lower().strip() for v in criterion_values))
        crit = criterion_name.lower().strip()
        return f"{crit}::{vals}::{image_id}@@{self._model}"

    def _base_key(self, criterion_name: str, criterion_values: list[str],
                  image_id: str) -> str:
        """Model-agnostic key: identical classification regardless of which model
        produced it. Used as a fallback so shipped caches (built with any model,
        with or without an `@@model` suffix) are reused for reproduction."""
        vals = "|".join(sorted(v.lower().strip() for v in criterion_values))
        return f"{criterion_name.lower().strip()}::{vals}::{image_id}"

    def _index_base(self, key: str, probs) -> None:
        base   = key.split("@@", 1)[0]
        tagged = "@@" in key
        # Keep one entry per base; prefer an explicit model-tagged classification.
        if base not in self._base_index or (tagged and base not in self._base_tagged):
            self._base_index[base] = probs
            if tagged:
                self._base_tagged.add(base)

    def _load_cache(self):
        self._base_index: dict[str, list[float]] = {}
        self._base_tagged: set[str] = set()
        if self._cache_path.exists():
            try:
                self._cache = json.loads(self._cache_path.read_text())
                print(f"[classify] Loaded {len(self._cache)} cached classifications")
            except Exception:
                self._cache = {}
        for k, v in self._cache.items():
            self._index_base(k, v)

    def _save_cache(self):
        self._cache_path.write_text(json.dumps(self._cache, separators=(",", ":")))
