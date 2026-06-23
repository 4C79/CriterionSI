"""Gemini API client for perception and inference steps."""

from __future__ import annotations
import json
import re
import time
from pathlib import Path

from google.genai import types
from PIL import Image

from .prompts import PERCEPTION_PROMPT, INFERENCE_TEMPLATE
from llm_backend import make_genai_client


class GeminiClient:
    def __init__(self, api_key: str, model_name: str, cache_dir: Path,
                 call_delay: float = 1.5):
        # Backend (Gemini or OpenAI) is selected by CRITERIONSI_LLM_BACKEND.
        self._client = make_genai_client(api_key, model_name)
        self._model_name = model_name
        self._gen_config = types.GenerateContentConfig(
            temperature=0.1,
            max_output_tokens=8192,
        )
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._call_delay = call_delay
        self._perception_cache: dict[str, dict] = {}
        self._load_perception_cache()

    # ── Perception cache ────────────────────────────────────────────────────

    def _perception_cache_path(self) -> Path:
        return self._cache_dir / "perception_cache.json"

    def _load_perception_cache(self):
        p = self._perception_cache_path()
        if p.exists():
            try:
                self._perception_cache = json.loads(p.read_text())
                print(f"[gemini] Loaded {len(self._perception_cache)} cached perceptions")
            except Exception:
                self._perception_cache = {}

    def _save_perception_cache(self):
        self._perception_cache_path().write_text(
            json.dumps(self._perception_cache, indent=2))

    # ── Public API ──────────────────────────────────────────────────────────

    def describe_image(self, image_id: str, image_path: Path) -> dict:
        """Perceive one image. Returns structured description dict (cached)."""
        if image_id in self._perception_cache:
            return self._perception_cache[image_id]

        img = Image.open(image_path).convert("RGB")
        result = self._call_with_retry([img, PERCEPTION_PROMPT])
        parsed = self._parse_json(result)

        self._perception_cache[image_id] = parsed
        self._save_perception_cache()
        return parsed

    def infer_criterion(
        self,
        step: int,
        anchor_desc: dict,
        old_neighbor_descs: list[dict],
        new_neighbor_descs: list[dict],
        previous_summary: dict | None,
        total_anchors_moved: int,
        images_touched: list[str],
    ) -> dict:
        """Run one inference step. Returns full result dict."""
        prev_str = (
            "No prior summary (this is the second action — limited evidence)."
            if previous_summary is None
            else json.dumps(previous_summary, indent=2)
        )

        def fmt_neighbors(descs: list[dict]) -> str:
            if not descs:
                return "  (none)"
            lines = []
            for i, d in enumerate(descs, 1):
                traits = ", ".join(d.get("visual_traits", [])[:4])
                lines.append(f"  Image {i}: {d.get('subject','?')} — {traits} — {d.get('background','')}")
            return "\n".join(lines)

        anchor_str = (
            f"  Subject: {anchor_desc.get('subject','?')}\n"
            f"  Visual traits: {', '.join(anchor_desc.get('visual_traits', []))}\n"
            f"  Image properties: {', '.join(anchor_desc.get('image_properties', []))}\n"
            f"  Notable details: {', '.join(anchor_desc.get('notable_details', []))}"
        )

        prompt = INFERENCE_TEMPLATE.format(
            previous_summary=prev_str,
            step=step,
            anchor_description=anchor_str,
            old_neighbor_descriptions=fmt_neighbors(old_neighbor_descs),
            new_neighbor_descriptions=fmt_neighbors(new_neighbor_descs),
            total_anchors_moved=total_anchors_moved,
            images_touched_json=json.dumps(images_touched),
        )

        result = self._call_with_retry([prompt])
        return self._parse_json(result)

    # ── Internals ────────────────────────────────────────────────────────────

    def _call_with_retry(self, contents, max_retries: int = 3) -> str:
        for attempt in range(max_retries):
            try:
                time.sleep(self._call_delay)
                response = self._client.models.generate_content(
                    model=self._model_name,
                    contents=contents,
                    config=self._gen_config,
                )
                return response.text
            except Exception as e:
                wait = 5 * (attempt + 1)
                print(f"[gemini] API error ({e.__class__.__name__}): {e}. "
                      f"Retry {attempt+1}/{max_retries} in {wait}s ...")
                time.sleep(wait)
        raise RuntimeError(f"Gemini API failed after {max_retries} retries")

    def _parse_json(self, text: str) -> dict:
        """Parse JSON from Gemini response, handling markdown wrappers."""
        text = text.strip()
        # Strip markdown code block if present
        if text.startswith("```"):
            match = re.search(r"```(?:json)?\s*([\s\S]+?)```", text)
            if match:
                text = match.group(1).strip()
        # Find first { ... } block (handles leading junk)
        start = text.find("{")
        if start > 0:
            text = text[start:]
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            print(f"[gemini] JSON parse error: {e}")
            print(f"[gemini] Raw response: {text[:300]}")
            return {"parse_error": str(e), "raw": text[:500]}
