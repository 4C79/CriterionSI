"""
Concise generic image description generator.

Design principle: descriptions should be short (10-20 words), visually grounded,
and criterion-agnostic. The criterion tracker infers the organizing dimension from
the drag pattern — not from description biases.

The description format is a single natural-language sentence focusing on the most
visually distinctive features: animal/subject, appearance, environment/background.

Cached to disk as a single JSON file per dataset.
"""

from __future__ import annotations
import json
import time
from pathlib import Path

from google.genai import types
from PIL import Image

from llm_backend import make_genai_client


DESCRIBE_PROMPT = """\
Describe this image in one short sentence (10-20 words maximum).
Focus on what is most visually distinctive: the main subject, its appearance, and its environment.
Do not mention "image" or "photo". Be specific and visual.

Output ONLY valid JSON:
{"description": "your 10-20 word sentence here"}"""


_SCHEMA = {
    "type": "object",
    "properties": {
        "description": {"type": "string"},
    },
    "required": ["description"],
}


class ConciseDescriber:
    """
    Generates and caches a short (10-20 word) generic description per image.

    Usage:
        describer = ConciseDescriber(api_key, model_name, cache_path)
        desc = describer.describe("img_42", Path("/data/images/dolphin.jpg"))
        # → "dolphin leaping from blue ocean water, silver body glistening"
    """

    def __init__(
        self,
        api_key: str,
        model_name: str,
        cache_path: Path,
        call_delay: float = 1.5,
    ):
        self._client     = make_genai_client(api_key, model_name)
        self._model      = model_name
        self._cache_path = Path(cache_path)
        self._delay      = call_delay
        self._cache: dict[str, str] = {}   # image_id → description string
        self._cfg = types.GenerateContentConfig(
            temperature=0.1,
            response_mime_type="application/json",
            response_schema=_SCHEMA,
        )
        self._load()

    # ── Public API ────────────────────────────────────────────────────────────

    def describe(self, image_id: str, image_path: Path) -> str:
        """Return a short description string (cached)."""
        if image_id in self._cache:
            return self._cache[image_id]
        desc = self._call_api(image_path)
        self._cache[image_id] = desc
        self._save()
        return desc

    def describe_batch(self, id_path_pairs: list[tuple[str, Path]]) -> dict[str, str]:
        """Describe multiple images, returning {image_id: description}."""
        result = {}
        for image_id, image_path in id_path_pairs:
            result[image_id] = self.describe(image_id, image_path)
        return result

    def get_cached(self) -> dict[str, str]:
        return dict(self._cache)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _call_api(self, image_path: Path, max_retries: int = 3) -> str:
        img = Image.open(image_path).convert("RGB")
        for attempt in range(max_retries):
            try:
                time.sleep(self._delay)
                resp = self._client.models.generate_content(
                    model=self._model,
                    contents=[img, DESCRIBE_PROMPT],
                    config=self._cfg,
                )
                raw = resp.text or "{}"
                parsed = json.loads(raw)
                return parsed.get("description", "").strip()
            except Exception as exc:
                wait = 5 * (attempt + 1)
                print(f"[describer] error ({exc.__class__.__name__}): {exc} — retry {attempt+1}/{max_retries} in {wait}s")
                time.sleep(wait)
        return "(description unavailable)"

    def _load(self) -> None:
        if self._cache_path.exists():
            try:
                self._cache = json.loads(self._cache_path.read_text())
                print(f"[describer] Loaded {len(self._cache)} cached descriptions from {self._cache_path.name}")
            except Exception:
                self._cache = {}

    def _save(self) -> None:
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache_path.write_text(json.dumps(self._cache, indent=2, ensure_ascii=False))
