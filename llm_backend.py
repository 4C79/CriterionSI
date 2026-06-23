"""
Unified LLM backend: Google Gemini (default) or OpenAI.

All structured (JSON) LLM calls in this codebase go through the google-genai
interface ``client.models.generate_content(model=, contents=, config=)`` and
read ``response.text``.  This module returns either a real ``genai.Client`` or
a thin OpenAI shim that exposes exactly the same interface, so the rest of the
code is unchanged.

Select the backend with environment variables:

    CRITERIONSI_LLM_BACKEND   gemini (default) | openai
    OPENAI_API_KEY            required when backend = openai
    CRITERIONSI_OPENAI_MODEL  OpenAI model (default: gpt-4o; must support vision
                              for the image-perception step)

Note: the response schemas in this project are plain JSON-Schema dicts, so they
are passed to the model as a formatting hint; OpenAI's JSON mode guarantees a
syntactically valid JSON object in return.
"""
from __future__ import annotations

import base64
import io
import json
import os


def make_genai_client(api_key: str, model_name: str | None = None):
    """Return a Gemini client or an interface-compatible OpenAI shim."""
    # eval_action40.py only reads GEMINI_API_KEY out of .env by hand, so make
    # sure CRITERIONSI_LLM_BACKEND / OPENAI_API_KEY are loaded here too.
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except Exception:
        pass
    backend = os.environ.get("CRITERIONSI_LLM_BACKEND", "gemini").lower()
    if backend in ("openai", "oai"):
        return _OpenAIClient(
            api_key=os.environ.get("OPENAI_API_KEY", api_key),
            model=os.environ.get("CRITERIONSI_OPENAI_MODEL", "gpt-4o"),
        )
    from google import genai  # noqa: WPS433  (lazy: only needed for Gemini)
    return genai.Client(api_key=api_key)


# ── OpenAI shim mimicking genai.Client().models.generate_content ────────────

class _Resp:
    def __init__(self, text: str):
        self.text = text


def _img_to_data_uri(img) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _to_messages(contents):
    # contents may be a single string or a list of {str | PIL.Image}.
    if not isinstance(contents, (list, tuple)):
        contents = [contents]
    image_parts, text_chunks = [], []
    for c in contents:
        if isinstance(c, str):
            text_chunks.append(c)
        elif hasattr(c, "save"):  # PIL.Image
            image_parts.append(
                {"type": "image_url", "image_url": {"url": _img_to_data_uri(c)}}
            )
    parts = [{"type": "text", "text": "\n".join(text_chunks)}] + image_parts
    return [
        {"role": "system",
         "content": "You output a single valid JSON object and nothing else."},
        {"role": "user", "content": parts},
    ]


def _strictify(schema):
    """Make a JSON-Schema dict valid for OpenAI structured outputs (strict):
    every object gets additionalProperties=false and all keys marked required."""
    if not isinstance(schema, dict):
        return schema
    s = dict(schema)
    if s.get("type") == "object" and isinstance(s.get("properties"), dict):
        s["properties"] = {k: _strictify(v) for k, v in s["properties"].items()}
        s["required"] = list(s["properties"].keys())
        s["additionalProperties"] = False
    elif s.get("type") == "array" and isinstance(s.get("items"), dict):
        s["items"] = _strictify(s["items"])
    return s


class _OpenAIModels:
    def __init__(self, client, model):
        self._c, self._model = client, model

    def generate_content(self, *, model=None, contents=None, config=None):
        messages = _to_messages(contents)
        kwargs = dict(
            model=self._model,
            messages=messages,
            temperature=getattr(config, "temperature", 0.1) or 0.0,
        )
        mt = getattr(config, "max_output_tokens", None)
        if mt:
            kwargs["max_tokens"] = int(mt)
        schema = getattr(config, "response_schema", None)
        if schema is not None:
            # Enforce the schema (including enums) via OpenAI structured
            # outputs, mirroring Gemini's response_schema so that, e.g., value
            # mapping is restricted to the criterion's allowed values.
            try:
                resp = self._c.chat.completions.create(
                    response_format={"type": "json_schema", "json_schema": {
                        "name": "response", "strict": True,
                        "schema": _strictify(schema)}},
                    **kwargs)
                return _Resp(resp.choices[0].message.content or "{}")
            except Exception:
                pass  # fall back to JSON mode below
            messages[-1]["content"][0]["text"] += (
                "\n\nReturn JSON conforming to this schema; use ONLY the listed "
                "enum values:\n" + json.dumps(schema))
        resp = self._c.chat.completions.create(
            response_format={"type": "json_object"}, **kwargs)
        return _Resp(resp.choices[0].message.content or "{}")


class _OpenAIClient:
    def __init__(self, api_key: str, model: str):
        from openai import OpenAI  # lazy import
        self._c = OpenAI(api_key=api_key)
        self.models = _OpenAIModels(self._c, model)
