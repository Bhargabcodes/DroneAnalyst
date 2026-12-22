"""Extraction interface, FakeExtractor, and disk-cached extractor wrapper."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Protocol

from backend import config
from backend.schemas import ExtractedObject, FrameInput


class ExtractorError(RuntimeError):
    """Raised when extraction fails and no cached result is available."""


class Extractor(Protocol):
    def extract(self, frame: FrameInput) -> list[ExtractedObject]:
        ...


class FakeExtractor:
    """Returns preconfigured detections keyed by frame_id or description."""

    def __init__(
        self,
        by_frame_id: dict[str, list[dict | ExtractedObject]] | None = None,
        by_description: dict[str, list[dict | ExtractedObject]] | None = None,
    ) -> None:
        self.by_frame_id = by_frame_id or {}
        self.by_description = by_description or {}

    def extract(self, frame: FrameInput) -> list[ExtractedObject]:
        raw: list[dict | ExtractedObject] = []
        if frame.frame_id in self.by_frame_id:
            raw = self.by_frame_id[frame.frame_id]
        elif frame.description in self.by_description:
            raw = self.by_description[frame.description]
        return [
            item if isinstance(item, ExtractedObject) else ExtractedObject.model_validate(item)
            for item in raw
        ]


def cache_key(frame: FrameInput, model: str) -> str:
    """Compute a stable SHA-256 cache key from frame content and model name."""
    payload = {
        "model": model,
        "description": frame.description,
        "waypoint": frame.waypoint,
        "altitude_m": frame.altitude_m,
        "mode": frame.mode,
        "image_path": frame.image_path,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class CachedExtractor:
    """Caches extraction results by hash of input and model; falls back to cache on error."""

    def __init__(
        self,
        inner: Extractor,
        *,
        model: str | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.inner = inner
        self.model = model if model is not None else config.GEMINI_MODEL
        self.cache_dir = Path(cache_dir if cache_dir is not None else config.CACHE_DIR)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def write_cache(self, frame: FrameInput, objects: list[ExtractedObject]) -> Path:
        path = self._path(cache_key(frame, self.model))
        data = [obj.model_dump() for obj in objects]
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return path

    def read_cache(self, frame: FrameInput) -> list[ExtractedObject] | None:
        path = self._path(cache_key(frame, self.model))
        if not path.exists():
            return None
        raw = json.loads(path.read_text(encoding="utf-8"))
        return [ExtractedObject.model_validate(item) for item in raw]

    def extract(self, frame: FrameInput) -> list[ExtractedObject]:
        cached = self.read_cache(frame)
        if cached is not None:
            return cached
        try:
            objects = self.inner.extract(frame)
            self.write_cache(frame, objects)
            return objects
        except Exception as exc:
            raise ExtractorError(
                f"Extraction failed for frame '{frame.frame_id}' and no cached result exists: {exc}"
            ) from exc


class GeminiExtractor:
    """Extracts structured detections from frame text (and optional image) via google-genai."""

    SYSTEM_PROMPT = (
        "You are a drone security vision extractor. "
        "Given a frame description (and optional image), return a JSON array of observed objects. "
        "Each object must have: type (truck|car|van|motorbike|person|animal|other), "
        "colour (string or 'unknown'), colour_confidence (0..1), "
        "make_model (string or null — NEVER guess, use null if uncertain), "
        "plate (string or null — NEVER guess, use null if not clearly readable), "
        "action (arriving|leaving|parked|standing|walking|passing|unknown), "
        "confidence (0..1). "
        "If nothing is observed, return []."
    )

    def __init__(self, *, model: str | None = None, api_key: str | None = None) -> None:
        self.model = model if model is not None else config.GEMINI_MODEL
        self.api_key = api_key if api_key is not None else config.GEMINI_API_KEY

    def extract(self, frame: FrameInput) -> list[ExtractedObject]:
        if not self.api_key:
            raise ExtractorError("GEMINI_API_KEY is not configured.")

        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.api_key)
        prompt = (
            f"Waypoint: {frame.waypoint}\n"
            f"Timestamp: {frame.ts}\n"
            f"Mode: {frame.mode}\n"
            f"Altitude (m): {frame.altitude_m}\n"
            f"Description: {frame.description}\n"
            "Return JSON array only."
        )
        contents: list[object] = [prompt]
        if frame.image_path:
            img_path = Path(frame.image_path)
            if img_path.exists():
                mime = "image/png" if img_path.suffix.lower() == ".png" else "image/jpeg"
                contents.append(types.Part.from_bytes(data=img_path.read_bytes(), mime_type=mime))

        response = client.models.generate_content(
            model=self.model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=self.SYSTEM_PROMPT,
                response_mime_type="application/json",
                temperature=0.0,
            ),
        )
        raw_text = (response.text or "").strip()
        if not raw_text:
            raise ExtractorError("Model returned an empty response.")
        parsed = json.loads(raw_text)
        if not isinstance(parsed, list):
            raise ExtractorError("Model response was not a JSON array.")
        return [ExtractedObject.model_validate(item) for item in parsed]


def build_default_extractor() -> CachedExtractor:
    """Create the default CachedExtractor wrapping GeminiExtractor."""
    return CachedExtractor(GeminiExtractor(), model=config.GEMINI_MODEL, cache_dir=config.CACHE_DIR)
