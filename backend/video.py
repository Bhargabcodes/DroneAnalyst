"""Video-to-frames-to-text pipeline feeding into the existing DroneAgent."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

from backend import config
from backend.agent import DroneAgent
from backend.extract import ExtractorError, FakeExtractor
from backend.schemas import ExtractedObject, FrameInput, FrameMode

ALLOWED_VIDEO_EXTS = (".mp4", ".mov", ".webm", ".mkv", ".avi")

VIDEO_VISION_PROMPT = (
    "You are a drone security vision analyst. "
    "Look at this single frame from a property security drone and return a JSON object with exactly two keys:\n"
    '1. "description": one concise plain-English sentence describing what is visible (scene, people, vehicles, activity).\n'
    '2. "objects": a JSON array of observed objects, each with: '
    "type (truck|car|van|motorbike|person|animal|other), "
    "colour (string or 'unknown'), colour_confidence (0..1), "
    "make_model (string or null — NEVER guess, use null if uncertain), "
    "plate (string or null — NEVER guess, use null if not clearly readable), "
    "action (arriving|leaving|parked|standing|walking|passing|unknown), "
    "confidence (0..1). "
    "If nothing noteworthy is visible, return an empty objects array []."
)


def list_demo_videos(videos_dir: Path | None = None) -> list[str]:
    target = videos_dir if videos_dir is not None else config.VIDEOS_DIR
    if not target.exists():
        return []
    return sorted(
        p.name for p in target.iterdir() if p.is_file() and p.suffix.lower() in ALLOWED_VIDEO_EXTS
    )


def extract_video_frames(
    video_path: str | Path,
    out_dir: str | Path,
    *,
    interval_s: int = config.VIDEO_DEFAULT_INTERVAL_S,
    max_frames: int = config.VIDEO_MAX_FRAMES,
) -> list[Path]:
    """Sample JPEG frames from a video using ffmpeg."""
    src = Path(video_path)
    if not src.exists():
        raise FileNotFoundError(f"Video file not found: {src}")
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    for old in dest.glob("frame_*.jpg"):
        old.unlink()

    interval = max(1, int(interval_s))
    cap = max(1, min(int(max_frames), 60))
    pattern = str(dest / "frame_%03d.jpg")

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-vf",
        f"fps=1/{interval}",
        "-frames:v",
        str(cap),
        "-q:v",
        "3",
        pattern,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr.strip() or 'unknown error'}")

    frames = sorted(dest.glob("frame_*.jpg"))
    if not frames:
        raise RuntimeError("No frames could be extracted from the video.")
    return frames


def build_frame_inputs(
    image_paths: list[Path],
    *,
    run_id: str,
    start_ts: str,
    interval_s: int,
    waypoint: str = "cycle",
    altitude_m: float = 30.0,
    mode: FrameMode = "patrol",
) -> list[FrameInput]:
    """Attach simulated drone telemetry to extracted image frames."""
    base_dt = datetime.fromisoformat(start_ts)
    inputs: list[FrameInput] = []
    for i, path in enumerate(image_paths):
        ts = (base_dt + timedelta(seconds=i * max(1, interval_s))).isoformat(timespec="seconds")
        wp = config.WAYPOINTS[i % len(config.WAYPOINTS)] if waypoint == "cycle" else waypoint
        inputs.append(
            FrameInput(
                frame_id=f"{run_id}_f{i + 1:03d}",
                ts=ts,
                waypoint=wp,
                altitude_m=altitude_m,
                lat=round(0.0001 * i, 6),
                lon=round(0.0001 * (i % 2), 6),
                mode=mode,
                description="",
                image_path=str(path),
            )
        )
    return inputs


def _image_cache_path(image_bytes: bytes, model: str, cache_dir: Path, provider: str = "gemini") -> Path:
    digest = hashlib.sha256(f"{provider}:{model}:".encode("utf-8") + image_bytes).hexdigest()
    return cache_dir / f"vid_{digest}.json"


def _mime_for_path(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".png":
        return "image/png"
    if ext == ".webp":
        return "image/webp"
    return "image/jpeg"


def resolve_vision_provider(provider: str | None = None) -> str:
    """Resolve 'auto' to 'yolo' when the local ONNX model + onnxruntime are ready, else 'gemini'."""
    requested = (provider or config.VISION_PROVIDER or "auto").strip().lower()
    if requested == "auto":
        from backend.yolo import is_yolo_available

        return "yolo" if is_yolo_available() else "gemini"
    return requested


def describe_and_extract_image(
    image_path: str | Path,
    *,
    waypoint: str,
    ts: str,
    provider: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    cache_dir: str | Path | None = None,
    vision_fn: Callable[[Path, str, str], tuple[str, list[ExtractedObject]]] | None = None,
) -> tuple[str, list[ExtractedObject]]:
    """Convert a frame image to (description, ExtractedObjects), cached by image hash + provider/model."""
    path = Path(image_path)
    img_bytes = path.read_bytes()
    active_provider = resolve_vision_provider(provider) if vision_fn is None else "custom"
    active_model = (
        "yolov8n-onnx"
        if active_provider == "yolo"
        else (model if model is not None else config.GEMINI_MODEL)
    )
    active_key = api_key if api_key is not None else config.GEMINI_API_KEY
    cdir = Path(cache_dir if cache_dir is not None else config.CACHE_DIR)
    cdir.mkdir(parents=True, exist_ok=True)
    cache_file = _image_cache_path(img_bytes, active_model, cdir, provider=active_provider)

    if cache_file.exists():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        objs = [ExtractedObject.model_validate(item) for item in data.get("objects", [])]
        if active_provider == "yolo":
            from backend.yolo import build_yolo_description

            desc = build_yolo_description(objs, waypoint)
        else:
            desc = str(data.get("description", "")).strip() or f"Video frame at {waypoint}"
        return desc, objs

    try:
        if vision_fn is not None:
            desc, objs = vision_fn(path, waypoint, ts)
        elif active_provider == "yolo":
            from backend.yolo import detect_and_describe_yolo

            desc, objs = detect_and_describe_yolo(path, waypoint=waypoint)
        else:
            if not active_key:
                raise ExtractorError("GEMINI_API_KEY is not configured.")
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=active_key, http_options=types.HttpOptions(timeout=20000))
            candidates = [active_model]
            for fb in ("gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-3.5-flash-lite"):
                if fb not in candidates:
                    candidates.append(fb)

            last_exc: Exception | None = None
            raw = ""
            for candidate_model in candidates:
                try:
                    resp = client.models.generate_content(
                        model=candidate_model,
                        contents=[
                            f"Waypoint: {waypoint}\nTimestamp: {ts}\nReturn JSON only.",
                            types.Part.from_bytes(data=img_bytes, mime_type=_mime_for_path(path)),
                        ],
                        config=types.GenerateContentConfig(
                            system_instruction=VIDEO_VISION_PROMPT,
                            response_mime_type="application/json",
                            temperature=0.0,
                        ),
                    )
                    raw = (resp.text or "").strip()
                    if raw:
                        break
                except Exception as exc:
                    last_exc = exc
                    msg = str(exc)
                    if "503" in msg or "429" in msg or "UNAVAILABLE" in msg or "RESOURCE_EXHAUSTED" in msg:
                        continue
                    raise

            if not raw:
                if last_exc is not None:
                    raise last_exc
                raise ExtractorError("Model returned an empty response.")
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise ExtractorError("Model response was not a JSON object.")
            desc = str(parsed.get("description", "")).strip() or f"Video frame at {waypoint}"
            raw_objs = parsed.get("objects", [])
            if not isinstance(raw_objs, list):
                raise ExtractorError("Model 'objects' field was not a JSON array.")
            objs = [ExtractedObject.model_validate(item) for item in raw_objs]

        cache_file.write_text(
            json.dumps(
                {
                    "provider": active_provider,
                    "description": desc,
                    "objects": [o.model_dump() for o in objs],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return desc, objs
    except ExtractorError:
        raise
    except Exception as exc:
        raise ExtractorError(
            f"Video frame vision extraction failed ({active_provider}) for '{path.name}' "
            f"and no cached result exists: {exc}"
        ) from exc


def process_video_into_agent(
    agent: DroneAgent,
    video_path: str | Path,
    *,
    run_id: str,
    start_ts: str = "2026-12-20T00:00:00",
    interval_s: int = config.VIDEO_DEFAULT_INTERVAL_S,
    max_frames: int = config.VIDEO_MAX_FRAMES,
    waypoint: str = "cycle",
    provider: str | None = None,
    reset_first: bool = True,
    vision_fn: Callable[[Path, str, str], tuple[str, list[ExtractedObject]]] | None = None,
) -> dict:
    """Sample frames, convert each image to text + objects, and feed into DroneAgent."""
    out_dir = config.UPLOADS_DIR / run_id
    image_paths = extract_video_frames(
        video_path,
        out_dir,
        interval_s=interval_s,
        max_frames=max_frames,
    )
    frame_inputs = build_frame_inputs(
        image_paths,
        run_id=run_id,
        start_ts=start_ts,
        interval_s=interval_s,
        waypoint=waypoint,
    )

    if reset_first:
        agent.db.reset()
        agent.reset_state()

    prev_extractor = agent.extractor
    resolved_provider = resolve_vision_provider(provider) if vision_fn is None else "custom"
    processed_results: list[dict] = []
    try:
        for fi in frame_inputs:
            desc, objs = describe_and_extract_image(
                fi.image_path,  # type: ignore[arg-type]
                waypoint=fi.waypoint,
                ts=fi.ts,
                provider=provider,
                vision_fn=vision_fn,
            )
            fi.description = desc
            agent.extractor = FakeExtractor(by_frame_id={fi.frame_id: objs})
            res = agent.process_frame(fi)
            processed_results.append(res.model_dump())
    finally:
        agent.extractor = prev_extractor

    return {
        "run_id": run_id,
        "vision_provider": resolved_provider,
        "frames_processed": len(processed_results),
        "results": processed_results,
        "alerts": [a.model_dump() for a in agent.db.list_alerts()],
        "entities": [e.model_dump() for e in agent.db.list_entities()],
    }
