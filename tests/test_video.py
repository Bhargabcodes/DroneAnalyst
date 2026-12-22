"""Tests for the video -> frames -> text -> agent pipeline."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from backend import config
from backend.agent import DroneAgent
from backend.db import Database
from backend.extract import ExtractorError, FakeExtractor
from backend.schemas import ExtractedObject
from backend.video import (
    build_frame_inputs,
    describe_and_extract_image,
    extract_video_frames,
    process_video_into_agent,
)


def _make_dummy_image(path: Path, colour: tuple[int, int, int] = (20, 40, 80)) -> Path:
    img = Image.new("RGB", (64, 64), colour)
    img.save(path, format="JPEG")
    return path


def test_build_frame_inputs_cycling_and_fixed(tmp_path: Path):
    imgs = [_make_dummy_image(tmp_path / f"f{i}.jpg") for i in range(5)]
    cycled = build_frame_inputs(
        imgs, run_id="r1", start_ts="2026-12-20T00:00:00", interval_s=10, waypoint="cycle"
    )
    assert len(cycled) == 5
    assert cycled[0].ts == "2026-12-20T00:00:00"
    assert cycled[1].ts == "2026-12-20T00:00:10"
    assert cycled[0].waypoint == "main_gate"
    assert cycled[1].waypoint == "garage"
    assert cycled[4].waypoint == "main_gate"

    fixed = build_frame_inputs(
        imgs[:2], run_id="r2", start_ts="2026-12-20T01:00:00", interval_s=5, waypoint="garage"
    )
    assert all(f.waypoint == "garage" for f in fixed)


def test_describe_and_extract_image_caches_and_errors_without_cache(tmp_path: Path):
    img = _make_dummy_image(tmp_path / "gate.jpg")
    cache_dir = tmp_path / "cache"
    calls = {"n": 0}

    def fake_vision(_path: Path, _wp: str, _ts: str):
        calls["n"] += 1
        return (
            "Person in dark jacket at main gate",
            [
                ExtractedObject(
                    type="person",
                    colour="dark",
                    colour_confidence=0.85,
                    action="standing",
                    confidence=0.9,
                )
            ],
        )

    desc1, objs1 = describe_and_extract_image(
        img, waypoint="main_gate", ts="2026-12-20T00:01:00", cache_dir=cache_dir, vision_fn=fake_vision
    )
    assert calls["n"] == 1
    assert "main gate" in desc1
    assert len(objs1) == 1

    # Second call uses cache, no extra vision call.
    desc2, objs2 = describe_and_extract_image(
        img, waypoint="main_gate", ts="2026-12-20T00:01:00", cache_dir=cache_dir, vision_fn=fake_vision
    )
    assert calls["n"] == 1
    assert desc2 == desc1
    assert len(objs2) == 1

    # Uncached image with Gemini provider and no API key raises clear ExtractorError.
    uncached = _make_dummy_image(tmp_path / "new.jpg", colour=(120, 20, 20))
    with pytest.raises(ExtractorError):
        describe_and_extract_image(
            uncached,
            waypoint="garage",
            ts="2026-12-20T00:02:00",
            provider="gemini",
            api_key="",
            cache_dir=cache_dir,
        )


def test_demo_video_extract_and_process_into_agent(tmp_path: Path, monkeypatch):
    demo_video = config.VIDEOS_DIR / "demo_patrol.mp4"
    if not demo_video.exists():
        pytest.skip("demo_patrol.mp4 not generated")

    monkeypatch.setattr(config, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")

    frames = extract_video_frames(demo_video, tmp_path / "sample", interval_s=5, max_frames=4)
    assert len(frames) >= 1

    db = Database(":memory:")
    agent = DroneAgent(db, FakeExtractor(), history={})

    def fake_vision(path: Path, wp: str, _ts: str):
        return (
            f"Person standing near {wp} ({path.name})",
            [
                ExtractedObject(
                    type="person",
                    colour="dark",
                    colour_confidence=0.8,
                    action="standing",
                    confidence=0.9,
                )
            ],
        )

    res = process_video_into_agent(
        agent,
        demo_video,
        run_id="t_vid",
        start_ts="2026-12-20T00:00:00",
        interval_s=5,
        max_frames=4,
        waypoint="main_gate",
        reset_first=True,
        vision_fn=fake_vision,
    )
    assert res["frames_processed"] >= 1
    assert any(a["rule"] == "night_person" for a in res["alerts"])
    db.close()
