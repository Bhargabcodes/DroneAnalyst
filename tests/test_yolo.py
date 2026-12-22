"""Unit tests for lightweight local YOLO ONNX detection helpers and provider routing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from backend.schemas import ExtractedObject
from backend.video import resolve_vision_provider
from backend.yolo import (
    COCO_TO_OBJECT_TYPE,
    build_yolo_description,
    estimate_dominant_colour,
    is_yolo_available,
    nms,
)


def test_coco_mapping_covers_core_security_classes():
    assert COCO_TO_OBJECT_TYPE[0] == "person"
    assert COCO_TO_OBJECT_TYPE[2] == "car"
    assert COCO_TO_OBJECT_TYPE[3] == "motorbike"
    assert COCO_TO_OBJECT_TYPE[7] == "truck"
    assert COCO_TO_OBJECT_TYPE[16] == "animal"


def test_nms_suppresses_overlapping_box():
    boxes = np.array(
        [
            [10, 10, 100, 100],
            [12, 12, 98, 98],  # high overlap -> suppressed
            [200, 200, 260, 260],  # separate -> kept
        ],
        dtype=np.float32,
    )
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    keep = nms(boxes, scores, iou_threshold=0.45)
    assert keep == [0, 2]


def test_estimate_dominant_colour_bright_and_dark():
    blue_img = Image.new("RGB", (100, 100), (20, 60, 220))
    colour, conf = estimate_dominant_colour(blue_img, (0, 0, 100, 100))
    assert colour == "blue"
    assert conf >= 0.7

    dark_img = Image.new("RGB", (100, 100), (10, 10, 12))
    d_colour, d_conf = estimate_dominant_colour(dark_img, (0, 0, 100, 100))
    assert d_colour == "unknown"
    assert d_conf < 0.5


def test_build_yolo_description():
    empty = build_yolo_description([], "perimeter")
    assert "No notable objects" in empty

    objs = [
        ExtractedObject(type="person", colour="dark", colour_confidence=0.6, action="standing", confidence=0.8),
        ExtractedObject(type="truck", colour="blue", colour_confidence=0.9, action="parked", confidence=0.85),
    ]
    desc = build_yolo_description(objs, "garage")
    assert "1 dark person" in desc
    assert "1 blue truck" in desc
    assert "garage" in desc


def test_provider_resolution_falls_back_when_model_missing(tmp_path: Path, monkeypatch):
    from backend import config

    missing = tmp_path / "missing.onnx"
    monkeypatch.setattr(config, "YOLO_MODEL_PATH", missing)
    assert is_yolo_available() is False
    assert resolve_vision_provider("auto") == "gemini"
    assert resolve_vision_provider("yolo") == "yolo"
