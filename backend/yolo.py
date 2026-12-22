"""Lightweight local YOLOv8 ONNX object detector using onnxruntime + numpy + Pillow."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from backend import config
from backend.schemas import ExtractedObject, ObjectType

# Map COCO-80 class IDs to our spec's ObjectType literals.
COCO_TO_OBJECT_TYPE: dict[int, ObjectType] = {
    0: "person",
    2: "car",
    3: "motorbike",
    5: "other",  # bus
    7: "truck",
    14: "animal",  # bird
    15: "animal",  # cat
    16: "animal",  # dog
    17: "animal",  # horse
    18: "animal",  # sheep
    19: "animal",  # cow
    20: "animal",  # elephant
    21: "animal",  # bear
    22: "animal",  # zebra
    23: "animal",  # giraffe
}

_SESSION_CACHE: dict[str, object] = {}


def is_yolo_available(model_path: str | Path | None = None) -> bool:
    """Return True if onnxruntime is importable and the ONNX model file exists."""
    target = Path(model_path if model_path is not None else config.YOLO_MODEL_PATH)
    if not target.exists():
        return False
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


def _get_session(model_path: Path):
    key = str(model_path.resolve())
    if key not in _SESSION_CACHE:
        import onnxruntime as ort

        _SESSION_CACHE[key] = ort.InferenceSession(key, providers=["CPUExecutionProvider"])
    return _SESSION_CACHE[key]


def _letterbox(
    img: Image.Image, target_size: int = 640
) -> tuple[np.ndarray, float, float, float]:
    """Resize preserving aspect ratio with grey padding. Returns (CHW float32, scale, pad_x, pad_y)."""
    orig_w, orig_h = img.size
    scale = min(target_size / orig_w, target_size / orig_h)
    new_w = int(round(orig_w * scale))
    new_h = int(round(orig_h * scale))
    resized = img.resize((new_w, new_h), Image.Resampling.BILINEAR)

    canvas = Image.new("RGB", (target_size, target_size), (114, 114, 114))
    pad_x = (target_size - new_w) / 2.0
    pad_y = (target_size - new_h) / 2.0
    canvas.paste(resized, (int(pad_x), int(pad_y)))

    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))[np.newaxis, ...]
    return chw, scale, pad_x, pad_y


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Pure-numpy Non-Maximum Suppression. boxes are [x1, y1, x2, y2]."""
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter + 1e-6
        iou = inter / union
        order = rest[iou <= iou_threshold]
    return keep


def estimate_dominant_colour(img: Image.Image, box: tuple[float, float, float, float]) -> tuple[str, float]:
    """Estimate dominant colour name and confidence from a bounding-box crop."""
    w, h = img.size
    x1 = max(0, min(w - 1, int(box[0])))
    y1 = max(0, min(h - 1, int(box[1])))
    x2 = max(x1 + 1, min(w, int(box[2])))
    y2 = max(y1 + 1, min(h, int(box[3])))

    crop = img.crop((x1, y1, x2, y2)).resize((32, 32))
    # Use center region to reduce background bleed around the object.
    center = crop.crop((6, 6, 26, 26))
    hsv = np.asarray(center.convert("HSV"), dtype=np.float32)
    h_ch = hsv[:, :, 0] * (360.0 / 255.0)
    s_ch = hsv[:, :, 1] / 255.0
    v_ch = hsv[:, :, 2] / 255.0

    mean_v = float(np.mean(v_ch))
    # Very dark night-time crops cannot be colour-classified reliably.
    if mean_v < 0.14:
        return "unknown", 0.25

    labels: list[str] = []
    for hv, sv, vv in zip(h_ch.ravel(), s_ch.ravel(), v_ch.ravel()):
        if vv < 0.20:
            labels.append("black")
        elif sv < 0.18:
            if vv > 0.78:
                labels.append("white")
            else:
                labels.append("grey")
        else:
            if hv < 15 or hv >= 345:
                labels.append("red")
            elif hv < 40:
                labels.append("brown" if vv < 0.55 else "orange")
            elif hv < 70:
                labels.append("yellow")
            elif hv < 165:
                labels.append("green")
            elif hv < 255:
                labels.append("blue")
            else:
                labels.append("purple")

    top_colour, top_count = Counter(labels).most_common(1)[0]
    dominance = top_count / max(len(labels), 1)
    # Reduce confidence when overall lighting is dim.
    light_factor = min(1.0, max(0.35, mean_v / 0.45))
    conf = round(max(0.2, min(0.95, dominance * light_factor)), 2)
    # Avoid falsely labelling white/grey vehicles as 'black' due to night shadows or windshields.
    if top_colour == "black" and (mean_v < 0.35 or conf < 0.5):
        return "unknown", min(conf, 0.35)
    if conf < 0.35:
        return "unknown", conf
    return top_colour, conf


def build_yolo_description(objects: list[ExtractedObject], waypoint: str) -> str:
    """Build a concise plain-English frame description from YOLO detections."""
    if not objects:
        return f"No notable objects detected at {waypoint}."
    summary_parts = [f"{obj.colour} {obj.type}" if obj.colour != "unknown" else obj.type for obj in objects]
    counts = Counter(summary_parts)
    items = [f"{cnt} {label}" for label, cnt in counts.items()]
    return f"Detected {', '.join(items)} at {waypoint} (local YOLO)."


def detect_and_describe_yolo(
    image_path: str | Path,
    *,
    waypoint: str,
    model_path: str | Path | None = None,
    conf_threshold: float | None = None,
    iou_threshold: float | None = None,
) -> tuple[str, list[ExtractedObject]]:
    """Run local YOLOv8 ONNX inference on one image and return (description, ExtractedObjects)."""
    path = Path(image_path)
    mpath = Path(model_path if model_path is not None else config.YOLO_MODEL_PATH)
    conf_thr = conf_threshold if conf_threshold is not None else config.YOLO_CONF_THRESHOLD
    iou_thr = iou_threshold if iou_threshold is not None else config.YOLO_IOU_THRESHOLD

    img = Image.open(path).convert("RGB")
    orig_w, orig_h = img.size
    chw, scale, pad_x, pad_y = _letterbox(img, target_size=640)

    session = _get_session(mpath)
    input_name = session.get_inputs()[0].name  # type: ignore[attr-defined]
    outputs = session.run(None, {input_name: chw})  # type: ignore[attr-defined]
    preds = np.asarray(outputs[0])

    # YOLOv8 ONNX output is typically (1, 84, 8400) -> transpose to (8400, 84).
    if preds.ndim == 3:
        preds = preds[0]
    if preds.shape[0] < preds.shape[1]:
        preds = preds.T

    cx = preds[:, 0]
    cy = preds[:, 1]
    bw = preds[:, 2]
    bh = preds[:, 3]
    cls_scores = preds[:, 4:]
    cls_ids = np.argmax(cls_scores, axis=1)
    max_scores = cls_scores[np.arange(len(cls_scores)), cls_ids]

    keep_mask = max_scores >= conf_thr
    if not np.any(keep_mask):
        return build_yolo_description([], waypoint), []

    cx, cy, bw, bh = cx[keep_mask], cy[keep_mask], bw[keep_mask], bh[keep_mask]
    cls_ids = cls_ids[keep_mask]
    max_scores = max_scores[keep_mask]

    # Some ONNX exports output normalized [0..1] box coordinates instead of [0..640].
    if float(np.max(np.concatenate([cx, cy, bw, bh]))) <= 2.0:
        cx = cx * 640.0
        cy = cy * 640.0
        bw = bw * 640.0
        bh = bh * 640.0

    # Map boxes back from 640x640 letterbox coordinates to original image pixels.
    x1 = np.clip((cx - bw / 2.0 - pad_x) / scale, 0, orig_w)
    y1 = np.clip((cy - bh / 2.0 - pad_y) / scale, 0, orig_h)
    x2 = np.clip((cx + bw / 2.0 - pad_x) / scale, 0, orig_w)
    y2 = np.clip((cy + bh / 2.0 - pad_y) / scale, 0, orig_h)
    boxes = np.stack([x1, y1, x2, y2], axis=1)

    objects: list[ExtractedObject] = []
    # Run class-aware NMS across mapped classes only.
    for cid in sorted(set(int(c) for c in cls_ids)):
        obj_type = COCO_TO_OBJECT_TYPE.get(cid)
        if obj_type is None:
            continue
        idx = np.where(cls_ids == cid)[0]
        kept = nms(boxes[idx], max_scores[idx], iou_thr)
        for k in kept:
            row_idx = int(idx[k])
            score = round(float(max_scores[row_idx]), 2)
            box = tuple(float(v) for v in boxes[row_idx])
            colour, colour_conf = estimate_dominant_colour(img, box)  # type: ignore[arg-type]
            default_action = "standing" if obj_type == "person" else "parked"
            objects.append(
                ExtractedObject(
                    type=obj_type,
                    colour=colour,
                    colour_confidence=colour_conf,
                    make_model=None,
                    plate=None,
                    action=default_action,  # type: ignore[arg-type]
                    confidence=score,
                )
            )

    return build_yolo_description(objects, waypoint), objects
