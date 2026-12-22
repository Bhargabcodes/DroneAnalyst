"""Central configuration for thresholds, weights, paths, and environment settings."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

try:
    from dotenv import load_dotenv

    load_dotenv(BASE_DIR / ".env")
except ImportError:
    pass

# Model & API settings (keys never hard-coded)
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
API_URL: str = os.getenv("API_URL", "http://localhost:8000")

# Storage paths
DB_PATH: Path = Path(os.getenv("DB_PATH", str(BASE_DIR / "data" / "drone_analyst.db")))
CACHE_DIR: Path = Path(os.getenv("CACHE_DIR", str(BASE_DIR / "data" / "cache")))
SCENARIOS_DIR: Path = Path(os.getenv("SCENARIOS_DIR", str(BASE_DIR / "data" / "scenarios")))
HISTORY_PATH: Path = Path(os.getenv("HISTORY_PATH", str(BASE_DIR / "data" / "history.json")))
UPLOADS_DIR: Path = Path(os.getenv("UPLOADS_DIR", str(BASE_DIR / "data" / "uploads")))
VIDEOS_DIR: Path = Path(os.getenv("VIDEOS_DIR", str(BASE_DIR / "data" / "videos")))

# Video sampling & vision defaults (server-side Gemini by default for hosting)
VISION_PROVIDER: str = os.getenv("VISION_PROVIDER", "gemini").strip().lower()  # gemini | yolo | auto
YOLO_MODEL_PATH: Path = Path(
    os.getenv("YOLO_MODEL_PATH", str(BASE_DIR / "data" / "models" / "yolov8n.onnx"))
)
YOLO_CONF_THRESHOLD: float = float(os.getenv("YOLO_CONF_THRESHOLD", "0.35"))
YOLO_IOU_THRESHOLD: float = float(os.getenv("YOLO_IOU_THRESHOLD", "0.45"))
VIDEO_DEFAULT_INTERVAL_S: int = int(os.getenv("VIDEO_DEFAULT_INTERVAL_S", "5"))
VIDEO_MAX_FRAMES: int = int(os.getenv("VIDEO_MAX_FRAMES", "15"))

# CORS & rate limiting
CORS_ORIGINS: list[str] = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:8501,http://localhost:3000").split(",")
    if origin.strip()
]
RATE_LIMIT_REQUESTS: int = int(os.getenv("RATE_LIMIT_REQUESTS", "30"))
RATE_LIMIT_WINDOW_S: int = int(os.getenv("RATE_LIMIT_WINDOW_S", "60"))

# Property & patrol assumptions
WAYPOINTS: tuple[str, ...] = ("main_gate", "garage", "perimeter", "backyard")
VEHICLE_TYPES: tuple[str, ...] = ("truck", "car", "van", "motorbike")
NIGHT_START_HOUR: int = 22
NIGHT_END_HOUR: int = 5

# Matching weights & thresholds
MATCH_WEIGHT_TYPE: float = 0.4
MATCH_WEIGHT_COLOUR: float = 0.3
MATCH_WEIGHT_WAYPOINT: float = 0.2
MATCH_WEIGHT_RECENT: float = 0.1
MATCH_UNKNOWN_COLOUR_SCORE: float = 0.15
MATCH_THRESHOLD_SAME: float = 0.8
MATCH_THRESHOLD_POSSIBLE: float = 0.5
MATCH_COLOUR_CONFIDENCE_MIN: float = 0.5
MATCH_VEHICLE_RECENT_MINUTES: int = 30
MATCH_PERSON_MAX_MINUTES: int = 10

# Visit state thresholds
DEPARTED_ABSENT_FRAMES: int = 2
DEPARTED_ABSENT_GAP_S: int = 60

# Alert rule thresholds
LOITERING_SECONDS: int = 120
REPEAT_VISIT_THRESHOLD: int = 3
UNUSUAL_ACTIVITY_SCORE_THRESHOLD: float = 0.7
UNUSUAL_ACTIVITY_RARITY_THRESHOLD: float = 0.8
ALERT_CONFIRMED_MIN_CONFIDENCE: float = 0.7

# Suspicion score weights & caps
SCORE_WEIGHT_RARITY: float = 0.4
SCORE_WEIGHT_DWELL: float = 0.3
SCORE_WEIGHT_VISITS: float = 0.3
SCORE_DWELL_CAP_S: float = 300.0
SCORE_VISITS_CAP: float = 3.0
RARITY_HISTORY_DAYS: int = 14

# Agent Q&A loop
ASK_MAX_STEPS: int = 5
