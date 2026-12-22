"""Suspicion scoring and 14-day waypoint/hour rarity lookup."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from backend import config
from backend.schemas import EntityRecord


def load_history(path: str | Path | None = None) -> dict:
    """Load simulated 14-day sighting history from JSON."""
    target = Path(path if path is not None else config.HISTORY_PATH)
    if not target.exists():
        return {}
    return json.loads(target.read_text(encoding="utf-8"))


def compute_rarity(
    entity: EntityRecord,
    waypoint: str,
    ts: str,
    history: dict | None = None,
) -> float:
    """Compute rarity in [0, 1]. Unapproved entities always have rarity 1.0."""
    if not entity.approved:
        return 1.0

    data = history or {}
    hour = str(datetime.fromisoformat(ts).hour)
    entity_hist = data.get(entity.id, {})
    wp_hist = entity_hist.get(waypoint, {})
    days_seen = float(wp_hist.get(hour, 0))
    days_seen = max(0.0, min(days_seen, float(config.RARITY_HISTORY_DAYS)))
    return round(1.0 - (days_seen / float(config.RARITY_HISTORY_DAYS)), 4)


def compute_suspicion_score(rarity: float, dwell_s: float, visits_today: int) -> float:
    """Compute suspicion score: 0.4*rarity + 0.3*min(dwell_s/300,1) + 0.3*min(visits_today/3,1)."""
    dwell_term = min(max(dwell_s, 0.0) / config.SCORE_DWELL_CAP_S, 1.0)
    visits_term = min(max(float(visits_today), 0.0) / config.SCORE_VISITS_CAP, 1.0)
    score = (
        config.SCORE_WEIGHT_RARITY * rarity
        + config.SCORE_WEIGHT_DWELL * dwell_term
        + config.SCORE_WEIGHT_VISITS * visits_term
    )
    return round(score, 4)
