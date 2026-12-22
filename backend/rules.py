"""Plain-code alert rules (never decided by the model)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from backend import config
from backend.db import Database
from backend.schemas import (
    AlertRecord,
    AlertSeverity,
    AlertStatus,
    DetectionRecord,
    EntityRecord,
    FrameRecord,
)


@dataclass(frozen=True)
class AlertCandidate:
    rule: str
    severity: AlertSeverity
    status: AlertStatus
    reason: str


def is_night(ts: str) -> bool:
    """Return True if local ISO 8601 timestamp hour is in [22:00, 05:00)."""
    dt = datetime.fromisoformat(ts)
    return dt.hour >= config.NIGHT_START_HOUR or dt.hour < config.NIGHT_END_HOUR


def determine_status(confidence: float, match_status: str) -> AlertStatus:
    """Confirmed if detection confidence >= threshold and match is not 'possible'."""
    if confidence >= config.ALERT_CONFIRMED_MIN_CONFIDENCE and match_status != "possible":
        return "confirmed"
    return "possible"


def evaluate_rules(
    entity: EntityRecord,
    detection: DetectionRecord,
    frame: FrameRecord,
    *,
    dwell_s: float = 0.0,
    visits_today: int = 1,
    suspicion_score: float = 0.0,
    rarity: float = 1.0,
    extra_reason: str | None = None,
) -> list[AlertCandidate]:
    """Evaluate all alert rules for a single detection."""
    status = determine_status(detection.confidence, detection.match_status)
    candidates: list[AlertCandidate] = []
    suffix = f" {extra_reason}" if extra_reason else ""

    if detection.match_status == "possible" and detection.match_reason:
        suffix = f" ({detection.match_reason}){suffix}"

    is_vehicle = entity.type in config.VEHICLE_TYPES
    night = is_night(frame.ts)

    # 1. night_person
    if entity.type == "person" and night:
        candidates.append(
            AlertCandidate(
                rule="night_person",
                severity="high",
                status=status,
                reason=f"Person detected at {frame.waypoint} during night hours ({frame.ts}).{suffix}",
            )
        )

    # 2. loitering
    if entity.type == "person" and dwell_s >= config.LOITERING_SECONDS:
        candidates.append(
            AlertCandidate(
                rule="loitering",
                severity="high",
                status=status,
                reason=(
                    f"Person at {frame.waypoint} for {int(dwell_s)}s "
                    f"(>= {config.LOITERING_SECONDS}s).{suffix}"
                ),
            )
        )

    # 3. unknown_vehicle_night
    if is_vehicle and not entity.approved and night:
        candidates.append(
            AlertCandidate(
                rule="unknown_vehicle_night",
                severity="medium",
                status=status,
                reason=(
                    f"Unapproved {entity.colour} {entity.type} detected at "
                    f"{frame.waypoint} during night hours ({frame.ts}).{suffix}"
                ),
            )
        )

    # 4. repeat_visit
    if is_vehicle and visits_today >= config.REPEAT_VISIT_THRESHOLD:
        candidates.append(
            AlertCandidate(
                rule="repeat_visit",
                severity="review",
                status=status,
                reason=(
                    f"Vehicle {entity.id} ({entity.colour} {entity.type}) made "
                    f"visit #{visits_today} today at {frame.waypoint}.{suffix}"
                ),
            )
        )

    # 5. unusual_activity
    approved_rare = is_vehicle and entity.approved and rarity >= config.UNUSUAL_ACTIVITY_RARITY_THRESHOLD
    high_score = suspicion_score >= config.UNUSUAL_ACTIVITY_SCORE_THRESHOLD
    if high_score or approved_rare:
        if approved_rare and not high_score:
            detail = (
                f"Approved {entity.colour} {entity.type} {entity.id} seen at unusual hour "
                f"at {frame.waypoint} (rarity={rarity:.2f})."
            )
        else:
            detail = (
                f"High suspicion score {suspicion_score:.2f} (rarity={rarity:.2f}, "
                f"dwell={int(dwell_s)}s, visits_today={visits_today}) at {frame.waypoint}."
            )
        candidates.append(
            AlertCandidate(
                rule="unusual_activity",
                severity="review",
                status=status,
                reason=f"{detail}{suffix}",
            )
        )

    return candidates


def apply_rules(
    db: Database,
    entity: EntityRecord,
    detection: DetectionRecord,
    frame: FrameRecord,
    *,
    dwell_s: float = 0.0,
    visits_today: int = 1,
    suspicion_score: float = 0.0,
    rarity: float = 1.0,
    extra_reason: str | None = None,
) -> list[AlertRecord]:
    """Evaluate rules and upsert one alert per (rule, entity, day)."""
    candidates = evaluate_rules(
        entity,
        detection,
        frame,
        dwell_s=dwell_s,
        visits_today=visits_today,
        suspicion_score=suspicion_score,
        rarity=rarity,
        extra_reason=extra_reason,
    )
    alerts: list[AlertRecord] = []
    for cand in candidates:
        alert = db.upsert_alert(
            rule=cand.rule,
            entity_id=entity.id,
            severity=cand.severity,
            status=cand.status,
            reason=cand.reason,
            frame_id=frame.id,
            ts=frame.ts,
        )
        alerts.append(alert)
    return alerts
