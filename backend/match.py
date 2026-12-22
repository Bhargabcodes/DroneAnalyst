"""Entity matching logic with plate checks, unique-present rule, and weighted scoring."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from backend import config
from backend.schemas import EntityRecord, ExtractedObject, FrameRecord, MatchStatus


@dataclass(frozen=True)
class MatchResult:
    entity_id: str | None
    status: MatchStatus
    score: float
    reason: str | None = None
    candidate_id: str | None = None


def _norm_plate(plate: str | None) -> str | None:
    if not plate:
        return None
    cleaned = "".join(ch for ch in plate.upper() if ch.isalnum())
    return cleaned or None


def _norm_colour(colour: str | None) -> str:
    if not colour:
        return "unknown"
    cleaned = colour.strip().lower()
    return cleaned or "unknown"


def _is_unknown_colour(colour: str | None) -> bool:
    return _norm_colour(colour) in ("unknown", "unclear", "none", "n/a")


def _minutes_between(ts1: str, ts2: str) -> float:
    dt1 = datetime.fromisoformat(ts1)
    dt2 = datetime.fromisoformat(ts2)
    return abs((dt2 - dt1).total_seconds()) / 60.0


def _score_candidate(entity: EntityRecord, obj: ExtractedObject, frame: FrameRecord) -> float:
    score = config.MATCH_WEIGHT_TYPE  # same type guaranteed by caller

    ent_col = _norm_colour(entity.colour)
    obj_col = _norm_colour(obj.colour)
    if _is_unknown_colour(ent_col) or _is_unknown_colour(obj_col):
        score += config.MATCH_UNKNOWN_COLOUR_SCORE
    elif ent_col == obj_col:
        score += config.MATCH_WEIGHT_COLOUR

    if entity.last_waypoint and entity.last_waypoint == frame.waypoint:
        score += config.MATCH_WEIGHT_WAYPOINT

    if entity.last_seen and _minutes_between(entity.last_seen, frame.ts) <= config.MATCH_VEHICLE_RECENT_MINUTES:
        score += config.MATCH_WEIGHT_RECENT

    return round(score, 4)


def _has_confident_colour_conflict(entity: EntityRecord, obj: ExtractedObject) -> bool:
    ent_col = _norm_colour(entity.colour)
    obj_col = _norm_colour(obj.colour)
    if _is_unknown_colour(ent_col) or _is_unknown_colour(obj_col):
        return False
    ent_conf = entity.colour_confidence >= config.MATCH_COLOUR_CONFIDENCE_MIN
    obj_conf = obj.colour_confidence >= config.MATCH_COLOUR_CONFIDENCE_MIN
    return ent_conf and obj_conf and ent_col != obj_col


def match_detection(
    obj: ExtractedObject,
    frame: FrameRecord,
    entities: list[EntityRecord],
    exclude_entity_ids: set[str] | None = None,
) -> MatchResult:
    """Match an extracted object against existing entities."""
    excluded = exclude_entity_ids or set()
    obj_plate = _norm_plate(obj.plate)

    # Filter eligible candidates: not same frame, same type, person 10-min hard gate.
    eligible: list[EntityRecord] = []
    for ent in entities:
        if ent.id in excluded:
            continue
        if ent.type != obj.type:
            continue
        if obj.type == "person":
            if not ent.last_seen:
                continue
            if _minutes_between(ent.last_seen, frame.ts) > config.MATCH_PERSON_MAX_MINUTES:
                continue
        eligible.append(ent)

    if not eligible:
        return MatchResult(entity_id=None, status="new", score=0.0)

    # 1. Readable plate check (overrides low colour confidence).
    if obj_plate is not None:
        plate_matches = [ent for ent in eligible if _norm_plate(ent.plate) == obj_plate]
        if plate_matches:
            best = plate_matches[0]
            return MatchResult(
                entity_id=best.id,
                status="same",
                score=1.0,
                reason=f"Matched readable plate {obj_plate}",
            )
        # Disqualify candidates with a different readable plate.
        eligible = [
            ent
            for ent in eligible
            if _norm_plate(ent.plate) is None or _norm_plate(ent.plate) == obj_plate
        ]
        if not eligible:
            return MatchResult(entity_id=None, status="new", score=0.0)

    # 2. Unique present entity of same type at same waypoint (no confident colour/plate conflict).
    present_same_wp = [
        ent
        for ent in eligible
        if ent.state == "present" and ent.last_waypoint == frame.waypoint
    ]
    if len(present_same_wp) == 1:
        sole = present_same_wp[0]
        if not _has_confident_colour_conflict(sole, obj):
            score = max(_score_candidate(sole, obj, frame), config.MATCH_THRESHOLD_SAME)
            return MatchResult(
                entity_id=sole.id,
                status="same",
                score=round(score, 4),
                reason=f"Unique present {sole.type} at {frame.waypoint} with no conflicting attributes",
            )

    # 3. Weighted scoring across remaining eligible candidates.
    best_ent: EntityRecord | None = None
    best_score = -1.0
    for ent in eligible:
        s = _score_candidate(ent, obj, frame)
        if s > best_score:
            best_score = s
            best_ent = ent

    if best_ent is None or best_score < config.MATCH_THRESHOLD_POSSIBLE:
        return MatchResult(entity_id=None, status="new", score=max(best_score, 0.0))

    status: MatchStatus = (
        "same" if best_score >= config.MATCH_THRESHOLD_SAME else "possible"
    )
    # Low colour confidence caps weighted match at 'possible'.
    if obj.colour_confidence < config.MATCH_COLOUR_CONFIDENCE_MIN and status == "same":
        status = "possible"
        reason = (
            f"Candidate {best_ent.id} (score={best_score:.2f}), capped to possible "
            f"due to low colour confidence ({obj.colour_confidence:.2f})"
        )
        return MatchResult(
            entity_id=None,
            status="possible",
            score=best_score,
            reason=reason,
            candidate_id=best_ent.id,
        )

    if status == "same":
        return MatchResult(
            entity_id=best_ent.id,
            status="same",
            score=best_score,
            reason=f"Matched {best_ent.id} (score={best_score:.2f})",
        )

    return MatchResult(
        entity_id=None,
        status="possible",
        score=best_score,
        reason=f"Possible match to candidate {best_ent.id} (score={best_score:.2f})",
        candidate_id=best_ent.id,
    )


def merge_attributes(entity: EntityRecord, obj: ExtractedObject) -> dict[str, object]:
    """Return attribute updates without overwriting confident attributes with uncertain ones."""
    updates: dict[str, object] = {}

    obj_col = _norm_colour(obj.colour)
    ent_col = _norm_colour(entity.colour)
    if not _is_unknown_colour(obj_col) and obj.colour_confidence >= config.MATCH_COLOUR_CONFIDENCE_MIN:
        ent_is_weak = (
            _is_unknown_colour(ent_col)
            or entity.colour_confidence < config.MATCH_COLOUR_CONFIDENCE_MIN
        )
        if ent_is_weak or obj.colour_confidence > entity.colour_confidence:
            updates["colour"] = obj_col
            updates["colour_confidence"] = obj.colour_confidence

    if obj.make_model and not entity.make_model:
        updates["make_model"] = obj.make_model

    if obj.plate and not entity.plate:
        updates["plate"] = obj.plate

    return updates
