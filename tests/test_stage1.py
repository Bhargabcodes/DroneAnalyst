"""Stage 1 tests: schemas, database, fake extractor, and alert rules (Tests 1 and 2)."""

from __future__ import annotations

from backend.db import Database
from backend.extract import FakeExtractor
from backend.rules import apply_rules
from backend.schemas import FrameInput


def _ingest_simple(db: Database, extractor: FakeExtractor, frame_input: FrameInput):
    """Minimal Stage 1 ingest helper (full matching & agent loop come in Stage 2)."""
    frame = db.insert_frame(frame_input)
    objects = extractor.extract(frame_input)
    alerts = []
    for idx, obj in enumerate(objects, start=1):
        entity_id = f"e_{frame.id}_{idx}"
        entity = db.insert_entity(
            entity_id=entity_id,
            entity_type=obj.type,
            colour=obj.colour,
            colour_confidence=obj.colour_confidence,
            make_model=obj.make_model,
            plate=obj.plate,
            approved=False,
            state="present",
            visits=1,
            first_seen=frame.ts,
            last_seen=frame.ts,
            last_waypoint=frame.waypoint,
        )
        detection = db.insert_detection(
            frame_id=frame.id,
            entity_id=entity.id,
            action=obj.action,
            confidence=obj.confidence,
            match_status="new",
            match_score=0.0,
            match_reason=None,
            visit_number=1,
        )
        alerts.extend(apply_rules(db, entity, detection, frame))
    return frame, alerts


def test_1_truck_logged_and_searchable():
    db = Database(":memory:")
    extractor = FakeExtractor(
        by_frame_id={
            "f001": [
                {
                    "type": "truck",
                    "colour": "blue",
                    "colour_confidence": 0.9,
                    "make_model": None,
                    "plate": None,
                    "action": "parked",
                    "confidence": 0.92,
                }
            ]
        }
    )
    frame_in = FrameInput(
        frame_id="f001",
        ts="2026-12-20T14:00:00",
        waypoint="garage",
        altitude_m=30,
        lat=0.0,
        lon=0.0,
        mode="patrol",
        description="blue truck parked by garage",
    )

    _ingest_simple(db, extractor, frame_in)

    results = db.list_frames(object_type="truck")
    assert len(results) == 1
    assert results[0].id == "f001"
    assert results[0].waypoint == "garage"
    assert results[0].ts == "2026-12-20T14:00:00"
    assert db.list_alerts() == []
    db.close()


def test_2_person_at_0001_raises_night_person():
    db = Database(":memory:")
    extractor = FakeExtractor(
        by_frame_id={
            "f001": [
                {
                    "type": "person",
                    "colour": "dark",
                    "colour_confidence": 0.8,
                    "make_model": None,
                    "plate": None,
                    "action": "standing",
                    "confidence": 0.9,
                }
            ]
        }
    )
    frame_in = FrameInput(
        frame_id="f001",
        ts="2026-12-20T00:01:00",
        waypoint="main_gate",
        altitude_m=30,
        lat=0.0,
        lon=0.0,
        mode="patrol",
        description="person in dark jacket standing at gate",
    )

    _ingest_simple(db, extractor, frame_in)

    alerts = db.list_alerts()
    assert len(alerts) == 1
    alert = alerts[0]
    assert alert.rule == "night_person"
    assert alert.severity == "high"
    assert alert.status == "confirmed"
    assert alert.evidence_frame_ids == ["f001"]
    assert alert.acknowledged is False
    db.close()
