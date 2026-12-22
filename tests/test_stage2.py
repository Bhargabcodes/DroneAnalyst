"""Stage 2 tests: matching, visit state, scoring, hover loop, caching (Tests 3-13 + extras)."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.agent import DroneAgent
from backend.db import Database
from backend.extract import CachedExtractor, ExtractorError, FakeExtractor
from backend.schemas import ApprovedEntitySeed, ExtractedObject, FrameInput, Scenario


def _frame(
    frame_id: str,
    ts: str,
    waypoint: str = "main_gate",
    mode: str = "patrol",
    description: str = "frame",
) -> FrameInput:
    return FrameInput(
        frame_id=frame_id,
        ts=ts,
        waypoint=waypoint,
        altitude_m=30,
        lat=0.0,
        lon=0.0,
        mode=mode,  # type: ignore[arg-type]
        description=description,
    )


def _obj(
    obj_type: str,
    colour: str = "white",
    colour_confidence: float = 0.9,
    *,
    make_model: str | None = None,
    plate: str | None = None,
    action: str = "parked",
    confidence: float = 0.9,
) -> dict:
    return {
        "type": obj_type,
        "colour": colour,
        "colour_confidence": colour_confidence,
        "make_model": make_model,
        "plate": plate,
        "action": action,
        "confidence": confidence,
    }


def test_3_parked_approved_truck_five_patrols_one_entity_one_visit():
    db = Database(":memory:")
    truck = _obj("truck", "blue", 0.95, plate="OWN123", action="parked")
    frames = [_frame(f"f{i}", f"2026-12-20T10:0{i}:00", "garage") for i in range(1, 6)]
    ext = FakeExtractor(by_frame_id={f.frame_id: [truck] for f in frames})
    agent = DroneAgent(db, ext, history={})
    agent.load_scenario(
        Scenario(
            name="t3",
            approved_entities=[
                ApprovedEntitySeed(
                    id="approved_truck_1",
                    type="truck",
                    colour="blue",
                    colour_confidence=0.95,
                    plate="OWN123",
                )
            ],
            frames=frames,
        )
    )
    for f in frames:
        agent.process_frame(f)

    entities = db.list_entities()
    assert len(entities) == 1
    assert entities[0].id == "approved_truck_1"
    assert entities[0].approved is True
    assert entities[0].visits == 1
    assert entities[0].state == "present"
    db.close()


def test_4_two_identical_white_vans_one_frame_two_entities():
    db = Database(":memory:")
    van = _obj("van", "white", 0.9, action="parked")
    f1 = _frame("f001", "2026-12-20T11:00:00", "perimeter")
    ext = FakeExtractor(by_frame_id={"f001": [van, van]})
    agent = DroneAgent(db, ext, history={})

    res = agent.process_frame(f1)

    assert len(res.detections) == 2
    assert len(db.list_entities()) == 2
    assert res.detections[0].entity_id != res.detections[1].entity_id
    db.close()


def test_5_truck_leaving_then_returns_same_waypoint_two_visits():
    db = Database(":memory:")
    f1 = _frame("f001", "2026-12-20T09:00:00", "main_gate")
    f2 = _frame("f002", "2026-12-20T09:05:00", "main_gate")
    f3 = _frame("f003", "2026-12-20T11:00:00", "main_gate")
    ext = FakeExtractor(
        by_frame_id={
            "f001": [_obj("truck", "red", 0.9, action="arriving")],
            "f002": [_obj("truck", "red", 0.9, action="leaving")],
            "f003": [_obj("truck", "red", 0.9, action="arriving")],
        }
    )
    agent = DroneAgent(db, ext, history={})
    agent.process_frame(f1)
    agent.process_frame(f2)
    assert db.list_entities()[0].state == "departed"

    agent.process_frame(f3)
    entities = db.list_entities()
    assert len(entities) == 1
    assert entities[0].visits == 2
    assert entities[0].state == "present"
    assert db.count_visits_on_day(entities[0].id, "2026-12-20") == 2
    db.close()


def test_6_truck_unseen_for_one_frame_same_visit():
    db = Database(":memory:")
    f1 = _frame("f001", "2026-12-20T12:00:00", "garage")
    f2 = _frame("f002", "2026-12-20T12:01:00", "garage")
    f3 = _frame("f003", "2026-12-20T12:02:00", "garage")
    ext = FakeExtractor(
        by_frame_id={
            "f001": [_obj("truck", "green", 0.9, action="parked")],
            "f002": [],
            "f003": [_obj("truck", "green", 0.9, action="parked")],
        }
    )
    agent = DroneAgent(db, ext, history={})
    agent.process_frame(f1)
    agent.process_frame(f2)
    assert db.list_entities()[0].state == "unobserved"

    agent.process_frame(f3)
    entities = db.list_entities()
    assert len(entities) == 1
    assert entities[0].visits == 1
    assert entities[0].state == "present"
    db.close()


def test_6b_truck_absent_two_frames_60s_apart_becomes_departed():
    db = Database(":memory:")
    f1 = _frame("f001", "2026-12-20T12:00:00", "garage")
    f2 = _frame("f002", "2026-12-20T12:01:00", "garage")
    f3 = _frame("f003", "2026-12-20T12:02:05", "garage")
    f4 = _frame("f004", "2026-12-20T12:05:00", "garage")
    ext = FakeExtractor(
        by_frame_id={
            "f001": [_obj("truck", "green", 0.9, action="parked")],
            "f002": [],
            "f003": [],
            "f004": [_obj("truck", "green", 0.9, action="arriving")],
        }
    )
    agent = DroneAgent(db, ext, history={})
    agent.process_frame(f1)
    agent.process_frame(f2)
    assert db.list_entities()[0].state == "unobserved"
    agent.process_frame(f3)
    assert db.list_entities()[0].state == "departed"
    agent.process_frame(f4)
    assert db.list_entities()[0].visits == 2
    db.close()


def test_7_uncertain_night_colour_match_is_possible():
    """When not uniquely present at the same waypoint, uncertain colour yields 'possible'."""
    db = Database(":memory:")
    f1 = _frame("f001", "2026-12-20T23:00:00", "main_gate")
    f2 = _frame("f002", "2026-12-20T23:05:00", "garage")
    ext = FakeExtractor(
        by_frame_id={
            "f001": [_obj("car", "black", 0.85, action="passing")],
            "f002": [_obj("car", "unknown", 0.3, action="parked")],
        }
    )
    agent = DroneAgent(db, ext, history={})
    agent.process_frame(f1)
    res2 = agent.process_frame(f2)

    assert res2.detections[0].match_status == "possible"
    assert res2.detections[0].match_reason is not None
    assert "e001" in res2.detections[0].match_reason
    # Separate entity created on possible match.
    assert len(db.list_entities()) == 2
    # Empty follow-up triggers human check recommendation.
    assert any("human check" in r.lower() for r in res2.recommendations)
    db.close()


def test_8_person_passing_by_day_no_loitering_alert():
    db = Database(":memory:")
    f1 = _frame("f001", "2026-12-20T14:00:00", "main_gate")
    ext = FakeExtractor(
        by_frame_id={
            "f001": [_obj("person", "red", 0.85, action="passing")],
        }
    )
    agent = DroneAgent(db, ext, history={})
    agent.process_frame(f1)

    alerts = db.list_alerts()
    assert all(a.rule != "loitering" for a in alerts)
    assert all(a.rule != "night_person" for a in alerts)
    db.close()


def test_9_person_there_150s_hover_requested_and_loitering_alert():
    db = Database(":memory:")
    f1 = _frame("f001", "2026-12-20T14:00:00", "main_gate")
    f2 = _frame("f002", "2026-12-20T14:02:30", "main_gate")
    hover_f = _frame("h001", "2026-12-20T14:00:20", "main_gate", mode="hover")
    ext = FakeExtractor(
        by_frame_id={
            "f001": [_obj("person", "blue", 0.85, action="standing")],
            "h001": [_obj("person", "blue", 0.9, action="standing")],
            "f002": [_obj("person", "blue", 0.85, action="standing")],
        }
    )
    agent = DroneAgent(db, ext, history={}, follow_ups={"main_gate": [hover_f]})
    res1 = agent.process_frame(f1)
    assert agent.hover_log == ["main_gate"]
    assert len(res1.hover_frames) == 1
    assert res1.hover_frames[0].id == "h001"
    # Hover consumed once; hover frame does not request another hover.
    assert "main_gate" not in agent.follow_ups

    agent.process_frame(f2)
    assert agent.hover_log == ["main_gate"]
    loiter_alerts = [a for a in db.list_alerts() if a.rule == "loitering"]
    assert len(loiter_alerts) == 1
    assert loiter_alerts[0].severity == "high"
    assert loiter_alerts[0].status == "confirmed"
    assert "f002" in loiter_alerts[0].evidence_frame_ids
    db.close()


def test_10_approved_vehicle_unusual_hour_review_alert():
    db = Database(":memory:")
    history = {"approved_truck_1": {"garage": {"3": 1}}}  # rarity = 1 - 1/14 = 0.9286
    f1 = _frame("f001", "2026-12-20T03:05:00", "garage")
    ext = FakeExtractor(
        by_frame_id={"f001": [_obj("truck", "blue", 0.95, plate="OWN123", action="arriving")]}
    )
    agent = DroneAgent(db, ext, history=history)
    agent.load_scenario(
        Scenario(
            name="t10",
            approved_entities=[
                ApprovedEntitySeed(
                    id="approved_truck_1",
                    type="truck",
                    colour="blue",
                    colour_confidence=0.95,
                    plate="OWN123",
                )
            ],
            frames=[f1],
        )
    )
    agent.process_frame(f1)

    alerts = [a for a in db.list_alerts() if a.rule == "unusual_activity"]
    assert len(alerts) == 1
    assert alerts[0].severity == "review"
    assert alerts[0].entity_id == "approved_truck_1"
    db.close()


def test_11_same_stranger_several_nights_still_alerts():
    db = Database(":memory:")
    f1 = _frame("f001", "2026-12-20T00:30:00", "main_gate")
    f2 = _frame("f002", "2026-12-21T00:30:00", "main_gate")
    ext = FakeExtractor(
        by_frame_id={
            "f001": [_obj("car", "silver", 0.9, plate="STR999", action="arriving")],
            "f002": [_obj("car", "silver", 0.9, plate="STR999", action="arriving")],
        }
    )
    agent = DroneAgent(db, ext, history={})
    agent.process_frame(f1)
    agent.process_frame(f2)

    assert len(db.list_entities()) == 1  # matched by plate across nights
    night_alerts = [a for a in db.list_alerts() if a.rule == "unknown_vehicle_night"]
    assert len(night_alerts) == 2  # one per day
    db.close()


def test_12_model_api_down_uses_cache_or_raises_clear_error(tmp_path: Path):
    f1 = _frame("f001", "2026-12-20T00:01:00", "main_gate", description="person at gate")
    f2 = _frame("f002", "2026-12-20T00:02:00", "garage", description="uncached frame")

    good = FakeExtractor(by_frame_id={"f001": [_obj("person", "dark", 0.8, action="standing")]})
    cached_ok = CachedExtractor(good, model="gemini-3.8-flash", cache_dir=tmp_path)
    first = cached_ok.extract(f1)
    assert len(first) == 1

    class FailingExtractor:
        def extract(self, frame: FrameInput) -> list[ExtractedObject]:
            raise RuntimeError("API 503 unavailable")

    cached_down = CachedExtractor(FailingExtractor(), model="gemini-3.8-flash", cache_dir=tmp_path)
    # Cached frame succeeds from disk cache.
    fallback = cached_down.extract(f1)
    assert len(fallback) == 1
    assert fallback[0].type == "person"

    # Uncached frame raises clear ExtractorError.
    with pytest.raises(ExtractorError, match="no cached result"):
        cached_down.extract(f2)


def test_13_repeated_evidence_updates_one_alert_no_duplicate():
    db = Database(":memory:")
    f1 = _frame("f001", "2026-12-20T00:01:00", "main_gate")
    f2 = _frame("f002", "2026-12-20T00:02:00", "main_gate")
    ext = FakeExtractor(
        by_frame_id={
            "f001": [_obj("person", "black", 0.9, action="standing", confidence=0.9)],
            "f002": [_obj("person", "black", 0.9, action="standing", confidence=0.6)],
        }
    )
    agent = DroneAgent(db, ext, history={})
    agent.process_frame(f1)
    agent.process_frame(f2)

    night_alerts = [a for a in db.list_alerts() if a.rule == "night_person"]
    assert len(night_alerts) == 1
    assert night_alerts[0].evidence_frame_ids == ["f001", "f002"]
    # Already-confirmed alert is not downgraded by a later lower-confidence frame.
    assert night_alerts[0].status == "confirmed"
    db.close()


def test_extra_parked_truck_at_night_unclear_colour():
    """Unique present truck at same waypoint matches 'same' without overwriting confident colour."""
    db = Database(":memory:")
    f1 = _frame("f001", "2026-12-20T21:00:00", "garage")
    f2 = _frame("f002", "2026-12-20T23:00:00", "garage")
    ext = FakeExtractor(
        by_frame_id={
            "f001": [_obj("truck", "blue", 0.95, plate="OWN123", action="parked")],
            "f002": [_obj("truck", "unknown", 0.2, action="parked")],
        }
    )
    agent = DroneAgent(db, ext, history={})
    agent.process_frame(f1)
    res2 = agent.process_frame(f2)

    assert res2.detections[0].match_status == "same"
    entities = db.list_entities()
    assert len(entities) == 1
    assert entities[0].visits == 1
    # Confident colour must NOT be overwritten by uncertain colour.
    assert entities[0].colour == "blue"
    assert entities[0].colour_confidence == 0.95
    db.close()


def test_extra_night_loiterer_unclear_colour():
    """Night loiterer with unclear colour still matches same person within 10 min and alerts."""
    db = Database(":memory:")
    f1 = _frame("f001", "2026-12-20T01:00:00", "main_gate")
    f2 = _frame("f002", "2026-12-20T01:02:30", "main_gate")
    ext = FakeExtractor(
        by_frame_id={
            "f001": [_obj("person", "dark", 0.85, action="standing")],
            "f002": [_obj("person", "unknown", 0.25, action="standing")],
        }
    )
    agent = DroneAgent(db, ext, history={})
    agent.process_frame(f1)
    res2 = agent.process_frame(f2)

    assert res2.detections[0].match_status == "same"
    entities = db.list_entities()
    assert len(entities) == 1
    assert entities[0].colour == "dark"
    assert entities[0].colour_confidence == 0.85
    rules = {a.rule for a in db.list_alerts()}
    assert "night_person" in rules
    assert "loitering" in rules
    db.close()
