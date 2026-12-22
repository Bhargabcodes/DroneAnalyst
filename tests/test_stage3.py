"""Stage 3 tests: FastAPI endpoints, error envelopes, rate limiting, and demo cache startup."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.extract import CachedExtractor, FakeExtractor, GeminiExtractor
from backend.main import create_app
from backend.schemas import FrameInput


def _make_client(tmp_path, *, load_demo: bool = False):
    ext = FakeExtractor(
        by_frame_id={
            "f001": [
                {
                    "type": "truck",
                    "colour": "red",
                    "colour_confidence": 0.9,
                    "make_model": None,
                    "plate": None,
                    "action": "arriving",
                    "confidence": 0.9,
                }
            ],
            "f002": [
                {
                    "type": "person",
                    "colour": "dark",
                    "colour_confidence": 0.85,
                    "make_model": None,
                    "plate": None,
                    "action": "standing",
                    "confidence": 0.9,
                }
            ],
        }
    )
    app = create_app(
        db_path=tmp_path / "test.db",
        extractor=ext,
        load_demo_if_empty=load_demo,
    )
    return TestClient(app)


def test_health_and_scenarios(tmp_path):
    with _make_client(tmp_path) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

        sc = client.get("/scenarios")
        assert sc.status_code == 200
        assert "demo" in sc.json()


def test_demo_auto_loads_from_cache_without_api_key(tmp_path):
    ext = CachedExtractor(GeminiExtractor(api_key=""))  # no key; relies on data/cache
    app = create_app(db_path=tmp_path / "demo.db", extractor=ext, load_demo_if_empty=True)
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["frames"] == 6  # 5 demo frames + 1 hover follow-up

        alerts = client.get("/alerts").json()
        rules = {a["rule"] for a in alerts}
        assert "night_person" in rules
        assert "loitering" in rules
        assert "unusual_activity" in rules

        entities = client.get("/entities").json()
        # approved_truck_1 + 1 person + 2 identical white vans = 4 entities
        assert len(entities) == 4


def test_ingest_search_entity_approve_and_alert_ack(tmp_path):
    with _make_client(tmp_path) as client:
        # Ingest truck
        r1 = client.post(
            "/frames",
            json={
                "frame_id": "f001",
                "ts": "2026-12-20T14:00:00",
                "waypoint": "garage",
                "altitude_m": 30,
                "lat": 0.0,
                "lon": 0.0,
                "mode": "patrol",
                "description": "red truck arriving",
            },
        )
        assert r1.status_code == 201
        ent_id = r1.json()["detections"][0]["entity_id"]

        # Duplicate frame -> 409 error envelope
        dup = client.post(
            "/frames",
            json={
                "frame_id": "f001",
                "ts": "2026-12-20T14:00:00",
                "waypoint": "garage",
                "description": "dup",
            },
        )
        assert dup.status_code == 409
        assert "error" in dup.json()
        assert dup.json()["error"]["code"] == "conflict"

        # Filter search
        trucks = client.get("/frames", params={"object": "truck", "waypoint": "garage"})
        assert trucks.status_code == 200
        assert [f["id"] for f in trucks.json()] == ["f001"]

        # Frame detail
        detail = client.get("/frames/f001")
        assert detail.status_code == 200
        assert len(detail.json()["detections"]) == 1

        # Missing frame -> 404 error envelope
        missing = client.get("/frames/nope")
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "not_found"

        # Approve entity
        app_res = client.post(f"/entities/{ent_id}/approve")
        assert app_res.status_code == 200
        assert app_res.json()["approved"] is True

        # Entity detail
        ed = client.get(f"/entities/{ent_id}")
        assert ed.status_code == 200
        assert len(ed.json()["detections"]) == 1

        # Ingest night person -> alert -> acknowledge
        r2 = client.post(
            "/frames",
            json={
                "frame_id": "f002",
                "ts": "2026-12-20T00:01:00",
                "waypoint": "main_gate",
                "description": "person at gate",
            },
        )
        assert r2.status_code == 201
        alerts = client.get("/alerts", params={"severity": "high"}).json()
        assert len(alerts) == 1
        alert_id = alerts[0]["id"]

        patched = client.patch(f"/alerts/{alert_id}", json={"acknowledged": True})
        assert patched.status_code == 200
        assert patched.json()["acknowledged"] is True

        # Reset
        reset = client.post("/reset")
        assert reset.status_code == 200
        assert client.get("/frames").json() == []


def test_rate_limit_enforced(tmp_path):
    with _make_client(tmp_path) as client:
        client.app.state.limiter.max_requests = 2  # type: ignore[attr-defined]
        assert client.post("/frames", json={"frame_id": "r1", "ts": "2026-12-20T10:00:00", "waypoint": "garage", "description": "a"}).status_code == 201
        assert client.post("/frames", json={"frame_id": "r2", "ts": "2026-12-20T10:01:00", "waypoint": "garage", "description": "b"}).status_code == 201
        r3 = client.post("/frames", json={"frame_id": "r3", "ts": "2026-12-20T10:02:00", "waypoint": "garage", "description": "c"})
        assert r3.status_code == 429
        assert r3.json()["error"]["code"] == "rate_limited"
