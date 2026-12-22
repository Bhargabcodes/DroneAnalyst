"""Stage 4 tests: image upload, summary endpoint, and plain tool-calling Q&A loop."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend import config
from backend.agent import DroneAgent
from backend.db import Database
from backend.extract import FakeExtractor
from backend.main import create_app
from backend.schemas import FrameInput


def _make_client(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(config, "GEMINI_API_KEY", "")
    ext = FakeExtractor(
        by_frame_id={
            "img001": [
                {
                    "type": "truck",
                    "colour": "white",
                    "colour_confidence": 0.9,
                    "make_model": None,
                    "plate": None,
                    "action": "parked",
                    "confidence": 0.92,
                }
            ],
            "f001": [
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
    app = create_app(db_path=tmp_path / "s4.db", extractor=ext, load_demo_if_empty=False)
    return TestClient(app)


def test_frames_image_multipart_upload(tmp_path, monkeypatch):
    with _make_client(tmp_path, monkeypatch) as client:
        fake_png = b"\x89PNG\r\n\x1a\nfakeimagebytes"
        resp = client.post(
            "/frames/image",
            data={
                "frame_id": "img001",
                "ts": "2026-12-20T15:00:00",
                "waypoint": "garage",
                "altitude_m": "25",
                "lat": "0.0",
                "lon": "0.0",
                "mode": "patrol",
                "description": "white truck parked near garage",
            },
            files={"image": ("gate.png", fake_png, "image/png")},
        )
        assert resp.status_code == 201
        body = resp.json()
        assert body["frame"]["id"] == "img001"
        assert body["frame"]["image_path"] is not None
        assert len(body["detections"]) == 1
        assert (tmp_path / "uploads" / "img001.png").exists()

        # Unsupported extension -> 400 error envelope
        bad = client.post(
            "/frames/image",
            data={"frame_id": "img002", "ts": "2026-12-20T15:01:00", "waypoint": "garage"},
            files={"image": ("notes.txt", b"hello", "text/plain")},
        )
        assert bad.status_code == 400
        assert bad.json()["error"]["code"] == "bad_request"


def test_summary_plain_python_fallback(tmp_path, monkeypatch):
    with _make_client(tmp_path, monkeypatch) as client:
        s_empty = client.get("/summary")
        assert s_empty.status_code == 200
        assert "0 frame(s)" in s_empty.json()["summary"]

        client.post(
            "/frames",
            json={
                "frame_id": "f001",
                "ts": "2026-12-20T00:01:00",
                "waypoint": "main_gate",
                "description": "person in dark jacket at gate",
            },
        )
        s_pop = client.get("/summary")
        assert s_pop.status_code == 200
        text = s_pop.json()["summary"]
        assert "1 frame(s)" in text
        assert "1 alert(s)" in text
        assert "1 high" in text


def test_ask_fallback_cites_frames_and_not_observed(tmp_path, monkeypatch):
    with _make_client(tmp_path, monkeypatch) as client:
        client.post(
            "/frames",
            json={
                "frame_id": "f001",
                "ts": "2026-12-20T00:01:00",
                "waypoint": "main_gate",
                "description": "person in dark jacket at gate",
            },
        )
        r_hit = client.post("/ask", json={"question": "Any person at main_gate?"})
        assert r_hit.status_code == 200
        assert "f001" in r_hit.json()["frame_ids"]
        assert "f001" in r_hit.json()["answer"]

        r_miss = client.post("/ask", json={"question": "Any truck at backyard?"})
        assert r_miss.status_code == 200
        assert r_miss.json()["frame_ids"] == []
        assert "not observed" in r_miss.json()["answer"].lower()

        # Rate limit on /ask
        client.app.state.limiter._hits.clear()  # type: ignore[attr-defined]
        client.app.state.limiter.max_requests = 1  # type: ignore[attr-defined]
        assert client.post("/ask", json={"question": "alerts?"}).status_code == 200
        r_lim = client.post("/ask", json={"question": "alerts?"})
        assert r_lim.status_code == 429
        assert r_lim.json()["error"]["code"] == "rate_limited"


def test_ask_tool_calling_loop_and_max_steps():
    db = Database(":memory:")
    ext = FakeExtractor(
        by_frame_id={
            "f001": [
                {
                    "type": "person",
                    "colour": "dark",
                    "colour_confidence": 0.9,
                    "make_model": None,
                    "plate": None,
                    "action": "standing",
                    "confidence": 0.9,
                }
            ]
        }
    )
    agent = DroneAgent(db, ext, history={})
    agent.process_frame(
        FrameInput(
            frame_id="f001",
            ts="2026-12-20T00:01:00",
            waypoint="main_gate",
            description="person at gate",
        )
    )

    calls = {"n": 0}

    def scripted_step(_messages: list[dict]) -> dict:
        calls["n"] += 1
        if calls["n"] == 1:
            return {"action": "tool", "tool": "search_events", "args": {"waypoint": "main_gate"}}
        if calls["n"] == 2:
            return {"action": "tool", "tool": "list_alerts", "args": {"severity": "high"}}
        return {
            "action": "final",
            "answer": "A person was seen at main_gate triggering a night_person alert (f001).",
            "frame_ids": ["f001", "hallucinated_id"],
        }

    ans = agent.answer_question("What happened at main_gate?", step_fn=scripted_step)
    assert calls["n"] == 3
    # Grounded frame_ids filters out hallucinated IDs.
    assert ans.frame_ids == ["f001"]

    # Infinite tool loop stops strictly at ASK_MAX_STEPS (5).
    loop_calls = {"n": 0}

    def infinite_tool(_messages: list[dict]) -> dict:
        loop_calls["n"] += 1
        return {"action": "tool", "tool": "list_alerts", "args": {}}

    capped = agent.answer_question("Keep checking", step_fn=infinite_tool)
    assert loop_calls["n"] == config.ASK_MAX_STEPS
    assert "f001" in capped.frame_ids
    db.close()
