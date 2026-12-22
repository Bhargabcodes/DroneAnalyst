# Drone Security Analyst Agent

An agentic property-security prototype that processes drone patrol frames and demo video clips, tracks people and vehicles across visits, raises explainable rule-based alerts, and answers follow-up questions with frame citations.

Built for the **FlytBase Hiring Assignment: Agentic AI Engineer**.

## What It Does
- **Video Feed → Text → Agent:** Samples keyframes from a drone clip with `ffmpeg`, converts each frame into a plain-English description + Pydantic-validated object list via **server-side Gemini (`gemini-2.5-flash`)** (cached by SHA-256 hash), and feeds them directly into the agent. Also supports an optional lightweight local **YOLOv8n ONNX** mode (`VISION_PROVIDER=yolo`).
- **Cross-Visit Entity Memory:** Tracks vehicles and people across frames with `present` / `unobserved` / `departed` visit states, plate matching, a 10-minute hard gate for people, a unique-present-entity rule for dim night frames, and safe attribute merging (never overwrites confident attributes with uncertain ones).
- **Explainable Rule-Based Alerts:** Plain Python rules (never decided by the LLM):
  - `night_person` (`high`): person seen between `22:00` and `05:00`
  - `loitering` (`high`): same person at same waypoint for `≥ 120s`
  - `unknown_vehicle_night` (`medium`): unapproved vehicle at night
  - `repeat_visit` (`review`): vehicle's 3rd visit in a day
  - `unusual_activity` (`review`): suspicion score `≥ 0.7`, or approved vehicle with rarity `≥ 0.8`
- **Active Hover Loop:** Requests `request_hover(waypoint)` (at most once per entity per visit) when a person is seen or a match is `possible`; recommends a human check when no follow-up frames return.
- **One-Sentence Summary & Grounded Q&A:** `GET /summary` summarizes the run from DB stats, and `POST /ask` runs a plain tool-calling loop (max 5 steps) over `search_events`, `get_entity_history`, and `list_alerts` — citing frame IDs and responding `"not observed"` when there is no data.
- **Streamlit Dashboard:** HTTP-only UI (`API_URL`) with **Video Feed**, **Replay**, **Alerts**, **Search**, **Entities**, and **Ask** tabs.

## Architecture

```mermaid
flowchart LR
    V["Video (.mp4) / Frames / Images"] --> F["ffmpeg Keyframe Sampler"]
    F --> E["Vision Extractor<br/>(Gemini 2.5 Flash or optional YOLO ONNX)"]
    E --> C["SHA-256 Disk Cache<br/>data/cache/"]
    C --> M["Entity Matcher<br/>(match.py)"]
    M --> S["Visit State & Dwell<br/>(agent.py)"]
    S --> R["Rarity & Suspicion Score<br/>(score.py)"]
    R --> A["Explainable Alert Rules<br/>(rules.py)"]
    A --> DB[("SQLite DB")]
    S --> H["Hover Follow-up Loop"]
    DB --> API["FastAPI Backend"]
    API --> UI["Streamlit Dashboard"]
```

## Project Structure

```text
backend/
  main.py       FastAPI routes, CORS, rate limiter, error envelopes
  agent.py      Per-frame pipeline, visit state, hover loop, summary, Q&A tool loop
  extract.py    GeminiExtractor, CachedExtractor, FakeExtractor
  video.py      ffmpeg frame sampling + video-to-agent pipeline
  yolo.py       Optional local YOLOv8n ONNX detector (onnxruntime)
  match.py      Plate check, 10-min person gate, unique-present rule, scoring
  rules.py      Deterministic alert rules (never LLM-decided)
  score.py      14-day rarity lookup + suspicion score
  db.py         SQLite storage (frames, entities, detections, alerts)
  schemas.py    Pydantic v2 models
  config.py     All thresholds, weights, paths, and .env loading
dashboard/
  app.py        Streamlit dashboard (HTTP-only via API_URL)
data/
  scenarios/    demo.json (auto-loads on empty DB startup)
  videos/       Demo_drone__feed.mp4, demo_patrol.mp4
  cache/        Pre-seeded extraction cache (works offline / without API quota)
  history.json  Simulated 14-day approved-entity history
tests/          32 pytest tests (zero network calls)
```

## API Endpoints

| Method & Path | Purpose |
|---|---|
| `GET /health` | Service status, active model, frame count |
| `GET /videos` | List demo video clips in `data/videos/` |
| `POST /videos/process` | Sample video (`demo_name` or upload), convert to text + objects, run agent |
| `GET /scenarios` | List scenario files |
| `POST /scenarios/{name}/run` | Reset DB and replay scenario |
| `POST /reset` | Clear database tables |
| `POST /frames` | Ingest one text frame |
| `POST /frames/image` | Multipart image (`jpg`/`png`/`webp`) + telemetry |
| `GET /frames` | Search frames (`object`, `waypoint`, `from`, `to`, `mode`, `limit`, `offset`) |
| `GET /frames/{id}` | Frame details with detections |
| `GET /entities`, `GET /entities/{id}` | List entities / detail with history |
| `POST /entities/{id}/approve` | Mark entity as owner-approved |
| `GET /alerts` | List alerts (filter by `severity`, `status`) |
| `PATCH /alerts/{id}` | Acknowledge alert (`{"acknowledged": true}`) |
| `GET /summary` | One-sentence summary (Gemini with plain-Python fallback) |
| `POST /ask` | Tool-calling Q&A citing frame IDs (`{"question": "..."}`) |

## Local Setup

1. Install dependencies (Python 3.11+, requires `ffmpeg` on `PATH` for video processing):
   ```bash
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and add your key:
   ```env
   GEMINI_API_KEY=your_key_here
   GEMINI_MODEL=gemini-2.5-flash
   VISION_PROVIDER=gemini
   ```
3. Start the backend:
   ```bash
   uvicorn backend.main:app --host 127.0.0.1 --port 8000
   ```
4. Start the dashboard (in a second terminal):
   ```bash
   streamlit run dashboard/app.py
   ```
5. Run the test suite:
   ```bash
   python -m pytest -v
   ```

> **Optional local YOLO mode:** Install `onnxruntime` and place `yolov8n.onnx` at `data/models/yolov8n.onnx`, then set `VISION_PROVIDER=yolo` (or select `yolo` in the Video Feed tab).

## Deployment

### Backend on Render
1. Push this repository to GitHub (`.env`, `*.db`, `data/uploads/`, and `data/models/` are gitignored; `data/cache/` and `data/videos/` are committed).
2. Create a **New Web Service** on Render connected to the repo.
3. Configure:
   - **Runtime:** Python 3.11+
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
4. Set environment variables:
   - `GEMINI_API_KEY` = your Gemini API key
   - `GEMINI_MODEL` = `gemini-2.5-flash`
   - `VISION_PROVIDER` = `gemini`
   - `CORS_ORIGINS` = `https://<your-app>.streamlit.app`
5. If the ephemeral disk resets, `data/scenarios/demo.json` auto-loads from `data/cache/` on startup.

### Dashboard on Streamlit Community Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io) and create a new app from the same GitHub repo.
2. Set **Main file path** to `dashboard/app.py`.
3. Under **Advanced settings → Secrets / Environment variables**, set:
   ```toml
   API_URL = "https://<your-render-service>.onrender.com"
   ```
4. Deploy, then add your live `.streamlit.app` URL to `CORS_ORIGINS` on Render.

## Key Engineering Lessons
- **Cache-first lookup:** Checking disk cache before calling the LLM avoids waiting on retries during `503` spikes.
- **Short timeouts + graceful fallbacks:** `/summary` and `/ask` fall back cleanly to deterministic Python when Gemini is slow or unavailable.
- **Separate LLM perception from rule evaluation:** All alert rules run in deterministic Python with full test coverage (`32/32` passing, no network required).
- **Real-world OCR edge case:** On blurry night footage, Gemini occasionally read slightly different plate strings on the same van, causing a strict plate-mismatch split — a natural next step is fuzzy OCR / confidence gating on plate conflicts.
