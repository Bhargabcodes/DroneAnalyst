# Drone Security Analyst Agent

An AI-assisted property security analyst that processes simulated drone patrol frames, tracks entities across visits, raises explainable rule-based alerts, and serves a FastAPI backend + Streamlit dashboard.

## Project Structure

```
backend/      FastAPI app, schemas, SQLite DB, extraction, matching, rules, scoring, agent, config
dashboard/    Streamlit app (calls backend over HTTP using API_URL)
data/         scenarios/*.json, history.json, cache/
tests/        pytest test suite
```

## Local Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and set `GEMINI_API_KEY` (optional for demo playback, which uses `data/cache/`).
3. Run the backend:
   ```bash
   uvicorn backend.main:app --reload --port 8000
   ```
4. Run the dashboard (in another terminal):
   ```bash
   streamlit run dashboard/app.py
   ```
5. Run tests:
   ```bash
   python -m pytest -v
   ```

## Deployment

### Backend on Render
1. Push this repo to GitHub (make sure `.env` is ignored and `data/cache/` demo entries are committed).
2. In Render, create a **New Web Service** connected to the repo.
3. Configure:
   - **Runtime:** Python 3.11+
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
4. Set environment variables in Render:
   - `GEMINI_API_KEY` = your key
   - `GEMINI_MODEL` = `gemini-3.8-flash` (or another valid model ID)
   - `CORS_ORIGINS` = your Streamlit Cloud URL (e.g. `https://your-app.streamlit.app`)
5. On startup, if the SQLite database is empty (for example after an ephemeral disk wipe), the backend automatically loads `data/scenarios/demo.json`.

### Dashboard on Streamlit Community Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io) and deploy a new app from the same GitHub repo.
2. Set **Main file path** to `dashboard/app.py`.
3. Under **Advanced settings → Secrets / Environment variables**, set:
   ```toml
   API_URL = "https://your-render-service.onrender.com"
   ```
4. Deploy. The dashboard communicates exclusively with the backend over HTTP.
