"""FastAPI backend for the Drone Security Analyst Agent."""

from __future__ import annotations

import json
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend import config
from backend.agent import DroneAgent
from backend.db import Database
from backend.extract import CachedExtractor, Extractor, ExtractorError, build_default_extractor
from backend.schemas import (
    AlertPatchRequest,
    AlertRecord,
    AskRequest,
    AskResponse,
    EntityDetailResponse,
    EntityRecord,
    FrameDetail,
    FrameInput,
    FrameMode,
    FrameRecord,
    IngestResponse,
    Scenario,
    SummaryResponse,
)
from backend.video import ALLOWED_VIDEO_EXTS, list_demo_videos, process_video_into_agent


class _RateLimiter:
    """Simple in-memory sliding-window rate limiter."""

    def __init__(self, max_requests: int, window_s: int) -> None:
        self.max_requests = max_requests
        self.window_s = window_s
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> bool:
        now = time.monotonic()
        bucket = self._hits[key]
        cutoff = now - self.window_s
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= self.max_requests:
            return False
        bucket.append(now)
        return True


def _error_response(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message}},
    )


def _list_scenario_names(scenarios_dir: Path) -> list[str]:
    if not scenarios_dir.exists():
        return []
    return sorted(p.stem for p in scenarios_dir.glob("*.json"))


def _load_scenario(scenarios_dir: Path, name: str) -> Scenario:
    path = scenarios_dir / f"{name}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Scenario '{name}' not found.")
    data = json.loads(path.read_text(encoding="utf-8"))
    scenario = Scenario.model_validate(data)
    if not scenario.name:
        scenario.name = name
    return scenario


def create_app(
    *,
    db_path: str | Path | None = None,
    extractor: Extractor | None = None,
    scenarios_dir: str | Path | None = None,
    load_demo_if_empty: bool = True,
) -> FastAPI:
    db = Database(db_path=db_path)
    ext: Extractor = extractor if extractor is not None else build_default_extractor()
    agent = DroneAgent(db, ext)
    scen_dir = Path(scenarios_dir if scenarios_dir is not None else config.SCENARIOS_DIR)
    limiter = _RateLimiter(config.RATE_LIMIT_REQUESTS, config.RATE_LIMIT_WINDOW_S)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if load_demo_if_empty and db.count_frames() == 0:
            demo_path = scen_dir / "demo.json"
            if demo_path.exists():
                try:
                    demo = _load_scenario(scen_dir, "demo")
                    agent.run_scenario(demo)
                except ExtractorError:
                    # Leave DB empty if no API key and no cached demo entries exist.
                    db.reset()
                    agent.reset_state()
        yield
        db.close()

    app = FastAPI(title="Drone Security Analyst Agent", version="0.3.0", lifespan=lifespan)

    app.state.db = db
    app.state.agent = agent
    app.state.scenarios_dir = scen_dir
    app.state.limiter = limiter

    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
        code_map = {
            400: "bad_request",
            404: "not_found",
            409: "conflict",
            422: "validation_error",
            429: "rate_limited",
            502: "extraction_failed",
            503: "service_unavailable",
        }
        code = code_map.get(exc.status_code, "http_error")
        return _error_response(exc.status_code, code, str(exc.detail))

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return _error_response(422, "validation_error", str(exc.errors()))

    @app.exception_handler(ExtractorError)
    async def extractor_exception_handler(_request: Request, exc: ExtractorError) -> JSONResponse:
        return _error_response(502, "extraction_failed", str(exc))

    def _check_rate_limit(request: Request, scope: str) -> None:
        client_ip = request.client.host if request.client else "unknown"
        if not limiter.check(f"{scope}:{client_ip}"):
            raise HTTPException(status_code=429, detail="Rate limit exceeded. Try again shortly.")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": config.GEMINI_MODEL,
            "frames": db.count_frames(),
            "cached_extractor": isinstance(ext, CachedExtractor),
        }

    @app.get("/scenarios", response_model=list[str])
    def list_scenarios() -> list[str]:
        return _list_scenario_names(scen_dir)

    @app.get("/videos", response_model=list[str])
    def list_videos() -> list[str]:
        return list_demo_videos()

    @app.post("/videos/process")
    async def process_video(
        request: Request,
        video: UploadFile | None = File(default=None),
        demo_name: str = Form(""),
        start_ts: str = Form("2026-12-20T00:00:00"),
        interval_s: int = Form(config.VIDEO_DEFAULT_INTERVAL_S),
        max_frames: int = Form(config.VIDEO_MAX_FRAMES),
        waypoint: str = Form("main_gate"),
        provider: str = Form(config.VISION_PROVIDER),
        reset_first: bool = Form(True),
    ) -> dict[str, Any]:
        _check_rate_limit(request, "ingest")
        run_id = f"vid_{int(time.time())}"

        if video is not None and video.filename:
            suffix = Path(video.filename).suffix.lower()
            if suffix not in ALLOWED_VIDEO_EXTS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported video format '{suffix}'. Use {', '.join(ALLOWED_VIDEO_EXTS)}.",
                )
            config.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
            video_path = config.UPLOADS_DIR / f"{run_id}{suffix}"
            video_path.write_bytes(await video.read())
        elif demo_name.strip():
            candidate = config.VIDEOS_DIR / Path(demo_name.strip()).name
            if not candidate.exists():
                raise HTTPException(status_code=404, detail=f"Demo video '{demo_name}' not found.")
            video_path = candidate
        else:
            raise HTTPException(status_code=400, detail="Provide either a video upload or demo_name.")

        try:
            return process_video_into_agent(
                agent,
                video_path,
                run_id=run_id,
                start_ts=start_ts,
                interval_s=interval_s,
                max_frames=max_frames,
                waypoint=waypoint,
                provider=provider,
                reset_first=reset_first,
            )
        except (FileNotFoundError, RuntimeError) as exc:
            if isinstance(exc, ExtractorError):
                raise
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/scenarios/{name}/run")
    def run_scenario(name: str, request: Request) -> dict[str, Any]:
        _check_rate_limit(request, "ingest")
        scenario = _load_scenario(scen_dir, name)
        results = agent.run_scenario(scenario)
        return {
            "scenario": name,
            "frames_processed": len(results),
            "results": [r.model_dump() for r in results],
            "alerts": [a.model_dump() for a in db.list_alerts()],
            "entities": [e.model_dump() for e in db.list_entities()],
        }

    @app.post("/reset")
    def reset_data() -> dict[str, str]:
        db.reset()
        agent.reset_state()
        return {"status": "reset"}

    @app.post("/frames", response_model=IngestResponse, status_code=201)
    def ingest_frame(frame: FrameInput, request: Request) -> IngestResponse:
        _check_rate_limit(request, "ingest")
        if db.get_frame(frame.frame_id) is not None:
            raise HTTPException(status_code=409, detail=f"Frame '{frame.frame_id}' already exists.")
        return agent.process_frame(frame)

    @app.post("/frames/image", response_model=IngestResponse, status_code=201)
    async def ingest_frame_image(
        request: Request,
        image: UploadFile = File(...),
        frame_id: str = Form(...),
        ts: str = Form(...),
        waypoint: str = Form(...),
        altitude_m: float = Form(30.0),
        lat: float = Form(0.0),
        lon: float = Form(0.0),
        mode: FrameMode = Form("patrol"),
        description: str = Form(""),
    ) -> IngestResponse:
        _check_rate_limit(request, "ingest")
        if db.get_frame(frame_id) is not None:
            raise HTTPException(status_code=409, detail=f"Frame '{frame_id}' already exists.")
        suffix = Path(image.filename or "upload.jpg").suffix.lower()
        if suffix not in (".jpg", ".jpeg", ".png", ".webp"):
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported image format '{suffix}'. Use jpg, png, or webp.",
            )
        config.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        safe_name = f"{frame_id}{suffix}"
        dest = config.UPLOADS_DIR / safe_name
        dest.write_bytes(await image.read())

        frame_in = FrameInput(
            frame_id=frame_id,
            ts=ts,
            waypoint=waypoint,
            altitude_m=altitude_m,
            lat=lat,
            lon=lon,
            mode=mode,
            description=description or f"Uploaded image frame at {waypoint}",
            image_path=str(dest),
        )
        return agent.process_frame(frame_in)

    @app.get("/frames", response_model=list[FrameRecord])
    def list_frames(
        object_type: str | None = Query(default=None, alias="object"),
        waypoint: str | None = Query(default=None),
        ts_from: str | None = Query(default=None, alias="from"),
        ts_to: str | None = Query(default=None, alias="to"),
        mode: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> list[FrameRecord]:
        return db.list_frames(
            object_type=object_type,
            waypoint=waypoint,
            ts_from=ts_from,
            ts_to=ts_to,
            mode=mode,
            limit=limit,
            offset=offset,
        )

    @app.get("/frames/{frame_id}", response_model=FrameDetail)
    def get_frame(frame_id: str) -> FrameDetail:
        detail = db.get_frame_detail(frame_id)
        if detail is None:
            raise HTTPException(status_code=404, detail=f"Frame '{frame_id}' not found.")
        return detail

    @app.get("/entities", response_model=list[EntityRecord])
    def list_entities() -> list[EntityRecord]:
        return db.list_entities()

    @app.get("/entities/{entity_id}", response_model=EntityDetailResponse)
    def get_entity(entity_id: str) -> EntityDetailResponse:
        entity = db.get_entity(entity_id)
        if entity is None:
            raise HTTPException(status_code=404, detail=f"Entity '{entity_id}' not found.")
        detections = db.get_detections_for_entity(entity_id)
        alerts = [a for a in db.list_alerts() if a.entity_id == entity_id]
        return EntityDetailResponse(
            **entity.model_dump(),
            detections=detections,
            alerts=alerts,
        )

    @app.post("/entities/{entity_id}/approve", response_model=EntityRecord)
    def approve_entity(entity_id: str) -> EntityRecord:
        entity = db.approve_entity(entity_id)
        if entity is None:
            raise HTTPException(status_code=404, detail=f"Entity '{entity_id}' not found.")
        return entity

    @app.get("/alerts", response_model=list[AlertRecord])
    def list_alerts(
        severity: str | None = Query(default=None),
        status: str | None = Query(default=None),
    ) -> list[AlertRecord]:
        return db.list_alerts(severity=severity, status=status)

    @app.patch("/alerts/{alert_id}", response_model=AlertRecord)
    def patch_alert(alert_id: int, body: AlertPatchRequest) -> AlertRecord:
        alert = db.acknowledge_alert(alert_id, body.acknowledged)
        if alert is None:
            raise HTTPException(status_code=404, detail=f"Alert '{alert_id}' not found.")
        return alert

    @app.get("/summary", response_model=SummaryResponse)
    def get_summary() -> SummaryResponse:
        return SummaryResponse(summary=agent.generate_summary())

    @app.post("/ask", response_model=AskResponse)
    def ask_question(body: AskRequest, request: Request) -> AskResponse:
        _check_rate_limit(request, "ask")
        return agent.answer_question(body.question)

    return app


app = create_app()
