"""SQLite storage layer using the Python standard library sqlite3 module."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from backend import config
from backend.schemas import (
    AlertRecord,
    AlertSeverity,
    AlertStatus,
    ApprovedEntitySeed,
    DetectionRecord,
    DetectionWithEntity,
    EntityRecord,
    EntityState,
    FrameDetail,
    FrameInput,
    FrameRecord,
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS frames (
    id TEXT PRIMARY KEY,
    ts TEXT NOT NULL,
    waypoint TEXT NOT NULL,
    altitude_m REAL NOT NULL,
    lat REAL NOT NULL,
    lon REAL NOT NULL,
    mode TEXT NOT NULL,
    description TEXT NOT NULL,
    image_path TEXT
);

CREATE TABLE IF NOT EXISTS entities (
    id TEXT PRIMARY KEY,
    type TEXT NOT NULL,
    colour TEXT NOT NULL,
    colour_confidence REAL NOT NULL,
    make_model TEXT,
    plate TEXT,
    approved INTEGER NOT NULL DEFAULT 0,
    state TEXT NOT NULL DEFAULT 'present',
    visits INTEGER NOT NULL DEFAULT 1,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    last_waypoint TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    frame_id TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    action TEXT NOT NULL,
    confidence REAL NOT NULL,
    match_status TEXT NOT NULL,
    match_score REAL NOT NULL,
    match_reason TEXT,
    visit_number INTEGER NOT NULL DEFAULT 1,
    FOREIGN KEY (frame_id) REFERENCES frames(id),
    FOREIGN KEY (entity_id) REFERENCES entities(id)
);

CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    rule TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    severity TEXT NOT NULL,
    status TEXT NOT NULL,
    reason TEXT NOT NULL,
    evidence_frame_ids TEXT NOT NULL,
    acknowledged INTEGER NOT NULL DEFAULT 0,
    created_ts TEXT NOT NULL,
    updated_ts TEXT NOT NULL,
    FOREIGN KEY (entity_id) REFERENCES entities(id)
);

CREATE INDEX IF NOT EXISTS idx_frames_ts ON frames(ts);
CREATE INDEX IF NOT EXISTS idx_frames_waypoint ON frames(waypoint);
CREATE INDEX IF NOT EXISTS idx_detections_frame ON detections(frame_id);
CREATE INDEX IF NOT EXISTS idx_detections_entity ON detections(entity_id);
CREATE INDEX IF NOT EXISTS idx_alerts_entity_rule ON alerts(entity_id, rule);
"""


def _row_to_frame(row: sqlite3.Row) -> FrameRecord:
    return FrameRecord(
        id=row["id"],
        ts=row["ts"],
        waypoint=row["waypoint"],
        altitude_m=row["altitude_m"],
        lat=row["lat"],
        lon=row["lon"],
        mode=row["mode"],
        description=row["description"],
        image_path=row["image_path"],
    )


def _row_to_entity(row: sqlite3.Row) -> EntityRecord:
    return EntityRecord(
        id=row["id"],
        type=row["type"],
        colour=row["colour"],
        colour_confidence=row["colour_confidence"],
        make_model=row["make_model"],
        plate=row["plate"],
        approved=bool(row["approved"]),
        state=row["state"],
        visits=row["visits"],
        first_seen=row["first_seen"],
        last_seen=row["last_seen"],
        last_waypoint=row["last_waypoint"],
    )


def _row_to_detection(row: sqlite3.Row) -> DetectionRecord:
    return DetectionRecord(
        id=row["id"],
        frame_id=row["frame_id"],
        entity_id=row["entity_id"],
        action=row["action"],
        confidence=row["confidence"],
        match_status=row["match_status"],
        match_score=row["match_score"],
        match_reason=row["match_reason"],
        visit_number=row["visit_number"],
    )


def _row_to_alert(row: sqlite3.Row) -> AlertRecord:
    return AlertRecord(
        id=row["id"],
        rule=row["rule"],
        entity_id=row["entity_id"],
        severity=row["severity"],
        status=row["status"],
        reason=row["reason"],
        evidence_frame_ids=json.loads(row["evidence_frame_ids"]),
        acknowledged=bool(row["acknowledged"]),
        created_ts=row["created_ts"],
        updated_ts=row["updated_ts"],
    )


class Database:
    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = str(db_path if db_path is not None else config.DB_PATH)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON;")
        self.init_db()

    def close(self) -> None:
        self.conn.close()

    def init_db(self) -> None:
        self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()

    def reset(self) -> None:
        with self.conn:
            self.conn.execute("DELETE FROM alerts")
            self.conn.execute("DELETE FROM detections")
            self.conn.execute("DELETE FROM entities")
            self.conn.execute("DELETE FROM frames")
            self.conn.execute("DELETE FROM sqlite_sequence WHERE name IN ('detections', 'alerts')")

    # ---- Frames ----

    def insert_frame(self, frame: FrameInput) -> FrameRecord:
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO frames (id, ts, waypoint, altitude_m, lat, lon, mode, description, image_path)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    frame.frame_id,
                    frame.ts,
                    frame.waypoint,
                    frame.altitude_m,
                    frame.lat,
                    frame.lon,
                    frame.mode,
                    frame.description,
                    frame.image_path,
                ),
            )
        return self.get_frame(frame.frame_id)  # type: ignore[return-value]

    def get_frame(self, frame_id: str) -> FrameRecord | None:
        row = self.conn.execute("SELECT * FROM frames WHERE id = ?", (frame_id,)).fetchone()
        return _row_to_frame(row) if row else None

    def get_frame_detail(self, frame_id: str) -> FrameDetail | None:
        frame = self.get_frame(frame_id)
        if frame is None:
            return None
        rows = self.conn.execute(
            "SELECT * FROM detections WHERE frame_id = ? ORDER BY id ASC",
            (frame_id,),
        ).fetchall()
        detections: list[DetectionWithEntity] = []
        for row in rows:
            det = _row_to_detection(row)
            ent = self.get_entity(det.entity_id)
            detections.append(DetectionWithEntity(**det.model_dump(), entity=ent))
        return FrameDetail(**frame.model_dump(), detections=detections)

    def list_frames(
        self,
        *,
        object_type: str | None = None,
        waypoint: str | None = None,
        ts_from: str | None = None,
        ts_to: str | None = None,
        mode: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[FrameRecord]:
        clauses: list[str] = []
        params: list[object] = []
        sql = "SELECT DISTINCT f.* FROM frames f"
        if object_type:
            sql += " JOIN detections d ON d.frame_id = f.id JOIN entities e ON e.id = d.entity_id"
            clauses.append("e.type = ?")
            params.append(object_type)
        if waypoint:
            clauses.append("f.waypoint = ?")
            params.append(waypoint)
        if ts_from:
            clauses.append("f.ts >= ?")
            params.append(ts_from)
        if ts_to:
            clauses.append("f.ts <= ?")
            params.append(ts_to)
        if mode:
            clauses.append("f.mode = ?")
            params.append(mode)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY f.ts ASC, f.id ASC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        rows = self.conn.execute(sql, params).fetchall()
        return [_row_to_frame(row) for row in rows]

    def count_frames(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) AS cnt FROM frames").fetchone()
        return int(row["cnt"]) if row else 0

    # ---- Entities ----

    def insert_entity(
        self,
        *,
        entity_id: str,
        entity_type: str,
        colour: str,
        colour_confidence: float,
        make_model: str | None,
        plate: str | None,
        approved: bool,
        state: EntityState,
        visits: int,
        first_seen: str,
        last_seen: str,
        last_waypoint: str,
    ) -> EntityRecord:
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO entities (
                    id, type, colour, colour_confidence, make_model, plate,
                    approved, state, visits, first_seen, last_seen, last_waypoint
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entity_id,
                    entity_type,
                    colour,
                    colour_confidence,
                    make_model,
                    plate,
                    int(approved),
                    state,
                    visits,
                    first_seen,
                    last_seen,
                    last_waypoint,
                ),
            )
        return self.get_entity(entity_id)  # type: ignore[return-value]

    def seed_approved_entity(self, seed: ApprovedEntitySeed, initial_ts: str = "") -> EntityRecord:
        existing = self.get_entity(seed.id)
        if existing is not None:
            return existing
        return self.insert_entity(
            entity_id=seed.id,
            entity_type=seed.type,
            colour=seed.colour,
            colour_confidence=seed.colour_confidence,
            make_model=seed.make_model,
            plate=seed.plate,
            approved=True,
            state="departed",
            visits=0,
            first_seen=initial_ts,
            last_seen=initial_ts,
            last_waypoint="",
        )

    def get_entity(self, entity_id: str) -> EntityRecord | None:
        row = self.conn.execute("SELECT * FROM entities WHERE id = ?", (entity_id,)).fetchone()
        return _row_to_entity(row) if row else None

    def list_entities(self) -> list[EntityRecord]:
        rows = self.conn.execute("SELECT * FROM entities ORDER BY last_seen DESC, id ASC").fetchall()
        return [_row_to_entity(row) for row in rows]

    def update_entity(
        self,
        entity_id: str,
        *,
        colour: str | None = None,
        colour_confidence: float | None = None,
        make_model: str | None = None,
        plate: str | None = None,
        approved: bool | None = None,
        state: EntityState | None = None,
        visits: int | None = None,
        first_seen: str | None = None,
        last_seen: str | None = None,
        last_waypoint: str | None = None,
    ) -> EntityRecord | None:
        updates: list[str] = []
        params: list[object] = []
        if colour is not None:
            updates.append("colour = ?")
            params.append(colour)
        if colour_confidence is not None:
            updates.append("colour_confidence = ?")
            params.append(colour_confidence)
        if make_model is not None:
            updates.append("make_model = ?")
            params.append(make_model)
        if plate is not None:
            updates.append("plate = ?")
            params.append(plate)
        if approved is not None:
            updates.append("approved = ?")
            params.append(int(approved))
        if state is not None:
            updates.append("state = ?")
            params.append(state)
        if visits is not None:
            updates.append("visits = ?")
            params.append(visits)
        if first_seen is not None:
            updates.append("first_seen = ?")
            params.append(first_seen)
        if last_seen is not None:
            updates.append("last_seen = ?")
            params.append(last_seen)
        if last_waypoint is not None:
            updates.append("last_waypoint = ?")
            params.append(last_waypoint)
        if not updates:
            return self.get_entity(entity_id)
        params.append(entity_id)
        with self.conn:
            self.conn.execute(
                f"UPDATE entities SET {', '.join(updates)} WHERE id = ?",
                params,
            )
        return self.get_entity(entity_id)

    def approve_entity(self, entity_id: str) -> EntityRecord | None:
        return self.update_entity(entity_id, approved=True)

    # ---- Detections ----

    def insert_detection(
        self,
        *,
        frame_id: str,
        entity_id: str,
        action: str,
        confidence: float,
        match_status: str,
        match_score: float,
        match_reason: str | None = None,
        visit_number: int = 1,
    ) -> DetectionRecord:
        with self.conn:
            cur = self.conn.execute(
                """
                INSERT INTO detections (
                    frame_id, entity_id, action, confidence,
                    match_status, match_score, match_reason, visit_number
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    frame_id,
                    entity_id,
                    action,
                    confidence,
                    match_status,
                    match_score,
                    match_reason,
                    visit_number,
                ),
            )
        row = self.conn.execute("SELECT * FROM detections WHERE id = ?", (cur.lastrowid,)).fetchone()
        return _row_to_detection(row)

    def get_detections_for_frame(self, frame_id: str) -> list[DetectionRecord]:
        rows = self.conn.execute(
            "SELECT * FROM detections WHERE frame_id = ? ORDER BY id ASC",
            (frame_id,),
        ).fetchall()
        return [_row_to_detection(row) for row in rows]

    def get_detections_for_entity(self, entity_id: str) -> list[DetectionRecord]:
        rows = self.conn.execute(
            """
            SELECT d.* FROM detections d
            JOIN frames f ON f.id = d.frame_id
            WHERE d.entity_id = ?
            ORDER BY f.ts ASC, d.id ASC
            """,
            (entity_id,),
        ).fetchall()
        return [_row_to_detection(row) for row in rows]

    def count_visits_on_day(self, entity_id: str, day: str) -> int:
        row = self.conn.execute(
            """
            SELECT COUNT(DISTINCT d.visit_number) AS cnt
            FROM detections d
            JOIN frames f ON f.id = d.frame_id
            WHERE d.entity_id = ? AND substr(f.ts, 1, 10) = ?
            """,
            (entity_id, day),
        ).fetchone()
        return int(row["cnt"]) if row else 0

    # ---- Alerts ----

    def get_alert_for_rule_entity_day(
        self, rule: str, entity_id: str, day: str
    ) -> AlertRecord | None:
        row = self.conn.execute(
            """
            SELECT * FROM alerts
            WHERE rule = ? AND entity_id = ? AND substr(created_ts, 1, 10) = ?
            LIMIT 1
            """,
            (rule, entity_id, day),
        ).fetchone()
        return _row_to_alert(row) if row else None

    def upsert_alert(
        self,
        *,
        rule: str,
        entity_id: str,
        severity: AlertSeverity,
        status: AlertStatus,
        reason: str,
        frame_id: str,
        ts: str,
    ) -> AlertRecord:
        day = ts[:10]
        existing = self.get_alert_for_rule_entity_day(rule, entity_id, day)
        if existing is None:
            evidence = [frame_id]
            with self.conn:
                cur = self.conn.execute(
                    """
                    INSERT INTO alerts (
                        rule, entity_id, severity, status, reason,
                        evidence_frame_ids, acknowledged, created_ts, updated_ts
                    )
                    VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?)
                    """,
                    (
                        rule,
                        entity_id,
                        severity,
                        status,
                        reason,
                        json.dumps(evidence),
                        ts,
                        ts,
                    ),
                )
            row = self.conn.execute("SELECT * FROM alerts WHERE id = ?", (cur.lastrowid,)).fetchone()
            return _row_to_alert(row)

        evidence = list(existing.evidence_frame_ids)
        if frame_id not in evidence:
            evidence.append(frame_id)
        # Never downgrade an already confirmed alert to possible on a repeat frame.
        next_status: AlertStatus = "confirmed" if existing.status == "confirmed" else status
        with self.conn:
            self.conn.execute(
                """
                UPDATE alerts
                SET severity = ?, status = ?, reason = ?, evidence_frame_ids = ?, updated_ts = ?
                WHERE id = ?
                """,
                (
                    severity,
                    next_status,
                    reason,
                    json.dumps(evidence),
                    ts,
                    existing.id,
                ),
            )
        row = self.conn.execute("SELECT * FROM alerts WHERE id = ?", (existing.id,)).fetchone()
        return _row_to_alert(row)

    def get_alert(self, alert_id: int) -> AlertRecord | None:
        row = self.conn.execute("SELECT * FROM alerts WHERE id = ?", (alert_id,)).fetchone()
        return _row_to_alert(row) if row else None

    def list_alerts(
        self,
        *,
        severity: str | None = None,
        status: str | None = None,
    ) -> list[AlertRecord]:
        clauses: list[str] = []
        params: list[object] = []
        if severity:
            clauses.append("severity = ?")
            params.append(severity)
        if status:
            clauses.append("status = ?")
            params.append(status)
        sql = "SELECT * FROM alerts"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY updated_ts DESC, id DESC"
        rows = self.conn.execute(sql, params).fetchall()
        return [_row_to_alert(row) for row in rows]

    def acknowledge_alert(self, alert_id: int, acknowledged: bool = True) -> AlertRecord | None:
        with self.conn:
            self.conn.execute(
                "UPDATE alerts SET acknowledged = ? WHERE id = ?",
                (int(acknowledged), alert_id),
            )
        return self.get_alert(alert_id)
