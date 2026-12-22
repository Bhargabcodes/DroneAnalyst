"""Drone Security Analyst Agent loop: extract -> match -> state -> rules -> hover."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime

from backend import config
from backend.db import Database
from backend.extract import Extractor
from backend.match import match_detection, merge_attributes
from backend.rules import apply_rules
from backend.schemas import (
    AlertRecord,
    AskResponse,
    DetectionRecord,
    EntityRecord,
    FrameInput,
    FrameRecord,
    IngestResponse,
    Scenario,
)
from backend.score import compute_rarity, compute_suspicion_score, load_history


def _seconds_between(ts1: str, ts2: str) -> float:
    return (datetime.fromisoformat(ts2) - datetime.fromisoformat(ts1)).total_seconds()


class DroneAgent:
    def __init__(
        self,
        db: Database,
        extractor: Extractor,
        *,
        history: dict | None = None,
        follow_ups: dict[str, list[FrameInput]] | None = None,
    ) -> None:
        self.db = db
        self.extractor = extractor
        self.history = history if history is not None else load_history()
        self.follow_ups: dict[str, list[FrameInput]] = {
            wp: list(frames) for wp, frames in (follow_ups or {}).items()
        }
        self._entity_seq = 0
        self._absent_ts: dict[str, list[str]] = {}
        self._dwell_start: dict[str, tuple[str, str]] = {}
        self._hover_requested: set[tuple[str, int]] = set()
        self.hover_log: list[str] = []

    def _next_entity_id(self) -> str:
        self._entity_seq += 1
        candidate = f"e{self._entity_seq:03d}"
        while self.db.get_entity(candidate) is not None:
            self._entity_seq += 1
            candidate = f"e{self._entity_seq:03d}"
        return candidate

    def reset_state(self) -> None:
        self._entity_seq = 0
        self._absent_ts.clear()
        self._dwell_start.clear()
        self._hover_requested.clear()
        self.hover_log.clear()

    def load_scenario(self, scenario: Scenario) -> None:
        self.db.reset()
        self.reset_state()
        self.follow_ups = {wp: list(frames) for wp, frames in scenario.follow_ups.items()}
        for seed in scenario.approved_entities:
            self.db.seed_approved_entity(seed)

    def request_hover(self, waypoint: str) -> list[FrameInput]:
        """Consume follow-up hover frames for a waypoint once."""
        self.hover_log.append(waypoint)
        return self.follow_ups.pop(waypoint, [])

    def process_frame(self, frame_input: FrameInput, *, is_hover: bool = False) -> IngestResponse:
        objects = self.extractor.extract(frame_input)
        frame = self.db.insert_frame(frame_input)

        seen_entity_ids: set[str] = set()
        detections: list[DetectionRecord] = []
        alerts: list[AlertRecord] = []
        hover_frames: list[FrameRecord] = []
        recommendations: list[str] = []
        pending_hover_waypoints: list[str] = []

        for obj in objects:
            entities = self.db.list_entities()
            match = match_detection(obj, frame, entities, exclude_entity_ids=seen_entity_ids)

            if match.status == "same" and match.entity_id is not None:
                entity = self.db.get_entity(match.entity_id)
                assert entity is not None
                was_departed = entity.state == "departed"
                visit_number = entity.visits + 1 if was_departed else entity.visits

                if was_departed or entity.id not in self._dwell_start or self._dwell_start[entity.id][0] != frame.waypoint:
                    self._dwell_start[entity.id] = (frame.waypoint, frame.ts)

                dwell_s = max(0.0, _seconds_between(self._dwell_start[entity.id][1], frame.ts))
                attr_updates = merge_attributes(entity, obj)
                next_state = "departed" if obj.action == "leaving" else "present"

                entity = self.db.update_entity(
                    entity.id,
                    state=next_state,
                    visits=visit_number,
                    first_seen=entity.first_seen or frame.ts,
                    last_seen=frame.ts,
                    last_waypoint=frame.waypoint,
                    **attr_updates,
                )
                assert entity is not None
                self._absent_ts.pop(entity.id, None)
                if obj.action == "leaving":
                    self._dwell_start.pop(entity.id, None)
            else:
                entity_id = self._next_entity_id()
                visit_number = 1
                next_state = "departed" if obj.action == "leaving" else "present"
                entity = self.db.insert_entity(
                    entity_id=entity_id,
                    entity_type=obj.type,
                    colour=obj.colour,
                    colour_confidence=obj.colour_confidence,
                    make_model=obj.make_model,
                    plate=obj.plate,
                    approved=False,
                    state=next_state,
                    visits=1,
                    first_seen=frame.ts,
                    last_seen=frame.ts,
                    last_waypoint=frame.waypoint,
                )
                dwell_s = 0.0
                if obj.action != "leaving":
                    self._dwell_start[entity.id] = (frame.waypoint, frame.ts)

            seen_entity_ids.add(entity.id)

            detection = self.db.insert_detection(
                frame_id=frame.id,
                entity_id=entity.id,
                action=obj.action,
                confidence=obj.confidence,
                match_status=match.status,
                match_score=match.score,
                match_reason=match.reason,
                visit_number=visit_number,
            )
            detections.append(detection)

            visits_today = self.db.count_visits_on_day(entity.id, frame.ts[:10])
            rarity = compute_rarity(entity, frame.waypoint, frame.ts, self.history)
            suspicion = compute_suspicion_score(rarity, dwell_s, visits_today)

            frame_alerts = apply_rules(
                self.db,
                entity,
                detection,
                frame,
                dwell_s=dwell_s,
                visits_today=visits_today,
                suspicion_score=suspicion,
                rarity=rarity,
            )
            alerts.extend(frame_alerts)

            # Decide hover request (never from a hover frame, max once per entity per visit).
            if not is_hover and (entity.type == "person" or detection.match_status == "possible"):
                hover_key = (entity.id, visit_number)
                if hover_key not in self._hover_requested:
                    self._hover_requested.add(hover_key)
                    if frame.waypoint not in pending_hover_waypoints:
                        pending_hover_waypoints.append(frame.waypoint)

        # Absence tracking for entities previously at this waypoint.
        for ent in self.db.list_entities():
            if ent.id in seen_entity_ids:
                continue
            if ent.state == "departed" or ent.last_waypoint != frame.waypoint:
                continue
            if ent.type == "person":
                self._dwell_start.pop(ent.id, None)
            missed = self._absent_ts.setdefault(ent.id, [])
            missed.append(frame.ts)
            if (
                len(missed) >= config.DEPARTED_ABSENT_FRAMES
                and _seconds_between(missed[0], missed[-1]) >= config.DEPARTED_ABSENT_GAP_S
            ):
                self.db.update_entity(ent.id, state="departed")
                self._dwell_start.pop(ent.id, None)
                self._absent_ts.pop(ent.id, None)
            else:
                self.db.update_entity(ent.id, state="unobserved")

        # Process requested hover follow-ups.
        for wp in pending_hover_waypoints:
            follow_up_frames = self.request_hover(wp)
            if not follow_up_frames:
                recommendations.append(
                    f"No hover frames returned for {wp}; recommend human check."
                )
                continue
            for hf in follow_up_frames:
                sub = self.process_frame(hf, is_hover=True)
                hover_frames.append(sub.frame)
                detections.extend(sub.detections)
                alerts.extend(sub.alerts)

        return IngestResponse(
            frame=frame,
            detections=detections,
            alerts=alerts,
            hover_frames=hover_frames,
            recommendations=recommendations,
        )

    def run_scenario(self, scenario: Scenario) -> list[IngestResponse]:
        self.load_scenario(scenario)
        return [self.process_frame(frame) for frame in scenario.frames]

    # ---- Stage 4: Read-only tools, summary, and plain tool-calling Q&A ----

    def tool_search_events(
        self,
        *,
        object_type: str | None = None,
        waypoint: str | None = None,
        ts_from: str | None = None,
        ts_to: str | None = None,
        limit: int = 50,
    ) -> list[dict]:
        frames = self.db.list_frames(
            object_type=object_type,
            waypoint=waypoint,
            ts_from=ts_from,
            ts_to=ts_to,
            limit=limit,
        )
        return [f.model_dump() for f in frames]

    def tool_get_entity_history(self, *, entity_id: str) -> dict:
        entity = self.db.get_entity(entity_id)
        if entity is None:
            return {"error": f"Entity '{entity_id}' not found", "detections": [], "alerts": []}
        dets = self.db.get_detections_for_entity(entity_id)
        alerts = [a.model_dump() for a in self.db.list_alerts() if a.entity_id == entity_id]
        return {
            "entity": entity.model_dump(),
            "detections": [d.model_dump() for d in dets],
            "alerts": alerts,
        }

    def tool_list_alerts(
        self,
        *,
        severity: str | None = None,
        status: str | None = None,
    ) -> list[dict]:
        return [a.model_dump() for a in self.db.list_alerts(severity=severity, status=status)]

    def _execute_tool(self, name: str, args: dict) -> tuple[object, list[str]]:
        if name == "search_events":
            res = self.tool_search_events(
                object_type=args.get("object_type") or args.get("object"),
                waypoint=args.get("waypoint"),
                ts_from=args.get("ts_from") or args.get("from"),
                ts_to=args.get("ts_to") or args.get("to"),
                limit=int(args.get("limit", 50)),
            )
            fids = [item["id"] for item in res if isinstance(item, dict) and "id" in item]
            return res, fids
        if name == "get_entity_history":
            res = self.tool_get_entity_history(entity_id=str(args.get("entity_id", "")))
            fids = [d["frame_id"] for d in res.get("detections", []) if "frame_id" in d]
            return res, fids
        if name == "list_alerts":
            res = self.tool_list_alerts(
                severity=args.get("severity"),
                status=args.get("status"),
            )
            fids: list[str] = []
            for a in res:
                for fid in a.get("evidence_frame_ids", []):
                    if fid not in fids:
                        fids.append(fid)
            return res, fids
        return {"error": f"Unknown tool '{name}'"}, []

    def generate_summary(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
    ) -> str:
        """Return a one-sentence summary of the run (Gemini from DB stats, plain Python fallback)."""
        frames = self.db.count_frames()
        entities = self.db.list_entities()
        alerts = self.db.list_alerts()
        high = sum(1 for a in alerts if a.severity == "high")
        medium = sum(1 for a in alerts if a.severity == "medium")
        review = sum(1 for a in alerts if a.severity == "review")
        open_count = sum(1 for a in alerts if not a.acknowledged)

        fallback = (
            f"Processed {frames} frame(s) tracking {len(entities)} entity/entities "
            f"and raised {len(alerts)} alert(s) ({high} high, {medium} medium, "
            f"{review} review; {open_count} open)."
        )
        key = api_key if api_key is not None else config.GEMINI_API_KEY
        if not key:
            return fallback

        stats = {
            "frames": frames,
            "entities": len(entities),
            "alerts_total": len(alerts),
            "alerts_high": high,
            "alerts_medium": medium,
            "alerts_review": review,
            "alerts_open": open_count,
            "rules": sorted({a.rule for a in alerts}),
        }
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(
                api_key=key,
                http_options=types.HttpOptions(timeout=5000),
            )
            resp = client.models.generate_content(
                model=model or config.GEMINI_MODEL,
                contents=[
                    "Write exactly one concise sentence summarizing this drone security patrol run "
                    f"from these database stats: {json.dumps(stats)}"
                ],
                config=types.GenerateContentConfig(temperature=0.0),
            )
            text = (resp.text or "").strip().splitlines()[0].strip()
            return text or fallback
        except Exception:
            return fallback

    def _fallback_answer(self, question: str) -> AskResponse:
        """Deterministic plain-Python answer using the same read-only tools."""
        q = question.lower()
        wp = next((w for w in config.WAYPOINTS if w in q or w.replace("_", " ") in q), None)
        obj_types = ("truck", "car", "van", "motorbike", "person", "animal", "other")
        obj = next((o for o in obj_types if o in q), None)

        if "alert" in q or "loiter" in q or "suspicious" in q or "unusual" in q:
            alerts = self.tool_list_alerts()
            if not alerts:
                return AskResponse(answer="No alerts were observed.", frame_ids=[])
            fids: list[str] = []
            parts: list[str] = []
            for a in alerts[:5]:
                for fid in a["evidence_frame_ids"]:
                    if fid not in fids:
                        fids.append(fid)
                parts.append(f"{a['rule']} ({a['severity']}, {a['status']}) on {a['entity_id']}")
            cited = ", ".join(fids)
            return AskResponse(
                answer=f"Observed {len(alerts)} alert(s): {'; '.join(parts)}. Frames: {cited}.",
                frame_ids=fids,
            )

        events = self.tool_search_events(object_type=obj, waypoint=wp, limit=20)
        if not events:
            return AskResponse(answer="Matching activity was not observed in the logs.", frame_ids=[])

        fids = [e["id"] for e in events]
        lines = [f"{e['id']} ({e['ts']} at {e['waypoint']}: {e['description']})" for e in events[:5]]
        return AskResponse(
            answer=f"Observed {len(events)} matching frame(s): {'; '.join(lines)}.",
            frame_ids=fids,
        )

    def _gemini_step(self, messages: list[dict], api_key: str, model: str) -> dict:
        from google import genai
        from google.genai import types

        system = (
            "You are a drone security analyst answering questions using ONLY database tools. "
            "Respond with a single JSON object. "
            'To call a tool: {"action":"tool","tool":"search_events|get_entity_history|list_alerts","args":{...}}. '
            'To finish: {"action":"final","answer":"...","frame_ids":["f001"]}. '
            "Always cite frame ids in the answer. If there is no data, say 'not observed'."
        )
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=8000),
        )
        resp = client.models.generate_content(
            model=model,
            contents=[json.dumps(messages)],
            config=types.GenerateContentConfig(
                system_instruction=system,
                response_mime_type="application/json",
                temperature=0.0,
            ),
        )
        return json.loads((resp.text or "{}").strip())

    def answer_question(
        self,
        question: str,
        *,
        step_fn: Callable[[list[dict]], dict] | None = None,
        api_key: str | None = None,
        model: str | None = None,
    ) -> AskResponse:
        """Plain tool-calling loop (max 5 steps) citing frame IDs."""
        key = api_key if api_key is not None else config.GEMINI_API_KEY
        if step_fn is None and not key:
            return self._fallback_answer(question)

        messages: list[dict] = [{"role": "user", "content": question}]
        observed_frame_ids: list[str] = []

        for _ in range(config.ASK_MAX_STEPS):
            try:
                if step_fn is not None:
                    step = step_fn(messages)
                else:
                    step = self._gemini_step(messages, key, model or config.GEMINI_MODEL)
            except Exception:
                return self._fallback_answer(question)

            action = step.get("action")
            if action == "tool":
                tool_name = str(step.get("tool", ""))
                tool_args = step.get("args") or {}
                result, fids = self._execute_tool(tool_name, tool_args)
                for fid in fids:
                    if fid not in observed_frame_ids:
                        observed_frame_ids.append(fid)
                messages.append({"role": "assistant", "content": step})
                messages.append({"role": "tool", "tool": tool_name, "result": result})
                continue

            if action == "final":
                answer = str(step.get("answer", "")).strip() or "not observed"
                raw_fids = step.get("frame_ids")
                cited = [str(f) for f in raw_fids] if isinstance(raw_fids, list) else observed_frame_ids
                # Ground returned frame_ids to observed IDs when tools ran.
                if observed_frame_ids and cited:
                    cited = [f for f in cited if f in observed_frame_ids]
                elif observed_frame_ids and not cited:
                    cited = observed_frame_ids
                if not cited and "not observed" not in answer.lower():
                    answer = f"{answer} (not observed in frame logs)"
                return AskResponse(answer=answer, frame_ids=cited)

            break

        if not observed_frame_ids:
            return AskResponse(answer="That was not observed in the logged frames.", frame_ids=[])
        return AskResponse(
            answer=(
                f"Reached maximum analysis steps ({config.ASK_MAX_STEPS}). "
                f"Observed frames: {', '.join(observed_frame_ids)}."
            ),
            frame_ids=observed_frame_ids,
        )
