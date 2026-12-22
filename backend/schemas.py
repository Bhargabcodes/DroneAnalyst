"""Pydantic v2 models for frames, detections, entities, alerts, scenarios, and API envelopes."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ObjectType = Literal["truck", "car", "van", "motorbike", "person", "animal", "other"]
ActionType = Literal["arriving", "leaving", "parked", "standing", "walking", "passing", "unknown"]
FrameMode = Literal["patrol", "hover", "orbit"]
MatchStatus = Literal["same", "possible", "new"]
EntityState = Literal["present", "unobserved", "departed"]
AlertSeverity = Literal["high", "medium", "review"]
AlertStatus = Literal["confirmed", "possible"]


class FrameInput(BaseModel):
    frame_id: str
    ts: str
    waypoint: str
    altitude_m: float = 30.0
    lat: float = 0.0
    lon: float = 0.0
    mode: FrameMode = "patrol"
    description: str
    image_path: str | None = None


class ExtractedObject(BaseModel):
    type: ObjectType
    colour: str = "unknown"
    colour_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    make_model: str | None = None
    plate: str | None = None
    action: ActionType = "unknown"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class ApprovedEntitySeed(BaseModel):
    id: str
    type: ObjectType
    colour: str = "unknown"
    colour_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    make_model: str | None = None
    plate: str | None = None


class Scenario(BaseModel):
    name: str | None = None
    approved_entities: list[ApprovedEntitySeed] = Field(default_factory=list)
    frames: list[FrameInput] = Field(default_factory=list)
    follow_ups: dict[str, list[FrameInput]] = Field(default_factory=dict)


class FrameRecord(BaseModel):
    id: str
    ts: str
    waypoint: str
    altitude_m: float
    lat: float
    lon: float
    mode: FrameMode
    description: str
    image_path: str | None = None


class EntityRecord(BaseModel):
    id: str
    type: ObjectType
    colour: str
    colour_confidence: float
    make_model: str | None = None
    plate: str | None = None
    approved: bool = False
    state: EntityState = "present"
    visits: int = 1
    first_seen: str
    last_seen: str
    last_waypoint: str


class DetectionRecord(BaseModel):
    id: int
    frame_id: str
    entity_id: str
    action: ActionType
    confidence: float
    match_status: MatchStatus
    match_score: float
    match_reason: str | None = None
    visit_number: int = 1


class DetectionWithEntity(DetectionRecord):
    entity: EntityRecord | None = None


class FrameDetail(FrameRecord):
    detections: list[DetectionWithEntity] = Field(default_factory=list)


class AlertRecord(BaseModel):
    id: int
    rule: str
    entity_id: str
    severity: AlertSeverity
    status: AlertStatus
    reason: str
    evidence_frame_ids: list[str]
    acknowledged: bool = False
    created_ts: str
    updated_ts: str


class AlertPatchRequest(BaseModel):
    acknowledged: bool


class AskRequest(BaseModel):
    question: str = Field(min_length=1)


class AskResponse(BaseModel):
    answer: str
    frame_ids: list[str] = Field(default_factory=list)


class SummaryResponse(BaseModel):
    summary: str


class IngestResponse(BaseModel):
    frame: FrameRecord
    detections: list[DetectionRecord]
    alerts: list[AlertRecord]
    hover_frames: list[FrameRecord] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)


class EntityDetailResponse(EntityRecord):
    detections: list[DetectionRecord] = Field(default_factory=list)
    alerts: list[AlertRecord] = Field(default_factory=list)


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail
