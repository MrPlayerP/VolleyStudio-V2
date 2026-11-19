"""Strict Pydantic v2 request/response contracts for the Phase 4 FastAPI backend.

Kept separate from ``telemetry.py`` because these models embed ``DvwValidation`` from the
exporter, and the exporter imports ``telemetry`` (a cycle otherwise).
"""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.exporters.dvw_writer import DvwValidation
from backend.schemas.rules_config import RuleSetName, SwitchMode
from backend.schemas.telemetry import (
    BallisticSegment3D,
    PlayerFrame,
    RallyTelemetry,
    SkillCode,
    SkillEvent,
)

Side = Literal["side_a", "side_b"]
Evaluation = Literal["#", "+", "!", "-", "/", "="]
BallModelName = Literal["fast", "v4c"]
PersonModelName = Literal["small", "large"]
ContactEngineName = Literal["legacy", "unified"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- system
class HealthResponse(StrictModel):
    status: Literal["ok"] = "ok"
    version: str
    n_jobs: int = Field(..., ge=0)


class CourtConfigInfo(StrictModel):
    path: str
    view_name: str | None = None
    rule_profile: RuleSetName | None = None
    image_size: tuple[int, int] | None = None
    source_video: str | None = None


class VideoInfo(StrictModel):
    path: str
    name: str
    size_bytes: int = Field(..., ge=0)
    fps: float | None = None
    n_frames: int | None = None
    width: int | None = None
    height: int | None = None


class ConfigsResponse(StrictModel):
    court_configs: list[CourtConfigInfo]
    videos: list[VideoInfo]
    rule_profiles: list[RuleSetName]


# --------------------------------------------------------------------------- calibration
class CalibrationPreviewRequest(StrictModel):
    video_path: str
    court_config_path: str | None = None
    pixel_keypoints: dict[str, tuple[float, float] | None] | None = Field(
        default=None, description="Overrides/replaces the config's pixel keypoints."
    )
    rule_profile: RuleSetName | None = None


class OverlaySegment(StrictModel):
    kind: Literal["floor", "net", "antenna"]
    points: list[tuple[float, float]]


class CalibrationPreviewResponse(StrictModel):
    image_jpeg_b64: str
    image_size: tuple[int, int]
    pixel_keypoints: dict[str, tuple[float, float] | None]
    keypoint_names: list[str]
    reprojection_rms_px: float | None = None
    reprojection_max_px: float | None = None
    n_points: int = 0
    error: str | None = None
    overlay: list[OverlaySegment] = Field(default_factory=list)


class CalibrationSaveRequest(StrictModel):
    video_path: str
    config_name: str = Field(..., pattern=r"^[A-Za-z0-9_\-]{1,64}$")
    pixel_keypoints: dict[str, tuple[float, float] | None]
    rule_profile: RuleSetName = RuleSetName.NCAA_WOMEN
    view_name: str | None = None


class CalibrationSaveResponse(StrictModel):
    court_config_path: str
    reprojection_rms_px: float
    reprojection_max_px: float
    n_points: int


# --------------------------------------------------------------------------- analyze / jobs
MAX_ROSTER_NAME = 40


def _clean_roster(roster: dict[int, str]) -> dict[int, str]:
    out: dict[int, str] = {}
    for num, name in roster.items():
        if not 1 <= num <= 99:
            raise ValueError(f"jersey number must be 1-99, got {num}")
        clean = " ".join(name.split())
        if not clean or len(clean) > MAX_ROSTER_NAME:
            raise ValueError(f"name for #{num} must be 1-{MAX_ROSTER_NAME} characters")
        if ";" in clean:
            raise ValueError(f"name for #{num} may not contain ';'")
        out[num] = clean
    return out


class MatchMetadata(StrictModel):
    home_team: str = Field(default="Home", min_length=1, max_length=64)
    away_team: str = Field(default="Away", min_length=1, max_length=64)
    starting_server_jersey: int | None = Field(default=None, ge=1, le=99)
    home_roster: dict[int, str] = Field(default_factory=dict, description="Jersey # -> name.")
    away_roster: dict[int, str] = Field(default_factory=dict, description="Jersey # -> name.")
    switch_sides_mode: SwitchMode = "auto"
    starting_set_number: int = Field(default=1, ge=1, le=5)

    @field_validator("home_roster", "away_roster")
    @classmethod
    def _valid_roster(cls, v: dict[int, str]) -> dict[int, str]:
        return _clean_roster(v)


class AnalyzeRequest(StrictModel):
    video_path: str
    court_config_path: str
    rule_profile: RuleSetName = RuleSetName.NCAA_WOMEN
    metadata: MatchMetadata = Field(default_factory=MatchMetadata)
    reuse_perception_cache: bool = True
    rally_gap_frames: int | None = Field(
        default=None, ge=30, le=9000, description="Override the dead-ball gap that splits rallies."
    )
    ball_model: BallModelName = "fast"
    person_model: PersonModelName = "small"
    contact_engine: ContactEngineName = "legacy"


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


TERMINAL_STATUSES = frozenset({JobStatus.COMPLETED, JobStatus.FAILED})


class AnalyzeResponse(StrictModel):
    job_id: str
    status: JobStatus


class JobSummary(StrictModel):
    job_id: str
    status: JobStatus
    video_path: str
    court_config_path: str
    rule_profile: RuleSetName
    created_at: float
    stage: str | None = None
    frame_idx: int = 0
    total_frames: int | None = None
    n_events: int = 0
    error: str | None = None


# --------------------------------------------------------------------------- websocket messages
class ProgressMessage(StrictModel):
    type: Literal["progress"] = "progress"
    stage: str
    frame_idx: int = Field(..., ge=0)
    total_frames: int | None = None


class EventMessage(StrictModel):
    type: Literal["event"] = "event"
    event: SkillEvent


class StatusMessage(StrictModel):
    type: Literal["status"] = "status"
    status: JobStatus
    error: str | None = None


JobMessage = Annotated[
    ProgressMessage | EventMessage | StatusMessage, Field(discriminator="type")
]


# --------------------------------------------------------------------------- results
class VideoMeta(StrictModel):
    fps: float = Field(..., gt=0.0)
    n_frames: int = Field(..., ge=0)
    width: int
    height: int
    has_hud: bool = False


class JobTelemetry(StrictModel):
    job_id: str
    status: JobStatus
    rule_profile: RuleSetName
    metadata: MatchMetadata
    video: VideoMeta
    rallies: list[RallyTelemetry]
    segments: list[BallisticSegment3D]
    dvw: DvwValidation | None = None


class PlayersResponse(StrictModel):
    job_id: str
    frames: list[PlayerFrame]


# --------------------------------------------------------------------------- HITL edits
class EventPatch(StrictModel):
    """Partial edit. Only fields present in the body are applied; an explicit ``null`` clears."""

    skill: SkillCode | None = None
    evaluation: Evaluation | None = None
    jersey_number: int | None = Field(default=None, ge=1, le=99)
    court_side: Side | None = None
    start_zone: int | None = Field(default=None, ge=1, le=6)
    end_zone: int | None = Field(default=None, ge=1, le=6)
    note: str | None = Field(default=None, max_length=200)

    @model_validator(mode="after")
    def _required_fields_not_null(self) -> EventPatch:
        for name in ("skill", "evaluation", "court_side"):
            if name in self.model_fields_set and getattr(self, name) is None:
                raise ValueError(f"{name} cannot be cleared")
        return self


class EventCreate(StrictModel):
    rally_id: int | None = Field(default=None, description="Defaults to the rally nearest in time.")
    frame_idx: int = Field(..., ge=0)
    timestamp_s: float = Field(..., ge=0.0)
    court_side: Side
    skill: SkillCode
    evaluation: Evaluation = "!"
    jersey_number: int | None = Field(default=None, ge=1, le=99)
    start_zone: int | None = Field(default=None, ge=1, le=6)
    end_zone: int | None = Field(default=None, ge=1, le=6)
    note: str | None = Field(default=None, max_length=200)


class EventMutationResponse(StrictModel):
    event: SkillEvent | None = None
    deleted_event_id: str | None = None
    dvw: DvwValidation
