"""Light-weight pipeline contracts (no model imports) shared by the runner and the API."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from backend.exporters.dvw_writer import DvwValidation
from backend.schemas.api import AnalyzeRequest
from backend.schemas.telemetry import (
    BallisticSegment3D,
    ContactEvent,
    PlayerFrame,
    RallyTelemetry,
    SkillEvent,
)

ProgressFn = Callable[[str, int, int | None], None]
EventFn = Callable[[SkillEvent], None]
LogFn = Callable[[str], None]


@dataclass
class PipelineCallbacks:
    on_progress: ProgressFn = lambda _stage, _i, _n: None
    on_event: EventFn = lambda _ev: None
    log: LogFn = lambda _msg: None


@dataclass
class PipelineResult:
    rallies: list[RallyTelemetry]
    segments: list[BallisticSegment3D]
    player_frames: list[PlayerFrame]
    fps: float
    n_frames: int
    width: int
    height: int
    dvw: DvwValidation
    dvw_path: Path
    hud_path: Path | None
    jerseys: dict[int, int] = field(default_factory=dict)
    contacts: list[ContactEvent] = field(default_factory=list)


@dataclass(frozen=True)
class RunContext:
    """Resolved inputs for one analysis job."""

    request: AnalyzeRequest
    video: Path
    court_config: Path
    job_dir: Path
    cache_dir: Path

    @property
    def dvw_path(self) -> Path:
        return self.job_dir / f"{self.video.stem}.dvw"

    @property
    def hud_path(self) -> Path:
        return self.job_dir / f"{self.video.stem}_hud.mp4"


Runner = Callable[[RunContext, PipelineCallbacks], PipelineResult]
