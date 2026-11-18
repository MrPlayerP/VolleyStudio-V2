"""In-process job manager: background pipeline runs, message log for WebSocket replay, HITL edits."""

from __future__ import annotations

import logging
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import BaseModel

from backend.api.settings import ApiSettings
from backend.exporters.dvw_writer import DvwValidation, validate_dvw, write_dvw
from backend.pipeline.types import PipelineCallbacks, PipelineResult, RunContext, Runner
from backend.schemas.api import (
    TERMINAL_STATUSES,
    AnalyzeRequest,
    EventCreate,
    EventMessage,
    EventPatch,
    JobMessage,
    JobStatus,
    JobSummary,
    JobTelemetry,
    PlayersResponse,
    ProgressMessage,
    StatusMessage,
    VideoMeta,
)
from backend.schemas.telemetry import (
    BallisticSegment3D,
    PlayerFrame,
    RallyTelemetry,
    SkillEvent,
)

log = logging.getLogger(__name__)

JOB_FILE = "job.json"
PLAYERS_FILE = "players.json"


class JobNotFoundError(KeyError):
    pass


class EventNotFoundError(KeyError):
    pass


class JobStateError(RuntimeError):
    """Operation not valid for the job's current state (e.g. editing a running job)."""


def default_runner(ctx: RunContext, callbacks: PipelineCallbacks) -> PipelineResult:
    from backend.pipeline.runner import run_job  # heavy model imports stay lazy

    return run_job(ctx, callbacks)


class PersistedJob(BaseModel):
    job_id: str
    request: AnalyzeRequest
    status: JobStatus
    created_at: float
    error: str | None = None
    video: VideoMeta | None = None
    rallies: list[RallyTelemetry] = []
    segments: list[BallisticSegment3D] = []
    dvw: DvwValidation | None = None


class Job:
    """Mutable job state. All mutation goes through ``lock``."""

    def __init__(self, job_id: str, request: AnalyzeRequest, job_dir: Path) -> None:
        self.job_id = job_id
        self.request = request
        self.job_dir = job_dir
        self.created_at = time.time()
        self.status = JobStatus.QUEUED
        self.error: str | None = None
        self.stage: str | None = None
        self.frame_idx = 0
        self.total_frames: int | None = None
        self.video: VideoMeta | None = None
        self.rallies: list[RallyTelemetry] = []
        self.segments: list[BallisticSegment3D] = []
        self.dvw: DvwValidation | None = None
        self.player_frames: list[PlayerFrame] = []
        self.dvw_path: Path | None = None
        self.hud_path: Path | None = None
        self.source_video: Path | None = None
        self.lock = threading.RLock()
        self._messages: list[JobMessage] = []

    # ------------------------------------------------------------------ message log
    def append(self, msg: JobMessage) -> None:
        with self.lock:
            self._messages.append(msg)

    def set_status(self, status: JobStatus, error: str | None = None) -> None:
        """Flip status and log it atomically, so ``terminal`` implies the log is complete."""
        with self.lock:
            self.status = status
            self.error = error
            self._messages.append(StatusMessage(status=status, error=error))

    def read_from(self, cursor: int) -> tuple[list[JobMessage], bool]:
        """Messages after ``cursor`` plus whether the job is terminal (log fully drained)."""
        with self.lock:
            return self._messages[cursor:], self.status in TERMINAL_STATUSES

    # ------------------------------------------------------------------ views
    def summary(self) -> JobSummary:
        with self.lock:
            return JobSummary(
                job_id=self.job_id,
                status=self.status,
                video_path=self.request.video_path,
                court_config_path=self.request.court_config_path,
                rule_profile=self.request.rule_profile,
                created_at=self.created_at,
                stage=self.stage,
                frame_idx=self.frame_idx,
                total_frames=self.total_frames,
                n_events=sum(len(r.events) for r in self.rallies),
                error=self.error,
            )

    def telemetry(self) -> JobTelemetry:
        with self.lock:
            if self.video is None:
                raise JobStateError(f"Job {self.job_id} has no results yet ({self.status.value})")
            return JobTelemetry(
                job_id=self.job_id,
                status=self.status,
                rule_profile=self.request.rule_profile,
                metadata=self.request.metadata,
                video=self.video.model_copy(
                    update={"has_hud": self.hud_path is not None and self.hud_path.is_file()}
                ),
                rallies=[r.model_copy(deep=True) for r in self.rallies],
                segments=list(self.segments),
                dvw=self.dvw,
            )

    def players(self) -> PlayersResponse:
        with self.lock:
            return PlayersResponse(job_id=self.job_id, frames=list(self.player_frames))


class JobManager:
    def __init__(
        self,
        settings: ApiSettings,
        runner: Runner = default_runner,
        *,
        max_workers: int = 1,
    ) -> None:
        self.settings = settings
        self.runner = runner
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        # one worker: model inference is GPU/ANE-bound, so analyses run one at a time
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="analysis")
        self.settings.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._load_persisted()

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------ lookup
    def get(self, job_id: str) -> Job:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise JobNotFoundError(job_id)
        return job

    def all_jobs(self) -> list[Job]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    # ------------------------------------------------------------------ submit / run
    def submit(self, request: AnalyzeRequest, video: Path, court_config: Path) -> Job:
        job = self._new_job(request, video)
        ctx = RunContext(
            request=request,
            video=video,
            court_config=court_config,
            job_dir=job.job_dir,
            cache_dir=self.settings.cache_dir,
        )
        self._pool.submit(self._run, job, ctx)
        return job

    def _new_job(self, request: AnalyzeRequest, video: Path) -> Job:
        job_id = uuid.uuid4().hex[:12]
        job_dir = self.settings.jobs_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        job = Job(job_id, request, job_dir)
        job.source_video = video
        with self._lock:
            self._jobs[job_id] = job
        job.append(StatusMessage(status=JobStatus.QUEUED))
        return job

    def _run(self, job: Job, ctx: RunContext) -> None:
        job.set_status(JobStatus.RUNNING)

        def on_progress(stage: str, frame_idx: int, total: int | None) -> None:
            with job.lock:
                job.stage, job.frame_idx = stage, frame_idx
                if total is not None:
                    job.total_frames = total
                job.append(ProgressMessage(stage=stage, frame_idx=frame_idx, total_frames=total))

        def on_event(ev: SkillEvent) -> None:
            job.append(EventMessage(event=ev))

        try:
            result = self.runner(
                ctx, PipelineCallbacks(on_progress=on_progress, on_event=on_event)
            )
            self._adopt_result(job, result)
        except Exception as exc:  # noqa: BLE001 - surfaced to the client as a failed job
            traceback.print_exc()
            job.set_status(JobStatus.FAILED, error=f"{type(exc).__name__}: {exc}")
            self._persist(job)

    def _adopt_result(self, job: Job, result: PipelineResult) -> None:
        with job.lock:
            job.rallies = result.rallies
            job.segments = result.segments
            job.player_frames = result.player_frames
            job.dvw = result.dvw
            job.dvw_path = result.dvw_path
            job.hud_path = result.hud_path
            job.video = VideoMeta(
                fps=result.fps,
                n_frames=result.n_frames,
                width=result.width,
                height=result.height,
                has_hud=result.hud_path is not None and result.hud_path.is_file(),
            )
            job.total_frames = result.n_frames
            job.set_status(JobStatus.COMPLETED)
            self._persist(job)

    # ------------------------------------------------------------------ persistence
    def _persist(self, job: Job) -> None:
        with job.lock:
            data = PersistedJob(
                job_id=job.job_id,
                request=job.request,
                status=job.status,
                created_at=job.created_at,
                error=job.error,
                video=job.video,
                rallies=job.rallies,
                segments=job.segments,
                dvw=job.dvw,
            )
            (job.job_dir / JOB_FILE).write_text(data.model_dump_json())
            if job.player_frames:
                players = PlayersResponse(job_id=job.job_id, frames=job.player_frames)
                (job.job_dir / PLAYERS_FILE).write_text(players.model_dump_json())

    def _load_persisted(self) -> None:
        for f in sorted(self.settings.jobs_dir.glob(f"*/{JOB_FILE}")):
            try:
                data = PersistedJob.model_validate_json(f.read_text())
            except ValueError as exc:  # corrupt/outdated job.json: skip it, keep serving
                log.warning("Skipping unreadable job file %s: %s", f, exc)
                continue
            job = Job(data.job_id, data.request, f.parent)
            job.created_at = data.created_at
            job.video, job.rallies, job.segments, job.dvw = (
                data.video, data.rallies, data.segments, data.dvw,
            )
            job.source_video = self._resolve_video(data.request.video_path)
            stem = job.source_video.stem if job.source_video else Path(data.request.video_path).stem
            dvw, hud = f.parent / f"{stem}.dvw", f.parent / f"{stem}_hud.mp4"
            job.dvw_path = dvw if dvw.is_file() else None
            job.hud_path = hud if hud.is_file() else None
            pf = f.parent / PLAYERS_FILE
            if pf.is_file():
                job.player_frames = PlayersResponse.model_validate_json(pf.read_text()).frames
            if data.status in TERMINAL_STATUSES:
                job.append(StatusMessage(status=JobStatus.RUNNING))
                for r in job.rallies:
                    for ev in r.events:
                        job.append(EventMessage(event=ev))
                job.set_status(data.status, data.error)
            else:  # server stopped mid-run
                job.set_status(JobStatus.FAILED, error="Interrupted by server restart")
            self._jobs[job.job_id] = job

    def _resolve_video(self, raw: str) -> Path:
        p = Path(raw)
        return (p if p.is_absolute() else self.settings.root / p).resolve()

    # ------------------------------------------------------------------ HITL edits
    def _editable(self, job_id: str) -> Job:
        job = self.get(job_id)
        if job.status != JobStatus.COMPLETED:
            raise JobStateError(f"Job {job_id} is {job.status.value}; results cannot be edited")
        return job

    @staticmethod
    def _find(job: Job, event_id: str) -> tuple[RallyTelemetry, int]:
        for r in job.rallies:
            for i, ev in enumerate(r.events):
                if ev.event_id == event_id:
                    return r, i
        raise EventNotFoundError(event_id)

    def patch_event(self, job_id: str, event_id: str, patch: EventPatch) -> tuple[SkillEvent, DvwValidation]:
        job = self._editable(job_id)
        with job.lock:
            rally, i = self._find(job, event_id)
            changes = patch.model_dump(exclude_unset=True)
            if "court_side" in changes:
                changes["team_role"] = "home" if changes["court_side"] == "side_a" else "away"
            ev = rally.events[i].model_copy(update={**changes, "verified": True, "committed": True})
            rally.events[i] = SkillEvent.model_validate(ev.model_dump())
            return rally.events[i], self._regenerate(job)

    def create_event(self, job_id: str, body: EventCreate) -> tuple[SkillEvent, DvwValidation]:
        job = self._editable(job_id)
        with job.lock:
            if not job.rallies:
                raise JobStateError("Job has no rallies to attach a new event to")
            rally = self._pick_rally(job, body)
            used = [
                int(e.event_id.rsplit("-M", 1)[1])
                for r in job.rallies for e in r.events
                if e.event_id.startswith(f"R{rally.rally_id:03d}-M")
            ]
            ev = SkillEvent(
                event_id=f"R{rally.rally_id:03d}-M{max(used, default=0) + 1:03d}",
                frame_idx=body.frame_idx,
                timestamp_s=body.timestamp_s,
                court_side=body.court_side,
                team_role="home" if body.court_side == "side_a" else "away",
                jersey_number=body.jersey_number,
                skill=body.skill,
                evaluation=body.evaluation,
                start_zone=body.start_zone,
                end_zone=body.end_zone,
                committed=True,
                verified=True,
                note=body.note or "added_by_coach",
            )
            rally.events.append(ev)
            rally.events.sort(key=lambda e: (e.frame_idx, e.event_id))
            return ev, self._regenerate(job)

    @staticmethod
    def _pick_rally(job: Job, body: EventCreate) -> RallyTelemetry:
        if body.rally_id is not None:
            for r in job.rallies:
                if r.rally_id == body.rally_id:
                    return r
            raise EventNotFoundError(f"rally {body.rally_id}")

        def distance(r: RallyTelemetry) -> int:
            frames = [e.frame_idx for e in r.events]
            if not frames:
                return 10**9
            lo, hi = min(frames), max(frames)
            return 0 if lo <= body.frame_idx <= hi else min(abs(body.frame_idx - lo), abs(body.frame_idx - hi))

        return min(job.rallies, key=distance)

    def delete_event(self, job_id: str, event_id: str) -> DvwValidation:
        job = self._editable(job_id)
        with job.lock:
            rally, i = self._find(job, event_id)
            del rally.events[i]
            return self._regenerate(job)

    def _regenerate(self, job: Job) -> DvwValidation:
        """Rewrite the ``.dvw`` from the edited events, re-validate, and persist."""
        if job.dvw_path is None:
            stem = job.source_video.stem if job.source_video else job.job_id
            job.dvw_path = job.job_dir / f"{stem}.dvw"
        meta = job.request.metadata
        write_dvw(
            job.rallies,
            job.dvw_path,
            home_name=meta.home_team,
            away_name=meta.away_team,
            home_roster=meta.home_roster,
            away_roster=meta.away_roster,
        )
        job.dvw = validate_dvw(job.dvw_path)
        self._persist(job)
        return job.dvw
