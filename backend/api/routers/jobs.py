"""Analysis jobs: launch, stream progress, fetch telemetry, HITL edits, video and .dvw export."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from starlette.responses import Response

from backend.api.deps import get_jobs, get_jobs_ws, get_settings
from backend.api.jobs import (
    EventNotFoundError,
    Job,
    JobManager,
    JobNotFoundError,
    JobStateError,
)
from backend.api.paths import resolve_user_path
from backend.api.settings import ApiSettings
from backend.api.video import range_file_response
from backend.schemas.api import (
    AnalyzeRequest,
    AnalyzeResponse,
    EventCreate,
    EventMutationResponse,
    EventPatch,
    JobSummary,
    JobTelemetry,
    PlayersResponse,
)

router = APIRouter(prefix="/api", tags=["jobs"])

Jobs = Annotated[JobManager, Depends(get_jobs)]
VIDEO_SUFFIXES = (".mp4", ".mov", ".avi")


def _job(jobs: JobManager, job_id: str) -> Job:
    try:
        return jobs.get(job_id)
    except JobNotFoundError:
        raise HTTPException(status_code=404, detail=f"Unknown job: {job_id}") from None


@router.post("/analyze", response_model=AnalyzeResponse, status_code=202)
def analyze(
    body: AnalyzeRequest, jobs: Jobs, settings: Annotated[ApiSettings, Depends(get_settings)]
) -> AnalyzeResponse:
    video = resolve_user_path(
        settings, body.video_path, roots=(settings.data_dir,), suffixes=VIDEO_SUFFIXES
    )
    cfg = resolve_user_path(
        settings, body.court_config_path, roots=(settings.config_dir,), suffixes=(".json",)
    )
    job = jobs.submit(body, video, cfg)
    return AnalyzeResponse(job_id=job.job_id, status=job.status)


@router.get("/jobs", response_model=list[JobSummary])
def list_jobs(jobs: Jobs) -> list[JobSummary]:
    return [j.summary() for j in jobs.all_jobs()]


@router.get("/jobs/{job_id}", response_model=JobSummary)
def get_job(job_id: str, jobs: Jobs) -> JobSummary:
    return _job(jobs, job_id).summary()


@router.websocket("/ws/jobs/{job_id}")
async def job_socket(websocket: WebSocket, job_id: str) -> None:
    jobs = get_jobs_ws(websocket)
    try:
        job = jobs.get(job_id)
    except JobNotFoundError:
        await websocket.close(code=4404, reason="unknown job")
        return
    poll = websocket.app.state.settings.ws_poll_interval_s
    await websocket.accept()
    cursor = 0
    try:
        while True:
            messages, terminal = job.read_from(cursor)
            for msg in messages:
                await websocket.send_text(msg.model_dump_json())
            cursor += len(messages)
            if terminal:
                # Job already finished (or just did): the log is fully replayed, so close
                # now instead of sleeping one more poll interval.
                break
            await asyncio.sleep(poll)
        await websocket.close()
    except WebSocketDisconnect:
        return


@router.get("/jobs/{job_id}/telemetry", response_model=JobTelemetry)
def telemetry(job_id: str, jobs: Jobs) -> JobTelemetry:
    try:
        return _job(jobs, job_id).telemetry()
    except JobStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/jobs/{job_id}/players", response_model=PlayersResponse)
def players(job_id: str, jobs: Jobs) -> PlayersResponse:
    return _job(jobs, job_id).players()


# --------------------------------------------------------------------------- HITL edits
def _mutate(job_id: str, jobs: JobManager, fn):  # type: ignore[no-untyped-def]
    _job(jobs, job_id)
    try:
        return fn()
    except EventNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Not found: {exc.args[0]}") from exc
    except JobStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.patch("/jobs/{job_id}/events/{event_id}", response_model=EventMutationResponse)
def patch_event(
    job_id: str, event_id: str, body: EventPatch, jobs: Jobs
) -> EventMutationResponse:
    ev, dvw = _mutate(job_id, jobs, lambda: jobs.patch_event(job_id, event_id, body))
    return EventMutationResponse(event=ev, dvw=dvw)


@router.post("/jobs/{job_id}/events", response_model=EventMutationResponse, status_code=201)
def create_event(job_id: str, body: EventCreate, jobs: Jobs) -> EventMutationResponse:
    ev, dvw = _mutate(job_id, jobs, lambda: jobs.create_event(job_id, body))
    return EventMutationResponse(event=ev, dvw=dvw)


@router.delete("/jobs/{job_id}/events/{event_id}", response_model=EventMutationResponse)
def delete_event(job_id: str, event_id: str, jobs: Jobs) -> EventMutationResponse:
    dvw = _mutate(job_id, jobs, lambda: jobs.delete_event(job_id, event_id))
    return EventMutationResponse(deleted_event_id=event_id, dvw=dvw)


# --------------------------------------------------------------------------- media / export
@router.get("/jobs/{job_id}/video")
def video(
    job_id: str,
    jobs: Jobs,
    settings: Annotated[ApiSettings, Depends(get_settings)],
    kind: Literal["source", "hud"] = "source",
    range: Annotated[str | None, Header()] = None,
) -> Response:
    job = _job(jobs, job_id)
    path: Path | None
    if kind == "hud":
        path = job.hud_path
    else:
        path = resolve_user_path(
            settings, job.request.video_path, roots=(settings.data_dir,), suffixes=VIDEO_SUFFIXES
        )
    if path is None or not path.is_file():
        raise HTTPException(status_code=404, detail=f"No {kind} video for job {job_id}")
    return range_file_response(path, range)


@router.get("/jobs/{job_id}/export/dvw")
def export_dvw(job_id: str, jobs: Jobs) -> FileResponse:
    job = _job(jobs, job_id)
    if job.dvw_path is None or not job.dvw_path.is_file():
        raise HTTPException(status_code=404, detail=f"No .dvw available for job {job_id}")
    return FileResponse(
        job.dvw_path,
        media_type="application/octet-stream",
        filename=job.dvw_path.name,
        headers={"X-DVW-Valid": "true" if job.dvw is not None and job.dvw.ok else "false"},
    )
