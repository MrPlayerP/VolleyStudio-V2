"""FastAPI dependency accessors."""

from __future__ import annotations

from fastapi import Request, WebSocket

from backend.api.jobs import JobManager
from backend.api.settings import ApiSettings


def get_settings(request: Request) -> ApiSettings:
    return request.app.state.settings


def get_jobs(request: Request) -> JobManager:
    return request.app.state.jobs


def get_jobs_ws(websocket: WebSocket) -> JobManager:
    return websocket.app.state.jobs
