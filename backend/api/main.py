"""VolleyStudio v2.0 FastAPI application.

Run::

    uv run uvicorn backend.api.main:app --port 8000
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.api.jobs import JobManager, default_runner
from backend.api.routers import calibration, jobs, system
from backend.api.settings import ApiSettings
from backend.pipeline.types import Runner


def create_app(settings: ApiSettings | None = None, runner: Runner = default_runner) -> FastAPI:
    settings = settings or ApiSettings()
    manager = JobManager(settings, runner)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):  # type: ignore[no-untyped-def]
        yield
        manager.shutdown()

    app = FastAPI(title="VolleyStudio v2.0", version="2.0.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.jobs = manager
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Content-Range", "Accept-Ranges", "Content-Length", "X-DVW-Valid"],
    )
    app.include_router(system.router)
    app.include_router(calibration.router)
    app.include_router(jobs.router)
    if settings.frontend_dist.is_dir():
        app.mount("/", StaticFiles(directory=settings.frontend_dist, html=True), name="frontend")
    return app


app = create_app()
