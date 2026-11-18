"""Health and discovery endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends

from backend.api.deps import get_jobs, get_settings
from backend.api.jobs import JobManager
from backend.api.paths import rel_to_root
from backend.api.settings import ApiSettings
from backend.ingest.stream_reader import StreamReader
from backend.schemas.api import ConfigsResponse, CourtConfigInfo, HealthResponse, VideoInfo
from backend.schemas.rules_config import RuleSetName
from backend.schemas.telemetry import CourtViewProfile

router = APIRouter(prefix="/api", tags=["system"])

API_VERSION = "2.0.0"


@router.get("/health", response_model=HealthResponse)
def health(jobs: Annotated[JobManager, Depends(get_jobs)]) -> HealthResponse:
    return HealthResponse(version=API_VERSION, n_jobs=len(jobs))


def _video_info(settings: ApiSettings, path: Path) -> VideoInfo:
    info = VideoInfo(
        path=rel_to_root(settings, path), name=path.name, size_bytes=path.stat().st_size
    )
    try:
        with StreamReader(path) as reader:
            si = reader.info
            return info.model_copy(
                update={"fps": si.fps, "n_frames": si.n_frames, "width": si.width, "height": si.height}
            )
    except Exception:  # noqa: BLE001 - unreadable file is still listed, without metadata
        return info


def _court_profile(path: Path) -> CourtViewProfile | None:
    try:
        return CourtViewProfile.model_validate_json(path.read_text())
    except ValueError:
        return None


@router.get("/configs", response_model=ConfigsResponse)
def configs(settings: Annotated[ApiSettings, Depends(get_settings)]) -> ConfigsResponse:
    courts: list[CourtConfigInfo] = []
    for f in sorted(settings.config_dir.glob("*.json")):
        prof = _court_profile(f)
        if prof is None:  # not a court profile (e.g. last_telemetry.json)
            continue
        courts.append(
            CourtConfigInfo(
                path=rel_to_root(settings, f),
                view_name=prof.view_name,
                rule_profile=prof.rule_profile,
                image_size=prof.image_size,
                source_video=prof.source_video,
            )
        )
    # Non-recursive on purpose: generated videos under data/jobs/ must not show up as sources.
    videos = [
        _video_info(settings, f)
        for f in sorted(settings.data_dir.glob("*.mp4"))
        if not f.name.endswith("_hud.mp4")
    ]
    return ConfigsResponse(court_configs=courts, videos=videos, rule_profiles=list(RuleSetName))
