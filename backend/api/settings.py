"""Runtime paths and options for the API (overridable in tests)."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]


class ApiSettings(BaseModel):
    root: Path = ROOT
    config_dir: Path = ROOT / "config"
    data_dir: Path = ROOT / "data"
    jobs_dir: Path = ROOT / "data" / "jobs"
    cache_dir: Path = ROOT / "data" / "cache"
    frontend_dist: Path = ROOT / "frontend" / "dist"
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )
    ws_poll_interval_s: float = Field(default=0.1, gt=0.0)

    @classmethod
    def from_root(cls, root: Path) -> ApiSettings:
        root = Path(root).resolve()
        return cls(
            root=root,
            config_dir=root / "config",
            data_dir=root / "data",
            jobs_dir=root / "data" / "jobs",
            cache_dir=root / "data" / "cache",
            frontend_dist=root / "frontend" / "dist",
        )
