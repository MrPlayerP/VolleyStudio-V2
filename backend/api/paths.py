"""Safe resolution of user-supplied file paths (confined to ``config/`` and ``data/``)."""

from __future__ import annotations

from pathlib import Path

from fastapi import HTTPException

from backend.api.settings import ApiSettings


def resolve_user_path(
    settings: ApiSettings,
    raw: str,
    *,
    roots: tuple[Path, ...],
    suffixes: tuple[str, ...] | None = None,
    must_exist: bool = True,
) -> Path:
    """Resolve ``raw`` (absolute or relative to the project root) inside one of ``roots``.

    Raises 400 for anything that escapes the allowed roots or has the wrong suffix, and 404
    when ``must_exist`` and the file is missing.
    """
    p = Path(raw)
    if not p.is_absolute():
        p = settings.root / p
    p = p.resolve()
    if not any(p.is_relative_to(r.resolve()) for r in roots):
        raise HTTPException(status_code=400, detail=f"Path outside allowed directories: {raw}")
    if suffixes is not None and p.suffix.lower() not in suffixes:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {p.suffix or raw}")
    if must_exist and not p.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {raw}")
    return p


def rel_to_root(settings: ApiSettings, p: Path) -> str:
    try:
        return str(p.resolve().relative_to(settings.root.resolve()))
    except ValueError:
        return str(p)
