"""One-command launcher: build the frontend if needed, then serve app + API on one port.

Usage::

    uv run python scripts/start_app.py [--host 127.0.0.1] [--port 8000] [--rebuild] [--no-browser]

The FastAPI app serves ``frontend/dist`` at ``/`` alongside ``/api`` and ``/api/ws``.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FRONTEND = ROOT / "frontend"
DIST_INDEX = FRONTEND / "dist" / "index.html"
SOURCE_PATHS = ("src", "index.html", "package.json", "vite.config.ts")


def _newest_mtime(paths: list[Path]) -> float:
    latest = 0.0
    for p in paths:
        if p.is_file():
            latest = max(latest, p.stat().st_mtime)
        elif p.is_dir():
            latest = max([latest, *(f.stat().st_mtime for f in p.rglob("*") if f.is_file())])
    return latest


def build_is_stale(frontend: Path = FRONTEND) -> bool:
    """True when ``dist/index.html`` is missing or older than any frontend source file."""
    index = frontend / "dist" / "index.html"
    if not index.is_file():
        return True
    return _newest_mtime([frontend / name for name in SOURCE_PATHS]) > index.stat().st_mtime


def ensure_frontend_built(*, rebuild: bool = False) -> bool:
    """Build ``frontend/dist`` when missing/stale/forced. Returns False if it cannot be built."""
    if not rebuild and not build_is_stale():
        return True
    npm = shutil.which("npm")
    if npm is None:
        if DIST_INDEX.is_file():
            print("npm not found; serving the existing (possibly stale) frontend build.")
            return True
        print("error: npm is not installed and frontend/dist is missing.\n"
              "Install Node.js (https://nodejs.org) or run the API only with "
              "`uv run uvicorn backend.api.main:app`.", file=sys.stderr)
        return False
    if not (FRONTEND / "node_modules").is_dir():
        print("Installing frontend dependencies (npm install)...", flush=True)
        subprocess.run([npm, "install"], cwd=FRONTEND, check=True)
    print("Building frontend (npm run build)...", flush=True)
    subprocess.run([npm, "run", "build"], cwd=FRONTEND, check=True)
    return DIST_INDEX.is_file()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--rebuild", action="store_true", help="force `npm run build`")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    try:
        if not ensure_frontend_built(rebuild=args.rebuild):
            return 1
    except subprocess.CalledProcessError as exc:
        print(f"error: frontend build failed ({exc})", file=sys.stderr)
        return 1

    url = f"http://{'localhost' if args.host in ('0.0.0.0', '127.0.0.1') else args.host}:{args.port}/"
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, args=(url,)).start()
    print(f"VolleyStudio v2.0 -> {url}  (API docs: {url}docs)", flush=True)

    import uvicorn

    uvicorn.run("backend.api.main:app", host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
