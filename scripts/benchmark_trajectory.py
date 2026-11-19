"""Regression harness: golden 8/8 + Multi-Rally checkpoints, computed fully in memory.

Usage::

    uv run python scripts/benchmark_trajectory.py [--clip golden|multi|both]

Reads the perception caches under ``data/cache/`` and never writes to them or to job dirs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.pipeline.regression import (
    BenchResult,
    diff_golden,
    diff_multi,
    format_events,
    run_in_memory,
)

COURT = ROOT / "config/court_endline.json"
CLIPS = {
    "golden": (
        ROOT / "data/golden_rally.mp4",
        ROOT / "data/cache/golden_rally__court_endline-89834fc6__NCAA_WOMEN.pkl",
        diff_golden,
    ),
    "multi": (
        ROOT / "data/Multi-Rally Video.mp4",
        ROOT / "data/cache/Multi-Rally Video__court_endline-89834fc6__NCAA_WOMEN.pkl",
        diff_multi,
    ),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", choices=["golden", "multi", "both"], default="both")
    ap.add_argument("--ball-model", choices=["fast", "v4c"], default="fast")
    ap.add_argument("--engine", choices=["legacy", "unified"], default="legacy")
    args = ap.parse_args()

    names = list(CLIPS) if args.clip == "both" else [args.clip]
    failed = False
    for name in names:
        video, cache, differ = CLIPS[name]
        res: BenchResult = run_in_memory(
            video, COURT, cache, ball_model=args.ball_model, contact_engine=args.engine
        )
        res.diffs = differ(res)
        print(format_events(res))
        print(f"  -> {'PASS' if res.ok else 'FAIL'}")
        for d in res.diffs:
            print(f"     {d}")
        failed |= not res.ok
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
