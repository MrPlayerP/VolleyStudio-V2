"""End-to-end guard: data/golden_rally.mp4 must stay at its exact 8/8 benchmark."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.pipeline.regression import diff_golden, run_in_memory

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "data/golden_rally.mp4"
COURT = ROOT / "config/court_endline.json"
CACHE = ROOT / "data/cache/golden_rally__court_endline-89834fc6__NCAA_WOMEN.pkl"

needs_assets = pytest.mark.skipif(
    not (VIDEO.exists() and COURT.exists() and CACHE.exists()),
    reason="golden video, court config or perception cache missing",
)


@needs_assets
def test_golden_rally_exact_8_of_8() -> None:
    res = run_in_memory(VIDEO, COURT, CACHE)
    assert diff_golden(res) == []
