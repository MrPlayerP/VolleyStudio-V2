"""Tracklet chain + piecewise-arc breakpoints (backend.brain.ballistic_tracker), pure synthetic data."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from backend.brain.ballistic_tracker import TrajectoryConfig, build_ball_track, find_breakpoints
from backend.schemas.telemetry import BallObservation2D

FPS = 30.0
SCALE = 85.0
A_G = 9.81 / (FPS * FPS) * SCALE  # image-vertical gravity, px/frame^2 (~0.93)


def ppm(_f: int) -> float:
    return SCALE


def _valley(n_in: int = 20, n_out: int = 25, noise: float = 0.5, seed: int = 3) -> list[tuple[int, float, float]]:
    """Ball falls under gravity, is hit upward at frame ``n_in``, then flies a new gravity arc."""
    rng = np.random.default_rng(seed)
    pts: list[tuple[int, float, float]] = []
    for t in range(n_in):
        pts.append((t, 300.0 + 5.0 * t, 200.0 + 0.5 * A_G * t * t))
    y_hit = 200.0 + 0.5 * A_G * n_in * n_in
    for s in range(n_out):
        pts.append((n_in + s, 300.0 + 5.0 * (n_in + s), y_hit - 20.0 * s + 0.5 * A_G * s * s))
    return [(f, x + rng.normal(0, noise), y + rng.normal(0, noise)) for f, x, y in pts]


def _obs(pts: list[tuple[int, float, float]]) -> list[BallObservation2D]:
    return [
        BallObservation2D(frame_idx=f, timestamp_s=f / FPS, pixel_xy=(x, y), confidence=0.8, source="vballnet")
        for f, x, y in pts
    ]


def test_single_gravity_arc_has_no_breakpoint() -> None:
    pts = [(t, 300.0 + 6.0 * t, 400.0 - 15.0 * t + 0.5 * A_G * t * t) for t in range(45)]
    assert find_breakpoints(_obs(pts), ppm, FPS) == []


def test_upward_acceleration_valley_is_a_breakpoint() -> None:
    """Down-then-up is one quadratic in image space but not one gravity arc: the prior must cut it."""
    bps = find_breakpoints(_obs(_valley()), ppm, FPS)
    assert len(bps) == 1
    assert abs(bps[0].frame - 20) <= 2 and bps[0].dv_m_s > 3.0


def test_hidden_contact_in_a_hole_is_found_by_the_gap_rule() -> None:
    pts = [p for p in _valley() if not 18 <= p[0] <= 22]  # contact frame is unobserved
    bps = find_breakpoints(_obs(pts), ppm, FPS)
    assert len(bps) == 1 and 17 <= bps[0].frame <= 23


def test_breakpoints_ignore_interpolated_observations() -> None:
    obs = _obs(_valley())
    filled = [o.model_copy(update={"source": "interpolated"}) if 17 <= o.frame_idx <= 23 else o for o in obs]
    bps = find_breakpoints(filled, ppm, FPS)
    assert len(bps) == 1 and 17 <= bps[0].frame <= 23


def test_chain_follows_moving_ball_and_drops_static_hotspot() -> None:
    cands: dict[int, list[tuple[float, float, float]]] = {}
    for f, x, y in _valley():
        cands[f] = [(x, y, 0.8), (1700.0, 280.0, 0.9)]  # a brighter static false peak in every frame
    res = build_ball_track(cands, {}, ppm, FPS)
    assert len(res.chains) == 1
    xs = [o.pixel_xy[0] for o in res.observations]
    assert max(xs) < 1000.0  # the hotspot at x=1700 never enters the track
    assert len(res.observations) >= 40


def test_single_frame_outliers_do_not_break_the_chain() -> None:
    cands: dict[int, list[tuple[float, float, float]]] = {f: [(x, y, 0.8)] for f, x, y in _valley()}
    cands[10].append((1500.0, 900.0, 0.95))  # far single-frame blip
    res = build_ball_track(cands, {}, ppm, FPS)
    assert len(res.chains) == 1
    assert all(o.pixel_xy[0] < 1000.0 for o in res.observations)


def test_dead_time_between_balls_splits_chains() -> None:
    first = [(f, x, y) for f, x, y in _valley()]
    second = [(f + 400, x, y) for f, x, y in _valley(seed=9)]
    cands = {f: [(x, y, 0.8)] for f, x, y in first + second}
    res = build_ball_track(cands, {}, ppm, FPS)
    assert len(res.chains) == 2
    assert res.chains[0].end_frame < res.chains[1].start_frame


def test_ball_leaving_and_reentering_the_frame_is_one_chain() -> None:
    """A 25-frame hole is bridged only when the ball exits and re-enters through an image border."""
    arc = [(t, 600.0 + 3.0 * t, -60.0 + 0.4 * (t - 22) ** 2) for t in range(46)]  # apex above the top edge
    pts = [(f, x, y) for f, x, y in arc if y > 0.0]  # off-screen frames are unobserved
    assert pts[-1][0] - pts[0][0] > 40 and any(25 <= b[0] - a[0] for a, b in itertools.pairwise(pts))
    cands = {f: [(x, y, 0.8)] for f, x, y in pts}
    bridged = build_ball_track(cands, {}, ppm, FPS, frame_size_wh=(1920, 1024))
    assert len(bridged.chains) == 1
    no_size = build_ball_track(cands, {}, ppm, FPS)  # without the image size a 25-frame hole is a break
    assert len(no_size.chains) == 2


def test_config_is_metric_not_pixel() -> None:
    cfg = TrajectoryConfig()
    assert cfg.max_speed_m_s > 0 and cfg.static_spread_m > 0
    with pytest.raises(ValueError):
        TrajectoryConfig(max_miss=-1)
