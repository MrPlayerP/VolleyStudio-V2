"""Tracklet-first ball trajectory engine: candidates -> Kalman tracklets -> global chain -> breakpoints.

Stage A (this section): per-frame ball heatmap peaks (VballNetV4c and/or RF-DETR) are linked into
constant-acceleration Kalman tracklets (Mahalanobis gated), junk tracklets are dropped (too short, static
hotspots), and a max-weight path through the tracklet DAG picks the ball: at most one ball per frame,
chain breaks where the ball is out of play. All thresholds are metric (meters, m/s, frames at ``fps``)
and are converted to pixels with a caller-supplied local scale, so nothing depends on resolution,
camera angle, clip length or frame index.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from pydantic import BaseModel, Field

from backend.schemas.telemetry import BallChain, BallObservation2D, BallTracklet, TrackedPerson

BallCandidate = tuple[float, float, float]  # (x_px, y_px, confidence)
PxPerM = Callable[[int], float]  # frame_idx -> local image scale (px per meter)


class TrajectoryConfig(BaseModel):
    """Metric thresholds for tracklet building and chaining."""

    # --- candidate filtering / fusion
    min_conf: float = Field(default=0.30, ge=0.0, le=1.0)
    agree_m: float = Field(default=0.35, gt=0.0, description="V4c / RF-DETR agreement radius.")
    shoe_rel_y: float = Field(default=0.58, ge=0.0, le=1.0, description="Peaks below this bbox height fraction are 'low'.")
    shoe_conf_factor: float = Field(default=0.6, gt=0.0, le=1.0, description="Weight of a lower-body peak; it may join but never start a tracklet.")
    # --- kalman tracklets
    meas_sigma_m: float = Field(default=0.04, gt=0.0)
    accel_walk_m_s2: float = Field(default=6.0, gt=0.0, description="Per-frame std of the accel random walk.")
    gate_chi2: float = Field(default=13.8, gt=0.0, description="2-dof Mahalanobis gate (99.9%).")
    max_speed_m_s: float = Field(default=35.0, gt=0.0)
    max_miss: int = Field(default=4, ge=0)
    min_points: int = Field(default=4, ge=2)
    static_spread_m: float = Field(default=0.5, gt=0.0)
    static_min_frames: int = Field(default=6, ge=1)
    # --- chain
    max_link_gap_frames: int = Field(default=18, ge=1)
    max_overlap_frames: int = Field(
        default=3, ge=0, description="Frames a successor may overlap its predecessor (its stale tail is trimmed)."
    )
    max_out_of_view_gap_frames: int = Field(default=45, ge=1, description="Gap allowed across an image border.")
    border_frac: float = Field(default=0.08, ge=0.0, le=0.5, description="Border band as a fraction of the image size.")
    link_slack_m: float = Field(default=0.6, ge=0.0)
    link_gap_cost: float = Field(default=0.05, ge=0.0)
    link_dist_cost: float = Field(default=0.3, ge=0.0)
    point_baseline_conf: float = Field(default=0.10, ge=0.0, description="Per-point score = conf - baseline.")
    start_penalty: float = Field(default=4.0, ge=0.0, description="Score a tracklet needs to open a new chain.")
    # --- piecewise-ballistic breakpoints
    bp_sigma_m: float = Field(default=0.05, gt=0.0, description="Per-point position noise (m) in the arc fit.")
    bp_penalty: float = Field(default=60.0, ge=0.0, description="Chi-square cost of opening a new arc.")
    bp_min_segment: int = Field(default=4, ge=3)
    bp_max_segment: int = Field(default=100, ge=8)
    bp_refine_frames: int = Field(default=3, ge=0)
    bp_velocity_window: int = Field(default=3, ge=1)
    gravity_m_s2: float = Field(default=9.81, gt=0.0)
    bp_accel_sigma_frac: float = Field(
        default=0.25, gt=0.0, description="Std of image-vertical accel as a fraction of gravity (prior)."
    )
    bp_accel_x_sigma_frac: float = Field(
        default=0.6, gt=0.0, description="Std of image-horizontal accel as a fraction of gravity (prior mean 0)."
    )
    bp_fill_gap: int = Field(default=2, ge=0, description="Missing frames bridged linearly inside a run.")
    bp_gap_max: int = Field(default=20, ge=0, description="Largest hole (frames) searched for a hidden contact.")
    min_dv_m_s: float = Field(default=3.0, ge=0.0, description="Min velocity change (m/s) to keep a breakpoint.")


@dataclass
class _Point:
    frame: int
    x: float
    y: float
    conf: float
    src: str
    low: bool = False  # inside a person's lower body: may join a tracklet, never start one


class _Kalman:
    """Constant-acceleration filter in pixel space; one predict step = one frame."""

    def __init__(self, x: float, y: float, sigma_v: float, sigma_meas: float) -> None:
        self.s = np.array([x, y, 0.0, 0.0, 0.0, 0.0])
        self.P = np.diag([sigma_meas**2, sigma_meas**2, sigma_v**2, sigma_v**2, (sigma_v / 4) ** 2, (sigma_v / 4) ** 2])
        self.F = np.eye(6)
        self.F[0, 2] = self.F[1, 3] = 1.0
        self.F[0, 4] = self.F[1, 5] = 0.5
        self.F[2, 4] = self.F[3, 5] = 1.0
        self.H = np.zeros((2, 6))
        self.H[0, 0] = self.H[1, 1] = 1.0

    def predict(self, n: int, accel_sigma: float) -> None:
        Q = np.zeros((6, 6))
        Q[4, 4] = Q[5, 5] = accel_sigma**2
        for _ in range(n):
            self.s = self.F @ self.s
            self.P = self.F @ self.P @ self.F.T + Q

    def innovation(self, z: tuple[float, float], sigma_meas: float) -> tuple[np.ndarray, np.ndarray]:
        nu = np.asarray(z) - self.H @ self.s
        S = self.H @ self.P @ self.H.T + np.eye(2) * sigma_meas**2
        return nu, S

    def update(self, z: tuple[float, float], sigma_meas: float) -> None:
        nu, S = self.innovation(z, sigma_meas)
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.s = self.s + K @ nu
        self.P = (np.eye(6) - K @ self.H) @ self.P


@dataclass
class _Tracklet:
    tid: int
    kf: _Kalman
    points: list[_Point] = field(default_factory=list)
    last_frame: int = 0
    misses: int = 0
    closed: bool = False
    score: float = 0.0


@dataclass
class BallTrackResult:
    observations: list[BallObservation2D]
    tracklets: list[BallTracklet]
    chains: list[BallChain]
    # observations per chain id, frame-ordered
    chain_observations: dict[int, list[BallObservation2D]]


# --------------------------------------------------------------------------- candidate prep
def _fuse_and_filter(
    vb: Sequence[BallCandidate],
    rf: Sequence[BallCandidate],
    persons: Sequence[TrackedPerson],
    scale: float,
    cfg: TrajectoryConfig,
) -> list[_Point]:
    """Merge V4c with RF-DETR peaks that agree; flag (down-weight) peaks in a person's lower body."""
    agree_px = cfg.agree_m * scale
    used_rf: set[int] = set()
    merged: list[tuple[float, float, float, str]] = []
    for x, y, c in vb:
        best_j, best_d = None, agree_px
        for j, (rx, ry, _rc) in enumerate(rf):
            d = math.hypot(x - rx, y - ry)
            if d <= best_d:
                best_j, best_d = j, d
        if best_j is None:
            merged.append((x, y, c, "vballnet"))
        else:
            used_rf.add(best_j)
            rx, ry, rc = rf[best_j]
            wv, wr = max(c, 1e-3), max(rc, 1e-3)
            merged.append(
                ((x * wv + rx * wr) / (wv + wr), (y * wv + ry * wr) / (wv + wr), max(c, rc), "fused")
            )
    merged.extend((x, y, c, "rfdetr") for j, (x, y, c) in enumerate(rf) if j not in used_rf)

    out: list[_Point] = []
    for x, y, c, src in merged:
        if c < cfg.min_conf:
            continue
        low = False
        for p in persons:
            bx1, by1, bx2, by2 = p.bbox_xyxy
            h = max(by2 - by1, 1.0)
            in_box = (bx1 - 0.1 * h <= x <= bx2 + 0.1 * h) and (by1 - 0.05 * h <= y <= by2 + 0.13 * h)
            if in_box and (y - by1) / h >= cfg.shoe_rel_y:
                low = True
                break
        out.append(_Point(-1, x, y, c * cfg.shoe_conf_factor if low else c, src, low))
    return out


# --------------------------------------------------------------------------- tracklets
def _build_tracklets(
    frames: Sequence[int],
    cands: Mapping[int, list[_Point]],
    px_per_m: PxPerM,
    fps: float,
    cfg: TrajectoryConfig,
) -> list[_Tracklet]:
    active: list[_Tracklet] = []
    done: list[_Tracklet] = []
    next_id = 0
    for f in frames:
        scale = px_per_m(f)
        sigma_meas = cfg.meas_sigma_m * scale
        vmax_px = cfg.max_speed_m_s / fps * scale
        accel_sigma = cfg.accel_walk_m_s2 / (fps * fps) * scale
        pts = cands.get(f, [])

        # expire first: after a long empty stretch the covariance is huge and the gate would accept anything
        expired = [t for t in active if f - t.last_frame > cfg.max_miss + 1]
        done.extend(expired)
        active = [t for t in active if f - t.last_frame <= cfg.max_miss + 1]
        for t in active:
            t.kf.predict(f - t.last_frame, accel_sigma)

        pairs: list[tuple[float, int, int]] = []
        for ti, t in enumerate(active):
            gap = f - t.last_frame
            lastp = t.points[-1]
            for ci, c in enumerate(pts):
                if math.hypot(c.x - lastp.x, c.y - lastp.y) > vmax_px * gap + sigma_meas * 3:
                    continue
                nu, S = t.kf.innovation((c.x, c.y), sigma_meas)
                m2 = float(nu @ np.linalg.solve(S, nu))
                if m2 <= cfg.gate_chi2:
                    pairs.append((m2 - 6.0 * c.conf, ti, ci))
        pairs.sort()
        used_t: set[int] = set()
        used_c: set[int] = set()
        for _cost, ti, ci in pairs:
            if ti in used_t or ci in used_c:
                continue
            used_t.add(ti)
            used_c.add(ci)
            t, c = active[ti], pts[ci]
            t.kf.update((c.x, c.y), sigma_meas)
            t.points.append(_Point(f, c.x, c.y, c.conf, c.src, c.low))
            t.last_frame, t.misses = f, 0

        still: list[_Tracklet] = []
        for ti, t in enumerate(active):
            if ti not in used_t:
                t.misses = f - t.last_frame  # frames since the last matched candidate
            if ti in used_t or t.misses <= cfg.max_miss:
                still.append(t)
            else:
                t.closed = True
                done.append(t)
        active = still

        for ci, c in enumerate(pts):
            if ci in used_c:
                continue
            if c.low:
                continue
            kf = _Kalman(c.x, c.y, sigma_v=vmax_px / 2.0, sigma_meas=sigma_meas)
            active.append(
                _Tracklet(next_id, kf, [_Point(f, c.x, c.y, c.conf, c.src)], last_frame=f)
            )
            next_id += 1
    done.extend(active)
    return done


def _keep_tracklet(t: _Tracklet, px_per_m: PxPerM, cfg: TrajectoryConfig) -> bool:
    if len(t.points) < cfg.min_points:
        return False
    xs = np.array([p.x for p in t.points])
    ys = np.array([p.y for p in t.points])
    span = t.points[-1].frame - t.points[0].frame + 1
    scale = px_per_m(t.points[len(t.points) // 2].frame)
    spread_m = math.hypot(xs.max() - xs.min(), ys.max() - ys.min()) / scale
    return not (spread_m < cfg.static_spread_m and span >= cfg.static_min_frames)


# --------------------------------------------------------------------------- chain (DAG max-weight path)
def _near_border(x: float, y: float, size_wh: tuple[int, int] | None, frac: float) -> bool:
    if size_wh is None:
        return False
    w, h = size_wh
    return x < frac * w or x > (1.0 - frac) * w or y < frac * h or y > (1.0 - frac) * h


def _link(
    a: _Tracklet,
    b: _Tracklet,
    px_per_m: PxPerM,
    fps: float,
    cfg: TrajectoryConfig,
    size_wh: tuple[int, int] | None = None,
) -> float | None:
    """Cost of linking tracklet ``a`` -> ``b`` or None if infeasible.

    Gaps up to ``max_link_gap_frames`` are allowed anywhere; up to ``max_out_of_view_gap_frames`` only
    when the ball leaves the image at ``a``'s end and re-enters at ``b``'s start (both near a border).
    """
    pb = b.points[0]
    before = [p for p in a.points if p.frame < pb.frame]
    if len(before) < max(cfg.min_points - 1, 1):
        return None
    pa = before[-1]
    gap = pb.frame - pa.frame
    if gap < 1:
        return None
    if gap > cfg.max_link_gap_frames and not (
        gap <= cfg.max_out_of_view_gap_frames
        and _near_border(pa.x, pa.y, size_wh, cfg.border_frac)
        and _near_border(pb.x, pb.y, size_wh, cfg.border_frac)
    ):
        return None
    scale = px_per_m((pa.frame + pb.frame) // 2)
    dist_m = math.hypot(pb.x - pa.x, pb.y - pa.y) / scale
    if dist_m > cfg.max_speed_m_s * gap / fps + cfg.link_slack_m:
        return None
    return cfg.link_gap_cost * gap + cfg.link_dist_cost * dist_m


def _interior_fill(points: list[_Point], max_gap: int) -> list[_Point]:
    out: list[_Point] = []
    for p in points:
        if out and 1 < p.frame - out[-1].frame <= max_gap + 1:
            q = out[-1]
            n = p.frame - q.frame
            for k in range(1, n):
                w = k / n
                out.append(_Point(q.frame + k, q.x + (p.x - q.x) * w, q.y + (p.y - q.y) * w, 0.25, "interpolated"))
        out.append(p)
    return out


def build_ball_track(
    vball_by_frame: Mapping[int, Sequence[BallCandidate]],
    persons_by_frame: Mapping[int, Sequence[TrackedPerson]],
    px_per_m: PxPerM,
    fps: float,
    *,
    rf_by_frame: Mapping[int, Sequence[BallCandidate]] | None = None,
    frame_size_wh: tuple[int, int] | None = None,
    cfg: TrajectoryConfig | None = None,
) -> BallTrackResult:
    """Candidates -> filtered fused points -> Kalman tracklets -> max-weight chain -> observations."""
    cfg = cfg or TrajectoryConfig()
    rf_by_frame = rf_by_frame or {}
    frames = sorted(set(vball_by_frame) | set(rf_by_frame))
    cands: dict[int, list[_Point]] = {}
    for f in frames:
        pts = _fuse_and_filter(
            vball_by_frame.get(f, ()), rf_by_frame.get(f, ()), persons_by_frame.get(f, ()), px_per_m(f), cfg
        )
        if pts:
            cands[f] = pts

    tracklets = [t for t in _build_tracklets(frames, cands, px_per_m, fps, cfg) if _keep_tracklet(t, px_per_m, cfg)]
    for t in tracklets:
        t.score = sum(p.conf - cfg.point_baseline_conf for p in t.points)
    tracklets.sort(key=lambda t: (t.points[0].frame, t.points[-1].frame))

    n = len(tracklets)
    max_gap = max(cfg.max_link_gap_frames, cfg.max_out_of_view_gap_frames if frame_size_wh else 0)
    best = [0.0] * n
    prev: list[int | None] = [None] * n
    linked = [False] * n
    starts = [t.points[0].frame for t in tracklets]
    ends = [t.points[-1].frame for t in tracklets]
    by_end = sorted(range(n), key=lambda i: ends[i])
    ptr = 0
    run_best, run_arg = -math.inf, None  # best path value among tracklets that ended before start_j
    for j, tj in enumerate(tracklets):
        while ptr < n and ends[by_end[ptr]] < starts[j]:
            i = by_end[ptr]
            if best[i] > run_best:
                run_best, run_arg = best[i], i
            ptr += 1
        best[j] = tj.score - cfg.start_penalty
        if run_arg is not None and run_best + best[j] > best[j]:
            best[j], prev[j] = run_best + tj.score - cfg.start_penalty, run_arg
        for i in range(j):
            if ends[i] >= starts[j] + cfg.max_overlap_frames or starts[j] - ends[i] > max_gap:
                continue
            cost = _link(tracklets[i], tj, px_per_m, fps, cfg, frame_size_wh)
            if cost is not None and best[i] + tj.score - cost > best[j]:
                best[j], prev[j], linked[j] = best[i] + tj.score - cost, i, True

    path: list[int] = []
    if n:
        k: int | None = int(np.argmax(best))
        if best[k] <= 0:
            k = None
        while k is not None:
            path.append(k)
            k = prev[k]
        path.reverse()

    chains: list[BallChain] = []
    chain_obs: dict[int, list[BallObservation2D]] = {}
    kept: list[BallTracklet] = []
    observations: list[BallObservation2D] = []
    cur: list[int] = []
    groups: list[list[int]] = []
    for idx in path:
        if cur and linked[idx]:
            cur.append(idx)
        else:
            if cur:
                groups.append(cur)
            cur = [idx]
    if cur:
        groups.append(cur)

    for cid, grp in enumerate(groups, start=1):
        pts: list[_Point] = []
        for pos_in_grp, idx in enumerate(grp):
            t = tracklets[idx]
            body = t.points
            if pos_in_grp + 1 < len(grp):  # trim the stale tail that overlaps the successor
                nxt_start = tracklets[grp[pos_in_grp + 1]].points[0].frame
                body = [p for p in body if p.frame < nxt_start]
            pts.extend(_interior_fill(body, cfg.max_miss))
            kept.append(
                BallTracklet(
                    tracklet_id=t.tid,
                    start_frame=t.points[0].frame,
                    end_frame=t.points[-1].frame,
                    n_points=len(t.points),
                    mean_confidence=float(np.clip(np.mean([p.conf for p in t.points]), 0.0, 1.0)),
                    score=t.score,
                )
            )
        obs = [
            BallObservation2D(
                frame_idx=p.frame,
                timestamp_s=p.frame / fps,
                pixel_xy=(float(p.x), float(p.y)),
                confidence=float(np.clip(p.conf, 0.0, 1.0)),
                source=p.src,  # type: ignore[arg-type]
            )
            for p in pts
        ]
        chain_obs[cid] = obs
        observations.extend(obs)
        chains.append(
            BallChain(
                chain_id=cid,
                start_frame=pts[0].frame,
                end_frame=pts[-1].frame,
                tracklet_ids=[tracklets[i].tid for i in grp],
            )
        )
    return BallTrackResult(observations, kept, chains, chain_obs)


# --------------------------------------------------------------------------- breakpoints (piecewise arcs)
@dataclass(frozen=True)
class Breakpoint:
    """Where an incoming arc breaks into a new outgoing arc (a contact candidate)."""

    frame: int
    pixel_xy: tuple[float, float]
    dv_m_s: float  # |v_out - v_in| in meters per second (local image scale)
    angle_deg: float  # direction change between incoming and outgoing velocity
    v_in_px_s: tuple[float, float]
    v_out_px_s: tuple[float, float]
    confidence: float  # mean confidence of the observations around the breakpoint


def _arc_basis(t: np.ndarray) -> np.ndarray:
    """Columns [1, t, t^2/2]: position, velocity, acceleration about the window centre."""
    return np.column_stack([np.ones_like(t), t, 0.5 * t * t])


def _prior_operator(length: int, w: float) -> np.ndarray:
    """(L+1, L+1) residual operator of the arc fit with a prior row ``w * accel = w * a0``."""
    t = np.arange(length, dtype=np.float64) - (length - 1) / 2.0
    A = np.vstack([_arc_basis(t), [0.0, 0.0, w]])
    return np.eye(length + 1) - A @ np.linalg.pinv(A)


@dataclass
class _Run:
    frames: np.ndarray  # consecutive integer frames (small holes linearly filled)
    xy: np.ndarray
    conf: np.ndarray


def _runs(obs: Sequence[BallObservation2D], fill_gap: int) -> list[_Run]:
    """Real observations -> runs of consecutive frames; holes of <= ``fill_gap`` frames are bridged."""
    real = sorted((o for o in obs if o.source != "interpolated"), key=lambda o: o.frame_idx)
    groups: list[list[BallObservation2D]] = []
    for o in real:
        if groups and o.frame_idx - groups[-1][-1].frame_idx <= fill_gap + 1:
            groups[-1].append(o)
        else:
            groups.append([o])
    runs: list[_Run] = []
    for g in groups:
        f0, f1 = g[0].frame_idx, g[-1].frame_idx
        frames = np.arange(f0, f1 + 1, dtype=np.float64)
        have = np.array([o.frame_idx for o in g], dtype=np.float64)
        pts = np.array([o.pixel_xy for o in g], dtype=np.float64)
        xy = np.column_stack([np.interp(frames, have, pts[:, 0]), np.interp(frames, have, pts[:, 1])])
        conf = np.interp(frames, have, np.array([o.confidence for o in g]))
        runs.append(_Run(frames, xy, conf))
    return runs


def _partition(xy: np.ndarray, scale: float, fps: float, cfg: TrajectoryConfig) -> list[int]:
    """Optimal piecewise-arc partition; returns the start index of every segment after the first.

    Each arc is a quadratic with a gravity prior on image-vertical acceleration (a_g = g*scale/fps^2
    px/frame^2, down) and a loose zero-mean prior horizontally, so an upward-accelerating "valley"
    (a contact) cannot be absorbed into a single arc.
    """
    n = len(xy)
    sigma_px = cfg.bp_sigma_m * scale
    a_g = cfg.gravity_m_s2 / (fps * fps) * scale
    m_min, m_max = cfg.bp_min_segment, min(cfg.bp_max_segment, n)
    if n < 2 * m_min:
        return []
    wy = sigma_px / (cfg.bp_accel_sigma_frac * a_g)
    wx = sigma_px / (cfg.bp_accel_x_sigma_frac * a_g)
    cost: dict[int, np.ndarray] = {}
    for length in range(m_min, m_max + 1):
        Ny, Nx = _prior_operator(length, wy), _prior_operator(length, wx)
        wins = np.lib.stride_tricks.sliding_window_view(xy, length, axis=0)  # (n-L+1, 2, L)
        m = wins.shape[0]
        ay = np.concatenate([wins[:, 1, :], np.full((m, 1), wy * a_g)], axis=1)
        ax = np.concatenate([wins[:, 0, :], np.zeros((m, 1))], axis=1)
        cost[length] = (((ay @ Ny.T) ** 2).sum(axis=1) + ((ax @ Nx.T) ** 2).sum(axis=1)) / (sigma_px**2)
    F = np.full(n + 1, np.inf)
    F[0] = -cfg.bp_penalty  # the first segment is free of the opening penalty
    back = [0] * (n + 1)
    for j in range(m_min, n + 1):
        for length in range(m_min, min(m_max, j) + 1):
            i = j - length
            if not np.isfinite(F[i]):
                continue
            c = F[i] + cost[length][i] + cfg.bp_penalty
            if c < F[j]:
                F[j], back[j] = c, i
    cuts: list[int] = []
    j = n
    while j > 0:
        i = back[j]
        if i > 0:
            cuts.append(i)
        j = i
    return sorted(cuts)


def _fit(
    frames: np.ndarray,
    xy: np.ndarray,
    scale: float,
    fps: float,
    cfg: TrajectoryConfig,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Arc fit (polyval-format coefficients per axis) with the same accel priors as the partition."""
    t0 = float(frames[len(frames) // 2])
    t = frames - t0
    A = _arc_basis(t)
    sigma_px = cfg.bp_sigma_m * scale
    a_g = cfg.gravity_m_s2 / (fps * fps) * scale
    coefs: list[np.ndarray] = []
    for axis, frac, a0 in ((0, cfg.bp_accel_x_sigma_frac, 0.0), (1, cfg.bp_accel_sigma_frac, a_g)):
        w = sigma_px / (frac * a_g)
        A_aug = np.vstack([A, [0.0, 0.0, w]])
        y_aug = np.concatenate([xy[:, axis], [w * a0]])
        c, *_ = np.linalg.lstsq(A_aug, y_aug, rcond=None)  # [pos, vel, accel]
        coefs.append(np.array([0.5 * c[2], c[1], c[0]]))
    return coefs[0], coefs[1], t0


def _eval(fit: tuple[np.ndarray, np.ndarray, float], t: float) -> np.ndarray:
    cu, cv_, t0 = fit
    return np.array([np.polyval(cu, t - t0), np.polyval(cv_, t - t0)])


def _chord_v(fit: tuple[np.ndarray, np.ndarray, float], t_a: float, t_b: float, fps: float) -> np.ndarray:
    return (_eval(fit, t_b) - _eval(fit, t_a)) * fps / max(t_b - t_a, 1e-9)


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return math.degrees(math.acos(float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))))


def find_breakpoints(
    chain_obs: Sequence[BallObservation2D],
    px_per_m: PxPerM,
    fps: float,
    cfg: TrajectoryConfig | None = None,
) -> list[Breakpoint]:
    """Piecewise-quadratic changepoints of a chain; each one is where the ball changed arc.

    Two sources: (1) cuts of the optimal partition inside a run of consecutive frames, (2) holes of up to
    ``bp_gap_max`` frames between two runs where the incoming arc, extrapolated, no longer meets the
    outgoing one (a touch hidden by blur / occlusion). Both are kept only if the velocity changes by at
    least ``min_dv_m_s``. Interpolated observations are ignored.
    """
    cfg = cfg or TrajectoryConfig()
    w = cfg.bp_velocity_window
    out: list[Breakpoint] = []
    seg_fits: list[list[tuple[np.ndarray, np.ndarray, float]] | None] = []
    seg_edges: list[list[int]] = []
    runs = _runs(chain_obs, cfg.bp_fill_gap)
    for run in runs:
        n = len(run.frames)
        scale = px_per_m(int(run.frames[n // 2]))
        if n < 4:
            seg_fits.append(None)
            seg_edges.append([])
            continue
        cuts = _partition(run.xy, scale, fps, cfg) if n >= 2 * cfg.bp_min_segment else []
        edges = [0, *cuts, n]
        fits = [_fit(run.frames[a:b], run.xy[a:b], scale, fps, cfg) for a, b in itertools.pairwise(edges)]
        seg_fits.append(fits)
        seg_edges.append(edges)
        for k, cut in enumerate(cuts):
            fa, fb = fits[k], fits[k + 1]
            t_cut = run.frames[cut]
            lo = max(run.frames[edges[k]] + 1, t_cut - cfg.bp_refine_frames)
            hi = min(run.frames[edges[k + 2] - 1] - 1, t_cut + cfg.bp_refine_frames)
            cand = np.arange(lo, hi + 1) if hi >= lo else np.array([t_cut])
            gaps = [float(np.linalg.norm(_eval(fa, t) - _eval(fb, t))) + 1e-3 * abs(t - t_cut) for t in cand]
            t_star = float(cand[int(np.argmin(gaps))])
            wa, wb = min(w, edges[k + 1] - edges[k] - 1), min(w, edges[k + 2] - edges[k + 1] - 1)
            v_in = _chord_v(fa, t_star - wa, t_star, fps)
            v_out = _chord_v(fb, t_star, t_star + wb, fps)
            dv = float(np.linalg.norm(v_out - v_in)) / scale
            if dv < cfg.min_dv_m_s:
                continue
            idx = int(np.clip(np.searchsorted(run.frames, t_star), 0, n - 1))
            pos = _eval(fb, t_star)
            out.append(
                Breakpoint(
                    int(t_star), (float(pos[0]), float(pos[1])), dv, _angle_deg(v_in, v_out),
                    (float(v_in[0]), float(v_in[1])), (float(v_out[0]), float(v_out[1])),
                    float(run.conf[max(idx - 2, 0) : idx + 3].mean()),
                )
            )

    usable = [i for i, f in enumerate(seg_fits) if f is not None]  # runs with >= 4 points; fragments are noise
    for ia, ib in itertools.pairwise(usable):
        ra, rb = runs[ia], runs[ib]
        fa_list, fb_list = seg_fits[ia], seg_fits[ib]
        assert fa_list is not None and fb_list is not None
        end_a, start_b = float(ra.frames[-1]), float(rb.frames[0])
        hole = int(start_b - end_a - 1)
        if hole < 1 or hole > cfg.bp_gap_max:
            continue
        fa, fb = fa_list[-1], fb_list[0]
        len_a = seg_edges[ia][-1] - seg_edges[ia][-2]
        len_b = seg_edges[ib][1] - seg_edges[ib][0]
        scale = px_per_m(int(end_a))
        v_in = _chord_v(fa, end_a - min(w, len_a - 1), end_a, fps)
        v_out = _chord_v(fb, start_b, start_b + min(w, len_b - 1), fps)
        dv = float(np.linalg.norm(v_out - v_in)) / scale
        if dv < cfg.min_dv_m_s:
            continue
        ts = np.arange(end_a + 1.0, start_b)
        d = [float(np.linalg.norm(_eval(fa, t) - _eval(fb, t))) for t in ts]
        # the hit happens where the incoming ball is: no later than where the two arcs meet, and soon
        # after the last sighting (the outgoing ball is unseen right after contact)
        t_star = float(min(ts[int(np.argmin(d))], end_a + 4.0))
        pos = _eval(fa, t_star)
        out.append(
            Breakpoint(
                round(t_star), (float(pos[0]), float(pos[1])), dv, _angle_deg(v_in, v_out),
                (float(v_in[0]), float(v_in[1])), (float(v_out[0]), float(v_out[1])),
                float(0.5 * (ra.conf[-3:].mean() + rb.conf[:3].mean())),
            )
        )
    return sorted(out, key=lambda b: b.frame)
