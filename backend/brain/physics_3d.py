"""Physics-constrained monocular 3D ball trajectory solver.

Between two contacts the ball follows a gravity-only ballistic arc

    W(tau) = p0 + v0 * tau + (0, 0, -0.5 * g * tau^2),   tau = t - t_start

with six unknowns theta = (X0, Y0, Z0, Vx, Vy, Vz). Each 2D observation (u, v) under the
calibrated camera P = K[R|t] gives two equations. Because g is known, gravity fixes metric
scale along the viewing rays, which makes the problem solvable from a single camera.

Solver:
1. Closed-form linear initialisation. The constraints (u*p3 - p1)·[W;1] = 0 and
   (v*p3 - p2)·[W;1] = 0 are linear in theta.
2. Bounded robust ``scipy.optimize.least_squares`` refinement on pixel reprojection error
   (soft_l1). Then one round of 3-sigma outlier rejection, keeping the robust fit if fewer
   than 4 inliers would remain.

Derived outputs: per-frame 3D position/velocity, speed in km/h, net-crossing height at
Y = 9 m, 3D court half (side_a: Y < 9 m), and landing point with an in/out call.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise

import numpy as np
from scipy.optimize import least_squares

from backend.schemas.rules_config import RuleProfile
from backend.schemas.telemetry import (
    BallisticSegment3D,
    BallObservation2D,
    BallState3D,
    BallStateFrame,
    CameraCalibration,
    LandingPoint3D,
    NetCrossing3D,
)

BALL_RADIUS_M = 0.105  # ~66 cm circumference
NET_Y_M = 9.0
MIN_OBSERVATIONS = 4
MAX_SPEED_COMPONENT_MPS = 26.0
OUTLIER_FLOOR_PX = 3.0
MPS_TO_KMH = 3.6

# Loose physical bounds on theta = (X0, Y0, Z0, Vx, Vy, Vz)
_LB = np.array(
    [
        -20.0,
        -20.0,
        0.0,
        -MAX_SPEED_COMPONENT_MPS,
        -MAX_SPEED_COMPONENT_MPS,
        -MAX_SPEED_COMPONENT_MPS,
    ]
)
_UB = np.array(
    [29.0, 38.0, 12.0, MAX_SPEED_COMPONENT_MPS, MAX_SPEED_COMPONENT_MPS, MAX_SPEED_COMPONENT_MPS]
)


# --------------------------------------------------------------------------- kinematics
def ballistic_position(theta: np.ndarray, tau: np.ndarray, g: float) -> np.ndarray:
    """World positions (N, 3) at relative times ``tau`` (N,)."""
    tau = np.asarray(tau, dtype=np.float64).reshape(-1, 1)
    pos = theta[:3] + theta[3:6] * tau
    pos[:, 2] -= 0.5 * g * tau[:, 0] ** 2
    return pos


def ballistic_velocity(theta: np.ndarray, tau: np.ndarray, g: float) -> np.ndarray:
    tau = np.asarray(tau, dtype=np.float64).reshape(-1, 1)
    vel = np.repeat(theta[3:6][None, :], len(tau), axis=0)
    vel[:, 2] -= g * tau[:, 0]
    return vel


def solve_landing_time(
    z0: float, vz: float, g: float, z_floor: float = BALL_RADIUS_M
) -> float | None:
    """Later root of Z(tau) = z_floor, or ``None`` if the arc never reaches it.

    Solves 0.5*g*tau^2 - vz*tau + (z_floor - z0) = 0. A negative discriminant means
    the ball never descends to ``z_floor``.
    """
    disc = vz * vz - 2.0 * g * (z_floor - z0)
    if disc < 0.0:
        return None
    return float((vz + np.sqrt(disc)) / g)


def solve_net_crossing_time(y0: float, vy: float, net_y: float = NET_Y_M) -> float | None:
    if abs(vy) < 1e-6:
        return None
    return float((net_y - y0) / vy)


def _project(P: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    homo = np.hstack([xyz, np.ones((len(xyz), 1))]) @ P.T
    depth = np.where(np.abs(homo[:, 2:3]) < 1e-6, 1e-6, homo[:, 2:3])
    return homo[:, :2] / depth


# --------------------------------------------------------------------------- solver
def _linear_init(
    P: np.ndarray, tau: np.ndarray, uv: np.ndarray, w: np.ndarray, g: float
) -> np.ndarray:
    """Closed-form theta from projection constraints that are linear in theta."""
    theta: np.ndarray | None = None
    depth_w = np.ones(len(tau))
    for _ in range(3):  # iteratively reweight algebraic -> approx. geometric error
        rows, rhs = [], []
        for i, (t, (u, v)) in enumerate(zip(tau, uv, strict=True)):
            A = np.hstack([np.eye(3), t * np.eye(3)])  # W = A theta + b
            b = np.array([0.0, 0.0, -0.5 * g * t * t])
            for coord, prow in ((u, P[0]), (v, P[1])):
                c = coord * P[2] - prow  # c[:3]·W + c[3] = 0
                scale = w[i] / depth_w[i]
                rows.append(scale * (c[:3] @ A))
                rhs.append(-scale * (c[:3] @ b + c[3]))
        theta, *_ = np.linalg.lstsq(np.asarray(rows), np.asarray(rhs), rcond=None)
        world = ballistic_position(theta, tau, g)
        depth = np.hstack([world, np.ones((len(world), 1))]) @ P[2]
        depth_w = np.where(np.abs(depth) < 1e-3, 1e-3, np.abs(depth))
    assert theta is not None
    return theta


def _anchored_damped_solve(
    P: np.ndarray,
    cam_center: np.ndarray,
    tau: np.ndarray,
    uv: np.ndarray,
    w: np.ndarray,
    g: float,
    anchor: np.ndarray,
    anchor_sigma_m: float,
):
    """Regularized solver for short/noisy real-video segments where radial depth velocity is ill-conditioned."""
    d_ray = anchor - cam_center
    norm_r = float(np.linalg.norm(d_ray))
    d_ray = d_ray / norm_r if norm_r > 1e-6 else np.array([0.0, -1.0, 0.0])

    rows, rhs = [], []
    for i, (t, (u, v)) in enumerate(zip(tau, uv, strict=True)):
        if t < 1e-6:
            continue
        b = anchor + np.array([0.0, 0.0, -0.5 * g * t * t])
        for coord, prow in ((u, P[0]), (v, P[1])):
            c = coord * P[2] - prow
            rows.append(w[i] * t * c[:3])
            rhs.append(-w[i] * (c[:3] @ b + c[3]))
    rows.append(2.5 * d_ray)
    rhs.append(0.0)
    v0_init, *_ = np.linalg.lstsq(np.asarray(rows), np.asarray(rhs), rcond=None)
    v0_init = np.clip(v0_init, -MAX_SPEED_COMPONENT_MPS + 0.5, MAX_SPEED_COMPONENT_MPS - 0.5)
    theta0 = np.concatenate([anchor, v0_init])

    sqrt_w = np.sqrt(w)
    lb = np.maximum(_LB, np.concatenate([anchor - 1.5, [-MAX_SPEED_COMPONENT_MPS] * 3]))
    ub = np.minimum(_UB, np.concatenate([anchor + 1.5, [MAX_SPEED_COMPONENT_MPS] * 3]))

    def residuals(theta: np.ndarray) -> np.ndarray:
        proj = _project(P, ballistic_position(theta, tau, g))
        res = ((proj - uv) * sqrt_w[:, None]).ravel()
        res = np.concatenate([res, 8.0 * (theta[:3] - anchor) / anchor_sigma_m])
        if tau[-1] < 0.75:
            res = np.concatenate([res, 3.5 * (theta[3:6] - v0_init)])
        else:
            res = np.concatenate([res, np.array([1.5 * float(np.dot(theta[3:6], d_ray))])])
        return res

    x0 = np.clip(theta0, lb + 1e-6, ub - 1e-6)
    return least_squares(
        residuals, x0, bounds=(lb, ub), loss="soft_l1", f_scale=2.0, x_scale="jac", method="trf"
    )


def _refine(
    theta0: np.ndarray,
    P: np.ndarray,
    tau: np.ndarray,
    uv: np.ndarray,
    w: np.ndarray,
    g: float,
    anchor: np.ndarray | None,
    anchor_sigma_m: float,
):
    sqrt_w = np.sqrt(w)

    def residuals(theta: np.ndarray) -> np.ndarray:
        proj = _project(P, ballistic_position(theta, tau, g))
        res = ((proj - uv) * sqrt_w[:, None]).ravel()
        if anchor is not None:
            res = np.concatenate([res, (theta[:3] - anchor) / anchor_sigma_m])
        return res

    x0 = np.clip(theta0, _LB + 1e-6, _UB - 1e-6)
    return least_squares(
        residuals, x0, bounds=(_LB, _UB), loss="soft_l1", f_scale=2.0, x_scale="jac", method="trf"
    )


def fit_ballistic_segment(
    observations: Sequence[BallObservation2D],
    calib: CameraCalibration,
    rule_profile: RuleProfile,
    *,
    anchor_xyz_m: tuple[float, float, float] | None = None,
    anchor_sigma_m: float = 0.5,
    max_extrapolation_s: float = 0.6,
    line_tolerance_m: float = 0.0,
) -> BallisticSegment3D:
    """Fit a gravity-constrained 3D arc to 2D ball observations between two contacts."""
    obs = sorted(observations, key=lambda o: o.timestamp_s)
    if len(obs) < MIN_OBSERVATIONS:
        raise ValueError(f"Need >= {MIN_OBSERVATIONS} observations, got {len(obs)}")

    g = rule_profile.gravity_mps2
    P = calib.P_array()
    t_start = obs[0].timestamp_s
    tau = np.array([o.timestamp_s - t_start for o in obs])
    uv = np.array([o.pixel_xy for o in obs], dtype=np.float64)
    w = np.array([max(o.confidence, 1e-3) for o in obs])
    anchor = None if anchor_xyz_m is None else np.asarray(anchor_xyz_m, dtype=np.float64)

    theta0 = _linear_init(P, tau, uv, w, g)
    sol = _refine(theta0, P, tau, uv, w, g, anchor, anchor_sigma_m)
    inliers = np.ones(len(obs), dtype=bool)

    # ---- one round of 3-sigma outlier rejection
    err = np.linalg.norm(_project(P, ballistic_position(sol.x, tau, g)) - uv, axis=1)
    sigma = 1.4826 * float(np.median(err))
    keep = err <= max(3.0 * sigma, OUTLIER_FLOOR_PX)
    if not keep.all() and keep.sum() >= MIN_OBSERVATIONS:
        sol = _refine(sol.x, P, tau[keep], uv[keep], w[keep], g, anchor, anchor_sigma_m)
        inliers = keep
    # else: too few inliers would remain (e.g. short spikes) -> keep the robust all-obs fit

    theta = sol.x
    err_in = np.linalg.norm(
        _project(P, ballistic_position(theta, tau[inliers], g)) - uv[inliers], axis=1
    )
    rms = float(np.sqrt(np.mean(err_in**2)))

    # If an anchored real-video segment has high reprojection noise (rms > 5 px) or drifted far from
    # the player anchor, apply viewing-ray radial velocity regularization so short segments don't explode.
    if anchor is not None and (
        rms > 5.0 or float(np.linalg.norm(theta[:3] - anchor)) > 2.0
    ):
        cam_c = np.asarray(calib.camera_center_m, dtype=np.float64)
        sol = _anchored_damped_solve(
            P, cam_c, tau[inliers], uv[inliers], w[inliers], g, anchor, anchor_sigma_m
        )
        theta = sol.x
        err_in = np.linalg.norm(
            _project(P, ballistic_position(theta, tau[inliers], g)) - uv[inliers], axis=1
        )
        rms = float(np.sqrt(np.mean(err_in**2)))

    # ---- covariance -> position std
    position_std: tuple[float, float, float] | None = None
    m, n = sol.jac.shape
    if m > n:
        s2 = 2.0 * sol.cost / (m - n)
        try:
            cov = np.linalg.pinv(sol.jac.T @ sol.jac) * s2
            std = np.sqrt(np.clip(np.diag(cov)[:3], 0.0, None))
            position_std = (float(std[0]), float(std[1]), float(std[2]))
        except np.linalg.LinAlgError:
            position_std = None

    # ---- per-frame states
    pos = ballistic_position(theta, tau, g)
    vel = ballistic_velocity(theta, tau, g)
    states = [
        BallStateFrame(
            frame_idx=o.frame_idx,
            timestamp_s=o.timestamp_s,
            court_side="side_a" if p[1] < NET_Y_M else "side_b",
            ball=BallState3D(
                pixel_xy=o.pixel_xy,
                confidence=o.confidence,
                source=o.source,
                world_xyz_m=(float(p[0]), float(p[1]), float(p[2])),
                velocity_xyz_mps=(float(v[0]), float(v[1]), float(v[2])),
                acceleration_mps2=g,
            ),
        )
        for o, p, v in zip(obs, pos, vel, strict=True)
    ]

    tau_end = float(tau[-1])
    horizon = tau_end + max_extrapolation_s
    speed_ends = np.linalg.norm(ballistic_velocity(theta, np.array([0.0, tau_end]), g), axis=1)

    # ---- net crossing at Y = 9 m
    net_crossing: NetCrossing3D | None = None
    t_net = solve_net_crossing_time(theta[1], theta[4])
    if t_net is not None and 0.0 <= t_net <= horizon:
        x, _, z = ballistic_position(theta, np.array([t_net]), g)[0]
        net_crossing = NetCrossing3D(
            timestamp_s=t_start + t_net,
            x_m=float(x),
            z_m=float(z),
            clears_net=bool(z > rule_profile.net_height_m + BALL_RADIUS_M),
            between_antennas=bool(0.0 <= x <= rule_profile.court_width_m),
        )

    # ---- landing
    landing: LandingPoint3D | None = None
    t_land = solve_landing_time(theta[2], theta[5], g)
    if t_land is not None and 0.0 <= t_land <= horizon:
        x, y, _ = ballistic_position(theta, np.array([t_land]), g)[0]
        tol = line_tolerance_m
        is_in = (-tol <= x <= rule_profile.court_width_m + tol) and (
            -tol <= y <= rule_profile.court_length_m + tol
        )
        landing = LandingPoint3D(
            timestamp_s=t_start + t_land,
            x_m=float(x),
            y_m=float(y),
            is_in=bool(is_in),
            extrapolated=bool(t_land > tau_end),
        )

    return BallisticSegment3D(
        start_frame=obs[0].frame_idx,
        end_frame=obs[-1].frame_idx,
        t_start_s=t_start,
        p0_m=(float(theta[0]), float(theta[1]), float(theta[2])),
        v0_mps=(float(theta[3]), float(theta[4]), float(theta[5])),
        gravity_mps2=g,
        initial_speed_kmh=float(speed_ends[0] * MPS_TO_KMH),
        max_speed_kmh=float(speed_ends.max() * MPS_TO_KMH),
        rms_reproj_px=rms,
        n_observations=len(obs),
        n_inliers=int(inliers.sum()),
        position_std_m=position_std,
        states=states,
        net_crossing=net_crossing,
        landing=landing,
    )


def _trim_discontinuous_tail(observations: Sequence[BallObservation2D]) -> list[BallObservation2D]:
    """Drop post-rally or cross-court false-positive tails after a large temporal/spatial jump."""
    out: list[BallObservation2D] = []
    last_real: BallObservation2D | None = None
    for o in observations:
        if o.source != "interpolated" and last_real is not None:
            gap = o.frame_idx - last_real.frame_idx
            dist = float(
                np.hypot(
                    o.pixel_xy[0] - last_real.pixel_xy[0],
                    o.pixel_xy[1] - last_real.pixel_xy[1],
                )
            )
            if (
                last_real.pixel_xy[1] >= 240.0
                and o.pixel_xy[1] >= 240.0
                and (gap > 15 or (gap >= 5 and dist > 420.0))
            ):
                break
        out.append(o)
        if o.source != "interpolated":
            last_real = o
    return out


def reconstruct_rally(
    observations: Sequence[BallObservation2D],
    contact_frames: Sequence[int],
    calib: CameraCalibration,
    rule_profile: RuleProfile,
    *,
    anchors_by_contact_frame: dict[int, tuple[float, float, float]] | None = None,
) -> list[BallisticSegment3D]:
    """Split observations at contact frames and fit one ballistic arc per segment.

    Segment k holds observations with ``contact[k] <= frame_idx < contact[k+1]``; observations
    before the first contact form their own segment. Segments with fewer than 4 observations
    are skipped.
    """
    bounds = sorted(set(contact_frames))
    edges = [-1, *bounds, np.iinfo(np.int64).max]
    anchors = anchors_by_contact_frame or {}
    segments: list[BallisticSegment3D] = []
    for lo, hi in pairwise(edges):
        seg_obs = [o for o in observations if lo <= o.frame_idx < hi]
        if hi == np.iinfo(np.int64).max:
            seg_obs = _trim_discontinuous_tail(seg_obs)
        if len(seg_obs) < MIN_OBSERVATIONS:
            continue
        segments.append(
            fit_ballistic_segment(seg_obs, calib, rule_profile, anchor_xyz_m=anchors.get(lo))
        )
    return segments
