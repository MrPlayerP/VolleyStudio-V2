"""Phase 1 spatial tests: ingest, court calibration (H, P = K[R|t]), and 3D ballistic physics."""

from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.brain.physics_3d import (
    BALL_RADIUS_M,
    ballistic_position,
    fit_ballistic_segment,
    reconstruct_rally,
    solve_landing_time,
)
from backend.ingest.stream_reader import FrameRingBuffer, StreamReader, read_first_frame
from backend.perception.court_calibrator import (
    CalibrationError,
    CourtTracker,
    calibrate,
    court_to_image,
    detect_court_keypoints_onnx,
    floor_to_image,
    image_to_court,
    load_court_profile,
    save_court_profile,
    world_keypoints,
)
from backend.schemas.rules_config import RuleSetName, get_rule_profile
from backend.schemas.telemetry import (
    ANTENNA_KEYPOINT_NAMES,
    FLOOR_KEYPOINT_NAMES,
    BallObservation2D,
    CameraCalibration,
    CourtViewProfile,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GOLDEN = PROJECT_ROOT / "data" / "golden_rally.mp4"
DEFAULT_PROFILE = PROJECT_ROOT / "config" / "court_corners.json"
COURT_ONNX = PROJECT_ROOT / "weights" / "court_keypoints_14kpt.onnx"
RULES = get_rule_profile(RuleSetName.NCAA_WOMEN)
G = RULES.gravity_mps2
FPS = 30.0

needs_golden = pytest.mark.skipif(not GOLDEN.exists(), reason="data/golden_rally.mp4 missing")

# Achieved errors are printed (run with `-s`) so they can be reported/tightened.
REPORT: dict[str, str] = {}


def _report(key: str, msg: str) -> None:
    REPORT[key] = msg
    print(f"[phase1] {key}: {msg}")


# =========================================================================== synthetic cameras
@dataclass(frozen=True)
class SyntheticCamera:
    name: str
    center: tuple[float, float, float]
    look_at: tuple[float, float, float]
    f: float
    size: tuple[int, int] = (1920, 1080)

    @property
    def K(self) -> np.ndarray:
        w, h = self.size
        return np.array([[self.f, 0, w / 2], [0, self.f, h / 2], [0, 0, 1.0]])

    @property
    def R(self) -> np.ndarray:
        c, target = np.asarray(self.center), np.asarray(self.look_at)
        z = target - c
        z /= np.linalg.norm(z)
        x = np.cross(z, [0.0, 0.0, 1.0])  # image x to the right
        x /= np.linalg.norm(x)
        y = np.cross(z, x)  # image y points down
        return np.vstack([x, y, z])

    @property
    def t(self) -> np.ndarray:
        return -self.R @ np.asarray(self.center)

    @property
    def P(self) -> np.ndarray:
        return self.K @ np.hstack([self.R, self.t.reshape(3, 1)])

    def project(self, xyz: np.ndarray) -> np.ndarray:
        xyz = np.atleast_2d(xyz)
        h = np.hstack([xyz, np.ones((len(xyz), 1))]) @ self.P.T
        return h[:, :2] / h[:, 2:3]

    def as_calibration(self) -> CameraCalibration:
        H = self.P[:, [0, 1, 3]]
        H = H / H[2, 2]
        rvec, _ = cv2.Rodrigues(self.R)
        return CameraCalibration(
            view_name=self.name,
            image_size=self.size,
            K=self.K.tolist(),
            rvec=tuple(rvec.ravel()),
            tvec=tuple(self.t),
            R=self.R.tolist(),
            P=self.P.tolist(),
            H_court_to_image=H.tolist(),
            H_image_to_court=np.linalg.inv(H).tolist(),
            focal_estimated=False,
            reprojection_rms_px=0.0,
            reprojection_max_px=0.0,
            n_points=0,
            camera_center_m=self.center,
        )


ENDLINE = SyntheticCamera("endline", (4.5, 27.0, 7.0), (4.5, 9.0, 0.5), 1400.0)
SIDELINE = SyntheticCamera("sideline", (-12.0, 9.0, 6.0), (4.5, 9.0, 0.5), 1200.0)
CAMERAS = [ENDLINE, SIDELINE]

HELD_OUT_WORLD = np.array(
    [
        [4.5, 9.0, 0.0],  # court centre (floor)
        [4.5, 9.0, RULES.net_height_m],  # net-top midpoint
        [4.5, 6.0, 0.0],  # far attack-line midpoint
        [4.5, 12.0, 0.0],  # near attack-line midpoint
    ]
)


def _projected_profile(cam: SyntheticCamera, noise_px: float, seed: int = 0) -> CourtViewProfile:
    base = load_court_profile(DEFAULT_PROFILE)
    world = world_keypoints(base, RULES)
    rng = np.random.default_rng(seed)
    pixels = {}
    for name in (*FLOOR_KEYPOINT_NAMES, *ANTENNA_KEYPOINT_NAMES):
        px = cam.project(np.asarray(world[name]))[0] + rng.normal(0.0, noise_px, 2)
        pixels[name] = (float(px[0]), float(px[1]))
    return base.model_copy(
        update={
            "pixel_keypoints": pixels,
            "image_size": cam.size,
            "view_name": cam.name,
            "rule_profile": RULES.name,
        }
    )


# =========================================================================== stream_reader
@needs_golden
def test_stream_reader_file_mode_deterministic() -> None:
    def run() -> tuple[list[int], list[float], dict[int, str], tuple[int, ...]]:
        idxs, tss, hashes = [], [], {}
        shape: tuple[int, ...] = ()
        with StreamReader(GOLDEN) as reader:
            assert not reader.info.is_live
            assert reader.info.fps == pytest.approx(30.0)
            for fr in reader:
                idxs.append(fr.frame_idx)
                tss.append(fr.timestamp_s)
                shape = fr.image.shape
                assert fr.image.dtype == np.uint8
                if fr.frame_idx in (0, 100, 391):
                    hashes[fr.frame_idx] = hashlib.sha1(fr.image.tobytes()).hexdigest()
        return idxs, tss, hashes, shape

    idxs, tss, hashes, shape = run()
    assert len(idxs) == 392
    assert idxs == list(range(392))
    assert shape == (1024, 1920, 3)
    ts = np.asarray(tss)
    assert np.all(np.diff(ts) > 0)
    assert np.max(np.abs(ts - np.arange(392) / FPS)) < 1e-3

    _, tss2, hashes2, _ = run()
    assert tss2 == tss
    assert hashes2 == hashes


@needs_golden
def test_stream_reader_max_frames_and_single_iteration() -> None:
    with StreamReader(GOLDEN, max_frames=5) as reader:
        assert [f.frame_idx for f in reader] == [0, 1, 2, 3, 4]
        with pytest.raises(RuntimeError):
            list(reader)
    assert read_first_frame(GOLDEN).frame_idx == 0


@needs_golden
def test_stream_reader_live_mode_ring_buffer_drops_oldest() -> None:
    received: list[int] = []
    with StreamReader(GOLDEN, live=True, buffer_size=4) as reader:
        assert reader.info.is_live
        for fr in reader:
            received.append(fr.frame_idx)
            if len(received) < 20:
                time.sleep(0.02)  # slow consumer -> producer must drop oldest
        dropped = reader.dropped_frames
    assert received == sorted(received)
    assert len(set(received)) == len(received)
    assert dropped > 0
    assert len(received) + dropped == 392
    assert received[-1] == 391  # newest frames are always kept


def test_ring_buffer_threaded_stress() -> None:
    buf: FrameRingBuffer[int] = FrameRingBuffer(8)
    n_items = 20_000
    got: list[int] = []

    def producer() -> None:
        for i in range(n_items):
            buf.put(i)
            assert len(buf) <= 8
        buf.close()

    th = threading.Thread(target=producer)
    th.start()
    while True:
        item = buf.get(timeout=2.0)
        if item is None:
            break
        got.append(item)
    th.join(timeout=2.0)
    assert not th.is_alive()
    assert got == sorted(got)
    assert len(got) + buf.dropped == n_items
    assert got[-1] == n_items - 1


def test_ring_buffer_get_returns_immediately_when_closed_and_drained() -> None:
    buf: FrameRingBuffer[int] = FrameRingBuffer(2)
    buf.put(1)
    buf.close()
    assert buf.get(timeout=5.0) == 1
    t0 = time.perf_counter()
    assert buf.get(timeout=5.0) is None
    assert time.perf_counter() - t0 < 0.05

    # A consumer blocked in get() is released promptly by close().
    buf2: FrameRingBuffer[int] = FrameRingBuffer(2)
    result: list[float] = []

    def consumer() -> None:
        t = time.perf_counter()
        buf2.get(timeout=5.0)
        result.append(time.perf_counter() - t)

    th = threading.Thread(target=consumer)
    th.start()
    time.sleep(0.05)
    buf2.close()
    th.join(timeout=1.0)
    assert result and result[0] < 0.5


# =========================================================================== court calibration
def test_default_profile_loads_and_requires_clicks() -> None:
    profile = load_court_profile(DEFAULT_PROFILE)
    assert set(profile.world_keypoints_m) == set(FLOOR_KEYPOINT_NAMES)
    with pytest.raises(CalibrationError):
        calibrate(profile, RULES, image_size=(1920, 1024))


@pytest.mark.parametrize("cam", CAMERAS, ids=lambda c: c.name)
def test_calibration_round_trip_reprojection(cam: SyntheticCamera, tmp_path: Path) -> None:
    profile = _projected_profile(cam, noise_px=0.3)
    path = tmp_path / f"court_{cam.name}.json"
    save_court_profile(profile, path)
    calib = calibrate(load_court_profile(path))

    world = world_keypoints(profile, RULES)
    floor_w = np.array([world[n] for n in FLOOR_KEYPOINT_NAMES])
    all_w = np.array([world[n] for n in (*FLOOR_KEYPOINT_NAMES, *ANTENNA_KEYPOINT_NAMES)])

    # H: world floor -> pixel vs ground truth, and pixel -> world -> pixel round trip
    true_floor_px = cam.project(floor_w)
    h_err = np.linalg.norm(floor_to_image(calib, floor_w[:, :2]) - true_floor_px, axis=1).max()
    rt_px = floor_to_image(calib, image_to_court(calib, true_floor_px))
    rt_err = np.linalg.norm(rt_px - true_floor_px, axis=1).max()
    # P: all keypoints including antennas, and held-out points (incl. 3D net top)
    p_err = np.linalg.norm(court_to_image(calib, all_w) - cam.project(all_w), axis=1).max()
    held = np.vstack([HELD_OUT_WORLD, [[4.5, 9.0, RULES.antenna_top_height_m]]])
    held_err = np.linalg.norm(court_to_image(calib, held) - cam.project(held), axis=1).max()
    held_h_err = np.linalg.norm(
        floor_to_image(calib, HELD_OUT_WORLD[[0, 2, 3], :2])
        - cam.project(HELD_OUT_WORLD[[0, 2, 3]]),
        axis=1,
    ).max()
    f_err = abs(calib.K[0][0] - cam.f) / cam.f
    centre_err = np.linalg.norm(np.asarray(calib.camera_center_m) - np.asarray(cam.center))

    _report(
        f"calib[{cam.name}]",
        f"H max {h_err:.3f}px, H round-trip {rt_err:.2e}px, P max {p_err:.3f}px, "
        f"held-out P {held_err:.3f}px / H {held_h_err:.3f}px, f err {100 * f_err:.2f}%, "
        f"cam centre err {centre_err:.3f}m, fit rms {calib.reprojection_rms_px:.3f}px",
    )
    assert calib.focal_estimated
    assert h_err < 2.0
    assert rt_err < 2.0
    assert p_err < 2.0
    assert held_err < 2.0
    assert held_h_err < 2.0
    assert f_err < 0.05


def test_calibration_focal_bounded_with_bad_antenna_clicks() -> None:
    profile = _projected_profile(ENDLINE, noise_px=0.3)
    px = dict(profile.pixel_keypoints)
    # Wildly wrong antenna clicks must not push f outside [0.3 W, 5 W].
    for name, offset in (
        ("net_left_antenna_top", (-400.0, 350.0)),
        ("net_right_antenna_top", (450.0, -300.0)),
    ):
        x, y = px[name]  # type: ignore[misc]
        px[name] = (x + offset[0], y + offset[1])
    calib = calibrate(profile.model_copy(update={"pixel_keypoints": px}))
    w = ENDLINE.size[0]
    assert 0.3 * w <= calib.K[0][0] <= 5.0 * w


def test_calibration_requires_four_floor_points() -> None:
    profile = _projected_profile(ENDLINE, noise_px=0.0)
    px = {n: None for n in profile.pixel_keypoints}
    for n in (*FLOOR_KEYPOINT_NAMES[:3], *ANTENNA_KEYPOINT_NAMES):
        px[n] = profile.pixel_keypoints[n]
    with pytest.raises(CalibrationError):
        calibrate(profile.model_copy(update={"pixel_keypoints": px}))


@needs_golden
def test_court_tracker_follows_pan_tilt() -> None:
    frame0 = read_first_frame(GOLDEN).image
    h, w = frame0.shape[:2]
    cam = SyntheticCamera("endline", (4.5, 27.0, 7.0), (4.5, 9.0, 0.5), 1400.0, size=(w, h))
    calib0 = cam.as_calibration()
    tracker = CourtTracker(calib0, frame0)

    # Two-step pan/tilt about the camera centre: G = K R K^-1
    K = cam.K
    total_G = np.eye(3)
    for pan_deg, tilt_deg in ((1.0, 0.5), (1.0, 0.5)):
        rot, _ = cv2.Rodrigues(np.radians([tilt_deg, pan_deg, 0.0]))
        G_step = K @ rot @ np.linalg.inv(K)
        total_G = G_step @ total_G
        warped = cv2.warpPerspective(frame0, total_G, (w, h))
        calib_t = tracker.update(warped)
        assert calib_t.tracking_ok

    P_true = total_G @ calib0.P_array()
    held = np.vstack([HELD_OUT_WORLD, [[0.0, 18.0, 0.0], [9.0, 0.0, 0.0]]])
    hp = np.hstack([held, np.ones((len(held), 1))]) @ P_true.T
    truth = hp[:, :2] / hp[:, 2:3]
    p_err = np.linalg.norm(court_to_image(calib_t, held) - truth, axis=1).max()
    floor = held[held[:, 2] == 0][:, :2]
    hf = np.hstack([floor, np.ones((len(floor), 1))]) @ (total_G @ calib0.H_array()).T
    h_err = np.linalg.norm(floor_to_image(calib_t, floor) - hf[:, :2] / hf[:, 2:3], axis=1).max()
    _report("tracker", f"P max {p_err:.3f}px, H max {h_err:.3f}px, inliers {tracker.last_inliers}")
    assert p_err < 2.0
    assert h_err < 2.0


@pytest.mark.skipif(not (COURT_ONNX.exists() and GOLDEN.exists()), reason="weights/data missing")
def test_optional_onnx_court_keypoints_helper() -> None:
    from backend.perception.court_calibrator import _onnx_session

    kpts = detect_court_keypoints_onnx(read_first_frame(GOLDEN).image, COURT_ONNX)
    assert len(kpts) == 14
    assert "CoreMLExecutionProvider" in _onnx_session(str(COURT_ONNX)).get_providers()


# =========================================================================== physics_3d
def _velocity_for(p0: np.ndarray, land_xy: tuple[float, float], T: float) -> np.ndarray:
    """Initial velocity so the ball centre reaches Z = BALL_RADIUS_M at land_xy after T s."""
    vx = (land_xy[0] - p0[0]) / T
    vy = (land_xy[1] - p0[1]) / T
    vz = (BALL_RADIUS_M - p0[2] + 0.5 * G * T * T) / T
    return np.array([vx, vy, vz])


def _synthetic_observations(
    cam: SyntheticCamera,
    theta: np.ndarray,
    T: float,
    noise_px: float,
    seed: int,
    start_frame: int = 30,
) -> list[BallObservation2D]:
    rng = np.random.default_rng(seed)
    n = int(np.floor(T * FPS))  # frames strictly before landing
    tau = np.arange(n) / FPS
    px = cam.project(ballistic_position(theta, tau, G)) + rng.normal(0.0, noise_px, (n, 2))
    t0 = start_frame / FPS
    return [
        BallObservation2D(
            frame_idx=start_frame + i,
            timestamp_s=t0 + float(tau[i]),
            pixel_xy=(float(px[i, 0]), float(px[i, 1])),
        )
        for i in range(n)
    ]


SERVE_P0 = np.array([4.5, 19.5, 3.1])
SERVE_LAND = (3.0, 1.5)
SERVE_T = 1.1
SPIKE_P0 = np.array([2.0, 8.5, 3.1])
SPIKE_LAND = (5.0, 15.0)
SPIKE_T = 0.3


def _errors(seg, theta: np.ndarray, land_xy: tuple[float, float]) -> tuple[float, float]:
    true_speed = np.linalg.norm(theta[3:6]) * 3.6
    speed_err = abs(seg.initial_speed_kmh - true_speed) / true_speed
    assert seg.landing is not None
    land_err = float(np.hypot(seg.landing.x_m - land_xy[0], seg.landing.y_m - land_xy[1]))
    return speed_err, land_err


@pytest.mark.parametrize("cam", CAMERAS, ids=lambda c: c.name)
def test_physics_serve_speed_net_landing(cam: SyntheticCamera) -> None:
    theta = np.concatenate([SERVE_P0, _velocity_for(SERVE_P0, SERVE_LAND, SERVE_T)])
    obs = _synthetic_observations(cam, theta, SERVE_T, noise_px=0.5, seed=1)
    seg = fit_ballistic_segment(obs, cam.as_calibration(), RULES)

    speed_err, land_err = _errors(seg, theta, SERVE_LAND)
    t_net = (9.0 - theta[1]) / theta[4]
    z_net_true = ballistic_position(theta, np.array([t_net]), G)[0, 2]
    assert seg.net_crossing is not None
    net_err = abs(seg.net_crossing.z_m - z_net_true)
    _report(
        f"serve[{cam.name}]",
        f"true {np.linalg.norm(theta[3:]) * 3.6:.1f} km/h, est {seg.initial_speed_kmh:.1f} km/h "
        f"({100 * speed_err:.2f}%), landing err {land_err:.3f}m, net z err {net_err:.3f}m "
        f"(true {z_net_true:.2f}m), rms {seg.rms_reproj_px:.2f}px, inliers {seg.n_inliers}/"
        f"{seg.n_observations}",
    )
    assert speed_err <= 0.05
    assert land_err <= 0.25
    assert net_err <= 0.10
    assert seg.net_crossing.clears_net and seg.net_crossing.between_antennas
    assert seg.landing is not None and seg.landing.is_in and seg.landing.extrapolated
    assert seg.states[0].court_side == "side_b"
    assert seg.states[-1].court_side == "side_a"
    assert seg.states[0].ball.world_xyz_m is not None
    assert seg.position_std_m is not None


@pytest.mark.parametrize("cam", CAMERAS, ids=lambda c: c.name)
def test_physics_spike_speed_landing(cam: SyntheticCamera) -> None:
    """Short (~0.3 s) spikes need a contact-point anchor.

    Monocular depth scale is only fixed by gravity sag (~0.44 m over 0.3 s), so unanchored
    9-frame spikes are ill-conditioned (MC over 50 seeds at 0.5 px: median speed err 6-9%,
    landing 0.8-2 m). The anchor stands in for the attacker contact point from the contact
    detector (floor position via H + contact height), perturbed by 0.3 m per axis.
    """
    theta = np.concatenate([SPIKE_P0, _velocity_for(SPIKE_P0, SPIKE_LAND, SPIKE_T)])
    obs = _synthetic_observations(cam, theta, SPIKE_T, noise_px=0.5, seed=2)
    anchor = SPIKE_P0 + np.random.default_rng(12).normal(0.0, 0.3, 3)
    seg = fit_ballistic_segment(
        obs, cam.as_calibration(), RULES, anchor_xyz_m=tuple(anchor), anchor_sigma_m=0.5
    )
    speed_err, land_err = _errors(seg, theta, SPIKE_LAND)
    unanchored = fit_ballistic_segment(obs, cam.as_calibration(), RULES)
    u_speed, u_land = _errors(unanchored, theta, SPIKE_LAND)
    _report(
        f"spike[{cam.name}]",
        f"true {np.linalg.norm(theta[3:]) * 3.6:.1f} km/h, est {seg.initial_speed_kmh:.1f} km/h "
        f"({100 * speed_err:.2f}%), landing err {land_err:.3f}m, n_obs {len(obs)}, "
        f"rms {seg.rms_reproj_px:.2f}px | unanchored: {100 * u_speed:.2f}%, {u_land:.3f}m",
    )
    assert speed_err <= 0.08
    assert land_err <= 0.35
    assert seg.landing is not None and seg.landing.is_in


@pytest.mark.parametrize("cam", CAMERAS, ids=lambda c: c.name)
def test_physics_out_of_bounds_spike(cam: SyntheticCamera) -> None:
    land = (5.0, 19.2)
    theta = np.concatenate([SPIKE_P0, _velocity_for(SPIKE_P0, land, 0.4)])
    obs = _synthetic_observations(cam, theta, 0.4, noise_px=0.5, seed=3)
    seg = fit_ballistic_segment(obs, cam.as_calibration(), RULES)
    assert seg.landing is not None
    assert not seg.landing.is_in
    assert seg.landing.y_m > 18.0


@pytest.mark.parametrize("cam", CAMERAS, ids=lambda c: c.name)
def test_physics_end_to_end_with_estimated_calibration(cam: SyntheticCamera) -> None:
    calib = calibrate(_projected_profile(cam, noise_px=0.5, seed=7))
    theta = np.concatenate([SERVE_P0, _velocity_for(SERVE_P0, SERVE_LAND, SERVE_T)])
    obs = _synthetic_observations(cam, theta, SERVE_T, noise_px=0.5, seed=4)
    seg = fit_ballistic_segment(obs, calib, RULES)
    speed_err, land_err = _errors(seg, theta, SERVE_LAND)
    _report(
        f"serve_e2e[{cam.name}]",
        f"speed err {100 * speed_err:.2f}%, landing err {land_err:.3f}m "
        f"(f est {calib.K[0][0]:.0f} vs {cam.f:.0f})",
    )
    assert speed_err <= 0.08
    assert land_err <= 0.4


def test_physics_outlier_fallback_keeps_robust_fit() -> None:
    """5 obs with 2 gross outliers: rejection would leave 3 < 4 -> keep all-obs robust fit."""
    theta = np.concatenate([SPIKE_P0, _velocity_for(SPIKE_P0, SPIKE_LAND, SPIKE_T)])
    obs = _synthetic_observations(ENDLINE, theta, SPIKE_T, noise_px=0.3, seed=5)[:5]
    obs[1] = obs[1].model_copy(update={"pixel_xy": (obs[1].pixel_xy[0] + 60, obs[1].pixel_xy[1])})
    obs[3] = obs[3].model_copy(update={"pixel_xy": (obs[3].pixel_xy[0], obs[3].pixel_xy[1] - 60)})
    seg = fit_ballistic_segment(obs, ENDLINE.as_calibration(), RULES)
    assert seg.n_observations == 5
    assert seg.n_inliers == 5  # fallback: no refit on the 3 surviving inliers
    assert np.isfinite(seg.initial_speed_kmh)


def test_physics_inlier_rejection_on_long_segment() -> None:
    theta = np.concatenate([SERVE_P0, _velocity_for(SERVE_P0, SERVE_LAND, SERVE_T)])
    obs = _synthetic_observations(ENDLINE, theta, SERVE_T, noise_px=0.5, seed=6)
    obs[10] = obs[10].model_copy(
        update={"pixel_xy": (obs[10].pixel_xy[0] + 80, obs[10].pixel_xy[1])}
    )
    seg = fit_ballistic_segment(obs, ENDLINE.as_calibration(), RULES)
    assert seg.n_inliers == seg.n_observations - 1
    speed_err, land_err = _errors(seg, theta, SERVE_LAND)
    assert speed_err <= 0.05 and land_err <= 0.25


def test_landing_and_net_root_guards() -> None:
    # Ball skimming the floor below the radius height with tiny upward speed: no root.
    assert solve_landing_time(z0=0.05, vz=0.5, g=G) is None
    # Normal drop from 1 m at rest.
    t = solve_landing_time(z0=1.0, vz=0.0, g=G)
    assert t == pytest.approx(np.sqrt(2 * (1.0 - BALL_RADIUS_M) / G))

    # Lob that does not reach the floor within the extrapolation window -> landing None,
    # and purely lateral motion (Vy = 0) -> no net crossing.
    theta = np.array([4.5, 14.0, 2.0, 3.0, 0.0, 12.0])
    obs = _synthetic_observations(SIDELINE, theta, 0.4, noise_px=0.2, seed=8)
    seg = fit_ballistic_segment(obs, SIDELINE.as_calibration(), RULES, max_extrapolation_s=0.2)
    assert seg.landing is None
    assert seg.net_crossing is None


def test_fit_requires_four_observations() -> None:
    theta = np.concatenate([SPIKE_P0, _velocity_for(SPIKE_P0, SPIKE_LAND, SPIKE_T)])
    obs = _synthetic_observations(ENDLINE, theta, SPIKE_T, noise_px=0.0, seed=0)[:3]
    with pytest.raises(ValueError):
        fit_ballistic_segment(obs, ENDLINE.as_calibration(), RULES)


def test_reconstruct_rally_splits_at_contacts() -> None:
    cam = ENDLINE
    serve = np.concatenate([SERVE_P0, _velocity_for(SERVE_P0, (4.0, 3.0), SERVE_T)])
    obs1 = _synthetic_observations(cam, serve, SERVE_T, noise_px=0.3, seed=9, start_frame=0)
    contact = obs1[-1].frame_idx + 1
    dig_p0 = np.array([4.0, 3.0, 0.8])
    dig = np.concatenate([dig_p0, _velocity_for(dig_p0, (5.0, 6.5), 1.2)])
    obs2 = _synthetic_observations(cam, dig, 1.2, noise_px=0.3, seed=10, start_frame=contact)
    segs = reconstruct_rally([*obs1, *obs2], [0, contact], cam.as_calibration(), RULES)
    assert len(segs) == 2
    assert segs[0].end_frame < segs[1].start_frame == contact
    assert segs[1].p0_m[2] == pytest.approx(0.8, abs=0.15)
