"""Config-first volleyball court calibration: floor homography H and camera matrix P = K[R|t].

Calibration is driven by per-view JSON profiles (``config/court_*.json``, schema
:class:`CourtViewProfile`) holding clicked pixel positions of named court keypoints:
10 floor points (Z=0) plus the two net antenna tops (Z = ``rule_profile.antenna_top_height_m``).

World frame: X across the court [0, 9] m, Y along the court [0, 18] m (Y=0 far baseline,
net at Y=9), Z up.

CLI::

    # Interactive: click keypoints on frame 0 and save a new view profile
    uv run python -m backend.perception.court_calibrator --video data/golden_rally.mp4 \
        --calibrate --view-name endline --output config/court_endline.json

    # Report + overlay for an existing profile
    uv run python -m backend.perception.court_calibrator --video data/golden_rally.mp4 \
        --court-config config/court_endline.json --overlay /tmp/overlay.jpg

The 14-keypoint ONNX court model is kept strictly as an optional helper
(:func:`detect_court_keypoints_onnx`) and is never used by :func:`calibrate`.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from scipy.optimize import least_squares

from backend.schemas.rules_config import RuleProfile, RuleSetName, get_rule_profile
from backend.schemas.telemetry import (
    ANTENNA_KEYPOINT_NAMES,
    FLOOR_KEYPOINT_NAMES,
    CameraCalibration,
    CourtViewProfile,
    Keypoint2D,
)

if TYPE_CHECKING:
    import onnxruntime as ort

DEFAULT_COURT_CONFIG = Path("config/court_corners.json")
DEFAULT_COURT_ONNX = Path("weights/court_keypoints_14kpt.onnx")
NET_Y_M = 9.0
F_MIN_FACTOR = 0.3
F_MAX_FACTOR = 5.0
MIN_FLOOR_POINTS = 4
MIN_POINTS_FOR_FOCAL_REFINE = 6


class CalibrationError(ValueError):
    """Raised when a court profile does not contain enough keypoints to calibrate."""


# --------------------------------------------------------------------------- profile I/O
def load_court_profile(path: str | Path = DEFAULT_COURT_CONFIG) -> CourtViewProfile:
    return CourtViewProfile.model_validate_json(Path(path).read_text())


def save_court_profile(profile: CourtViewProfile, path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(profile.model_dump_json(indent=2) + "\n")


def _resolve_rule_profile(
    profile: CourtViewProfile, rule_profile: RuleProfile | RuleSetName | str | None
) -> RuleProfile:
    if isinstance(rule_profile, RuleProfile):
        return rule_profile
    if rule_profile is not None:
        return get_rule_profile(rule_profile)
    return get_rule_profile(profile.rule_profile or RuleSetName.NCAA_WOMEN)


def world_keypoints(
    profile: CourtViewProfile, rule_profile: RuleProfile
) -> dict[str, tuple[float, float, float]]:
    """Floor keypoints from the profile plus antenna tops derived from the rule profile."""
    world = {name: tuple(map(float, xyz)) for name, xyz in profile.world_keypoints_m.items()}
    width = profile.court_dimensions.width_m
    net_y = profile.court_dimensions.net_center_y_m
    z_top = rule_profile.antenna_top_height_m
    world["net_left_antenna_top"] = (0.0, net_y, z_top)
    world["net_right_antenna_top"] = (width, net_y, z_top)
    return world  # type: ignore[return-value]


# --------------------------------------------------------------------------- geometry helpers
def _K(f: float, cx: float, cy: float) -> np.ndarray:
    return np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def focal_from_homography(H: np.ndarray, cx: float, cy: float) -> float | None:
    """Closed-form single-view focal estimate (square pixels, known principal point).

    Uses Zhang's constraints r1·r2 = 0 and |r1| = |r2| on H = K[r1 r2 t].
    Returns ``None`` when the view is degenerate (e.g. fronto-parallel to the floor).
    """
    T = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]])
    Hc = T @ H
    h1, h2 = Hc[:, 0], Hc[:, 1]
    # a / f^2 + b = 0 for each constraint
    a = np.array([h1[0] * h2[0] + h1[1] * h2[1], h1[0] ** 2 + h1[1] ** 2 - h2[0] ** 2 - h2[1] ** 2])
    b = np.array([h1[2] * h2[2], h1[2] ** 2 - h2[2] ** 2])
    aa = float(a @ a)
    if aa < 1e-18:
        return None
    inv_f2 = -float(a @ b) / aa  # least squares for x = 1/f^2 in a*x + b = 0
    if inv_f2 <= 0:
        return None
    return float(1.0 / np.sqrt(inv_f2))


def _project(P: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    xyz = np.atleast_2d(np.asarray(xyz, dtype=np.float64))
    homo = np.hstack([xyz, np.ones((len(xyz), 1))]) @ P.T
    return homo[:, :2] / homo[:, 2:3]


def court_to_image(
    calib: CameraCalibration, xyz: Sequence[Sequence[float]] | np.ndarray
) -> np.ndarray:
    """Project world points (N, 3) in meters to pixels (N, 2) via P."""
    return _project(calib.P_array(), np.asarray(xyz, dtype=np.float64))


def image_to_court(
    calib: CameraCalibration, px: Sequence[Sequence[float]] | np.ndarray
) -> np.ndarray:
    """Map image pixels (N, 2) to court floor coordinates (N, 2) in meters via H^-1."""
    pts = np.asarray(px, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, calib.H_inv_array()).reshape(-1, 2)


def floor_to_image(
    calib: CameraCalibration, xy: Sequence[Sequence[float]] | np.ndarray
) -> np.ndarray:
    """Map court floor points (N, 2) in meters to image pixels (N, 2) via H."""
    pts = np.asarray(xy, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, calib.H_array()).reshape(-1, 2)


def _build_calibration(
    *,
    K: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    H: np.ndarray,
    image_size: tuple[int, int],
    view_name: str | None,
    focal_estimated: bool,
    world: np.ndarray,
    pixels: np.ndarray,
    tracking_ok: bool = True,
) -> CameraCalibration:
    R, _ = cv2.Rodrigues(rvec)
    t = tvec.reshape(3, 1)
    P = K @ np.hstack([R, t])
    if len(world):
        err = np.linalg.norm(_project(P, world) - pixels, axis=1)
        rms, mx = float(np.sqrt(np.mean(err**2))), float(err.max())
    else:
        rms = mx = 0.0
    H = H / H[2, 2]
    center = (-R.T @ t).ravel()
    return CameraCalibration(
        view_name=view_name,
        image_size=image_size,
        K=K.tolist(),
        rvec=tuple(float(v) for v in np.ravel(rvec)),
        tvec=tuple(float(v) for v in np.ravel(tvec)),
        R=R.tolist(),
        P=P.tolist(),
        H_court_to_image=H.tolist(),
        H_image_to_court=np.linalg.inv(H).tolist(),
        focal_estimated=focal_estimated,
        reprojection_rms_px=rms,
        reprojection_max_px=mx,
        n_points=len(world),
        camera_center_m=(float(center[0]), float(center[1]), float(center[2])),
        tracking_ok=tracking_ok,
    )


# --------------------------------------------------------------------------- calibration
def calibrate(
    profile: CourtViewProfile,
    rule_profile: RuleProfile | RuleSetName | str | None = None,
    image_size: tuple[int, int] | None = None,
) -> CameraCalibration:
    """Compute floor homography H and projection matrix P = K[R|t] from a view profile.

    If ``profile.intrinsics`` is absent, the focal length is estimated: initialised from the
    closed-form homography estimate (fallback: image width) and refined jointly with pose
    by bounded least squares, with ``f`` constrained to ``[0.3 W, 5.0 W]``.

    Lens distortion (``intrinsics.dist_coeffs``) is removed from the clicked keypoints up
    front, so H and P operate in undistorted pixel space.
    """
    rules = _resolve_rule_profile(profile, rule_profile)
    size = image_size or profile.image_size
    if size is None:
        raise CalibrationError("image_size is required (set it in the profile or pass it).")
    width, height = int(size[0]), int(size[1])
    world_map = world_keypoints(profile, rules)

    names = [
        n
        for n in (*FLOOR_KEYPOINT_NAMES, *ANTENNA_KEYPOINT_NAMES)
        if profile.pixel_keypoints.get(n) is not None and n in world_map
    ]
    floor_names = [n for n in names if n in FLOOR_KEYPOINT_NAMES]
    if len(floor_names) < MIN_FLOOR_POINTS:
        raise CalibrationError(
            f"Profile has {len(floor_names)} visible floor keypoints; at least "
            f"{MIN_FLOOR_POINTS} are required. Run `python -m backend.perception.court_calibrator "
            f"--calibrate --video <video>` to click them."
        )

    world = np.array([world_map[n] for n in names], dtype=np.float64)
    pixels = np.array([profile.pixel_keypoints[n] for n in names], dtype=np.float64)

    intr = profile.intrinsics
    if intr is not None and intr.dist_coeffs and any(abs(c) > 0 for c in intr.dist_coeffs):
        dist = np.asarray(intr.dist_coeffs, dtype=np.float64)
        pixels = cv2.undistortPoints(pixels.reshape(-1, 1, 2), intr.K(), dist, P=intr.K()).reshape(
            -1, 2
        )

    floor_mask = np.array([n in FLOOR_KEYPOINT_NAMES for n in names])
    floor_world = world[floor_mask][:, :2]
    floor_px = pixels[floor_mask]
    method = cv2.RANSAC if len(floor_world) > 4 else 0
    H, _ = cv2.findHomography(floor_world, floor_px, method, 3.0)
    if H is None:
        raise CalibrationError("Homography estimation failed (degenerate floor keypoints?).")

    # ---- intrinsics
    if intr is not None:
        K = intr.K()
        cx, cy = intr.cx, intr.cy
        focal_estimated = False
    else:
        cx, cy = width / 2.0, height / 2.0
        f_lo, f_hi = F_MIN_FACTOR * width, F_MAX_FACTOR * width
        f0 = focal_from_homography(H, cx, cy)
        if f0 is None or not (f_lo <= f0 <= f_hi):
            f0 = float(width)
        f0 = float(np.clip(f0, f_lo * 1.0001, f_hi * 0.9999))
        K = _K(f0, cx, cy)
        focal_estimated = True

    # ---- pose
    zero_dist = np.zeros(5)
    ok, rvec, tvec = cv2.solvePnP(world, pixels, K, zero_dist, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        raise CalibrationError("solvePnP failed.")
    ok, rvec, tvec = cv2.solvePnP(
        world,
        pixels,
        K,
        zero_dist,
        rvec,
        tvec,
        useExtrinsicGuess=True,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )

    if focal_estimated and len(world) >= MIN_POINTS_FOR_FOCAL_REFINE:

        def residuals(x: np.ndarray) -> np.ndarray:
            proj, _ = cv2.projectPoints(world, x[1:4], x[4:7], _K(x[0], cx, cy), zero_dist)
            return (proj.reshape(-1, 2) - pixels).ravel()

        x0 = np.concatenate([[K[0, 0]], rvec.ravel(), tvec.ravel()])
        lb = np.concatenate([[F_MIN_FACTOR * width], np.full(6, -np.inf)])
        ub = np.concatenate([[F_MAX_FACTOR * width], np.full(6, np.inf)])
        sol = least_squares(residuals, x0, bounds=(lb, ub), x_scale="jac", method="trf")
        K = _K(float(sol.x[0]), cx, cy)
        rvec, tvec = sol.x[1:4].reshape(3, 1), sol.x[4:7].reshape(3, 1)

    return _build_calibration(
        K=K,
        rvec=np.asarray(rvec, dtype=np.float64),
        tvec=np.asarray(tvec, dtype=np.float64),
        H=H,
        image_size=(width, height),
        view_name=profile.view_name,
        focal_estimated=focal_estimated,
        world=world,
        pixels=pixels,
    )


def calibration_from_projection(
    P: np.ndarray,
    H: np.ndarray,
    base: CameraCalibration,
    tracking_ok: bool = True,
) -> CameraCalibration:
    """Build a CameraCalibration from an updated P / H (e.g. after camera pan/tilt/zoom)."""
    P = np.asarray(P, dtype=np.float64)
    if np.linalg.det(P[:, :3]) < 0:
        P = -P
    K, R, c_h, *_ = cv2.decomposeProjectionMatrix(P)
    K = K / K[2, 2]
    center = (c_h[:3] / c_h[3]).ravel()
    t = -R @ center
    rvec, _ = cv2.Rodrigues(R)
    H = np.asarray(H, dtype=np.float64)
    H = H / H[2, 2]
    P_out = P / np.linalg.norm(P[2, :3])
    return base.model_copy(
        update={
            "K": K.tolist(),
            "R": R.tolist(),
            "rvec": tuple(float(v) for v in rvec.ravel()),
            "tvec": tuple(float(v) for v in t.ravel()),
            "P": P_out.tolist(),
            "H_court_to_image": H.tolist(),
            "H_image_to_court": np.linalg.inv(H).tolist(),
            "camera_center_m": (float(center[0]), float(center[1]), float(center[2])),
            "tracking_ok": tracking_ok,
        }
    )


# --------------------------------------------------------------------------- LK tracking
class CourtTracker:
    """Maintain H and P across broadcast pan/tilt/zoom with Lucas-Kanade optical flow.

    For a camera rotating/zooming about a fixed centre, consecutive images are related by a
    homography G regardless of scene depth, so ``P_t = G_t @ P_0`` and ``H_t = G_t @ H_0``.
    G is estimated each frame from LK-tracked corners (forward-backward checked) with RANSAC,
    which rejects features on moving players. Features are re-seeded when inliers run low.
    """

    def __init__(
        self,
        calib: CameraCalibration,
        first_bgr: np.ndarray,
        *,
        max_corners: int = 600,
        min_inliers: int = 40,
        fb_max_err_px: float = 1.0,
        ransac_thresh_px: float = 2.0,
        ignore_bottom_frac: float = 0.0,
    ) -> None:
        self.base = calib
        self.max_corners = max_corners
        self.min_inliers = min_inliers
        self.fb_max_err_px = fb_max_err_px
        self.ransac_thresh_px = ransac_thresh_px
        self.ignore_bottom_frac = ignore_bottom_frac
        self._P0 = calib.P_array()
        self._H0 = calib.H_array()
        self.G = np.eye(3)
        self._prev_gray = self._gray(first_bgr)
        self._prev_pts = self._seed(self._prev_gray)
        self.current = calib
        self.last_inliers = len(self._prev_pts)

    @staticmethod
    def _gray(bgr: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr

    def _seed(self, gray: np.ndarray) -> np.ndarray:
        mask = np.full(gray.shape, 255, dtype=np.uint8)
        if self.ignore_bottom_frac > 0:
            mask[int(gray.shape[0] * (1.0 - self.ignore_bottom_frac)) :, :] = 0
        pts = cv2.goodFeaturesToTrack(
            gray, maxCorners=self.max_corners, qualityLevel=0.01, minDistance=12, mask=mask
        )
        return np.empty((0, 1, 2), np.float32) if pts is None else pts.astype(np.float32)

    def update(self, bgr: np.ndarray) -> CameraCalibration:
        """Track into a new frame and return the updated calibration."""
        gray = self._gray(bgr)
        G_step: np.ndarray | None = None
        n_inliers = 0
        if len(self._prev_pts) >= 8:
            lk = {"winSize": (21, 21), "maxLevel": 4}
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(self._prev_gray, gray, self._prev_pts, None, **lk)
            back, st_b, _ = cv2.calcOpticalFlowPyrLK(gray, self._prev_gray, nxt, None, **lk)
            fb = np.linalg.norm((back - self._prev_pts).reshape(-1, 2), axis=1)
            good = (st.ravel() == 1) & (st_b.ravel() == 1) & (fb < self.fb_max_err_px)
            if good.sum() >= 8:
                src, dst = self._prev_pts[good], nxt[good]
                G_step, inl = cv2.findHomography(src, dst, cv2.RANSAC, self.ransac_thresh_px)
                n_inliers = int(inl.sum()) if inl is not None else 0
        self.last_inliers = n_inliers
        tracking_ok = G_step is not None and n_inliers >= self.min_inliers
        if tracking_ok:
            assert G_step is not None
            self.G = G_step @ self.G
            self.G /= self.G[2, 2]
            self.current = calibration_from_projection(
                self.G @ self._P0, self.G @ self._H0, self.base, tracking_ok=True
            )
        else:
            self.current = self.current.model_copy(update={"tracking_ok": False})
        self._prev_gray = gray
        self._prev_pts = self._seed(gray)
        return self.current


# --------------------------------------------------------------------------- overlay
def court_line_segments(rule_profile: RuleProfile) -> list[tuple[tuple[float, float, float], ...]]:
    w, length, net_y = rule_profile.court_width_m, rule_profile.court_length_m, NET_Y_M
    a = rule_profile.attack_line_distance_m
    zn, zt = rule_profile.net_height_m, rule_profile.antenna_top_height_m
    return [
        ((0, 0, 0), (w, 0, 0)),
        ((0, length, 0), (w, length, 0)),
        ((0, 0, 0), (0, length, 0)),
        ((w, 0, 0), (w, length, 0)),
        ((0, net_y, 0), (w, net_y, 0)),
        ((0, net_y - a, 0), (w, net_y - a, 0)),
        ((0, net_y + a, 0), (w, net_y + a, 0)),
        ((0, net_y, zn), (w, net_y, zn)),
        ((0, net_y, zn - 1.0), (0, net_y, zt)),
        ((w, net_y, zn - 1.0), (w, net_y, zt)),
    ]


def draw_court_overlay(
    bgr: np.ndarray, calib: CameraCalibration, rule_profile: RuleProfile
) -> np.ndarray:
    out = bgr.copy()
    R = np.asarray(calib.R)
    t = np.asarray(calib.tvec).reshape(3, 1)
    for p, q in court_line_segments(rule_profile):
        pts = np.linspace(np.asarray(p, float), np.asarray(q, float), 30)
        depth = (R @ pts.T + t)[2]
        pts = pts[depth > 0.1]
        if len(pts) < 2:
            continue
        px = court_to_image(calib, pts).round().astype(np.int32)
        cv2.polylines(out, [px.reshape(-1, 1, 2)], False, (0, 255, 255), 2, cv2.LINE_AA)
    return out


# --------------------------------------------------------------------------- optional ONNX helper
@lru_cache(maxsize=2)
def _onnx_session(model_path: str) -> ort.InferenceSession:
    import onnxruntime as ort

    return ort.InferenceSession(
        model_path, providers=["CoreMLExecutionProvider", "CPUExecutionProvider"]
    )


def detect_court_keypoints_onnx(
    bgr: np.ndarray, model_path: str | Path = DEFAULT_COURT_ONNX, input_size: int = 640
) -> list[Keypoint2D]:
    """Optional helper: raw 14 court keypoints from ``court_keypoints_14kpt.onnx``.

    Returns keypoints in original-image pixels in model index order. No mapping to named
    profile keypoints is attempted; this is never used by :func:`calibrate`.
    """
    sess = _onnx_session(str(model_path))
    h, w = bgr.shape[:2]
    scale = min(input_size / w, input_size / h)
    nw, nh = round(w * scale), round(h * scale)
    pad_x, pad_y = (input_size - nw) // 2, (input_size - nh) // 2
    canvas = np.full((input_size, input_size, 3), 114, dtype=np.uint8)
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = cv2.resize(bgr, (nw, nh))
    blob = (
        cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    )
    out = sess.run(None, {sess.get_inputs()[0].name: blob})[0][0].T  # (8400, 47)
    best = out[int(np.argmax(out[:, 4]))]
    kpts = best[5:].reshape(-1, 3)
    return [
        Keypoint2D(
            x=float((x - pad_x) / scale),
            y=float((y - pad_y) / scale),
            confidence=float(np.clip(v, 0.0, 1.0)),
        )
        for x, y, v in kpts
    ]


# --------------------------------------------------------------------------- CLI
def _interactive_click(
    image: np.ndarray, profile: CourtViewProfile, rules: RuleProfile
) -> CourtViewProfile | None:  # pragma: no cover - requires a display
    names = [*FLOOR_KEYPOINT_NAMES, *ANTENNA_KEYPOINT_NAMES]
    window = "VolleyStudio court calibration"
    clicks: dict[str, tuple[float, float] | None] = {}
    state = {"idx": 0}

    def on_mouse(event: int, x: int, y: int, *_: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and state["idx"] < len(names):
            clicks[names[state["idx"]]] = (float(x), float(y))
            state["idx"] += 1

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, on_mouse)
    h, w = image.shape[:2]
    while True:
        canvas = image.copy()
        for name, pt in clicks.items():
            if pt is not None:
                cv2.circle(canvas, (int(pt[0]), int(pt[1])), 6, (0, 0, 255), -1)
                cv2.putText(
                    canvas,
                    name,
                    (int(pt[0]) + 8, int(pt[1]) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 255),
                    1,
                    cv2.LINE_AA,
                )
        if state["idx"] < len(names):
            msg = (
                f"[{state['idx'] + 1}/{len(names)}] click {names[state['idx']]}   "
                "s=skip  u=undo  q=quit"
            )
        else:
            candidate = profile.model_copy(
                update={"pixel_keypoints": {n: clicks.get(n) for n in names}, "image_size": (w, h)}
            )
            try:
                calib = calibrate(candidate, rules)
                canvas = draw_court_overlay(canvas, calib, rules)
                msg = (
                    f"f={calib.K[0][0]:.0f}px rms={calib.reprojection_rms_px:.2f}px "
                    f"max={calib.reprojection_max_px:.2f}px   Enter=save  r=restart  q=quit"
                )
            except CalibrationError as exc:
                msg = f"{exc}   r=restart  q=quit"
                candidate = None  # type: ignore[assignment]
        cv2.rectangle(canvas, (0, 0), (w, 36), (0, 0, 0), -1)
        cv2.putText(
            canvas, msg, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA
        )
        cv2.imshow(window, canvas)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
            cv2.destroyWindow(window)
            return None
        if key == ord("s") and state["idx"] < len(names):
            clicks[names[state["idx"]]] = None
            state["idx"] += 1
        elif key == ord("u") and state["idx"] > 0:
            state["idx"] -= 1
            clicks.pop(names[state["idx"]], None)
        elif key == ord("r"):
            clicks.clear()
            state["idx"] = 0
        elif key in (13, 10) and state["idx"] >= len(names) and candidate is not None:
            cv2.destroyWindow(window)
            return candidate


def main(argv: Sequence[str] | None = None) -> int:  # pragma: no cover - CLI wrapper
    from backend.ingest.stream_reader import read_first_frame

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--video", type=Path, help="Video file/stream to grab frame 0 from.")
    parser.add_argument("--court-config", type=Path, default=DEFAULT_COURT_CONFIG)
    parser.add_argument("--rule-profile", default=None, choices=[r.value for r in RuleSetName])
    parser.add_argument("--calibrate", action="store_true", help="Interactively click keypoints.")
    parser.add_argument("--view-name", default=None, help="e.g. endline, sideline.")
    parser.add_argument("--output", type=Path, default=None, help="Where to save the profile.")
    parser.add_argument("--overlay", type=Path, default=None, help="Write overlay image here.")
    args = parser.parse_args(argv)

    profile = load_court_profile(args.court_config)
    rules = _resolve_rule_profile(profile, args.rule_profile)
    frame = read_first_frame(args.video) if args.video else None

    if args.calibrate:
        if frame is None:
            parser.error("--calibrate requires --video")
        base = profile.model_copy(
            update={
                "view_name": args.view_name or profile.view_name,
                "source_video": str(args.video),
                "rule_profile": rules.name,
            }
        )
        result = _interactive_click(frame.image, base, rules)
        if result is None:
            print("Calibration aborted.")
            return 1
        out = args.output or (
            Path(f"config/court_{args.view_name}.json") if args.view_name else args.court_config
        )
        save_court_profile(result, out)
        print(f"Saved view profile -> {out}")
        profile = result

    image_size = profile.image_size or (
        (frame.image.shape[1], frame.image.shape[0]) if frame is not None else None
    )
    try:
        calib = calibrate(profile, rules, image_size=image_size)
    except CalibrationError as exc:
        print(f"Calibration error: {exc}", file=sys.stderr)
        return 2
    print(
        calib.model_dump_json(
            indent=2,
            include={
                "view_name",
                "image_size",
                "K",
                "camera_center_m",
                "focal_estimated",
                "reprojection_rms_px",
                "reprojection_max_px",
                "n_points",
            },
        )
    )
    if args.overlay:
        if frame is None:
            parser.error("--overlay requires --video")
        cv2.imwrite(str(args.overlay), draw_court_overlay(frame.image, calib, rules))
        print(f"Wrote overlay -> {args.overlay}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
