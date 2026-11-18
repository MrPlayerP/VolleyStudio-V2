"""Court calibration preview/save (frame 0 + keypoint reprojection)."""

from __future__ import annotations

import base64
from typing import Annotated

import cv2
import numpy as np
from fastapi import APIRouter, Depends, HTTPException

from backend.api.deps import get_settings
from backend.api.paths import rel_to_root, resolve_user_path
from backend.api.settings import ApiSettings
from backend.ingest.stream_reader import read_first_frame
from backend.perception.court_calibrator import (
    CalibrationError,
    calibrate,
    court_line_segments,
    court_to_image,
    load_court_profile,
    save_court_profile,
)
from backend.schemas.api import (
    CalibrationPreviewRequest,
    CalibrationPreviewResponse,
    CalibrationSaveRequest,
    CalibrationSaveResponse,
    OverlaySegment,
)
from backend.schemas.rules_config import RuleSetName, get_rule_profile
from backend.schemas.telemetry import (
    ANTENNA_KEYPOINT_NAMES,
    FLOOR_KEYPOINT_NAMES,
    CameraCalibration,
    CourtViewProfile,
)

router = APIRouter(prefix="/api/calibrate", tags=["calibration"])

KEYPOINT_NAMES = [*FLOOR_KEYPOINT_NAMES, *ANTENNA_KEYPOINT_NAMES]
VIDEO_SUFFIXES = (".mp4", ".mov", ".avi")
OVERLAY_SAMPLES = 30

# Standard 9 m x 18 m floor points (X across, Y along; Y=0 far baseline, net at Y=9).
STANDARD_WORLD: dict[str, tuple[float, float, float]] = {
    "far_left_baseline": (0.0, 0.0, 0.0),
    "far_right_baseline": (9.0, 0.0, 0.0),
    "far_left_attack": (0.0, 6.0, 0.0),
    "far_right_attack": (9.0, 6.0, 0.0),
    "net_left_floor": (0.0, 9.0, 0.0),
    "net_right_floor": (9.0, 9.0, 0.0),
    "near_left_attack": (0.0, 12.0, 0.0),
    "near_right_attack": (9.0, 12.0, 0.0),
    "near_left_baseline": (0.0, 18.0, 0.0),
    "near_right_baseline": (9.0, 18.0, 0.0),
}


def _full_keypoints(
    base: dict[str, tuple[float, float] | None] | None,
    override: dict[str, tuple[float, float] | None] | None,
) -> dict[str, tuple[float, float] | None]:
    merged: dict[str, tuple[float, float] | None] = {n: None for n in KEYPOINT_NAMES}
    for src in (base, override):
        for name, xy in (src or {}).items():
            if name in merged:
                merged[name] = None if xy is None else (float(xy[0]), float(xy[1]))
    return merged


def _overlay(calib: CameraCalibration, rules_name: RuleSetName) -> list[OverlaySegment]:
    rules = get_rule_profile(rules_name)
    R = np.asarray(calib.R)
    t = np.asarray(calib.tvec).reshape(3, 1)
    out: list[OverlaySegment] = []
    for p, q in court_line_segments(rules):
        pts = np.linspace(np.asarray(p, float), np.asarray(q, float), OVERLAY_SAMPLES)
        pts = pts[(R @ pts.T + t)[2] > 0.1]  # in front of the camera
        if len(pts) < 2:
            continue
        px = court_to_image(calib, pts)
        if p[2] == q[2] == 0.0:
            kind = "floor"
        elif p[2] == q[2]:
            kind = "net"
        else:
            kind = "antenna"
        out.append(OverlaySegment(kind=kind, points=[(float(x), float(y)) for x, y in px]))
    return out


@router.post("/preview", response_model=CalibrationPreviewResponse)
def preview(
    body: CalibrationPreviewRequest, settings: Annotated[ApiSettings, Depends(get_settings)]
) -> CalibrationPreviewResponse:
    video = resolve_user_path(
        settings, body.video_path, roots=(settings.data_dir,), suffixes=VIDEO_SUFFIXES
    )
    profile: CourtViewProfile | None = None
    if body.court_config_path:
        cfg = resolve_user_path(
            settings, body.court_config_path, roots=(settings.config_dir,), suffixes=(".json",)
        )
        profile = load_court_profile(cfg)
    frame = read_first_frame(video).image
    h, w = frame.shape[:2]
    keypoints = _full_keypoints(profile.pixel_keypoints if profile else None, body.pixel_keypoints)
    rules_name = body.rule_profile or (profile.rule_profile if profile else None)
    rules_name = rules_name or RuleSetName.NCAA_WOMEN

    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode frame 0")
    resp = CalibrationPreviewResponse(
        image_jpeg_b64=base64.b64encode(buf.tobytes()).decode("ascii"),
        image_size=(w, h),
        pixel_keypoints=keypoints,
        keypoint_names=KEYPOINT_NAMES,
    )
    trial = CourtViewProfile(
        world_keypoints_m=STANDARD_WORLD, pixel_keypoints=keypoints, image_size=(w, h)
    )
    try:
        calib = calibrate(trial, get_rule_profile(rules_name), image_size=(w, h))
    except (CalibrationError, ValueError, cv2.error) as exc:
        return resp.model_copy(update={"error": str(exc)})
    return resp.model_copy(
        update={
            "reprojection_rms_px": calib.reprojection_rms_px,
            "reprojection_max_px": calib.reprojection_max_px,
            "n_points": calib.n_points,
            "overlay": _overlay(calib, rules_name),
        }
    )


@router.post("/save", response_model=CalibrationSaveResponse)
def save(
    body: CalibrationSaveRequest, settings: Annotated[ApiSettings, Depends(get_settings)]
) -> CalibrationSaveResponse:
    video = resolve_user_path(
        settings, body.video_path, roots=(settings.data_dir,), suffixes=VIDEO_SUFFIXES
    )
    frame = read_first_frame(video).image
    h, w = frame.shape[:2]
    profile = CourtViewProfile(
        world_keypoints_m=STANDARD_WORLD,
        pixel_keypoints=_full_keypoints(None, body.pixel_keypoints),
        view_name=body.view_name or body.config_name,
        source_video=rel_to_root(settings, video),
        frame_idx=0,
        image_size=(w, h),
        rule_profile=body.rule_profile,
    )
    try:
        calib = calibrate(profile, get_rule_profile(body.rule_profile), image_size=(w, h))
    except (CalibrationError, ValueError, cv2.error) as exc:
        raise HTTPException(status_code=422, detail=f"Calibration failed: {exc}") from exc
    out = settings.config_dir / f"{body.config_name}.json"
    save_court_profile(profile, out)
    return CalibrationSaveResponse(
        court_config_path=rel_to_root(settings, out),
        reprojection_rms_px=calib.reprojection_rms_px,
        reprojection_max_px=calib.reprojection_max_px,
        n_points=calib.n_points,
    )
