"""Strict Pydantic v2 data contracts passed between all VolleyStudio v2.0 pipeline stages."""

from __future__ import annotations

from enum import Enum
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

from backend.schemas.rules_config import RuleSetName


class DataVolleySkill(str, Enum):
    SERVE = "S"
    RECEPTION = "R"
    SET = "E"
    ATTACK = "A"
    BLOCK = "B"
    DIG = "D"
    FREEBALL = "F"


class DataVolleyQuality(str, Enum):
    PERFECT = "#"
    POSITIVE = "+"
    EXCLAMATION = "!"
    NEGATIVE = "-"
    OVERPASS = "/"
    ERROR = "="


class BoundingBox(BaseModel):
    """Axis-aligned 2D bounding box in pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float = Field(..., ge=0.0, le=1.0)
    class_id: int
    class_name: str
    track_id: int | None = None


class Keypoint2D(BaseModel):
    """Single 2D COCO skeleton keypoint."""

    x: float
    y: float
    confidence: float = Field(..., ge=0.0, le=1.0)


class PlayerPose(BaseModel):
    """Per-player tracked pose, team color descriptor, and jersey OCR output."""

    track_id: int
    bbox: BoundingBox
    keypoints: list[Keypoint2D] = Field(
        ..., description="17 COCO keypoints from RTMPose-m."
    )
    court_xy_m: tuple[float, float] | None = Field(
        default=None, description="Homography-projected floor position (x, y) in meters."
    )
    torso_lab_color: tuple[float, float, float] | None = None
    team_side: Literal["home", "away", "referee", "bench", "unknown"] = "unknown"
    jersey_number: str | None = None
    jersey_confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class BallState3D(BaseModel):
    """2D fused ball observation and 3D ballistic state."""

    pixel_xy: tuple[float, float] | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    source: Literal["vballnet", "rfdetr", "fused", "interpolated", "missing"] = "missing"
    world_xyz_m: tuple[float, float, float] | None = None
    velocity_xyz_mps: tuple[float, float, float] | None = None
    acceleration_mps2: float | None = None


class TouchEvent(BaseModel):
    """Volleyball contact event emitted by the delayed-commit FSM."""

    frame_idx: int = Field(..., ge=0)
    timestamp_s: float = Field(..., ge=0.0)
    team_side: Literal["home", "away", "unknown"] = "unknown"
    player_track_id: int | None = None
    jersey_number: str | None = None
    skill: DataVolleySkill
    quality: DataVolleyQuality | None = None
    contact_xyz_m: tuple[float, float, float] | None = None
    committed: bool = False
    relabelled_from: DataVolleySkill | None = None


class FrameTelemetry(BaseModel):
    """Top-level per-frame telemetry contract emitted by perception and consumed by brain/exporters."""

    frame_idx: int = Field(..., ge=0)
    timestamp_s: float = Field(..., ge=0.0)
    rule_profile: RuleSetName = RuleSetName.NCAA_WOMEN
    ball: BallState3D
    players: list[PlayerPose] = Field(default_factory=list)
    raw_detections: list[BoundingBox] = Field(default_factory=list)
    touch_events: list[TouchEvent] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Phase 1: ingest, court calibration, and monocular ballistic physics contracts
# ---------------------------------------------------------------------------

FLOOR_KEYPOINT_NAMES: tuple[str, ...] = (
    "far_left_baseline",
    "far_right_baseline",
    "far_left_attack",
    "far_right_attack",
    "net_left_floor",
    "net_right_floor",
    "near_left_attack",
    "near_right_attack",
    "near_left_baseline",
    "near_right_baseline",
)
ANTENNA_KEYPOINT_NAMES: tuple[str, ...] = ("net_left_antenna_top", "net_right_antenna_top")


def _check_matrix(value: list[list[float]], rows: int, cols: int, name: str) -> list[list[float]]:
    if len(value) != rows or any(len(r) != cols for r in value):
        raise ValueError(f"{name} must be a {rows}x{cols} matrix")
    return value


class VideoFrame(BaseModel):
    """Single decoded BGR frame with deterministic index and presentation timestamp."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    frame_idx: int = Field(..., ge=0)
    timestamp_s: float = Field(..., ge=0.0)
    image: np.ndarray = Field(..., description="BGR uint8 image, shape (H, W, 3).")
    pts: int | None = None

    @field_validator("image")
    @classmethod
    def _validate_image(cls, v: np.ndarray) -> np.ndarray:
        if not isinstance(v, np.ndarray) or v.ndim != 3 or v.shape[2] != 3 or v.dtype != np.uint8:
            raise ValueError("image must be a BGR uint8 ndarray of shape (H, W, 3)")
        return v


class StreamInfo(BaseModel):
    """Static metadata about an opened video file or live stream."""

    source: str
    is_live: bool
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    fps: float | None = Field(default=None, gt=0.0)
    time_base: float | None = Field(default=None, gt=0.0)
    n_frames: int | None = Field(default=None, ge=0)


class CameraIntrinsics(BaseModel):
    """Pinhole intrinsics (pixels) with optional OpenCV distortion coefficients."""

    fx: float = Field(..., gt=0.0)
    fy: float = Field(..., gt=0.0)
    cx: float
    cy: float
    dist_coeffs: list[float] = Field(default_factory=list)

    def K(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]], dtype=np.float64
        )


class CourtDimensions(BaseModel):
    width_m: float = Field(default=9.0, gt=0.0)
    length_m: float = Field(default=18.0, gt=0.0)
    attack_line_distance_from_net_m: float = Field(default=3.0, gt=0.0)
    net_center_y_m: float = Field(default=9.0, gt=0.0)


class CourtViewProfile(BaseModel):
    """Per-camera-view court calibration config (e.g. config/court_endline.json).

    World frame: X across the court [0, 9], Y along the court [0, 18] with Y=0 at the far
    baseline and the net at Y=9, Z up. Antenna-top world coordinates are derived from the
    rule profile (``antenna_top_height_m``) and are not stored.
    """

    schema_version: str = "1.0"
    standard: str = "FIVB_NCAA_9x18"
    units: Literal["meters"] = "meters"
    court_dimensions: CourtDimensions = Field(default_factory=CourtDimensions)
    world_keypoints_m: dict[str, tuple[float, float, float]]
    pixel_keypoints: dict[str, tuple[float, float] | None]
    view_name: str | None = None
    source_video: str | None = None
    frame_idx: int = Field(default=0, ge=0)
    image_size: tuple[int, int] | None = Field(default=None, description="(width, height) px.")
    rule_profile: RuleSetName | None = None
    intrinsics: CameraIntrinsics | None = None


class CameraCalibration(BaseModel):
    """Calibrated camera: floor homography H and full projection P = K[R|t]."""

    view_name: str | None = None
    image_size: tuple[int, int] = Field(..., description="(width, height) px.")
    K: list[list[float]]
    rvec: tuple[float, float, float]
    tvec: tuple[float, float, float]
    R: list[list[float]]
    P: list[list[float]]
    H_court_to_image: list[list[float]]
    H_image_to_court: list[list[float]]
    focal_estimated: bool
    reprojection_rms_px: float = Field(..., ge=0.0)
    reprojection_max_px: float = Field(..., ge=0.0)
    n_points: int = Field(..., ge=0)
    camera_center_m: tuple[float, float, float]
    tracking_ok: bool = True

    @field_validator("K", "R", "H_court_to_image", "H_image_to_court")
    @classmethod
    def _validate_3x3(cls, v: list[list[float]], info: ValidationInfo) -> list[list[float]]:
        return _check_matrix(v, 3, 3, info.field_name or "matrix")

    @field_validator("P")
    @classmethod
    def _validate_3x4(cls, v: list[list[float]]) -> list[list[float]]:
        return _check_matrix(v, 3, 4, "P")

    def K_array(self) -> np.ndarray:
        return np.asarray(self.K, dtype=np.float64)

    def P_array(self) -> np.ndarray:
        return np.asarray(self.P, dtype=np.float64)

    def H_array(self) -> np.ndarray:
        """Court floor (x, y, 1) -> image pixel homography."""
        return np.asarray(self.H_court_to_image, dtype=np.float64)

    def H_inv_array(self) -> np.ndarray:
        """Image pixel -> court floor (x, y, 1) homography."""
        return np.asarray(self.H_image_to_court, dtype=np.float64)


class BallObservation2D(BaseModel):
    """2D ball detection used as input to the 3D ballistic solver."""

    frame_idx: int = Field(..., ge=0)
    timestamp_s: float = Field(..., ge=0.0)
    pixel_xy: tuple[float, float]
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    source: Literal["vballnet", "rfdetr", "fused", "interpolated", "missing"] = "fused"


class BallTracklet(BaseModel):
    """A Kalman-linked run of ball candidates (one physical object, possibly a false peak)."""

    tracklet_id: int
    start_frame: int = Field(..., ge=0)
    end_frame: int = Field(..., ge=0)
    n_points: int = Field(..., ge=1)
    mean_confidence: float = Field(..., ge=0.0, le=1.0)
    score: float


class BallChain(BaseModel):
    """Consecutive linked tracklets: one continuous stretch of ball-in-play (breaks = ball out of play)."""

    chain_id: int
    start_frame: int = Field(..., ge=0)
    end_frame: int = Field(..., ge=0)
    tracklet_ids: list[int]


class NetCrossing3D(BaseModel):
    timestamp_s: float
    x_m: float
    z_m: float
    clears_net: bool
    between_antennas: bool


class LandingPoint3D(BaseModel):
    timestamp_s: float
    x_m: float
    y_m: float
    is_in: bool
    extrapolated: bool


class BallStateFrame(BaseModel):
    """3D ball state at a specific frame, with 3D court half (side_a: Y < 9 m)."""

    frame_idx: int = Field(..., ge=0)
    timestamp_s: float = Field(..., ge=0.0)
    ball: BallState3D
    court_side: Literal["side_a", "side_b"]


class BallisticSegment3D(BaseModel):
    """Physics-constrained 3D ball flight between two contacts."""

    start_frame: int = Field(..., ge=0)
    end_frame: int = Field(..., ge=0)
    t_start_s: float = Field(..., ge=0.0)
    p0_m: tuple[float, float, float]
    v0_mps: tuple[float, float, float]
    gravity_mps2: float = Field(..., gt=0.0)
    initial_speed_kmh: float = Field(..., ge=0.0)
    max_speed_kmh: float = Field(..., ge=0.0)
    rms_reproj_px: float = Field(..., ge=0.0)
    n_observations: int = Field(..., ge=0)
    n_inliers: int = Field(..., ge=0)
    position_std_m: tuple[float, float, float] | None = None
    states: list[BallStateFrame] = Field(default_factory=list)
    net_crossing: NetCrossing3D | None = None
    landing: LandingPoint3D | None = None


# ---------------------------------------------------------------------------
# Phase 2: person tracking and contact detection contracts
# ---------------------------------------------------------------------------


class TrackedPerson(BaseModel):
    """BoT-SORT tracked person with 3D floor projection (side from court Y, never image coords)."""

    track_id: int
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float = Field(..., ge=0.0, le=1.0)
    court_xy_m: tuple[float, float] | None = None
    court_side: Literal["side_a", "side_b"] | None = None
    is_on_court: bool = False
    role: Literal["player", "referee", "bench", "unknown"] = "unknown"
    jersey_number: int | None = None
    jersey_conf: float = Field(default=0.0, ge=0.0, le=1.0)
    torso_lab: tuple[float, float, float] | None = None


class ContactEvent(BaseModel):
    """Ball-player contact candidate with a 3D anchor for the following ballistic segment."""

    frame_idx: int = Field(..., ge=0)
    timestamp_s: float = Field(..., ge=0.0)
    ball_px: tuple[float, float]
    player_track_id: int | None = None
    court_side: Literal["side_a", "side_b"] | None = None
    anchor_xyz_m: tuple[float, float, float] | None = None
    body_part: Literal["wrist", "elbow", "head", "unknown"] = "unknown"
    confidence: float = Field(..., ge=0.0, le=1.0)
    accel_px_s2: float = Field(..., ge=0.0)
    kind: Literal["touch", "block"] = "touch"


# ---------------------------------------------------------------------------
# Phase 3: delayed-commit FSM, rotation tracking, and exporter contracts
# ---------------------------------------------------------------------------

SkillCode = Literal["S", "R", "E", "A", "B", "D", "F"]


class SkillEvent(BaseModel):
    """DataVolley skill event emitted by the delayed-commit FSM (final once ``committed``)."""

    event_id: str
    frame_idx: int = Field(..., ge=0)
    timestamp_s: float = Field(..., ge=0.0)
    court_side: Literal["side_a", "side_b"]
    team_role: Literal["home", "away"] | None = None
    player_track_id: int | None = None
    jersey_number: int | None = None
    skill: SkillCode
    evaluation: Literal["#", "+", "!", "-", "/", "="]
    start_zone: int | None = None
    end_zone: int | None = None
    start_xyz_m: tuple[float, float, float] | None = None
    end_xyz_m: tuple[float, float, float] | None = None
    speed_kmh: float | None = None
    committed: bool = False
    relabeled_from: SkillCode | None = None
    note: str | None = None
    verified: bool = Field(default=False, description="True once a coach has reviewed or edited it.")


class RotationState(BaseModel):
    """Rotation (1-6) of both sides, serving side, and score at the start of a rally."""

    side_a_rot: int = Field(..., ge=1, le=6)
    side_b_rot: int = Field(..., ge=1, le=6)
    serving_side: Literal["side_a", "side_b"]
    rally_number: int
    score_a: int = 0
    score_b: int = 0
    set_number: int = Field(default=1, ge=1)
    home_side: Literal["side_a", "side_b"] = Field(
        default="side_a", description="Court side currently occupied by the home team."
    )


class RallyWindow(BaseModel):
    """Frame window and contact indices of one rally inside a multi-rally match video."""

    rally_id: int = Field(..., ge=1)
    start_frame: int = Field(..., ge=0)
    end_frame: int = Field(..., ge=0)
    contact_indices: list[int] = Field(default_factory=list)


class RallyTelemetry(BaseModel):
    """One rally: committed skill events, the 3D ball arcs, and the rotation at rally start."""

    rally_id: int
    source_video: str
    events: list[SkillEvent]
    segments: list[BallisticSegment3D]
    rotation: RotationState
    winner_side: Literal["side_a", "side_b"] | None = None


# ---------------------------------------------------------------------------
# Phase 4: API / HITL review contracts
# ---------------------------------------------------------------------------


class PlayerPosition(BaseModel):
    """One tracked player's floor position at a frame (3D court coordinates, meters)."""

    track_id: int
    x_m: float
    y_m: float
    court_side: Literal["side_a", "side_b"]
    jersey_number: int | None = None
    is_on_court: bool = True
    role: Literal["player", "referee", "bench", "unknown"] = "unknown"


class PlayerFrame(BaseModel):
    """All on-court player positions at one frame, for the tactical minimap."""

    frame_idx: int = Field(..., ge=0)
    timestamp_s: float = Field(..., ge=0.0)
    players: list[PlayerPosition] = Field(default_factory=list)
