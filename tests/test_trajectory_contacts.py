"""Unit tests for clip-agnostic 3D serve detection, flyover suppression, and dead-time filtering."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from backend.brain.delayed_commit_fsm import DelayedCommitFSM, FSMConfig
from backend.brain.match_segmenter import segment_rallies
from backend.brain.trajectory_contacts import TrajectoryContactDetector
from backend.perception.court_calibrator import calibrate, court_to_image, load_court_profile
from backend.schemas.rules_config import RuleSetName, get_rule_profile
from backend.schemas.telemetry import (
    BallObservation2D,
    BoundingBox,
    CameraCalibration,
    ContactEvent,
    Keypoint2D,
    PlayerPose,
    TrackedPerson,
)

COURT_CONFIG = Path(__file__).resolve().parents[1] / "config/court_endline.json"


def _calib_and_rules():
    rules = get_rule_profile(RuleSetName.NCAA_WOMEN)
    calib = calibrate(load_court_profile(COURT_CONFIG), rules, image_size=(1920, 1080))
    return calib, rules


def _project_arc(
    calib: CameraCalibration,
    p0: tuple[float, float, float],
    v0: tuple[float, float, float],
    start_frame: int,
    n_frames: int,
    fps: float = 30.0,
    g: float = 9.81,
) -> list[BallObservation2D]:
    pts_3d = []
    for k in range(n_frames):
        t = k / fps
        pts_3d.append(
            [p0[0] + v0[0] * t, p0[1] + v0[1] * t, p0[2] + v0[2] * t - 0.5 * g * t * t]
        )
    uvs = court_to_image(calib, np.asarray(pts_3d, dtype=np.float64))
    return [
        BallObservation2D(
            frame_idx=start_frame + k,
            timestamp_s=(start_frame + k) / fps,
            pixel_xy=(float(uvs[k, 0]), float(uvs[k, 1])),
            confidence=0.95,
            source="vballnet",
        )
        for k in range(n_frames)
    ]


def _make_person_and_pose(
    track_id: int,
    side: str,
    court_xy: tuple[float, float],
    ball_px: tuple[float, float],
    height_px: float = 120.0,
) -> tuple[TrackedPerson, PlayerPose]:
    bx, by = ball_px
    x1, y1, x2, y2 = bx - 25.0, by + 10.0, bx + 25.0, by + 10.0 + height_px
    person = TrackedPerson(
        track_id=track_id,
        bbox_xyxy=(x1, y1, x2, y2),
        confidence=0.95,
        court_xy_m=court_xy,
        court_side=side,  # type: ignore[arg-type]
        is_on_court=True,
        role="player",
    )
    kpts = [Keypoint2D(x=bx, y=y1 + 0.3 * height_px, confidence=0.9) for _ in range(17)]
    # Place wrists (9, 10) right at the ball
    kpts[9] = Keypoint2D(x=bx, y=by, confidence=0.95)
    kpts[10] = Keypoint2D(x=bx, y=by, confidence=0.95)
    pose = PlayerPose(
        track_id=track_id,
        bbox=BoundingBox(
            x1=x1, y1=y1, x2=x2, y2=y2, confidence=0.95, class_id=0, class_name="person"
        ),
        keypoints=kpts,
    )
    return person, pose


def test_depth_axis_serve_recovered_and_toss_suppressed() -> None:
    calib, rules = _calib_and_rules()
    fps = 30.0
    # Toss (f=15..40): stays on side_a at y=2.0 m
    toss_obs = _project_arc(calib, (4.5, 2.0, 1.5), (0.0, 0.2, 4.1), 15, 26, fps=fps)
    # Serve (f=40..75): crosses net from y=2.0 m to y=14.0 m at ~12 m/s
    serve_obs = _project_arc(calib, (4.5, 2.0, 2.2), (0.0, 11.0, 4.5), 40, 36, fps=fps)
    real = toss_obs[:-1] + serve_obs

    calibs = {o.frame_idx: calib for o in real}
    persons: dict[int, list[TrackedPerson]] = {}
    poses: dict[int, list[PlayerPose]] = {}
    for o in real:
        if 38 <= o.frame_idx <= 42:
            p, po = _make_person_and_pose(7, "side_a", (4.5, 2.0), o.pixel_xy)
            persons[o.frame_idx] = [p]
            poses[o.frame_idx] = [po]

    # Existing events: toss at f=15 and reception at f=75 (depth-axis serve at f=40 missing)
    toss_ev = ContactEvent(
        frame_idx=15,
        timestamp_s=15 / fps,
        ball_px=toss_obs[0].pixel_xy,
        player_track_id=7,
        court_side="side_a",
        anchor_xyz_m=(4.5, 2.0, 1.5),
        body_part="wrist",
        confidence=0.8,
        accel_px_s2=100.0,
    )
    recv_ev = ContactEvent(
        frame_idx=75,
        timestamp_s=75 / fps,
        ball_px=serve_obs[-1].pixel_xy,
        player_track_id=2,
        court_side="side_b",
        anchor_xyz_m=(4.5, 14.0, 1.0),
        body_part="wrist",
        confidence=0.8,
        accel_px_s2=100.0,
    )

    det = TrajectoryContactDetector()
    serves = det._detect_depth_axis_serves(
        {1: real}, [toss_ev, recv_ev], persons, poses, lambda _f: 85.0, fps, calibs, rules
    )
    assert len(serves) == 1
    assert 38 <= serves[0].frame_idx <= 42
    assert serves[0].court_side == "side_a"

    merged = sorted([toss_ev, serves[0], recv_ev], key=lambda e: e.frame_idx)
    filtered = det._suppress_serve_tosses(merged, {1: real}, calibs, rules)
    assert [e.frame_idx for e in filtered] == [serves[0].frame_idx, 75]


def test_unbroken_arc_suppresses_flyover_contact() -> None:
    calib, rules = _calib_and_rules()
    fps = 30.0
    obs = _project_arc(calib, (4.5, 2.0, 2.2), (0.0, 11.0, 4.5), 40, 36, fps=fps)
    calibs = {o.frame_idx: calib for o in obs}

    c_start = ContactEvent(
        frame_idx=40,
        timestamp_s=40 / fps,
        ball_px=obs[0].pixel_xy,
        player_track_id=7,
        court_side="side_a",
        anchor_xyz_m=(4.5, 2.0, 2.2),
        body_part="wrist",
        confidence=0.8,
        accel_px_s2=100.0,
    )
    c_flyover = ContactEvent(
        frame_idx=58,
        timestamp_s=58 / fps,
        ball_px=obs[18].pixel_xy,
        player_track_id=9,
        court_side="side_a",
        anchor_xyz_m=(4.5, 7.5, 1.7),
        body_part="head",
        confidence=0.6,
        accel_px_s2=100.0,
    )
    c_end = ContactEvent(
        frame_idx=75,
        timestamp_s=75 / fps,
        ball_px=obs[-1].pixel_xy,
        player_track_id=2,
        court_side="side_b",
        anchor_xyz_m=(4.5, 14.0, 1.0),
        body_part="wrist",
        confidence=0.8,
        accel_px_s2=100.0,
    )

    det = TrajectoryContactDetector()
    out = det._suppress_unbroken_arcs([c_start, c_flyover, c_end], {1: obs}, calibs, rules)
    assert [e.frame_idx for e in out] == [40, 75]


def test_segment_rallies_drops_dead_time_and_keeps_valid_ace() -> None:
    calib, rules = _calib_and_rules()
    fps = 30.0
    # Rally 1: multi-contact (f=40, 80)
    r1_obs = _project_arc(calib, (4.5, 2.0, 2.2), (0.0, 11.0, 4.5), 40, 41, fps=fps)
    # Dead-time single contact at f=300: short slow bounce on side_a (never crosses net)
    dead_obs = _project_arc(calib, (4.5, 2.0, 1.2), (0.2, 0.5, 2.0), 300, 15, fps=fps)
    # Valid 1-contact service ace at f=600: crosses net at serve speed
    ace_obs = _project_arc(calib, (4.5, 1.5, 2.4), (0.0, 12.0, 4.2), 600, 35, fps=fps)

    def _ce(f: int, side: str, anchor: tuple[float, float, float]) -> ContactEvent:
        return ContactEvent(
            frame_idx=f,
            timestamp_s=f / fps,
            ball_px=(960.0, 400.0),
            player_track_id=1,
            court_side=side,  # type: ignore[arg-type]
            anchor_xyz_m=anchor,
            body_part="wrist",
            confidence=0.9,
            accel_px_s2=100.0,
        )

    contacts = [
        _ce(40, "side_a", (4.5, 2.0, 2.2)),
        _ce(80, "side_b", (4.5, 14.0, 1.0)),
        _ce(300, "side_a", (4.5, 2.0, 1.2)),
        _ce(600, "side_a", (4.5, 1.5, 2.4)),
    ]
    windows = segment_rallies(
        contacts, r1_obs + dead_obs + ace_obs, FSMConfig(), 700, calib=calib, rules=rules
    )
    assert len(windows) == 2
    assert windows[0].contact_indices == [0, 1]
    assert windows[1].contact_indices == [3]


def test_fsm_classifies_backcourt_jumping_serve() -> None:
    fsm = DelayedCommitFSM(RuleSetName.NCAA_WOMEN)
    c_serve = ContactEvent(
        frame_idx=40,
        timestamp_s=40 / 30.0,
        ball_px=(1080.0, 240.0),
        player_track_id=7,
        court_side="side_a",
        anchor_xyz_m=(2.3, 4.15, 2.2),  # ground-projected jumping server in backcourt
        body_part="wrist",
        confidence=0.8,
        accel_px_s2=100.0,
    )
    c_recv = ContactEvent(
        frame_idx=83,
        timestamp_s=83 / 30.0,
        ball_px=(1040.0, 465.0),
        player_track_id=2,
        court_side="side_b",
        anchor_xyz_m=(2.0, 10.3, 1.0),
        body_part="wrist",
        confidence=0.8,
        accel_px_s2=100.0,
    )
    events = fsm.process_rally([c_serve, c_recv], [])
    assert [e.skill for e in events] == ["S", "R"]
