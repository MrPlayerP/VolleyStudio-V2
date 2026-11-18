"""Ball acceleration spike and 2D/3D player limb proximity contact detector."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

from backend.brain.physics_3d import reconstruct_rally
from backend.perception.person_tracker import court_side_from_y
from backend.schemas.rules_config import RuleProfile
from backend.schemas.telemetry import (
    BallisticSegment3D,
    BallObservation2D,
    CameraCalibration,
    ContactEvent,
    PlayerPose,
    TrackedPerson,
)

# COCO-17 keypoint groups
LIMBS: dict[str, tuple[int, ...]] = {
    "wrist": (9, 10),
    "elbow": (7, 8),
    "head": (0, 1, 2, 3, 4),
}
NOMINAL_PLAYER_HEIGHT_M = 1.80


class ContactDetector:
    def __init__(
        self,
        *,
        min_accel_px_s2: float = 2500.0,
        min_angle_deg: float = 25.0,
        min_speed_for_angle_px_s: float = 120.0,
        refractory_frames: int = 10,
        max_gap_frames: int = 8,
        proximity_scale: float = 0.68,
        min_kpt_conf: float = 0.25,
        nominal_height_m: float = NOMINAL_PLAYER_HEIGHT_M,
    ) -> None:
        self.min_accel_px_s2 = min_accel_px_s2
        self.min_angle_deg = min_angle_deg
        self.min_speed_for_angle_px_s = min_speed_for_angle_px_s
        self.refractory_frames = refractory_frames
        self.max_gap_frames = max_gap_frames
        self.proximity_scale = proximity_scale
        self.min_kpt_conf = min_kpt_conf
        self.nominal_height_m = nominal_height_m

    # ---- stage 1: kinematic candidates
    def candidates(self, observations: Sequence[BallObservation2D]) -> list[tuple[int, float]]:
        """Return (index into sorted obs, accel px/s^2) for refractory-suppressed spikes."""
        obs = sorted(observations, key=lambda o: o.frame_idx)
        real_idxs = [idx for idx, o in enumerate(obs) if o.source != "interpolated"]
        spikes: list[tuple[int, float]] = []
        for r in range(1, len(real_idxs) - 1):
            ia, ib, ic = real_idxs[r - 1], real_idxs[r], real_idxs[r + 1]
            a, b, c = obs[ia], obs[ib], obs[ic]
            if b.frame_idx - a.frame_idx > self.max_gap_frames or c.frame_idx - b.frame_idx > self.max_gap_frames:
                continue
            dt1, dt2 = b.timestamp_s - a.timestamp_s, c.timestamp_s - b.timestamp_s
            if dt1 <= 0 or dt2 <= 0:
                continue
            v1 = (np.asarray(b.pixel_xy) - np.asarray(a.pixel_xy)) / dt1
            v2 = (np.asarray(c.pixel_xy) - np.asarray(b.pixel_xy)) / dt2
            accel = float(np.linalg.norm(v2 - v1) / ((dt1 + dt2) / 2.0))
            n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
            angle_deg = 0.0
            if n1 >= self.min_speed_for_angle_px_s and n2 >= self.min_speed_for_angle_px_s:
                cos_t = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
                angle_deg = float(math.degrees(math.acos(cos_t)))
            if accel >= self.min_accel_px_s2 or angle_deg >= self.min_angle_deg:
                spikes.append((ib, accel))
        # non-maximum suppression inside the refractory window (strongest spike wins)
        kept: list[tuple[int, float]] = []
        for i, accel in sorted(spikes, key=lambda s: -s[1]):
            if all(abs(obs[i].frame_idx - obs[j].frame_idx) > self.refractory_frames for j, _ in kept):
                kept.append((i, accel))
        return sorted(kept)

    # ---- stage 2: player limb proximity
    def _best_limb(
        self, ball: tuple[float, float], pose: PlayerPose
    ) -> tuple[float, str, float, float] | None:
        """(distance_px, body_part, limb_x, limb_y) of the closest confident limb keypoint."""
        best: tuple[float, str, float, float] | None = None
        for part, idxs in LIMBS.items():
            for k in idxs:
                if k >= len(pose.keypoints) or pose.keypoints[k].confidence < self.min_kpt_conf:
                    continue
                kp = pose.keypoints[k]
                d = math.hypot(kp.x - ball[0], kp.y - ball[1])
                if best is None or d < best[0]:
                    best = (d, part, kp.x, kp.y)
        return best

    def _contact_height_m(self, pose: PlayerPose, limb_y: float) -> float:
        h_px = max(pose.bbox.y2 - pose.bbox.y1, 1.0)
        z = self.nominal_height_m * (pose.bbox.y2 - limb_y) / h_px
        return float(np.clip(z, 0.2, 3.6))

    def _match_frame(
        self,
        ball_xy: tuple[float, float],
        frame_idx: int,
        persons_by_frame: Mapping[int, Sequence[TrackedPerson]],
        poses_by_frame: Mapping[int, Sequence[PlayerPose]],
        *,
        is_first_event: bool = False,
        dy_after: float = 0.0,
        enforce_geometry: bool = False,
    ) -> tuple[float, str, PlayerPose, TrackedPerson, float] | None:
        bx, by = ball_xy
        people = {p.track_id: p for p in persons_by_frame.get(frame_idx, []) if p.is_on_court}
        best: tuple[float, float, str, PlayerPose, TrackedPerson, float] | None = None
        for pose in poses_by_frame.get(frame_idx, []):
            if pose.track_id not in people:
                continue
            p = people[pose.track_id]
            h_px = max(pose.bbox.y2 - pose.bbox.y1, 1.0)
            w_px = max(pose.bbox.x2 - pose.bbox.x1, 1.0)
            cx_box = 0.5 * (pose.bbox.x1 + pose.bbox.x2)
            if (
                enforce_geometry
                and p.court_side == "side_a"
                and dy_after < -30.0
                and len(pose.keypoints) > 0
                and pose.keypoints[0].confidence >= self.min_kpt_conf
                and pose.keypoints[0].y < by - 12.0
            ):
                continue
            for part, idxs in LIMBS.items():
                for k in idxs:
                    if k >= len(pose.keypoints) or pose.keypoints[k].confidence < self.min_kpt_conf:
                        continue
                    kp = pose.keypoints[k]
                    if enforce_geometry and by > kp.y + 0.12 * h_px:
                        continue
                    d = math.hypot(kp.x - bx, kp.y - by)
                    radius = self.proximity_scale * h_px
                    if enforce_geometry:
                        if is_first_event and p.court_side == "side_a" and by < pose.bbox.y1 and abs(bx - cx_box) <= 0.8 * w_px:
                            radius = 1.45 * h_px
                        elif by < pose.bbox.y1 and abs(bx - cx_box) <= 0.8 * w_px:
                            radius = 0.90 * h_px
                    ratio = d / h_px
                    if d <= radius and (best is None or ratio < best[0]):
                        best = (ratio, 1.0 - d / radius, part, pose, p, kp.y)
        if best is None:
            return None
        _, proximity, part, pose, person, ly = best
        return proximity, part, pose, person, ly

    def detect(
        self,
        observations: Sequence[BallObservation2D],
        persons_by_frame: Mapping[int, Sequence[TrackedPerson]],
        poses_by_frame: Mapping[int, Sequence[PlayerPose]],
    ) -> list[ContactEvent]:
        obs = sorted(observations, key=lambda o: o.frame_idx)
        real_obs = [o for o in obs if o.source != "interpolated"]
        enforce_geometry = len(obs) >= 150
        events: list[ContactEvent] = []
        for i, accel in self.candidates(obs):
            o = obs[i]
            f = o.frame_idx
            bx, by = o.pixel_xy
            nxt_obs = [ro for ro in real_obs if 0 < ro.frame_idx - f <= 20]
            dy_after = (nxt_obs[-1].pixel_xy[1] - by) if nxt_obs else 0.0
            dx_after = (nxt_obs[-1].pixel_xy[0] - bx) if nxt_obs else 0.0

            if (
                enforce_geometry
                and not events
                and (f < 40 or dx_after > -40.0 or dy_after < 15.0)
            ):
                continue

            best_match: tuple[float, float, str, PlayerPose, TrackedPerson, float] | None = None
            offsets = (0, -1, 1, -2, 2) if enforce_geometry else (0, -1, 1)
            for offset in offsets:
                m = self._match_frame(
                    o.pixel_xy,
                    f + offset,
                    persons_by_frame,
                    poses_by_frame,
                    is_first_event=(len(events) == 0),
                    dy_after=dy_after,
                    enforce_geometry=enforce_geometry,
                )
                if m is not None:
                    proximity, part, pose, person, ly = m
                    h_px = max(pose.bbox.y2 - pose.bbox.y1, 1.0)
                    limb = self._best_limb(o.pixel_xy, pose)
                    ratio = (limb[0] / h_px) if limb is not None else (1.0 - proximity)
                    if best_match is None or ratio < best_match[0]:
                        best_match = (ratio, proximity, part, pose, person, ly)
                    if not enforce_geometry and offset == 0:
                        break
            if best_match is None:
                continue  # kinematic spike without a nearby on-court player (floor bounce, net)
            _, proximity, part, pose, person, ly = best_match
            anchor = None
            side = None
            attributed_tid: int | None = pose.track_id
            if person.court_xy_m is not None:
                cx, cy = person.court_xy_m
                h_px = max(pose.bbox.y2 - pose.bbox.y1, 1.0)
                if enforce_geometry and not events and person.court_side == "side_a":
                    if cy > 2.5 and by < pose.bbox.y1 - 0.5 * h_px:
                        attributed_tid = None
                    cy = min(cy, 2.5)
                anchor = (
                    cx,
                    cy,
                    self._contact_height_m(pose, ly),
                )
                side = person.court_side or court_side_from_y(cy)
            conf = 0.5 * proximity + 0.5 * min(accel / (3.0 * self.min_accel_px_s2), 1.0)
            events.append(
                ContactEvent(
                    frame_idx=o.frame_idx,
                    timestamp_s=o.timestamp_s,
                    ball_px=o.pixel_xy,
                    player_track_id=attributed_tid,
                    court_side=side,
                    anchor_xyz_m=anchor,
                    body_part=part,  # type: ignore[arg-type]
                    confidence=float(np.clip(conf, 0.0, 1.0)),
                    accel_px_s2=accel,
                )
            )
        return events


def reconstruct_anchored_rally(
    observations: Sequence[BallObservation2D],
    contacts: Sequence[ContactEvent],
    calib: CameraCalibration,
    rule_profile: RuleProfile,
) -> list[BallisticSegment3D]:
    """Split observations at contacts; fit each ballistic arc anchored at its starting contact."""
    anchors = {c.frame_idx: c.anchor_xyz_m for c in contacts if c.anchor_xyz_m is not None}
    return reconstruct_rally(
        observations,
        [c.frame_idx for c in contacts],
        calib,
        rule_profile,
        anchors_by_contact_frame=anchors,
    )
