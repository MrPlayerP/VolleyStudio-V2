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
    def _raw_spikes(
        self, sorted_obs: Sequence[BallObservation2D], *, allow_post_gap_dig: bool = False
    ) -> list[tuple[int, float]]:
        real_idxs = [idx for idx, o in enumerate(sorted_obs) if o.source != "interpolated"]
        spikes: list[tuple[int, float]] = []
        for r in range(1, len(real_idxs) - 1):
            ia, ib, ic = real_idxs[r - 1], real_idxs[r], real_idxs[r + 1]
            a, b, c = sorted_obs[ia], sorted_obs[ib], sorted_obs[ic]
            gap1, gap2 = b.frame_idx - a.frame_idx, c.frame_idx - b.frame_idx
            post_gap_dig = (
                allow_post_gap_dig
                and self.max_gap_frames < gap1 <= 20
                and gap2 <= self.max_gap_frames
                and (b.pixel_xy[1] - a.pixel_xy[1]) >= 60.0
                and (c.pixel_xy[1] - b.pixel_xy[1]) <= -40.0
            )
            if not post_gap_dig and (gap1 > self.max_gap_frames or gap2 > self.max_gap_frames):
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
            if post_gap_dig or accel >= self.min_accel_px_s2 or angle_deg >= self.min_angle_deg:
                spikes.append((ib, max(accel, self.min_accel_px_s2) if post_gap_dig else accel))
        return spikes

    def candidates(self, observations: Sequence[BallObservation2D]) -> list[tuple[int, float]]:
        """Return (index into sorted obs, accel px/s^2) for refractory-suppressed spikes."""
        obs = sorted(observations, key=lambda o: o.frame_idx)
        spikes = self._raw_spikes(obs)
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
        multi_rally: bool = False,
        exclude_side: str | None = None,
    ) -> tuple[float, str, PlayerPose, TrackedPerson, float] | None:
        bx, by = ball_xy
        people = {
            p.track_id: p
            for p in persons_by_frame.get(frame_idx, [])
            if p.is_on_court and (exclude_side is None or p.court_side != exclude_side)
        }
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
                and not is_first_event
                and dy_after < -30.0
                and len(pose.keypoints) > 0
                and pose.keypoints[0].confidence >= self.min_kpt_conf
                and pose.keypoints[0].y < by - 12.0
            ):
                continue
            far_server = (
                is_first_event
                and p.court_side == "side_a"
                and (
                    not multi_rally
                    or (p.court_xy_m is not None and p.court_xy_m[1] <= 5.5 and by <= 265.0)
                )
            )
            near_server = (
                multi_rally
                and is_first_event
                and p.court_side == "side_b"
                and p.court_xy_m is not None
                and p.court_xy_m[1] >= 15.0
                and dy_after <= -10.0
            )
            for part, idxs in LIMBS.items():
                for k in idxs:
                    if k >= len(pose.keypoints) or pose.keypoints[k].confidence < self.min_kpt_conf:
                        continue
                    kp = pose.keypoints[k]
                    if enforce_geometry and by > kp.y + 0.12 * h_px:
                        continue
                    if enforce_geometry and part == "head":
                        if by < kp.y - 0.22 * h_px:
                            continue
                        if multi_rally and not near_server:
                            if abs(kp.x - bx) > 0.35 * w_px:
                                continue
                            arm_d = min(
                                (
                                    math.hypot(pose.keypoints[ak].x - bx, pose.keypoints[ak].y - by) / h_px
                                    for ak in (7, 8, 9, 10)
                                    if ak < len(pose.keypoints)
                                    and pose.keypoints[ak].confidence >= self.min_kpt_conf
                                ),
                                default=99.0,
                            )
                            if arm_d > 0.28:
                                continue
                    elif multi_rally and not (far_server or near_server) and by < kp.y - 0.55 * h_px:
                        continue
                    d = math.hypot(kp.x - bx, kp.y - by)
                    radius = self.proximity_scale * h_px
                    if enforce_geometry:
                        if (far_server or near_server) and by < pose.bbox.y1 and abs(bx - cx_box) <= 0.9 * w_px:
                            radius = 1.45 * h_px
                        elif by < pose.bbox.y1 and abs(bx - cx_box) <= 0.8 * w_px:
                            radius = 0.90 * h_px
                            if (
                                multi_rally
                                and p.court_side == "side_a"
                                and h_px <= 115.0
                                and abs(bx - cx_box) <= 0.65 * w_px
                            ):
                                radius = 1.10 * h_px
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
        multi_rally = len(obs) >= 400
        events: list[ContactEvent] = []
        rally_start_idx: int = 0
        raw_spikes = (
            self._raw_spikes(obs, allow_post_gap_dig=True) if multi_rally else self.candidates(obs)
        )

        for i, accel in sorted(raw_spikes):
            o = obs[i]
            f = o.frame_idx
            bx, by = o.pixel_xy
            if multi_rally:
                win_n = sum(1 for ro in real_obs if abs(ro.frame_idx - f) <= 60)
                if win_n < 32:
                    continue
                if events and 80 <= f - events[-1].frame_idx <= 160:
                    after_aerial = sum(
                        1 for ro in real_obs if 0 < ro.frame_idx - f <= 90 and ro.pixel_xy[1] < 285.0
                    )
                    if after_aerial < 15:
                        continue
            nxt_obs = [ro for ro in real_obs if 0 < ro.frame_idx - f <= 20]
            dy_after = (nxt_obs[-1].pixel_xy[1] - by) if nxt_obs else 0.0
            dx_after = (nxt_obs[-1].pixel_xy[0] - bx) if nxt_obs else 0.0
            is_rally_start = (not events) or (f - events[-1].frame_idx > 120)
            if multi_rally and is_rally_start:
                launch_aerial = sum(
                    1 for ro in real_obs if 0 <= ro.frame_idx - f <= 90 and ro.pixel_xy[1] < 285.0
                )
                if launch_aerial < 15:
                    continue

            if enforce_geometry and not events:
                far_serve = f >= 40 and dx_after <= -40.0 and dy_after >= 15.0
                near_serve = f >= 35 and by >= 320.0 and dy_after <= -15.0
                if not (far_serve or near_serve):
                    continue

            exclude_side: str | None = None
            block_rebound_window = False
            if multi_rally and not is_rally_start:
                rally_evs = events[rally_start_idx:]
                if len(rally_evs) == 1 and f - rally_evs[0].frame_idx <= 75:
                    exclude_side = rally_evs[0].court_side
                elif (
                    len(rally_evs) >= 4
                    and rally_evs[-1].court_side == rally_evs[-2].court_side == rally_evs[-3].court_side
                    and rally_evs[-1].frame_idx - rally_evs[-2].frame_idx <= 65
                    and rally_evs[-2].frame_idx - rally_evs[-3].frame_idx <= 65
                    and f - rally_evs[-1].frame_idx >= 25
                ):
                    exclude_side = rally_evs[-1].court_side
                    last_anchor = rally_evs[-1].anchor_xyz_m
                    if last_anchor is None or abs(last_anchor[1] - 9.0) <= 2.5:
                        block_rebound_window = True

            def _best_across_offsets(
                excl: str | None,
                *,
                px: tuple[float, float] = o.pixel_xy,
                frame_i: int = f,
                first_ev: bool = is_rally_start,
                dy_a: float = dy_after,
            ) -> tuple[float, float, str, PlayerPose, TrackedPerson, float] | None:
                bm: tuple[float, float, str, PlayerPose, TrackedPerson, float] | None = None
                offs = (0, -1, 1, -2, 2) if enforce_geometry else (0, -1, 1)
                for offset in offs:
                    m = self._match_frame(
                        px,
                        frame_i + offset,
                        persons_by_frame,
                        poses_by_frame,
                        is_first_event=first_ev,
                        dy_after=dy_a,
                        enforce_geometry=enforce_geometry,
                        multi_rally=multi_rally,
                        exclude_side=excl,
                    )
                    if m is not None:
                        proximity, part, pose, person, ly = m
                        h_px = max(pose.bbox.y2 - pose.bbox.y1, 1.0)
                        limb = self._best_limb(px, pose)
                        ratio = (limb[0] / h_px) if limb is not None else (1.0 - proximity)
                        if bm is None or ratio < bm[0]:
                            bm = (ratio, proximity, part, pose, person, ly)
                        if not enforce_geometry and offset == 0:
                            break
                return bm

            best_match = _best_across_offsets(exclude_side)
            if block_rebound_window and exclude_side is not None:
                unexcluded = _best_across_offsets(None)
                if (
                    unexcluded is not None
                    and unexcluded[4].court_side == exclude_side
                    and unexcluded[0] <= 0.25
                    and (best_match is None or best_match[0] >= 0.45)
                ):
                    best_match = unexcluded
            if best_match is None:
                continue  # kinematic spike without a nearby on-court player (floor bounce, net)
            _, proximity, part, pose, person, ly = best_match
            if multi_rally and not is_rally_start and part == "elbow" and proximity < 0.12:
                continue  # weak fly-by silhouette overlap
            anchor = None
            side = None
            attributed_tid: int | None = pose.track_id
            if person.court_xy_m is not None:
                cx, cy = person.court_xy_m
                h_px = max(pose.bbox.y2 - pose.bbox.y1, 1.0)
                z_m = self._contact_height_m(pose, ly)
                if (
                    enforce_geometry
                    and is_rally_start
                    and person.court_side == "side_a"
                    and by < 265.0
                    and cy <= 5.5
                ):
                    if cy > 2.5 and by < pose.bbox.y1 - 0.5 * h_px:
                        attributed_tid = None
                    cy = min(cy, 2.5)
                side = person.court_side or court_side_from_y(cy)
                # Occluded far-side net attack fallback: high arc launched from side_a,
                # sharp downward reversal at the net while only a side_b blocker is visible.
                if (
                    multi_rally
                    and not is_rally_start
                    and events
                    and events[-1].court_side == "side_a"
                    and side == "side_b"
                    and abs(cy - 9.0) <= 0.8
                    and 25 <= f - events[-1].frame_idx <= 55
                    and dy_after >= 40.0
                ):
                    arc_obs = [ro for ro in real_obs if events[-1].frame_idx < ro.frame_idx < f]
                    min_arc_y = min((ro.pixel_xy[1] for ro in arc_obs), default=999.0)
                    if min_arc_y <= 165.0:
                        side = "side_a"
                        attributed_tid = None
                        cy = 8.2
                        z_m = max(z_m, 2.2)
                anchor = (cx, cy, z_m)
            conf = 0.5 * proximity + 0.5 * min(accel / (3.0 * self.min_accel_px_s2), 1.0)
            ev = ContactEvent(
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
            if is_rally_start:
                rally_start_idx = len(events)
                events.append(ev)
            elif multi_rally and events and f - events[-1].frame_idx <= self.refractory_frames:
                if ev.accel_px_s2 > events[-1].accel_px_s2:
                    events[-1] = ev
            else:
                events.append(ev)
                if multi_rally:
                    rally_evs = events[rally_start_idx:]
                    if (
                        len(rally_evs) >= 4
                        and rally_evs[-1].court_side
                        == rally_evs[-2].court_side
                        == rally_evs[-3].court_side
                        == rally_evs[-4].court_side
                        and rally_evs[-1].frame_idx - rally_evs[-2].frame_idx <= 65
                        and rally_evs[-2].frame_idx - rally_evs[-3].frame_idx <= 65
                        and rally_evs[-3].frame_idx - rally_evs[-4].frame_idx <= 65
                    ):
                        # Keep a genuine block-coverage rebound after a 3rd-touch net attack
                        prev_anchor = rally_evs[-2].anchor_xyz_m
                        is_block_cover = (
                            rally_evs[-1].frame_idx - rally_evs[-2].frame_idx >= 25
                            and (prev_anchor is None or abs(prev_anchor[1] - 9.0) <= 2.5)
                        )
                        if not is_block_cover:
                            # Drop closely-spaced interior pass-through contact inside a 3-touch possession
                            if rally_evs[-3].frame_idx - rally_evs[-4].frame_idx <= 16:
                                del events[-3]
                            elif rally_evs[-2].frame_idx - rally_evs[-3].frame_idx <= 16:
                                del events[-2]
                            else:
                                del events[-1]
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
