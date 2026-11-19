"""Contact detection from trajectory breakpoints (no frame-index / clip-length / pixel-region rules).

``find_breakpoints`` (backend.brain.ballistic_tracker) yields the frames where the ball switched arc;
here each breakpoint is attributed to the on-court ``player`` whose limb (wrist / elbow / head) is
closest to the ball, measured in body heights so it is independent of resolution and camera angle.
Breakpoints with nobody in reach are dropped (floor bounce, net tape, false changepoint).

Two additional clip-agnostic 3D physics passes handle endline serves whose velocity change points
along the camera depth axis:
1. ``_detect_depth_axis_serves``: at the start of a ball chain (before the first breakpoint contact),
   checks whether a player in serve reach anchors an outgoing 3D gravity arc that crosses the net
   with serve speed and low reprojection error.
2. ``_suppress_serve_tosses``: when a player's serve toss and serve hit both register within ~1.5 s
   at the start of a chain (or after a dead-ball gap), drops the toss (non-net-crossing arc) and
   keeps the net-crossing serve hit.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
from pydantic import BaseModel, Field

from backend.brain.ballistic_tracker import (
    Breakpoint,
    PxPerM,
    TrajectoryConfig,
    find_breakpoints,
)
from backend.brain.physics_3d import fit_ballistic_segment
from backend.schemas.rules_config import RuleProfile
from backend.schemas.telemetry import (
    BallObservation2D,
    CameraCalibration,
    ContactEvent,
    PlayerPose,
    TrackedPerson,
)

LIMBS: dict[str, tuple[int, ...]] = {"wrist": (9, 10), "elbow": (7, 8), "head": (0, 1, 2, 3, 4)}
NOMINAL_PLAYER_HEIGHT_M = 1.80

_Candidate = tuple[float, str, PlayerPose, TrackedPerson, float, float]


class ContactConfig(BaseModel):
    reach_body_heights: float = Field(default=0.9, gt=0.0, description="Max ball-limb distance / bbox height.")
    overhead_reach_body_heights: float = Field(default=1.15, gt=0.0, description="Overhead jump/set reach above bbox top.")
    serve_reach_body_heights: float = Field(default=1.40, gt=0.0, description="Serve jump/toss reach verified by 3D net-crossing arc.")
    head_reach_body_heights: float = Field(default=0.35, gt=0.0, description="Tighter head reach (requires raised arm nearby).")
    head_arm_reach_body_heights: float = Field(default=0.45, gt=0.0, description="Max arm distance to accept a head match.")
    below_limb_body_heights: float = Field(default=0.12, ge=0.0, description="Ball may sit this far below the limb.")
    min_kpt_conf: float = Field(default=0.25, ge=0.0, le=1.0)
    frame_search: int = Field(default=2, ge=0, description="Search players in frames t* +- this.")
    refractory_frames: int = Field(default=8, ge=1)
    min_proximity_conf: float = Field(default=0.0, ge=0.0, le=1.0)
    n_candidates: int = Field(default=3, ge=1, description="Players scored by 3D arc consistency per breakpoint.")
    arc_max_frames: int = Field(default=90, ge=8, description="Max frames of incoming / outgoing arc fitted.")
    arc_min_obs: int = Field(default=12, ge=4, description="Shorter arcs fit any anchor: they do not discriminate.")
    arc_sigma_m: float = Field(default=0.07, gt=0.0, description="Expected arc reprojection noise (m).")
    arc_cap_sigma: float = Field(default=8.0, gt=0.0, description="Residuals are capped at this many sigma.")
    reach_sigma_m: float = Field(default=0.6, gt=0.0, description="Expected ball-limb distance (m) at a contact.")
    net_zone_m: float = Field(default=1.2, gt=0.0, description="Net-zone half-width for occluded-hitter check.")
    serve_arc_min_obs: int = Field(default=10, ge=4, description="Min outgoing obs for 3D depth-axis serve verification.")
    serve_arc_max_rms_px: float = Field(default=15.0, gt=0.0, description="Max 3D arc reprojection RMS (px) for depth-axis serve.")
    serve_min_flight_frames: int = Field(default=16, ge=4, description="Min flight duration (frames) from serve to reception.")
    serve_min_speed_mps: float = Field(default=6.5, gt=0.0, description="Min 3D launch speed (m/s) for a net-crossing serve.")
    serve_toss_max_gap_frames: int = Field(default=45, ge=1, description="Max gap (frames) between serve toss and serve hit.")
    serve_toss_max_dist_m: float = Field(default=2.5, gt=0.0, description="Max court distance (m) between toss and serve player.")


class TrajectoryContactDetector:
    def __init__(
        self,
        traj: TrajectoryConfig | None = None,
        cfg: ContactConfig | None = None,
    ) -> None:
        self.traj = traj or TrajectoryConfig()
        self.cfg = cfg or ContactConfig()

    # ---- attribution
    def _candidates(
        self,
        frames: Sequence[int],
        ball_at: Mapping[int, tuple[float, float]],
        persons_by_frame: Mapping[int, Sequence[TrackedPerson]],
        poses_by_frame: Mapping[int, Sequence[PlayerPose]],
        *,
        overhead_reach: float | None = None,
    ) -> list[_Candidate]:
        """Closest in-reach limb per player over ``frames``: [(ratio, part, pose, person, limb_y, max_r)]."""
        ov_max = self.cfg.overhead_reach_body_heights if overhead_reach is None else overhead_reach
        per_track: dict[int, _Candidate] = {}
        for f in frames:
            if f not in ball_at:
                continue
            bx, by = ball_at[f]
            people = {
                p.track_id: p
                for p in persons_by_frame.get(f, ())
                if p.is_on_court and getattr(p, "role", "player") == "player"
            }
            for pose in poses_by_frame.get(f, ()):
                person = people.get(pose.track_id)
                if person is None:
                    continue
                h_px = max(pose.bbox.y2 - pose.bbox.y1, 1.0)
                w_px = max(pose.bbox.x2 - pose.bbox.x1, 1.0)
                cx_box = 0.5 * (pose.bbox.x1 + pose.bbox.x2)
                overhead = by < pose.bbox.y1 and abs(bx - cx_box) <= 0.85 * w_px
                for part, idxs in LIMBS.items():
                    for k in idxs:
                        if k >= len(pose.keypoints) or pose.keypoints[k].confidence < self.cfg.min_kpt_conf:
                            continue
                        kp = pose.keypoints[k]
                        if by > kp.y + self.cfg.below_limb_body_heights * h_px:
                            continue
                        ratio = math.hypot(kp.x - bx, kp.y - by) / h_px
                        if part == "head":
                            if ratio > self.cfg.head_reach_body_heights:
                                continue
                            arm_r = min(
                                (
                                    math.hypot(pose.keypoints[ak].x - bx, pose.keypoints[ak].y - by) / h_px
                                    for ak in (7, 8, 9, 10)
                                    if ak < len(pose.keypoints)
                                    and pose.keypoints[ak].confidence >= self.cfg.min_kpt_conf
                                ),
                                default=99.0,
                            )
                            if arm_r > self.cfg.head_arm_reach_body_heights:
                                continue
                            max_r = self.cfg.head_reach_body_heights
                        else:
                            max_r = ov_max if overhead else self.cfg.reach_body_heights
                        cur = per_track.get(pose.track_id)
                        if ratio <= max_r and (cur is None or ratio < cur[0]):
                            per_track[pose.track_id] = (ratio, part, pose, person, kp.y, max_r)
        # Prefer striking limbs (wrist / elbow) over head fallback when both are in reach.
        return sorted(per_track.values(), key=lambda c: c[0] + (0.20 if c[1] == "head" else 0.0))

    @staticmethod
    def _contact_height_m(pose: PlayerPose, limb_y: float) -> float:
        h_px = max(pose.bbox.y2 - pose.bbox.y1, 1.0)
        return float(np.clip(NOMINAL_PLAYER_HEIGHT_M * (pose.bbox.y2 - limb_y) / h_px, 0.2, 3.6))

    def _arc_rms(
        self,
        obs: Sequence[BallObservation2D],
        anchor: tuple[float, float, float],
        calib: CameraCalibration,
        rules: RuleProfile,
        *,
        reverse: bool,
    ) -> float | None:
        """Reprojection RMS (px) of a gravity arc anchored at ``anchor`` (start of ``obs``, or its end if reversed)."""
        if len(obs) < self.cfg.arc_min_obs:
            return None
        seq = list(obs)
        if reverse:  # a parabola is time-symmetric: fit the incoming arc backwards from the contact
            t_end = seq[-1].timestamp_s
            seq = [o.model_copy(update={"timestamp_s": t_end - o.timestamp_s}) for o in reversed(seq)]
        try:
            return fit_ballistic_segment(seq, calib, rules, anchor_xyz_m=anchor).rms_reproj_px
        except (ValueError, np.linalg.LinAlgError):
            return None

    def _choose(
        self,
        cands: Sequence[_Candidate],
        inc: Sequence[BallObservation2D],
        out: Sequence[BallObservation2D],
        calib: CameraCalibration | None,
        rules: RuleProfile | None,
        scale: float,
    ) -> _Candidate | None:
        """Pick the player whose anchored incoming + outgoing gravity arcs reproject best (3D consistency)."""
        if not cands:
            return None
        if calib is None or rules is None or len(cands) == 1:
            return cands[0]
        sigma_px = self.cfg.arc_sigma_m * scale
        cap = self.cfg.arc_cap_sigma
        best: tuple[float, _Candidate] | None = None
        for cand in cands[: self.cfg.n_candidates]:
            ratio, _part, pose, person, limb_y, _max_r = cand
            z = [0.0, 0.0]  # an arc too short to discriminate contributes the same to every candidate
            if person.court_xy_m is not None:
                anchor = (person.court_xy_m[0], person.court_xy_m[1], self._contact_height_m(pose, limb_y))
                for k, (seq, rev) in enumerate(((inc, True), (out, False))):
                    r = self._arc_rms(seq, anchor, calib, rules, reverse=rev)
                    if r is not None:
                        z[k] = r / sigma_px
            # negative log-likelihood: arcs through the right player reproject at noise level;
            # prefer striking limbs (wrist / elbow) over the occluded-player head fallback.
            eff_ratio = ratio + (0.20 if _part == "head" else 0.0)
            cost = sum(min(v, cap) ** 2 for v in z) + (eff_ratio * NOMINAL_PLAYER_HEIGHT_M / self.cfg.reach_sigma_m) ** 2
            if best is None or cost < best[0]:
                best = (cost, cand)
        return best[1] if best else None

    def _cluster(self, bps: Sequence[Breakpoint]) -> list[list[Breakpoint]]:
        """Breakpoints closer than the refractory window are one physical contact (e.g. around a hidden hole)."""
        groups: list[list[Breakpoint]] = []
        for bp in sorted(bps, key=lambda b: b.frame):
            if groups and bp.frame - groups[-1][-1].frame <= self.cfg.refractory_frames:
                groups[-1].append(bp)
            else:
                groups.append([bp])
        return groups

    def _detect_depth_axis_serves(
        self,
        real_by_chain: Mapping[int, Sequence[BallObservation2D]],
        events: Sequence[ContactEvent],
        persons_by_frame: Mapping[int, Sequence[TrackedPerson]],
        poses_by_frame: Mapping[int, Sequence[PlayerPose]],
        px_per_m: PxPerM,
        fps: float,
        calibs: Mapping[int, CameraCalibration] | None,
        rules: RuleProfile | None,
    ) -> list[ContactEvent]:
        """Recover endline depth-axis serves whose 2D velocity kink was small or overhead-extended.

        Scans the opening of each ball chain before its first non-serve (receiving-side) contact:
        if an on-court player in serve reach anchors an outgoing 3D gravity arc that crosses the net
        with serve speed and low reprojection error, emit the lowest-RMS serve contact.
        """
        if calibs is None or rules is None:
            return []
        added: list[ContactEvent] = []
        existing_frames = [e.frame_idx for e in events]
        for real in real_by_chain.values():
            if len(real) < self.cfg.serve_arc_min_obs:
                continue
            f_start, f_end = real[0].frame_idx, real[-1].frame_idx
            chain_evs = [e for e in events if f_start <= e.frame_idx <= f_end]
            if not chain_evs:
                continue
            first_ev = chain_evs[0]
            opp_ev = next((e for e in chain_evs[1:] if e.court_side != first_ev.court_side), None)
            if first_ev.frame_idx - f_start < self.cfg.serve_min_flight_frames and opp_ev is not None:
                next_bound = opp_ev.frame_idx
            else:
                next_bound = first_ev.frame_idx
            search_hi = next_bound - self.cfg.serve_min_flight_frames
            if search_hi <= f_start:
                continue

            best_serve: tuple[float, ContactEvent] | None = None
            for o in real:
                f = o.frame_idx
                if f > search_hi:
                    break
                if any(abs(f - ef) <= self.cfg.refractory_frames for ef in existing_frames):
                    continue
                calib = calibs.get(f)
                if calib is None:
                    continue
                cands = self._candidates(
                    [f],
                    {f: o.pixel_xy},
                    persons_by_frame,
                    poses_by_frame,
                    overhead_reach=self.cfg.serve_reach_body_heights,
                )
                if not cands:
                    continue
                out = [x for x in real if f <= x.frame_idx <= min(next_bound, f + 50)]
                if len(out) < self.cfg.serve_arc_min_obs:
                    continue
                for ratio, part, pose, person, limb_y, max_r in cands[: self.cfg.n_candidates]:
                    if person.court_xy_m is None or person.court_side is None:
                        continue
                    # Server must be in the backcourt / serve zone (not standing at the net)
                    dist_endline = min(person.court_xy_m[1], 18.0 - person.court_xy_m[1])
                    if dist_endline > 6.0:
                        continue
                    anchor = (
                        person.court_xy_m[0],
                        person.court_xy_m[1],
                        self._contact_height_m(pose, limb_y),
                    )
                    try:
                        seg = fit_ballistic_segment(out, calib, rules, anchor_xyz_m=anchor)
                    except (ValueError, np.linalg.LinAlgError):
                        continue
                    if seg.net_crossing is None or seg.rms_reproj_px > self.cfg.serve_arc_max_rms_px:
                        continue
                    v0 = float(np.linalg.norm(seg.v0_mps))
                    if v0 < self.cfg.serve_min_speed_mps:
                        continue
                    # Confirm outgoing arc moves toward the net from the server's side
                    vy = seg.v0_mps[1]
                    if (person.court_side == "side_a" and vy <= 1.0) or (
                        person.court_side == "side_b" and vy >= -1.0
                    ):
                        continue
                    proximity = max(0.0, 1.0 - ratio / max_r)
                    ev = ContactEvent(
                        frame_idx=f,
                        timestamp_s=o.timestamp_s,
                        ball_px=o.pixel_xy,
                        player_track_id=pose.track_id,
                        court_side=person.court_side,
                        anchor_xyz_m=anchor,
                        body_part=part,  # type: ignore[arg-type]
                        confidence=float(np.clip(0.5 * proximity + 0.5 * min(v0 / 18.0, 1.0), 0.0, 1.0)),
                        accel_px_s2=float(v0 * px_per_m(f) * fps),
                    )
                    score = seg.rms_reproj_px + 3.0 * ratio
                    if best_serve is None or score < best_serve[0]:
                        best_serve = (score, ev)
            if best_serve is not None:
                added.append(best_serve[1])
                existing_frames.append(best_serve[1].frame_idx)
        return added

    def _suppress_serve_tosses(
        self,
        events: Sequence[ContactEvent],
        real_by_chain: Mapping[int, Sequence[BallObservation2D]],
        calibs: Mapping[int, CameraCalibration] | None,
        rules: RuleProfile | None,
    ) -> list[ContactEvent]:
        """Drop a serve toss when followed immediately by a net-crossing serve hit from the same side."""
        if len(events) < 2 or calibs is None or rules is None:
            return list(events)
        evs = list(events)
        drop: set[int] = set()
        for i in range(len(evs) - 1):
            # Only consider the opening contact of a rally (first event or after a dead-ball gap)
            if i > 0 and evs[i].frame_idx - evs[i - 1].frame_idx < 60:
                continue
            c0, c1 = evs[i], evs[i + 1]
            if c0.court_side != c1.court_side:
                continue
            if c1.frame_idx - c0.frame_idx > self.cfg.serve_toss_max_gap_frames:
                continue
            if c0.anchor_xyz_m is None or c1.anchor_xyz_m is None:
                continue
            same_player = c0.player_track_id == c1.player_track_id
            dist_m = math.hypot(
                c0.anchor_xyz_m[0] - c1.anchor_xyz_m[0],
                c0.anchor_xyz_m[1] - c1.anchor_xyz_m[1],
            )
            if not same_player and dist_m > self.cfg.serve_toss_max_dist_m:
                continue
            real = next(
                (r for r in real_by_chain.values() if r and r[0].frame_idx <= c1.frame_idx <= r[-1].frame_idx),
                [],
            )
            if not real:
                continue
            hi = evs[i + 2].frame_idx if i + 2 < len(evs) else c1.frame_idx + 50
            out_toss = [o for o in real if c0.frame_idx <= o.frame_idx <= c1.frame_idx]
            out_serve = [o for o in real if c1.frame_idx <= o.frame_idx <= min(hi, c1.frame_idx + 50)]
            if len(out_serve) < self.cfg.serve_arc_min_obs:
                continue
            calib1 = calibs.get(c1.frame_idx)
            if calib1 is None:
                continue
            try:
                seg_serve = fit_ballistic_segment(out_serve, calib1, rules, anchor_xyz_m=c1.anchor_xyz_m)
            except (ValueError, np.linalg.LinAlgError):
                continue
            if seg_serve.net_crossing is None or seg_serve.rms_reproj_px > self.cfg.serve_arc_max_rms_px:
                continue
            # Check that the toss segment did NOT cross the net
            toss_crossed = False
            calib0 = calibs.get(c0.frame_idx)
            if calib0 is not None and len(out_toss) >= 4:
                try:
                    seg_toss = fit_ballistic_segment(out_toss, calib0, rules, anchor_xyz_m=c0.anchor_xyz_m)
                    toss_crossed = seg_toss.net_crossing is not None and seg_toss.rms_reproj_px <= 15.0
                except (ValueError, np.linalg.LinAlgError):
                    pass
            if not toss_crossed:
                drop.add(i)
        return [e for i, e in enumerate(evs) if i not in drop]

    def _suppress_unbroken_arcs(
        self,
        events: Sequence[ContactEvent],
        real_by_chain: Mapping[int, Sequence[BallObservation2D]],
        calibs: Mapping[int, CameraCalibration] | None,
        rules: RuleProfile | None,
    ) -> list[ContactEvent]:
        """Drop interior flyover / tracklet-seam false contacts when a single 3D gravity arc fits across them."""
        if len(events) < 3 or calibs is None or rules is None:
            return list(events)
        evs = list(events)
        drop: set[int] = set()
        for i in range(1, len(evs) - 1):
            prev, cur, nxt = evs[i - 1], evs[i], evs[i + 1]
            if prev.anchor_xyz_m is None or cur.anchor_xyz_m is None:
                continue
            real = next(
                (r for r in real_by_chain.values() if r and r[0].frame_idx <= cur.frame_idx <= r[-1].frame_idx),
                [],
            )
            if not real:
                continue
            both = [o for o in real if prev.frame_idx <= o.frame_idx <= nxt.frame_idx]
            if len(both) < 12:
                continue
            calib_prev = calibs.get(prev.frame_idx)
            calib_cur = calibs.get(cur.frame_idx)
            if calib_prev is None or calib_cur is None:
                continue
            try:
                r_skip = fit_ballistic_segment(
                    both, calib_prev, rules, anchor_xyz_m=prev.anchor_xyz_m
                ).rms_reproj_px
            except (ValueError, np.linalg.LinAlgError):
                r_skip = float("inf")
            if r_skip > 100.0:
                try:
                    r_skip = min(
                        r_skip,
                        fit_ballistic_segment(both, calib_prev, rules).rms_reproj_px,
                    )
                except (ValueError, np.linalg.LinAlgError):
                    pass
            if r_skip <= 10.0:
                drop.add(i)
                continue
            if cur.court_side == prev.court_side and r_skip <= 32.0:
                inc = [o for o in real if prev.frame_idx <= o.frame_idx <= cur.frame_idx]
                r_in = self._arc_rms(inc, cur.anchor_xyz_m, calib_cur, rules, reverse=True)
                if r_in is not None and r_skip <= r_in:
                    drop.add(i)
        # Also drop any contact where BOTH long incoming and long outgoing arcs fail 3D reprojection
        # (> 30 px): the ball never physically passed through that player's 3D position (e.g. a post-rally jump).
        for i, cur in enumerate(evs):
            if i in drop or cur.anchor_xyz_m is None:
                continue
            calib_cur = calibs.get(cur.frame_idx)
            if calib_cur is None:
                continue
            real = next(
                (r for r in real_by_chain.values() if r and r[0].frame_idx <= cur.frame_idx <= r[-1].frame_idx),
                [],
            )
            if not real:
                continue
            lo = evs[i - 1].frame_idx if i > 0 else real[0].frame_idx
            hi = evs[i + 1].frame_idx if i + 1 < len(evs) else real[-1].frame_idx
            inc = [o for o in real if lo <= o.frame_idx <= cur.frame_idx]
            out = [o for o in real if cur.frame_idx <= o.frame_idx <= hi]
            r_in = self._arc_rms(inc, cur.anchor_xyz_m, calib_cur, rules, reverse=True)
            r_out = self._arc_rms(out, cur.anchor_xyz_m, calib_cur, rules, reverse=False)
            if r_in is not None and r_out is not None and r_in > 30.0 and r_out > 30.0:
                drop.add(i)
        return [e for i, e in enumerate(evs) if i not in drop]

    def detect(
        self,
        chains: Mapping[int, Sequence[BallObservation2D]],
        persons_by_frame: Mapping[int, Sequence[TrackedPerson]],
        poses_by_frame: Mapping[int, Sequence[PlayerPose]],
        px_per_m: PxPerM,
        fps: float,
        *,
        calibs: Mapping[int, CameraCalibration] | None = None,
        rules: RuleProfile | None = None,
    ) -> list[ContactEvent]:
        bps: list[Breakpoint] = []
        for obs in chains.values():
            bps.extend(find_breakpoints(obs, px_per_m, fps, self.traj))
        clusters = self._cluster(bps)
        all_obs: dict[int, BallObservation2D] = {o.frame_idx: o for obs in chains.values() for o in obs}
        real_by_chain = {
            cid: sorted((o for o in obs if o.source != "interpolated"), key=lambda o: o.frame_idx)
            for cid, obs in chains.items()
        }
        fs = self.cfg.frame_search
        events: list[ContactEvent] = []
        for ci, group in enumerate(clusters):
            lead = max(group, key=lambda b: b.dv_m_s)
            t_a, t_b = group[0].frame, group[-1].frame
            frames = range(lead.frame - fs, lead.frame + fs + 1)
            ball_at = {f: all_obs[f].pixel_xy for f in frames if f in all_obs}
            ball_at.setdefault(lead.frame, lead.pixel_xy)
            cands = self._candidates(list(frames), ball_at, persons_by_frame, poses_by_frame)
            if not cands:
                frames = range(t_a - fs, t_b + fs + 1)
                ball_at = {f: all_obs[f].pixel_xy for f in frames if f in all_obs}
                for b in group:
                    ball_at.setdefault(b.frame, b.pixel_xy)
                cands = self._candidates(list(frames), ball_at, persons_by_frame, poses_by_frame)
            if not cands:
                continue
            real = next((r for r in real_by_chain.values() if r and r[0].frame_idx <= lead.frame <= r[-1].frame_idx), [])
            lo = clusters[ci - 1][-1].frame if ci > 0 else -1
            hi = clusters[ci + 1][0].frame if ci + 1 < len(clusters) else 10**9
            inc = [o for o in real if max(lo, t_a - self.cfg.arc_max_frames) <= o.frame_idx <= t_a]
            out = [o for o in real if t_b <= o.frame_idx <= min(hi, t_b + self.cfg.arc_max_frames)]
            calib = None if calibs is None else calibs.get(lead.frame)
            m = self._choose(cands, inc, out, calib, rules, px_per_m(lead.frame))
            if m is None:
                continue
            ratio, part, pose, person, limb_y, max_r = m
            proximity = max(0.0, 1.0 - ratio / max_r)
            if proximity < self.cfg.min_proximity_conf:
                continue
            anchor = None
            if person.court_xy_m is not None:
                anchor = (person.court_xy_m[0], person.court_xy_m[1], self._contact_height_m(pose, limb_y))
            near = all_obs.get(lead.frame)
            events.append(
                ContactEvent(
                    frame_idx=lead.frame,
                    timestamp_s=near.timestamp_s if near is not None else lead.frame / fps,
                    ball_px=lead.pixel_xy,
                    player_track_id=pose.track_id,
                    court_side=person.court_side,
                    anchor_xyz_m=anchor,
                    body_part=part,  # type: ignore[arg-type]
                    confidence=float(np.clip(0.5 * proximity + 0.5 * min(lead.dv_m_s / 15.0, 1.0), 0.0, 1.0)),
                    accel_px_s2=float(lead.dv_m_s * px_per_m(lead.frame) * fps),
                )
            )
        events.sort(key=lambda e: e.frame_idx)
        serves = self._detect_depth_axis_serves(
            real_by_chain, events, persons_by_frame, poses_by_frame, px_per_m, fps, calibs, rules
        )
        if serves:
            events = sorted([*events, *serves], key=lambda e: e.frame_idx)
        events = self._suppress_serve_tosses(events, real_by_chain, calibs, rules)
        events = self._suppress_unbroken_arcs(events, real_by_chain, calibs, rules)
        return sorted(events, key=lambda e: e.frame_idx)
