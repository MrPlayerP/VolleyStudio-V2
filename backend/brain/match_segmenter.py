"""Multi-rally match assembly: rally segmentation + per-rally FSM + set / side tracking.

A match video is split into :class:`RallyWindow` s at dead-ball gaps (a long gap between two
contacts, or a long run without any ball observation between them). Each window gets its own
3D arc reconstruction (so a rally's last arc is never fitted through the dead time) and its
own :class:`DelayedCommitFSM` (fresh touch counters); rotation, score, set number and the
home/away side mapping carry over through :class:`MatchTracker`.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence

import numpy as np

from backend.brain.contact_detector import reconstruct_anchored_rally
from backend.brain.delayed_commit_fsm import DelayedCommitFSM, FSMConfig, match_segments
from backend.brain.match_state import (
    MatchTracker,
    TeamColorTracker,
    side_kit_colors,
    side_roles_for,
)
from backend.brain.physics_3d import fit_ballistic_segment
from backend.schemas.rules_config import RuleProfile, SwitchMode
from backend.schemas.telemetry import (
    BallisticSegment3D,
    BallObservation2D,
    CameraCalibration,
    ContactEvent,
    PlayerPose,
    RallyTelemetry,
    RallyWindow,
    SkillEvent,
    TrackedPerson,
)

EventFn = Callable[[SkillEvent], None]
LogFn = Callable[[str], None]

FIRST_EVENT_ID = "R001-E001"
SERVE_LEAD_FRAMES = 30  # keep the toss / approach of a rally's serve inside its window


def with_server_jersey(ev: SkillEvent, jersey: int | None) -> SkillEvent:
    """Attribute the opening serve (``R001-E001``) to ``jersey`` when OCR could not."""
    if jersey is None or ev.event_id != FIRST_EVENT_ID:
        return ev
    if ev.skill != "S" or ev.jersey_number is not None:
        return ev
    return ev.model_copy(update={"jersey_number": jersey, "note": "server_from_metadata"})


def _longest_ball_absence(
    obs_frames: Sequence[int], lo: int, hi: int
) -> int:
    """Longest run of frames in ``(lo, hi)`` with no ball observation."""
    inside = [f for f in obs_frames if lo < f < hi]
    marks = [lo, *inside, hi]
    return max((b - a - 1 for a, b in itertools.pairwise(marks)), default=0)


def _is_valid_single_contact_serve(
    c0: ContactEvent,
    observations: Sequence[BallObservation2D],
    next_frame: int,
    calib: CameraCalibration,
    rules: RuleProfile,
) -> bool:
    """Physical evidence for a 1-contact rally (service ace/error) vs dead-time ball handling."""
    if c0.anchor_xyz_m is None:
        return False
    out = sorted(
        (
            o
            for o in observations
            if o.source != "interpolated"
            and c0.frame_idx <= o.frame_idx <= min(next_frame, c0.frame_idx + 45)
        ),
        key=lambda o: o.frame_idx,
    )
    if len(out) < 10:
        return False
    try:
        seg = fit_ballistic_segment(out, calib, rules, anchor_xyz_m=c0.anchor_xyz_m)
    except (ValueError, np.linalg.LinAlgError):
        return False
    return (
        seg.net_crossing is not None
        and seg.rms_reproj_px <= 25.0
        and float(np.linalg.norm(seg.v0_mps)) >= 7.0
    )


def segment_rallies(
    contacts: Sequence[ContactEvent],
    observations: Sequence[BallObservation2D],
    cfg: FSMConfig,
    n_frames: int,
    *,
    rally_gap_frames: int | None = None,
    calib: CameraCalibration | None = None,
    rules: RuleProfile | None = None,
) -> list[RallyWindow]:
    """Split ``contacts`` (frame order) into rally windows covering ``[0, n_frames)``."""
    if not contacts:
        return []
    gap_limit = rally_gap_frames or cfg.rally_gap_frames
    obs_frames = sorted({o.frame_idx for o in observations})
    aerial_frames = sorted(
        {o.frame_idx for o in observations if o.source != "interpolated" and o.pixel_xy[1] < 315.0}
    )
    use_aerial = n_frames >= 600 and len(aerial_frames) >= 10
    groups: list[list[int]] = [[0]]
    for i in range(1, len(contacts)):
        lo, hi = contacts[i - 1].frame_idx, contacts[i].frame_idx
        aerial_dead = use_aerial and _longest_ball_absence(aerial_frames, lo, hi) >= max(
            cfg.dead_ball_frames * 2, 135
        )
        dead = (
            hi - lo > gap_limit
            or _longest_ball_absence(obs_frames, lo, hi) >= cfg.dead_ball_frames
            or aerial_dead
        )
        if dead:
            groups.append([i])
        else:
            groups[-1].append(i)

    if len(groups) > 1:
        kept_groups: list[list[int]] = []
        for gi, g in enumerate(groups):
            if len(g) == 1:
                c0 = contacts[g[0]]
                if calib is not None and rules is not None:
                    nxt = contacts[groups[gi + 1][0]].frame_idx if gi + 1 < len(groups) else n_frames
                    if not _is_valid_single_contact_serve(c0, observations, nxt, calib, rules):
                        continue
                elif n_frames >= 600:
                    pos = c0.anchor_xyz_m
                    in_serve_zone = pos is None or min(pos[1], 18.0 - pos[1]) <= cfg.serve_zone_m
                    if not in_serve_zone:
                        continue
            kept_groups.append(g)
        if kept_groups:
            groups = kept_groups

    starts = [0]
    for prev, nxt in itertools.pairwise(groups):
        last_prev = contacts[prev[-1]].frame_idx
        first_next = contacts[nxt[0]].frame_idx
        starts.append(max(last_prev + 1, first_next - SERVE_LEAD_FRAMES))
    final_end = max(n_frames - 1, contacts[groups[-1][-1]].frame_idx)
    windows: list[RallyWindow] = []
    for k, idxs in enumerate(groups):
        end = starts[k + 1] - 1 if k + 1 < len(groups) else final_end
        windows.append(
            RallyWindow(rally_id=k + 1, start_frame=starts[k], end_frame=end, contact_indices=idxs)
        )
    return windows


def build_match(
    contacts: Sequence[ContactEvent],
    observations: Sequence[BallObservation2D],
    persons: Mapping[int, Sequence[TrackedPerson]],
    poses: Mapping[int, Sequence[PlayerPose]],
    jerseys: Mapping[int, int],
    base: CameraCalibration,
    rules: RuleProfile,
    windows: Sequence[RallyWindow],
    video_name: str,
    *,
    switch_mode: SwitchMode = "auto",
    starting_set_number: int = 1,
    starting_server_jersey: int | None = None,
    on_event: EventFn | None = None,
    log: LogFn | None = None,
) -> tuple[list[RallyTelemetry], list[BallisticSegment3D]]:
    """Run every rally window through arcs -> FSM, carrying rotation/score/set/side state."""
    match = MatchTracker(rules, switch_mode=switch_mode, starting_set_number=starting_set_number)
    kits = TeamColorTracker()
    rallies: list[RallyTelemetry] = []
    all_segments: list[BallisticSegment3D] = []
    single = len(windows) == 1

    for w in windows:
        cs = sorted((contacts[i] for i in w.contact_indices), key=lambda c: c.frame_idx)
        lo, hi = cs[0].frame_idx, cs[-1].frame_idx
        obs = (
            list(observations)
            if single
            else [o for o in observations if w.start_frame <= o.frame_idx <= w.end_frame]
        )
        win_segments = reconstruct_anchored_rally(obs, cs, base, rules)
        segs = [s for s in win_segments if lo <= s.start_frame <= hi + 5 and s.rms_reproj_px <= 120.0]
        all_segments.extend(segs)

        kit = kits.observe(side_kit_colors(persons, poses, w.start_frame, w.end_frame))
        state = match.begin_rally(kit)
        fsm = DelayedCommitFSM(
            rules,
            rally_id=w.rally_id,
            jersey_by_track=dict(jerseys),
            side_roles=side_roles_for(state.home_side),
        )

        def emit(events: list[SkillEvent]) -> None:
            if on_event is not None:
                for ev in events:
                    on_event(with_server_jersey(ev, starting_server_jersey))

        for c, s in zip(cs, match_segments(cs, segs), strict=True):
            emit(fsm.advance(c.frame_idx))
            fsm.push(c, s)
        emit(fsm.flush())
        events = [with_server_jersey(e, starting_server_jersey) for e in fsm.committed]

        if events and events[0].skill == "S":
            state = match.set_serving_side(events[0].court_side)
        rallies.append(
            RallyTelemetry(
                rally_id=w.rally_id,
                source_video=video_name,
                events=events,
                segments=segs,
                rotation=state,
                winner_side=fsm.winner_side,
            )
        )
        if log:
            log(
                f"rally {w.rally_id}: frames {w.start_frame}-{w.end_frame} set {state.set_number} "
                f"score {state.score_a}-{state.score_b} events={len(events)} "
                f"winner={fsm.winner_side}"
            )
        match.end_rally(fsm.winner_side)
    return rallies, all_segments
