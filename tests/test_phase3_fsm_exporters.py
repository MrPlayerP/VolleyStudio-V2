"""Phase 3 tests: rotation lattice, delayed-commit FSM, DVW writer, HUD renderer."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import cv2
import datavolley
import numpy as np
import pytest

from backend.brain.delayed_commit_fsm import (
    DelayedCommitFSM,
    apex_height_m,
    match_segments,
    split_rallies,
)
from backend.brain.rotation_lattice import (
    RotationTracker,
    advance_rotation,
    court_side_of,
    court_zone,
    zone_subcell,
)
from backend.exporters.dvw_writer import (
    event_code,
    validate_dvw,
    write_dvw,
    xyz_to_dv_index,
)
from backend.exporters.hud_renderer import HudRenderer, render_hud_video
from backend.perception.court_calibrator import calibrate, load_court_profile
from backend.schemas.rules_config import RuleSetName, get_rule_profile
from backend.schemas.telemetry import (
    BallisticSegment3D,
    BallObservation2D,
    BallState3D,
    BallStateFrame,
    ContactEvent,
    LandingPoint3D,
    NetCrossing3D,
    RallyTelemetry,
    RotationState,
    SkillEvent,
    TrackedPerson,
    VideoFrame,
)

ROOT = Path(__file__).resolve().parents[1]
RULES = get_rule_profile(RuleSetName.NCAA_WOMEN)
FPS = 30.0
LOOKAHEAD = 45


# =========================================================================== builders
def contact(frame: int, side: str, xy: tuple[float, float], z: float = 1.5, tid: int = 1) -> ContactEvent:
    return ContactEvent(
        frame_idx=frame,
        timestamp_s=frame / FPS,
        ball_px=(960.0, 500.0),
        player_track_id=tid,
        court_side=side,  # type: ignore[arg-type]
        anchor_xyz_m=(xy[0], xy[1], z),
        body_part="wrist",
        confidence=0.9,
        accel_px_s2=9000.0,
    )


def arc(
    start: int,
    p0: tuple[float, float, float],
    *,
    speed: float,
    vz: float = 2.0,
    land: tuple[float, float] | None = None,
    is_in: bool = True,
    crosses: bool | None = None,
    clears: bool = True,
) -> BallisticSegment3D:
    net = None
    if crosses:
        net = NetCrossing3D(
            timestamp_s=start / FPS + 0.3, x_m=4.5, z_m=3.0 if clears else 1.0,
            clears_net=clears, between_antennas=True,
        )
    landing = None
    if land is not None:
        landing = LandingPoint3D(timestamp_s=start / FPS + 1.0, x_m=land[0], y_m=land[1],
                                 is_in=is_in, extrapolated=False)
    states = [
        BallStateFrame(
            frame_idx=start + k,
            timestamp_s=(start + k) / FPS,
            ball=BallState3D(world_xyz_m=p0, velocity_xyz_mps=(0.0, speed / 3.6, vz)),
            court_side="side_a" if p0[1] < 9.0 else "side_b",
        )
        for k in range(5)
    ]
    return BallisticSegment3D(
        start_frame=start, end_frame=start + 4, t_start_s=start / FPS, p0_m=p0,
        v0_mps=(0.0, speed / 3.6, vz), gravity_mps2=RULES.gravity_mps2,
        initial_speed_kmh=speed, max_speed_kmh=speed, rms_reproj_px=1.0, n_observations=5,
        n_inliers=5, states=states, net_crossing=net, landing=landing,
    )


def run(contacts: list[ContactEvent], segs: list[BallisticSegment3D]) -> DelayedCommitFSM:
    fsm = DelayedCommitFSM(RULES, jersey_by_track={1: 7, 2: 12})
    fsm.process_rally(contacts, segs)
    return fsm


def skills(fsm: DelayedCommitFSM) -> list[str]:
    return [e.skill for e in fsm.committed]


def kill_rally() -> tuple[list[ContactEvent], list[BallisticSegment3D]]:
    """S(a) R(b) E(b) A(b, fast) D(a, drops it on its own side) -> delayed kill for the attacker."""
    c = [
        contact(0, "side_a", (4.5, -1.0)),
        contact(30, "side_b", (4.5, 14.0), tid=2),
        contact(60, "side_b", (4.5, 10.5), tid=2),
        contact(90, "side_b", (6.0, 9.8), z=3.0, tid=2),
        contact(115, "side_a", (6.0, 4.0), tid=1),
    ]
    s = [
        arc(1, (4.5, -1.0, 2.5), speed=70, crosses=True, land=(4.5, 14.0)),
        arc(31, (4.5, 14.0, 1.0), speed=30, vz=6.0),
        arc(61, (4.5, 10.5, 2.5), speed=25, vz=5.0),
        arc(91, (6.0, 9.8, 3.0), speed=90, vz=-2.0, crosses=True, land=(6.0, 4.0)),
        arc(116, (6.0, 4.0, 0.5), speed=20, vz=3.0, land=(5.0, 5.0)),
    ]
    return c, s


# =========================================================================== rotation_lattice
@pytest.mark.parametrize(
    ("x", "y", "zone"),
    [
        (1.0, 8.0, 4), (4.5, 8.0, 3), (8.0, 8.0, 2),   # side_a front row (right = +X)
        (1.0, 2.0, 5), (4.5, 2.0, 6), (8.0, 2.0, 1),   # side_a back row
        (1.0, 10.0, 2), (4.5, 10.0, 3), (8.0, 10.0, 4),  # side_b front row (mirrored)
        (1.0, 16.0, 1), (4.5, 16.0, 6), (8.0, 16.0, 5),  # side_b back row (mirrored)
    ],
)
def test_court_zone_3d_both_sides(x: float, y: float, zone: int) -> None:
    assert court_zone(x, y) == zone


def test_court_zone_net_boundary_and_clamping() -> None:
    assert court_side_of(8.999) == "side_a"
    assert court_side_of(9.0) == "side_b"
    assert court_zone(-3.0, -2.0) == court_zone(0.0, 0.0) == 5
    assert court_zone(99.0, 99.0) == court_zone(9.0, 18.0) == 5
    assert court_zone(4.5, 5.99) == 6 and court_zone(4.5, 6.01) == 3  # attack line at 3 m


def test_zone_subcell_letters() -> None:
    assert {zone_subcell(0.2, 8.9), zone_subcell(2.8, 8.9)} <= {"A", "B", "C", "D"}
    assert zone_subcell(0.2, 8.9) == "A" and zone_subcell(2.8, 8.9) == "B"
    assert zone_subcell(0.2, 6.1) == "C" and zone_subcell(2.8, 6.1) == "D"


def test_side_out_rotation_advances_receiver_only() -> None:
    t = RotationTracker(serving_side="side_a", side_a_rot=1, side_b_rot=6)
    s = t.end_rally("side_b")  # side-out: receiver wins
    assert (s.side_a_rot, s.side_b_rot) == (1, 1)  # side_b wraps 6 -> 1
    assert s.serving_side == "side_b" and (s.score_a, s.score_b) == (0, 1) and s.rally_number == 2
    s = t.end_rally("side_b")  # server wins: no rotation
    assert (s.side_a_rot, s.side_b_rot, s.serving_side, s.score_b) == (1, 1, "side_b", 2)
    s = t.end_rally("side_a")  # side-out again
    assert s.side_a_rot == 2 and s.serving_side == "side_a" and s.score_a == 1
    s = t.end_rally(None)
    assert s.rally_number == 5 and s.side_a_rot == 2
    assert [advance_rotation(r) for r in range(1, 7)] == [2, 3, 4, 5, 6, 1]


def test_rotation_state_validation() -> None:
    with pytest.raises(ValueError):
        RotationState(side_a_rot=7, side_b_rot=1, serving_side="side_a", rally_number=1)


# =========================================================================== delayed_commit_fsm
def test_lookahead_hold_then_commit() -> None:
    fsm = DelayedCommitFSM(RULES)
    assert fsm.lookahead == LOOKAHEAD
    fsm.push(contact(100, "side_a", (4.5, -1.0)), arc(101, (4.5, -1.0, 2.5), speed=70, crosses=True, land=(4.5, 12.0)))
    assert fsm.advance(100 + LOOKAHEAD - 1) == []
    assert fsm.committed == [] and len(fsm.pending) == 1 and not fsm.pending[0].committed
    out = fsm.advance(100 + LOOKAHEAD)
    assert len(out) == 1 and out[0].committed and out[0].skill == "S"
    assert fsm.pending == [] and fsm.committed == out


def test_follower_inside_window_extends_hold() -> None:
    fsm = DelayedCommitFSM(RULES)
    fsm.push(contact(100, "side_a", (4.5, -1.0)))
    fsm.push(contact(120, "side_b", (4.5, 14.0)))
    assert fsm.advance(100 + LOOKAHEAD) == []  # waits for the follower's own window
    assert [e.skill for e in fsm.advance(120 + LOOKAHEAD)] == ["S", "R"]


def test_push_requires_frame_order() -> None:
    fsm = DelayedCommitFSM(RULES)
    fsm.push(contact(50, "side_a", (4.5, -1.0)))
    with pytest.raises(ValueError):
        fsm.push(contact(10, "side_b", (4.5, 14.0)))


def test_serve_reception_set_attack_dig_basic_chain() -> None:
    c, s = kill_rally()
    fsm = run(c, s)
    assert skills(fsm) == ["S", "R", "E", "A", "D"]
    assert all(e.committed for e in fsm.committed)
    assert [e.court_side for e in fsm.committed] == ["side_a", "side_b", "side_b", "side_b", "side_a"]
    assert fsm.committed[1].jersey_number == 12 and fsm.committed[0].jersey_number == 7
    assert fsm.committed[0].start_zone == court_zone(4.5, -1.0) == 6
    assert fsm.committed[0].end_zone == court_zone(4.5, 14.0)
    assert fsm.committed[0].speed_kmh == pytest.approx(70.0)
    assert fsm.committed[0].event_id == "R001-E001"


def test_setter_dump_relabels_e_to_a() -> None:
    c = [
        contact(0, "side_a", (4.5, -1.0)),
        contact(30, "side_b", (4.5, 14.0), tid=2),
        contact(60, "side_b", (4.5, 9.8), z=2.6, tid=2),  # 2nd touch...
        contact(85, "side_a", (4.5, 5.0)),
    ]
    s = [
        arc(1, (4.5, -1.0, 2.5), speed=70, crosses=True, land=(4.5, 14.0)),
        arc(31, (4.5, 14.0, 1.0), speed=30, vz=6.0),
        arc(61, (4.5, 9.8, 2.6), speed=45, vz=0.0, crosses=True, land=(4.5, 5.0)),  # ...crosses Y=9
        arc(86, (4.5, 5.0, 0.5), speed=20, vz=3.0),
    ]
    fsm = run(c, s)
    dump = fsm.committed[2]
    assert dump.skill == "A" and dump.relabeled_from == "E" and dump.note == "setter_dump"
    assert skills(fsm)[:2] == ["S", "R"]


def test_second_touch_staying_home_remains_set() -> None:
    c, s = kill_rally()
    fsm = run(c, s)
    assert fsm.committed[2].skill == "E" and fsm.committed[2].relabeled_from is None


def test_block_resets_touch_count_and_cover_gets_three_fresh_touches() -> None:
    c = [
        contact(0, "side_a", (4.5, -1.0)),
        contact(30, "side_b", (4.5, 14.0), tid=2),
        contact(60, "side_b", (4.5, 10.5), tid=2),
        contact(90, "side_b", (6.0, 9.8), z=3.0, tid=2),   # attack
        contact(96, "side_a", (6.0, 8.4), z=2.9),          # block at the net, 6 frames later
        contact(120, "side_a", (5.0, 6.0)),                # cover touch 1
        contact(145, "side_a", (4.5, 7.0)),                # cover touch 2
        contact(170, "side_a", (4.5, 8.0), z=3.0),         # cover touch 3
        contact(400, "side_b", (4.5, 12.0)),               # far later: outside every window
    ]
    s = [
        arc(1, (4.5, -1.0, 2.5), speed=70, crosses=True, land=(4.5, 14.0)),
        arc(31, (4.5, 14.0, 1.0), speed=30, vz=6.0),
        arc(61, (4.5, 10.5, 2.5), speed=25, vz=5.0),
        arc(91, (6.0, 9.8, 3.0), speed=90, vz=-2.0),
        arc(97, (6.0, 8.4, 2.9), speed=30, vz=3.0),
        arc(121, (5.0, 6.0, 1.0), speed=20, vz=5.0),
        arc(146, (4.5, 7.0, 2.5), speed=20, vz=3.0),
        arc(171, (4.5, 8.0, 3.0), speed=80, vz=-1.0, crosses=True, land=(4.5, 14.0)),
    ]
    fsm = run(c, s)
    assert skills(fsm) == ["S", "R", "E", "A", "B", "D", "E", "A", "D"]
    assert fsm.committed[5].note == "block_coverage"
    assert fsm.committed[3].evaluation == "/"  # blocked attack


def test_block_state_zero_after_commit() -> None:
    c = [
        contact(0, "side_a", (4.5, -1.0)),
        contact(30, "side_b", (4.5, 14.0), tid=2),
        contact(60, "side_b", (4.5, 10.5), tid=2),
        contact(90, "side_b", (6.0, 9.8), z=3.0, tid=2),
        contact(96, "side_a", (6.0, 8.4), z=2.9),
        contact(300, "side_b", (4.5, 12.0)),
    ]
    fsm = DelayedCommitFSM(RULES)
    for ct in c:
        fsm.push(ct, None)
    fsm.advance(96 + LOOKAHEAD)
    assert skills(fsm) == ["S", "R", "E", "A", "B"]
    assert fsm.touch_counts == {"side_a": 0, "side_b": 0}


def test_slow_high_overpass_is_freeball_not_attack() -> None:
    c = [
        contact(0, "side_a", (4.5, -1.0)),
        contact(30, "side_b", (4.5, 14.0), tid=2),
        contact(60, "side_b", (4.5, 10.5), tid=2),
        contact(90, "side_b", (6.0, 9.8), z=2.8, tid=2),
        contact(125, "side_a", (5.0, 4.0)),
    ]
    slow = arc(91, (6.0, 9.8, 2.8), speed=35, vz=6.0, crosses=True, land=(5.0, 4.0))
    assert apex_height_m(slow) > RULES.net_height_m + 0.8
    s = [
        arc(1, (4.5, -1.0, 2.5), speed=70, crosses=True, land=(4.5, 14.0)),
        arc(31, (4.5, 14.0, 1.0), speed=30, vz=6.0),
        arc(61, (4.5, 10.5, 2.5), speed=25, vz=5.0),
        slow,
        arc(126, (5.0, 4.0, 0.5), speed=20, vz=3.0),
    ]
    fsm = run(c, s)
    f = fsm.committed[3]
    assert f.skill == "F" and f.relabeled_from == "A" and f.note == "freeball"
    # same contact with spike speed stays an attack
    s[3] = arc(91, (6.0, 9.8, 2.8), speed=85, vz=-1.0, crosses=True, land=(5.0, 4.0))
    assert run(c, s).committed[3].skill == "A"


def test_delayed_kill_back_propagates_hash_to_attacker() -> None:
    c, s = kill_rally()
    fsm = run(c, s)
    attack, dig = fsm.committed[3], fsm.committed[4]
    assert attack.skill == "A" and attack.evaluation == "#" and attack.note == "delayed_kill"
    assert dig.skill == "D" and dig.evaluation == "="
    assert fsm.winner_side == "side_b"


def test_terminal_dig_without_usable_landing_still_back_propagates_delayed_kill() -> None:
    c, s = kill_rally()
    # Shanked terminal dig whose landing is missing or beyond sane_margin_m (10 m)
    s[-1] = arc(116, (6.0, 4.0, 0.5), speed=28, vz=6.0, land=(2.5, 43.3), is_in=False)
    fsm = run(c, s)
    attack, dig = fsm.committed[3], fsm.committed[4]
    assert attack.skill == "A" and attack.evaluation == "#" and attack.note == "delayed_kill"
    assert dig.skill == "D" and dig.evaluation == "="
    assert fsm.winner_side == "side_b"


def test_direct_kill_and_serve_ace_are_hash() -> None:
    c = [contact(0, "side_a", (4.5, -1.0))]
    s = [arc(1, (4.5, -1.0, 2.5), speed=80, crosses=True, land=(4.5, 14.0))]
    fsm = run(c, s)
    assert fsm.committed[0].evaluation == "#" and fsm.winner_side == "side_a"


def test_error_when_landing_out_or_net() -> None:
    out = run([contact(0, "side_a", (4.5, -1.0))],
              [arc(1, (4.5, -1.0, 2.5), speed=70, crosses=True, land=(11.0, 14.0), is_in=False)])
    assert out.committed[0].skill == "S" and out.committed[0].evaluation == "=" and out.winner_side == "side_b"
    net = run([contact(0, "side_a", (4.5, -1.0))],
              [arc(1, (4.5, -1.0, 2.2), speed=60, crosses=True, clears=False)])
    assert net.committed[0].evaluation == "=" and net.winner_side == "side_b"


def test_out_landing_followed_by_contact_is_not_terminal() -> None:
    c = [contact(0, "side_a", (4.5, -1.0)), contact(30, "side_b", (4.5, 14.0), tid=2)]
    s = [arc(1, (4.5, -1.0, 2.5), speed=70, crosses=True, land=(11.0, 14.0), is_in=False),
         arc(31, (4.5, 14.0, 1.0), speed=30, vz=6.0)]
    assert run(c, s).committed[0].evaluation != "="


def test_streaming_matches_batch_classification() -> None:
    c, s = kill_rally()
    batch = run(c, s)
    stream = DelayedCommitFSM(RULES, jersey_by_track={1: 7, 2: 12})
    for ct, sg in zip(c, match_segments(c, s), strict=True):
        stream.advance(ct.frame_idx)
        stream.push(ct, sg)
    preview = stream.pending
    stream.flush()
    assert [e.model_dump() for e in stream.committed] == [e.model_dump() for e in batch.committed]
    assert all(not e.committed for e in preview)


def test_match_segments_and_split_rallies() -> None:
    c, s = kill_rally()
    assert [seg.start_frame if seg else None for seg in match_segments(c, s)] == [1, 31, 61, 91, 116]
    later = [*c, contact(400, "side_a", (4.5, -1.0))]
    assert split_rallies(later, 90) == [[0, 1, 2, 3, 4], [5]]


# =========================================================================== dvw_writer
def make_rally(rally_id: int = 1, winner: str | None = "side_b", t0: int = 0) -> RallyTelemetry:
    c, s = kill_rally()
    c = [ct.model_copy(update={"frame_idx": ct.frame_idx + t0, "timestamp_s": (ct.frame_idx + t0) / FPS}) for ct in c]
    s = [seg.model_copy(update={"start_frame": seg.start_frame + t0}) for seg in s]
    fsm = DelayedCommitFSM(RULES, rally_id=rally_id, jersey_by_track={1: 7, 2: 12})
    fsm.process_rally(c, s)
    return RallyTelemetry(
        rally_id=rally_id, source_video="golden.mp4", events=fsm.committed, segments=s,
        rotation=RotationState(side_a_rot=1, side_b_rot=1, serving_side="side_a", rally_number=rally_id),
        winner_side=winner,  # type: ignore[arg-type]
    )


def test_dvw_roundtrip_loads_cleanly(tmp_path: Path) -> None:
    rally = make_rally()
    out = write_dvw([rally], tmp_path / "t.dvw", home_name="Alpha", away_name="Beta",
                    match_date=datetime(2026, 1, 2, 3, 4, 5))
    text = out.read_text(encoding="latin-1")
    for section in ("[3DATAVOLLEYSCOUT]", "[3TEAMS]", "[3MORE]", "[3COMMENTS]", "[3SET]",
                    "[3PLAYERS-H]", "[3PLAYERS-V]", "[3SCOUT]"):
        assert section in text
    assert text.rstrip().splitlines()[-1].startswith("ap00:01")  # side_b = away won
    result = validate_dvw(out)
    assert result.issues == [] and result.ok
    assert result.n_skill_plays == len(rally.events) == 5
    assert (result.home_team, result.away_team) == ("Alpha", "Beta")

    data = datavolley.load_dvw(str(out))
    assert data["match_date"] == datetime(2026, 1, 2, 3, 4, 5)
    played = [p for p in data["plays"] if p["code"] and len(p["code"]) > 14]
    assert [p["code"][3] for p in played] == ["S", "R", "E", "A", "D"]
    assert [p["code"][0] for p in played] == ["*", "a", "a", "a", "*"]
    assert [p["code"][5] for p in played][3] == "#"  # delayed kill on the attack
    assert data["plays"][-1]["visiting_score"] == "01"


def test_dvw_multi_rally_scores_and_rotation(tmp_path: Path) -> None:
    r1 = make_rally(1, "side_b")
    r2 = make_rally(2, "side_a", t0=600).model_copy(
        update={"rotation": RotationState(side_a_rot=1, side_b_rot=2, serving_side="side_b",
                                          rally_number=2, score_a=0, score_b=1)})
    out = write_dvw([r1, r2], tmp_path / "m.dvw")
    res = validate_dvw(out)
    assert res.ok and res.n_skill_plays == 10
    data = datavolley.load_dvw(str(out))
    assert [p["code"][3] for p in data["plays"] if p["code"] and len(p["code"]) > 14].count("S") == 2
    assert data["plays"][-1]["code"] == "*p01:01"


def test_event_code_layout_and_coordinates() -> None:
    ev = SkillEvent(event_id="x", frame_idx=1, timestamp_s=0.03, court_side="side_a", skill="A",
                    evaluation="#", start_zone=4, end_zone=6, end_xyz_m=(4.5, 16.0, 0.0),
                    jersey_number=7, team_role="home")
    code = event_code(ev)
    assert len(code) == 17 and code.startswith("*07AH#") and code[9:11] == "46"
    assert event_code(ev.model_copy(update={"jersey_number": None, "team_role": "away"})).startswith("a00A")
    for xyz in [(0.0, 0.0, 0.0), (4.5, 9.0, 0.0), (9.0, 18.0, 0.0), (2.0, 13.0, 0.0)]:
        idx = xyz_to_dv_index(xyz)
        x, y = datavolley.dv_index2xy(idx)
        assert abs((x - 0.5) * 3.0 - xyz[0]) < 0.2 and abs((y - 0.5) * 3.0 - xyz[1]) < 0.2
    assert xyz_to_dv_index(None) == "-1-1"


def test_dvw_without_rallies_or_jerseys(tmp_path: Path) -> None:
    rally = make_rally().model_copy(deep=True)
    for e in rally.events:
        e.jersey_number = None
    out = write_dvw([rally], tmp_path / "nj.dvw")
    assert validate_dvw(out).ok
    empty = write_dvw([], tmp_path / "empty.dvw")
    assert empty.exists() and datavolley.load_dvw(str(empty))["plays"] == []


# =========================================================================== hud_renderer
@pytest.fixture(scope="module")
def calib():
    cfg = ROOT / "config" / "court_endline.json"
    if not cfg.exists():
        pytest.skip("config/court_endline.json missing")
    return calibrate(load_court_profile(cfg), image_size=(1920, 1024))


def _hud_inputs(n: int = 12):
    rally = make_rally()
    obs = [BallObservation2D(frame_idx=i, timestamp_s=i / FPS, pixel_xy=(900.0 + 12 * i, 500.0 - 4 * i))
           for i in range(n)]
    ev0 = rally.events[0].model_copy(update={"frame_idx": 3, "committed": True})
    ev1 = rally.events[1].model_copy(update={"frame_idx": 8, "committed": True})
    rally = rally.model_copy(update={"events": [ev0, ev1], "segments": [arc(0, (4.5, 5.0, 2.0), speed=72)]})
    persons = {
        i: [TrackedPerson(track_id=2, bbox_xyxy=(300, 300, 380, 520), confidence=0.9,
                          court_xy_m=(2.0, 12.0), court_side="side_b", is_on_court=True, jersey_number=12),
            TrackedPerson(track_id=9, bbox_xyxy=(1500, 300, 1580, 520), confidence=0.9,
                          court_xy_m=(2.0, 3.0), court_side="side_a", is_on_court=False)]
        for i in range(n)
    }
    return rally, obs, persons


def test_hud_render_frame_shape_and_annotations(calib) -> None:
    rally, obs, persons = _hud_inputs()
    hud = HudRenderer(rally, RULES, obs)
    frame = np.full((1024, 1920, 3), 40, np.uint8)
    out = hud.render_frame(frame, 9, calib, persons[9])
    assert out.shape == frame.shape and out.dtype == np.uint8 and out is not frame
    assert (frame == 40).all()  # input untouched
    assert (out != frame).any()
    assert hud.speed_kmh(3) == pytest.approx(72.36, abs=0.01) and hud.speed_kmh(11) is None
    assert len(hud.trail(9)) == 10 and len(hud.trail(30)) == 0
    assert [e.skill for e in hud.events_until(5)] == ["S"]
    # ball marker at its pixel
    assert tuple(out[500 - 36, 900 + 108]) == (0, 255, 255)
    # HUD strip drawn along the bottom, off-court person (id 9) not boxed
    assert (out[-60:] != frame[-60:]).any()
    assert tuple(out[300, 1540]) == (40, 40, 40) or tuple(out[400, 1500]) == (40, 40, 40)
    # person on side_b boxed in the side_b colour
    assert tuple(out[400, 300]) == (50, 120, 255)


def test_hud_video_is_playable_mp4(calib, tmp_path: Path) -> None:
    rally, obs, persons = _hud_inputs()
    frames = [VideoFrame(frame_idx=i, timestamp_s=i / FPS, image=np.full((1024, 1920, 3), 30 + i, np.uint8))
              for i in range(12)]
    path = render_hud_video(frames, tmp_path / "hud.mp4", HudRenderer(rally, RULES, obs), calib, persons, FPS)
    assert path.exists() and path.stat().st_size > 1000
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 12
    ok, img = cap.read()
    cap.release()
    assert ok and img.shape == (1024, 1920, 3)


def test_dig_not_relabeled_freeball_across_long_gap_without_net_crossing() -> None:
    c = [
        contact(0, "side_a", (4.5, -1.0)),
        contact(30, "side_b", (4.5, 14.0), tid=2),
        contact(60, "side_b", (4.5, 10.5), tid=2),
        contact(90, "side_b", (6.0, 9.8), z=3.0, tid=2),
        contact(110, "side_a", (4.5, 5.0), tid=1),
        contact(160, "side_b", (4.5, 13.0), tid=2),  # gap=50 > 38 without net crossing on seg@111
    ]
    s = [
        arc(1, (4.5, -1.0, 2.5), speed=70, crosses=True, land=(4.5, 14.0)),
        arc(31, (4.5, 14.0, 1.0), speed=30, vz=6.0),
        arc(61, (4.5, 10.5, 2.5), speed=25, vz=5.0),
        arc(91, (6.0, 9.8, 3.0), speed=85, vz=-1.0, crosses=True, land=(4.5, 5.0)),
        arc(111, (4.5, 5.0, 1.0), speed=32, vz=6.5, crosses=False),
        arc(161, (4.5, 13.0, 1.0), speed=25, vz=4.0),
    ]
    fsm = run(c, s)
    assert fsm.committed[4].skill == "D"
    assert fsm.committed[4].relabeled_from is None


def test_stabilize_person_tracks_prevents_front_row_side_flips() -> None:
    from backend.perception.person_tracker import stabilize_person_tracks

    frames: dict[int, list[TrackedPerson]] = {}
    for f in range(8):
        y_b = 9.8 if f < 6 else 7.9  # front-row side_b blocker jumps at f=6,7
        y_a = 8.1 if f < 6 else 9.6  # front-row side_a blocker dips at f=6,7
        frames[f] = [
            TrackedPerson(
                track_id=10,
                bbox_xyxy=(800.0, 350.0, 860.0, 520.0),
                confidence=0.9,
                court_xy_m=(4.5, y_b),
                court_side="side_b" if y_b >= 9.0 else "side_a",
                is_on_court=True,
            ),
            TrackedPerson(
                track_id=20,
                bbox_xyxy=(900.0, 340.0, 960.0, 500.0),
                confidence=0.9,
                court_xy_m=(4.5, y_a),
                court_side="side_a" if y_a < 9.0 else "side_b",
                is_on_court=True,
            ),
        ]
    stabilized = stabilize_person_tracks(frames, multi_rally=True)
    assert stabilized[6][0].court_side == "side_b" and stabilized[6][0].court_xy_m[1] >= 9.25  # type: ignore[index]
    assert stabilized[6][1].court_side == "side_a" and stabilized[6][1].court_xy_m[1] <= 8.75  # type: ignore[index]


def test_stitch_and_smooth_person_tracks_relinks_crossing_and_classifies_roles() -> None:
    from backend.perception.person_tracker import (
        stabilize_person_tracks,
        stitch_and_smooth_person_tracks,
    )

    frames: dict[int, list[TrackedPerson]] = {}
    for f in range(20):
        plist: list[TrackedPerson] = [
            TrackedPerson(
                track_id=99,
                bbox_xyxy=(20.0, 250.0, 80.0, 520.0),
                confidence=0.9,
                court_xy_m=(-1.4, 9.1),
                court_side="side_b",
                is_on_court=True,
            ),
            TrackedPerson(
                track_id=55,
                bbox_xyxy=(40.0, 620.0, 180.0, 960.0),
                confidence=0.9,
                court_xy_m=(8.5, 16.5),
                court_side="side_b",
                is_on_court=True,
            ),
        ]
        if f <= 7:
            plist.append(
                TrackedPerson(
                    track_id=10,
                    bbox_xyxy=(800.0 + f * 4, 400.0, 860.0 + f * 4, 600.0),
                    confidence=0.9,
                    court_xy_m=(4.0 + f * 0.05, 13.0),
                    court_side="side_b",
                    is_on_court=True,
                    jersey_number=7,
                    torso_lab=(130.0, 165.0, 145.0),
                )
            )
        elif f >= 11:
            plist.append(
                TrackedPerson(
                    track_id=42,
                    bbox_xyxy=(800.0 + f * 4, 400.0, 860.0 + f * 4, 600.0),
                    confidence=0.9,
                    court_xy_m=(4.0 + f * 0.05, 13.0),
                    court_side="side_b",
                    is_on_court=True,
                    torso_lab=(131.0, 164.0, 146.0),
                )
            )
        frames[f] = plist

    stab = stabilize_person_tracks(frames, multi_rally=True)
    ref = next(p for p in stab[0] if p.track_id == 99)
    corner = next(p for p in stab[0] if p.track_id == 55)
    assert not ref.is_on_court and ref.role == "referee"
    assert corner.is_on_court and corner.role == "player"

    stitched, remap = stitch_and_smooth_person_tracks(stab, fps=30.0, stitch=True, bridge_gap_frames=5)
    assert remap.get(42) == 10
    assert any(p.track_id == 10 for p in stitched[9])
    p15 = next(p for p in stitched[15] if p.track_id == 10)
    assert p15.jersey_number == 7


def test_inferred_block_coverage_resets_touch_count_after_net_attack() -> None:
    c = [
        contact(0, "side_b", (4.5, 19.0), tid=2),
        contact(30, "side_a", (4.5, 4.0), tid=1),
        contact(60, "side_a", (4.5, 7.5), tid=1),
        contact(90, "side_a", (2.0, 8.0), z=2.8, tid=1),
        contact(132, "side_a", (2.5, 7.2), z=1.5, tid=1),
        contact(165, "side_a", (4.0, 8.0), z=2.0, tid=1),
    ]
    s = [
        arc(1, (4.5, 19.0, 2.5), speed=70, crosses=True, land=(4.5, 4.0)),
        arc(31, (4.5, 4.0, 1.0), speed=30, vz=5.0),
        arc(61, (4.5, 7.5, 2.2), speed=25, vz=4.0),
        arc(91, (2.0, 8.0, 2.8), speed=75, vz=-1.0),
        arc(133, (2.5, 7.2, 1.5), speed=28, vz=5.0),
        arc(166, (4.0, 8.0, 2.0), speed=25, vz=4.0),
    ]
    fsm = run(c, s)
    assert skills(fsm) == ["S", "R", "E", "A", "D", "E"]
    assert fsm.committed[4].note == "block_coverage"


def test_missed_reception_late_setter_zone_contact_is_set() -> None:
    c = [
        contact(0, "side_a", (4.5, -1.0), tid=1),
        contact(62, "side_b", (4.5, 10.2), z=2.1, tid=2),
        contact(95, "side_b", (7.5, 9.6), z=2.9, tid=2),
    ]
    s = [
        arc(1, (4.5, -1.0, 2.5), speed=70, crosses=True),
        arc(63, (4.5, 10.2, 2.1), speed=25, vz=4.5),
        arc(96, (7.5, 9.6, 2.9), speed=85, vz=-1.0, crosses=True, land=(4.5, 4.0)),
    ]
    fsm = run(c, s)
    assert skills(fsm) == ["S", "E", "A"]
    assert fsm.committed[1].note == "missed_reception"


def test_smooth_ball_for_display_fills_short_linear_gap_only() -> None:
    from backend.exporters.hud_renderer import smooth_ball_for_display

    obs = [
        BallObservation2D(frame_idx=0, timestamp_s=0 / FPS, pixel_xy=(100.0, 400.0)),
        BallObservation2D(frame_idx=4, timestamp_s=4 / FPS, pixel_xy=(180.0, 360.0)),
        BallObservation2D(frame_idx=10, timestamp_s=10 / FPS, pixel_xy=(220.0, 340.0)),
        BallObservation2D(frame_idx=12, timestamp_s=12 / FPS, pixel_xy=(500.0, 340.0)),
    ]
    smoothed = smooth_ball_for_display(obs)
    assert all(f in smoothed for f in range(5))
    assert smoothed[2][0] == pytest.approx(140.0, abs=0.1)
    assert smoothed[2][1] == pytest.approx(380.0, abs=0.1)
    assert 7 not in smoothed
    assert 11 not in smoothed


def test_post_gap_dig_reversal_detected_in_multi_rally() -> None:
    from backend.brain.contact_detector import ContactDetector

    cd = ContactDetector()
    obs = [
        BallObservation2D(frame_idx=100, timestamp_s=100 / FPS, pixel_xy=(700.0, 310.0), source="vballnet"),
        BallObservation2D(frame_idx=115, timestamp_s=115 / FPS, pixel_xy=(1160.0, 495.0), source="vballnet"),
        BallObservation2D(frame_idx=119, timestamp_s=119 / FPS, pixel_xy=(950.0, 365.0), source="vballnet"),
    ]
    assert cd._raw_spikes(obs, allow_post_gap_dig=False) == []
    spikes = cd._raw_spikes(obs, allow_post_gap_dig=True)
    assert len(spikes) == 1 and spikes[0][0] == 1

