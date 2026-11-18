"""Phase 5 tests: multi-rally segmentation, sets / side switches, rosters, torso_lab, serving."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import datavolley
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from starlette.websockets import WebSocketDisconnect

from backend.api.main import create_app
from backend.api.settings import ApiSettings
from backend.brain import match_segmenter
from backend.brain.delayed_commit_fsm import FSMConfig
from backend.brain.match_segmenter import build_match, segment_rallies
from backend.brain.match_state import (
    KitObservation,
    MatchTracker,
    SideKitColors,
    TeamColorTracker,
    delta_e,
    side_kit_colors,
)
from backend.exporters.dvw_writer import validate_dvw, write_dvw
from backend.schemas.api import AnalyzeRequest, MatchMetadata
from backend.schemas.rules_config import RuleSetName, SetRules, get_rule_profile
from backend.schemas.telemetry import (
    BallisticSegment3D,
    BallObservation2D,
    BoundingBox,
    ContactEvent,
    Keypoint2D,
    PlayerPose,
    RotationState,
    TrackedPerson,
)
from tests.test_phase3_fsm_exporters import FPS, RULES, arc, contact, kill_rally

RED: tuple[float, float, float] = (130.0, 170.0, 150.0)
BLUE: tuple[float, float, float] = (130.0, 110.0, 90.0)


# =========================================================================== builders
def mirrored_rally() -> tuple[list[ContactEvent], list[BallisticSegment3D]]:
    """``kill_rally`` served from side_b (y -> 18 - y); side_a wins it."""
    c, s = kill_rally()
    mc = [
        contact(
            k.frame_idx, "side_b" if k.court_side == "side_a" else "side_a",
            (9.0 - k.anchor_xyz_m[0], 18.0 - k.anchor_xyz_m[1]), z=k.anchor_xyz_m[2],
            tid=k.player_track_id or 1,
        )
        for k in c
    ]
    ms = [
        arc(
            g.start_frame, (9.0 - g.p0_m[0], 18.0 - g.p0_m[1], g.p0_m[2]),
            speed=g.initial_speed_kmh, vz=g.v0_mps[2],
            land=None if g.landing is None else (9.0 - g.landing.x_m, 18.0 - g.landing.y_m),
            crosses=g.net_crossing is not None,
        )
        for g in s
    ]
    return mc, ms


def shifted(
    c: list[ContactEvent], s: list[BallisticSegment3D], t0: int
) -> tuple[list[ContactEvent], list[BallisticSegment3D]]:
    return (
        [k.model_copy(update={"frame_idx": k.frame_idx + t0, "timestamp_s": (k.frame_idx + t0) / FPS})
         for k in c],
        [g.model_copy(update={"start_frame": g.start_frame + t0, "end_frame": g.end_frame + t0})
         for g in s],
    )


def ball_obs(frames: list[int]) -> list[BallObservation2D]:
    return [
        BallObservation2D(frame_idx=f, timestamp_s=f / FPS, pixel_xy=(900.0, 400.0),
                          confidence=0.9, source="fused")
        for f in frames
    ]


def person(track: int, f_side: str, lab: tuple[float, float, float]) -> TrackedPerson:
    return TrackedPerson(
        track_id=track, bbox_xyxy=(0, 0, 10, 20), confidence=0.9,
        court_xy_m=(4.5, 4.0 if f_side == "side_a" else 14.0), court_side=f_side,  # type: ignore[arg-type]
        is_on_court=True, torso_lab=lab,
    )


def persons_for(frames: range, side_a: tuple[float, float, float], side_b: tuple[float, float, float]):
    out: dict[int, list[TrackedPerson]] = {}
    for f in frames:
        out[f] = [person(k, "side_a", side_a) for k in range(1, 4)] + [
            person(k, "side_b", side_b) for k in range(11, 14)
        ]
    return out


def patch_arcs(monkeypatch: pytest.MonkeyPatch, segs: list[BallisticSegment3D]) -> None:
    def fake(_obs, cs, _base, _rules):
        lo, hi = cs[0].frame_idx, cs[-1].frame_idx
        return [g for g in segs if lo <= g.start_frame <= hi + 10]

    monkeypatch.setattr(match_segmenter, "reconstruct_anchored_rally", fake)


def two_rally_match(
    second: tuple[list[ContactEvent], list[BallisticSegment3D]],
) -> tuple[list[ContactEvent], list[BallisticSegment3D], list[BallObservation2D]]:
    c1, s1 = kill_rally()
    c2, s2 = shifted(*second, 600)
    obs = ball_obs(list(range(130)) + list(range(600, 730)))
    return [*c1, *c2], [*s1, *s2], obs


def play(mt: MatchTracker, winner: str, n: int = 1, swapped: bool | None = None) -> RotationState:
    """Play ``n`` rallies won by ``winner``; ``swapped`` is the kit evidence for the first."""
    first: RotationState | None = None
    for i in range(n):
        st = mt.begin_rally(KitObservation(swapped=swapped if i == 0 else None))
        first = first or st
        mt.end_rally(winner)  # type: ignore[arg-type]
    assert first is not None
    return first


# =========================================================================== segmentation
def test_contact_gap_splits_rallies() -> None:
    c1, _ = kill_rally()
    c2, _ = shifted(c1, [], 600)
    wins = segment_rallies([*c1, *c2], [], FSMConfig(), 800)
    assert [w.rally_id for w in wins] == [1, 2]
    assert wins[0].contact_indices == [0, 1, 2, 3, 4] and wins[1].contact_indices == [5, 6, 7, 8, 9]
    assert wins[0].start_frame == 0
    assert wins[1].start_frame == 600 - 30  # serve lead
    assert wins[0].end_frame == wins[1].start_frame - 1 and wins[1].end_frame == 799


def test_ball_absence_splits_before_rally_gap() -> None:
    c = [contact(0, "side_a", (4.5, -1.0)), contact(120, "side_a", (4.5, -1.0))]
    present = ball_obs(list(range(10)) + list(range(110, 130)))
    assert len(segment_rallies(c, present, FSMConfig(), 200)) == 2  # 100 absent frames >= 75
    dense = ball_obs(list(range(130)))
    assert len(segment_rallies(c, dense, FSMConfig(), 200)) == 1  # 120-frame gap <= 150
    assert len(segment_rallies(c, present, FSMConfig(), 200, rally_gap_frames=100)) == 2
    assert segment_rallies([], [], FSMConfig(), 10) == []


def test_in_rally_gaps_and_occlusion_stay_one_window() -> None:
    c, _ = kill_rally()
    occluded = ball_obs([f for f in range(130) if not 40 <= f <= 80])  # 41-frame hole < 75
    wins = segment_rallies(c, occluded, FSMConfig(), 392)
    assert len(wins) == 1 and (wins[0].start_frame, wins[0].end_frame) == (0, 391)


# =========================================================================== 2-rally match
def test_two_rally_rotation_score_and_dvw(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    contacts, segs, obs = two_rally_match(mirrored_rally())
    patch_arcs(monkeypatch, segs)
    wins = segment_rallies(contacts, obs, FSMConfig(), 800)
    rallies, all_segs = build_match(
        contacts, obs, {}, {}, {1: 7, 2: 12}, object(), RULES, wins, "match.mp4"  # type: ignore[arg-type]
    )
    r1, r2 = rallies
    assert (r1.rally_id, r2.rally_id) == (1, 2) and r1.winner_side == "side_b"
    assert (r1.rotation.side_a_rot, r1.rotation.side_b_rot, r1.rotation.serving_side) == (1, 1, "side_a")
    assert (r1.rotation.score_a, r1.rotation.score_b) == (0, 0)
    # side-out: receiving side_b rotated and now serves; its point is on the board
    assert (r2.rotation.side_a_rot, r2.rotation.side_b_rot) == (1, 2)
    assert r2.rotation.serving_side == "side_b" and (r2.rotation.score_a, r2.rotation.score_b) == (0, 1)
    assert [e.event_id for e in r2.events] == [f"R002-E{k:03d}" for k in range(1, 6)]
    assert r2.events[0].skill == "S" and r2.events[0].note is None  # fresh touch counters
    assert r2.winner_side == "side_a" and len(all_segs) == 10

    out = write_dvw(rallies, tmp_path / "m.dvw", match_date=datetime(2026, 1, 2, 3, 4, 5))
    res = validate_dvw(out)
    assert res.ok and res.n_skill_plays == 10
    markers = [p["code"] for p in datavolley.load_dvw(str(out))["plays"] if "p0" in (p["code"] or "")[:3]]
    assert markers == ["ap00:01", "*p01:01"]


def test_single_window_is_unchanged_by_segmentation(monkeypatch: pytest.MonkeyPatch) -> None:
    c, s = kill_rally()
    patch_arcs(monkeypatch, s)
    wins = segment_rallies(c, ball_obs(list(range(130))), FSMConfig(), 392)
    rallies, segs = build_match(c, [], {}, {}, {1: 7, 2: 12}, object(), RULES, wins, "g.mp4")  # type: ignore[arg-type]
    assert len(rallies) == 1 and len(segs) == 5
    assert rallies[0].rotation == RotationState(
        side_a_rot=1, side_b_rot=1, serving_side="side_a", rally_number=1
    )
    assert [e.team_role for e in rallies[0].events][:2] == ["home", "away"]


# =========================================================================== set win conditions
def test_set_win_conditions() -> None:
    sets = SetRules()
    assert not sets.is_set_won(25, 24, 1) and sets.is_set_won(26, 24, 1)
    assert not sets.is_set_won(24, 20, 2) and sets.is_set_won(25, 23, 2) and sets.is_set_won(3, 25, 3)
    assert not sets.is_set_won(15, 14, 5) and sets.is_set_won(16, 14, 5) and sets.is_set_won(15, 13, 5)
    assert (sets.points_for(4), sets.points_for(5)) == (25, 15)


def test_tracker_advances_sets_and_stops_at_match_end() -> None:
    mt = MatchTracker(get_rule_profile(RuleSetName.FIVB), switch_mode="never")  # fixed sides
    play(mt, "side_a", 25)
    assert mt.state.set_number == 2 and (mt.state.score_a, mt.state.score_b) == (0, 0)
    play(mt, "side_b", 25)
    play(mt, "side_a", 25)
    play(mt, "side_b", 25)
    assert [r.set_number for r in mt.set_results] == [1, 2, 3, 4]
    assert mt.state.set_number == 5 and mt.sets_won == {"home": 2, "away": 2}
    play(mt, "side_a", 14)
    play(mt, "side_b", 14)
    assert mt.state.set_number == 5 and not mt.match_over  # 14-14: win-by-2 keeps it going
    play(mt, "side_a", 1)
    assert not mt.match_over  # 15-14
    play(mt, "side_a", 1)
    assert mt.match_over and mt.state.set_number == 5  # 16-14; never past best_of
    play(mt, "side_a", 3)
    assert mt.state.set_number == 5

    quick = MatchTracker(get_rule_profile(RuleSetName.FIVB), switch_mode="never")
    for _ in range(3):
        play(quick, "side_a", 25)  # home sweeps 3-0: match over before set 4
    assert quick.match_over and quick.state.set_number == 3


def test_starting_set_number_uses_deciding_target() -> None:
    mt = MatchTracker(get_rule_profile(RuleSetName.NCAA_WOMEN), starting_set_number=5)
    assert mt.state.set_number == 5
    play(mt, "side_a", 14)
    assert not mt.match_over
    play(mt, "side_a", 1)
    assert mt.match_over  # 15-0 closes a deciding set
    clip3 = MatchTracker(RULES, starting_set_number=3)
    play(clip3, "side_a", 25)
    assert clip3.state.set_number == 4 and not clip3.match_over


# =========================================================================== side switches
def home_side(mt: MatchTracker) -> str:
    return mt.state.home_side


def test_ncaa_women_switches_only_after_set_2() -> None:
    mt = MatchTracker(get_rule_profile(RuleSetName.NCAA_WOMEN))
    play(mt, "side_a", 25)  # set 1 -> a wins
    st = mt.begin_rally(KitObservation())  # no colour evidence: rules say NO switch after set 1
    assert st.set_number == 2 and st.home_side == "side_a"
    mt.end_rally("side_b")
    for _ in range(24):
        mt.begin_rally(KitObservation())
        mt.end_rally("side_b")
    assert mt.state.set_number == 3  # side_b won set 2 -> break after set 2
    st = mt.begin_rally(KitObservation())  # evidence-free: rules say switch after set 2
    assert st.home_side == "side_b" and st.set_number == 3


def test_ncaa_women_confident_evidence_overrides_expectation() -> None:
    mt = MatchTracker(get_rule_profile(RuleSetName.NCAA_WOMEN))
    play(mt, "side_a", 25)
    st = mt.begin_rally(KitObservation(swapped=True))  # teams really swapped
    assert st.home_side == "side_b" and st.set_number == 2
    # each team keeps its own 25 points / rotation: home (a) had 25 but set reset to 0-0
    assert (st.score_a, st.score_b) == (0, 0)


def test_ncaa_women_midset_swap_remaps_only_in_set_1_but_new_set_in_set_2() -> None:
    mt = MatchTracker(get_rule_profile(RuleSetName.NCAA_WOMEN))
    play(mt, "side_a", 3)
    st = mt.begin_rally(KitObservation(swapped=True))
    assert st.set_number == 1 and st.home_side == "side_b"
    assert (st.score_a, st.score_b) == (0, 3)  # home's 3 points followed home to side_b

    mt2 = MatchTracker(get_rule_profile(RuleSetName.NCAA_WOMEN), starting_set_number=2)
    play(mt2, "side_a", 4)
    st2 = mt2.begin_rally(KitObservation(swapped=True))  # missed the set-2 end: fallback new set
    assert st2.set_number == 3 and st2.home_side == "side_b" and (st2.score_a, st2.score_b) == (0, 0)
    assert mt2.set_results[-1].complete is False and mt2.set_results[-1].home_points == 4


def test_ncaa_women_no_switch_at_8_in_set_5() -> None:
    mt = MatchTracker(get_rule_profile(RuleSetName.NCAA_WOMEN), starting_set_number=5)
    play(mt, "side_a", 8)
    st = mt.begin_rally(KitObservation())
    assert st.home_side == "side_a" and st.set_number == 5


def test_fivb_switches_every_set_and_at_8_without_new_set() -> None:
    fivb = get_rule_profile(RuleSetName.FIVB)
    mt = MatchTracker(fivb)
    play(mt, "side_a", 25)
    assert mt.begin_rally(KitObservation()).home_side == "side_b"  # rules expect the switch
    mt2 = MatchTracker(fivb)
    play(mt2, "side_a", 25)
    assert mt2.begin_rally(KitObservation(swapped=True)).home_side == "side_b"
    mt3 = MatchTracker(fivb)
    play(mt3, "side_a", 3)
    st = mt3.begin_rally(KitObservation(swapped=True))  # mid-set swap -> fallback set 2
    assert st.set_number == 2 and st.home_side == "side_b" and (st.score_a, st.score_b) == (0, 0)


@pytest.mark.parametrize("evidence", [None, True])
def test_fivb_set_5_switch_at_8_never_splits_set(evidence: bool | None) -> None:
    mt = MatchTracker(get_rule_profile(RuleSetName.FIVB), starting_set_number=5)
    play(mt, "side_a", 7)
    assert mt.begin_rally(KitObservation()).home_side == "side_a"  # only 7 so far
    mt.end_rally("side_a")  # 8-0
    st = mt.begin_rally(KitObservation(swapped=evidence))
    assert st.set_number == 5 and st.home_side == "side_b"
    assert (st.score_a, st.score_b) == (0, 8)  # the leader's points moved with it
    mt.end_rally("side_b")
    assert mt.begin_rally(KitObservation()).home_side == "side_b"  # only one mid-set switch


def test_ncaa_men_auto_locks_to_observed_behaviour() -> None:
    men = get_rule_profile(RuleSetName.NCAA_MEN)
    rule_18 = MatchTracker(men)
    play(rule_18, "side_a", 25)
    assert rule_18.begin_rally(KitObservation(swapped=True)).home_side == "side_b"
    assert rule_18.mode == "every_set"
    for _ in range(25):
        rule_18.end_rally("side_a")
        rule_18.begin_rally(KitObservation())
    # set 2 over (side_a - not home - wins 25-0): every_set now expects a switch even w/o colours
    assert rule_18.state.set_number == 3 and rule_18.state.home_side == "side_a"

    usav = MatchTracker(men)
    play(usav, "side_a", 25)
    assert usav.begin_rally(KitObservation(swapped=False)).home_side == "side_a"
    assert usav.mode == "never"
    for _ in range(25):
        usav.end_rally("side_a")
        usav.begin_rally(KitObservation())
    assert usav.state.set_number == 3 and usav.state.home_side == "side_a"  # no switch ever

    undecided = MatchTracker(men)
    play(undecided, "side_a", 25)
    assert undecided.begin_rally(KitObservation()).home_side == "side_a"  # `either` + no evidence


def test_explicit_mode_overrides_profile() -> None:
    mt = MatchTracker(get_rule_profile(RuleSetName.FIVB), switch_mode="never")
    play(mt, "side_a", 3)
    st = mt.begin_rally(KitObservation(swapped=True))  # swap seen: remap only, no new set
    assert st.set_number == 1 and st.home_side == "side_b"
    every = MatchTracker(get_rule_profile(RuleSetName.NCAA_WOMEN), switch_mode="every_set")
    play(every, "side_a", 25)
    assert every.begin_rally(KitObservation()).home_side == "side_b"


def test_swap_moves_rotation_serve_and_score_with_the_team() -> None:
    mt = MatchTracker(get_rule_profile(RuleSetName.NCAA_WOMEN))
    mt.set_serving_side("side_a")
    play(mt, "side_b")  # side-out: b rot 2, serves, score 0-1
    before = mt.state
    assert (before.side_b_rot, before.score_b, before.serving_side) == (2, 1, "side_b")
    after = mt.begin_rally(KitObservation(swapped=True))
    assert (after.side_a_rot, after.score_a, after.serving_side) == (2, 1, "side_a")
    assert (after.side_b_rot, after.score_b) == (1, 0) and after.home_side == "side_b"


# =========================================================================== multi-set dvw
def test_multi_set_dvw_has_set_lines_markers_and_resets(tmp_path: Path) -> None:
    from tests.test_phase3_fsm_exporters import make_rally

    r1 = make_rally(1, "side_b")
    r2 = make_rally(2, "side_b", t0=600).model_copy(
        update={"rotation": RotationState(side_a_rot=1, side_b_rot=1, serving_side="side_a",
                                          rally_number=2, set_number=2)}
    )
    out = write_dvw([r1, r2], tmp_path / "sets.dvw")
    assert validate_dvw(out).ok
    text = out.read_text(encoding="latin-1").splitlines()
    sect = text.index("[3SET]")
    assert text[sect + 1] == "True;;;;0-1;25;" and text[sect + 2] == "True;;;;0-1;25;"
    assert text[sect + 3] == "True;;;;;25;"
    scout = [ln.split(";") for ln in text[text.index("[3SCOUT]") + 1:]]
    assert {ln[8] for ln in scout if ln[0] and not ln[0].startswith("**")} == {"1", "2"}
    assert [ln[0] for ln in scout if ln[0].startswith("**")] == ["**1set"]
    assert [ln[0] for ln in scout if "p0" in ln[0][:3]] == ["ap00:01", "ap00:01"]  # reset per set
    teams = text[text.index("[3TEAMS]") + 1: text.index("[3TEAMS]") + 3]
    assert teams[0].split(";")[2] == "0" and teams[1].split(";")[2] == "2"  # sets won


def test_home_side_swap_flips_roles_in_dvw(tmp_path: Path) -> None:
    from tests.test_phase3_fsm_exporters import make_rally

    r1 = make_rally(1, "side_b")
    r2 = make_rally(2, "side_b", t0=600)
    for e in r2.events:
        e.team_role = "home" if e.court_side == "side_b" else "away"
    r2 = r2.model_copy(update={"rotation": RotationState(
        side_a_rot=2, side_b_rot=1, serving_side="side_a", rally_number=2, score_a=1, score_b=0,
        home_side="side_b")})
    out = write_dvw([r1, r2], tmp_path / "swap.dvw")
    assert validate_dvw(out).ok
    markers = [p["code"] for p in datavolley.load_dvw(str(out))["plays"] if "p0" in (p["code"] or "")[:3]]
    assert markers == ["ap00:01", "*p01:01"]  # side_b (now home) scores the 2nd point


# =========================================================================== rosters
def test_roster_names_in_player_sections(tmp_path: Path) -> None:
    from tests.test_phase3_fsm_exporters import make_rally

    rally = make_rally()
    out = write_dvw(
        [rally], tmp_path / "r.dvw", home_name="Alpha", away_name="Beta",
        home_roster={7: "Jane Doe", 3: "Ana Maria Lopez"}, away_roster={12: "Kim Park"},
        match_date=datetime(2026, 1, 2, 3, 4, 5),
    )
    assert validate_dvw(out).ok
    text = out.read_text(encoding="latin-1")
    home = text[text.index("[3PLAYERS-H]"): text.index("[3PLAYERS-V]")]
    away = text[text.index("[3PLAYERS-V]"): text.index("[3ATTACKCOMBINATION]")]
    assert "Doe" in home and "Lopez" in home and "Park" in away and "Park" not in home
    loaded = datavolley.load_dvw(str(out))["players"]
    players = {(side, p["player_number"]): p for side in ("home", "away")
               for p in loaded["visiting" if side == "away" else side]}
    assert (players[("home", "7")]["last_name"], players[("home", "7")]["first_name"]) == ("Doe", "Jane")
    assert players[("home", "3")]["first_name"] == "Ana Maria"
    assert players[("away", "12")]["last_name"] == "Park"
    plain = write_dvw([rally], tmp_path / "p.dvw", match_date=datetime(2026, 1, 2, 3, 4, 5))
    same = write_dvw([rally], tmp_path / "q.dvw", home_roster={}, away_roster={},
                     match_date=datetime(2026, 1, 2, 3, 4, 5))
    assert plain.read_bytes() == same.read_bytes()


def test_metadata_backward_compatible_and_validated() -> None:
    old = MatchMetadata.model_validate({"home_team": "A", "away_team": "B", "starting_server_jersey": 4})
    assert old.home_roster == {} and old.switch_sides_mode == "auto" and old.starting_set_number == 1
    ok = MatchMetadata.model_validate({"home_roster": {"7": "  Jane   Doe "}, "starting_set_number": 3})
    assert ok.home_roster == {7: "Jane Doe"} and ok.starting_set_number == 3
    for bad in (
        {"home_roster": {"0": "x"}}, {"away_roster": {"100": "x"}}, {"home_roster": {"5": "a;b"}},
        {"home_roster": {"5": " "}}, {"home_roster": {"5": "x" * 41}},
        {"switch_sides_mode": "sometimes"}, {"starting_set_number": 6}, {"starting_set_number": 0},
    ):
        with pytest.raises(ValidationError):
            MatchMetadata.model_validate(bad)
    req = AnalyzeRequest(video_path="v", court_config_path="c", rally_gap_frames=200)
    assert req.rally_gap_frames == 200
    with pytest.raises(ValidationError):
        AnalyzeRequest(video_path="v", court_config_path="c", rally_gap_frames=5)


# =========================================================================== torso_lab
def pose_of(track: int, lab: tuple[float, float, float]) -> PlayerPose:
    box = BoundingBox(x1=0, y1=0, x2=10, y2=20, confidence=0.9, class_id=1, class_name="person",
                      track_id=track)
    return PlayerPose(track_id=track, bbox=box, keypoints=[Keypoint2D(x=1, y=1, confidence=0.9)] * 17,
                      torso_lab_color=lab)


def test_side_kit_colors_from_poses_and_persons() -> None:
    persons = {f: [person(1, "side_a", RED), person(2, "side_b", BLUE)] for f in range(0, 60, 5)}
    persons = {f: [p.model_copy(update={"torso_lab": None}) for p in ps] for f, ps in persons.items()}
    poses = {f: [pose_of(1, RED), pose_of(2, BLUE)] for f in persons}
    got = side_kit_colors(persons, poses, 0, 59, min_samples=6)
    assert got.side_a == RED and got.side_b == BLUE and got.n_a == 12
    assert side_kit_colors(persons, {}, 0, 59).side_a is None  # no colour evidence
    assert side_kit_colors({f: [person(1, "side_a", RED)] for f in range(60)}, {}, 0, 59).side_b is None


def test_team_color_tracker_detects_swap_and_ignores_noise() -> None:
    t = TeamColorTracker()
    assert t.observe(SideKitColors(side_a=RED, side_b=BLUE)).swapped is None  # sets references
    assert t.observe(SideKitColors(side_a=(131.0, 168.0, 149.0), side_b=BLUE)).swapped is False
    obs = t.observe(SideKitColors(side_a=BLUE, side_b=RED))
    assert obs.swapped is True and obs.delta_swapped < obs.delta_direct
    assert t.observe(SideKitColors(side_a=BLUE, side_b=RED)).swapped is False  # refs followed
    assert t.observe(SideKitColors(side_a=None, side_b=RED)).swapped is None
    same_kits = TeamColorTracker()
    same_kits.observe(SideKitColors(side_a=RED, side_b=(131.0, 170.0, 151.0)))
    assert same_kits.observe(SideKitColors(side_a=RED, side_b=RED)).swapped is None  # indistinct
    assert delta_e(RED, RED) == 0.0 and delta_e(RED, BLUE) > 30


def test_torso_lab_keeps_roles_consistent_across_rallies(monkeypatch: pytest.MonkeyPatch) -> None:
    contacts, segs, obs = two_rally_match(kill_rally())
    patch_arcs(monkeypatch, segs)
    wins = segment_rallies(contacts, obs, FSMConfig(), 800)
    # no swap: same colours on the same sides
    steady = {**persons_for(range(130), RED, BLUE), **persons_for(range(570, 730), RED, BLUE)}
    rallies, _ = build_match(contacts, obs, steady, {}, {}, object(), RULES, wins, "m.mp4")  # type: ignore[arg-type]
    assert all(r.rotation.home_side == "side_a" for r in rallies)
    assert {e.team_role for e in rallies[1].events if e.court_side == "side_a"} == {"home"}
    # swap: kits switch sides between the rallies -> roles follow the kit, state follows the team
    swapped = {**persons_for(range(130), RED, BLUE), **persons_for(range(570, 730), BLUE, RED)}
    rallies, _ = build_match(contacts, obs, swapped, {}, {}, object(), RULES, wins, "m.mp4")  # type: ignore[arg-type]
    r1, r2 = rallies
    assert r1.rotation.home_side == "side_a" and r2.rotation.home_side == "side_b"
    assert {e.team_role for e in r2.events if e.court_side == "side_b"} == {"home"}
    assert {e.team_role for e in r2.events if e.court_side == "side_a"} == {"away"}
    assert r2.rotation.set_number == 1  # NCAA women set 1: remap only
    # rally 1 was won by side_b (= away): away has 1 point, rot 2, and now sits on side_a
    assert (r2.rotation.score_a, r2.rotation.score_b) == (1, 0)
    assert (r2.rotation.side_a_rot, r2.rotation.side_b_rot) == (2, 1)
    # missing colours keep the previous mapping
    blank = {f: [] for f in range(730)}
    rallies, _ = build_match(contacts, obs, blank, {}, {}, object(), RULES, wins, "m.mp4")  # type: ignore[arg-type]
    assert [r.rotation.home_side for r in rallies] == ["side_a", "side_a"]


# =========================================================================== static serving
def test_frontend_dist_served_alongside_api_and_ws(tmp_path: Path) -> None:
    dist = tmp_path / "frontend" / "dist"
    dist.mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><title>VolleyStudio</title><div id=root></div>")
    settings = ApiSettings.from_root(tmp_path)
    with TestClient(create_app(settings)) as client:
        root = client.get("/")
        assert root.status_code == 200 and "VolleyStudio" in root.text
        assert client.get("/api/health").json()["status"] == "ok"
        with pytest.raises(WebSocketDisconnect) as exc, client.websocket_connect("/api/ws/jobs/nope"):
            pass
        assert exc.value.code == 4404
