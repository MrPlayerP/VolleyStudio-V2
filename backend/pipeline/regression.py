"""In-memory regression harness: cached perception -> refine -> stitch -> brain -> expected-event diff.

Shared by ``scripts/benchmark_trajectory.py`` (CLI) and ``tests/test_golden_regression.py``.
Nothing here writes to the perception cache or to job directories.
"""

from __future__ import annotations

import pickle
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from backend.exporters.dvw_writer import validate_dvw, write_dvw
from backend.ingest.stream_reader import read_first_frame
from backend.perception.court_calibrator import calibrate, load_court_profile
from backend.pipeline.runner import (
    _apply_track_stitch_and_smooth,
    refine_ball_v4c,
    refresh_cached_ball_and_persons,
    run_brain,
)
from backend.schemas.api import BallModelName, ContactEngineName
from backend.schemas.rules_config import RuleSetName, get_rule_profile
from backend.schemas.telemetry import RallyTelemetry, SkillEvent

# (skill + evaluation, court_side, note) of data/golden_rally.mp4, in order.
GOLDEN_EVENTS: list[tuple[str, str, str | None]] = [
    ("S!", "side_a", None),
    ("R-", "side_b", None),
    ("E!", "side_b", None),
    ("A!", "side_b", None),
    ("D+", "side_a", None),
    ("E!", "side_a", None),
    ("A#", "side_a", "delayed_kill"),
    ("D=", "side_b", None),
]
GOLDEN_WINNER = "side_a"
GOLDEN_DVW_PLAYS = 13

# Multi-Rally checkpoints: (frame, skill, court_side, required). A checkpoint passes when an
# event with that skill + side exists within +-FRAME_TOL frames.
FRAME_TOL = 8
MULTI_CHECKPOINTS: list[tuple[int, str, str, bool]] = [
    (38, "S", "side_b", True),  # R1 opening serve
    (243, "F", "side_b", True),  # R1 freeball
    (1254, "D", "side_a", True),  # R2 0:41.4-0:44.2: D -> E -> A -> D
    (1290, "E", "side_a", True),
    (1319, "A", "side_a", True),
    (1367, "D", "side_b", True),
    (2046, "S", "side_a", True),  # R3 opening serve
    (2301, "A", "side_a", True),  # R3 1:16.5-1:20.5: A -> B/coverage -> F -> D
    (2348, "F", "side_a", True),
    (2398, "D", "side_b", True),
]
MULTI_RALLIES = 3


@dataclass
class BenchResult:
    name: str
    events: list[SkillEvent]
    rallies: list[RallyTelemetry]
    n_contacts: int
    n_ball_obs: int
    dvw_plays: int
    dvw_issues: list[str]
    diffs: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.diffs


def run_in_memory(
    video: Path,
    court_config: Path,
    cache: Path,
    *,
    rules_name: str = "NCAA_WOMEN",
    ball_model: BallModelName = "fast",
    contact_engine: ContactEngineName = "legacy",
) -> BenchResult:
    """Run refine -> stitch -> brain from ``cache`` without writing anything back."""
    rules = get_rule_profile(RuleSetName(rules_name))
    h, w = read_first_frame(video).image.shape[:2]
    base = calibrate(load_court_profile(court_config), rules, image_size=(w, h))
    obs, persons, poses, calibs, jerseys, fps = pickle.loads(cache.read_bytes())
    obs, persons = refresh_cached_ball_and_persons(video, obs, persons, fps)
    persons, poses, jerseys = _apply_track_stitch_and_smooth(persons, poses, jerseys, fps)
    chain_obs = None
    if ball_model == "v4c":
        v4c = refine_ball_v4c(video, persons, base, rules, fps)
        obs = v4c.observations
        chain_obs = v4c.chain_observations
    rallies, _segments, contacts = run_brain(
        obs,
        persons,
        poses,
        jerseys,
        base,
        rules,
        video.name,
        contact_engine=contact_engine,
        chain_observations=chain_obs,
        calibs=calibs,
        fps=fps,
    )
    with tempfile.TemporaryDirectory() as td:
        dvw_path = Path(td) / "bench.dvw"
        write_dvw(rallies, dvw_path)
        dvw = validate_dvw(dvw_path)
    return BenchResult(
        name=video.stem,
        events=[e for r in rallies for e in r.events],
        rallies=rallies,
        n_contacts=len(contacts),
        n_ball_obs=len(obs),
        dvw_plays=dvw.n_plays,
        dvw_issues=list(dvw.issues),
    )


def diff_golden(res: BenchResult) -> list[str]:
    diffs: list[str] = []
    got = [(f"{e.skill}{e.evaluation}", e.court_side, e.note) for e in res.events]
    if got != GOLDEN_EVENTS:
        diffs.append(f"golden events differ:\n  expected {GOLDEN_EVENTS}\n  got      {got}")
    winner = res.rallies[-1].winner_side if res.rallies else None
    if winner != GOLDEN_WINNER:
        diffs.append(f"winner_side expected {GOLDEN_WINNER}, got {winner}")
    if res.dvw_plays != GOLDEN_DVW_PLAYS:
        diffs.append(f"dvw plays expected {GOLDEN_DVW_PLAYS}, got {res.dvw_plays}")
    if res.dvw_issues:
        diffs.append(f"dvw issues: {res.dvw_issues}")
    return diffs


def diff_multi(res: BenchResult) -> list[str]:
    diffs: list[str] = []
    if len(res.rallies) != MULTI_RALLIES:
        diffs.append(f"expected {MULTI_RALLIES} rallies, got {len(res.rallies)}")
    for frame, skill, side, required in MULTI_CHECKPOINTS:
        hit = any(
            abs(e.frame_idx - frame) <= FRAME_TOL and e.skill == skill and e.court_side == side
            for e in res.events
        )
        if not hit and required:
            diffs.append(f"checkpoint f{frame} {side} {skill} missing")
    if res.dvw_issues:
        diffs.append(f"dvw issues: {res.dvw_issues}")
    return diffs


def format_events(res: BenchResult) -> str:
    header = (
        f"[{res.name}] ball_obs={res.n_ball_obs} contacts={res.n_contacts} "
        f"rallies={len(res.rallies)} dvw_plays={res.dvw_plays} issues={res.dvw_issues}"
    )
    lines = [header]
    for r in res.rallies:
        lines.append(f"  rally {r.rally_id} winner={r.winner_side}")
        for e in r.events:
            lines.append(
                f"    f{e.frame_idx:>5} {e.court_side} {e.skill}{e.evaluation} "
                f"trk={e.player_track_id} note={e.note}"
            )
    return "\n".join(lines)
