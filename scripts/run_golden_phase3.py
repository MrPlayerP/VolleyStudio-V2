"""End-to-end run: video -> perception -> rallies/sets -> 3D arcs -> FSM -> .dvw + HUD mp4.

Single rally (the golden clip) or a whole match video; rallies are split automatically.

Usage::

    uv run python scripts/run_golden_phase3.py [--video data/golden_rally.mp4] \
        [--court-config config/court_endline.json] [--cache /tmp/golden_perception.pkl] \
        [--rules NCAA_WOMEN|NCAA_MEN|FIVB] [--switch-sides-mode auto|every_set|after_set_2|never] \
        [--starting-set-number 1] [--rally-gap-frames 150] \
        [--home-roster home.json] [--away-roster away.json]

Roster files are JSON objects mapping jersey number to name, e.g. ``{"7": "Jane Doe"}``.

Writes ``<video stem>_hud.mp4`` and ``<video stem>.dvw`` next to the video and prints every
committed SkillEvent. ``--cache`` stores the (slow) perception stage so the brain / exporter
stages can be re-run quickly.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.pipeline.runner import (
    PipelineCallbacks,
    default_cache_path,
    perceive,
    refresh_cached_ball_and_persons,
    run_pipeline,
)
from backend.schemas.api import MatchMetadata
from backend.schemas.rules_config import RuleSetName, get_rule_profile

__all__ = ["main", "perceive", "refresh_cached_ball_and_persons"]


def _load_roster(path: Path | None) -> dict[int, str]:
    if path is None:
        return {}
    return {int(k): str(v) for k, v in json.loads(path.read_text()).items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, default=ROOT / "data/golden_rally.mp4")
    ap.add_argument("--court-config", type=Path, default=ROOT / "config/court_endline.json")
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--rules", default="NCAA_WOMEN")
    ap.add_argument("--starting-server-jersey", type=int, default=None)
    ap.add_argument("--home-team", default="Side A (home)")
    ap.add_argument("--away-team", default="Side B (away)")
    ap.add_argument("--home-roster", type=Path, default=None, help='JSON {"7": "Jane Doe"}')
    ap.add_argument("--away-roster", type=Path, default=None, help='JSON {"12": "Kim Park"}')
    ap.add_argument(
        "--switch-sides-mode",
        choices=["auto", "every_set", "after_set_2", "never"],
        default="auto",
    )
    ap.add_argument("--starting-set-number", type=int, default=1)
    ap.add_argument("--rally-gap-frames", type=int, default=None)
    ap.add_argument("--ball-model", choices=["fast", "v4c"], default="fast")
    ap.add_argument("--person-model", choices=["small", "large"], default="small")
    ap.add_argument("--contact-engine", choices=["legacy", "unified"], default="legacy")
    args = ap.parse_args()

    rules = get_rule_profile(RuleSetName(args.rules))
    cache = args.cache or default_cache_path(
        args.video, args.court_config, rules.name.value, person_model=args.person_model
    )

    def progress(stage: str, i: int, total: int | None) -> None:
        if stage == "perception" and i % 50 == 0:
            print(f"  perception frame {i}", flush=True)

    result = run_pipeline(
        video=args.video,
        court_config=args.court_config,
        rules=rules,
        metadata=MatchMetadata(
            home_team=args.home_team,
            away_team=args.away_team,
            starting_server_jersey=args.starting_server_jersey,
            home_roster=_load_roster(args.home_roster),
            away_roster=_load_roster(args.away_roster),
            switch_sides_mode=args.switch_sides_mode,
            starting_set_number=args.starting_set_number,
        ),
        dvw_path=args.video.with_suffix(".dvw"),
        hud_path=args.video.with_name(args.video.stem + "_hud.mp4"),
        cache=cache,
        rally_gap_frames=args.rally_gap_frames,
        ball_model=args.ball_model,
        person_model=args.person_model,
        contact_engine=args.contact_engine,
        callbacks=PipelineCallbacks(on_progress=progress, log=print),
    )

    print("\nCommitted SkillEvents")
    for r in result.rallies:
        print(f"-- rally {r.rally_id} winner={r.winner_side} rotation={r.rotation.model_dump()}")
        for e in r.events:
            xyz = None if e.start_xyz_m is None else tuple(round(v, 1) for v in e.start_xyz_m)
            end = None if e.end_xyz_m is None else tuple(round(v, 1) for v in e.end_xyz_m)
            spd = None if e.speed_kmh is None else round(e.speed_kmh)
            print(f"  {e.event_id} f{e.frame_idx:>3} t={e.timestamp_s:5.2f}s {e.court_side} "
                  f"trk={e.player_track_id} #{e.jersey_number} {e.skill}{e.evaluation} "
                  f"zone {e.start_zone}->{e.end_zone} spd={spd}km/h "
                  f"from={e.relabeled_from} note={e.note} start={xyz} end={end} "
                  f"committed={e.committed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
