"""Volleyball competition rule profiles for 3D geometry and state machine calibration."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

SwitchMode = Literal["auto", "every_set", "after_set_2", "never"]
ResolvedSwitch = Literal["every_set", "after_set_2", "never", "either"]


class RuleSetName(str, Enum):
    NCAA_WOMEN = "NCAA_WOMEN"
    NCAA_MEN = "NCAA_MEN"
    FIVB_WOMEN = "FIVB_WOMEN"
    FIVB_MEN = "FIVB_MEN"
    FIVB = "FIVB"


class SetRules(BaseModel):
    """Set-win and side-switch rules of a competition ruleset."""

    best_of: int = Field(default=5, ge=1)
    set_points: int = Field(default=25, ge=1)
    deciding_set_points: int = Field(default=15, ge=1)
    win_by: int = Field(default=2, ge=1)
    default_switch: ResolvedSwitch = "every_set"
    deciding_switch_points: int | None = Field(
        default=None, description="Points at which teams switch mid-deciding-set (None = never)."
    )

    def is_deciding(self, set_no: int) -> bool:
        return set_no >= self.best_of

    def points_for(self, set_no: int) -> int:
        return self.deciding_set_points if self.is_deciding(set_no) else self.set_points

    def is_set_won(self, score_a: int, score_b: int, set_no: int) -> bool:
        hi, lo = max(score_a, score_b), min(score_a, score_b)
        return hi >= self.points_for(set_no) and hi - lo >= self.win_by


class RuleProfile(BaseModel):
    """Typed competition ruleset parameters used by perception, 3D physics, and FSM."""

    name: RuleSetName
    net_height_m: float = Field(..., gt=0.0, description="Official top-of-net height in meters.")
    antenna_top_height_m: float = Field(
        ..., gt=0.0, description="Top of antenna height above floor in meters (net + 0.80m)."
    )
    court_width_m: float = Field(default=9.0, gt=0.0)
    court_length_m: float = Field(default=18.0, gt=0.0)
    attack_line_distance_m: float = Field(default=3.0, gt=0.0)
    max_touches_per_side: int = Field(default=3, ge=1)
    block_counts_as_touch: bool = Field(default=False)
    lookahead_frames: int = Field(
        default=45, ge=1, description="Delayed-commit FSM lookahead window (default 45 frames / 1.5s at 30fps)."
    )
    gravity_mps2: float = Field(default=9.80665, gt=0.0)
    sets: SetRules = Field(default_factory=SetRules)


_NCAA_WOMEN_SETS = SetRules(default_switch="after_set_2", deciding_switch_points=None)
_FIVB_SETS = SetRules(default_switch="every_set", deciding_switch_points=8)
# NCAA men: USAV no-switch default, or Rule 18.2.1.2 (every set + 8 in set 5) when invoked.
_NCAA_MEN_SETS = SetRules(default_switch="either", deciding_switch_points=8)


RULE_PROFILES: dict[RuleSetName, RuleProfile] = {
    RuleSetName.NCAA_WOMEN: RuleProfile(
        name=RuleSetName.NCAA_WOMEN,
        net_height_m=2.24,
        antenna_top_height_m=3.04,
        sets=_NCAA_WOMEN_SETS,
    ),
    RuleSetName.NCAA_MEN: RuleProfile(
        name=RuleSetName.NCAA_MEN,
        net_height_m=2.43,
        antenna_top_height_m=3.23,
        sets=_NCAA_MEN_SETS,
    ),
    RuleSetName.FIVB_WOMEN: RuleProfile(
        name=RuleSetName.FIVB_WOMEN,
        net_height_m=2.24,
        antenna_top_height_m=3.04,
        sets=_FIVB_SETS,
    ),
    RuleSetName.FIVB_MEN: RuleProfile(
        name=RuleSetName.FIVB_MEN,
        net_height_m=2.43,
        antenna_top_height_m=3.23,
        sets=_FIVB_SETS,
    ),
    RuleSetName.FIVB: RuleProfile(
        name=RuleSetName.FIVB,
        net_height_m=2.43,
        antenna_top_height_m=3.23,
        sets=_FIVB_SETS,
    ),
}


def get_rule_profile(name: RuleSetName | str) -> RuleProfile:
    """Return the RuleProfile preset for a given RuleSetName."""
    key = name if isinstance(name, RuleSetName) else RuleSetName(name)
    return RULE_PROFILES[key]


def resolve_switch_mode(rules: RuleProfile, mode: SwitchMode = "auto") -> ResolvedSwitch:
    """``"auto"`` -> the profile's default (may be ``"either"``); otherwise an explicit override."""
    return rules.sets.default_switch if mode == "auto" else mode
