"""Match-level state: kit-colour team continuity, set boundaries and side switches.

Pure logic (Pydantic in/out, no model imports). Scores and rotations are stored per *court
side* (``side_a`` = Y < 9 m) inside :class:`RotationState`; ``home_side`` says which side the
home team currently occupies. A side swap exchanges every per-side number and flips
``home_side`` so each figure keeps following its team.

Set boundaries come primarily from set-win conditions (25+/15+ with a 2-point lead). A
``torso_lab`` side swap is only a *fallback* set boundary, and only where the active rules
expect a set-break switch; it never splits the deciding set (an 8-point switch there only
remaps roles).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np
from pydantic import BaseModel

from backend.brain.rotation_lattice import RotationTracker, Side, opposite_side
from backend.schemas.rules_config import (
    ResolvedSwitch,
    RuleProfile,
    SwitchMode,
    resolve_switch_mode,
)
from backend.schemas.telemetry import PlayerPose, RotationState, TrackedPerson

Lab = tuple[float, float, float]


# --------------------------------------------------------------------------- kit colours
class SideKitColors(BaseModel):
    """Median torso LAB colour of the players standing on each court side (None = unknown)."""

    side_a: Lab | None = None
    side_b: Lab | None = None
    n_a: int = 0
    n_b: int = 0


class KitObservation(BaseModel):
    """Did the teams change court sides relative to the previous rally?

    ``swapped`` is ``True``/``False`` only when the colour evidence is decisive, else ``None``.
    """

    swapped: bool | None = None
    delta_direct: float | None = None
    delta_swapped: float | None = None


def delta_e(a: Lab, b: Lab) -> float:
    """CIE76 colour difference. OpenCV 8-bit LAB (L, a, b in 0-255) is rescaled to CIE units."""
    dl = (a[0] - b[0]) * 100.0 / 255.0
    return math.sqrt(dl**2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def side_kit_colors(
    persons: Mapping[int, Sequence[TrackedPerson]],
    poses: Mapping[int, Sequence[PlayerPose]],
    lo: int,
    hi: int,
    *,
    step: int = 5,
    min_samples: int = 6,
) -> SideKitColors:
    """Median torso colour per court side over frames ``[lo, hi]`` (sampled every ``step``)."""
    samples: dict[Side, list[Lab]] = {"side_a": [], "side_b": []}
    for f in range(lo, hi + 1, step):
        side_of = {
            p.track_id: p.court_side
            for p in persons.get(f, ())
            if p.is_on_court and p.court_side is not None
        }
        seen: set[int] = set()
        for pose in poses.get(f, ()):
            side = side_of.get(pose.track_id)
            if side is not None and pose.torso_lab_color is not None:
                samples[side].append(pose.torso_lab_color)
                seen.add(pose.track_id)
        for p in persons.get(f, ()):
            if p.track_id in side_of and p.track_id not in seen and p.torso_lab is not None:
                samples[side_of[p.track_id]].append(p.torso_lab)

    def med(vals: list[Lab]) -> Lab | None:
        if len(vals) < min_samples:
            return None
        m = np.median(np.asarray(vals, dtype=float), axis=0)
        return (float(m[0]), float(m[1]), float(m[2]))

    return SideKitColors(
        side_a=med(samples["side_a"]),
        side_b=med(samples["side_b"]),
        n_a=len(samples["side_a"]),
        n_b=len(samples["side_b"]),
    )


class TeamColorTracker:
    """Detects side swaps by comparing per-side kit colours rally to rally."""

    def __init__(
        self, *, min_separation: float = 12.0, min_margin: float = 8.0, ema: float = 0.5
    ) -> None:
        self.min_separation = min_separation
        self.min_margin = min_margin
        self.ema = ema
        self._ref_a: Lab | None = None
        self._ref_b: Lab | None = None

    def observe(self, colors: SideKitColors | None) -> KitObservation:
        if colors is None or colors.side_a is None or colors.side_b is None:
            return KitObservation()
        a, b = colors.side_a, colors.side_b
        if self._ref_a is None or self._ref_b is None:
            self._ref_a, self._ref_b = a, b  # first rally only sets the references
            return KitObservation()
        if delta_e(self._ref_a, self._ref_b) < self.min_separation:
            self._ref_a, self._ref_b = a, b
            return KitObservation()  # the two kits are not distinguishable
        direct = delta_e(a, self._ref_a) + delta_e(b, self._ref_b)
        swapped = delta_e(a, self._ref_b) + delta_e(b, self._ref_a)
        swapped_flag: bool | None = None
        if swapped + self.min_margin <= direct:
            swapped_flag = True
        elif direct + self.min_margin <= swapped:
            swapped_flag = False
        if swapped_flag is True:
            self._ref_a, self._ref_b = a, b
        elif swapped_flag is False:
            k = self.ema
            self._ref_a = _blend(self._ref_a, a, k)
            self._ref_b = _blend(self._ref_b, b, k)
        return KitObservation(swapped=swapped_flag, delta_direct=direct, delta_swapped=swapped)


def _blend(old: Lab, new: Lab, k: float) -> Lab:
    return (
        old[0] * (1 - k) + new[0] * k,
        old[1] * (1 - k) + new[1] * k,
        old[2] * (1 - k) + new[2] * k,
    )


# --------------------------------------------------------------------------- set / side logic
class SetResult(BaseModel):
    set_number: int
    home_points: int
    away_points: int
    complete: bool = True


def expects_switch_after(mode: ResolvedSwitch, set_no: int) -> bool | None:
    """Do the rules switch sides after ``set_no``? ``None`` = unknown (NCAA men's ``either``)."""
    if mode == "every_set":
        return True
    if mode == "after_set_2":
        return set_no == 2
    if mode == "never":
        return False
    return None


class MatchTracker:
    """Rotation + score + set number + home/away side tracking across a whole match."""

    def __init__(
        self,
        rules: RuleProfile,
        *,
        switch_mode: SwitchMode = "auto",
        starting_set_number: int = 1,
        serving_side: Side = "side_a",
    ) -> None:
        self.rules = rules
        self.mode: ResolvedSwitch = resolve_switch_mode(rules, switch_mode)
        self.tracker = RotationTracker(serving_side=serving_side, set_number=starting_set_number)
        self.set_results: list[SetResult] = []
        self.sets_won = {"home": 0, "away": 0}
        self.match_over = False
        self._break_after: int | None = None  # set that just ended by score
        self._mid_switch_done = False

    @property
    def state(self) -> RotationState:
        return self.tracker.state

    def set_serving_side(self, side: Side) -> RotationState:
        return self.tracker.set_serving_side(side)

    # ------------------------------------------------------------------ helpers
    def _points(self, side: Side) -> int:
        s = self.state
        return s.score_a if side == "side_a" else s.score_b

    def _home_away_points(self) -> tuple[int, int]:
        h = self.state.home_side
        return self._points(h), self._points(opposite_side(h))

    def _record_set(self, *, complete: bool) -> None:
        home, away = self._home_away_points()
        self.set_results.append(
            SetResult(
                set_number=self.state.set_number,
                home_points=home,
                away_points=away,
                complete=complete,
            )
        )

    def _lock(self, swapped: bool) -> None:
        if self.mode == "either":
            self.mode = "every_set" if swapped else "never"

    # ------------------------------------------------------------------ rally boundaries
    def begin_rally(self, kit: KitObservation | None = None) -> RotationState:
        """Apply set-break / side-swap logic before a rally and return its starting state."""
        swapped = kit.swapped if kit is not None else None
        sets = self.rules.sets
        s = self.state

        if self._break_after is not None:
            prev, self._break_after = self._break_after, None
            if swapped is True:
                self._lock(True)
                self.tracker.swap_sides()
            elif swapped is False:
                self._lock(False)
            elif expects_switch_after(self.mode, prev):
                self.tracker.swap_sides()  # rules say switch, no colour evidence either way
            return self.state

        if sets.is_deciding(s.set_number):
            lead = max(s.score_a, s.score_b)
            if swapped is True:
                self._mid_switch_done = True
                self.tracker.swap_sides()  # remap only; the deciding set is never split
            elif (
                not self._mid_switch_done
                and sets.deciding_switch_points is not None
                and lead >= sets.deciding_switch_points
            ):
                self._mid_switch_done = True
                if swapped is None and self.mode == "every_set":
                    self.tracker.swap_sides()
            return self.state

        if swapped is True:
            expected = expects_switch_after(self.mode, s.set_number)
            if expected is None:  # NCAA men: a mid-set swap reveals Rule 18.2.1.2
                self._lock(True)
                expected = True
            if expected and not self.match_over:
                self._record_set(complete=False)  # missed the set end: fallback new set
                self.tracker.start_new_set(s.set_number + 1)
            self.tracker.swap_sides()
        return self.state

    def end_rally(self, winner: Side | None) -> RotationState:
        """Score the rally (side-out rotation) and close the set if its win condition is met."""
        st = self.tracker.end_rally(winner)
        if winner is None or self.match_over:
            return st
        if not self.rules.sets.is_set_won(st.score_a, st.score_b, st.set_number):
            return st
        self._record_set(complete=True)
        home, away = self._home_away_points()
        self.sets_won["home" if home > away else "away"] += 1
        need = self.rules.sets.best_of // 2 + 1
        if max(self.sets_won.values()) >= need or self.rules.sets.is_deciding(st.set_number):
            self.match_over = True
            return st
        self._break_after = st.set_number
        self._mid_switch_done = False
        return self.tracker.start_new_set(st.set_number + 1)


Role = Literal["home", "away"]


def side_roles_for(home_side: Side) -> dict[Side, Role]:
    return {home_side: "home", opposite_side(home_side): "away"}
