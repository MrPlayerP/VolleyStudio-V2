"""3D court-coordinate zone lattice and rotation tracking (P1-P6 side-out rotation).

Everything here works in 3D court coordinates (X in [0, 9], Y in [0, 18], net at Y = 9) and
never in image coordinates, so endline and sideline cameras give identical zones.

Zone layout (DataVolley standard 1-6), as seen by the team *facing the net*::

    net ----------------------------
        4 (front L) | 3 (front C) | 2 (front R)      distance from net < 3 m
        5 (back  L) | 6 (back  C) | 1 (back  R)      distance from net >= 3 m

``side_a`` (Y < 9) faces +Y, so its right-hand side is +X; ``side_b`` (Y >= 9) faces -Y, so
its right-hand side is -X (the lattice is mirrored).
"""

from __future__ import annotations

from typing import Literal

from backend.schemas.telemetry import RotationState

NET_Y_M = 9.0
COURT_W_M = 9.0
COURT_L_M = 18.0
FRONT_ROW_DEPTH_M = 3.0

Side = Literal["side_a", "side_b"]

_FRONT = (4, 3, 2)  # left -> right
_BACK = (5, 6, 1)


def court_side_of(y_m: float) -> Side:
    """Team side from 3D court Y: ``side_a`` if Y < 9.0 else ``side_b``."""
    return "side_a" if y_m < NET_Y_M else "side_b"


def opposite_side(side: Side) -> Side:
    return "side_b" if side == "side_a" else "side_a"


def court_zone(x_m: float, y_m: float) -> int:
    """DataVolley zone (1-6) of a 3D court point, from the viewpoint of the team owning it."""
    x = min(max(x_m, 0.0), COURT_W_M)
    y = min(max(y_m, 0.0), COURT_L_M)
    side = court_side_of(y)
    depth = abs(y - NET_Y_M)
    col = min(int(x / (COURT_W_M / 3.0)), 2)  # 0 -> low X, 2 -> high X
    if side == "side_b":
        col = 2 - col  # mirror: facing -Y, right-hand is -X
    row = _FRONT if depth < FRONT_ROW_DEPTH_M else _BACK
    return row[col]


def zone_subcell(x_m: float, y_m: float) -> str:
    """DataVolley end sub-zone letter A-D (quadrant of the zone cell, team viewpoint).

    A = near net / left, B = near net / right, C = far from net / left, D = far / right.
    """
    x = min(max(x_m, 0.0), COURT_W_M)
    y = min(max(y_m, 0.0), COURT_L_M)
    side = court_side_of(y)
    depth = abs(y - NET_Y_M)
    deep = depth >= (FRONT_ROW_DEPTH_M / 2.0 if depth < FRONT_ROW_DEPTH_M else 6.0)
    frac_x = (x % (COURT_W_M / 3.0)) / (COURT_W_M / 3.0)
    right = frac_x >= 0.5 if side == "side_a" else frac_x < 0.5
    return ("D" if right else "C") if deep else ("B" if right else "A")


def advance_rotation(rot: int) -> int:
    """Next rotation position: ``(rot % 6) + 1``."""
    return (rot % 6) + 1


class RotationTracker:
    """Tracks :class:`RotationState` across rallies (side-out rotation + running score)."""

    def __init__(
        self,
        *,
        serving_side: Side = "side_a",
        side_a_rot: int = 1,
        side_b_rot: int = 1,
        rally_number: int = 1,
        score_a: int = 0,
        score_b: int = 0,
        set_number: int = 1,
        home_side: Side = "side_a",
    ) -> None:
        self._state = RotationState(
            side_a_rot=side_a_rot,
            side_b_rot=side_b_rot,
            serving_side=serving_side,
            rally_number=rally_number,
            score_a=score_a,
            score_b=score_b,
            set_number=set_number,
            home_side=home_side,
        )

    @property
    def state(self) -> RotationState:
        """State at the start of the upcoming (not yet finished) rally."""
        return self._state

    def set_serving_side(self, side: Side) -> RotationState:
        """Override the server for the current rally (e.g. observed from the first serve)."""
        self._state = self._state.model_copy(update={"serving_side": side})
        return self._state

    def swap_sides(self) -> RotationState:
        """Teams changed ends: every number follows its team to the other court side."""
        s = self._state
        self._state = s.model_copy(
            update={
                "side_a_rot": s.side_b_rot,
                "side_b_rot": s.side_a_rot,
                "score_a": s.score_b,
                "score_b": s.score_a,
                "serving_side": opposite_side(s.serving_side),
                "home_side": opposite_side(s.home_side),
            }
        )
        return self._state

    def start_new_set(self, set_number: int) -> RotationState:
        """New set: 0-0 and both rotations back to 1 (set lineups are unknown)."""
        self._state = self._state.model_copy(
            update={
                "set_number": set_number,
                "score_a": 0,
                "score_b": 0,
                "side_a_rot": 1,
                "side_b_rot": 1,
            }
        )
        return self._state

    def end_rally(self, winner: Side | None) -> RotationState:
        """Finish the current rally and return the state for the next one.

        Rally winner scores a point. If the *receiving* side wins (side-out) it becomes the
        serving side and its rotation advances ``(rot % 6) + 1``; if the server wins nothing
        rotates. ``winner=None`` (unknown) only advances the rally counter.
        """
        s = self._state
        upd: dict[str, object] = {"rally_number": s.rally_number + 1}
        if winner is not None:
            if winner == "side_a":
                upd["score_a"] = s.score_a + 1
            else:
                upd["score_b"] = s.score_b + 1
            if winner != s.serving_side:
                key = "side_a_rot" if winner == "side_a" else "side_b_rot"
                upd[key] = advance_rotation(getattr(s, key))
                upd["serving_side"] = winner
        self._state = s.model_copy(update=upd)
        return self._state
