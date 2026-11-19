"""45-frame lookahead delayed-commit DataVolley skill state machine.

Contacts (``ContactEvent``) and the ballistic arc that follows each of them
(``BallisticSegment3D``) are pushed in frame order. A tentative skill is assigned from the
per-side touch count and 3D court geometry, but it is only *committed* (locked, final) once
``lookahead_frames`` (default 45 = 1.5 s) of subsequent evidence has been seen, so the
following retroactive rules can fire first:

1. **Setter dump** (``E -> A``): a 2nd touch whose ball crosses ``Y = 9.0 m``.
2. **Block coverage**: a block (``B``) contact near the net right after an opponent attack
   resets both sides' touch counters to 0, so the covering team gets 3 fresh touches.
3. **Freeball** (``A -> F``): a ball sent over the net slowly and on a high arc (no spike).
4. **Delayed kill / error**: a terminal ``D``/``R`` that loses the point back-propagates
   ``#`` to the attacker (or server); a segment that lands out or fails to clear the net
   with no further contact is an error (``=``).

An event whose follower contact lies inside its window additionally waits for the follower's
own window to elapse (the follower's terminal result decides the delayed kill), so a
committed event is always final.

All geometry is 3D court coordinates (side_a: Y < 9 m), never image coordinates.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

from pydantic import BaseModel, Field

from backend.brain.rotation_lattice import NET_Y_M, court_side_of, court_zone, opposite_side
from backend.schemas.rules_config import RuleProfile, RuleSetName, get_rule_profile
from backend.schemas.telemetry import (
    BallisticSegment3D,
    ContactEvent,
    LandingPoint3D,
    SkillCode,
    SkillEvent,
)

Side = Literal["side_a", "side_b"]
Evaluation = Literal["#", "+", "!", "-", "/", "="]
XYZ = tuple[float, float, float]

DEFAULT_SIDE_ROLES: dict[Side, Literal["home", "away"]] = {"side_a": "home", "side_b": "away"}


class FSMConfig(BaseModel):
    """Tunable geometry / kinematic thresholds for the skill classifier."""

    serve_zone_m: float = Field(default=3.0, gt=0.0, description="Max distance from a baseline.")
    block_zone_m: float = Field(default=1.2, gt=0.0, description="Net-zone half-width |Y - 9|.")
    block_max_gap_frames: int = Field(default=12, ge=1)
    freeball_max_speed_kmh: float = Field(default=55.0, gt=0.0)
    freeball_min_apex_above_net_m: float = Field(default=0.8, ge=0.0)
    max_touch_gap_frames: int = Field(default=65, ge=1, description="Max gap between consecutive rally touches.")
    rally_gap_frames: int = Field(default=150, ge=1, description="Gap (5 s) that splits two rallies.")
    dead_ball_frames: int = Field(default=75, ge=1, description="Ball-absence run that splits rallies.")
    sane_margin_m: float = Field(default=10.0, gt=0.0, description="Landings further outside the court are unreliable.")


# --------------------------------------------------------------------------- helpers
def match_segments(
    contacts: Sequence[ContactEvent], segments: Sequence[BallisticSegment3D]
) -> list[BallisticSegment3D | None]:
    """Pair each contact with the arc starting in ``[contact.frame, next_contact.frame)``."""
    ordered = sorted(segments, key=lambda s: s.start_frame)
    out: list[BallisticSegment3D | None] = []
    for i, c in enumerate(contacts):
        hi = contacts[i + 1].frame_idx if i + 1 < len(contacts) else math.inf
        out.append(next((s for s in ordered if c.frame_idx <= s.start_frame < hi), None))
    return out


def split_rallies(contacts: Sequence[ContactEvent], max_gap_frames: int = 90) -> list[list[int]]:
    """Group contact indices into rallies: a gap > ``max_gap_frames`` starts a new rally."""
    groups: list[list[int]] = []
    for i, c in enumerate(contacts):
        if groups and c.frame_idx - contacts[groups[-1][-1]].frame_idx <= max_gap_frames:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def usable_landing(seg: BallisticSegment3D | None, margin_m: float = 10.0) -> LandingPoint3D | None:
    """Landing point, or None if missing / absurdly far outside the court (bad extrapolation)."""
    if seg is None or seg.landing is None:
        return None
    x, y = seg.landing.x_m, seg.landing.y_m
    if not (-margin_m <= x <= 9.0 + margin_m and -margin_m <= y <= 18.0 + margin_m):
        return None
    return seg.landing


def apex_height_m(seg: BallisticSegment3D) -> float:
    """Highest point of the (gravity-only) arc."""
    z0, vz = seg.p0_m[2], seg.v0_mps[2]
    return z0 + (vz * vz) / (2.0 * seg.gravity_mps2) if vz > 0.0 else z0


@dataclass(frozen=True)
class _Item:
    contact: ContactEvent
    segment: BallisticSegment3D | None
    side: Side
    pos: XYZ | None


@dataclass(frozen=True)
class _Prev:
    skill: SkillCode
    side: Side
    frame: int
    pos: XYZ | None = None


@dataclass(frozen=True)
class _State:
    touches_a: int = 0
    touches_b: int = 0
    prev: _Prev | None = None

    def touches(self, side: Side) -> int:
        return self.touches_a if side == "side_a" else self.touches_b

    def with_touches(self, side: Side, n: int) -> _State:
        return replace(self, touches_a=n) if side == "side_a" else replace(self, touches_b=n)


@dataclass
class _Draft:
    item: _Item
    skill: SkillCode
    relabeled_from: SkillCode | None = None
    note: str | None = None
    evaluation: Evaluation = "!"
    outcome: Literal["win", "loss"] | None = None  # terminal result for this contact's team
    state_after: _State = field(default_factory=_State)


class DelayedCommitFSM:
    """Streaming skill classifier with a ``lookahead_frames`` delayed commit."""

    def __init__(
        self,
        rule_profile: RuleProfile | RuleSetName | str = RuleSetName.NCAA_WOMEN,
        *,
        lookahead_frames: int | None = None,
        rally_id: int = 1,
        jersey_by_track: Mapping[int, int] | None = None,
        side_roles: Mapping[Side, Literal["home", "away"]] | None = None,
        config: FSMConfig | None = None,
    ) -> None:
        self.rules = (
            rule_profile
            if isinstance(rule_profile, RuleProfile)
            else get_rule_profile(rule_profile)
        )
        self.lookahead = lookahead_frames or self.rules.lookahead_frames
        self.rally_id = rally_id
        self.jersey_by_track = dict(jersey_by_track or {})
        self.side_roles = dict(side_roles or DEFAULT_SIDE_ROLES)
        self.cfg = config or FSMConfig()
        self._pending: list[_Item] = []
        self._state = _State()
        self._committed: list[SkillEvent] = []
        self._winner: Side | None = None
        self._last_frame = -1

    # ------------------------------------------------------------------ public API
    @property
    def committed(self) -> list[SkillEvent]:
        return list(self._committed)

    @property
    def pending(self) -> list[SkillEvent]:
        """Tentative (``committed=False``) events still inside their lookahead window."""
        return self._build(self._run(), committed=False, offset=len(self._committed))

    @property
    def touch_counts(self) -> dict[Side, int]:
        """Per-side touch counters as of the last *committed* event."""
        return {"side_a": self._state.touches_a, "side_b": self._state.touches_b}

    @property
    def winner_side(self) -> Side | None:
        """Rally winner implied by the terminal contact (provisional until flushed)."""
        drafts = self._run()
        return self._winner_of(drafts[-1]) if drafts else self._winner

    def push(self, contact: ContactEvent, segment: BallisticSegment3D | None = None) -> None:
        """Add the next contact (frame order) with the arc that follows it."""
        if contact.frame_idx < self._last_frame:
            raise ValueError("contacts must be pushed in non-decreasing frame order")
        self._last_frame = contact.frame_idx
        pos = contact.anchor_xyz_m or (segment.p0_m if segment is not None else None)
        if contact.court_side is not None:
            side: Side = contact.court_side
        elif pos is not None:
            side = court_side_of(pos[1])
        elif self._pending:
            side = self._pending[-1].side
        else:
            side = self._state.prev.side if self._state.prev else "side_a"
        self._pending.append(_Item(contact, segment, side, pos))

    def advance(self, frame_idx: int) -> list[SkillEvent]:
        """Commit every event whose lookahead window has fully elapsed at ``frame_idx``."""
        return self._commit(lambda horizon: horizon <= frame_idx)

    def flush(self) -> list[SkillEvent]:
        """End of rally / stream: commit everything that is still pending."""
        return self._commit(lambda _h: True)

    def process_rally(
        self, contacts: Sequence[ContactEvent], segments: Sequence[BallisticSegment3D]
    ) -> list[SkillEvent]:
        """Convenience: stream a whole rally through the FSM and return committed events."""
        ordered = sorted(contacts, key=lambda c: c.frame_idx)
        for c, s in zip(ordered, match_segments(ordered, segments), strict=True):
            self.advance(c.frame_idx)
            self.push(c, s)
        self.flush()
        return self.committed

    # ------------------------------------------------------------------ commit logic
    def _horizon(self, items: list[_Item], i: int) -> int:
        has_segments = any(it.segment is not None for it in items)
        max_w = max(self.lookahead, self.cfg.max_touch_gap_frames)
        window = max_w if (self._committed or i > 0) and has_segments else self.lookahead
        h = items[i].contact.frame_idx + window
        if i + 1 < len(items) and items[i + 1].contact.frame_idx <= h:
            nxt_w = max_w if has_segments else self.lookahead
            h = max(h, items[i + 1].contact.frame_idx + nxt_w)
        return h

    def _commit(self, ready: object) -> list[SkillEvent]:
        drafts = self._run()
        n = 0
        while n < len(drafts) and ready(self._horizon(self._pending, n)):  # type: ignore[operator]
            n += 1
        if n == 0:
            return []
        events = self._build(drafts[:n], committed=True, offset=len(self._committed))
        self._committed.extend(events)
        self._state = drafts[n - 1].state_after
        del self._pending[:n]
        if not self._pending:
            self._winner = self._winner_of(drafts[n - 1])
        return events

    # ------------------------------------------------------------------ classification
    def _in_window(self, items: list[_Item], i: int) -> _Item | None:
        if i + 1 < len(items):
            nxt = items[i + 1]
            max_gap = max(self.lookahead, self.cfg.max_touch_gap_frames)
            if nxt.contact.frame_idx - items[i].contact.frame_idx <= max_gap:
                return nxt
        return None

    def _crosses_net(self, item: _Item, nxt: _Item | None) -> bool:
        seg = item.segment
        if nxt is not None:
            if nxt.side == item.side:
                return False
            gap = nxt.contact.frame_idx - item.contact.frame_idx
            return not (gap > 38 and seg is not None and seg.net_crossing is None)
        if seg is None:
            return False
        land = usable_landing(seg, self.cfg.sane_margin_m)
        if land is not None and court_side_of(land.y_m) != item.side:
            return True
        return seg.net_crossing is not None and seg.net_crossing.clears_net

    def _set_blocked_at_net(self, item: _Item, nxt: _Item | None) -> bool:
        """True when the opposite-side contact is a net block of a 3rd-touch attack, not a dump return.

        A genuine setter dump sends the ball over the net itself; if the 2nd touch's own arc never
        clears the net and the next opposite contact is a close-in net touch, the set stays ``E``.
        """
        if nxt is None or nxt.side == item.side or nxt.pos is None:
            return False
        gap = nxt.contact.frame_idx - item.contact.frame_idx
        if gap > 22 or abs(nxt.pos[1] - NET_Y_M) > self.cfg.block_zone_m:
            return False
        seg = item.segment
        return seg is not None and not (seg.net_crossing is not None and seg.net_crossing.clears_net)

    def _is_serve(self, item: _Item, nxt: _Item | None = None) -> bool:
        if item.pos is None:
            return True
        y = item.pos[1]
        dist_endline = min(y, 2 * NET_Y_M - y)
        if dist_endline <= self.cfg.serve_zone_m:
            return True
        # A jumping server's ground-projected feet shift forward into backcourt; accept backcourt
        # opening contacts when the very next contact is on the opposing side of the net.
        return dist_endline <= 5.2 and nxt is not None and nxt.side != item.side

    def _is_block(self, item: _Item, prev: _Prev | None) -> bool:
        if prev is None or prev.skill != "A" or prev.side == item.side or item.pos is None:
            return False
        gap = item.contact.frame_idx - prev.frame
        return gap <= self.cfg.block_max_gap_frames and abs(item.pos[1] - NET_Y_M) <= self.cfg.block_zone_m

    def _is_freeball(self, seg: BallisticSegment3D | None) -> bool:
        if seg is None:
            return False
        apex_ok = apex_height_m(seg) >= self.rules.net_height_m + self.cfg.freeball_min_apex_above_net_m
        return seg.initial_speed_kmh < self.cfg.freeball_max_speed_kmh and apex_ok

    def _classify(self, items: list[_Item], i: int, state: _State) -> _Draft:
        item, prev = items[i], state.prev
        side, other = item.side, opposite_side(item.side)
        nxt = self._in_window(items, i)
        skill: SkillCode
        note: str | None = None
        relabeled: SkillCode | None = None

        if prev is None and self._is_serve(item, nxt):
            skill = "S"
            state = state.with_touches(side, 0).with_touches(other, 0)
        elif prev is not None and prev.skill == "S" and side != prev.side:
            gap = item.contact.frame_idx - prev.frame
            setter_zone_late = (
                gap >= 55
                and item.pos is not None
                and abs(item.pos[1] - NET_Y_M) <= 2.2
                and item.pos[2] >= 1.8
            )
            if setter_zone_late:
                skill = "E"
                note = "missed_reception"
                state = state.with_touches(side, 2).with_touches(other, 0)
            else:
                skill = "R"
                state = state.with_touches(side, 1).with_touches(other, 0)
        elif self._is_block(item, prev):
            skill = "B"
            state = state.with_touches("side_a", 0).with_touches("side_b", 0)  # block coverage
        else:
            inferred_block_cover = (
                prev is not None
                and prev.side == side
                and prev.skill == "A"
                and state.touches(side) >= self.rules.max_touches_per_side
                and item.contact.frame_idx - prev.frame >= 22
                and (prev.pos is None or abs(prev.pos[1] - NET_Y_M) <= 2.5)
            )
            if inferred_block_cover:
                state = state.with_touches(side, 1).with_touches(other, 0)
            elif prev is not None and prev.side == side:
                state = state.with_touches(side, state.touches(side) + 1)
            else:
                state = state.with_touches(side, 1).with_touches(other, 0)
            n = state.touches(side)
            skill = "D" if n == 1 else "E" if n == 2 else "A"
            if prev is None:
                note = "no_serve_observed"
            if n > self.rules.max_touches_per_side:
                note = f"touch_{n}_exceeds_max"
            if inferred_block_cover or (prev is not None and prev.skill == "B" and n == 1):
                note = "block_coverage"
            crossed = self._crosses_net(item, nxt)
            if skill == "E" and crossed and not self._set_blocked_at_net(item, nxt):  # rule 1: setter dump
                skill, relabeled, note = "A", "E", "setter_dump"
            seg_crossed = (
                item.segment is not None
                and item.segment.net_crossing is not None
                and item.segment.net_crossing.clears_net
            )
            if (
                skill in ("A", "D")
                and crossed
                and (skill == "A" or seg_crossed)
                and self._is_freeball(item.segment)
            ):  # rule 3
                relabeled = relabeled or skill
                skill = "F"
                note = "freeball"
        state = replace(state, prev=_Prev(skill, side, item.contact.frame_idx, item.pos))
        return _Draft(item, skill, relabeled, note, state_after=state)

    def _outcome(self, d: _Draft, nxt: _Item | None) -> Literal["win", "loss"] | None:
        """Point result of a *terminal* contact (no further contact inside the window)."""
        if nxt is not None:
            return None
        seg, side = d.item.segment, d.item.side
        if seg is None:
            return "loss" if d.skill in ("D", "R", "E") else None
        land, cross = usable_landing(seg, self.cfg.sane_margin_m), seg.net_crossing
        if land is not None:
            if not land.is_in or court_side_of(land.y_m) == side:
                return "loss"  # out, or dropped on its own side
            return "win"
        if cross is not None:
            if not cross.clears_net or not cross.between_antennas:
                return "loss"
            return "win"
        if seg.landing is not None and not seg.landing.is_in and d.skill in ("D", "R", "E"):
            return "loss"
        return None

    def _run(self) -> list[_Draft]:
        items = self._pending
        drafts: list[_Draft] = []
        state = self._state
        for i in range(len(items)):
            d = self._classify(items, i, state)
            drafts.append(d)
            state = d.state_after
        for i, d in enumerate(drafts):
            nxt_item = self._in_window(items, i)
            d.outcome = self._outcome(d, nxt_item)
            d.evaluation = self._evaluate(d, nxt_item, drafts[i + 1] if nxt_item else None)
        for i, d in enumerate(drafts):  # rule 4: delayed kill back-propagation
            if i == 0 or d.outcome != "loss" or d.skill not in ("D", "R"):
                continue
            att = drafts[i - 1]
            if att.skill in ("A", "S") and att.item.side != d.item.side and att.evaluation != "=":
                att.evaluation, att.note = "#", "delayed_kill" if att.skill == "A" else "ace"
        return drafts

    def _evaluate(self, d: _Draft, nxt: _Item | None, nxt_draft: _Draft | None) -> Evaluation:
        if d.outcome == "loss":
            return "="  # rule 4: out / net / dropped on own side
        if d.outcome == "win":
            return "#" if d.skill in ("S", "A", "B") else "+"
        if d.skill == "A" and nxt_draft is not None and nxt_draft.skill == "B":
            return "/"  # blocked
        if d.skill in ("R", "D") and nxt is not None:
            if nxt.side != d.item.side:
                return "/"  # overpass
            if nxt.pos is not None:
                dist = abs(nxt.pos[1] - NET_Y_M)
                if dist <= 2.0 and 3.0 <= nxt.pos[0] <= 6.0:
                    return "#"
                return "+" if dist <= 3.5 else "!" if dist <= 6.0 else "-"
        return "!"

    def _winner_of(self, d: _Draft) -> Side | None:
        if d.outcome == "win":
            return d.item.side
        if d.outcome == "loss":
            return opposite_side(d.item.side)
        return None

    # ------------------------------------------------------------------ event construction
    def _build(self, drafts: list[_Draft], *, committed: bool, offset: int) -> list[SkillEvent]:
        out: list[SkillEvent] = []
        for k, d in enumerate(drafts):
            it, seg = d.item, d.item.segment
            nxt = self._in_window(self._pending, k)
            end: XYZ | None = None
            land = usable_landing(seg, self.cfg.sane_margin_m)
            if land is not None:
                end = (land.x_m, land.y_m, 0.0)
            elif nxt is not None:
                end = nxt.pos
            tid = it.contact.player_track_id
            out.append(
                SkillEvent(
                    event_id=f"R{self.rally_id:03d}-E{offset + k + 1:03d}",
                    frame_idx=it.contact.frame_idx,
                    timestamp_s=it.contact.timestamp_s,
                    court_side=it.side,
                    team_role=self.side_roles.get(it.side),
                    player_track_id=tid,
                    jersey_number=self.jersey_by_track.get(tid) if tid is not None else None,
                    skill=d.skill,
                    evaluation=d.evaluation,
                    start_zone=None if it.pos is None else court_zone(it.pos[0], it.pos[1]),
                    end_zone=None if end is None else court_zone(end[0], end[1]),
                    start_xyz_m=it.pos,
                    end_xyz_m=end,
                    speed_kmh=None if seg is None else seg.initial_speed_kmh,
                    committed=committed,
                    relabeled_from=d.relabeled_from,
                    note=d.note,
                )
            )
        return out
