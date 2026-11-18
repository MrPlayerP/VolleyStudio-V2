"""DataVolley (.dvw) match scouting file exporter.

Writes the ``[3DATAVOLLEYSCOUT]``, ``[3MATCH]``, ``[3TEAMS]``, ``[3MORE]``, ``[3COMMENTS]``,
``[3SET]``, ``[3PLAYERS-H]``, ``[3PLAYERS-V]`` and ``[3SCOUT]`` sections (plus the empty
attack-combination / setter-call / winning-symbol / reserve sections DataVolley expects) and
validates the result with ``datavolley.load_dvw`` (``openvolley-pydatavolley``).

Scout code layout (17 chars)::

    *19SH+~~~78A~~~00
    |||||| |  ||| |
    ||||||  \\ ||+- end sub-zone (A-D, ``~`` unknown)
    ||||||   \\|+-- end zone      (1-6)
    |||||+--- eval  | start zone (1-6)
    ||||+---- type (H for S/R/A, ``~`` otherwise)
    |||+----- skill (S R E A B D F)
    ||+------ player number (00 = unknown)
    |+------- (2 digits)  team: ``*`` home, ``a`` away
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path

import datavolley
from pydantic import BaseModel, Field

from backend.brain.rotation_lattice import zone_subcell
from backend.schemas.telemetry import RallyTelemetry, SkillEvent

NO_COORD = "-1-1"
WINNING_SYMBOLS = "=~~~#~~~=~~~~~~~=/~~#~~~=/~~#~~~~~~~~~~~=/~~~~~~=~~~~~~~"
N_SETS = 5
MAX_PLAYER_NUMBER = 99


class DvwValidation(BaseModel):
    """Result of re-loading a written ``.dvw`` with ``datavolley.load_dvw``."""

    path: str
    n_plays: int = Field(..., ge=0)
    n_skill_plays: int = Field(..., ge=0)
    home_team: str | None = None
    away_team: str | None = None
    issues: list[str] = Field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues and self.n_plays > 0


# --------------------------------------------------------------------------- encoding helpers
def xyz_to_dv_index(xyz: tuple[float, float, float] | None) -> str:
    """3D court point (X in [0, 9], Y in [0, 18]) -> DataVolley 4-digit coordinate index."""
    if xyz is None:
        return NO_COORD
    x = 0.5 + min(max(xyz[0], 0.0), 9.0) / 3.0
    y = 0.5 + min(max(xyz[1], 0.0), 18.0) / 3.0
    i = round(10.5 + 80.0 * (x - 0.5) / 3.0)
    j = round(10.5 + 81.0 * (y - 0.5) / 6.0)
    return f"{min(max((j - 1) * 100 + i, 1), 10100):04d}"


def _role(ev: SkillEvent) -> str:
    return ev.team_role or ("home" if ev.court_side == "side_a" else "away")


def event_code(ev: SkillEvent) -> str:
    """17-character DataVolley scout code for a committed :class:`SkillEvent`."""
    team = "*" if _role(ev) == "home" else "a"
    player = f"{min(max(ev.jersey_number or 0, 0), MAX_PLAYER_NUMBER):02d}"
    typ = "H" if ev.skill in ("S", "R", "A") else "~"
    sz = "~" if ev.start_zone is None else str(ev.start_zone)
    ez = "~" if ev.end_zone is None else str(ev.end_zone)
    sub = "~" if ev.end_xyz_m is None else zone_subcell(ev.end_xyz_m[0], ev.end_xyz_m[1])
    return f"{team}{player}{ev.skill}{typ}{ev.evaluation}~~~{sz}{ez}{sub}~~~00"


def _roster(numbers: set[int], named: Mapping[int, str] | None = None) -> list[int]:
    """Six starters: observed jerseys (ascending), then named-roster numbers, then filler.

    When a named roster is supplied, observed numbers outside it are treated as OCR noise for
    the starting six (they are still listed as players).
    """
    named = named or {}
    pool = {n for n in numbers if n in named} if named else set(numbers)
    roster = sorted(n for n in pool if 1 <= n <= MAX_PLAYER_NUMBER)[:6]
    roster += [n for n in sorted(named) if n not in roster][: 6 - len(roster)]
    filler = (n for n in range(1, MAX_PLAYER_NUMBER + 1) if n not in roster)
    while len(roster) < 6:
        roster.append(next(filler))
    return roster


def _lineup(roster: Sequence[int], rot: int) -> list[int]:
    """Players in P1..P6 at rotation ``rot`` (rot 1 = roster order; each rotation shifts one)."""
    return [roster[(i + rot - 1) % 6] for i in range(6)]


def _setter_zone(rot: int) -> int:
    """Court position of ``roster[0]`` (the nominal setter) at rotation ``rot``."""
    return ((1 - rot) % 6) + 1


def _split_name(full: str) -> tuple[str, str]:
    """``"Jane van Doe"`` -> (last ``"Doe"``, first ``"Jane van"``)."""
    parts = full.split()
    return (parts[-1], " ".join(parts[:-1])) if parts else ("", "")


def _player_lines(
    team_idx: int,
    roster: Sequence[int],
    observed: set[int],
    name: str,
    names: Mapping[int, str] | None = None,
) -> list[str]:
    names = names or {}
    numbers = sorted({0, *roster, *observed, *names})
    lines = []
    for idx, num in enumerate(numbers, start=1):
        start_pos = str(roster.index(num) + 1) if num in roster else ""
        if num in names:
            last, first = _split_name(names[num])
            label, first_name = last, first
        else:
            label = "Unknown" if num == 0 else f"Player{num}"
            first_name = name
        lines.append(
            ";".join(
                [str(team_idx), str(num), str(idx), start_pos, "", "", "", "", str(-(1000 * (team_idx + 1) + num)),
                 label, first_name, label, "", "", "False", "", "", ""]
            )
        )
    return lines


def _scout_line(
    code: str,
    *,
    start: str = "",
    end: str = "",
    mid: str = "",
    set_no: int,
    home_setter: int,
    away_setter: int,
    video_s: int,
    home_lineup: Sequence[int],
    away_lineup: Sequence[int],
) -> str:
    parts = [code, "", "", "", start, mid, end, "", str(set_no), str(home_setter), str(away_setter),
             "1", str(video_s), "", *map(str, home_lineup), *map(str, away_lineup), ""]
    return ";".join(parts)


# --------------------------------------------------------------------------- writer
def write_dvw(
    rallies: Sequence[RallyTelemetry],
    path: str | Path,
    *,
    home_name: str = "Home",
    away_name: str = "Away",
    match_date: datetime | None = None,
    set_number: int | None = None,
    comment: str | None = None,
    home_roster: Mapping[int, str] | None = None,
    away_roster: Mapping[int, str] | None = None,
) -> Path:
    """Write ``rallies`` (committed events only) to a DataVolley ``.dvw`` file.

    Set numbers come from each rally's ``rotation.set_number`` (``set_number`` overrides the
    first set's number for rallies that carry no set info); home/away roles follow
    ``rotation.home_side`` unless the events say otherwise. ``home_roster``/``away_roster`` map
    jersey number -> name for ``[3PLAYERS-H]`` / ``[3PLAYERS-V]``.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    when = match_date or datetime.now()
    source = rallies[0].source_video if rallies else ""

    observed: dict[str, set[int]] = defaultdict(set)
    for r in rallies:
        for ev in r.events:
            if ev.jersey_number:
                observed[_role(ev)].add(ev.jersey_number)
    named = {"home": dict(home_roster or {}), "away": dict(away_roster or {})}
    roster = {
        "home": _roster(observed["home"], named["home"]),
        "away": _roster(observed["away"], named["away"]),
    }

    # side -> role per rally (events carry it; default side_a = home)
    def roles_of(r: RallyTelemetry) -> dict[str, str]:
        hs = r.rotation.home_side
        m = {"side_a": "home", "side_b": "away"} if hs == "side_a" else {
            "side_a": "away", "side_b": "home"}
        for ev in r.events:
            m[ev.court_side] = _role(ev)
            m["side_b" if ev.court_side == "side_a" else "side_a"] = (
                "away" if _role(ev) == "home" else "home"
            )
        return m

    score = {"home": 0, "away": 0}
    scout: list[str] = []
    set_final: dict[int, tuple[int, int]] = {}
    prev_set: int | None = None
    prev_end: tuple[Callable[..., str], int] | None = None
    for n, r in enumerate(rallies):
        roles = roles_of(r)
        set_no = min(max(r.rotation.set_number if set_number is None else set_number, 1), N_SETS)
        rot = {roles["side_a"]: r.rotation.side_a_rot, roles["side_b"]: r.rotation.side_b_rot}
        score[roles["side_a"]] = r.rotation.score_a
        score[roles["side_b"]] = r.rotation.score_b
        h_lu, a_lu = _lineup(roster["home"], rot["home"]), _lineup(roster["away"], rot["away"])
        h_sz, a_sz = _setter_zone(rot["home"]), _setter_zone(rot["away"])
        t0 = int(r.events[0].timestamp_s) if r.events else 0

        def line(code: str, t: int, start: str = "", end: str = "", mid: str = "",
                 *, _h=h_lu, _a=a_lu, _hs=h_sz, _as=a_sz, _set=set_no) -> str:
            return _scout_line(code, start=start, end=end, mid=mid, set_no=_set,
                               home_setter=_hs, away_setter=_as, video_s=t,
                               home_lineup=_h, away_lineup=_a)

        if prev_set is not None and set_no != prev_set and prev_end is not None:
            scout.append(prev_end[0](f"**{prev_set}set", prev_end[1]))  # end-of-set marker
        if prev_set is None or set_no != prev_set:
            scout += [line(f"*P{roster['home'][0]:02d}>LUp", t0), line(f"*z{h_sz}>LUp", t0),
                      line(f"aP{roster['away'][0]:02d}>LUp", t0), line(f"az{a_sz}>LUp", t0)]
        else:
            scout += [line(f"*z{h_sz}", t0), line(f"az{a_sz}", t0)]
        prev_set = set_no
        for ev in r.events:
            if not ev.committed:
                continue
            scout.append(line(event_code(ev), int(ev.timestamp_s),
                              xyz_to_dv_index(ev.start_xyz_m), xyz_to_dv_index(ev.end_xyz_m),
                              NO_COORD))
        if r.winner_side is not None:
            score[roles[r.winner_side]] += 1
            tag = "*" if roles[r.winner_side] == "home" else "a"
            t_end = int(r.events[-1].timestamp_s) if r.events else t0
            scout.append(line(f"{tag}p{score['home']:02d}:{score['away']:02d}", t_end))
        set_final[set_no] = (score["home"], score["away"])
        prev_end = (line, int(r.events[-1].timestamp_s) if r.events else t0)

    if not set_final:
        set_final[min(max(set_number or 1, 1), N_SETS)] = (0, 0)
    sets_won = {"home": 0, "away": 0}
    for h_pts, a_pts in set_final.values():
        if h_pts != a_pts:
            sets_won["home" if h_pts > a_pts else "away"] += 1
    sets = [
        f"True;;;;{set_final[k][0]}-{set_final[k][1]};25;" if k in set_final else "True;;;;;25;"
        for k in range(1, N_SETS + 1)
    ]

    sections = [
        "[3DATAVOLLEYSCOUT]",
        "FILEFORMAT: 2.0",
        f"GENERATOR-DAY: {when:%m/%d/%Y %H.%M.%S}",
        "GENERATOR-IDP: ",
        "GENERATOR-PRG: VolleyStudio",
        "GENERATOR-REL: 2.0",
        "GENERATOR-VER: 2.0",
        "GENERATOR-NAM: VolleyStudio v2.0",
        f"LASTCHANGE-DAY: {when:%m/%d/%Y %H.%M.%S}",
        "LASTCHANGE-IDP: ",
        "LASTCHANGE-PRG: VolleyStudio",
        "LASTCHANGE-REL: 2.0",
        "LASTCHANGE-VER: 2.0",
        "LASTCHANGE-NAM: ",
        "[3MATCH]",
        f"{when:%m/%d/%Y};{when:%H.%M.%S};{when.year};;;;;1;;1;;Z;",
        ";;;;;;;;",
        "[3TEAMS]",
        f"1;{home_name};{sets_won['home']};;;;",
        f"2;{away_name};{sets_won['away']};;;;",
        "[3MORE]",
        ";;;;;VolleyStudio;",
        ";;;",
        "[3COMMENTS]",
        *([comment] if comment else [f"Source video: {source}"] if source else []),
        "[3SET]",
        *sets,
        "[3PLAYERS-H]",
        *_player_lines(0, roster["home"], observed["home"], home_name, named["home"]),
        "[3PLAYERS-V]",
        *_player_lines(1, roster["away"], observed["away"], away_name, named["away"]),
        "[3ATTACKCOMBINATION]",
        "[3SETTERCALL]",
        "[3WINNINGSYMBOLS]",
        WINNING_SYMBOLS,
        "[3RESERVE]",
        "[3SCOUT]",
        *scout,
    ]
    out.write_bytes(("\r\n".join(sections) + "\r\n").encode("latin-1", errors="replace"))
    return out


# --------------------------------------------------------------------------- validation
def validate_dvw(path: str | Path) -> DvwValidation:
    """Round-trip a ``.dvw`` through ``datavolley.load_dvw`` and parse every scout code."""
    data, parse_issues = datavolley.load_dvw(str(path), return_issues=True)
    issues = [f"{i['field']}: {i['message']} (play {i['index']})" for i in parse_issues]
    plays = data.get("plays", [])
    raw = Path(path).read_text(encoding="latin-1")
    skill_plays = 0
    for p in plays:
        code = p.get("code") or ""
        if len(code) > 3 and code[0] in "*a" and code[1] != "p" and code[3] in "SREABDF":
            skill_plays += 1
            parsed = datavolley.parse_play_code(raw, code)
            if parsed is None or parsed["skill"] in (None, ""):
                issues.append(f"unparseable play code: {code}")
    teams = data.get("teams", {})
    return DvwValidation(
        path=str(path),
        n_plays=len(plays),
        n_skill_plays=skill_plays,
        home_team=teams.get("team_1"),
        away_team=teams.get("team_2"),
        issues=issues,
    )
