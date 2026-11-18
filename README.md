# VolleyStudio v2.0

## Quick start

One command builds the frontend if needed and serves the app, the API (`/api`) and the live
WebSocket (`/api/ws`) on a single port:

```bash
uv run python scripts/start_app.py            # http://localhost:8000/  (--port, --host, --rebuild, --no-browser)
```

It runs `npm install` / `npm run build` only when `frontend/dist` is missing or older than
`frontend/src` (Node.js is required for that step). If you already have a build you can also run
`uv run uvicorn backend.api.main:app --port 8000`, which serves `frontend/dist` at `/`.

Development mode (hot reload, Vite on port 5173 proxying `/api` and the WebSocket):

```bash
uv run uvicorn backend.api.main:app --port 8000
cd frontend && npm install && npm run dev
```

## Analyzing a single rally (CLI)

```bash
uv run python scripts/run_golden_phase3.py --video data/golden_rally.mp4 \
    --court-config config/court_endline.json --rules NCAA_WOMEN
```

Writes `<video>.dvw` and `<video>_hud.mp4` next to the video and prints every committed contact.
Perception is cached in `data/cache/`, shared with the web app, so re-runs only redo the fast stages.

## Analyzing a whole match (CLI or web app)

A match video is split into rallies automatically (`R001`, `R002`, …) whenever the ball is out
of play for a while: a gap of more than 150 frames between contacts (override with
`--rally-gap-frames`) or 75 frames without any ball detection. Rotation, the running score and
the set number carry across rallies, touch counters reset at every rally, and the `.dvw` is
written sequentially with `*p01:00`-style running scores.

Useful flags for the CLI (the same fields live in **Match setup** in the web app):

```bash
uv run python scripts/run_golden_phase3.py --video data/match.mp4 --rules NCAA_MEN \
    --home-team Lions --away-team Tigers --starting-server-jersey 7 \
    --home-roster home.json --away-roster away.json \
    --switch-sides-mode auto --starting-set-number 1
```

- **Rosters** are optional JSON files mapping jersey number to name (`{"7": "Jane Doe"}`);
  they fill `[3PLAYERS-H]` / `[3PLAYERS-V]`.
- **Sets** advance from the score: 25 (sets 1-4) or 15 (set 5), win by 2. The score resets to
  0-0 and each finished set is written to `[3SET]`. Use `--starting-set-number 3` for a clip of
  set 3 only.
- **Side switches** follow the rule profile, and a switch is confirmed from the team shirt
  colors (`torso_lab`). Home/away roles, rosters, scores and rotations always follow the team
  across the net.

  | Rules | Teams switch sides |
  | :--- | :--- |
  | `NCAA_WOMEN` | After set 2 only. Never at 8 points in set 5. |
  | `FIVB` | After every set, and at 8 points in set 5. |
  | `NCAA_MEN` | Auto: USAV no-switch by default, or every set + 8 in set 5 (Rule 18.2.1.2) when the shirt colors show it. |

  `--switch-sides-mode every_set|after_set_2|never` overrides the profile. A shirt-color swap
  in the middle of a set only starts a new set when the rules expect a switch there, and it
  never splits set 5.

## Running the web app

Workflow:

1. Pick a video from `data/*.mp4` and a court profile from `config/*.json`. Use **Calibrate court**
   to click the 10 floor points and 2 antenna tops on frame 0 and save a profile.
2. Open **Match setup** for team names, the **server jersey** (credits an opening serve the
   cameras could not read), the starting set, how teams switch sides, and optional rosters
   (one `7 Jane Doe` per line).
3. **Analyze match** starts a background job (one at a time). Progress and committed contacts
   stream over `WS /api/ws/jobs/{job_id}`. Perception is cached in `data/cache/`; untick
   *Reuse saved tracking* to force a fresh pass.
4. Review the match: with more than one rally, the **Rally** selector above the timeline
   filters the play-by-play, scoreboard and court to one rally (or **All rallies**), and the
   arrows step through them. Click any contact or timeline tick to jump the video to it. Edit skill,
   result, jersey, team, zones, or notes inline; each change marks the contact reviewed and
   rewrites the `.dvw`. Add missed contacts at the playhead or delete false ones.
5. **Download .dvw** once the export panel shows it passes validation.

Job results persist in `data/jobs/<job_id>/` and reload when the server restarts.

API summary: `GET /api/health`, `GET /api/configs`, `POST /api/calibrate/{preview,save}`,
`POST /api/analyze`, `GET /api/jobs[/{id}]`, `WS /api/ws/jobs/{id}`,
`GET /api/jobs/{id}/{telemetry,players,video,export/dvw}` (`video` supports HTTP Range;
`?kind=source|hud`), and `PATCH|DELETE /api/jobs/{id}/events/{event_id}` plus
`POST /api/jobs/{id}/events`.
Interactive docs are at `/docs`.

Tests: `uv run pytest -v`, `uv run ruff check backend/ tests/ scripts/`, and
`cd frontend && npm run build && npm run lint`.
