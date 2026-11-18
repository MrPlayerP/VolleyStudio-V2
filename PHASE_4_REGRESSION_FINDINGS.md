# VolleyStudio v2.0 — Phase 4 Regression Findings & Fixes

**Project Root:** `/Users/playerp/Documents/volleystudio-v2`  
**Golden Clip:** `data/golden_rally.mp4` (`1920x1024`, `30.0 fps`, `392` frames / `13.07 s`)  
**Court Profile:** `config/court_endline.json` (`NCAA_WOMEN`, net height `2.24 m`, antenna top `3.04 m`)  
**Status:** Resolved (`129 / 129` `pytest` tests passing, `ruff` clean, `validate_dvw()` `issues=[]`, `n_plays=13`, `n_skill_plays=8`, `winner_side="side_a"`)

---

## 1. Regression Summary

After integrating the Phase 4 shared pipeline (`backend/pipeline/runner.py`) and perception cache (`data/cache/golden_rally__court_endline-89834fc6__NCAA_WOMEN.pkl`), running `uv run python scripts/run_golden_phase3.py` regressed on the final two rally events compared to `PHASE_3_FINAL_SUMMARY.md`:

| Metric / Event | Regressed Output | Restored / Expected Output |
| :--- | :--- | :--- |
| **`R001-E007`** (`f=302`, `side_a`) | `A!` (`note=None`) | **`A#`** (`note="delayed_kill"`) |
| **`R001-E008`** (`f=320`, `side_b`) | `D!` (`end=None`, `67.5 km/h`) | **`D=`** (`end=(10.5, 7.4, 0.0)`, `27 km/h`) |
| **Rally Winner** | `winner_side=None` | **`winner_side="side_a"`** (`*p01:00`) |
| **DataVolley Plays** | `12` plays | **`13` plays** (`8` skill plays, `issues=[]`) |

---

## 2. Root Causes Identified

1. **Post-Rally Trajectory Tail Merging (`f=320..391`)**
   - After `#1`'s (`trk=5`) shanked dig at `f=320` flew out past the left sideline (`f=320..350`, `x ≈ 599 -> 476 px`), a 10-frame gap (`f=350 -> 360`) allowed `BallTracker` to jump `796.5 px` across the court onto post-rally background detections (`f=360..391`, `x ≈ 1040..1350 px`).
   - Fitting a single ballistic arc across `f=320..391` produced `rms_reproj_px = 518.9 px` and an extrapolated landing at `(2.46 m, 43.29 m)` (`is_in=False`), which exceeded `usable_landing()`'s `sane_margin_m = 10.0 m` and returned `usable_landing = None`.

2. **Terminal `D`/`R`/`E` Outcome Fallback in `DelayedCommitFSM._outcome()`**
   - In `backend/brain/delayed_commit_fsm.py`, when `usable_landing(seg)` returned `None` and `seg.net_crossing` was `None`, `_outcome()` returned `None` even when `seg.landing` was explicitly out of bounds (`not seg.landing.is_in`) on a terminal `D`, `R`, or `E` touch.
   - As a result, `R001-E008` evaluated to `D!` instead of `D=`, preventing Rule 4 (`delayed_kill` back-propagation to `R001-E007` as `A#` and `winner_side="side_a"`) from firing.

3. **CLI/API Cache Divergence & Non-Idempotent Refresh**
   - `scripts/run_golden_phase3.py` defaulted `--cache` to `None` rather than sharing the deterministic `data/cache/` path used by `run_job()` in `backend/pipeline/runner.py`.
   - `perceive()` did not call `refresh_cached_ball_and_persons()`, and `refresh_cached_ball_and_persons()` re-averaged already-`"fused"` pixel coordinates across repeated cache refreshes.

---

## 3. Fixes Applied

- **`backend/brain/delayed_commit_fsm.py` (`DelayedCommitFSM._outcome`)**:
  - Added an explicit fallback so a terminal `D`, `R`, or `E` touch that never crosses the net and has an out-of-bounds landing (`seg.landing is not None and not seg.landing.is_in`, even beyond `sane_margin_m`) resolves to `"loss"` (`=`), ensuring `delayed_kill` (`A#`) and `winner_side` back-propagate reliably while leaving incomplete synthetic arcs without landing data neutral.
- **`backend/perception/ball_tracker.py` (`BallTracker._filter_person_and_court_candidates`)**:
  - Rejected court-level re-acquisitions (`y >= 240.0 px`) jumping `> 420.0 px` across `gap >= 5` frames, and rejected 1-frame low-confidence jumps (`d_pred > 95.0 px`, `c < 0.60`) regardless of prior velocity.
- **`backend/brain/physics_3d.py` (`_trim_discontinuous_tail`, `reconstruct_rally`)**:
  - Trimmed discontinuous post-rally tails (`gap > 15` or `gap >= 5` with `dist > 420.0 px` at `y >= 240.0 px`) on the terminal segment so post-rally noise never corrupts the final dig/pass arc.
- **`backend/pipeline/runner.py` & `scripts/run_golden_phase3.py`**:
  - Added `default_cache_path()` so CLI and FastAPI runs share `data/cache/<video>__<config>-<sha1>__<rules>.pkl`.
  - Called `refresh_cached_ball_and_persons()` at the end of `perceive()` and preserved prior `"fused"` coordinates across cache reloads so `load_or_perceive()` is idempotent.
- **`tests/test_phase3_fsm_exporters.py`**:
  - Added `test_terminal_dig_without_usable_landing_still_back_propagates_delayed_kill` to guard against terminal `D`/`R`/`E` landings beyond `sane_margin_m` dropping `delayed_kill`.

---

## 4. Verification Results

- **`uv run python scripts/run_golden_phase3.py`**:
  - Regenerated `data/golden_rally.dvw` and `data/golden_rally_hud.mp4` (`271` ball observations, `8` contacts, `9` 3D segments).
  - `validate_dvw("data/golden_rally.dvw")`: `ok=True`, `n_plays=13`, `n_skill_plays=8`, `issues=[]`, `winner_side="side_a"`.
- **Committed `SkillEvent` Sequence**:
  - `R001-E001`: `f=48` (`1.60 s`), `side_a`, `trk=None` (`#–`), `S!`, `5->6`, `43 km/h`
  - `R001-E002`: `f=81` (`2.70 s`), `side_b`, `trk=0` (`#4`), `R-`, `6->1`, `26 km/h`
  - `R001-E003`: `f=123` (`4.10 s`), `side_b`, `trk=3` (`#14`), `E!`, `1->4`, `44 km/h`
  - `R001-E004`: `f=181` (`6.03 s`), `side_b`, `trk=5` (`#1`), `A!`, `4->2`, `43 km/h`
  - `R001-E005`: `f=195` (`6.50 s`), `side_a`, `trk=36` (`#1`), `D+`, `5->6`, `36 km/h`
  - `R001-E006`: `f=247` (`8.23 s`), `side_a`, `trk=47` (`#–`), `E!`, `3->4`, `34 km/h`
  - `R001-E007`: `f=302` (`10.07 s`), `side_a`, `trk=3` (`#14`), **`A#`**, `4->4`, `88 km/h`, `note="delayed_kill"`
  - `R001-E008`: `f=320` (`10.67 s`), `side_b`, `trk=5` (`#1`), **`D=`**, `4->2`, `27 km/h`
- **Test Suite & Linting**:
  - `uv run pytest -v`: **129 / 129 passed**
  - `uv run ruff check backend/ tests/ scripts/`: **All checks passed**
