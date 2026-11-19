"""Shared end-to-end pipeline: video -> perception -> contacts -> 3D arcs -> FSM -> .dvw + HUD.

Used by both ``scripts/run_golden_phase3.py`` (CLI) and the Phase 4 FastAPI job runner so the
two always produce identical results. Heavy model imports live here, so the API imports this
module lazily (only when a real analysis job runs).
"""

from __future__ import annotations

import hashlib
import pickle
import time
from pathlib import Path

from backend.brain.ballistic_tracker import BallTrackResult, build_ball_track
from backend.brain.contact_detector import ContactDetector
from backend.brain.delayed_commit_fsm import FSMConfig
from backend.brain.match_segmenter import (
    FIRST_EVENT_ID,
    build_match,
    segment_rallies,
    with_server_jersey,
)
from backend.brain.rotation_lattice import RotationTracker
from backend.brain.trajectory_contacts import TrajectoryContactDetector
from backend.exporters.dvw_writer import validate_dvw, write_dvw
from backend.exporters.hud_renderer import HudRenderer, render_hud_video
from backend.ingest.stream_reader import StreamReader, read_first_frame
from backend.perception.ball_tracker import BALL_MODELS, BallTracker, detect_ball_candidates
from backend.perception.court_calibrator import (
    CourtROI,
    CourtTracker,
    calibrate,
    load_court_profile,
)
from backend.perception.identity_ocr import IdentityExtractor
from backend.perception.person_tracker import (
    PersonTracker,
    stabilize_person_tracks,
    stitch_and_smooth_person_tracks,
)
from backend.perception.pose_extractor import PoseExtractor
from backend.pipeline.types import (
    EventFn,
    LogFn,
    PipelineCallbacks,
    PipelineResult,
    ProgressFn,
    RunContext,
)
from backend.schemas.api import BallModelName, ContactEngineName, MatchMetadata, PersonModelName
from backend.schemas.rules_config import RuleProfile, SwitchMode, get_rule_profile
from backend.schemas.telemetry import (
    BallisticSegment3D,
    BallObservation2D,
    CameraCalibration,
    ContactEvent,
    PlayerFrame,
    PlayerPose,
    PlayerPosition,
    RallyTelemetry,
    TrackedPerson,
)

PROGRESS_EVERY = 10
__all__ = ["FIRST_EVENT_ID", "with_server_jersey"]  # re-exported for backward compatibility

PerceptionBundle = tuple[
    list[BallObservation2D],
    dict[int, list[TrackedPerson]],
    dict[int, list[PlayerPose]],
    dict[int, CameraCalibration],
    dict[int, int],
    float,
]


def default_cache_path(
    video: Path,
    court_config: Path,
    rule_profile: str,
    cache_dir: Path | None = None,
    *,
    person_model: PersonModelName = "small",
) -> Path:
    """Deterministic perception cache path under ``data/cache/`` shared by CLI and API."""
    base_dir = cache_dir if cache_dir is not None else video.resolve().parent / "cache"
    key = hashlib.sha1(court_config.read_bytes()).hexdigest()[:8]
    suffix = "" if person_model == "small" else f"__{person_model}"
    return base_dir / f"{video.stem}__{court_config.stem}-{key}__{rule_profile}{suffix}.pkl"


# --------------------------------------------------------------------------- perception
def perceive(
    video: Path,
    base: CameraCalibration,
    on_progress: ProgressFn | None = None,
    *,
    person_model: PersonModelName = "small",
) -> PerceptionBundle:
    first = read_first_frame(video).image
    court = CourtTracker(base, first)
    ball = BallTracker()
    persons_t = PersonTracker(variant=person_model)
    pose_x = PoseExtractor()
    ident = IdentityExtractor(ocr_every=15)
    obs: list[BallObservation2D] = []
    persons: dict[int, list[TrackedPerson]] = {}
    poses: dict[int, list[PlayerPose]] = {}
    calibs: dict[int, CameraCalibration] = {}
    with StreamReader(video) as reader:
        fps = reader.info.fps or 30.0
        total = reader.info.n_frames
        for fr in reader:
            calibs[fr.frame_idx] = base if fr.frame_idx == 0 else court.update(fr.image)
            people = persons_t.update(fr, calibs[fr.frame_idx])
            persons[fr.frame_idx] = people
            o = ball.update(fr, persons=people)
            if o is not None:
                obs.append(o)
            poses[fr.frame_idx] = ident.update(fr.image, pose_x.extract(fr, people), fr.frame_idx)
            if on_progress is not None and fr.frame_idx % PROGRESS_EVERY == 0:
                on_progress("perception", fr.frame_idx, total)
    jerseys = {
        tid: n
        for tid in {p.track_id for ps in persons.values() for p in ps}
        if (n := ident.jersey(tid)[0]) is not None
    }
    for plist in persons.values():
        for i, p in enumerate(plist):
            if p.track_id in jerseys:
                plist[i] = p.model_copy(update={"jersey_number": jerseys[p.track_id]})
    obs, persons = refresh_cached_ball_and_persons(video, obs, persons, fps, on_progress)
    return obs, persons, poses, calibs, jerseys, fps


def refresh_cached_ball_and_persons(
    video: Path,
    obs_old: list[BallObservation2D],
    persons: dict[int, list[TrackedPerson]],
    fps: float,
    on_progress: ProgressFn | None = None,
) -> tuple[list[BallObservation2D], dict[int, list[TrackedPerson]]]:
    """Re-run fast VballNet + person-aware BallTracker fusion on cached person/RF-DETR detections."""
    persons = stabilize_person_tracks(persons)
    bt = BallTracker(use_detector=False, suppress_static_fp=True, multi_rally=len(persons) >= 600)
    rf_by_frame: dict[int, list[tuple[float, float, float]]] = {}
    fused_by_frame: dict[int, tuple[float, float]] = {}
    for o in obs_old:
        if o.source in ("rfdetr", "fused"):
            rf_by_frame.setdefault(o.frame_idx, []).append(
                (o.pixel_xy[0], o.pixel_xy[1], o.confidence)
            )
        if o.source == "fused":
            fused_by_frame[o.frame_idx] = o.pixel_xy
    clean_obs: list[BallObservation2D] = []
    with StreamReader(video) as reader:
        total = reader.info.n_frames
        for fr in reader:
            h, w = fr.image.shape[:2]
            bt._size_wh = (w, h)
            tensor = bt.push(fr.image)
            vball = bt._vball_candidates(tensor, (w, h))
            prev_fused = fused_by_frame.get(fr.frame_idx)
            if prev_fused is not None:
                vball = [
                    (prev_fused[0], prev_fused[1], vc[2])
                    if ((vc[0] - prev_fused[0]) ** 2 + (vc[1] - prev_fused[1]) ** 2) ** 0.5
                    <= bt.agree_px
                    else vc
                    for vc in vball
                ]
            rf = rf_by_frame.get(fr.frame_idx, [])
            o = bt.fuse(
                fr.frame_idx, fr.frame_idx / fps, vball, rf, persons=persons.get(fr.frame_idx, [])
            )
            if o is not None:
                clean_obs.append(o)
            if on_progress is not None and fr.frame_idx % PROGRESS_EVERY == 0:
                on_progress("refine", fr.frame_idx, total)
    return clean_obs, persons


def _apply_track_stitch_and_smooth(
    persons: dict[int, list[TrackedPerson]],
    poses: dict[int, list[PlayerPose]],
    jerseys: dict[int, int],
    fps: float,
) -> tuple[dict[int, list[TrackedPerson]], dict[int, list[PlayerPose]], dict[int, int]]:
    is_multi = len(persons) >= 600
    persons_out, id_remap = stitch_and_smooth_person_tracks(
        persons, fps=fps, stitch=is_multi, bridge_gap_frames=5 if is_multi else 0
    )
    if not id_remap:
        return persons_out, poses, jerseys
    poses_out: dict[int, list[PlayerPose]] = {}
    for f, plist in poses.items():
        poses_out[f] = [
            po.model_copy(update={"track_id": id_remap[po.track_id]})
            if po.track_id in id_remap
            else po
            for po in plist
        ]
    jerseys_out = dict(jerseys)
    for old_tid, new_tid in id_remap.items():
        if old_tid in jerseys_out and new_tid not in jerseys_out:
            jerseys_out[new_tid] = jerseys_out[old_tid]
    return persons_out, poses_out, jerseys_out


def refine_ball_v4c(
    video: Path,
    persons: dict[int, list[TrackedPerson]],
    base: CameraCalibration,
    rules: RuleProfile,
    fps: float,
) -> BallTrackResult:
    """Run VballNetV4c stride-9 grayscale batch detection and build Kalman tracklet chains."""
    with StreamReader(video) as reader:
        w, h = reader.info.width, reader.info.height
        cands = detect_ball_candidates(
            ((fr.frame_idx, fr.image) for fr in reader), BALL_MODELS["v4c"], top_k=5
        )
    roi = CourtROI(base, rules)
    scale = roi.px_per_m((w / 2.0, h / 2.0))
    return build_ball_track(cands, persons, lambda _f: scale, fps, frame_size_wh=(w, h))


def load_or_perceive(
    video: Path,
    base: CameraCalibration,
    cache: Path | None,
    callbacks: PipelineCallbacks,
    *,
    read_cache: bool = True,
    person_model: PersonModelName = "small",
) -> PerceptionBundle:
    """Cached perception is refreshed through the ball/person refinement pass (as in Phase 3)."""
    if read_cache and cache is not None and cache.exists():
        obs, persons, poses, calibs, jerseys, fps = pickle.loads(cache.read_bytes())
        obs, persons = refresh_cached_ball_and_persons(
            video, obs, persons, fps, callbacks.on_progress
        )
        cache.write_bytes(pickle.dumps((obs, persons, poses, calibs, jerseys, fps)))
        callbacks.log(f"loaded & refreshed perception cache {cache}")
    else:
        obs, persons, poses, calibs, jerseys, fps = perceive(
            video, base, callbacks.on_progress, person_model=person_model
        )
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(pickle.dumps((obs, persons, poses, calibs, jerseys, fps)))
    persons, poses, jerseys = _apply_track_stitch_and_smooth(persons, poses, jerseys, fps)
    return obs, persons, poses, calibs, jerseys, fps


# --------------------------------------------------------------------------- brain
def run_brain(
    obs: list[BallObservation2D],
    persons: dict[int, list[TrackedPerson]],
    poses: dict[int, list[PlayerPose]],
    jerseys: dict[int, int],
    base: CameraCalibration,
    rules: RuleProfile,
    video_name: str,
    *,
    starting_server_jersey: int | None = None,
    switch_sides_mode: SwitchMode = "auto",
    starting_set_number: int = 1,
    rally_gap_frames: int | None = None,
    contact_engine: ContactEngineName = "legacy",
    chain_observations: dict[int, list[BallObservation2D]] | None = None,
    calibs: dict[int, CameraCalibration] | None = None,
    fps: float = 30.0,
    on_event: EventFn | None = None,
    log: LogFn | None = None,
) -> tuple[list[RallyTelemetry], list[BallisticSegment3D], list[ContactEvent]]:
    """Contacts -> rally windows -> per-rally anchored arcs + delayed-commit FSM -> match state.

    The FSM is streamed (``advance``/``push``/``flush`` in the same order as
    ``DelayedCommitFSM.process_rally``) so each commit can be reported live. Rotation, score,
    set number and home/away sides carry across rallies (see ``backend.brain.match_state``).
    """
    if contact_engine == "unified":
        chains = chain_observations if chain_observations is not None else {1: obs}
        w, h = base.image_size
        scale = CourtROI(base, rules).px_per_m((w / 2.0, h / 2.0))
        contacts = TrajectoryContactDetector().detect(
            chains, persons, poses, lambda _f: scale, fps, calibs=calibs, rules=rules
        )
    else:
        contacts = ContactDetector().detect(obs, persons, poses)
    n_frames = (max(persons) + 1) if persons else 0
    windows = segment_rallies(
        contacts,
        obs,
        FSMConfig(),
        n_frames,
        rally_gap_frames=rally_gap_frames,
        calib=base,
        rules=rules,
    )
    rallies, segments = build_match(
        contacts, obs, persons, poses, jerseys, base, rules, windows, video_name,
        switch_mode=switch_sides_mode,
        starting_set_number=starting_set_number,
        starting_server_jersey=starting_server_jersey,
        on_event=on_event,
        log=log,
    )
    if log:
        log(f"contacts={len(contacts)} segments={len(segments)} rallies={len(rallies)}")
    return rallies, segments, contacts


def player_frames_from(persons: dict[int, list[TrackedPerson]], fps: float) -> list[PlayerFrame]:
    out: list[PlayerFrame] = []
    for idx in sorted(persons):
        pos = [
            PlayerPosition(
                track_id=p.track_id,
                x_m=p.court_xy_m[0],
                y_m=p.court_xy_m[1],
                court_side=p.court_side,
                jersey_number=p.jersey_number,
                is_on_court=p.is_on_court,
                role=getattr(p, "role", "unknown"),
            )
            for p in persons[idx]
            if p.court_xy_m is not None and p.court_side is not None
        ]
        out.append(PlayerFrame(frame_idx=idx, timestamp_s=idx / fps, players=pos))
    return out


# --------------------------------------------------------------------------- full pipeline
def run_pipeline(
    *,
    video: Path,
    court_config: Path,
    rules: RuleProfile,
    metadata: MatchMetadata,
    dvw_path: Path,
    hud_path: Path,
    cache: Path | None = None,
    read_cache: bool = True,
    rally_gap_frames: int | None = None,
    ball_model: BallModelName = "fast",
    person_model: PersonModelName = "small",
    contact_engine: ContactEngineName = "legacy",
    callbacks: PipelineCallbacks | None = None,
) -> PipelineResult:
    cb = callbacks or PipelineCallbacks()
    cb.on_progress("calibration", 0, None)
    h, w = read_first_frame(video).image.shape[:2]
    base = calibrate(load_court_profile(court_config), rules, image_size=(w, h))

    t0 = time.time()
    obs, persons, poses, calibs, jerseys, fps = load_or_perceive(
        video, base, cache, cb, read_cache=read_cache, person_model=person_model
    )
    chain_obs: dict[int, list[BallObservation2D]] | None = None
    if ball_model == "v4c":
        v4c_track = refine_ball_v4c(video, persons, base, rules, fps)
        obs = v4c_track.observations
        chain_obs = v4c_track.chain_observations
    cb.log(
        f"perception: {len(obs)} ball obs ({ball_model}), {len(persons)} frames, "
        f"jerseys={jerseys} ({time.time() - t0:.0f}s)"
    )

    cb.on_progress("brain", 0, None)
    rallies, segments, contacts = run_brain(
        obs, persons, poses, jerseys, base, rules, video.name,
        starting_server_jersey=metadata.starting_server_jersey,
        switch_sides_mode=metadata.switch_sides_mode,
        starting_set_number=metadata.starting_set_number,
        rally_gap_frames=rally_gap_frames,
        contact_engine=contact_engine,
        chain_observations=chain_obs,
        calibs=calibs,
        fps=fps,
        on_event=cb.on_event, log=cb.log,
    )

    cb.on_progress("export", 0, None)
    write_dvw(
        rallies,
        dvw_path,
        home_name=metadata.home_team,
        away_name=metadata.away_team,
        home_roster=metadata.home_roster,
        away_roster=metadata.away_roster,
    )
    dvw = validate_dvw(dvw_path)
    cb.log(
        f"DVW {dvw_path}: plays={dvw.n_plays} skill_plays={dvw.n_skill_plays} issues={dvw.issues}"
    )

    merged = RallyTelemetry(
        rally_id=1,
        source_video=video.name,
        rotation=rallies[0].rotation if rallies else RotationTracker().state,
        events=[e for r in rallies for e in r.events],
        segments=segments,
        winner_side=rallies[-1].winner_side if rallies else None,
    )
    with StreamReader(video) as reader:
        total = reader.info.n_frames

        def hud_progress(i: int) -> None:
            if i % PROGRESS_EVERY == 0:
                cb.on_progress("hud", i, total)

        def calib_of(i: int) -> CameraCalibration:
            hud_progress(i)
            return calibs[i]

        render_hud_video(
            reader,
            hud_path,
            HudRenderer(merged, rules, obs, rallies=rallies, calibs=calibs),
            calib_of,
            persons,
            fps,
        )
    cb.log(f"HUD video: {hud_path}")

    return PipelineResult(
        rallies=rallies,
        segments=segments,
        player_frames=player_frames_from(persons, fps),
        fps=fps,
        n_frames=len(persons),
        width=w,
        height=h,
        dvw=dvw,
        dvw_path=dvw_path,
        hud_path=hud_path,
        jerseys=jerseys,
        contacts=contacts,
    )


def run_job(ctx: RunContext, callbacks: PipelineCallbacks) -> PipelineResult:
    """API entry point: resolve rules + cache key from the request and run the pipeline."""
    req = ctx.request
    cache = default_cache_path(
        ctx.video,
        ctx.court_config,
        req.rule_profile.value,
        ctx.cache_dir,
        person_model=req.person_model,
    )
    ctx.job_dir.mkdir(parents=True, exist_ok=True)
    return run_pipeline(
        video=ctx.video,
        court_config=ctx.court_config,
        rules=get_rule_profile(req.rule_profile),
        metadata=req.metadata,
        dvw_path=ctx.dvw_path,
        hud_path=ctx.hud_path,
        cache=cache,
        read_cache=req.reuse_perception_cache,
        rally_gap_frames=req.rally_gap_frames,
        ball_model=req.ball_model,
        person_model=req.person_model,
        contact_engine=req.contact_engine,
        callbacks=callbacks,
    )
