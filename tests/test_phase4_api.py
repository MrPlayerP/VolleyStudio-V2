"""Phase 4 tests: FastAPI backend (health/configs, Range video, jobs + WebSocket, HITL edits, .dvw)."""

from __future__ import annotations

import base64
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend.api.main import create_app
from backend.api.settings import ApiSettings
from backend.api.video import parse_range
from backend.exporters.dvw_writer import DvwValidation, validate_dvw, write_dvw
from backend.perception.court_calibrator import load_court_profile
from backend.pipeline.runner import player_frames_from, with_server_jersey
from backend.pipeline.types import PipelineCallbacks, PipelineResult, RunContext
from backend.schemas.api import JobMessage
from backend.schemas.telemetry import (
    BallisticSegment3D,
    LandingPoint3D,
    NetCrossing3D,
    PlayerFrame,
    PlayerPosition,
    RallyTelemetry,
    RotationState,
    SkillEvent,
    TrackedPerson,
)

ROOT = Path(__file__).resolve().parents[1]
FPS = 30.0
SIZE_WH = (1920, 1024)
HOME, AWAY = "Lions", "Tigers"
ANALYZE_BODY = {
    "video_path": "data/clip.mp4",
    "court_config_path": "config/court_endline.json",
    "rule_profile": "NCAA_WOMEN",
    "metadata": {"home_team": HOME, "away_team": AWAY},
}

# (id suffix, frame, side, jersey, skill, eval, start zone, end zone, note)
GOLDEN_EVENTS = [
    (1, 48, "side_a", None, "S", "!", 5, 6, None),
    (2, 81, "side_b", 4, "R", "-", 6, 1, None),
    (3, 123, "side_b", 14, "E", "!", 1, 4, None),
    (4, 181, "side_b", 1, "A", "!", 4, 2, None),
    (5, 195, "side_a", 1, "D", "+", 5, 6, None),
    (6, 247, "side_a", None, "E", "!", 3, 4, None),
    (7, 302, "side_a", 14, "A", "#", 4, 4, "delayed_kill"),
    (8, 320, "side_b", 1, "D", "=", 4, 2, None),
]


# =========================================================================== builders
def make_events() -> list[SkillEvent]:
    return [
        SkillEvent(
            event_id=f"R001-E{n:03d}",
            frame_idx=f,
            timestamp_s=f / FPS,
            court_side=side,
            team_role="home" if side == "side_a" else "away",
            jersey_number=jersey,
            skill=skill,
            evaluation=ev,
            start_zone=sz,
            end_zone=ez,
            start_xyz_m=(2.0, 4.0 if side == "side_a" else 14.0, 1.5),
            end_xyz_m=(5.0, 14.8 if side == "side_a" else 3.0, 0.0),
            speed_kmh=40.0,
            committed=True,
            note=note,
        )
        for n, f, side, jersey, skill, ev, sz, ez, note in GOLDEN_EVENTS
    ]


def make_segment() -> BallisticSegment3D:
    return BallisticSegment3D(
        start_frame=48, end_frame=81, t_start_s=1.6, p0_m=(2.3, 2.5, 1.5), v0_mps=(1.0, 8.0, 5.0),
        gravity_mps2=9.80665, initial_speed_kmh=43.0, max_speed_kmh=45.0, rms_reproj_px=2.0,
        n_observations=20, n_inliers=19,
        net_crossing=NetCrossing3D(timestamp_s=2.1, x_m=4.0, z_m=3.0, clears_net=True,
                                   between_antennas=True),
        landing=LandingPoint3D(timestamp_s=2.6, x_m=5.0, y_m=14.8, is_in=True, extrapolated=False),
    )


def make_result(ctx: RunContext, hud_src: Path | None) -> PipelineResult:
    rally = RallyTelemetry(
        rally_id=1, source_video=ctx.video.name, events=make_events(), segments=[make_segment()],
        rotation=RotationState(side_a_rot=1, side_b_rot=1, serving_side="side_a", rally_number=1),
        winner_side="side_a",
    )
    meta = ctx.request.metadata
    write_dvw([rally], ctx.dvw_path, home_name=meta.home_team, away_name=meta.away_team)
    if hud_src is not None:
        shutil.copy(hud_src, ctx.hud_path)
    frames = [
        PlayerFrame(
            frame_idx=i, timestamp_s=i / FPS,
            players=[PlayerPosition(track_id=1, x_m=2.0, y_m=4.0, court_side="side_a",
                                    jersey_number=1)],
        )
        for i in range(10)
    ]
    return PipelineResult(
        rallies=[rally], segments=[make_segment()], player_frames=frames, fps=FPS, n_frames=392,
        width=SIZE_WH[0], height=SIZE_WH[1], dvw=validate_dvw(ctx.dvw_path),
        dvw_path=ctx.dvw_path, hud_path=ctx.hud_path if hud_src is not None else None,
    )


def write_video(path: Path, color: int, n: int = 12) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE_WH)
    for i in range(n):
        img = np.full((SIZE_WH[1], SIZE_WH[0], 3), color, np.uint8)
        cv2.rectangle(img, (50 + 20 * i, 100), (250 + 20 * i, 300), (255, 255, 255), -1)
        out.write(img)
    out.release()


# =========================================================================== fixtures
@pytest.fixture
def root(tmp_path: Path) -> Path:
    (tmp_path / "config").mkdir()
    shutil.copy(ROOT / "config/court_endline.json", tmp_path / "config/court_endline.json")
    (tmp_path / "config/notes.json").write_text('{"not": "a court profile"}')
    write_video(tmp_path / "data/clip.mp4", color=40)
    write_video(tmp_path / "data/clip_hud.mp4", color=120)  # HUD sample + must be hidden in scan
    shutil.copy(tmp_path / "data/clip.mp4", tmp_path / "data/boom.mp4")
    return tmp_path


def build_client(root: Path, poll: float = 0.02) -> TestClient:
    hud_src = root / "data/clip_hud.mp4"

    def fake_runner(ctx: RunContext, cb: PipelineCallbacks) -> PipelineResult:
        if ctx.video.stem == "boom":
            raise RuntimeError("synthetic failure")
        ctx.job_dir.mkdir(parents=True, exist_ok=True)
        for i in (0, 10, 20):
            cb.on_progress("perception", i, 392)
        result = make_result(ctx, hud_src)
        for ev in result.rallies[0].events:
            cb.on_event(ev)
        return result

    settings = ApiSettings.from_root(root).model_copy(update={"ws_poll_interval_s": poll})
    return TestClient(create_app(settings, runner=fake_runner))


@pytest.fixture
def client(root: Path):
    with build_client(root) as c:
        yield c


def wait_for(client: TestClient, job_id: str, status: str, timeout: float = 15.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = client.get(f"/api/jobs/{job_id}").json()
        if body["status"] == status:
            return body
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} never reached {status}: {body}")


@pytest.fixture
def job_id(client: TestClient) -> str:
    r = client.post("/api/analyze", json=ANALYZE_BODY)
    assert r.status_code == 202
    jid = r.json()["job_id"]
    wait_for(client, jid, "completed")
    return jid


def ws_messages(client: TestClient, job_id: str) -> list[dict]:
    out: list[dict] = []
    with client.websocket_connect(f"/api/ws/jobs/{job_id}") as ws:
        try:
            while True:
                out.append(ws.receive_json())
        except WebSocketDisconnect:
            pass
    return out


# =========================================================================== system
def test_health(client: TestClient) -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["n_jobs"] == 0


def test_configs_lists_profiles_and_videos(client: TestClient) -> None:
    body = client.get("/api/configs").json()
    assert [c["path"] for c in body["court_configs"]] == ["config/court_endline.json"]  # notes.json skipped
    assert body["court_configs"][0]["view_name"] == "endline"
    assert body["court_configs"][0]["rule_profile"] == "NCAA_WOMEN"
    names = {v["name"]: v for v in body["videos"]}
    assert set(names) == {"clip.mp4", "boom.mp4"}
    assert names["clip.mp4"]["width"] == SIZE_WH[0] and names["clip.mp4"]["n_frames"] == 12
    assert "NCAA_MEN" in body["rule_profiles"] and "FIVB" in body["rule_profiles"]


def test_configs_video_scan_non_recursive(root: Path) -> None:
    (root / "data/jobs/abc").mkdir(parents=True)
    shutil.copy(root / "data/clip.mp4", root / "data/jobs/abc/generated.mp4")
    shutil.copy(root / "data/clip.mp4", root / "data/jobs/abc/clip_hud.mp4")
    with build_client(root) as c:
        paths = {v["path"] for v in c.get("/api/configs").json()["videos"]}
    assert paths == {"data/clip.mp4", "data/boom.mp4"}  # no *_hud.mp4, nothing from data/jobs/


def test_video_upload_streams_and_returns_metadata(client: TestClient, root: Path) -> None:
    src = root / "data/clip.mp4"
    raw = src.read_bytes()
    r = client.post("/api/videos/upload", files={"file": ("new_match.mp4", raw, "video/mp4")})
    assert r.status_code == 200
    body = r.json()
    assert body["path"] == "data/new_match.mp4"
    assert body["name"] == "new_match.mp4"
    assert body["size_bytes"] == len(raw)
    assert body["width"] == SIZE_WH[0] and body["height"] == SIZE_WH[1]
    assert body["n_frames"] == 12
    assert (root / "data/new_match.mp4").read_bytes() == raw
    assert any(v["path"] == "data/new_match.mp4" for v in client.get("/api/configs").json()["videos"])

    # Collision handling appends -1
    r2 = client.post("/api/videos/upload", files={"file": ("new_match.mp4", raw, "video/mp4")})
    assert r2.status_code == 200 and r2.json()["path"] == "data/new_match-1.mp4"
    assert (root / "data/new_match-1.mp4").is_file()


def test_video_upload_rejects_bad_extensions_and_sanitizes_traversal(
    client: TestClient, root: Path
) -> None:
    bad_ext = client.post(
        "/api/videos/upload", files={"file": ("notes.txt", b"hello", "text/plain")}
    )
    assert bad_ext.status_code == 400

    empty = client.post("/api/videos/upload", files={"file": ("..", b"hello", "video/mp4")})
    assert empty.status_code == 400

    raw = (root / "data/clip.mp4").read_bytes()
    trav = client.post(
        "/api/videos/upload", files={"file": ("../../outside/evil.mp4", raw, "video/mp4")}
    )
    assert trav.status_code == 200
    assert trav.json()["path"] == "data/evil.mp4"
    assert (root / "data/evil.mp4").is_file()
    assert not (root / "outside/evil.mp4").exists()


# =========================================================================== range requests
@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("bytes=0-99", (0, 99)),
        ("bytes=10-", (10, 999)),
        ("bytes=-50", (950, 999)),
        ("bytes=990-5000", (990, 999)),
        ("bytes=-5000", (0, 999)),
        ("garbage", None),
        ("bytes=-", None),
    ],
)
def test_parse_range(header: str, expected: tuple[int, int] | None) -> None:
    assert parse_range(header, 1000) == expected


def test_video_full_and_range_streaming(client: TestClient, job_id: str, root: Path) -> None:
    raw = (root / "data/clip.mp4").read_bytes()
    size = len(raw)
    url = f"/api/jobs/{job_id}/video"

    full = client.get(url)
    assert full.status_code == 200
    assert full.headers["accept-ranges"] == "bytes"
    assert full.headers["content-type"] == "video/mp4"
    assert int(full.headers["content-length"]) == size and full.content == raw

    part = client.get(url, headers={"Range": "bytes=0-99"})
    assert part.status_code == 206
    assert part.headers["content-range"] == f"bytes 0-99/{size}"
    assert part.headers["content-length"] == "100"
    assert part.content == raw[:100]

    tail = client.get(url, headers={"Range": "bytes=100-"})
    assert tail.status_code == 206 and tail.content == raw[100:]
    assert tail.headers["content-range"] == f"bytes 100-{size - 1}/{size}"

    suffix = client.get(url, headers={"Range": "bytes=-50"})
    assert suffix.status_code == 206 and suffix.content == raw[-50:]

    bad = client.get(url, headers={"Range": f"bytes={size + 10}-"})
    assert bad.status_code == 416
    assert bad.headers["content-range"] == f"bytes */{size}"

    assert client.get(url, headers={"Range": "bytes=oops"}).status_code == 200  # malformed: ignored


def test_video_hud_kind_serves_hud_file(client: TestClient, job_id: str, root: Path) -> None:
    hud = (root / "data/clip_hud.mp4").read_bytes()
    r = client.get(f"/api/jobs/{job_id}/video", params={"kind": "hud"}, headers={"Range": "bytes=0-9"})
    assert r.status_code == 206 and r.content == hud[:10]
    assert client.get(f"/api/jobs/{job_id}/video", params={"kind": "nope"}).status_code == 422
    assert client.get("/api/jobs/missing/video").status_code == 404


# =========================================================================== jobs + websocket
def test_analyze_rejects_bad_paths(client: TestClient) -> None:
    def post(**over: object) -> int:
        return client.post("/api/analyze", json={**ANALYZE_BODY, **over}).status_code

    assert post(video_path="data/missing.mp4") == 404
    assert post(video_path="../../etc/passwd") == 400
    assert post(video_path="data/../../outside.mp4") == 400
    assert post(video_path="config/court_endline.json") == 400  # not under data/ / not a video
    assert post(court_config_path="data/clip.mp4") == 400
    assert post(rule_profile="BOGUS") == 422
    assert post(metadata={"starting_server_jersey": 0}) == 422
    assert post(unknown_field=1) == 422


def test_websocket_streams_progress_events_and_completion(client: TestClient) -> None:
    body = {**ANALYZE_BODY, "metadata": {**ANALYZE_BODY["metadata"], "starting_server_jersey": 7}}
    jid = client.post("/api/analyze", json=body).json()["job_id"]
    msgs = ws_messages(client, jid)
    types = [m["type"] for m in msgs]
    assert types[0] == "status" and msgs[0]["status"] == "queued"
    assert msgs[-1] == {"type": "status", "status": "completed", "error": None}
    progress = [m for m in msgs if m["type"] == "progress"]
    assert [p["frame_idx"] for p in progress] == [0, 10, 20]
    assert all(p["stage"] == "perception" and p["total_frames"] == 392 for p in progress)
    events = [m["event"] for m in msgs if m["type"] == "event"]
    assert [e["event_id"] for e in events] == [f"R001-E{i:03d}" for i in range(1, 9)]
    for m in msgs:  # every frame is a valid discriminated JobMessage
        from pydantic import TypeAdapter

        TypeAdapter(JobMessage).validate_python(m)


def test_ws_terminal_job_replays_and_closes_immediately(root: Path) -> None:
    with build_client(root, poll=5.0) as c:  # a poll-then-close implementation would take >= 5 s
        jid = c.post("/api/analyze", json=ANALYZE_BODY).json()["job_id"]
        wait_for(c, jid, "completed")
        t0 = time.perf_counter()
        msgs = ws_messages(c, jid)
        elapsed = time.perf_counter() - t0
        assert elapsed < 2.0, f"closed after {elapsed:.2f}s; should not wait for the poll interval"
        assert msgs[-1]["status"] == "completed"
        assert sum(m["type"] == "event" for m in msgs) == 8  # full log replayed

        fid = c.post("/api/analyze", json={**ANALYZE_BODY, "video_path": "data/boom.mp4"}).json()["job_id"]
        wait_for(c, fid, "failed")
        t0 = time.perf_counter()
        fmsgs = ws_messages(c, fid)
        assert time.perf_counter() - t0 < 2.0
        assert fmsgs[-1]["status"] == "failed" and "synthetic failure" in fmsgs[-1]["error"]


def test_websocket_unknown_job_is_rejected(client: TestClient) -> None:
    with pytest.raises(WebSocketDisconnect), client.websocket_connect("/api/ws/jobs/nope"):
        pass


def test_failed_job_state(client: TestClient) -> None:
    jid = client.post("/api/analyze", json={**ANALYZE_BODY, "video_path": "data/boom.mp4"}).json()["job_id"]
    summary = wait_for(client, jid, "failed")
    assert "synthetic failure" in summary["error"]
    assert client.get(f"/api/jobs/{jid}/telemetry").status_code == 409
    assert client.patch(f"/api/jobs/{jid}/events/R001-E001", json={"note": "x"}).status_code == 409


# =========================================================================== telemetry
def test_telemetry_and_players(client: TestClient, job_id: str) -> None:
    t = client.get(f"/api/jobs/{job_id}/telemetry").json()
    assert t["status"] == "completed" and t["rule_profile"] == "NCAA_WOMEN"
    assert t["metadata"]["home_team"] == HOME
    assert t["video"]["has_hud"] is True and t["video"]["fps"] == FPS
    assert len(t["rallies"]) == 1 and len(t["rallies"][0]["events"]) == 8
    assert t["rallies"][0]["events"][0]["event_id"] == "R001-E001"
    assert t["segments"][0]["landing"]["is_in"] is True
    assert t["dvw"]["issues"] == [] and t["dvw"]["n_skill_plays"] == 8
    p = client.get(f"/api/jobs/{job_id}/players").json()
    assert len(p["frames"]) == 10 and p["frames"][0]["players"][0]["court_side"] == "side_a"
    assert client.get("/api/jobs/missing/telemetry").status_code == 404
    assert [j["job_id"] for j in client.get("/api/jobs").json()] == [job_id]


# =========================================================================== HITL
def event_of(client: TestClient, job_id: str, event_id: str) -> dict:
    evs = client.get(f"/api/jobs/{job_id}/telemetry").json()["rallies"][0]["events"]
    return next(e for e in evs if e["event_id"] == event_id)


def test_patch_jersey_marks_verified_and_regenerates_valid_dvw(
    client: TestClient, job_id: str, root: Path
) -> None:
    assert event_of(client, job_id, "R001-E001")["jersey_number"] is None
    r = client.patch(f"/api/jobs/{job_id}/events/R001-E001", json={"jersey_number": 7})
    assert r.status_code == 200
    body = r.json()
    assert body["event"]["jersey_number"] == 7 and body["event"]["verified"] is True
    assert body["dvw"]["issues"] == [] and body["dvw"]["n_skill_plays"] == 8

    exported = client.get(f"/api/jobs/{job_id}/export/dvw")
    assert exported.status_code == 200
    assert exported.headers["x-dvw-valid"] == "true"
    assert "attachment" in exported.headers["content-disposition"]
    text = exported.content.decode("latin-1")
    assert "*07SH" in text and HOME in text and AWAY in text

    dvw_file = root / "data/jobs" / job_id / "clip.dvw"
    dvw_file.write_bytes(exported.content)
    res = validate_dvw(dvw_file)
    assert isinstance(res, DvwValidation) and res.ok and res.n_skill_plays == 8

    assert event_of(client, job_id, "R001-E001")["verified"] is True
    assert event_of(client, job_id, "R001-E002")["verified"] is False  # others untouched


def test_patch_edits_all_fields_and_null_clears(client: TestClient, job_id: str) -> None:
    r = client.patch(
        f"/api/jobs/{job_id}/events/R001-E006",
        json={"skill": "A", "evaluation": "+", "jersey_number": 9, "court_side": "side_b",
              "start_zone": 2, "end_zone": 5, "note": "coach fix"},
    )
    ev = r.json()["event"]
    assert (ev["skill"], ev["evaluation"], ev["jersey_number"], ev["court_side"]) == ("A", "+", 9, "side_b")
    assert (ev["start_zone"], ev["end_zone"], ev["note"]) == (2, 5, "coach fix")
    assert ev["team_role"] == "away"  # kept consistent with court_side
    assert r.json()["dvw"]["issues"] == []

    cleared = client.patch(f"/api/jobs/{job_id}/events/R001-E006", json={"jersey_number": None, "end_zone": None})
    assert cleared.json()["event"]["jersey_number"] is None and cleared.json()["event"]["end_zone"] is None
    assert cleared.json()["event"]["skill"] == "A"  # unspecified fields keep their value


def test_patch_validation_errors(client: TestClient, job_id: str) -> None:
    url = f"/api/jobs/{job_id}/events/R001-E001"
    assert client.patch(url, json={"skill": "X"}).status_code == 422
    assert client.patch(url, json={"evaluation": "?"}).status_code == 422
    assert client.patch(url, json={"start_zone": 7}).status_code == 422
    assert client.patch(url, json={"jersey_number": 100}).status_code == 422
    assert client.patch(url, json={"skill": None}).status_code == 422
    assert client.patch(url, json={"mystery": 1}).status_code == 422
    assert client.patch(f"/api/jobs/{job_id}/events/R001-E099", json={"note": "x"}).status_code == 404
    assert client.patch("/api/jobs/missing/events/R001-E001", json={"note": "x"}).status_code == 404
    assert event_of(client, job_id, "R001-E001")["verified"] is False  # rejected edits changed nothing


def test_create_and_delete_events(client: TestClient, job_id: str) -> None:
    created = client.post(
        f"/api/jobs/{job_id}/events",
        json={"frame_idx": 100, "timestamp_s": 100 / FPS, "court_side": "side_b", "skill": "D",
              "evaluation": "+", "jersey_number": 4, "start_zone": 6, "end_zone": 3},
    )
    assert created.status_code == 201
    ev = created.json()["event"]
    assert ev["event_id"] == "R001-M001" and ev["verified"] is True and ev["committed"] is True
    assert created.json()["dvw"]["n_skill_plays"] == 9 and created.json()["dvw"]["issues"] == []
    events = client.get(f"/api/jobs/{job_id}/telemetry").json()["rallies"][0]["events"]
    assert [e["frame_idx"] for e in events] == sorted(e["frame_idx"] for e in events)  # kept in order
    assert [e["event_id"] for e in events].index("R001-M001") == 2  # between f81 and f123

    second = client.post(
        f"/api/jobs/{job_id}/events",
        json={"frame_idx": 110, "timestamp_s": 110 / FPS, "court_side": "side_b", "skill": "E"},
    )
    assert second.json()["event"]["event_id"] == "R001-M002"
    assert client.post(f"/api/jobs/{job_id}/events", json={"frame_idx": 1}).status_code == 422
    assert client.post(
        f"/api/jobs/{job_id}/events",
        json={"rally_id": 9, "frame_idx": 1, "timestamp_s": 0, "court_side": "side_a", "skill": "S"},
    ).status_code == 404

    deleted = client.delete(f"/api/jobs/{job_id}/events/R001-E002")
    assert deleted.status_code == 200 and deleted.json()["deleted_event_id"] == "R001-E002"
    assert deleted.json()["dvw"]["issues"] == [] and deleted.json()["dvw"]["n_skill_plays"] == 9
    ids = [e["event_id"] for e in client.get(f"/api/jobs/{job_id}/telemetry").json()["rallies"][0]["events"]]
    assert "R001-E002" not in ids
    assert client.delete(f"/api/jobs/{job_id}/events/R001-E002").status_code == 404


def test_edits_persist_across_restart(root: Path) -> None:
    with build_client(root) as c:
        jid = c.post("/api/analyze", json=ANALYZE_BODY).json()["job_id"]
        wait_for(c, jid, "completed")
        c.patch(f"/api/jobs/{jid}/events/R001-E001", json={"jersey_number": 11})
        c.delete(f"/api/jobs/{jid}/events/R001-E008")
    with build_client(root) as c2:  # new app, same data dir: jobs reload from data/jobs/
        assert [j["job_id"] for j in c2.get("/api/jobs").json()] == [jid]
        t = c2.get(f"/api/jobs/{jid}/telemetry").json()
        evs = t["rallies"][0]["events"]
        assert len(evs) == 7 and evs[0]["jersey_number"] == 11 and evs[0]["verified"] is True
        assert c2.get(f"/api/jobs/{jid}/players").json()["frames"]
        msgs = ws_messages(c2, jid)  # reloaded terminal jobs still replay + close
        assert msgs[-1]["status"] == "completed" and sum(m["type"] == "event" for m in msgs) == 7
        assert c2.get(f"/api/jobs/{jid}/export/dvw").status_code == 200
        assert c2.get(f"/api/jobs/{jid}/video", params={"kind": "hud"}).status_code == 200


# =========================================================================== calibration
def test_calibrate_preview_returns_frame_keypoints_and_rms(client: TestClient) -> None:
    r = client.post("/api/calibrate/preview",
                    json={"video_path": "data/clip.mp4", "court_config_path": "config/court_endline.json"})
    assert r.status_code == 200
    body = r.json()
    assert body["error"] is None and body["n_points"] == 12
    assert 0.0 < body["reprojection_rms_px"] < 10.0
    assert len(body["keypoint_names"]) == 12 and body["pixel_keypoints"]["net_left_floor"] == [1298.0, 534.0]
    img = cv2.imdecode(np.frombuffer(base64.b64decode(body["image_jpeg_b64"]), np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[:2] == (SIZE_WH[1], SIZE_WH[0])
    kinds = {s["kind"] for s in body["overlay"]}
    assert kinds == {"floor", "net", "antenna"} and all(len(s["points"]) >= 2 for s in body["overlay"])


def test_calibrate_preview_override_and_too_few_points(client: TestClient) -> None:
    moved = client.post("/api/calibrate/preview", json={
        "video_path": "data/clip.mp4", "court_config_path": "config/court_endline.json",
        "pixel_keypoints": {"net_left_antenna_top": [1304.0, 285.0], "net_right_antenna_top": None},
    }).json()
    assert moved["n_points"] == 11 and moved["pixel_keypoints"]["net_right_antenna_top"] is None
    assert moved["pixel_keypoints"]["net_left_antenna_top"] == [1304.0, 285.0]

    blank = client.post("/api/calibrate/preview", json={"video_path": "data/clip.mp4"}).json()
    assert blank["error"] and blank["reprojection_rms_px"] is None and blank["overlay"] == []
    assert blank["image_jpeg_b64"]  # the frame is still shown so the coach can start clicking


def test_calibrate_save_round_trips_into_config_dir(client: TestClient, root: Path) -> None:
    kps = load_court_profile(root / "config/court_endline.json").pixel_keypoints
    r = client.post("/api/calibrate/save", json={
        "video_path": "data/clip.mp4", "config_name": "court_clip", "rule_profile": "NCAA_MEN",
        "pixel_keypoints": {k: v for k, v in kps.items()},
    })
    assert r.status_code == 200 and r.json()["court_config_path"] == "config/court_clip.json"
    saved = load_court_profile(root / "config/court_clip.json")
    assert saved.rule_profile.value == "NCAA_MEN" and saved.image_size == SIZE_WH
    assert saved.source_video == "data/clip.mp4" and saved.pixel_keypoints["far_left_baseline"] == (1200.0, 405.0)
    assert any(c["path"] == "config/court_clip.json" for c in client.get("/api/configs").json()["court_configs"])

    few = client.post("/api/calibrate/save", json={
        "video_path": "data/clip.mp4", "config_name": "bad", "pixel_keypoints": {"far_left_baseline": [1.0, 2.0]}})
    assert few.status_code == 422 and not (root / "config/bad.json").exists()
    for name in ("../escape", "a/b", ""):
        assert client.post("/api/calibrate/save", json={
            "video_path": "data/clip.mp4", "config_name": name, "pixel_keypoints": {}}).status_code == 422
    assert client.post("/api/calibrate/preview", json={"video_path": "../x.mp4"}).status_code == 400


# =========================================================================== pipeline helpers
def test_with_server_jersey_only_fills_the_unattributed_opening_serve() -> None:
    first, second = make_events()[0], make_events()[1]
    filled = with_server_jersey(first, 7)
    assert filled.jersey_number == 7 and filled.note == "server_from_metadata"
    assert with_server_jersey(first, None) is first
    assert with_server_jersey(second, 7) is second  # not the opening serve
    already = first.model_copy(update={"jersey_number": 3})
    assert with_server_jersey(already, 7).jersey_number == 3  # OCR result is never overwritten


def test_player_frames_skip_unprojected_people() -> None:
    persons = {
        0: [
            TrackedPerson(track_id=1, bbox_xyxy=(0, 0, 1, 1), confidence=0.9, court_xy_m=(2.0, 3.0),
                          court_side="side_a", is_on_court=True, jersey_number=5),
            TrackedPerson(track_id=2, bbox_xyxy=(0, 0, 1, 1), confidence=0.9),  # no floor position
        ],
        1: [],
    }
    frames = player_frames_from(persons, FPS)
    assert [f.frame_idx for f in frames] == [0, 1] and frames[1].timestamp_s == pytest.approx(1 / FPS)
    assert [p.track_id for p in frames[0].players] == [1] and frames[0].players[0].jersey_number == 5
