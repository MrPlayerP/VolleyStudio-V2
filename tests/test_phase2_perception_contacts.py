"""Phase 2 tests: ball tracker fusion, person tracker 3D side invariance, contact detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv

from backend.brain.contact_detector import ContactDetector, reconstruct_anchored_rally
from backend.perception.ball_tracker import (
    IN_H,
    IN_W,
    WINDOW,
    BallTracker,
    RFDetrBallDetector,
    extract_peak,
)
from backend.perception.court_calibrator import calibrate, load_court_profile
from backend.perception.identity_ocr import IdentityExtractor, median_torso_lab, parse_jersey
from backend.perception.person_tracker import (
    PersonTracker,
    court_side_from_y,
    is_on_court,
    localize_person,
)
from backend.perception.pose_extractor import PoseExtractor
from backend.schemas.rules_config import RuleSetName, get_rule_profile
from backend.schemas.telemetry import (
    BallObservation2D,
    BoundingBox,
    CameraCalibration,
    ContactEvent,
    Keypoint2D,
    PlayerPose,
    TrackedPerson,
    VideoFrame,
)

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "data" / "golden_rally.mp4"
ENDLINE_CFG = ROOT / "config" / "court_endline.json"
RULES = get_rule_profile(RuleSetName.NCAA_WOMEN)
G = RULES.gravity_mps2
FPS = 30.0


# =========================================================================== synthetic camera
@dataclass(frozen=True)
class Cam:
    center: tuple[float, float, float]
    look_at: tuple[float, float, float]
    f: float
    size: tuple[int, int] = (1920, 1080)

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.f, 0, self.size[0] / 2], [0, self.f, self.size[1] / 2], [0, 0, 1.0]])

    @property
    def R(self) -> np.ndarray:
        c, tgt = np.asarray(self.center), np.asarray(self.look_at)
        z = (tgt - c) / np.linalg.norm(tgt - c)
        x = np.cross(z, [0.0, 0.0, 1.0])
        x /= np.linalg.norm(x)
        return np.vstack([x, np.cross(z, x), z])

    @property
    def P(self) -> np.ndarray:
        return self.K @ np.hstack([self.R, (-self.R @ np.asarray(self.center)).reshape(3, 1)])

    def project(self, xyz: np.ndarray) -> np.ndarray:
        xyz = np.atleast_2d(xyz)
        h = np.hstack([xyz, np.ones((len(xyz), 1))]) @ self.P.T
        return h[:, :2] / h[:, 2:3]

    def calib(self) -> CameraCalibration:
        H = self.P[:, [0, 1, 3]]
        H = H / H[2, 2]
        rvec, _ = cv2.Rodrigues(self.R)
        t = -self.R @ np.asarray(self.center)
        return CameraCalibration(
            image_size=self.size,
            K=self.K.tolist(),
            rvec=tuple(rvec.ravel()),
            tvec=tuple(t),
            R=self.R.tolist(),
            P=self.P.tolist(),
            H_court_to_image=H.tolist(),
            H_image_to_court=np.linalg.inv(H).tolist(),
            focal_estimated=False,
            reprojection_rms_px=0.0,
            reprojection_max_px=0.0,
            n_points=0,
            camera_center_m=self.center,
        )


ENDLINE = Cam((4.5, 27.0, 7.0), (4.5, 9.0, 0.5), 1400.0)
SIDELINE = Cam((-12.0, 9.0, 6.0), (4.5, 9.0, 0.5), 1200.0)


def _frame(idx: int = 0, shape: tuple[int, int] = (108, 192)) -> VideoFrame:
    return VideoFrame(frame_idx=idx, timestamp_s=idx / FPS, image=np.zeros((*shape, 3), np.uint8))


# =========================================================================== BallTracker
class FakeSession:
    """Mimics VballNetFastV1: input (1,9,288,512) -> sigmoid (1,3,288,512)."""

    def __init__(self, blob_xy: tuple[int, int] | None, peak: float = 0.9) -> None:
        self.blob_xy, self.peak, self.last_input = blob_xy, peak, None

    def get_inputs(self) -> list[object]:
        return [type("I", (), {"name": "input"})()]

    def run(self, _outputs: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.last_input = feed["input"]
        out = np.zeros((1, 3, IN_H, IN_W), np.float32)
        out[0, 0, 10, 10] = 0.99  # decoy in channel 0 (t-2) must be ignored
        if self.blob_xy is not None:
            x, y = self.blob_xy
            out[0, 2, y - 1 : y + 2, x - 1 : x + 2] = self.peak
        return [out]


def test_ball_tracker_9_frame_window_and_channel_2() -> None:
    sess = FakeSession((256, 144))  # centre of heatmap -> centre of a 192x108 frame
    bt = BallTracker(session=sess, suppress_static_fp=False, use_detector=False)  # type: ignore[arg-type]
    for i in range(12):
        obs = bt.update(_frame(i))
        assert obs is not None and obs.source == "vballnet"
        assert obs.pixel_xy == pytest.approx((96.0, 54.0), abs=0.5)  # scaled back to frame px
        inp = sess.last_input
        assert inp.shape == (1, WINDOW, IN_H, IN_W) and inp.dtype == np.float32
        assert 0.0 <= inp.min() and inp.max() <= 1.0
        assert len(bt.window) == min(i + 1, WINDOW)


def test_ball_tracker_window_order_and_normalisation() -> None:
    sess = FakeSession(None)
    bt = BallTracker(session=sess, use_detector=False)  # type: ignore[arg-type]
    for v in (0, 51, 102, 153, 204, 255, 255, 255, 255, 0):  # 10 frames -> oldest drops
        img = np.full((108, 192, 3), v, np.uint8)
        bt.update(VideoFrame(frame_idx=0, timestamp_s=0.0, image=img))
    chan_means = sess.last_input[0].mean(axis=(1, 2))
    assert chan_means[0] == pytest.approx(51 / 255, abs=1e-3)  # frame 0 dropped
    assert chan_means[-1] == pytest.approx(0.0)  # newest frame last
    assert bt.update(_frame()) is None  # below 0.5 confidence -> no vball peak


def test_extract_peak_threshold() -> None:
    hm = np.zeros((50, 50), np.float32)
    hm[20:23, 30:33] = 0.4
    assert extract_peak(hm, 0.5) is None
    hm[21, 31] = 0.8
    x, y, c = extract_peak(hm, 0.5)  # type: ignore[misc]
    assert (x, y) == pytest.approx((31.0, 21.0), abs=0.6) and c == pytest.approx(0.8)


def test_ball_tracker_fusion_rules() -> None:
    bt = BallTracker(session=FakeSession(None), detector=lambda _: [], max_coast_frames=0, use_detector=False)  # type: ignore[arg-type]
    # agreement -> fused
    o = bt.fuse(0, 0.0, (100.0, 100.0, 0.9), [(105.0, 102.0, 0.6)])
    assert o is not None and o.source == "fused" and 100 < o.pixel_xy[0] < 105
    # vball alone (motion blur) -> vballnet
    o = bt.fuse(1, 1 / FPS, (140.0, 100.0, 0.8), [])
    assert o is not None and o.source == "vballnet"
    # RF false positive far from vball and outside track gate -> vball wins
    o = bt.fuse(2, 2 / FPS, (180.0, 100.0, 0.8), [(900.0, 700.0, 0.9)])
    assert o is not None and o.source == "vballnet" and o.pixel_xy[0] == pytest.approx(180.0)
    # vball jumps out of gate while RF-DETR has an in-gate ball -> RF-DETR recovers
    o = bt.fuse(3, 3 / FPS, (1500.0, 900.0, 0.7), [(215.0, 101.0, 0.8)])
    assert o is not None and o.source == "rfdetr" and o.pixel_xy == (215.0, 101.0)
    # slow/static ball vball misses -> RF-DETR picks the candidate nearest to the track
    o = bt.fuse(4, 4 / FPS, None, [(1700.0, 50.0, 0.95), (220.0, 100.0, 0.5)])
    assert o is not None and o.source == "rfdetr" and o.pixel_xy == (220.0, 100.0)
    # nothing in gate and no vball -> None
    assert bt.fuse(5, 5 / FPS, None, [(1700.0, 50.0, 0.95)]) is None


def test_ball_tracker_coasting_interpolation() -> None:
    bt = BallTracker(session=FakeSession(None), detector=lambda _: [], max_coast_frames=2, use_detector=False)  # type: ignore[arg-type]
    assert bt.fuse(0, 0.0, (100.0, 100.0, 0.9), []) is not None
    assert bt.fuse(1, 1 / FPS, (120.0, 110.0, 0.9), []) is not None
    c1 = bt.fuse(2, 2 / FPS, None, [])
    assert c1 is not None and c1.source == "interpolated" and c1.pixel_xy == pytest.approx((140.0, 120.0))
    c2 = bt.fuse(3, 3 / FPS, None, [])
    assert c2 is not None and c2.source == "interpolated" and c2.pixel_xy == pytest.approx((160.0, 130.0))
    assert bt.fuse(4, 4 / FPS, None, []) is None  # beyond max_coast_frames=2


def test_ball_tracker_rejects_static_vballnet_fp() -> None:
    bt = BallTracker(session=FakeSession(None), detector=lambda _: [], static_min_hits=3, use_detector=False)  # type: ignore[arg-type]
    for i in range(4):
        bt.fuse(i, i / FPS, [(1725.0, 281.0, 0.89)], [])
    # Static hotspot is suppressed and does not coast; moving second peak is picked
    obs = bt.fuse(4, 4 / FPS, [(1725.0, 281.0, 0.89), (987.0, 242.0, 0.63)], [])
    assert obs is not None and obs.pixel_xy == pytest.approx((987.0, 242.0))


def test_rfdetr_ball_detector_filters_cls_37() -> None:
    class FakeModel:
        def predict(self, img: np.ndarray, threshold: float) -> sv.Detections:
            assert img.shape[2] == 3
            return sv.Detections(
                xyxy=np.array([[0, 0, 10, 10], [100, 100, 120, 120], [5, 5, 9, 9]], float),
                confidence=np.array([0.9, 0.8, 0.7]),
                class_id=np.array([1, 37, 37]),
            )

    det = RFDetrBallDetector.__new__(RFDetrBallDetector)
    det.model, det.threshold = FakeModel(), 0.3
    out = det(np.zeros((200, 200, 3), np.uint8))
    assert [(x, y) for x, y, _ in out] == [(110.0, 110.0), (7.0, 7.0)]


# =========================================================================== PersonTracker
class FakeBotSort:
    def __init__(self, rows: list[list[float]]) -> None:
        self.rows, self.seen = rows, None

    def update(self, dets: np.ndarray, frame: np.ndarray) -> np.ndarray:
        self.seen = dets
        return np.asarray(self.rows, dtype=np.float64).reshape(-1, 8)


def test_court_side_boundary_and_margin() -> None:
    assert court_side_from_y(8.999) == "side_a"
    assert court_side_from_y(9.0) == "side_b"
    assert is_on_court((-1.4, 19.4), 1.5) and not is_on_court((-1.6, 5.0), 1.5)
    assert not is_on_court((4.5, 20.0), 1.5)


@pytest.mark.parametrize("cam", [ENDLINE, SIDELINE], ids=["endline", "sideline"])
def test_person_tracker_court_side_is_view_invariant(cam: Cam) -> None:
    world = [(2.0, 3.0), (7.0, 8.95), (3.0, 9.05), (6.0, 15.0), (4.5, 21.5)]
    rows, expected = [], []
    for i, (x, y) in enumerate(world):
        fx, fy = cam.project(np.array([x, y, 0.0]))[0]
        top = cam.project(np.array([x, y, 1.8]))[0][1]
        rows.append([fx - 30, top, fx + 30, fy, i + 1, 0.9, 0, i])
        expected.append(("side_a" if y < 9.0 else "side_b", (x, y)))
    detector_out = np.array([[r[0], r[1], r[2], r[3], r[5], 1.0] for r in rows] + [[0, 0, 9, 9, 0.9, 37.0]])
    botsort = FakeBotSort(rows)
    pt = PersonTracker(detector=lambda _: detector_out.astype(np.float32), tracker=botsort)
    people = pt.update(_frame(), cam.calib())
    assert botsort.seen.shape == (len(world), 6) and np.all(botsort.seen[:, 5] == 1)  # ball filtered
    assert len(people) == len(world)
    for p, (side, (x, y)) in zip(people, expected, strict=True):
        assert p.court_side == side
        assert p.court_xy_m == pytest.approx((x, y), abs=0.02)  # foot midpoint -> 3D floor
        assert p.is_on_court == (y <= 19.5)
    assert not people[-1].is_on_court  # 21.5 m: beyond margin (bench/spectator)


def test_localize_person_uses_foot_midpoint() -> None:
    fx, fy = ENDLINE.project(np.array([4.5, 12.0, 0.0]))[0]
    p = localize_person(ENDLINE.calib(), (fx - 40, fy - 200, fx + 40, fy), track_id=3, confidence=0.8)
    assert p.court_xy_m == pytest.approx((4.5, 12.0), abs=0.02) and p.court_side == "side_b"


# =========================================================================== pose + identity
def _person(tid: int, on: bool = True) -> TrackedPerson:
    return TrackedPerson(
        track_id=tid, bbox_xyxy=(20, 10, 60, 100), confidence=0.9, court_xy_m=(4.0, 5.0),
        court_side="side_a", is_on_court=on,
    )


def test_pose_extractor_on_court_only() -> None:
    calls: list[list[list[float]]] = []

    def fake_pose(img: np.ndarray, boxes: list[list[float]]) -> tuple[np.ndarray, np.ndarray]:
        calls.append(boxes)
        n = len(boxes)
        return np.random.rand(n, 17, 2) * 50, np.full((n, 17), 0.8, np.float32)

    poses = PoseExtractor(fake_pose).extract(_frame(), [_person(1), _person(2, on=False), _person(3)])
    assert [p.track_id for p in poses] == [1, 3] and len(calls[0]) == 2
    assert all(len(p.keypoints) == 17 for p in poses)
    assert PoseExtractor(fake_pose).extract(_frame(), [_person(2, on=False)]) == []


def _pose(tid: int = 1) -> PlayerPose:
    return PlayerPose(
        track_id=tid,
        bbox=BoundingBox(x1=0, y1=0, x2=100, y2=200, confidence=0.9, class_id=1, class_name="person"),
        keypoints=[Keypoint2D(x=50, y=50, confidence=0.9) for _ in range(17)],
    )


def test_identity_lab_and_jersey_voting() -> None:
    assert [parse_jersey(s) for s in ("7", "12", "99", "0", "100", "07", "ab", "")] == [7, 12, 99, None, None, None, None, None]
    img = np.full((200, 100, 3), (200, 40, 40), np.uint8)  # blue-ish BGR torso
    L, _a, b = median_torso_lab(img)
    assert 0 < L < 100 and b < -20

    seq = iter([("12", 0.9), ("17", 0.4), ("12", 0.8), ("x", 0.99), ("12", 0.1)])
    ident = IdentityExtractor(lambda _c: next(seq), min_conf=0.2, ocr_every=1)
    for f in range(5):
        out = ident.update(img, [_pose()], frame_idx=f)
    assert out[0].jersey_number == "12" and out[0].jersey_confidence == pytest.approx(1.7 / 2.1, abs=1e-6)
    assert out[0].torso_lab_color is not None


# =========================================================================== ContactDetector
def _arc(p0: np.ndarray, p1: np.ndarray, n: int) -> np.ndarray:
    """Ballistic positions for frames 0..n-1 going from p0 (frame 0) to p1 (frame n)."""
    T = n / FPS
    v0 = (p1 - p0) / T + np.array([0.0, 0.0, 0.5 * G * T])
    t = np.arange(n)[:, None] / FPS
    return p0 + v0 * t - np.array([0.0, 0.0, 0.5 * G]) * t**2


# serve (wrist) -> pass (elbow) -> set (head) -> spike (wrist); (frame, ball xyz, limb)
RALLY = [
    (10, np.array([4.5, 17.0, 2.6]), "wrist"),
    (40, np.array([3.0, 5.0, 0.9]), "elbow"),
    (60, np.array([5.0, 7.5, 2.1]), "head"),
    (80, np.array([7.0, 7.8, 3.0]), "wrist"),
]
TOSS = np.array([4.5, 17.0, 1.8])
END = (89, np.array([5.5, 13.0, 0.3]))
KP_IDX = {"wrist": 9, "elbow": 7, "head": 0}


def _synthetic_rally(cam: Cam, noise_px: float = 0.3):
    rng = np.random.default_rng(1)
    pos: list[np.ndarray] = [_arc(TOSS, RALLY[0][1], RALLY[0][0])]  # pre-serve toss (gravity only)
    frames: list[int] = list(range(RALLY[0][0]))
    for k, (f0, p0, _) in enumerate(RALLY):
        f1, p1 = (RALLY[k + 1][0], RALLY[k + 1][1]) if k + 1 < len(RALLY) else (END[0] + 1, END[1])
        pos.append(_arc(p0, p1, f1 - f0))
        frames += list(range(f0, f1))
    world = np.vstack(pos)
    px = cam.project(world) + rng.normal(0, noise_px, (len(world), 2))
    obs = [
        BallObservation2D(frame_idx=f, timestamp_s=f / FPS, pixel_xy=(float(x), float(y)), confidence=0.9)
        for f, (x, y) in zip(frames, px, strict=True)
    ]
    persons: dict[int, list[TrackedPerson]] = {}
    poses: dict[int, list[PlayerPose]] = {}
    for tid, (f, p, limb) in enumerate(RALLY, start=1):
        foot = cam.project(np.array([p[0], p[1], 0.0]))[0]
        head = cam.project(np.array([p[0], p[1], 1.8]))[0]
        ball = cam.project(p)[0]
        bbox = (foot[0] - 25, head[1], foot[0] + 25, foot[1])
        person = localize_person(cam.calib(), bbox, track_id=tid, confidence=0.9)
        kps = [Keypoint2D(x=foot[0], y=foot[1], confidence=0.9) for _ in range(17)]  # far from ball
        kps[KP_IDX[limb]] = Keypoint2D(x=float(ball[0]), y=float(ball[1]), confidence=0.9)
        pose = PlayerPose(
            track_id=tid,
            bbox=BoundingBox(x1=bbox[0], y1=bbox[1], x2=bbox[2], y2=bbox[3], confidence=0.9, class_id=1, class_name="person"),
            keypoints=kps,
        )
        # distractor far from the ball on the other side of the net
        far = cam.project(np.array([1.0, 2.0 if p[1] > 9 else 16.0, 0.0]))[0]
        d_person = localize_person(cam.calib(), (far[0] - 25, far[1] - 120, far[0] + 25, far[1]), track_id=100 + tid, confidence=0.9)
        d_pose = PlayerPose(
            track_id=100 + tid,
            bbox=BoundingBox(x1=far[0] - 25, y1=far[1] - 120, x2=far[0] + 25, y2=far[1], confidence=0.9, class_id=1, class_name="person"),
            keypoints=[Keypoint2D(x=far[0], y=far[1] - 60, confidence=0.9) for _ in range(17)],
        )
        persons[f] = [d_person, person]
        poses[f] = [d_pose, pose]
    return obs, persons, poses


@pytest.mark.parametrize("cam", [ENDLINE, SIDELINE], ids=["endline", "sideline"])
def test_contact_detector_synthetic_rally(cam: Cam) -> None:
    obs, persons, poses = _synthetic_rally(cam)
    events = ContactDetector().detect(obs, persons, poses)
    assert [e.frame_idx for e in events] == [f for f, _, _ in RALLY]
    assert [e.body_part for e in events] == [b for _, _, b in RALLY]
    assert [e.player_track_id for e in events] == [1, 2, 3, 4]
    assert [e.court_side for e in events] == ["side_b", "side_a", "side_a", "side_a"]
    for e, (_, p, _) in zip(events, RALLY, strict=True):
        assert e.anchor_xyz_m is not None
        assert e.anchor_xyz_m[:2] == pytest.approx(tuple(p[:2]), abs=0.05)
        assert abs(e.anchor_xyz_m[2] - p[2]) < 0.8
        assert 0.0 <= e.confidence <= 1.0 and e.accel_px_s2 > 0


def test_contact_detector_ignores_spike_without_player() -> None:
    obs, persons, poses = _synthetic_rally(ENDLINE)
    events = ContactDetector().detect(obs, {}, {})
    assert events == []
    events = ContactDetector().detect(obs, persons, {k: v[:1] for k, v in poses.items()})  # distractors only
    assert events == []


def test_contact_detector_refractory_suppression() -> None:
    def line(spikes: list[int]) -> list[BallObservation2D]:
        x, y, vx, out = 100.0, 500.0, 20.0, []
        targets = dict(zip(spikes, (-36.0, 10.0), strict=True))  # 1st spike is the stronger one
        for f in range(60):
            vx = targets.get(f, vx)
            x += vx
            out.append(BallObservation2D(frame_idx=f, timestamp_s=f / FPS, pixel_xy=(x, y)))
        return out

    det = ContactDetector(refractory_frames=5)
    assert [obs_i for obs_i, _ in det.candidates(line([20, 23]))] == [19]  # 3 frames apart -> suppressed
    assert [i for i, _ in det.candidates(line([20, 30]))] == [19, 29]  # outside window -> both kept
    assert [i for i, _ in ContactDetector(refractory_frames=2).candidates(line([20, 23]))] == [19, 22]


@pytest.mark.parametrize("cam", [ENDLINE, SIDELINE], ids=["endline", "sideline"])
def test_reconstruct_anchored_rally_handoff(cam: Cam, monkeypatch: pytest.MonkeyPatch) -> None:
    import backend.brain.physics_3d as phys

    obs, persons, poses = _synthetic_rally(cam)
    contacts = ContactDetector().detect(obs, persons, poses)
    seen: list[tuple[float, float, float] | None] = []
    real = phys.fit_ballistic_segment

    def spy(observations, calib, rule, **kw):  # type: ignore[no-untyped-def]
        seen.append(kw.get("anchor_xyz_m"))
        return real(observations, calib, rule, **kw)

    monkeypatch.setattr(phys, "fit_ballistic_segment", spy)
    segs = reconstruct_anchored_rally(obs, contacts, cam.calib(), RULES)
    assert len(segs) == 5  # toss + one arc per contact
    assert seen == [None, *(c.anchor_xyz_m for c in contacts)]  # each arc anchored at its start contact
    for seg, (f, p, _) in zip(segs[1:], RALLY, strict=True):
        assert seg.start_frame == f
        assert np.linalg.norm(np.asarray(seg.p0_m) - p) < 1.5
        assert seg.rms_reproj_px < 5.0


def test_reconstruct_without_anchor_still_splits() -> None:
    obs, _, _ = _synthetic_rally(ENDLINE)
    contacts = [
        ContactEvent(frame_idx=f, timestamp_s=f / FPS, ball_px=(0, 0), confidence=0.5, accel_px_s2=1.0)
        for f, _, _ in RALLY
    ]
    assert len(reconstruct_anchored_rally(obs, contacts, ENDLINE.calib(), RULES)) == 5


# =========================================================================== integration smoke
needs_assets = pytest.mark.skipif(
    not GOLDEN.exists() or not (ROOT / "weights/VballNetFastV1.onnx").exists(),
    reason="golden video or weights missing",
)


@needs_assets
def test_integration_smoke_golden_rally() -> None:
    from backend.ingest.stream_reader import StreamReader

    calib = None
    if ENDLINE_CFG.exists():
        prof = load_court_profile(ENDLINE_CFG)
        with StreamReader(GOLDEN, max_frames=1) as r:
            first = next(iter(r))
        calib = calibrate(prof, image_size=(first.image.shape[1], first.image.shape[0]))

    ball = BallTracker()
    persons_t = PersonTracker()
    pose_x = PoseExtractor()
    ident = IdentityExtractor(ocr_every=30)
    observations: list[BallObservation2D] = []
    persons_by_frame: dict[int, list[TrackedPerson]] = {}
    poses_by_frame: dict[int, list[PlayerPose]] = {}

    assert "CoreMLExecutionProvider" in ball.session.get_providers() or "CPUExecutionProvider" in ball.session.get_providers()
    with StreamReader(GOLDEN, max_frames=60) as reader:
        for frame in reader:
            obs = ball.update(frame)
            if obs is not None:
                assert isinstance(BallObservation2D.model_validate(obs.model_dump()), BallObservation2D)
                observations.append(obs)
            if calib is None:
                continue
            people = persons_t.update(frame, calib)
            persons_by_frame[frame.frame_idx] = people
            poses = pose_x.extract(frame, people)
            for p in poses:
                assert len(p.keypoints) == 17
            poses_by_frame[frame.frame_idx] = ident.update(frame.image, poses, frame.frame_idx)

    assert all(0 <= o.pixel_xy[0] <= 1920 and 0 <= o.pixel_xy[1] <= 1024 for o in observations)
    if calib is None:
        pytest.skip("config/court_endline.json missing: calibration-dependent checks skipped")
    for plist in persons_by_frame.values():
        for p in plist:
            TrackedPerson.model_validate(p.model_dump())
            assert p.court_side == ("side_a" if p.court_xy_m[1] < 9.0 else "side_b")  # type: ignore[index]
    contacts = ContactDetector().detect(observations, persons_by_frame, poses_by_frame)
    for c in contacts:
        ContactEvent.model_validate(c.model_dump())
    if len(observations) >= 4:
        reconstruct_anchored_rally(observations, contacts, calib, RULES)
