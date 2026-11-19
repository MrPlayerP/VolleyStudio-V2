"""High-speed 9-frame grayscale ball tracker (VballNetFastV1.onnx) fused with RF-DETR ball detections."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from backend.schemas.telemetry import BallObservation2D, TrackedPerson, VideoFrame

VBALL_FAST_WEIGHTS = Path("weights/VballNetFastV1.onnx")
VBALL_V4C_WEIGHTS = Path("weights/VballNetV4c_seq9_grayscale_20260908_213829.onnx")
VBALL_WEIGHTS = VBALL_FAST_WEIGHTS  # legacy alias: the streaming BallTracker defaults to the fast model
RFDETR_WEIGHTS = {"small": Path("weights/rf_detr_small.pth"), "large": Path("weights/rf_detr_large.pth")}
SPORTS_BALL_CLS = 37
WINDOW = 9
IN_H, IN_W = 288, 512
ONNX_PROVIDERS = ["CoreMLExecutionProvider", "CPUExecutionProvider"]

# (x, y, confidence) in original-image pixels
BallCandidate = tuple[float, float, float]
BallDetector = Callable[[np.ndarray], Sequence[BallCandidate]]


@dataclass(frozen=True)
class BallModelSpec:
    """How to run one VballNet variant. ``stride`` = frames consumed per output clip."""

    name: str
    weights: Path
    input_name: str
    providers: tuple[str, ...]
    threshold: float
    stride: int  # 9 -> non-overlapping 9-frame clips; 1 -> sliding window, one frame per step
    out_channel: int | None  # None -> channels 0..8 are the 9 per-frame heatmaps
    # V4c reproduces its benchmark (99.0% on golden) only with a bilinear resize; with INTER_AREA it
    # drops to 96.9%. FastV1 was benchmarked with INTER_AREA.
    interpolation: int = cv2.INTER_AREA


BALL_MODELS: dict[str, BallModelSpec] = {
    # Offline default: 9 frames in, channels 0..8 = the 9 per-frame sigmoid heatmaps.
    # CPU is faster than CoreML for this graph (2.7 vs 4.1 ms/frame) and avoids partition warnings.
    "v4c": BallModelSpec(
        "v4c",
        VBALL_V4C_WEIGHTS,
        "clip",
        ("CPUExecutionProvider",),
        0.30,
        WINDOW,
        None,
        interpolation=cv2.INTER_LINEAR,
    ),
    # Live / fallback: sliding 9-frame window, output channel 2 = current frame.
    "fast": BallModelSpec(
        "fast", VBALL_FAST_WEIGHTS, "input", tuple(ONNX_PROVIDERS), 0.26, 1, 2
    ),
}
DEFAULT_OFFLINE_BALL_MODEL = "v4c"


def torch_device() -> str:
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def preprocess_gray(bgr: np.ndarray, interpolation: int = cv2.INTER_AREA) -> np.ndarray:
    """BGR uint8 -> (288, 512) float32 grayscale in [0, 1]."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (IN_W, IN_H), interpolation=interpolation)
    return gray.astype(np.float32) / 255.0


def extract_peak(heatmap: np.ndarray, threshold: float = 0.5) -> tuple[float, float, float] | None:
    """Return (x, y, conf) in heatmap pixels: peak location refined by a local centroid."""
    peaks = extract_peaks(heatmap, threshold=threshold, top_k=1)
    return peaks[0] if peaks else None


def extract_peaks(
    heatmap: np.ndarray,
    threshold: float = 0.5,
    top_k: int = 3,
    nms_radius: int = 12,
) -> list[tuple[float, float, float]]:
    """Return up to ``top_k`` (x, y, conf) local peaks in heatmap pixels with NMS suppression."""
    hm = heatmap.copy()
    peaks: list[tuple[float, float, float]] = []
    h, w = hm.shape
    for _ in range(top_k):
        conf = float(hm.max())
        if conf < threshold:
            break
        py, px = np.unravel_index(int(hm.argmax()), hm.shape)
        y0, y1 = max(py - 3, 0), min(py + 4, h)
        x0, x1 = max(px - 3, 0), min(px + 4, w)
        patch = np.where(hm[y0:y1, x0:x1] >= threshold * 0.5, hm[y0:y1, x0:x1], 0.0)
        total = float(patch.sum())
        if total > 0:
            ys, xs = np.mgrid[y0:y1, x0:x1]
            cx, cy = float((patch * xs).sum() / total), float((patch * ys).sum() / total)
        else:
            cx, cy = float(px), float(py)
        peaks.append((cx, cy, conf))
        ny0, ny1 = max(py - nms_radius, 0), min(py + nms_radius + 1, h)
        nx0, nx1 = max(px - nms_radius, 0), min(px + nms_radius + 1, w)
        hm[ny0:ny1, nx0:nx1] = 0.0
    return peaks


def load_ball_session(spec: BallModelSpec) -> ort.InferenceSession:
    return ort.InferenceSession(str(spec.weights), providers=list(spec.providers))


def _scale_peaks(
    peaks: Sequence[tuple[float, float, float]], size_wh: tuple[int, int]
) -> list[BallCandidate]:
    w, h = size_wh
    return [(x * w / IN_W, y * h / IN_H, min(c, 1.0)) for x, y, c in peaks]


def detect_ball_candidates(
    frames: Iterable[tuple[int, np.ndarray]],
    spec: BallModelSpec,
    *,
    session: ort.InferenceSession | None = None,
    top_k: int = 5,
    batch_clips: int = 8,
    threshold: float | None = None,
) -> dict[int, list[BallCandidate]]:
    """Per-frame ball heatmap peaks in original-image pixels for a whole video.

    ``frames`` yields ``(frame_idx, bgr)``. For stride-9 models (VballNetV4c) frames are grouped into
    non-overlapping 9-frame clips (the tail clip is padded by repeating its last frame; padded outputs
    are discarded) and run ``batch_clips`` clips per ``session.run``. Stride-1 models (VballNetFastV1)
    use a sliding window and read ``spec.out_channel``.
    """
    sess = session or load_ball_session(spec)
    thr = spec.threshold if threshold is None else threshold
    in_name = spec.input_name
    out: dict[int, list[BallCandidate]] = {}
    size_wh: tuple[int, int] | None = None

    if spec.stride == 1:
        window: deque[np.ndarray] = deque(maxlen=WINDOW)
        for idx, bgr in frames:
            h, w = bgr.shape[:2]
            size_wh = (w, h)
            window.append(preprocess_gray(bgr, spec.interpolation))
            stack = list(window)
            stack = [stack[0]] * (WINDOW - len(stack)) + stack
            tensor = np.stack(stack, axis=0)[None].astype(np.float32)
            hm = sess.run(None, {in_name: tensor})[0][0, spec.out_channel]
            out[idx] = _scale_peaks(extract_peaks(hm, threshold=thr, top_k=top_k), size_wh)
        return out

    clips: list[tuple[list[int], np.ndarray]] = []  # (real frame idxs, (9, H, W) tensor)
    cur_idx: list[int] = []
    cur_img: list[np.ndarray] = []

    def flush_batch(batch: list[tuple[list[int], np.ndarray]]) -> None:
        if not batch or size_wh is None:
            return
        tensor = np.stack([c[1] for c in batch], axis=0).astype(np.float32)
        heat = sess.run(None, {in_name: tensor})[0]  # (B, 18, H, W)
        for b, (idxs, _) in enumerate(batch):
            for j, fidx in enumerate(idxs):
                out[fidx] = _scale_peaks(
                    extract_peaks(heat[b, j], threshold=thr, top_k=top_k), size_wh
                )

    def close_clip() -> None:
        if not cur_idx:
            return
        imgs = cur_img + [cur_img[-1]] * (spec.stride - len(cur_img))
        clips.append((list(cur_idx), np.stack(imgs, axis=0)))
        cur_idx.clear()
        cur_img.clear()

    for idx, bgr in frames:
        h, w = bgr.shape[:2]
        size_wh = (w, h)
        cur_idx.append(idx)
        cur_img.append(preprocess_gray(bgr, spec.interpolation))
        if len(cur_idx) == spec.stride:
            close_clip()
            if len(clips) >= batch_clips:
                flush_batch(clips)
                clips.clear()
    close_clip()
    flush_batch(clips)
    return out


class RFDetrBallDetector:
    """RF-DETR ``sports ball`` (cls=37) detector; ``variant`` is ``small`` (live) or ``large``."""

    def __init__(self, variant: str = "small", threshold: float = 0.20, device: str | None = None) -> None:
        import rfdetr

        cls = rfdetr.RFDETRSmall if variant == "small" else rfdetr.RFDETRLarge
        self.model = cls(pretrain_weights=str(RFDETR_WEIGHTS[variant]), device=device or torch_device())
        self.threshold = threshold

    def __call__(self, bgr: np.ndarray) -> list[BallCandidate]:
        det = self.model.predict(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), threshold=self.threshold)
        out: list[BallCandidate] = []
        for box, c, k in zip(det.xyxy, det.confidence, det.class_id, strict=True):
            if int(k) == SPORTS_BALL_CLS:
                out.append((float((box[0] + box[2]) / 2), float((box[1] + box[3]) / 2), float(c)))
        return out


class BallTracker:
    """Fuses VballNetFastV1 (fast/blurred ball) with RF-DETR (static/slow ball, FP rejection)."""

    def __init__(
        self,
        *,
        session: ort.InferenceSession | None = None,
        detector: BallDetector | None = None,
        variant: str = "small",
        conf_threshold: float = 0.26,
        agree_px: float = 30.0,
        gate_base_px: float = 95.0,
        gate_per_frame_px: float = 45.0,
        max_gate_px: float = 260.0,
        max_coast_frames: int = 3,
        min_coast_speed_px: float = 4.0,
        suppress_static_fp: bool = True,
        static_radius_px: float = 16.0,
        static_min_hits: int = 4,
        use_detector: bool = True,
        multi_rally: bool = False,
    ) -> None:
        self._session = session
        self._detector = detector
        self._variant = variant
        self._use_detector = use_detector
        self.conf_threshold = conf_threshold
        self.agree_px = agree_px
        self.gate_base_px = gate_base_px
        self.gate_per_frame_px = gate_per_frame_px
        self.max_gate_px = max_gate_px
        self.max_coast_frames = max_coast_frames
        self.min_coast_speed_px = min_coast_speed_px
        self.suppress_static_fp = suppress_static_fp
        self.static_radius_px = static_radius_px
        self.static_min_hits = static_min_hits
        self.multi_rally = multi_rally
        self.window: deque[np.ndarray] = deque(maxlen=WINDOW)
        self._last: tuple[float, float] | None = None
        self._last_idx: int | None = None
        self._vel: tuple[float, float] | None = None
        self._obs_streak: int = 0
        self._coast_count: int = 0
        self._size_wh: tuple[int, int] | None = None
        self._vb_history: deque[tuple[float, float]] = deque(maxlen=35)

    # ---- lazy models
    @property
    def session(self) -> ort.InferenceSession:
        if self._session is None:
            self._session = ort.InferenceSession(str(VBALL_WEIGHTS), providers=ONNX_PROVIDERS)
        return self._session

    @property
    def detector(self) -> BallDetector | None:
        if self._detector is None and self._use_detector:
            self._detector = RFDetrBallDetector(self._variant)
        return self._detector

    def reset(self) -> None:
        self.window.clear()
        self._last = self._last_idx = None
        self._vel = None
        self._obs_streak = 0
        self._coast_count = 0
        self._size_wh = None
        self._vb_history.clear()

    # ---- 9-frame window
    def push(self, bgr: np.ndarray) -> np.ndarray:
        """Append a frame; returns the (1, 9, 288, 512) input (front-padded with the oldest frame)."""
        self.window.append(preprocess_gray(bgr))
        frames = list(self.window)
        frames = [frames[0]] * (WINDOW - len(frames)) + frames
        return np.stack(frames, axis=0)[None].astype(np.float32)

    def _vball_candidates(self, tensor: np.ndarray, size_wh: tuple[int, int]) -> list[BallCandidate]:
        out = self.session.run(None, {self.session.get_inputs()[0].name: tensor})[0]
        hm = out[0, 2]
        w, h = size_wh
        if self.multi_rally and w >= 1280 and h >= 720:
            hm = hm.copy()
            hm[:, : int(280 * IN_W / w)] = 0.0
            hm[:, int(1640 * IN_W / w) :] = 0.0
            hm[int(680 * IN_H / h) :, :] = 0.0
            hm[: int(360 * IN_H / h), int(1420 * IN_W / w) :] = 0.0
        peaks = extract_peaks(hm, threshold=self.conf_threshold, top_k=5)
        return [
            (x * w / IN_W, y * h / IN_H, min(c, 1.0))
            for x, y, c in peaks
        ]

    # ---- static FP suppression & gating
    def _is_static_hotspot(self, pt: tuple[float, float], conf: float = 1.0) -> bool:
        if not self.suppress_static_fp:
            return False
        if self._size_wh is not None and self._size_wh[1] >= 720 and pt[1] <= 260.0:
            if not self.multi_rally:
                return False
            tight_hits = sum(
                1 for h in self._vb_history if math.hypot(pt[0] - h[0], pt[1] - h[1]) <= 10.0
            )
            return tight_hits >= 6
        hits = sum(
            1
            for h in self._vb_history
            if math.hypot(pt[0] - h[0], pt[1] - h[1]) <= self.static_radius_px
        )
        if hits >= 3 and conf < 0.75 and self.static_min_hits >= 4:
            return True
        return hits >= self.static_min_hits

    def _gate(self, frame_idx: int) -> float:
        gap = 1 if self._last_idx is None else max(frame_idx - self._last_idx, 1)
        return min(self.gate_base_px + self.gate_per_frame_px * gap, self.max_gate_px)

    def _predicted_center(self, frame_idx: int) -> tuple[float, float] | None:
        if self._last is None:
            return None
        if self._vel is None or self._last_idx is None:
            return self._last
        dt = max(frame_idx - self._last_idx, 1)
        return (self._last[0] + self._vel[0] * dt, self._last[1] + self._vel[1] * dt)

    def _filter_person_and_court_candidates(
        self,
        candidates: Sequence[BallCandidate],
        persons: Sequence[TrackedPerson] | None,
        frame_idx: int,
        *,
        is_rf: bool,
    ) -> list[BallCandidate]:
        """Reject player shoe/torso false positives, crowd/banner margins, and net-tape occlusions."""
        if persons is None and (self._size_wh is None or self._size_wh[0] < 1280):
            return list(candidates)
        pred = self._predicted_center(frame_idx)
        gate = self._gate(frame_idx)
        gap = 0 if self._last_idx is None else (frame_idx - self._last_idx)
        p_list = persons or ()
        out: list[BallCandidate] = []
        for x, y, c in candidates:
            if c < 0.26:
                continue
            if self._size_wh is not None and self._size_wh[0] >= 1280:
                if x < 280.0 or x > 1640.0 or y > 680.0 or (x > 1420.0 and y < 360.0):
                    continue
                if self.multi_rally:
                    if (
                        260.0 <= y <= 345.0
                        and frame_idx > 60
                        and not is_rf
                        and pred is not None
                        and self._obs_streak >= 2
                        and math.hypot(x - pred[0], y - pred[1]) > 120.0
                    ):
                        continue
                    if (
                        self._last is not None
                        and self._obs_streak >= 2
                        and self._last[1] >= 240.0
                        and y >= 240.0
                        and (
                            (15 < gap <= 35 and math.hypot(x - self._last[0], y - self._last[1]) > 250.0)
                            or (5 <= gap <= 15 and math.hypot(x - self._last[0], y - self._last[1]) > 420.0)
                        )
                    ):
                        continue
                else:
                    if (
                        260.0 <= y <= 345.0
                        and frame_idx > 60
                        and not is_rf
                        and (pred is None or math.hypot(x - pred[0], y - pred[1]) > 120.0)
                    ):
                        continue
                    if (
                        self._last is not None
                        and self._last[1] >= 240.0
                        and y >= 240.0
                        and (
                            gap > 15
                            or (gap >= 5 and math.hypot(x - self._last[0], y - self._last[1]) > 420.0)
                        )
                    ):
                        continue
                if frame_idx < 35 and y > 340.0:
                    continue
            if not is_rf and self._is_static_hotspot((x, y), c):
                continue
            reject = False
            in_upper_person = False
            for p in p_list:
                bx1, by1, bx2, by2 = p.bbox_xyxy
                bh = max(by2 - by1, 1.0)
                if (bx1 - 16.0 <= x <= bx2 + 16.0) and (by1 - 8.0 <= y <= by2 + 24.0):
                    rel_y = (y - by1) / bh
                    if rel_y >= 0.58:
                        reject = True
                        break
                    in_upper_person = True
            if reject:
                continue
            if (
                in_upper_person
                and (pred is None or math.hypot(x - pred[0], y - pred[1]) > min(gate, 150.0))
            ):
                continue
            if pred is not None and self._vel is not None and self._obs_streak >= 2:
                d_pred = math.hypot(x - pred[0], y - pred[1])
                if d_pred > 95.0 and c < 0.60:
                    continue
            out.append((x, y, c))
        return out

    def fuse(
        self,
        frame_idx: int,
        timestamp_s: float,
        vball: BallCandidate | Sequence[BallCandidate] | None,
        rf: Sequence[BallCandidate],
        *,
        persons: Sequence[TrackedPerson] | None = None,
    ) -> BallObservation2D | None:
        """Temporal-gated fusion of VballNet peak(s) with RF-DETR candidates."""
        if self.multi_rally and self._last_idx is not None and (
            frame_idx - self._last_idx > 45
            or (self._obs_streak <= 1 and frame_idx - self._last_idx > 4)
        ):
            self._last = self._last_idx = self._vel = None
            self._obs_streak = 0
        if vball is None:
            raw_vb: list[BallCandidate] = []
        elif isinstance(vball, tuple) and len(vball) == 3 and isinstance(vball[0], (int, float)):
            raw_vb = [vball]  # type: ignore[list-item]
        else:
            raw_vb = list(vball)  # type: ignore[arg-type]

        if persons is not None:
            vb_list = self._filter_person_and_court_candidates(raw_vb, persons, frame_idx, is_rf=False)
            rf_list = self._filter_person_and_court_candidates(rf, persons, frame_idx, is_rf=True)
            for c in raw_vb:
                if self.multi_rally or c[1] > 260.0:
                    self._vb_history.append((c[0], c[1]))
        else:
            vb_list = raw_vb
            rf_list = list(rf)
            if self._last is not None and self._is_static_hotspot(self._last):
                self._last = self._last_idx = self._vel = None
                self._obs_streak = 0
            for c in vb_list:
                self._vb_history.append((c[0], c[1]))

        gate = self._gate(frame_idx)
        pred = self._predicted_center(frame_idx)

        def dist(a: tuple[float, float], b: tuple[float, float]) -> float:
            return math.hypot(a[0] - b[0], a[1] - b[1])

        def in_gate(c: BallCandidate) -> bool:
            return pred is None or dist(c[:2], pred) <= gate

        gated_rf = [c for c in rf_list if in_gate(c)]
        result: tuple[float, float, float, str] | None = None

        # 1. Prefer any VballNet peak that agrees with an RF-DETR ball detection
        best_fused: tuple[BallCandidate, BallCandidate] | None = None
        for vc in vb_list:
            partner = min(rf_list, key=lambda c: dist(c[:2], vc[:2]), default=None)
            if (
                partner is not None
                and dist(partner[:2], vc[:2]) <= self.agree_px
                and (
                    best_fused is None
                    or max(vc[2], partner[2]) > max(best_fused[0][2], best_fused[1][2])
                )
            ):
                best_fused = (vc, partner)

        if best_fused is not None:
            vc, partner = best_fused
            wv, wr = vc[2], partner[2]
            result = (
                (vc[0] * wv + partner[0] * wr) / (wv + wr),
                (vc[1] * wv + partner[1] * wr) / (wv + wr),
                max(wv, wr),
                "fused",
            )
        else:
            valid_vb = (
                vb_list
                if persons is not None
                else [vc for vc in vb_list if not self._is_static_hotspot(vc[:2], vc[2])]
            )
            gated_vb = [vc for vc in valid_vb if in_gate(vc)]
            if gated_vb:
                if pred is not None:
                    best_vb = min(gated_vb, key=lambda c: dist(c[:2], pred))
                else:
                    best_vb = max(gated_vb, key=lambda c: c[2])
                result = (*best_vb, "vballnet")
            elif gated_rf:
                best_rf = (
                    min(gated_rf, key=lambda c: dist(c[:2], pred))
                    if pred is not None
                    else max(gated_rf, key=lambda c: c[2])
                )
                result = (*best_rf, "rfdetr")
            elif valid_vb and (self._last_idx is None or frame_idx - self._last_idx > 3):
                best_vb = max(valid_vb, key=lambda c: c[2])
                result = (*best_vb, "vballnet")

        if result is None:
            speed_ok = (
                self._vel is not None
                and self.min_coast_speed_px <= math.hypot(self._vel[0], self._vel[1]) <= 68.0
            )
            if (
                self.max_coast_frames > 0
                and self._obs_streak >= 2
                and speed_ok
                and self._last is not None
                and self._vel is not None
                and self._last_idx is not None
                and 0 < (frame_idx - self._last_idx) <= self.max_coast_frames
                and self._coast_count < self.max_coast_frames
            ):
                dt = frame_idx - self._last_idx
                cx = self._last[0] + self._vel[0] * dt
                cy = self._last[1] + self._vel[1] * dt
                if self._size_wh is not None:
                    cx = float(np.clip(cx, 0.0, float(self._size_wh[0])))
                    cy = float(np.clip(cy, 0.0, float(self._size_wh[1])))
                self._coast_count += 1
                return BallObservation2D(
                    frame_idx=frame_idx,
                    timestamp_s=timestamp_s,
                    pixel_xy=(float(cx), float(cy)),
                    confidence=0.25,
                    source="interpolated",
                )
            self._obs_streak = 0
            return None

        x, y, c, src = result
        if self._last is not None and self._last_idx is not None and frame_idx > self._last_idx:
            dt = frame_idx - self._last_idx
            if dt <= 4:
                self._vel = ((x - self._last[0]) / dt, (y - self._last[1]) / dt)
                self._obs_streak += 1
            else:
                self._vel = None
                self._obs_streak = 1
        else:
            self._obs_streak = 1
        self._last, self._last_idx = (x, y), frame_idx
        self._coast_count = 0
        return BallObservation2D(
            frame_idx=frame_idx,
            timestamp_s=timestamp_s,
            pixel_xy=(float(x), float(y)),
            confidence=float(min(max(c, 0.0), 1.0)),
            source=src,  # type: ignore[arg-type]
        )

    def update(
        self, frame: VideoFrame, persons: Sequence[TrackedPerson] | None = None
    ) -> BallObservation2D | None:
        if frame.frame_idx >= 500:
            self.multi_rally = True
        h, w = frame.image.shape[:2]
        self._size_wh = (w, h)
        tensor = self.push(frame.image)
        vball = self._vball_candidates(tensor, (w, h)) if len(self.window) >= 1 else []
        det = self.detector
        rf = list(det(frame.image)) if det is not None else []
        return self.fuse(frame.frame_idx, frame.timestamp_s, vball, rf, persons=persons)
