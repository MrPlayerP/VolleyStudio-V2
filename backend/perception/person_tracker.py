"""Player, referee, and bench detection and multi-object tracking (RF-DETR + BoT-SORT / OSNet)."""

from __future__ import annotations

import itertools
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from backend.perception.ball_tracker import RFDETR_WEIGHTS, torch_device
from backend.perception.court_calibrator import image_to_court
from backend.schemas.telemetry import CameraCalibration, TrackedPerson, VideoFrame

PERSON_CLS = 1
NET_Y_M = 9.0
COURT_W_M, COURT_L_M = 9.0, 18.0
SIDELINE_MARGIN_M = 0.4
BASELINE_MARGIN_M = 2.5
REID_WEIGHTS = Path("weights/osnet_x0_25_msmt17.onnx")

# frame BGR -> (N, 6) float32 [x1, y1, x2, y2, conf, cls]
Detector = Callable[[np.ndarray], np.ndarray]


def court_side_from_y(y_m: float) -> Literal["side_a", "side_b"]:
    """Team side from 3D court Y only (multi-view invariant): side_a if Y < 9.0 else side_b."""
    return "side_a" if y_m < NET_Y_M else "side_b"


def is_on_court(
    xy: tuple[float, float],
    margin_m: float | None = None,
    *,
    baseline_margin_m: float | None = None,
) -> bool:
    """True when ``xy`` is inside lateral sidelines and baseline depth."""
    lat = SIDELINE_MARGIN_M if margin_m is None else margin_m
    base = (
        (BASELINE_MARGIN_M if margin_m is None else margin_m)
        if baseline_margin_m is None
        else baseline_margin_m
    )
    return (-lat <= xy[0] <= COURT_W_M + lat) and (-base <= xy[1] <= COURT_L_M + base)


def localize_person(
    calib: CameraCalibration,
    bbox_xyxy: tuple[float, float, float, float],
    *,
    track_id: int,
    confidence: float,
    margin_m: float = 1.5,
) -> TrackedPerson:
    """Project the foot midpoint ((x1+x2)/2, y2) to the floor and derive side / on-court flags."""
    x1, _, x2, y2 = bbox_xyxy
    cx, cy = image_to_court(calib, [[(x1 + x2) / 2.0, y2]])[0]
    xy = (float(cx), float(cy))
    on = is_on_court(xy, margin_m)
    return TrackedPerson(
        track_id=track_id,
        bbox_xyxy=bbox_xyxy,
        confidence=float(min(max(confidence, 0.0), 1.0)),
        court_xy_m=xy,
        court_side=court_side_from_y(xy[1]),
        is_on_court=on,
    )


def classify_person_role(
    court_xy_m: tuple[float, float] | None,
    is_on_court_flag: bool,
) -> Literal["player", "referee", "bench", "unknown"]:
    """Classify a detected person as an active player, net-post referee, or bench/staff."""
    if is_on_court_flag:
        return "player"
    if court_xy_m is None:
        return "unknown"
    cx, cy = court_xy_m
    if abs(cy - NET_Y_M) <= 2.2 and (cx < -0.2 or cx > COURT_W_M + 0.2):
        return "referee"
    return "bench"


def _lab_distance(
    a: tuple[float, float, float] | None,
    b: tuple[float, float, float] | None,
) -> float | None:
    if a is None or b is None:
        return None
    return float(((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) ** 0.5)


def stabilize_person_tracks(
    persons_by_frame: Mapping[int, Sequence[TrackedPerson]],
    image_width: int = 1920,
    *,
    multi_rally: bool | None = None,
) -> dict[int, list[TrackedPerson]]:
    """Filter sideline coaches/officials, classify roles, and prevent net-jump side flips."""
    is_multi = (len(persons_by_frame) >= 600) if multi_rally is None else multi_rally
    track_xs: dict[int, list[float]] = {}
    for plist_f in persons_by_frame.values():
        for p in plist_f:
            if p.court_xy_m is not None:
                track_xs.setdefault(p.track_id, []).append(p.court_xy_m[0])
    sideline_tids = {
        tid
        for tid, xs in track_xs.items()
        if not (-SIDELINE_MARGIN_M <= float(np.median(xs)) <= COURT_W_M + SIDELINE_MARGIN_M)
    }
    track_y_hist: dict[int, deque[float]] = {}
    track_last_f: dict[int, int] = {}
    out: dict[int, list[TrackedPerson]] = {}
    for f in sorted(persons_by_frame.keys()):
        plist = list(persons_by_frame[f])
        for i, p in enumerate(plist):
            bx1, _, bx2, _ = p.bbox_xyxy
            in_base = (
                p.court_xy_m is not None
                and (-BASELINE_MARGIN_M <= p.court_xy_m[1] <= COURT_L_M + BASELINE_MARGIN_M)
            )
            in_lat = (
                p.court_xy_m is not None
                and (-1.3 <= p.court_xy_m[0] <= COURT_W_M + 1.3)
                and p.track_id not in sideline_tids
            )
            edge_ref = (
                image_width >= 1280
                and (bx1 < 100.0 or bx2 > image_width - 120.0)
                and (
                    p.court_xy_m is None
                    or not (-SIDELINE_MARGIN_M <= p.court_xy_m[0] <= COURT_W_M + SIDELINE_MARGIN_M)
                )
            )
            if not (in_base and in_lat) or edge_ref:
                role = classify_person_role(p.court_xy_m, False)
                plist[i] = p.model_copy(update={"is_on_court": False, "role": role})
                continue
            if not p.is_on_court:
                p = p.model_copy(update={"is_on_court": True, "role": "player"})
                plist[i] = p
            if p.court_xy_m is not None:
                last_f = track_last_f.get(p.track_id)
                if is_multi and last_f is not None and f - last_f > 30:
                    track_y_hist.pop(p.track_id, None)
                track_last_f[p.track_id] = f
                hist_y = track_y_hist.setdefault(p.track_id, deque(maxlen=25))
                cx, cy = p.court_xy_m
                if is_multi and len(hist_y) >= 5 and abs(cy - NET_Y_M) < 2.2:
                    med_y = float(np.median(hist_y))
                    if med_y >= 9.15 and 6.8 <= cy < 9.25:
                        plist[i] = p.model_copy(
                            update={
                                "court_side": "side_b",
                                "court_xy_m": (cx, max(cy, 9.25)),
                            }
                        )
                    elif med_y <= 8.85 and 8.75 < cy <= 11.2:
                        plist[i] = p.model_copy(
                            update={
                                "court_side": "side_a",
                                "court_xy_m": (cx, min(cy, 8.75)),
                            }
                        )
                elif not is_multi and len(hist_y) >= 5 and abs(cy - NET_Y_M) < 1.5:
                    med_y = float(np.median(hist_y))
                    if med_y >= 10.0 and cy >= 7.8:
                        plist[i] = p.model_copy(
                            update={
                                "court_side": "side_b",
                                "court_xy_m": (cx, max(cy, 9.3)),
                            }
                        )
                hist_y.append(plist[i].court_xy_m[1])  # type: ignore[index]
            role = classify_person_role(plist[i].court_xy_m, plist[i].is_on_court)
            if getattr(plist[i], "role", None) != role:
                plist[i] = plist[i].model_copy(update={"role": role})
        out[f] = plist
    return out


def stitch_and_smooth_person_tracks(
    persons_by_frame: Mapping[int, Sequence[TrackedPerson]],
    *,
    fps: float = 30.0,
    max_gap_frames: int = 35,
    bridge_gap_frames: int = 5,
    max_lab_delta_e: float = 24.0,
    stitch: bool = True,
) -> tuple[dict[int, list[TrackedPerson]], dict[int, int]]:
    """Re-link fragmented player tracks across crossings and temporally smooth positions.

    Returns ``(smoothed_persons_by_frame, id_remap)`` where ``id_remap`` maps any merged
    ``old_track_id -> canonical_track_id`` so poses and jerseys stay synchronized.
    """
    frames = sorted(persons_by_frame.keys())
    if not frames:
        return {}, {}

    by_tid: dict[int, list[tuple[int, TrackedPerson]]] = {}
    for f in frames:
        for p in persons_by_frame[f]:
            by_tid.setdefault(p.track_id, []).append((f, p))

    id_remap: dict[int, int] = {}
    if stitch:
        on_court_tids = [
            tid
            for tid, seq in by_tid.items()
            if any(p.is_on_court and p.court_xy_m is not None for _, p in seq)
        ]
        summaries: dict[int, dict[str, object]] = {}
        for tid in on_court_tids:
            seq = [(f, p) for f, p in by_tid[tid] if p.court_xy_m is not None]
            if not seq:
                continue
            labs = [p.torso_lab for _, p in seq if p.torso_lab is not None]
            med_lab = (
                tuple(float(np.median([c[k] for c in labs])) for k in range(3))
                if labs
                else None
            )
            jerseys = [p.jersey_number for _, p in seq if p.jersey_number is not None]
            sides = [p.court_side for _, p in seq if p.court_side is not None]
            if not sides:
                continue
            side = max(set(sides), key=sides.count)
            tail = seq[-min(6, len(seq)):]
            vx, vy = 0.0, 0.0
            if len(tail) >= 2 and tail[-1][0] > tail[0][0]:
                dt = (tail[-1][0] - tail[0][0]) / max(fps, 1.0)
                vx = float(np.clip((tail[-1][1].court_xy_m[0] - tail[0][1].court_xy_m[0]) / dt, -3.5, 3.5))  # type: ignore[index]
                vy = float(np.clip((tail[-1][1].court_xy_m[1] - tail[0][1].court_xy_m[1]) / dt, -3.5, 3.5))  # type: ignore[index]
            summaries[tid] = {
                "first_f": seq[0][0],
                "last_f": seq[-1][0],
                "first_xy": seq[0][1].court_xy_m,
                "last_xy": seq[-1][1].court_xy_m,
                "vel": (vx, vy),
                "side": side,
                "lab": med_lab,
                "jersey": max(set(jerseys), key=jerseys.count) if jerseys else None,
                "frames": {f for f, _ in seq},
            }

        ordered_tids = sorted(summaries.keys(), key=lambda t: int(summaries[t]["first_f"]))  # type: ignore[arg-type]
        active_canonicals: list[int] = []
        for tid in ordered_tids:
            cur = summaries[tid]
            cur_f0 = int(cur["first_f"])  # type: ignore[arg-type]
            cur_xy0: tuple[float, float] = cur["first_xy"]  # type: ignore[assignment]
            cur_side = cur["side"]
            cur_lab = cur["lab"]
            cur_jersey = cur["jersey"]
            cur_frames: set[int] = cur["frames"]  # type: ignore[assignment]

            best_cand: tuple[float, int] | None = None
            for cid in active_canonicals:
                prev = summaries[cid]
                if prev["side"] != cur_side:
                    continue
                gap = cur_f0 - int(prev["last_f"])  # type: ignore[arg-type]
                if not (1 <= gap <= max_gap_frames):
                    continue
                if cur_frames & prev["frames"]:  # type: ignore[operator]
                    continue
                prev_jersey = prev["jersey"]
                if cur_jersey is not None and prev_jersey is not None and cur_jersey != prev_jersey:
                    continue
                de = _lab_distance(prev["lab"], cur_lab)  # type: ignore[arg-type]
                if de is not None and de > max_lab_delta_e:
                    continue
                dt = gap / max(fps, 1.0)
                px, py = prev["last_xy"]  # type: ignore[misc]
                vx, vy = prev["vel"]  # type: ignore[misc]
                pred_x, pred_y = px + vx * min(dt, 0.8), py + vy * min(dt, 0.8)
                dist = float(((cur_xy0[0] - pred_x) ** 2 + (cur_xy0[1] - pred_y) ** 2) ** 0.5)
                max_dist = 1.6 + 1.4 * dt
                if dist > max_dist:
                    continue
                score = dist + (0.04 * de if de is not None else 0.0)
                if cur_jersey is not None and prev_jersey == cur_jersey:
                    score -= 0.8
                if best_cand is None or score < best_cand[0]:
                    best_cand = (score, cid)

            if best_cand is not None:
                cid = best_cand[1]
                id_remap[tid] = cid
                prev = summaries[cid]
                prev["last_f"] = cur["last_f"]
                prev["last_xy"] = cur["last_xy"]
                prev["vel"] = cur["vel"]
                prev["frames"] = prev["frames"] | cur_frames  # type: ignore[operator]
                if prev["jersey"] is None and cur_jersey is not None:
                    prev["jersey"] = cur_jersey
            else:
                active_canonicals.append(tid)

    canon_jersey: dict[int, int] = {}
    per_track: dict[int, dict[int, TrackedPerson]] = {}
    for f in frames:
        for p in persons_by_frame[f]:
            cid = id_remap.get(p.track_id, p.track_id)
            if p.jersey_number is not None and cid not in canon_jersey:
                canon_jersey[cid] = p.jersey_number
            p_new = p if cid == p.track_id else p.model_copy(update={"track_id": cid})
            existing = per_track.setdefault(cid, {}).get(f)
            if existing is None or p_new.confidence > existing.confidence:
                per_track[cid][f] = p_new

    out: dict[int, list[TrackedPerson]] = {f: [] for f in frames}
    frame_set = set(frames)
    kernel_xy = (0.12, 0.22, 0.32, 0.22, 0.12)
    kernel_box = (0.20, 0.60, 0.20)

    for cid, f_map in per_track.items():
        t_frames = sorted(f_map.keys())
        if bridge_gap_frames > 0 and len(t_frames) >= 2:
            for a, b in itertools.pairwise(t_frames):
                gap = b - a
                if not (2 <= gap <= bridge_gap_frames + 1):
                    continue
                pa, pb = f_map[a], f_map[b]
                if not (pa.is_on_court and pb.is_on_court and pa.court_xy_m and pb.court_xy_m):
                    continue
                dist = float(
                    ((pb.court_xy_m[0] - pa.court_xy_m[0]) ** 2 + (pb.court_xy_m[1] - pa.court_xy_m[1]) ** 2)
                    ** 0.5
                )
                if dist > 2.0:
                    continue
                for mf in range(a + 1, b):
                    if mf not in frame_set:
                        continue
                    alpha = (mf - a) / gap
                    box = tuple(
                        float(pa.bbox_xyxy[k] + alpha * (pb.bbox_xyxy[k] - pa.bbox_xyxy[k]))
                        for k in range(4)
                    )
                    xy = (
                        float(pa.court_xy_m[0] + alpha * (pb.court_xy_m[0] - pa.court_xy_m[0])),
                        float(pa.court_xy_m[1] + alpha * (pb.court_xy_m[1] - pa.court_xy_m[1])),
                    )
                    f_map[mf] = pa.model_copy(
                        update={
                            "bbox_xyxy": box,  # type: ignore[arg-type]
                            "court_xy_m": xy,
                            "confidence": float(min(pa.confidence, pb.confidence) * 0.9),
                        }
                    )
            t_frames = sorted(f_map.keys())

        n = len(t_frames)
        for idx, f in enumerate(t_frames):
            p = f_map[f]
            updates: dict[str, object] = {}
            if p.jersey_number is None and cid in canon_jersey:
                updates["jersey_number"] = canon_jersey[cid]
            if p.court_xy_m is not None and p.is_on_court:
                wx = wy = wsum = 0.0
                for off, w in zip((-2, -1, 0, 1, 2), kernel_xy, strict=True):
                    j = idx + off
                    if 0 <= j < n and abs(t_frames[j] - f) <= abs(off) * 2 + 1:
                        pj = f_map[t_frames[j]]
                        if pj.court_xy_m is not None:
                            d = abs(pj.court_xy_m[0] - p.court_xy_m[0]) + abs(pj.court_xy_m[1] - p.court_xy_m[1])
                            if d <= 1.8:
                                wx += w * pj.court_xy_m[0]
                                wy += w * pj.court_xy_m[1]
                                wsum += w
                if wsum > 0.0:
                    updates["court_xy_m"] = (wx / wsum, wy / wsum)
            if p.is_on_court and n >= 3:
                b_acc = [0.0, 0.0, 0.0, 0.0]
                bsum = 0.0
                for off, w in zip((-1, 0, 1), kernel_box, strict=True):
                    j = idx + off
                    if 0 <= j < n and abs(t_frames[j] - f) <= 2:
                        pj = f_map[t_frames[j]]
                        if abs(pj.bbox_xyxy[0] - p.bbox_xyxy[0]) <= 80.0:
                            for k in range(4):
                                b_acc[k] += w * pj.bbox_xyxy[k]
                            bsum += w
                if bsum > 0.0:
                    updates["bbox_xyxy"] = tuple(v / bsum for v in b_acc)
            out[f].append(p.model_copy(update=updates) if updates else p)

    return out, id_remap


class RFDetrPersonDetector:
    def __init__(self, variant: str = "small", threshold: float = 0.25, device: str | None = None) -> None:
        import rfdetr

        cls = rfdetr.RFDETRSmall if variant == "small" else rfdetr.RFDETRLarge
        self.model = cls(pretrain_weights=str(RFDETR_WEIGHTS[variant]), device=device or torch_device())
        self.threshold = threshold

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        det = self.model.predict(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), threshold=self.threshold)
        keep = det.class_id == PERSON_CLS
        if not np.any(keep):
            return np.zeros((0, 6), dtype=np.float32)
        return np.hstack(
            [det.xyxy[keep], det.confidence[keep, None], det.class_id[keep, None].astype(np.float32)]
        ).astype(np.float32)


def make_botsort() -> object:
    from boxmot import BotSort
    from boxmot.trackers.botsort.tracker import BotSortConfig, ReIDConfig

    return BotSort(
        config=BotSortConfig(
            det_thresh=0.20,
            track_low_thresh=0.15,
            track_high_thresh=0.35,
            new_track_thresh=0.35,
        ),
        reid=ReIDConfig(model=REID_WEIGHTS, device="cpu", precision="fp32", allow_download=False),
    )


class PersonTracker:
    """RF-DETR person detection + BoT-SORT tracking with 3D floor localisation."""

    def __init__(
        self,
        *,
        detector: Detector | None = None,
        tracker: object | None = None,
        variant: str = "small",
        margin_m: float = 1.5,
    ) -> None:
        self._detector = detector
        self._tracker = tracker
        self._variant = variant
        self.margin_m = margin_m
        self._track_y_hist: dict[int, deque[float]] = {}

    @property
    def detector(self) -> Detector:
        if self._detector is None:
            self._detector = RFDetrPersonDetector(self._variant)
        return self._detector

    @property
    def tracker(self) -> object:
        if self._tracker is None:
            self._tracker = make_botsort()
        return self._tracker

    def update(self, frame: VideoFrame, calib: CameraCalibration) -> list[TrackedPerson]:
        dets = np.asarray(self.detector(frame.image), dtype=np.float32).reshape(-1, 6)
        dets = dets[dets[:, 5] == PERSON_CLS]
        tracks = np.asarray(self.tracker.update(dets, frame.image))  # type: ignore[attr-defined]
        people: list[TrackedPerson] = []
        w = frame.image.shape[1]
        for t in tracks.reshape(-1, 8) if tracks.size else []:
            p = localize_person(
                calib,
                (float(t[0]), float(t[1]), float(t[2]), float(t[3])),
                track_id=int(t[4]),
                confidence=float(t[5]),
                margin_m=self.margin_m,
            )
            bx1, _, bx2, _ = p.bbox_xyxy
            if w >= 1280 and (bx1 < 100.0 or bx2 > w - 120.0) and p.court_xy_m is not None and p.court_xy_m[0] > 9.1:
                p = p.model_copy(update={"is_on_court": False})
            elif p.court_xy_m is not None:
                hist_y = self._track_y_hist.setdefault(p.track_id, deque(maxlen=25))
                if len(hist_y) >= 5 and abs(p.court_xy_m[1] - NET_Y_M) < 1.5:
                    med_y = float(np.median(hist_y))
                    if med_y >= 10.0 and p.court_xy_m[1] >= 7.8:
                        p = p.model_copy(
                            update={
                                "court_side": "side_b",
                                "court_xy_m": (p.court_xy_m[0], max(p.court_xy_m[1], 9.3)),
                            }
                        )
                hist_y.append(p.court_xy_m[1])  # type: ignore[index]
            people.append(p)
        return people
