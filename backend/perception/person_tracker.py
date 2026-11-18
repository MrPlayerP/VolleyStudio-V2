"""Player, referee, and bench detection and multi-object tracking (RF-DETR + BoT-SORT / OSNet)."""

from __future__ import annotations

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
REID_WEIGHTS = Path("weights/osnet_x0_25_msmt17.onnx")

# frame BGR -> (N, 6) float32 [x1, y1, x2, y2, conf, cls]
Detector = Callable[[np.ndarray], np.ndarray]


def court_side_from_y(y_m: float) -> Literal["side_a", "side_b"]:
    """Team side from 3D court Y only (multi-view invariant): side_a if Y < 9.0 else side_b."""
    return "side_a" if y_m < NET_Y_M else "side_b"


def is_on_court(xy: tuple[float, float], margin_m: float) -> bool:
    return (-margin_m <= xy[0] <= COURT_W_M + margin_m) and (-margin_m <= xy[1] <= COURT_L_M + margin_m)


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


def stabilize_person_tracks(
    persons_by_frame: Mapping[int, Sequence[TrackedPerson]],
    image_width: int = 1920,
    *,
    multi_rally: bool | None = None,
) -> dict[int, list[TrackedPerson]]:
    """Filter extreme sideline officials and prevent airborne jumps near Y=9m from flipping court_side."""
    is_multi = (len(persons_by_frame) >= 600) if multi_rally is None else multi_rally
    track_y_hist: dict[int, deque[float]] = {}
    track_last_f: dict[int, int] = {}
    out: dict[int, list[TrackedPerson]] = {}
    for f in sorted(persons_by_frame.keys()):
        plist = list(persons_by_frame[f])
        for i, p in enumerate(plist):
            bx1, _, bx2, _ = p.bbox_xyxy
            if image_width >= 1280 and (bx1 < 100.0 or bx2 > image_width - 120.0):
                plist[i] = p.model_copy(update={"is_on_court": False})
                continue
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
        out[f] = plist
    return out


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
