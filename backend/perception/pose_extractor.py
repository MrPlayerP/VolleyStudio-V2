"""17-keypoint COCO skeleton pose extraction via RTMPose-m (rtmpose_m_body7.onnx)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from backend.schemas.telemetry import BoundingBox, Keypoint2D, PlayerPose, TrackedPerson, VideoFrame

POSE_WEIGHTS = Path("weights/rtmpose_m_body7.onnx")
# (image BGR, bboxes list) -> (keypoints (N,17,2), scores (N,17))
PoseFn = Callable[[np.ndarray, list[list[float]]], tuple[np.ndarray, np.ndarray]]


def make_rtmpose(device: str = "mps") -> PoseFn:
    from rtmlib import RTMPose

    return RTMPose(
        onnx_model=str(POSE_WEIGHTS),
        model_input_size=(192, 256),
        backend="onnxruntime",
        device=device,
    )


class PoseExtractor:
    def __init__(self, pose: PoseFn | None = None, *, device: str = "mps", on_court_only: bool = True) -> None:
        self._pose = pose
        self._device = device
        self.on_court_only = on_court_only

    @property
    def pose(self) -> PoseFn:
        if self._pose is None:
            self._pose = make_rtmpose(self._device)
        return self._pose

    def extract(self, frame: VideoFrame, persons: Sequence[TrackedPerson]) -> list[PlayerPose]:
        chosen = [p for p in persons if p.is_on_court or not self.on_court_only]
        if not chosen:
            return []
        kpts, scores = self.pose(frame.image, [list(p.bbox_xyxy) for p in chosen])
        kpts, scores = np.asarray(kpts), np.asarray(scores)
        poses: list[PlayerPose] = []
        for p, k, s in zip(chosen, kpts, scores, strict=True):
            poses.append(
                PlayerPose(
                    track_id=p.track_id,
                    bbox=BoundingBox(
                        x1=p.bbox_xyxy[0],
                        y1=p.bbox_xyxy[1],
                        x2=p.bbox_xyxy[2],
                        y2=p.bbox_xyxy[3],
                        confidence=p.confidence,
                        class_id=0,
                        class_name="person",
                        track_id=p.track_id,
                    ),
                    keypoints=[
                        Keypoint2D(x=float(x), y=float(y), confidence=float(np.clip(c, 0.0, 1.0)))
                        for (x, y), c in zip(k, s, strict=True)
                    ],
                    court_xy_m=p.court_xy_m,
                    torso_lab_color=p.torso_lab,
                    jersey_number=None if p.jersey_number is None else str(p.jersey_number),
                    jersey_confidence=p.jersey_conf,
                )
            )
        return poses
