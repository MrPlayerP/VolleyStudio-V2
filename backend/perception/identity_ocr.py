"""Torso LAB team color extraction and PARSeq jersey number OCR with per-track voting."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path

import cv2
import numpy as np

from backend.schemas.telemetry import PlayerPose

PARSEQ_WEIGHTS = Path("weights/parseq_tiny.pt")
HUB_DIR = Path.home() / ".cache/torch/hub/baudm_parseq_main"
_NUM_RE = re.compile(r"^\d{1,2}$")

# COCO indices
L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 5, 6, 11, 12


def torso_box(pose: PlayerPose, min_conf: float = 0.3) -> tuple[int, int, int, int]:
    """Upper-body crop box from shoulder/hip keypoints; upper-center bbox fallback."""
    kp = pose.keypoints
    pts = [kp[i] for i in (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP) if len(kp) > i and kp[i].confidence >= min_conf]
    if len(pts) == 4:
        xs, ys = [p.x for p in pts], [p.y for p in pts]
        box = int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
        if box[2] - box[0] >= 4 and box[3] - box[1] >= 4:  # degenerate skeletons -> bbox fallback
            return box
    b = pose.bbox
    w, h = b.x2 - b.x1, b.y2 - b.y1
    return int(b.x1 + 0.2 * w), int(b.y1 + 0.15 * h), int(b.x2 - 0.2 * w), int(b.y1 + 0.55 * h)


def crop_torso(image: np.ndarray, pose: PlayerPose) -> np.ndarray | None:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = torso_box(pose)
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return image[y1:y2, x1:x2]


def median_torso_lab(crop: np.ndarray) -> tuple[float, float, float]:
    """Median CIELAB (OpenCV 8-bit scaling rescaled to L 0-100, a/b centred at 0)."""
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    m = np.median(lab, axis=0)
    return float(m[0] * 100.0 / 255.0), float(m[1] - 128.0), float(m[2] - 128.0)


def load_parseq(weights: Path = PARSEQ_WEIGHTS) -> object:
    import torch

    if HUB_DIR.exists():
        model = torch.hub.load(str(HUB_DIR), "parseq_tiny", source="local", pretrained=False)
    else:
        model = torch.hub.load("baudm/parseq", "parseq_tiny", pretrained=False, trust_repo=True)
    model.load_state_dict(torch.load(str(weights), map_location="cpu", weights_only=True))
    return model.eval()


# crop BGR -> (text, confidence)
OcrFn = Callable[[np.ndarray], tuple[str, float]]


class ParseqOcr:
    def __init__(self, device: str = "cpu") -> None:
        from torchvision import transforms as T

        self.device = device
        self.model = load_parseq().to(device)  # type: ignore[attr-defined]
        self.transform = T.Compose(
            [T.Resize((32, 128), T.InterpolationMode.BICUBIC), T.ToTensor(), T.Normalize(0.5, 0.5)]
        )

    def __call__(self, crop_bgr: np.ndarray) -> tuple[str, float]:
        import torch
        from PIL import Image

        img = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
        x = self.transform(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(x)  # type: ignore[operator]
            labels, probs = self.model.tokenizer.decode(logits.softmax(-1))  # type: ignore[attr-defined]
        conf = float(probs[0].prod()) if len(probs[0]) else 0.0
        return labels[0], conf


def parse_jersey(text: str) -> int | None:
    """Valid volleyball jersey numbers are 1-99 (no leading zero)."""
    if not _NUM_RE.match(text):
        return None
    n = int(text)
    return n if 1 <= n <= 99 and not (len(text) == 2 and text[0] == "0") else None


class IdentityExtractor:
    """Per-track torso LAB and confidence-weighted jersey-number voting."""

    def __init__(self, ocr: OcrFn | None = None, *, min_conf: float = 0.2, ocr_every: int = 5) -> None:
        self._ocr = ocr
        self.min_conf = min_conf
        self.ocr_every = ocr_every
        self._votes: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))
        self._n_votes: dict[int, int] = defaultdict(int)
        self._lab: dict[int, tuple[float, float, float]] = {}

    @property
    def ocr(self) -> OcrFn:
        if self._ocr is None:
            self._ocr = ParseqOcr()
        return self._ocr

    def vote(self, track_id: int, text: str, conf: float) -> None:
        n = parse_jersey(text)
        if n is None or conf < self.min_conf:
            return
        self._votes[track_id][n] += conf
        self._n_votes[track_id] += 1

    def jersey(self, track_id: int) -> tuple[int | None, float]:
        votes = self._votes.get(track_id)
        if not votes:
            return None, 0.0
        number = max(votes, key=lambda k: votes[k])
        return number, float(votes[number] / sum(votes.values()))

    def update(self, image: np.ndarray, poses: Sequence[PlayerPose], frame_idx: int = 0) -> list[PlayerPose]:
        out: list[PlayerPose] = []
        for pose in poses:
            crop = crop_torso(image, pose)
            if crop is not None:
                self._lab[pose.track_id] = median_torso_lab(crop)
                if frame_idx % self.ocr_every == 0:
                    text, conf = self.ocr(crop)
                    self.vote(pose.track_id, text, conf)
            number, conf = self.jersey(pose.track_id)
            out.append(
                pose.model_copy(
                    update={
                        "torso_lab_color": self._lab.get(pose.track_id, pose.torso_lab_color),
                        "jersey_number": None if number is None else str(number),
                        "jersey_confidence": conf if number is not None else None,
                    }
                )
            )
        return out
