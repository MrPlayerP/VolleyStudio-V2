"""VballNet model registry and stride-9 batch candidate detection (V4c)."""

from __future__ import annotations

import numpy as np
import pytest

from backend.perception.ball_tracker import (
    BALL_MODELS,
    DEFAULT_OFFLINE_BALL_MODEL,
    IN_H,
    IN_W,
    detect_ball_candidates,
)

W, H = 192, 108


class FakeV4cSession:
    """Mimics VballNetV4c: clip (B, 9, 288, 512) -> heatmaps (B, 18, 288, 512).

    Channel j of every clip carries a blob at x = 20 + 10*j so each output channel is identifiable.
    """

    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    def run(self, _outputs: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        clip = feed["clip"]
        assert clip.shape[1:] == (9, IN_H, IN_W) and clip.dtype == np.float32
        self.batch_sizes.append(clip.shape[0])
        out = np.zeros((clip.shape[0], 18, IN_H, IN_W), np.float32)
        for j in range(9):
            x = 20 + 10 * j
            out[:, j, 100:103, x - 1 : x + 2] = 0.9
        out[:, 12, 5, 5] = 0.99  # channels 9..17 must be ignored
        return [out]


def _frames(n: int, start: int = 0):
    for i in range(n):
        yield start + i, np.full((H, W, 3), 128, np.uint8)


def test_v4c_is_default_offline_model_on_cpu() -> None:
    spec = BALL_MODELS[DEFAULT_OFFLINE_BALL_MODEL]
    assert spec.name == "v4c" and spec.stride == 9 and spec.input_name == "clip"
    assert spec.providers == ("CPUExecutionProvider",)
    assert BALL_MODELS["fast"].out_channel == 2  # FastV1 kept as live fallback


def test_v4c_stride9_maps_channels_to_frames_and_pads_tail() -> None:
    sess = FakeV4cSession()
    # 23 frames = two full clips + a 5-frame tail clip padded by repeating its last frame
    out = detect_ball_candidates(_frames(23, start=100), BALL_MODELS["v4c"], session=sess, batch_clips=2)  # type: ignore[arg-type]
    assert sorted(out) == list(range(100, 123))  # padded frames never leak out
    assert sess.batch_sizes == [2, 1]  # batched by clip, tail flushed separately
    for fidx, cands in out.items():
        j = (fidx - 100) % 9
        assert len(cands) == 1
        x, y, c = cands[0]
        assert x == pytest.approx((20 + 10 * j) * W / IN_W, abs=0.6)
        assert y == pytest.approx(101 * H / IN_H, abs=0.6)
        assert c == pytest.approx(0.9)


def test_v4c_exact_multiple_has_no_extra_clip() -> None:
    sess = FakeV4cSession()
    out = detect_ball_candidates(_frames(18), BALL_MODELS["v4c"], session=sess)  # type: ignore[arg-type]
    assert len(out) == 18 and sess.batch_sizes == [2]
