"""Bootstrap verification suite for VolleyStudio v2.0."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch
from PIL import Image

from backend.schemas.rules_config import RuleSetName, get_rule_profile
from backend.schemas.telemetry import (
    BallState3D,
    BoundingBox,
    DataVolleyQuality,
    DataVolleySkill,
    FrameTelemetry,
    Keypoint2D,
    PlayerPose,
    TouchEvent,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = PROJECT_ROOT / "weights"

EXPECTED_WEIGHTS: dict[str, int] = {
    "rf_detr_small.pth": 1_000_000,
    "rf_detr_large.pth": 1_000_000,
    "court_keypoints_14kpt.onnx": 1_000_000,
    "rtmpose_m_body7.onnx": 1_000_000,
    "VballNetFastV1.onnx": 40_000,
    "osnet_x0_25_msmt17.pt": 1_000_000,
    "osnet_x0_25_msmt17.onnx": 800_000,
    "parseq_tiny.pt": 1_000_000,
    "parseq.pt": 1_000_000,
}


@pytest.mark.parametrize("filename,min_bytes", EXPECTED_WEIGHTS.items())
def test_weight_files_exist_and_valid_size(filename: str, min_bytes: int) -> None:
    path = WEIGHTS_DIR / filename
    assert path.exists(), f"Missing weight file: {path}"
    size = path.stat().st_size
    assert size >= min_bytes, f"{filename} too small: {size} bytes < {min_bytes}"


def test_coreml_provider_available() -> None:
    providers = ort.get_available_providers()
    assert "CoreMLExecutionProvider" in providers, f"CoreML missing from {providers}"


@pytest.mark.parametrize(
    "filename,dummy_shape",
    [
        ("court_keypoints_14kpt.onnx", (1, 3, 640, 640)),
        ("VballNetFastV1.onnx", (1, 9, 288, 512)),
        ("rtmpose_m_body7.onnx", (1, 3, 256, 192)),
        ("osnet_x0_25_msmt17.onnx", (1, 3, 256, 128)),
    ],
)
def test_onnx_models_forward_pass(filename: str, dummy_shape: tuple[int, ...]) -> None:
    model_path = WEIGHTS_DIR / filename
    sess = ort.InferenceSession(
        str(model_path),
        providers=["CoreMLExecutionProvider", "CPUExecutionProvider"],
    )
    assert "CoreMLExecutionProvider" in sess.get_providers()
    input_name = sess.get_inputs()[0].name
    dummy = np.zeros(dummy_shape, dtype=np.float32)
    outputs = sess.run(None, {input_name: dummy})
    assert len(outputs) >= 1
    assert outputs[0].shape[0] == 1


def test_mps_built_and_pytorch_models_forward_pass() -> None:
    assert torch.backends.mps.is_built(), "PyTorch must be built with MPS support on Apple Silicon"
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    # 1. RFDETRSmall from local weights/rf_detr_small.pth
    from rfdetr import RFDETRSmall

    det_model = RFDETRSmall(
        pretrain_weights=str(WEIGHTS_DIR / "rf_detr_small.pth"),
        device=device,
    )
    dummy_img = Image.fromarray(np.zeros((480, 640, 3), dtype=np.uint8))
    detections = det_model.predict(dummy_img, threshold=0.5)
    assert detections is not None

    # 2. PARSeq (tiny & base) loaded with local state dicts
    for hub_name, weight_name in [("parseq_tiny", "parseq_tiny.pt"), ("parseq", "parseq.pt")]:
        ocr_model = torch.hub.load("baudm/parseq", hub_name, pretrained=False, trust_repo=True)
        state = torch.load(WEIGHTS_DIR / weight_name, map_location="cpu", weights_only=True)
        ocr_model.load_state_dict(state)
        ocr_model.eval().to(device)
        with torch.no_grad():
            dummy_crop = torch.zeros((1, 3, 32, 128), dtype=torch.float32, device=device)
            logits = ocr_model(dummy_crop)
        assert logits.ndim == 3 and logits.shape[0] == 1


def test_no_forbidden_openmmlab_packages() -> None:
    for pkg in ("mmcv", "mmpose", "mmdet", "mmaction2", "ultralytics", "tensorflow"):
        assert importlib.util.find_spec(pkg) is None, f"Forbidden legacy package installed: {pkg}"


def test_pydantic_schemas_roundtrip() -> None:
    profile = get_rule_profile(RuleSetName.NCAA_WOMEN)
    assert profile.net_height_m == 2.24
    assert profile.lookahead_frames == 45

    telemetry = FrameTelemetry(
        frame_idx=0,
        timestamp_s=0.0,
        rule_profile=profile.name,
        ball=BallState3D(pixel_xy=(640.0, 360.0), confidence=0.95, source="fused"),
        players=[
            PlayerPose(
                track_id=1,
                bbox=BoundingBox(
                    x1=100.0,
                    y1=200.0,
                    x2=180.0,
                    y2=420.0,
                    confidence=0.92,
                    class_id=0,
                    class_name="person",
                    track_id=1,
                ),
                keypoints=[Keypoint2D(x=140.0, y=220.0, confidence=0.9) for _ in range(17)],
                team_side="home",
                jersey_number="12",
                jersey_confidence=0.88,
            )
        ],
        touch_events=[
            TouchEvent(
                frame_idx=0,
                timestamp_s=0.0,
                team_side="home",
                player_track_id=1,
                jersey_number="12",
                skill=DataVolleySkill.ATTACK,
                quality=DataVolleyQuality.PERFECT,
                committed=True,
            )
        ],
    )
    roundtrip = FrameTelemetry.model_validate_json(telemetry.model_dump_json())
    assert roundtrip.players[0].jersey_number == "12"
    assert roundtrip.touch_events[0].skill == DataVolleySkill.ATTACK
