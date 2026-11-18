# VolleyStudio v2.0 — Agent Engineering Constitution

> **MANDATORY**: Read `MODEL_CONTRACTS.md` before implementing any perception, tracking, OCR, or exporter module.

## 1. Hardware & Execution Environment
- **Machine**: Apple MacBook Pro M5 Max (48GB Unified Memory, macOS arm64).
- **Package Manager**: Strictly use `uv` (`uv add`, `uv run pytest`). NEVER use raw `pip` or `conda`.
- **Hardware Acceleration**:
  - ONNX models MUST initialize `onnxruntime.InferenceSession` with `providers=["CoreMLExecutionProvider", "CPUExecutionProvider"]`.
  - PyTorch models (`rfdetr`, `parseq`) MUST run on `device="mps"` (fallback `"cpu"`).

## 2. Strictly Forbidden Legacy Libraries
- **NEVER** install, import, or reference `mmcv`, `mmpose`, `mmdet`, `mmaction2`, or `ultralytics` YOLOv8-x video action classifiers.
- **Pose Estimation**: Use `rtmlib` (`RTMPose` ONNX) exclusively.
- **Object Detection**: Use `rfdetr` + `boxmot` (`BoT-SORT`) exclusively.
- **High-Speed Ball Tracking**: Use `VballNetFastV1.onnx` (9-frame grayscale sequence input `288x512`) fused with `rfdetr` static ball boxes.
- **Root Directory Hygiene**: NEVER create standalone `test_*.py` or `inspect_*.py` files in the project root. All tests belong in `tests/`.

## 3. Core Architectural Principle
We DO NOT use 3D CNN video action classifiers to guess volleyball skills. Instead:
1. **Per-Frame Primitives (`backend/perception/`)**:
   - **Court Calibration (`court_calibrator.py`) is Config-First**: Load per-view profiles (`--court-config`, defaulting to `config/court_corners.json`) with Lucas-Kanade optical flow tracking across moving cameras and an interactive `--calibrate` frame-0 clicker. Treat `weights/court_keypoints_14kpt.onnx` strictly as an optional helper (29% mAP@50, unreliable on multi-sport gym lines).
   - Extract 2D ball center, player/referee/bench bounding boxes, 17 COCO skeleton keypoints per player (`rtmlib`), and torso LAB colors / jersey numbers (`parseq`).
2. **3D Physics & Contact Detection (`backend/brain/`)**:
   - Fit 3D ballistic parabolas `Z(t) = Z0 + Vz0*t - 0.5*g*t^2` between contacts using `scipy.optimize.least_squares` and camera projection matrix `P = K[R|t]` calibrated from the `9m x 18m` court, **net tape height** (`2.24m` NCAAW/FIVBW, `2.43m` NCAAM/FIVBM), and **net antenna top** (`3.04m` women, `3.23m` men) matching `RuleProfile`.
   - **Multi-View Invariant**: Always determine team side and court zones in 3D court coordinates (`Y < 9.0m` vs. `Y > 9.0m`), never 2D image coordinates, so both static endline and sideline camera angles are supported seamlessly.
   - Detect contacts via ball acceleration spikes + 2D/3D proximity to player wrist (`kpts 9,10`), elbow (`kpts 7,8`), or head (`kpts 0-4`).
3. **Delayed-Commit State Machine (`backend/brain/delayed_commit_fsm.py`)**:
   - Maintain a 45-frame (1.5s) lookahead buffer before locking any DataVolley skill code (`S, R, E, A, B, D, F`).
   - Retroactively relabel Setter Dumps (`E -> A`), Block Coverage (`Reset touch counter`), Freeballs (`A -> F`), and Delayed Kills (`Back-propagate # to attacker on terminal shank`).

## 4. Model Weights Inventory (`weights/`)
- **Live Scene Detector**: `weights/rf_detr_small.pth`
- **Post-Match Scene Detector**: `weights/rf_detr_large.pth`
- **High-Speed Ball Tracker**: `weights/VballNetFastV1.onnx`
- **Pose Estimation (17-kpt COCO)**: `weights/rtmpose_m_body7.onnx`
- **14-Keypoint Court Calibrator**: `weights/court_keypoints_14kpt.onnx`
- **Player Re-ID**: `weights/osnet_x0_25_msmt17.onnx`
- **Jersey OCR**: `weights/parseq_tiny.pt` & `weights/parseq.pt`

## 5. Data Contracts
Every module MUST accept and return strict Pydantic models defined in `backend/schemas/telemetry.py`. Never pass untyped dicts between pipeline stages.

## 6. Definition of Done
Every phase MUST pass both `uv run pytest -v` and `uv run ruff check backend/ tests/` with zero errors before concluding.
