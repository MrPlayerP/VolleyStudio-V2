# VolleyStudio v2.0 — Verified Model & Package Contracts

Generated directly from `.venv` inspections (`rfdetr==1.12.1`, `rtmlib==0.0.16`, `boxmot==26.0.0`, `onnxruntime==1.32.0`, `openvolley-pydatavolley==1.0.0`).

## 1. ONNX Models (`CoreMLExecutionProvider`, `CPUExecutionProvider`)

| Model | Input Tensor | Output Tensor(s) | Notes |
| :--- | :--- | :--- | :--- |
| `weights/court_keypoints_14kpt.onnx` | `images`: `[1, 3, 640, 640]` `float32` | `output0`: `[1, 47, 8400]` `float32` | Letterbox RGB `/255.0`. Transpose `[0].T -> (8400, 47)`: `[cx, cy, w, h, conf, 14*3 (x, y, v)]`. |
| `weights/VballNetFastV1.onnx` | `input`: `[B, 9, 288, 512]` `float32` | `sigmoid`: `[B, 3, 288, 512]` `float32` | 9 consecutive grayscale frames resized to `(288, 512)` normalized `[0.0, 1.0]`. Output channels are heatmaps for `[t-2, t-1, t]`; use channel `2` for current frame `t`, extracting peak/centroid when max confidence `>= 0.5`. |
| `weights/rtmpose_m_body7.onnx` | `input`: `[B, 3, 256, 192]` `float32` | `simcc_x`: `[B, 17, 384]`, `simcc_y`: `[B, 17, 512]` `float32` | SimCC 17-keypoint COCO pose. |
| `weights/osnet_x0_25_msmt17.onnx` | `images`: `[B, 3, 256, 128]` `float32` | `embeddings`: `[B, 512]` `float32` | Player Re-ID embeddings. |

## 2. RF-DETR (`rfdetr.RFDETRSmall` / `rfdetr.RFDETRLarge`)
- `model.predict()` emits **91-index COCO IDs** (from `rfdetr.assets.coco_classes`, **not** 0-indexed 80-class):
  - `person` = **`1`**
  - `sports ball` = **`37`**
  - (Note: `model.class_names` is an 80-element list of names without IDs; always filter `det.class_id` using `1` and `37`.)
- Init: `RFDETRSmall(pretrain_weights="weights/rf_detr_small.pth", device=device)` (`"mps"` or `"cpu"`).
- Inference: `model.predict(pil_or_rgb_image, threshold=0.5)` returns `supervision.Detections`.

## 3. RTMPose (`rtmlib.RTMPose`)
- **Init (CoreML enabled via `device="mps"`)**:
  ```python
  RTMPose(
      onnx_model="weights/rtmpose_m_body7.onnx",
      model_input_size=(192, 256),  # (W, H)
      backend="onnxruntime",
      device="mps",  # maps to ['CoreMLExecutionProvider', 'CPUExecutionProvider']
  )
  ```
  - Note: `device="cpu"` initializes `['CPUExecutionProvider']` only (or call `pose.session.set_providers(["CoreMLExecutionProvider", "CPUExecutionProvider"])` post-init).
- **Call**: `keypoints, scores = pose(bgr_image, bboxes=[[x1, y1, x2, y2], ...])`
  - `keypoints`: `np.ndarray` shape `(N, 17, 2)`, `float64`
  - `scores`: `np.ndarray` shape `(N, 17)`, `float32`

## 4. BoT-SORT (`boxmot==26.0.0`, `boxmot.BotSort`)
`boxmot==26.0.0` uses typed config objects (do **not** pass legacy `reid_weights=`, `device=`, or `half=` kwargs directly to `BotSort()`):
```python
from boxmot import BotSort
from boxmot.trackers.botsort.tracker import BotSortConfig, ReIDConfig

tracker = BotSort(
    config=BotSortConfig(),
    reid=ReIDConfig(
        model="weights/osnet_x0_25_msmt17.onnx",
        device="cpu",
        precision="fp32",
        allow_download=False,
    ),
)
```
- **Update**: `tracks = tracker.update(dets, bgr_frame)`
  - Input `dets`: `np.ndarray` `(N, 6)` `float32` -> `[x1, y1, x2, y2, conf, cls]`
  - Output `tracks`: `np.ndarray` `(M, 8)` `float64` -> `[x1, y1, x2, y2, track_id, conf, cls, det_idx]`

## 5. PARSeq (`weights/parseq_tiny.pt` / `weights/parseq.pt`)
- **Offline-Safe Load**:
  ```python
  hub_dir = Path.home() / ".cache/torch/hub/baudm_parseq_main"
  if hub_dir.exists():
      model = torch.hub.load(str(hub_dir), "parseq_tiny", source="local", pretrained=False)
  else:
      model = torch.hub.load("baudm/parseq", "parseq_tiny", pretrained=False, trust_repo=True)
  model.load_state_dict(torch.load("weights/parseq_tiny.pt", map_location="cpu", weights_only=True))
  ```
- **Preprocessing (`32x128` RGB)**:
  ```python
  from torchvision import transforms as T
  transform = T.Compose([
      T.Resize((32, 128), T.InterpolationMode.BICUBIC),
      T.ToTensor(),
      T.Normalize(0.5, 0.5),
  ])
  ```
- **Decode**: `labels, probs = model.tokenizer.decode(logits.softmax(-1), raw=False)`
  - Signature: `decode(token_dists: torch.Tensor, raw: bool = False) -> tuple[list[str], list[torch.Tensor]]`

## 6. DataVolley (`openvolley-pydatavolley==1.0.0`, import as `datavolley`)
- **Import**: `import datavolley` (top-level package is `datavolley`, **not** `pydatavolley`).
- **Key API**:
  - `datavolley.load_dvw(file_path, validation_mode="lenient", normalize_types=False, return_issues=False) -> MatchData`
  - `datavolley.read_dv(file_path, ...) -> list[dict[str, Any]]`
  - Helpers: `parse_play_code(raw_content, code)`, `dv_index2xy(index)`, `dv_attack_code2desc(code)`, `assign_rally_numbers_to_plays(...)`, `MatchData`, `ValidationMode`.
  - Note: `datavolley` is a `.dvw` reader/validator; `backend/exporters/dvw_writer.py` writes `.dvw` text sections and can validate output via `datavolley.load_dvw()`.

## 7. Pydantic Schemas Summary
- **`backend/schemas/rules_config.py`**:
  - `RuleSetName` (`NCAA_WOMEN`, `NCAA_MEN`, `FIVB_WOMEN`, `FIVB_MEN`, `FIVB`), `get_rule_profile(name)`
  - `RuleProfile`: `name`, `net_height_m`, `antenna_top_height_m`, `court_width_m`, `court_length_m`, `attack_line_distance_m`, `max_touches_per_side`, `block_counts_as_touch`, `lookahead_frames`, `gravity_mps2`
- **`backend/schemas/telemetry.py`**:
  - Enums: `DataVolleySkill` (`S, R, E, A, B, D, F`), `DataVolleyQuality` (`#, +, !, -, /, =`)
  - `BoundingBox`: `x1, y1, x2, y2, confidence, class_id, class_name, track_id`
  - `Keypoint2D`: `x, y, confidence`
  - `PlayerPose`: `track_id, bbox, keypoints, court_xy_m, torso_lab_color, team_side, jersey_number, jersey_confidence`
  - `BallState3D`: `pixel_xy, confidence, source, world_xyz_m, velocity_xyz_mps, acceleration_mps2`
  - `TouchEvent`: `frame_idx, timestamp_s, team_side, player_track_id, jersey_number, skill, quality, contact_xyz_m, committed, relabelled_from`
  - `FrameTelemetry`: `frame_idx, timestamp_s, rule_profile, ball, players, raw_detections, touch_events`
  - Phase 1 (ingest / calibration / physics):
    - `VideoFrame` (`frame_idx, timestamp_s, image` BGR uint8 `(H, W, 3)`, `pts`; frozen, arbitrary types), `StreamInfo` (`source, is_live, width, height, fps, time_base, n_frames`)
    - `CourtViewProfile`: per-view JSON config (`config/court_*.json`): `world_keypoints_m` (10 floor points, `Z=0`), `pixel_keypoints` (10 floor + `net_left/right_antenna_top`, `null` = not visible), `view_name, source_video, frame_idx, image_size (W, H), rule_profile, intrinsics`. Antenna world coords are derived as `(0|9, 9.0, rule_profile.antenna_top_height_m)`. World frame: X ∈ [0, 9], Y ∈ [0, 18] (Y=0 far baseline, net at Y=9), Z up.
    - `CameraIntrinsics` (`fx, fy, cx, cy, dist_coeffs`), `CameraCalibration` (`K, rvec, tvec, R, P (3x4), H_court_to_image, H_image_to_court, focal_estimated, reprojection_rms_px, reprojection_max_px, n_points, camera_center_m, tracking_ok`)
    - `BallObservation2D` (`frame_idx, timestamp_s, pixel_xy, confidence, source`)
    - `BallisticSegment3D` (`start_frame, end_frame, t_start_s, p0_m, v0_mps, gravity_mps2, initial_speed_kmh, max_speed_kmh, rms_reproj_px, n_observations, n_inliers, position_std_m, states: list[BallStateFrame], net_crossing: NetCrossing3D, landing: LandingPoint3D`)
    - `BallStateFrame` (`frame_idx, timestamp_s, ball: BallState3D, court_side` — `side_a` = Y < 9 m), `NetCrossing3D` (`timestamp_s, x_m, z_m, clears_net, between_antennas`), `LandingPoint3D` (`timestamp_s, x_m, y_m, is_in, extrapolated`)

### Phase 2 additions (`backend/schemas/telemetry.py`)
- `TrackedPerson`: `track_id, bbox_xyxy, confidence, court_xy_m, court_side ("side_a" = Y < 9 m | "side_b"), is_on_court, jersey_number (int 1-99), jersey_conf, torso_lab`
- `ContactEvent`: `frame_idx, timestamp_s, ball_px, player_track_id, court_side, anchor_xyz_m, body_part ("wrist"|"elbow"|"head"|"unknown"), confidence, accel_px_s2`
- Phase 2 modules: `BallTracker.update(frame) -> BallObservation2D | None`, `PersonTracker.update(frame, calib) -> list[TrackedPerson]`, `PoseExtractor.extract(frame, persons) -> list[PlayerPose]`, `IdentityExtractor` (torso LAB + PARSeq voting), `ContactDetector.detect(...) -> list[ContactEvent]`, `reconstruct_anchored_rally(observations, contacts, calib, rule_profile)`.

### Phase 3 additions (`backend/schemas/telemetry.py`)
- `SkillCode = Literal["S","R","E","A","B","D","F"]`
- `SkillEvent`: `event_id, frame_idx, timestamp_s, court_side ("side_a"|"side_b"), team_role ("home"|"away"|None), player_track_id, jersey_number, skill: SkillCode, evaluation ("#","+","!","-","/","="), start_zone, end_zone, start_xyz_m, end_xyz_m, speed_kmh, committed, relabeled_from: SkillCode|None, note`
- `RotationState`: `side_a_rot (1-6), side_b_rot (1-6), serving_side, rally_number, score_a, score_b`
- `RallyTelemetry`: `rally_id, source_video, events: list[SkillEvent], segments: list[BallisticSegment3D], rotation: RotationState, winner_side`
- Phase 3 modules:
  - `backend/brain/rotation_lattice.py`: `court_zone(x, y) -> int` (1-6, from 3D court coords, mirrored per side: `side_a` faces +Y so its right is +X; `side_b` faces -Y so its right is -X), `court_side_of(y)`, `RotationTracker.end_rally(winner) -> RotationState` (side-out: receiving team rotates `(rot % 6) + 1`).
  - `backend/brain/delayed_commit_fsm.py`: `DelayedCommitFSM.push(contact, segment) / advance(frame_idx) / flush()`, `process_rally(...)`; events are held `lookahead_frames` (45) before `committed=True`; an event followed within the window by another contact additionally waits for that contact's window (needed for delayed-kill back-propagation).
  - `backend/exporters/dvw_writer.py`: `write_dvw(rallies, path, ...)`, `validate_dvw(path)` (loads via `datavolley.load_dvw(..., return_issues=True)`; there is **no** `datavolley.DataVolley` class in `openvolley-pydatavolley==1.0.0`).
  - `backend/exporters/hud_renderer.py`: `HudRenderer.render_frame(...)`, `write_hud_video(...)` (H.264 via PyAV, `cv2` `mp4v` fallback).
