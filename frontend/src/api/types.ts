// Mirrors backend/schemas/telemetry.py and backend/schemas/api.py (only the fields the UI reads).

export type Side = 'side_a' | 'side_b'
export type PersonRole = 'player' | 'referee' | 'bench' | 'unknown'
export type SkillCode = 'S' | 'R' | 'E' | 'A' | 'B' | 'D' | 'F'
export type Evaluation = '#' | '+' | '!' | '-' | '/' | '='
export type JobStatus = 'queued' | 'running' | 'completed' | 'failed'
export type RuleSetName = 'NCAA_WOMEN' | 'NCAA_MEN' | 'FIVB_WOMEN' | 'FIVB_MEN' | 'FIVB'
export type XYZ = [number, number, number]

export interface SkillEvent {
  event_id: string
  frame_idx: number
  timestamp_s: number
  court_side: Side
  team_role: 'home' | 'away' | null
  player_track_id: number | null
  jersey_number: number | null
  skill: SkillCode
  evaluation: Evaluation
  start_zone: number | null
  end_zone: number | null
  start_xyz_m: XYZ | null
  end_xyz_m: XYZ | null
  speed_kmh: number | null
  committed: boolean
  relabeled_from: SkillCode | null
  note: string | null
  verified: boolean
}

export interface BallStateFrame {
  frame_idx: number
  timestamp_s: number
  court_side: Side
  ball: { world_xyz_m: XYZ | null }
}

export interface BallisticSegment3D {
  start_frame: number
  end_frame: number
  t_start_s: number
  p0_m: XYZ
  v0_mps: XYZ
  gravity_mps2: number
  initial_speed_kmh: number
  max_speed_kmh: number
  states: BallStateFrame[]
  net_crossing: {
    timestamp_s: number
    x_m: number
    z_m: number
    clears_net: boolean
    between_antennas: boolean
  } | null
  landing: {
    timestamp_s: number
    x_m: number
    y_m: number
    is_in: boolean
    extrapolated: boolean
  } | null
}

export interface RotationState {
  side_a_rot: number
  side_b_rot: number
  serving_side: Side
  rally_number: number
  score_a: number
  score_b: number
  set_number: number
  /** Court side currently occupied by the home team (changes when teams switch ends). */
  home_side: Side
}

export interface RallyTelemetry {
  rally_id: number
  source_video: string
  events: SkillEvent[]
  segments: BallisticSegment3D[]
  rotation: RotationState
  winner_side: Side | null
}

export interface DvwValidation {
  path: string
  n_plays: number
  n_skill_plays: number
  home_team: string | null
  away_team: string | null
  issues: string[]
}

export type SwitchSidesMode = 'auto' | 'every_set' | 'after_set_2' | 'never'

/** Jersey number (JSON object keys are strings) to player name. */
export type Roster = Record<string, string>

export interface MatchMetadata {
  home_team: string
  away_team: string
  starting_server_jersey: number | null
  home_roster: Roster
  away_roster: Roster
  switch_sides_mode: SwitchSidesMode
  starting_set_number: number
}

export interface VideoMeta {
  fps: number
  n_frames: number
  width: number
  height: number
  has_hud: boolean
}

export interface JobTelemetry {
  job_id: string
  status: JobStatus
  rule_profile: RuleSetName
  metadata: MatchMetadata
  video: VideoMeta
  rallies: RallyTelemetry[]
  segments: BallisticSegment3D[]
  dvw: DvwValidation | null
}

export interface PlayerPosition {
  track_id: number
  x_m: number
  y_m: number
  court_side: Side
  jersey_number: number | null
  is_on_court: boolean
  role?: PersonRole
}
export interface PlayerFrame {
  frame_idx: number
  timestamp_s: number
  players: PlayerPosition[]
}

export interface JobSummary {
  job_id: string
  status: JobStatus
  video_path: string
  court_config_path: string
  rule_profile: RuleSetName
  created_at: number
  stage: string | null
  frame_idx: number
  total_frames: number | null
  n_events: number
  error: string | null
}

export interface CourtConfigInfo {
  path: string
  view_name: string | null
  rule_profile: RuleSetName | null
}
export interface VideoInfo {
  path: string
  name: string
  fps: number | null
  n_frames: number | null
}
export interface ConfigsResponse {
  court_configs: CourtConfigInfo[]
  videos: VideoInfo[]
  rule_profiles: RuleSetName[]
}

export interface AnalyzeRequest {
  video_path: string
  court_config_path: string
  rule_profile: RuleSetName
  metadata: MatchMetadata
  reuse_perception_cache: boolean
  rally_gap_frames?: number | null
  ball_model?: 'fast' | 'v4c'
  person_model?: 'small' | 'large'
  contact_engine?: 'legacy' | 'unified'
}

export type JobMessage =
  | { type: 'progress'; stage: string; frame_idx: number; total_frames: number | null }
  | { type: 'event'; event: SkillEvent }
  | { type: 'status'; status: JobStatus; error: string | null }

export interface EventPatch {
  skill?: SkillCode
  evaluation?: Evaluation
  jersey_number?: number | null
  court_side?: Side
  start_zone?: number | null
  end_zone?: number | null
  note?: string | null
}
export interface EventCreate {
  rally_id?: number | null
  frame_idx: number
  timestamp_s: number
  court_side: Side
  skill: SkillCode
  evaluation?: Evaluation
  jersey_number?: number | null
}
export interface EventMutationResponse {
  event: SkillEvent | null
  deleted_event_id: string | null
  dvw: DvwValidation
}

export type KeypointMap = Record<string, [number, number] | null>
export interface OverlaySegment {
  kind: 'floor' | 'net' | 'antenna'
  points: [number, number][]
}
export interface CalibrationPreview {
  image_jpeg_b64: string
  image_size: [number, number]
  pixel_keypoints: KeypointMap
  keypoint_names: string[]
  reprojection_rms_px: number | null
  reprojection_max_px: number | null
  n_points: number
  error: string | null
  overlay: OverlaySegment[]
}
export interface CalibrationSaveResponse {
  court_config_path: string
  reprojection_rms_px: number
  reprojection_max_px: number
  n_points: number
}
