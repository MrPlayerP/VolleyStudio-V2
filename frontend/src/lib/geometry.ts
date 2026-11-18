import type { BallisticSegment3D, MatchMetadata, RallyTelemetry, SkillEvent, XYZ } from '../api/types'

export const COURT_W = 9
export const COURT_L = 18
export const NET_Y = 9

export const SKILL_NAMES: Record<string, string> = {
  S: 'Serve',
  R: 'Reception',
  E: 'Set',
  A: 'Attack',
  B: 'Block',
  D: 'Dig',
  F: 'Freeball',
}
export const SKILLS = Object.keys(SKILL_NAMES) as (keyof typeof SKILL_NAMES)[]
export const EVALUATIONS = ['#', '+', '!', '-', '/', '='] as const
export const EVAL_NAMES: Record<string, string> = {
  '#': 'Perfect',
  '+': 'Positive',
  '!': 'OK',
  '-': 'Poor',
  '/': 'Overpass',
  '=': 'Error',
}

export function fmtTime(s: number): string {
  const m = Math.floor(s / 60)
  const sec = s - m * 60
  return `${m}:${sec.toFixed(1).padStart(4, '0')}`
}

/** Sampled 3D path of a segment: observed states when present, otherwise the fitted parabola. */
export function segmentPath(seg: BallisticSegment3D, fps: number, step = 1): XYZ[] {
  const inBounds = (p: XYZ) =>
    p[0] >= -2.5 && p[0] <= COURT_W + 2.5 && p[1] >= -2.5 && p[1] <= COURT_L + 2.5
  const tEnd = seg.landing ? seg.landing.timestamp_s : Infinity
  const fromStates = seg.states
    .filter((s) => s.timestamp_s <= tEnd + 0.05)
    .map((s) => s.ball.world_xyz_m)
    .filter((p): p is XYZ => p !== null && inBounds(p))
  if (fromStates.length >= 2) return fromStates.filter((_, i) => i % step === 0)
  const dur = Math.min(Math.max((seg.end_frame - seg.start_frame) / fps, 0.2), 2.0)
  const n = 24
  const pts: XYZ[] = []
  for (let i = 0; i <= n; i++) {
    const t = (dur * i) / n
    const z = seg.p0_m[2] + seg.v0_mps[2] * t - 0.5 * seg.gravity_mps2 * t * t
    const pt: XYZ = [seg.p0_m[0] + seg.v0_mps[0] * t, seg.p0_m[1] + seg.v0_mps[1] * t, Math.max(z, 0)]
    if (inBounds(pt)) pts.push(pt)
  }
  return pts
}

/** The segment that starts at (or nearest before) an event's contact frame. */
export function segmentForEvent(
  ev: SkillEvent,
  segments: BallisticSegment3D[],
  tolerance = 6,
): BallisticSegment3D | null {
  let best: BallisticSegment3D | null = null
  let bestDist = Infinity
  for (const s of segments) {
    const d = Math.abs(s.start_frame - ev.frame_idx)
    if (d < bestDist) {
      best = s
      bestDist = d
    }
  }
  return best && bestDist <= tolerance ? best : null
}

export function rallyOfFrame(rallies: RallyTelemetry[], frame: number): RallyTelemetry | null {
  let best: RallyTelemetry | null = null
  let bestDist = Infinity
  for (const r of rallies) {
    if (r.events.length === 0) continue
    const lo = r.events[0].frame_idx
    const hi = r.events[r.events.length - 1].frame_idx
    const d = frame < lo ? lo - frame : frame > hi ? frame - hi : 0
    if (d < bestDist) {
      best = r
      bestDist = d
    }
  }
  return best ?? rallies[0] ?? null
}

/** Frame entry nearest to `frame` in a dense-or-sparse list sorted by frame_idx. */
export function nearestFrame<T extends { frame_idx: number }>(frames: T[], frame: number): T | null {
  if (frames.length === 0) return null
  let lo = 0
  let hi = frames.length - 1
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    if (frames[mid].frame_idx < frame) lo = mid + 1
    else hi = mid
  }
  const a = frames[lo]
  const b = frames[Math.max(lo - 1, 0)]
  return Math.abs(a.frame_idx - frame) <= Math.abs(b.frame_idx - frame) ? a : b
}

export const sideColor = (side: 'side_a' | 'side_b') =>
  side === 'side_a' ? 'var(--color-side-a)' : 'var(--color-side-b)'

/** Port of backend/brain/rotation_lattice.court_zone: DataVolley zone 1-6 from 3D court coords. */
export function courtZone(x: number, y: number): number {
  const cx = Math.min(Math.max(x, 0), COURT_W)
  const cy = Math.min(Math.max(y, 0), COURT_L)
  const depth = Math.abs(cy - NET_Y)
  let col = Math.min(Math.floor(cx / (COURT_W / 3)), 2)
  if (cy >= NET_Y) col = 2 - col
  const row = depth < 3 ? [4, 3, 2] : [5, 6, 1]
  return row[col]
}

/** Net tape / antenna-top heights (m) per rule profile (backend/schemas/rules_config.py). */
export function netHeights(rule: string): { net: number; antenna: number } {
  return rule === 'NCAA_WOMEN' || rule === 'FIVB_WOMEN'
    ? { net: 2.24, antenna: 3.04 }
    : { net: 2.43, antenna: 3.23 }
}

export const STAGE_LABELS: Record<string, string> = {
  calibration: 'Calibrating the court',
  perception: 'Tracking players and ball',
  refine: 'Refining ball tracks',
  brain: 'Detecting contacts and skills',
  export: 'Writing the .dvw file',
  hud: 'Rendering the HUD video',
}

export interface Teams {
  side_a: string
  side_b: string
}

/** Display label for a rally id: 1 -> "R001". */
export const rallyLabel = (id: number) => `R${String(id).padStart(3, '0')}`

/** Team names by court side for a rally (the home team follows `rotation.home_side`). */
export function sideTeams(rally: RallyTelemetry | null, meta: Pick<MatchMetadata, 'home_team' | 'away_team'>): Teams {
  return (rally?.rotation.home_side ?? 'side_a') === 'side_a'
    ? { side_a: meta.home_team, side_b: meta.away_team }
    : { side_a: meta.away_team, side_b: meta.home_team }
}

/** Roster name for an event's jersey number, using the event's team role (or its side's role). */
export function rosterName(
  meta: Pick<MatchMetadata, 'home_roster' | 'away_roster'>,
  rally: RallyTelemetry | null,
  ev: SkillEvent,
): string | null {
  if (ev.jersey_number == null) return null
  const homeSide = rally?.rotation.home_side ?? 'side_a'
  const role = ev.team_role ?? (ev.court_side === homeSide ? 'home' : 'away')
  return (role === 'home' ? meta.home_roster : meta.away_roster)[String(ev.jersey_number)] ?? null
}

/** Default court profile: the endline view when present, else the first one. */
export function defaultConfigPath(configs: { court_configs: { path: string }[] } | null): string {
  if (!configs) return ''
  return (configs.court_configs.find((c) => c.path.includes('court_endline')) ?? configs.court_configs[0])?.path ?? ''
}

/** Default video: the golden clip when present, else the first one. */
export function defaultVideoPath(configs: { videos: { name: string; path: string }[] } | null): string {
  if (!configs) return ''
  return (configs.videos.find((v) => v.name.startsWith('golden_rally')) ?? configs.videos[0])?.path ?? ''
}
