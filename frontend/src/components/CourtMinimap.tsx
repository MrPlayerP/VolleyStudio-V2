import { useState } from 'react'
import type { BallisticSegment3D, PlayerFrame, SkillEvent } from '../api/types'
import {
  COURT_L,
  COURT_W,
  NET_Y,
  SKILL_NAMES,
  courtZone,
  netHeights,
  segmentPath,
  sideColor,
} from '../lib/geometry'

const S = 22 // px per meter
const M = 36 // margin around the court (room for out-of-bounds landings)
const W = COURT_W * S + 2 * M
const H = COURT_L * S + 2 * M

interface Props {
  fps: number
  rule: string
  teams: { side_a: string; side_b: string }
  players: PlayerFrame | null
  segments: BallisticSegment3D[]
  focusSeg: BallisticSegment3D | null
  events: SkillEvent[]
  focusedId: string | null
  onSelect: (eventId: string, t: number) => void
}

export function CourtMinimap({ fps, teams, players, segments, focusSeg, events, focusedId, onSelect }: Props) {
  // The endline camera looks from the side_b baseline toward -Y, so world +X appears on the left.
  const [mirror, setMirror] = useState(true)
  const px = (x: number) => M + (mirror ? COURT_W - x : x) * S
  const py = (y: number) => M + y * S
  const clampX = (x: number) => Math.min(Math.max(x, -2.6), COURT_W + 2.6)
  const clampY = (y: number) => Math.min(Math.max(y, -2.6), COURT_L + 2.6)

  const zoneLabels: { x: number; y: number; z: number; side: 'side_a' | 'side_b' }[] = []
  // row centers: back row (6 m deep) and front row (3 m deep) on each side of the net
  for (const [y, side] of [[3, 'side_a'], [7.5, 'side_a'], [10.5, 'side_b'], [15, 'side_b']] as const) {
    for (const x of [1.5, 4.5, 7.5]) zoneLabels.push({ x, y, z: courtZone(x, y), side })
  }

  const line = (pts: [number, number][]) => pts.map(([x, y]) => `${px(x)},${py(y)}`).join(' ')

  return (
    <div className="relative">
      <svg viewBox={`0 0 ${W} ${H}`} className="block h-[44vh] max-h-[470px] min-h-[300px] w-full" role="img" aria-label="Top-down court with player positions and ball flight">
        <rect x="0" y="0" width={W} height={H} rx="8" fill="var(--color-wood-deep)" />
        <rect x={M} y={M} width={COURT_W * S} height={COURT_L * S} fill="var(--color-wood)" />
        {/* floor boards */}
        {Array.from({ length: 9 }, (_, i) => (
          <line key={i} x1={M + (i + 1) * S} x2={M + (i + 1) * S} y1={M} y2={M + COURT_L * S} stroke="#000" strokeOpacity="0.06" />
        ))}
        {/* zone numbers, mirrored per side exactly like the backend lattice */}
        {zoneLabels.map((z) => (
          <text key={`${z.side}-${z.x}-${z.y}`} x={px(z.x)} y={py(z.y)} textAnchor="middle" dominantBaseline="central" className="num" fontSize="26" fill="var(--color-paint)" fillOpacity="0.38">
            {z.z}
          </text>
        ))}
        {/* paint */}
        <g stroke="var(--color-paint)" strokeWidth="2.5" fill="none">
          <rect x={M} y={M} width={COURT_W * S} height={COURT_L * S} />
          <line x1={M} x2={M + COURT_W * S} y1={py(NET_Y - 3)} y2={py(NET_Y - 3)} />
          <line x1={M} x2={M + COURT_W * S} y1={py(NET_Y + 3)} y2={py(NET_Y + 3)} />
        </g>
        {/* net */}
        <line x1={M - 12} x2={M + COURT_W * S + 12} y1={py(NET_Y)} y2={py(NET_Y)} stroke="#fff" strokeWidth="4" />
        <circle cx={px(0)} cy={py(NET_Y)} r="4.5" fill="#fff" stroke="#000" strokeOpacity="0.4" />
        <circle cx={px(COURT_W)} cy={py(NET_Y)} r="4.5" fill="#fff" stroke="#000" strokeOpacity="0.4" />

        {/* ball flights: this rally dimmed, the focused arc bright */}
        {segments.map((seg) => {
          const focus = seg === focusSeg
          if (focus) return null
          const pts = segmentPath(seg, fps)
          if (pts.length < 2) return null
          return <polyline key={seg.start_frame} points={line(pts.map(([x, y]) => [clampX(x), clampY(y)]))} fill="none" stroke="#fff" strokeOpacity={focusSeg ? '0.16' : '0.28'} strokeWidth="1.5" strokeDasharray="3 3" />
        })}
        {focusSeg && <FocusArc seg={focusSeg} fps={fps} px={px} py={py} clampX={clampX} clampY={clampY} />}

        {/* contacts */}
        {events.map((ev) => {
          if (!ev.start_xyz_m) return null
          const focused = ev.event_id === focusedId
          const cx = px(clampX(ev.start_xyz_m[0]))
          const cy = py(clampY(ev.start_xyz_m[1]))
          return (
            <g key={ev.event_id} className="cursor-pointer" opacity={focusedId && !focused ? 0.65 : 1} onClick={() => onSelect(ev.event_id, ev.timestamp_s)}>
              <title>{`${ev.event_id} ${SKILL_NAMES[ev.skill]}${ev.evaluation}`}</title>
              <circle cx={cx} cy={cy} r={focused ? 11 : 8} fill="#0e1b22" fillOpacity="0.88" stroke={sideColor(ev.court_side)} strokeWidth={focused ? 3 : 2} />
              <text x={cx} y={cy} textAnchor="middle" dominantBaseline="central" fontSize="11" fontWeight="700" fill="#fff">{ev.skill}</text>
            </g>
          )
        })}

        {/* players at the current video frame (active on-court players only, excluding bench/referee) */}
        {players?.players
          .filter((p) => p.is_on_court && (!p.role || p.role === 'player'))
          .map((p) => {
          const cx = px(clampX(p.x_m))
          const cy = py(clampY(p.y_m))
          return (
            <g key={p.track_id} pointerEvents="none">
              <circle cx={cx} cy={cy} r="9" fill={sideColor(p.court_side)} stroke="#0e1b22" strokeWidth="2" />
              <text x={cx} y={cy} textAnchor="middle" dominantBaseline="central" fontSize="10" fontWeight="800" fill="#0e1b22">
                {p.jersey_number ?? '?'}
              </text>
            </g>
          )
        })}

        {/* team labels on the out-of-bounds margins */}
        <text x={W / 2} y={M - 12} textAnchor="middle" fontSize="12" fontWeight="700" fill={sideColor('side_a')} stroke="#0e1b22" strokeWidth="3" paintOrder="stroke">{teams.side_a}</text>
        <text x={W / 2} y={H - 12} textAnchor="middle" fontSize="12" fontWeight="700" fill={sideColor('side_b')} stroke="#0e1b22" strokeWidth="3" paintOrder="stroke">{teams.side_b}</text>
      </svg>
      <button
        type="button"
        onClick={() => setMirror((m) => !m)}
        className="absolute top-2 right-2 rounded bg-canvas/80 px-2 py-0.5 text-xs text-muted hover:text-ink"
        title="Flip left and right to match a different camera angle"
      >
        Flip view
      </button>
    </div>
  )
}

function FocusArc({
  seg, fps, px, py, clampX, clampY,
}: {
  seg: BallisticSegment3D
  fps: number
  px: (x: number) => number
  py: (y: number) => number
  clampX: (x: number) => number
  clampY: (y: number) => number
}) {
  const pts = segmentPath(seg, fps)
  const pos = pts.map(([x, y]) => [px(clampX(x)), py(clampY(y))] as const)
  const apex = pts.reduce((best, p, i) => (p[2] > pts[best][2] ? i : best), 0)
  const cross = seg.net_crossing
  const land = seg.landing
  return (
    <g>
      <polyline points={pos.map((p) => p.join(',')).join(' ')} fill="none" stroke="#fff" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" />
      {/* the ball grows with height, so the lift of the arc reads at a glance */}
      {pos.map((p, i) =>
        i % 3 === 0 ? <circle key={i} cx={p[0]} cy={p[1]} r={2 + pts[i][2] * 1.3} fill="#fff" fillOpacity="0.55" /> : null,
      )}
      <text x={pos[apex][0] + 8} y={pos[apex][1] - 6} fontSize="11" fontWeight="700" fill="#fff" stroke="#0e1b22" strokeWidth="3" paintOrder="stroke">
        {pts[apex][2].toFixed(1)} m
      </text>
      {cross && (
        <g>
          <title>{`Net crossing at ${cross.z_m.toFixed(2)} m, ${cross.clears_net ? 'clears' : 'does not clear'} the net`}</title>
          <rect x={px(cross.x_m) - 6} y={py(NET_Y) - 6} width="12" height="12" transform={`rotate(45 ${px(cross.x_m)} ${py(NET_Y)})`} fill={cross.clears_net ? 'var(--color-good)' : 'var(--color-bad)'} stroke="#0e1b22" strokeWidth="2" />
        </g>
      )}
      {land && (
        <g>
          <title>{`${land.is_in ? 'In' : 'Out'} at (${land.x_m.toFixed(1)}, ${land.y_m.toFixed(1)}) m${land.extrapolated ? ', extrapolated' : ''}`}</title>
          <circle cx={px(clampX(land.x_m))} cy={py(clampY(land.y_m))} r="10" fill={land.is_in ? 'var(--color-good)' : 'var(--color-bad)'} fillOpacity="0.28" stroke={land.is_in ? 'var(--color-good)' : 'var(--color-bad)'} strokeWidth="3" strokeDasharray={land.extrapolated ? '4 3' : undefined} />
          <circle cx={px(clampX(land.x_m))} cy={py(clampY(land.y_m))} r="3" fill={land.is_in ? 'var(--color-good)' : 'var(--color-bad)'} />
        </g>
      )}
    </g>
  )
}

/** Side view (court length vs. height): shows whether an arc clears the net tape and antennas. */
export function ElevationInset({
  seg, fps, rule,
}: {
  seg: BallisticSegment3D | null
  fps: number
  rule: string
}) {
  const w = 300
  const h = 120
  const pad = 14
  const zMax = 5
  const ex = (y: number) => pad + (Math.min(Math.max(y, -2), 20) + 2) * ((w - 2 * pad) / 22)
  const ez = (z: number) => h - pad - (Math.min(z, zMax) / zMax) * (h - 2 * pad)
  const { net, antenna } = netHeights(rule)
  const pts = seg ? segmentPath(seg, fps) : []
  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="block w-full rounded bg-canvas" role="img" aria-label="Side view of the ball flight against the net">
      <line x1={ex(-2)} x2={ex(20)} y1={ez(0)} y2={ez(0)} stroke="var(--color-wood)" strokeWidth="3" />
      <line x1={ex(NET_Y)} x2={ex(NET_Y)} y1={ez(0)} y2={ez(antenna)} stroke="#fff" strokeOpacity="0.35" strokeWidth="2" />
      <line x1={ex(NET_Y) - 9} x2={ex(NET_Y) + 9} y1={ez(net)} y2={ez(net)} stroke="#fff" strokeWidth="3" />
      <line x1={ex(NET_Y) - 9} x2={ex(NET_Y) + 9} y1={ez(antenna)} y2={ez(antenna)} stroke="var(--color-warn)" strokeWidth="2" />
      {/* reference heights run to the right edge so labels stay clear of the arc */}
      <line x1={ex(NET_Y) + 9} x2={w - pad} y1={ez(net)} y2={ez(net)} stroke="#fff" strokeOpacity="0.25" strokeDasharray="2 3" />
      <line x1={ex(NET_Y) + 9} x2={w - pad} y1={ez(antenna)} y2={ez(antenna)} stroke="var(--color-warn)" strokeOpacity="0.35" strokeDasharray="2 3" />
      <text x={w - pad} y={ez(net) + 12} textAnchor="end" fontSize="10" fill="var(--color-muted)">{net.toFixed(2)} m net</text>
      <text x={w - pad} y={ez(antenna) - 4} textAnchor="end" fontSize="10" fill="var(--color-muted)">{antenna.toFixed(2)} m antenna</text>
      {pts.length > 1 && (
        <polyline points={pts.map(([, y, z]) => `${ex(y)},${ez(z)}`).join(' ')} fill="none" stroke="#fff" strokeWidth="2.5" strokeLinecap="round" />
      )}
      {seg?.net_crossing && (
        <circle cx={ex(NET_Y)} cy={ez(seg.net_crossing.z_m)} r="5" fill={seg.net_crossing.clears_net ? 'var(--color-good)' : 'var(--color-bad)'} stroke="#0e1b22" strokeWidth="2" />
      )}
      {!seg && (
        <text x={pad} y={22} textAnchor="start" fontSize="12" fill="var(--color-muted)">Select a contact to see its arc</text>
      )}
    </svg>
  )
}
