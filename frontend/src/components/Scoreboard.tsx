import type { RallyTelemetry, Side } from '../api/types'
import { rallyLabel, sideColor } from '../lib/geometry'

interface Props {
  rally: RallyTelemetry | null
  teams: { side_a: string; side_b: string }
}

export function Scoreboard({ rally, teams }: Props) {
  if (!rally) return null
  const r = rally.rotation
  const sides: { side: Side; score: number; rot: number }[] = [
    { side: 'side_a', score: r.score_a, rot: r.side_a_rot },
    { side: 'side_b', score: r.score_b, rot: r.side_b_rot },
  ]
  return (
    <section className="rounded-md border border-rule bg-panel p-3" aria-label="Scoreboard">
      <div className="mb-2 flex items-center gap-2">
        <h2 className="text-base font-semibold">Rally</h2>
        <span className="num text-base">{rallyLabel(rally.rally_id)}</span>
        <span className="chip border border-rule text-muted" title="Set this rally belongs to">Set {r.set_number}</span>
        <span className="ml-auto text-xs text-muted">Score entering the rally</span>
      </div>
      <div className="grid grid-cols-2 gap-2">
        {sides.map(({ side, score, rot }) => {
          const serving = r.serving_side === side
          const won = rally.winner_side === side
          return (
            <div key={side} className="rounded border border-rule bg-canvas px-3 py-2" style={{ borderTopColor: sideColor(side), borderTopWidth: 3 }}>
              <div className="flex items-center justify-between gap-2 text-sm">
                <span className="truncate font-semibold" style={{ color: sideColor(side) }}>{teams[side]}</span>
                {serving && <span className="rounded-full bg-ink px-2 text-[11px] font-semibold text-canvas" title="Serving">Serving</span>}
              </div>
              <div className="num text-[40px] leading-none">{score}</div>
              <div className="mt-1 flex items-center justify-between text-xs text-muted">
                <span>Rotation <span className="num text-sm text-ink">{rot}</span></span>
                {won && <span className="font-semibold text-good">Won the rally</span>}
              </div>
            </div>
          )
        })}
      </div>
      {rally.winner_side === null && <p className="mt-2 text-xs text-muted">The winner of this rally could not be determined.</p>}
    </section>
  )
}
