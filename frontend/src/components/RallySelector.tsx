import type { RallyTelemetry } from '../api/types'
import { rallyLabel } from '../lib/geometry'

export type RallyFilter = number | 'all'

interface Props {
  rallies: RallyTelemetry[]
  value: RallyFilter
  /** Rally currently in view, so the step buttons work from "All" too. */
  current: number | null
  onChange: (value: RallyFilter) => void
}

/** Compact All / R001 / R002… filter with step buttons. Hidden for single-rally clips. */
export function RallySelector({ rallies, value, current, onChange }: Props) {
  if (rallies.length < 2) return null
  const multiSet = new Set(rallies.map((r) => r.rotation.set_number)).size > 1
  const at = rallies.findIndex((r) => r.rally_id === (value === 'all' ? current : value))
  const step = (d: -1 | 1) => {
    const next = rallies[Math.min(Math.max((at < 0 ? 0 : at) + d, 0), rallies.length - 1)]
    onChange(next.rally_id)
  }
  const btn = 'rounded border border-rule px-2 leading-none hover:bg-raised disabled:hover:bg-transparent'
  return (
    <div role="group" aria-label="Rally filter" className="flex shrink-0 items-center gap-1.5 text-sm">
      <span className="text-xs text-muted">Rally</span>
      <button type="button" className={btn} aria-label="Previous rally" disabled={at <= 0} onClick={() => step(-1)}>‹</button>
      <select
        aria-label="Show rally"
        value={value}
        onChange={(e) => onChange(e.target.value === 'all' ? 'all' : Number(e.target.value))}
      >
        <option value="all">All rallies</option>
        {rallies.map((r) => (
          <option key={r.rally_id} value={r.rally_id}>
            {rallyLabel(r.rally_id)}{multiSet ? ` · Set ${r.rotation.set_number}` : ''}
          </option>
        ))}
      </select>
      <button type="button" className={btn} aria-label="Next rally" disabled={at < 0 || at >= rallies.length - 1} onClick={() => step(1)}>›</button>
    </div>
  )
}
