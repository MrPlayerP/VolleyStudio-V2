import type { RallyTelemetry } from '../api/types'
import { SKILL_NAMES, fmtTime, sideColor } from '../lib/geometry'

interface Props {
  rallies: RallyTelemetry[]
  duration: number
  time: number
  focusedId: string | null
  onSeek: (t: number) => void
  onSelect: (eventId: string, t: number) => void
}

/** Whole-clip strip: rally spans, one tick per contact (colored by side), and the playhead. */
export function EventTimeline({ rallies, duration, time, focusedId, onSeek, onSelect }: Props) {
  const pct = (t: number) => `${Math.min(Math.max(t / duration, 0), 1) * 100}%`
  return (
    <div
      className="relative h-14 shrink-0 cursor-pointer select-none rounded-md border border-rule bg-panel"
      role="slider"
      tabIndex={0}
      aria-label="Clip timeline"
      aria-valuemin={0}
      aria-valuemax={Math.round(duration)}
      aria-valuenow={Math.round(time)}
      aria-valuetext={fmtTime(time)}
      onClick={(e) => {
        const r = e.currentTarget.getBoundingClientRect()
        onSeek(((e.clientX - r.left) / r.width) * duration)
      }}
      onKeyDown={(e) => {
        if (e.key === 'ArrowRight') onSeek(time + 0.5)
        if (e.key === 'ArrowLeft') onSeek(time - 0.5)
      }}
    >
      {rallies.map((r) => {
        if (r.events.length === 0) return null
        const a = r.events[0].timestamp_s
        const b = r.events[r.events.length - 1].timestamp_s
        return (
          <div
            key={r.rally_id}
            className="absolute inset-y-1 rounded bg-raised/80"
            style={{ left: pct(a), width: `calc(${pct(b)} - ${pct(a)})` }}
            title={`Rally ${r.rally_id}`}
          />
        )
      })}
      {rallies.flatMap((r) =>
        r.events.map((ev) => {
          const focused = ev.event_id === focusedId
          return (
            <button
              key={ev.event_id}
              type="button"
              title={`${ev.event_id} ${SKILL_NAMES[ev.skill]}${ev.evaluation} at ${fmtTime(ev.timestamp_s)}`}
              onClick={(e) => {
                e.stopPropagation()
                onSelect(ev.event_id, ev.timestamp_s)
              }}
              className="absolute top-1.5 bottom-1.5 -translate-x-1/2 px-1.5"
              style={{ left: pct(ev.timestamp_s) }}
            >
              <span
                className="block h-full rounded-sm"
                style={{
                  width: focused ? 4 : 2,
                  background: sideColor(ev.court_side),
                  opacity: ev.committed ? 1 : 0.5,
                  outline: focused ? '2px solid var(--color-ink)' : 'none',
                  outlineOffset: 2,
                }}
              />
              <span className="num absolute -bottom-0.5 left-1/2 -translate-x-1/2 text-[11px] leading-none text-ink">
                {ev.skill}
              </span>
            </button>
          )
        }),
      )}
      <div className="pointer-events-none absolute inset-y-0 w-px bg-ink" style={{ left: pct(time) }} />
    </div>
  )
}
