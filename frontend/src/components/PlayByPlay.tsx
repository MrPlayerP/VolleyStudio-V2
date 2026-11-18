import { memo, useEffect, useRef, useState } from 'react'
import type { EventPatch, RallyTelemetry, Side, SkillCode, SkillEvent, Evaluation } from '../api/types'
import { EVALUATIONS, EVAL_NAMES, SKILLS, SKILL_NAMES, fmtTime, rallyLabel, sideColor } from '../lib/geometry'
import type { Teams } from '../lib/geometry'

const EVAL_COLOR: Record<string, string> = {
  '#': 'var(--color-good)',
  '+': '#8ccf7e',
  '!': 'var(--color-muted)',
  '-': 'var(--color-warn)',
  '/': '#b79cf0',
  '=': 'var(--color-bad)',
}

interface Props {
  rallies: RallyTelemetry[]
  /** Team names for the contact form (the rally in focus). */
  teams: Teams
  /** Team names by side for any given rally (they swap when teams change ends). */
  teamsOf: (rally: RallyTelemetry) => Teams
  /** Roster name for an event's jersey, when a roster was entered. */
  nameOf: (rally: RallyTelemetry, ev: SkillEvent) => string | null
  focusedId: string | null
  followPlayhead: boolean
  currentTime: () => number
  fps: number
  onSelect: (eventId: string, t: number) => void
  onPatch: (eventId: string, patch: EventPatch) => Promise<boolean>
  onCreate: (body: { frame_idx: number; timestamp_s: number; court_side: Side; skill: SkillCode; evaluation: Evaluation; jersey_number: number | null }) => Promise<unknown>
  onDelete: (eventId: string) => Promise<boolean>
}

export const PlayByPlay = memo(function PlayByPlay(props: Props) {
  const { rallies, teams, focusedId, followPlayhead } = props
  const focusedRow = useRef<HTMLTableRowElement | null>(null)

  useEffect(() => {
    if (followPlayhead) focusedRow.current?.scrollIntoView({ block: 'nearest' })
  }, [focusedId, followPlayhead])

  const total = rallies.reduce((n, r) => n + r.events.length, 0)
  const reviewed = rallies.reduce((n, r) => n + r.events.filter((e) => e.verified).length, 0)

  return (
    <section className="flex min-h-0 flex-1 flex-col rounded-md border border-rule bg-panel" aria-label="Play-by-play">
      <header className="flex flex-wrap items-baseline gap-x-4 gap-y-0.5 border-b border-rule px-3 py-2">
        <h2 className="text-base font-semibold">Play-by-play</h2>
        <span className="num text-xs text-muted">{reviewed} of {total} contacts reviewed</span>
        <span className="text-xs text-muted lg:ml-auto">Changing any field marks the contact as reviewed and rewrites the .dvw.</span>
      </header>
      <div className="min-h-0 flex-1 overflow-auto">
        <table className="w-full min-w-[700px] lg:min-w-[760px] border-separate border-spacing-0 text-left">
          <thead className="sticky top-0 z-10 bg-panel text-xs text-muted">
            <tr>
              {['Time', 'Contact', 'Team', 'Jersey', 'Skill', 'Result', 'From', 'To', 'Speed', 'Note', ''].map((h) => (
                <th key={h || 'actions'} className={`border-b border-rule px-1 py-1.5 font-medium ${h === 'Speed' ? 'max-lg:hidden' : ''}`}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rallies.map((r) => (
              <RallyRows key={r.rally_id} rally={r} {...props} focusedRow={focusedRow} teams={teams} />
            ))}
            {total === 0 && (
              <tr><td colSpan={11} className="px-3 py-6 text-center text-muted">No contacts were detected. Add one below at the playhead.</td></tr>
            )}
          </tbody>
        </table>
      </div>
      <AddContact {...props} />
    </section>
  )
})

function RallyRows(props: Props & { rally: RallyTelemetry; focusedRow: React.RefObject<HTMLTableRowElement | null> }) {
  const { rally, focusedId, onSelect, focusedRow } = props
  const teams = props.teamsOf(rally)
  return (
    <>
      <tr>
        <th colSpan={11} className="bg-canvas/60 px-3 py-1 text-left text-xs font-semibold text-muted">
          {rallyLabel(rally.rally_id)}
          <span className="ml-2 font-normal">Set {rally.rotation.set_number}</span>
          {rally.winner_side && (
            <span className="ml-3 font-normal" style={{ color: sideColor(rally.winner_side) }}>
              Won by {teams[rally.winner_side]}
            </span>
          )}
        </th>
      </tr>
      {rally.events.map((ev) => (
        <EventRow
          key={ev.event_id}
          ev={ev}
          teams={teams}
          name={props.nameOf(rally, ev)}
          focused={ev.event_id === focusedId}
          rowRef={ev.event_id === focusedId ? focusedRow : undefined}
          onSelect={onSelect}
          onPatch={props.onPatch}
          onDelete={props.onDelete}
        />
      ))}
    </>
  )
}

function EventRow({
  ev, teams, name, focused, rowRef, onSelect, onPatch, onDelete,
}: {
  ev: SkillEvent
  teams: Teams
  name: string | null
  focused: boolean
  rowRef?: React.RefObject<HTMLTableRowElement | null>
  onSelect: (id: string, t: number) => void
  onPatch: (id: string, p: EventPatch) => Promise<boolean>
  onDelete: (id: string) => Promise<boolean>
}) {
  const [busy, setBusy] = useState(false)
  const [result, setResult] = useState<'saved' | 'failed' | null>(null)
  const timer = useRef<number | undefined>(undefined)
  useEffect(() => () => window.clearTimeout(timer.current), [])
  const flash = (r: 'saved' | 'failed') => {
    setResult(r)
    window.clearTimeout(timer.current)
    timer.current = window.setTimeout(() => setResult(null), 2000)
  }
  const save = async (patch: EventPatch) => {
    setBusy(true)
    setResult(null)
    const ok = await onPatch(ev.event_id, patch)
    setBusy(false)
    flash(ok ? 'saved' : 'failed')
  }
  const cell = 'border-b border-rule/60 px-1 py-1 align-middle'
  return (
    <tr
      ref={rowRef}
      onClick={() => onSelect(ev.event_id, ev.timestamp_s)}
      className={`cursor-pointer ${focused ? 'bg-raised' : 'hover:bg-raised/50'} ${busy ? 'opacity-60' : ''}`}
      style={focused ? { boxShadow: `inset 0 1px 0 ${sideColor(ev.court_side)}55, inset 0 -1px 0 ${sideColor(ev.court_side)}55` } : undefined}
      aria-selected={focused}
    >
      <td className={`${cell} num whitespace-nowrap text-sm`} style={{ boxShadow: `inset ${focused ? 5 : 3}px 0 0 ${sideColor(ev.court_side)}` }}>
        {fmtTime(ev.timestamp_s)}
      </td>
      <td className={`${cell} whitespace-nowrap text-xs`}>
        <span className="num text-sm">{ev.event_id}</span>
        {ev.verified && <span className="chip ml-1.5 bg-good/20 text-good" title="A coach has reviewed this contact">✓ Reviewed</span>}
        {ev.relabeled_from && <span className="chip ml-1.5 border border-warn/50 bg-warn/15 text-warn" title="Relabeled by the 1.5 s lookahead">↻ was {ev.relabeled_from}</span>}
      </td>
      <td className={cell} onClick={(e) => e.stopPropagation()}>
        <select aria-label={`${ev.event_id} team`} value={ev.court_side} onChange={(e) => void save({ court_side: e.target.value as Side })} style={{ color: sideColor(ev.court_side) }}>
          <option value="side_a">{teams.side_a}</option>
          <option value="side_b">{teams.side_b}</option>
        </select>
      </td>
      <td className={cell} onClick={(e) => e.stopPropagation()}>
        <div className="flex items-center gap-1.5">
          <NullableNumber label={`${ev.event_id} jersey`} value={ev.jersey_number} min={1} max={99} width="w-12" onCommit={(v) => save({ jersey_number: v })} />
          {name && <span className="max-w-24 truncate text-xs text-muted" title={name}>{name}</span>}
        </div>
      </td>
      <td className={cell} onClick={(e) => e.stopPropagation()}>
        <select aria-label={`${ev.event_id} skill`} value={ev.skill} onChange={(e) => void save({ skill: e.target.value as SkillCode })}>
          {SKILLS.map((s) => <option key={s} value={s}>{s} {SKILL_NAMES[s]}</option>)}
        </select>
      </td>
      <td className={cell} onClick={(e) => e.stopPropagation()}>
        <select aria-label={`${ev.event_id} result`} value={ev.evaluation} onChange={(e) => void save({ evaluation: e.target.value as Evaluation })} style={{ color: EVAL_COLOR[ev.evaluation] }}>
          {EVALUATIONS.map((q) => <option key={q} value={q}>{q} {EVAL_NAMES[q]}</option>)}
        </select>
      </td>
      <td className={cell} onClick={(e) => e.stopPropagation()}>
        <ZoneSelect label={`${ev.event_id} from zone`} value={ev.start_zone} onChange={(z) => save({ start_zone: z })} />
      </td>
      <td className={cell} onClick={(e) => e.stopPropagation()}>
        <ZoneSelect label={`${ev.event_id} to zone`} value={ev.end_zone} onChange={(z) => save({ end_zone: z })} />
      </td>
      <td className={`${cell} num whitespace-nowrap text-sm tabular-nums text-muted max-lg:hidden`}>{ev.speed_kmh == null ? '–' : `${Math.round(ev.speed_kmh)} km/h`}</td>
      <td className={cell} onClick={(e) => e.stopPropagation()}>
        <NoteInput label={`${ev.event_id} note`} value={ev.note} onCommit={(v) => save({ note: v })} />
      </td>
      <td className={cell} onClick={(e) => e.stopPropagation()}>
        <span className="flex items-center justify-end gap-2">
        <span role="status" aria-live="polite" className={`w-12 text-right text-xs ${result === 'failed' ? 'text-bad' : 'text-good'}`}>
          {busy ? <span className="text-muted">Saving</span> : result === 'saved' ? '✓ Saved' : result === 'failed' ? 'Failed' : ''}
        </span>
        <button
          type="button"
          className="rounded px-1.5 py-1 text-xs text-muted hover:bg-bad/20 hover:text-bad"
          onClick={() => { if (confirm(`Delete ${ev.event_id}? It will be removed from the .dvw file.`)) void onDelete(ev.event_id) }}
        >
          Delete
        </button>
        </span>
      </td>
    </tr>
  )
}

function ZoneSelect({ label, value, onChange }: { label: string; value: number | null; onChange: (z: number | null) => void }) {
  return (
    <select aria-label={label} value={value ?? ''} onChange={(e) => onChange(e.target.value === '' ? null : Number(e.target.value))}>
      <option value="">–</option>
      {[1, 2, 3, 4, 5, 6].map((z) => <option key={z} value={z}>{z}</option>)}
    </select>
  )
}

/** Number box that saves on Enter or blur, only when the value actually changed. */
function NullableNumber({ label, value, min, max, width, onCommit }: { label: string; value: number | null; min: number; max: number; width: string; onCommit: (v: number | null) => void }) {
  const [text, setText] = useState(value == null ? '' : String(value))
  const [seen, setSeen] = useState(value)
  if (seen !== value) {
    setSeen(value)
    setText(value == null ? '' : String(value))
  }
  const commit = () => {
    const next = text.trim() === '' ? null : Math.min(Math.max(Math.round(Number(text)), min), max)
    if (next !== null && Number.isNaN(next)) return setText(value == null ? '' : String(value))
    if (next !== value) onCommit(next)
  }
  return (
    <input
      aria-label={label}
      className={`${width} num`}
      inputMode="numeric"
      placeholder="–"
      value={text}
      onChange={(e) => setText(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => { if (e.key === 'Enter') e.currentTarget.blur() }}
    />
  )
}

function NoteInput({ label, value, onCommit }: { label: string; value: string | null; onCommit: (v: string | null) => void }) {
  const [text, setText] = useState(value ?? '')
  const [seen, setSeen] = useState(value)
  if (seen !== value) {
    setSeen(value)
    setText(value ?? '')
  }
  const commit = () => {
    const next = text.trim() === '' ? null : text.trim()
    if (next !== value) onCommit(next)
  }
  return (
    <input
      aria-label={label}
      className="w-24 2xl:w-40"
      placeholder="Add a note"
      maxLength={200}
      value={text}
      onChange={(e) => setText(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => { if (e.key === 'Enter') e.currentTarget.blur() }}
    />
  )
}

function AddContact({ teams, fps, currentTime, onCreate }: Props) {
  const [side, setSide] = useState<Side>('side_b')
  const [skill, setSkill] = useState<SkillCode>('D')
  const [evaluation, setEvaluation] = useState<Evaluation>('!')
  const [jersey, setJersey] = useState('')
  const [busy, setBusy] = useState(false)
  return (
    <footer className="flex flex-wrap items-center gap-2 border-t border-rule bg-panel px-3 py-2 text-xs text-muted">
      <span className="text-sm font-semibold text-ink">Missed a contact?</span>
      <select aria-label="New contact team" value={side} onChange={(e) => setSide(e.target.value as Side)} style={{ color: sideColor(side) }}>
        <option value="side_a">{teams.side_a}</option>
        <option value="side_b">{teams.side_b}</option>
      </select>
      <select aria-label="New contact skill" value={skill} onChange={(e) => setSkill(e.target.value as SkillCode)}>
        {SKILLS.map((s) => <option key={s} value={s}>{s} {SKILL_NAMES[s]}</option>)}
      </select>
      <select aria-label="New contact result" value={evaluation} onChange={(e) => setEvaluation(e.target.value as Evaluation)}>
        {EVALUATIONS.map((q) => <option key={q} value={q}>{q} {EVAL_NAMES[q]}</option>)}
      </select>
      <input aria-label="New contact jersey" className="num w-16" placeholder="Jersey" inputMode="numeric" value={jersey} onChange={(e) => setJersey(e.target.value)} />
      <button
        type="button"
        disabled={busy}
        className="rounded bg-side-a px-3 py-1 font-semibold text-canvas hover:brightness-110 disabled:opacity-60"
        onClick={async () => {
          setBusy(true)
          const now = currentTime()
          const j = Number(jersey)
          await onCreate({ frame_idx: Math.round(now * fps), timestamp_s: now, court_side: side, skill, evaluation, jersey_number: jersey && j >= 1 && j <= 99 ? Math.round(j) : null })
          setBusy(false)
        }}
      >
        Add contact at playhead
      </button>
    </footer>
  )
}
