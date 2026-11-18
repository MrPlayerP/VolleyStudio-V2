import { useEffect, useId, useRef, useState } from 'react'
import type { SwitchSidesMode } from '../api/types'
import { SWITCH_LABELS, jerseyValid } from '../lib/matchSetup'
import type { MatchSetupValues } from '../lib/matchSetup'
import { MAX_NAME, parseRoster } from '../lib/roster'

interface Props {
  value: MatchSetupValues
  onChange: (v: MatchSetupValues) => void
}

/** Match setup button + anchored panel (teams, server, side switching, optional rosters). */
export function MatchSetupPopover({ value, onChange }: Props) {
  const [open, setOpen] = useState(false)
  const wrap = useRef<HTMLDivElement>(null)
  const button = useRef<HTMLButtonElement>(null)
  const panelId = useId()

  useEffect(() => {
    if (!open) return
    const onDown = (e: MouseEvent) => {
      if (!wrap.current?.contains(e.target as Node)) setOpen(false)
    }
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setOpen(false)
        button.current?.focus()
      }
    }
    document.addEventListener('mousedown', onDown)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDown)
      document.removeEventListener('keydown', onKey)
    }
  }, [open])

  const set = <K extends keyof MatchSetupValues>(k: K, v: MatchSetupValues[K]) => onChange({ ...value, [k]: v })
  const home = parseRoster(value.homeRoster)
  const away = parseRoster(value.awayRoster)
  const problems = (!jerseyValid(value.jersey) ? 1 : 0) + home.errors.length + away.errors.length
  const summary = `${value.home.trim() || 'Home'} vs ${value.away.trim() || 'Away'}${value.jersey && jerseyValid(value.jersey) ? ` · #${value.jersey} serves` : ''}`

  return (
    <div ref={wrap} className="flex flex-col gap-1 text-xs text-muted">
      <span>Match</span>
      <button
        ref={button}
        type="button"
        aria-expanded={open}
        aria-controls={open ? panelId : undefined}
        onClick={() => setOpen((o) => !o)}
        className={`flex max-w-[17rem] items-center gap-2 rounded border px-2 py-1 text-sm text-ink hover:bg-raised ${problems ? 'border-bad' : 'border-rule'}`}
      >
        <span className="truncate">{summary}</span>
        <span aria-hidden className="text-muted">{open ? '▴' : '▾'}</span>
      </button>
      {open && (
        <div
          id={panelId}
          role="dialog"
          aria-label="Match setup"
          className="absolute top-full right-4 z-40 mt-1 max-h-[75vh] w-[min(34rem,calc(100%-2rem))] overflow-auto rounded-lg border border-rule bg-panel p-4 text-ink shadow-2xl"
        >
          <div className="mb-3 flex items-center">
            <h2 className="text-base font-semibold">Match setup</h2>
            <button type="button" className="ml-auto text-xs text-muted hover:text-ink" onClick={() => setOpen(false)}>Close</button>
          </div>
          <div className="grid gap-3 sm:grid-cols-2">
            <Field label="Home team">
              <input value={value.home} onChange={(e) => set('home', e.target.value)} maxLength={64} />
            </Field>
            <Field label="Away team">
              <input value={value.away} onChange={(e) => set('away', e.target.value)} maxLength={64} />
            </Field>
            <Field label="Server jersey" hint="Credits the opening serve when the server is hidden">
              <input value={value.jersey} onChange={(e) => set('jersey', e.target.value)} className="num" inputMode="numeric" placeholder="Optional, 1 to 99" aria-invalid={!jerseyValid(value.jersey)} />
              {!jerseyValid(value.jersey) && <span className="text-bad">Use a number from 1 to 99.</span>}
            </Field>
            <Field label="Starting set" hint="Use 3 for a clip that only shows set 3">
              <select value={value.setNumber} onChange={(e) => set('setNumber', Number(e.target.value))}>
                {[1, 2, 3, 4, 5].map((n) => <option key={n} value={n}>Set {n}{n === 5 ? ' (deciding)' : ''}</option>)}
              </select>
            </Field>
            <Field label="Teams switch sides" className="sm:col-span-2">
              <select value={value.switchMode} onChange={(e) => set('switchMode', e.target.value as SwitchSidesMode)}>
                {(Object.keys(SWITCH_LABELS) as SwitchSidesMode[]).map((m) => <option key={m} value={m}>{SWITCH_LABELS[m]}</option>)}
              </select>
            </Field>
            <RosterField label={`${value.home.trim() || 'Home'} roster`} text={value.homeRoster} errors={home.errors} onChange={(t) => set('homeRoster', t)} />
            <RosterField label={`${value.away.trim() || 'Away'} roster`} text={value.awayRoster} errors={away.errors} onChange={(t) => set('awayRoster', t)} />
          </div>
          <p className="mt-3 text-xs text-muted">Rosters are optional: one player per line, like “7 Jane Doe” (names up to {MAX_NAME} characters).</p>
        </div>
      )}
    </div>
  )
}

function RosterField({ label, text, errors, onChange }: { label: string; text: string; errors: string[]; onChange: (t: string) => void }) {
  return (
    <Field label={label}>
      <textarea
        value={text}
        onChange={(e) => onChange(e.target.value)}
        rows={5}
        spellCheck={false}
        placeholder={'7 Jane Doe\n12 Kim Park'}
        aria-invalid={errors.length > 0}
        className="num min-h-24 w-full resize-y rounded border border-rule bg-canvas px-2 py-1 text-sm"
      />
      {errors.slice(0, 3).map((e) => <span key={e} className="text-bad">{e}</span>)}
      {errors.length > 3 && <span className="text-bad">…and {errors.length - 3} more.</span>}
    </Field>
  )
}

function Field({ label, hint, className = '', children }: { label: string; hint?: string; className?: string; children: React.ReactNode }) {
  return (
    <label className={`flex min-w-0 flex-col gap-1 text-xs text-muted ${className}`} title={hint}>
      {label}
      {children}
    </label>
  )
}
