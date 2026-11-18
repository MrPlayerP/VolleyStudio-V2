import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../api/client'
import type { CalibrationPreview, KeypointMap, OverlaySegment, RuleSetName } from '../api/types'

interface Props {
  videoPath: string
  configPath: string
  rule: RuleSetName
  existingPaths: string[]
  onClose: () => void
  onSaved: (configPath: string) => void
}

const OVERLAY_COLOR = { floor: '#f6f1e4', net: '#ffffff', antenna: '#f08a4b' } as const
const pretty = (n: string) => n.replaceAll('_', ' ')
const stem = (p: string) => (p.split('/').pop() ?? '').replace(/\.json$/, '')

export function CalibrationEditor({ videoPath, configPath, rule, existingPaths, onClose, onSaved }: Props) {
  const [base, setBase] = useState<CalibrationPreview | null>(null)
  const [points, setPoints] = useState<KeypointMap>({})
  const [overlay, setOverlay] = useState<OverlaySegment[]>([])
  const [fit, setFit] = useState<{ rms: number | null; max: number | null; n: number; error: string | null }>({ rms: null, max: null, n: 0, error: null })
  const [selected, setSelected] = useState<string | null>(null)
  const [name, setName] = useState(stem(configPath) || 'court_new')
  const [saveError, setSaveError] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)
  const [loadError, setLoadError] = useState<string | null>(null)
  const seq = useRef(0)
  const dialog = useRef<HTMLDivElement>(null)

  const applyFit = useCallback((p: CalibrationPreview) => {
    setOverlay(p.overlay)
    setFit({ rms: p.reprojection_rms_px, max: p.reprojection_max_px, n: p.n_points, error: p.error })
  }, [])

  useEffect(() => {
    dialog.current?.focus()
    api.calibratePreview({ video_path: videoPath, court_config_path: configPath || null, rule_profile: rule })
      .then((p) => {
        setBase(p)
        setPoints(p.pixel_keypoints)
        applyFit(p)
        setSelected(p.keypoint_names.find((n) => p.pixel_keypoints[n] == null) ?? p.keypoint_names[0])
      })
      .catch((e: Error) => setLoadError(e.message))
  }, [videoPath, configPath, rule, applyFit])

  // Re-fit shortly after every change; stale responses are dropped.
  const refit = useCallback((next: KeypointMap) => {
    const mine = ++seq.current
    window.setTimeout(() => {
      if (mine !== seq.current) return
      api.calibratePreview({ video_path: videoPath, pixel_keypoints: next, rule_profile: rule })
        .then((p) => { if (mine === seq.current) applyFit(p) })
        .catch((e: Error) => setFit((f) => ({ ...f, error: e.message })))
    }, 250)
  }, [videoPath, rule, applyFit])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  if (loadError) {
    return <Shell dialog={dialog} onClose={onClose}><p className="p-6 text-bad">Could not load frame 0: {loadError}</p></Shell>
  }
  if (!base) return <Shell dialog={dialog} onClose={onClose}><p className="p-6 text-muted">Loading the first frame…</p></Shell>

  const [iw, ih] = base.image_size
  const names = base.keypoint_names
  const place = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!selected) return
    const r = e.currentTarget.getBoundingClientRect()
    const x = Math.round(((e.clientX - r.left) / r.width) * iw * 10) / 10
    const y = Math.round(((e.clientY - r.top) / r.height) * ih * 10) / 10
    const next = { ...points, [selected]: [x, y] as [number, number] }
    setPoints(next)
    refit(next)
    const after = names[(names.indexOf(selected) + 1) % names.length]
    setSelected(next[after] == null ? after : names.find((n) => next[n] == null) ?? after)
  }
  const clear = (n: string) => {
    const next = { ...points, [n]: null }
    setPoints(next)
    refit(next)
  }
  const quality = fit.rms == null ? 'text-muted' : fit.rms < 5 ? 'text-good' : fit.rms < 10 ? 'text-warn' : 'text-bad'
  const overwrites = existingPaths.includes(`config/${name}.json`)
  const save = async () => {
    setSaving(true)
    setSaveError(null)
    try {
      const res = await api.calibrateSave({ video_path: videoPath, config_name: name, pixel_keypoints: points, rule_profile: rule })
      onSaved(res.court_config_path)
    } catch (e) {
      setSaveError(e instanceof Error ? e.message : String(e))
    }
    setSaving(false)
  }

  return (
    <Shell dialog={dialog} onClose={onClose}>
      <div className="grid min-h-0 flex-1 grid-cols-1 gap-4 overflow-auto p-3 lg:grid-cols-[minmax(0,1fr)_280px] lg:overflow-hidden lg:p-4">
        <div className="relative min-h-0 self-start overflow-hidden rounded border border-rule">
          <img src={`data:image/jpeg;base64,${base.image_jpeg_b64}`} alt="First frame of the video" className="block w-full" draggable={false} />
          <svg viewBox={`0 0 ${iw} ${ih}`} className="absolute inset-0 h-full w-full cursor-crosshair" onClick={place} aria-label="Click to place the selected keypoint">
            {overlay.map((s, i) => (
              <polyline key={i} points={s.points.map((p) => p.join(',')).join(' ')} fill="none" stroke={OVERLAY_COLOR[s.kind]} strokeWidth="2.5" vectorEffect="non-scaling-stroke" strokeOpacity="0.9" />
            ))}
            {names.map((n, i) => {
              const p = points[n]
              if (!p) return null
              const sel = n === selected
              return (
                <g key={n} pointerEvents="none">
                  <circle cx={p[0]} cy={p[1]} r={sel ? 24 : 17} fill={n.includes('antenna') ? '#f08a4b' : '#5b95ff'} stroke="#fff" strokeWidth={sel ? 6 : 3} />
                  <text x={p[0]} y={p[1]} textAnchor="middle" dominantBaseline="central" fontSize="22" fontWeight="800" fill="#0e1b22">{i + 1}</text>
                </g>
              )
            })}
          </svg>
        </div>
        <div className="flex min-h-0 flex-col gap-3 lg:overflow-auto">
          <div role="status" className="sticky top-0 z-10 min-h-[44px] rounded border border-rule bg-canvas p-2 text-sm">
            {fit.error ? (
              <span className="text-warn">{fit.error}</span>
            ) : fit.rms == null ? (
              <span className="text-muted">Checking the fit…</span>
            ) : (
              <>Reprojection error <span className={`num text-base ${quality}`}>{fit.rms.toFixed(1)} px</span> <span className="text-muted">(worst {fit.max?.toFixed(1)} px across {fit.n} points)</span></>
            )}
          </div>
          <ol className="grid grid-cols-1 gap-0.5 sm:grid-cols-2 lg:flex lg:flex-col" aria-label="Keypoints">
            {names.map((n, i) => (
              <li key={n} className="flex items-center gap-1">
                <button type="button" onClick={() => setSelected(n)} aria-pressed={n === selected} className={`flex flex-1 items-center gap-2 min-h-8 rounded px-2 py-1 text-left text-sm ${n === selected ? 'bg-raised ring-1 ring-side-a' : 'hover:bg-panel'}`}>
                  <span className={`num w-5 text-center text-xs ${points[n] ? 'text-good' : 'text-muted'}`}>{i + 1}</span>
                  <span className={points[n] ? '' : 'text-muted'}>{pretty(n)}</span>
                </button>
                {points[n] && <button type="button" onClick={() => clear(n)} className="min-h-8 rounded px-2 py-1 text-xs text-muted hover:bg-bad/15 hover:text-bad" aria-label={`Remove ${pretty(n)}`}>Remove</button>}
              </li>
            ))}
          </ol>
          <p className="text-xs text-muted">Select a keypoint, then click its position on the frame. Antenna tops are optional when they are out of view.</p>
          <div className="mt-auto flex flex-col gap-2 lg:sticky lg:bottom-0 lg:bg-panel lg:pt-2">
            <label className="flex flex-col gap-1 text-xs text-muted">
              Profile name
              <input value={name} onChange={(e) => setName(e.target.value.replace(/[^A-Za-z0-9_-]/g, ''))} maxLength={64} className="text-sm" />
            </label>
            {overwrites && <p className="text-xs text-warn">This replaces config/{name}.json.</p>}
            {saveError && <p className="text-xs text-bad">{saveError}</p>}
            <button type="button" disabled={saving || !name || fit.rms == null} onClick={() => void save()} className="rounded bg-side-a px-3 py-2 font-semibold text-canvas hover:brightness-110 disabled:opacity-45">
              {saving ? 'Saving…' : 'Save court profile'}
            </button>
          </div>
        </div>
      </div>
    </Shell>
  )
}

function Shell({ children, onClose, dialog }: { children: React.ReactNode; onClose: () => void; dialog: React.RefObject<HTMLDivElement | null> }) {
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose() }}>
      <div ref={dialog} tabIndex={-1} role="dialog" aria-modal="true" aria-label="Calibrate court" className="flex max-h-[calc(100dvh-2rem)] w-full max-w-[1280px] flex-col rounded-lg border border-rule bg-panel shadow-2xl outline-none">
        <div className="flex shrink-0 items-center border-b border-rule px-4 py-2">
          <h2 className="text-base font-semibold">Calibrate court</h2>
          <button type="button" onClick={onClose} className="ml-auto rounded px-3 py-1.5 text-muted hover:bg-raised hover:text-ink">Close</button>
        </div>
        {children}
      </div>
    </div>
  )
}
