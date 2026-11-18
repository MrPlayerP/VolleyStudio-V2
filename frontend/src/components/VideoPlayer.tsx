import { useEffect, useImperativeHandle, useRef, useState } from 'react'
import type { Ref } from 'react'
import { api } from '../api/client'
import { fmtTime } from '../lib/geometry'

export interface PlayerHandle {
  seek: (t: number) => void
  currentTime: () => number
}

interface Props {
  jobId: string
  fps: number
  hasHud: boolean
  duration: number
  onFrame: (frame: number, time: number) => void
  onPlayingChange: (playing: boolean) => void
  ref?: Ref<PlayerHandle>
}

const RATES = [0.25, 0.5, 1, 2]

export function VideoPlayer({ jobId, fps, hasHud, duration, onFrame, onPlayingChange, ref }: Props) {
  const video = useRef<HTMLVideoElement>(null)
  const resume = useRef<{ t: number; playing: boolean } | null>(null)
  const [kind, setKind] = useState<'source' | 'hud'>('source')
  const [rate, setRate] = useState(1)
  const [now, setNow] = useState(0)

  useImperativeHandle(ref, () => ({
    seek: (t) => {
      const v = video.current
      if (!v) return
      v.currentTime = Math.min(Math.max(t, 0), duration || t)
    },
    currentTime: () => video.current?.currentTime ?? 0,
  }))

  // Report the current frame to the workspace whenever it changes (playing or scrubbing).
  useEffect(() => {
    let raf = 0
    let last = -1
    const tick = () => {
      const v = video.current
      if (v) {
        const frame = Math.round(v.currentTime * fps)
        if (frame !== last) {
          last = frame
          setNow(v.currentTime)
          onFrame(frame, v.currentTime)
        }
      }
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [fps, onFrame])

  useEffect(() => {
    if (video.current) video.current.playbackRate = rate
  }, [rate, kind])

  const switchTo = (next: 'source' | 'hud') => {
    const v = video.current
    if (v && next !== kind) resume.current = { t: v.currentTime, playing: !v.paused }
    setKind(next)
  }

  const onLoaded = () => {
    const v = video.current
    if (!v) return
    v.playbackRate = rate
    if (resume.current) {
      v.currentTime = resume.current.t
      if (resume.current.playing) void v.play()
      resume.current = null
    }
  }

  const step = (frames: number) => {
    const v = video.current
    if (!v) return
    v.pause()
    v.currentTime = Math.max(0, v.currentTime + frames / fps)
  }

  return (
    <div className="flex min-h-0 flex-col gap-2">
      <div className="relative min-h-0 flex-1 overflow-hidden max-lg:flex-none rounded-md bg-black">
        <video
          ref={video}
          key={kind}
          src={api.videoUrl(jobId, kind)}
          className="mx-auto block max-h-full w-full object-contain"
          controls
          preload="metadata"
          onLoadedMetadata={onLoaded}
          onPlay={() => onPlayingChange(true)}
          onPause={() => onPlayingChange(false)}
        />
      </div>
      <div className="flex flex-wrap items-center gap-3 text-xs text-muted">
        <div role="group" aria-label="Video source" className="flex overflow-hidden rounded border border-rule">
          {(['source', 'hud'] as const).map((k) => (
            <button
              key={k}
              type="button"
              disabled={k === 'hud' && !hasHud}
              aria-pressed={kind === k}
              onClick={() => switchTo(k)}
              className={`px-3 py-1 ${kind === k ? 'bg-raised text-ink' : 'hover:bg-panel'}`}
            >
              {k === 'source' ? 'Source' : 'HUD overlay'}
            </button>
          ))}
        </div>
        <div className="flex items-center gap-1">
          <button type="button" className="rounded border border-rule px-2 py-1 hover:bg-panel" onClick={() => step(-1)} aria-label="Back one frame">
            Frame −1
          </button>
          <button type="button" className="rounded border border-rule px-2 py-1 hover:bg-panel" onClick={() => step(1)} aria-label="Forward one frame">
            Frame +1
          </button>
        </div>
        <label className="flex items-center gap-1">
          Speed
          <select value={rate} onChange={(e) => setRate(Number(e.target.value))}>
            {RATES.map((r) => (
              <option key={r} value={r}>{r}×</option>
            ))}
          </select>
        </label>
        <span className="num ml-auto whitespace-nowrap text-sm text-ink">
          {fmtTime(now)} <span className="text-muted">/ {fmtTime(duration)}</span>
          <span className="ml-3 text-muted">frame {Math.round(now * fps)}</span>
        </span>
      </div>
    </div>
  )
}
