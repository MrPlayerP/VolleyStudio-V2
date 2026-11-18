import { useCallback, useEffect, useRef, useState } from 'react'
import { api, watchJob } from '../api/client'
import type {
  AnalyzeRequest,
  ConfigsResponse,
  DvwValidation,
  EventCreate,
  EventPatch,
  JobStatus,
  JobSummary,
  JobTelemetry,
  PlayerFrame,
  SkillEvent,
} from '../api/types'

export interface Progress {
  stage: string
  frame_idx: number
  total_frames: number | null
}

const message = (e: unknown) => (e instanceof Error ? e.message : String(e))

export function useWorkspace() {
  const [configs, setConfigs] = useState<ConfigsResponse | null>(null)
  const [jobs, setJobs] = useState<JobSummary[]>([])
  const [jobId, setJobId] = useState<string | null>(null)
  const [status, setStatus] = useState<JobStatus | null>(null)
  const [progress, setProgress] = useState<Progress | null>(null)
  const [liveEvents, setLiveEvents] = useState<SkillEvent[]>([])
  const [telemetry, setTelemetry] = useState<JobTelemetry | null>(null)
  const [players, setPlayers] = useState<PlayerFrame[]>([])
  const [error, setError] = useState<string | null>(null)
  const stopWatching = useRef<(() => void) | null>(null)

  const refreshConfigs = useCallback(async () => {
    try {
      setConfigs(await api.configs())
    } catch (e) {
      setError(`Could not reach the API: ${message(e)}`)
    }
  }, [])
  const refreshJobs = useCallback(async () => {
    try {
      setJobs(await api.jobs())
    } catch {
      /* the configs call already reports an unreachable API */
    }
  }, [])

  // Initial load: state is only set from the async callbacks, never synchronously in the effect.
  useEffect(() => {
    let alive = true
    api.configs().then(
      (c) => { if (alive) setConfigs(c) },
      (e: unknown) => { if (alive) setError(`Could not reach the API: ${message(e)}`) },
    )
    api.jobs().then(
      (j) => { if (alive) setJobs(j) },
      () => { /* the configs call already reports an unreachable API */ },
    )
    return () => {
      alive = false
      stopWatching.current?.()
    }
  }, [])

  const loadResults = useCallback(
    async (id: string) => {
      try {
        const [t, p] = await Promise.all([api.telemetry(id), api.players(id)])
        setTelemetry(t)
        setPlayers(p)
      } catch (e) {
        setError(`Could not load results: ${message(e)}`)
      }
      void refreshJobs()
    },
    [refreshJobs],
  )

  const follow = useCallback(
    (id: string) => {
      stopWatching.current?.()
      setJobId(id)
      setStatus('queued')
      setProgress(null)
      setLiveEvents([])
      setTelemetry(null)
      setPlayers([])
      setError(null)
      stopWatching.current = watchJob(
        id,
        (msg) => {
          if (msg.type === 'progress') setProgress(msg)
          else if (msg.type === 'event') setLiveEvents((evs) => [...evs, msg.event])
          else {
            setStatus(msg.status)
            if (msg.status === 'completed') void loadResults(id)
            if (msg.status === 'failed') {
              setError(msg.error ?? 'The analysis failed.')
              void refreshJobs()
            }
          }
        },
        () => {},
      )
    },
    [loadResults, refreshJobs],
  )

  const analyze = useCallback(
    async (req: AnalyzeRequest) => {
      try {
        const { job_id } = await api.analyze(req)
        follow(job_id)
        void refreshJobs()
      } catch (e) {
        setError(message(e))
      }
    },
    [follow, refreshJobs],
  )

  // ---- HITL edits: the server regenerates the .dvw and returns its validation.
  const applyDvw = (dvw: DvwValidation) =>
    setTelemetry((t) => (t ? { ...t, dvw } : t))

  const replaceEvent = (ev: SkillEvent) =>
    setTelemetry((t) =>
      t
        ? {
            ...t,
            rallies: t.rallies.map((r) => ({
              ...r,
              events: r.events.map((e) => (e.event_id === ev.event_id ? ev : e)),
            })),
          }
        : t,
    )

  const patchEvent = useCallback(
    async (eventId: string, patch: EventPatch): Promise<boolean> => {
      if (!jobId) return false
      try {
        const res = await api.patchEvent(jobId, eventId, patch)
        if (res.event) replaceEvent(res.event)
        applyDvw(res.dvw)
        return true
      } catch (e) {
        setError(`Could not save ${eventId}: ${message(e)}`)
        return false
      }
    },
    [jobId],
  )

  const createEvent = useCallback(
    async (body: EventCreate): Promise<SkillEvent | null> => {
      if (!jobId) return null
      try {
        const res = await api.createEvent(jobId, body)
        await loadResults(jobId)
        return res.event
      } catch (e) {
        setError(`Could not add the contact: ${message(e)}`)
        return null
      }
    },
    [jobId, loadResults],
  )

  const deleteEvent = useCallback(
    async (eventId: string): Promise<boolean> => {
      if (!jobId) return false
      try {
        await api.deleteEvent(jobId, eventId)
        await loadResults(jobId)
        return true
      } catch (e) {
        setError(`Could not delete ${eventId}: ${message(e)}`)
        return false
      }
    },
    [jobId, loadResults],
  )

  return {
    configs, jobs, jobId, status, progress, liveEvents, telemetry, players, error,
    setError, refreshConfigs, analyze, follow, patchEvent, createEvent, deleteEvent,
  }
}
