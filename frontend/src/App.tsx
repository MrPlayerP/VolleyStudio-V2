import { useCallback, useMemo, useRef, useState } from 'react'
import { CalibrationEditor } from './components/CalibrationEditor'
import { CourtMinimap, ElevationInset } from './components/CourtMinimap'
import { EventTimeline } from './components/EventTimeline'
import { ExportPanel } from './components/ExportPanel'
import { PlayByPlay } from './components/PlayByPlay'
import { RallySelector } from './components/RallySelector'
import type { RallyFilter } from './components/RallySelector'
import { Scoreboard } from './components/Scoreboard'
import { SetupBar } from './components/SetupBar'
import { VideoPlayer } from './components/VideoPlayer'
import type { PlayerHandle } from './components/VideoPlayer'
import type { RallyTelemetry, RuleSetName, SkillEvent } from './api/types'
import { useWorkspace } from './hooks/useWorkspace'
import { EVAL_NAMES, SKILL_NAMES, defaultConfigPath, fmtTime, nearestFrame, rallyOfFrame, rosterName, segmentForEvent, sideColor, sideTeams } from './lib/geometry'

interface CalibrationTarget {
  video: string
  config: string
  rule: RuleSetName
}

export default function App() {
  const ws = useWorkspace()
  const { telemetry, players } = ws
  const player = useRef<PlayerHandle>(null)
  const [clock, setClock] = useState({ frame: 0, time: 0 })
  const [pinned, setPinned] = useState<string | null>(null)
  const [configChoice, setConfigChoice] = useState('')
  const [rallyChoice, setRallyChoice] = useState<RallyFilter>('all')
  const selectedConfig = configChoice || defaultConfigPath(ws.configs)
  const [calibrating, setCalibrating] = useState<CalibrationTarget | null>(null)

  const onFrame = useCallback((frame: number, time: number) => setClock({ frame, time }), [])
  const onPlayingChange = useCallback((playing: boolean) => { if (playing) setPinned(null) }, [])
  const currentTime = useCallback(() => player.current?.currentTime() ?? 0, [])
  const seek = useCallback((t: number) => player.current?.seek(t), [])
  const allRallies = useMemo(() => telemetry?.rallies ?? [], [telemetry])
  // A stale choice (e.g. after opening another analysis) falls back to "All".
  const filter: RallyFilter = rallyChoice !== 'all' && allRallies.some((r) => r.rally_id === rallyChoice) ? rallyChoice : 'all'
  const shownRallies = useMemo(
    () => (filter === 'all' ? allRallies : allRallies.filter((r) => r.rally_id === filter)),
    [allRallies, filter],
  )

  const select = useCallback((eventId: string, t: number) => {
    setPinned(eventId)
    // Picking a contact outside the filtered rally (e.g. from the timeline) widens the view.
    setRallyChoice((f) => (f === 'all' || allRallies.find((r) => r.rally_id === f)?.events.some((e) => e.event_id === eventId) ? f : 'all'))
    player.current?.seek(t)
  }, [allRallies])

  const chooseRally = useCallback((value: RallyFilter) => {
    setRallyChoice(value)
    if (value === 'all') return setPinned(null)
    const first = allRallies.find((r) => r.rally_id === value)?.events[0]
    if (first) {
      setPinned(first.event_id)
      player.current?.seek(first.timestamp_s)
    }
  }, [allRallies])

  const meta = telemetry?.metadata
  const events = useMemo(() => allRallies.flatMap((r) => r.events), [allRallies])
  const shownEvents = useMemo(() => shownRallies.flatMap((r) => r.events), [shownRallies])
  const teamsOf = useCallback(
    (r: RallyTelemetry | null) => sideTeams(r, meta ?? { home_team: 'Home', away_team: 'Away' }),
    [meta],
  )
  const nameOf = useCallback(
    (r: RallyTelemetry, ev: SkillEvent) => (meta ? rosterName(meta, r, ev) : null),
    [meta],
  )

  // The contact under the playhead (or the one the coach picked), within the shown rallies.
  const activeId = useMemo(() => {
    let id: string | null = null
    for (const e of shownEvents) if (e.timestamp_s <= clock.time + 0.017) id = e.event_id
    return id
  }, [shownEvents, clock.time])
  const focusedId = pinned ?? activeId
  const focused = events.find((e) => e.event_id === focusedId) ?? null
  const rally = focused
    ? allRallies.find((r) => r.events.some((e) => e.event_id === focused.event_id)) ?? null
    : filter !== 'all' ? shownRallies[0] ?? null
    : telemetry ? rallyOfFrame(allRallies, clock.frame) : null
  const teams = teamsOf(rally)
  const focusSeg = focused && telemetry ? segmentForEvent(focused, telemetry.segments) : null
  const playersNow = nearestFrame(players, clock.frame)
  const fps = telemetry?.video.fps ?? 30
  const duration = telemetry ? telemetry.video.n_frames / fps : 0

  return (
    <div className="flex h-full flex-col">
      <SetupBar
        configs={ws.configs}
        jobs={ws.jobs}
        status={ws.status}
        progress={ws.progress}
        contactsFound={ws.liveEvents.length}
        activeJobId={ws.jobId}
        selectedConfig={selectedConfig}
        onSelectedConfig={setConfigChoice}
        onAnalyze={(req) => { setPinned(null); setRallyChoice('all'); void ws.analyze(req) }}
        onOpenJob={(id) => { setPinned(null); setRallyChoice('all'); ws.follow(id) }}
        onCalibrate={(video, config, rule) => setCalibrating({ video, config, rule })}
        onRefreshConfigs={ws.refreshConfigs}
        onError={ws.setError}
      />
      {ws.error && (
        <div role="alert" className="flex items-start gap-3 border-b border-bad/40 bg-bad/15 px-4 py-2 text-sm">
          <span className="flex-1">{ws.error}</span>
          <button type="button" className="text-muted hover:text-ink" onClick={() => ws.setError(null)}>Dismiss</button>
        </div>
      )}

      {telemetry && ws.jobId ? (
        <main className="grid gap-3 max-lg:flex-none lg:min-h-0 lg:flex-1 p-3 lg:grid-cols-[minmax(0,1fr)_360px] lg:grid-rows-1 lg:overflow-hidden xl:grid-cols-[minmax(0,1fr)_400px]">
          <div className="flex min-h-0 min-w-0 flex-col gap-3">
            <div className="flex min-h-0 flex-col max-lg:flex-none lg:flex-[5]">
              <VideoPlayer
                ref={player}
                jobId={ws.jobId}
                fps={fps}
                hasHud={telemetry.video.has_hud}
                duration={duration}
                onFrame={onFrame}
                onPlayingChange={onPlayingChange}
              />
            </div>
            <div className="flex items-center gap-3">
              <RallySelector rallies={allRallies} value={filter} current={rally?.rally_id ?? null} onChange={chooseRally} />
              <div className="min-w-0 flex-1">
                <EventTimeline rallies={telemetry.rallies} duration={duration} time={clock.time} focusedId={focusedId} onSeek={(t) => { setPinned(null); seek(t) }} onSelect={select} />
              </div>
            </div>
            <div className="flex min-h-[420px] flex-col lg:min-h-[200px] lg:flex-[4]">
              <PlayByPlay
                rallies={shownRallies}
                teams={teams}
                teamsOf={teamsOf}
                nameOf={nameOf}
                focusedId={focusedId}
                followPlayhead={pinned === null}
                currentTime={currentTime}
                fps={fps}
                onSelect={select}
                onPatch={ws.patchEvent}
                onCreate={ws.createEvent}
                onDelete={ws.deleteEvent}
              />
            </div>
          </div>

          <aside className="grid min-h-0 gap-3 md:grid-cols-[minmax(0,1fr)_minmax(0,1fr)] lg:flex lg:flex-col lg:overflow-auto">
            <div className="flex min-w-0 flex-col gap-3 md:col-start-1 md:row-start-1">
            <Scoreboard rally={rally} teams={teams} />
            <ExportPanel jobId={ws.jobId} dvw={telemetry.dvw} rallies={telemetry.rallies} />
            </div>
            <section className="min-w-0 rounded-md border border-rule bg-panel p-3 md:col-start-2 md:row-start-1 lg:order-none" aria-label="Court">
              <h2 className="mb-2 text-base font-semibold">Court</h2>
              <CourtMinimap
                fps={fps}
                rule={telemetry.rule_profile}
                teams={teams}
                players={playersNow}
                segments={rally?.segments ?? []}
                focusSeg={focusSeg}
                events={rally?.events ?? []}
                focusedId={focusedId}
                onSelect={select}
              />
              <div className="mt-2">
                <ElevationInset seg={focusSeg} fps={fps} rule={telemetry.rule_profile} />
              </div>
              {focused ? (
                <p className="mt-2 text-sm" aria-live="polite">
                  <span className="num text-base" style={{ color: sideColor(focused.court_side) }}>{focused.event_id}</span>{' '}
                  {SKILL_NAMES[focused.skill]}, {EVAL_NAMES[focused.evaluation]}
                  {focused.jersey_number != null && <> by #{focused.jersey_number}</>}
                  {' '}at {fmtTime(focused.timestamp_s)}
                  {focusSeg?.landing && <span className={focusSeg.landing.is_in ? 'text-good' : 'text-bad'}>, lands {focusSeg.landing.is_in ? 'in' : 'out'}</span>}
                  {focusSeg?.net_crossing && !focusSeg.net_crossing.clears_net && <span className="text-bad">, crosses below the net height</span>}
                  {focusSeg?.net_crossing && !focusSeg.net_crossing.between_antennas && <span className="text-bad">, crosses outside the antennas</span>}
                </p>
              ) : (
                <p className="mt-2 text-sm text-muted">Play the video or pick a contact to see its flight.</p>
              )}
              <ul className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted" aria-label="Legend">
                <li><span className="mr-1 inline-block h-2.5 w-2.5 rounded-full bg-good" />Lands in</li>
                <li><span className="mr-1 inline-block h-2.5 w-2.5 rounded-full bg-bad" />Lands out</li>
                <li><span className="mr-1 inline-block h-2.5 w-2.5 rotate-45 bg-good" />Net crossing</li>
                <li>Dashed lines are other flights in this rally</li>
              </ul>
            </section>
          </aside>
        </main>
      ) : (
        <EmptyState status={ws.status} liveCount={ws.liveEvents.length} events={ws.liveEvents} />
      )}

      {calibrating && (
        <CalibrationEditor
          videoPath={calibrating.video}
          configPath={calibrating.config}
          rule={calibrating.rule}
          existingPaths={ws.configs?.court_configs.map((c) => c.path) ?? []}
          onClose={() => setCalibrating(null)}
          onSaved={(path) => {
            setCalibrating(null)
            void ws.refreshConfigs().then(() => setConfigChoice(path))
          }}
        />
      )}
    </div>
  )
}

function EmptyState({ status, liveCount, events }: { status: string | null; liveCount: number; events: { event_id: string; skill: string; evaluation: string; court_side: 'side_a' | 'side_b'; timestamp_s: number; jersey_number: number | null }[] }) {
  const running = status === 'queued' || status === 'running'
  return (
    <main className="flex flex-1 items-center justify-center p-8">
      <div className="w-full max-w-xl">
        {running ? (
          <>
            <h2 className="text-xl font-semibold">Analysis is running</h2>
            <p className="mt-1 text-muted">Contacts appear below as soon as the 1.5 second lookahead commits them. The workspace opens when the .dvw is written.</p>
            <ol className="mt-4 divide-y divide-rule rounded-md border border-rule bg-panel" aria-live="polite" aria-label="Committed contacts">
              {events.length === 0 && <li className="px-3 py-3 text-sm text-muted">No contacts committed yet.</li>}
              {events.map((e) => (
                <li key={e.event_id} className="flex items-center gap-3 px-3 py-1.5 text-sm" style={{ boxShadow: `inset 3px 0 0 ${sideColor(e.court_side)}` }}>
                  <span className="num w-24">{e.event_id}</span>
                  <span className="num w-14 text-muted">{fmtTime(e.timestamp_s)}</span>
                  <span>{SKILL_NAMES[e.skill]}{e.evaluation}</span>
                  <span className="ml-auto text-muted">{e.jersey_number != null ? `#${e.jersey_number}` : 'No jersey'}</span>
                </li>
              ))}
            </ol>
            <p className="mt-2 text-xs text-muted">{liveCount} committed so far.</p>
          </>
        ) : (
          <>
            <h2 className="text-xl font-semibold">Pick a clip and analyze it</h2>
            <p className="mt-1 text-muted">Choose a video and its court profile above, then select Analyze match. Use Calibrate court first if the camera has moved since the profile was saved. Earlier analyses stay available from the same bar.</p>
          </>
        )}
      </div>
    </main>
  )
}
