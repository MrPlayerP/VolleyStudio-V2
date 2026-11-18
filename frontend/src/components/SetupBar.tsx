import { useRef, useState } from 'react'
import { uploadVideo } from '../api/client'
import type { AnalyzeRequest, ConfigsResponse, JobStatus, JobSummary, RuleSetName, VideoInfo } from '../api/types'
import type { Progress } from '../hooks/useWorkspace'
import { STAGE_LABELS, defaultVideoPath } from '../lib/geometry'
import { parseRoster } from '../lib/roster'
import { DEFAULT_SETUP, setupValid } from '../lib/matchSetup'
import type { MatchSetupValues } from '../lib/matchSetup'
import { MatchSetupPopover } from './MatchSetupPopover'

interface Props {
  configs: ConfigsResponse | null
  jobs: JobSummary[]
  status: JobStatus | null
  progress: Progress | null
  contactsFound: number
  activeJobId: string | null
  selectedConfig: string
  onSelectedConfig: (path: string) => void
  onAnalyze: (req: AnalyzeRequest) => void
  onOpenJob: (id: string) => void
  onCalibrate: (videoPath: string, configPath: string, rule: RuleSetName) => void
  onRefreshConfigs: () => Promise<void>
  onError: (message: string | null) => void
}

export function SetupBar({
  configs, jobs, status, progress, contactsFound, activeJobId, selectedConfig, onSelectedConfig, onAnalyze, onOpenJob, onCalibrate, onRefreshConfigs, onError,
}: Props) {
  // Choices are derived from props unless the user picked something (no setState-in-effect).
  const [videoChoice, setVideoChoice] = useState<string | null>(null)
  const [ruleChoice, setRuleChoice] = useState<{ config: string; rule: RuleSetName } | null>(null)
  const [setup, setSetup] = useState<MatchSetupValues>(DEFAULT_SETUP)
  const [reuse, setReuse] = useState(true)
  const [dragging, setDragging] = useState(false)
  const [uploadPct, setUploadPct] = useState<number | null>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)

  const handleUpload = async (file: File | undefined) => {
    if (!file || uploadPct !== null) return
    onError(null)
    setUploadPct(0)
    try {
      const info: VideoInfo = await uploadVideo(file, (p) => setUploadPct(p))
      await onRefreshConfigs()
      setVideoChoice(info.path)
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e))
    } finally {
      setUploadPct(null)
      if (fileInputRef.current) fileInputRef.current.value = ''
    }
  }

  const video = videoChoice ?? defaultVideoPath(configs)
  const profileRule = configs?.court_configs.find((c) => c.path === selectedConfig)?.rule_profile
  const rule: RuleSetName = ruleChoice?.config === selectedConfig ? ruleChoice.rule : (profileRule ?? 'NCAA_WOMEN')

  const busy = status === 'queued' || status === 'running'
  const ready = !!video && !!selectedConfig && setupValid(setup) && !busy && uploadPct === null
  const analyze = () => {
    const jerseyNum = Number(setup.jersey)
    onAnalyze({
      video_path: video,
      court_config_path: selectedConfig,
      rule_profile: rule,
      reuse_perception_cache: reuse,
      metadata: {
        home_team: setup.home.trim() || 'Home',
        away_team: setup.away.trim() || 'Away',
        starting_server_jersey: setup.jersey === '' ? null : jerseyNum,
        home_roster: parseRoster(setup.homeRoster).roster,
        away_roster: parseRoster(setup.awayRoster).roster,
        switch_sides_mode: setup.switchMode,
        starting_set_number: setup.setNumber,
      },
    })
  }
  const pct = progress?.total_frames ? Math.min(100, (progress.frame_idx / progress.total_frames) * 100) : null
  const done = jobs.filter((j) => j.status === 'completed')

  return (
    <header className="relative border-b border-rule bg-panel">
      <div className="flex flex-wrap items-end gap-x-4 gap-y-2 px-4 py-3">
        <div className="mr-2 self-center">
          <div className="text-[26px] leading-none font-extrabold" style={{ fontStretch: '70%' }}>VolleyStudio</div>
        </div>
        <Field label="Video">
          <div className="flex items-center gap-1.5">
            <select value={video} onChange={(e) => setVideoChoice(e.target.value)} className="w-44">
              {configs?.videos.map((v) => <option key={v.path} value={v.path}>{v.name}</option>)}
              {configs?.videos.length === 0 && <option value="">No videos in data/</option>}
            </select>
            <input
              ref={fileInputRef}
              type="file"
              accept=".mp4,.mov,.avi,video/*"
              className="hidden"
              onChange={(e) => void handleUpload(e.target.files?.[0])}
            />
            <button
              type="button"
              disabled={uploadPct !== null}
              title="Drop a .mp4, .mov, or .avi clip here or click to browse"
              onClick={() => fileInputRef.current?.click()}
              onDragOver={(e) => { e.preventDefault(); setDragging(true) }}
              onDragLeave={() => setDragging(false)}
              onDrop={(e) => {
                e.preventDefault()
                setDragging(false)
                void handleUpload(e.dataTransfer.files?.[0])
              }}
              className={`rounded border border-dashed px-2.5 py-1 text-xs transition-colors ${
                dragging
                  ? 'border-side-a bg-side-a/15 text-ink'
                  : 'border-rule text-muted hover:border-ink/40 hover:bg-raised hover:text-ink'
              }`}
            >
              {uploadPct !== null ? `Uploading ${uploadPct}%` : dragging ? 'Drop video' : 'Drop / Upload'}
            </button>
          </div>
        </Field>
        <Field label="Court profile">
          <div className="flex gap-1">
            <select value={selectedConfig} onChange={(e) => onSelectedConfig(e.target.value)} className="w-44">
              {configs?.court_configs.map((c) => <option key={c.path} value={c.path}>{c.view_name ?? c.path}</option>)}
            </select>
            <button type="button" disabled={!video} className="rounded border border-rule px-2 hover:bg-raised" onClick={() => onCalibrate(video, selectedConfig, rule)}>
              Calibrate court
            </button>
          </div>
        </Field>
        <Field label="Rules">
          <select value={rule} onChange={(e) => setRuleChoice({ config: selectedConfig, rule: e.target.value as RuleSetName })}>
            {configs?.rule_profiles.map((r) => <option key={r} value={r}>{r.replace('_', ' ')}</option>)}
          </select>
        </Field>
        <MatchSetupPopover value={setup} onChange={setSetup} />
        <label className="flex items-center gap-1.5 pb-1 text-xs text-muted" title="Skip player and ball tracking when this video was already analyzed">
          <input type="checkbox" checked={reuse} onChange={(e) => setReuse(e.target.checked)} className="accent-side-a" />
          Reuse saved tracking
        </label>
        <button
          type="button"
          disabled={!ready}
          onClick={analyze}
          className="rounded bg-side-a px-4 py-1.5 font-semibold text-canvas hover:brightness-110"
        >
          {busy ? 'Analyzing…' : 'Analyze match'}
        </button>
        {done.length > 0 && (
          <Field label="Earlier analyses">
            <select value={activeJobId ?? ''} onChange={(e) => e.target.value && onOpenJob(e.target.value)} className="w-52">
              <option value="">Open a saved analysis</option>
              {done.map((j) => (
                <option key={j.job_id} value={j.job_id}>
                  {j.video_path.split('/').pop()}, {j.n_events} contacts, {new Date(j.created_at * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                </option>
              ))}
            </select>
          </Field>
        )}
      </div>
      {busy && (
        <div className="px-4 pb-3" role="status" aria-live="polite">
          <div className="mb-1 flex items-baseline gap-3 text-xs text-muted">
            <span className="text-sm text-ink">{progress ? STAGE_LABELS[progress.stage] ?? progress.stage : 'Waiting to start'}</span>
            {progress?.total_frames != null && <span className="num">frame {progress.frame_idx} of {progress.total_frames}</span>}
            <span className="ml-auto">{contactsFound} {contactsFound === 1 ? 'contact' : 'contacts'} found</span>
          </div>
          <div className="h-1.5 overflow-hidden rounded bg-canvas">
            <div className={`h-full rounded bg-side-a transition-[width] duration-200 ${pct === null ? 'w-1/4 animate-pulse' : ''}`} style={pct === null ? undefined : { width: `${pct}%` }} />
          </div>
        </div>
      )}
    </header>
  )
}

function Field({ label, hint, children }: { label: string; hint?: string; children: React.ReactNode }) {
  return (
    <label className="flex flex-col gap-1 text-xs text-muted" title={hint}>
      {label}
      {children}
    </label>
  )
}
