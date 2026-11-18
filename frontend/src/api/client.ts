import type {
  AnalyzeRequest,
  CalibrationPreview,
  CalibrationSaveResponse,
  ConfigsResponse,
  EventCreate,
  EventMutationResponse,
  EventPatch,
  JobMessage,
  JobSummary,
  JobTelemetry,
  KeypointMap,
  PlayerFrame,
  RuleSetName,
  VideoInfo,
} from './types'

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: init?.body ? { 'Content-Type': 'application/json', ...init.headers } : init?.headers,
  })
  if (!res.ok) {
    let detail = res.statusText
    try {
      const body = await res.json()
      detail =
        typeof body.detail === 'string'
          ? body.detail
          : Array.isArray(body.detail)
            ? body.detail.map((d: { loc?: unknown[]; msg: string }) => `${d.loc?.slice(1).join('.')}: ${d.msg}`).join('; ')
            : detail
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(res.status, detail)
  }
  return res.json() as Promise<T>
}

const json = (method: string, body: unknown): RequestInit => ({ method, body: JSON.stringify(body) })

export const api = {
  configs: () => request<ConfigsResponse>('/api/configs'),
  jobs: () => request<JobSummary[]>('/api/jobs'),
  analyze: (body: AnalyzeRequest) =>
    request<{ job_id: string; status: string }>('/api/analyze', json('POST', body)),
  telemetry: (jobId: string) => request<JobTelemetry>(`/api/jobs/${jobId}/telemetry`),
  players: (jobId: string) =>
    request<{ frames: PlayerFrame[] }>(`/api/jobs/${jobId}/players`).then((r) => r.frames),
  patchEvent: (jobId: string, eventId: string, patch: EventPatch) =>
    request<EventMutationResponse>(`/api/jobs/${jobId}/events/${eventId}`, json('PATCH', patch)),
  createEvent: (jobId: string, body: EventCreate) =>
    request<EventMutationResponse>(`/api/jobs/${jobId}/events`, json('POST', body)),
  deleteEvent: (jobId: string, eventId: string) =>
    request<EventMutationResponse>(`/api/jobs/${jobId}/events/${eventId}`, { method: 'DELETE' }),
  calibratePreview: (body: {
    video_path: string
    court_config_path?: string | null
    pixel_keypoints?: KeypointMap
    rule_profile?: RuleSetName
  }) => request<CalibrationPreview>('/api/calibrate/preview', json('POST', body)),
  calibrateSave: (body: {
    video_path: string
    config_name: string
    pixel_keypoints: KeypointMap
    rule_profile: RuleSetName
  }) => request<CalibrationSaveResponse>('/api/calibrate/save', json('POST', body)),
  videoUrl: (jobId: string, kind: 'source' | 'hud') => `/api/jobs/${jobId}/video?kind=${kind}`,
  dvwUrl: (jobId: string) => `/api/jobs/${jobId}/export/dvw`,
  uploadVideo,
}

export function uploadVideo(file: File, onProgress?: (pct: number) => void): Promise<VideoInfo> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', '/api/videos/upload')
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable && e.total > 0) {
        onProgress?.(Math.min(100, Math.round((e.loaded / e.total) * 100)))
      }
    }
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          resolve(JSON.parse(xhr.responseText) as VideoInfo)
        } catch {
          reject(new ApiError(xhr.status, 'Invalid server response'))
        }
        return
      }
      let detail = xhr.statusText || 'Upload failed'
      try {
        const body = JSON.parse(xhr.responseText)
        if (typeof body.detail === 'string') detail = body.detail
      } catch {
        /* non-JSON error body */
      }
      reject(new ApiError(xhr.status, detail))
    }
    xhr.onerror = () => reject(new ApiError(0, 'Network error while uploading video'))
    xhr.onabort = () => reject(new ApiError(0, 'Upload aborted'))
    const form = new FormData()
    form.append('file', file)
    xhr.send(form)
  })
}

/** Stream a job's progress/events; returns a function that closes the socket. */
export function watchJob(
  jobId: string,
  onMessage: (msg: JobMessage) => void,
  onClose: () => void,
): () => void {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws'
  const ws = new WebSocket(`${proto}://${location.host}/api/ws/jobs/${jobId}`)
  ws.onmessage = (e) => onMessage(JSON.parse(e.data) as JobMessage)
  ws.onclose = onClose
  return () => {
    ws.onclose = null
    ws.close()
  }
}
