import { api } from '../api/client'
import type { DvwValidation, RallyTelemetry } from '../api/types'

export function ExportPanel({ jobId, dvw, rallies }: { jobId: string; dvw: DvwValidation | null; rallies: RallyTelemetry[] }) {
  const ok = dvw !== null && dvw.issues.length === 0 && dvw.n_plays > 0
  const total = rallies.reduce((n, r) => n + r.events.length, 0)
  const reviewed = rallies.reduce((n, r) => n + r.events.filter((e) => e.verified).length, 0)
  return (
    <section className="rounded-md border border-rule bg-panel p-3" aria-label="Export">
      <h2 className="mb-2 text-base font-semibold">DataVolley export</h2>
      <div className="flex items-start gap-2">
        <span aria-hidden className={`mt-1.5 h-2.5 w-2.5 shrink-0 rounded-full ${ok ? 'bg-good' : 'bg-bad'}`} />
        <div className="text-sm" role="status">
          {dvw === null ? (
            <span className="text-muted">No .dvw has been generated yet.</span>
          ) : ok ? (
            <>The .dvw passes validation: <span className="num">{dvw.n_skill_plays}</span> contacts in <span className="num">{dvw.n_plays}</span> plays.</>
          ) : dvw.n_plays === 0 ? (
            <>The .dvw has no plays. Add at least one contact before exporting.</>
          ) : (
            <>The .dvw has <span className="num">{dvw.issues.length}</span> validation {dvw.issues.length === 1 ? 'issue' : 'issues'}.</>
          )}
          <div className="mt-0.5 text-xs text-muted">{reviewed} of {total} contacts reviewed by a coach.</div>
        </div>
      </div>
      {dvw && dvw.issues.length > 0 && (
        <ul className="mt-2 max-h-24 list-disc overflow-auto pl-5 text-xs text-bad">
          {dvw.issues.map((i) => <li key={i}>{i}</li>)}
        </ul>
      )}
      <a
        href={api.dvwUrl(jobId)}
        download
        aria-disabled={dvw === null}
        className={`mt-3 block rounded px-3 py-2 text-center text-sm font-semibold ${dvw === null ? 'pointer-events-none bg-raised text-muted' : 'bg-side-b text-canvas hover:brightness-110'}`}
      >
        Download .dvw
      </a>
    </section>
  )
}
