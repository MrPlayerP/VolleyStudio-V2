"""Re-run the pipeline for an existing job dir (uses the perception cache) and persist job.json."""
from __future__ import annotations

import sys
from pathlib import Path

from backend.api.jobs import JobManager, default_runner
from backend.api.settings import ApiSettings
from backend.pipeline.types import PipelineCallbacks, RunContext


def main(job_id: str) -> None:
    mgr = JobManager(ApiSettings())
    job = mgr.get(job_id)
    req = job.request
    ctx = RunContext(
        request=req,
        video=Path(req.video_path),
        court_config=Path(req.court_config_path),
        job_dir=job.job_dir,
        cache_dir=mgr.settings.cache_dir,
    )
    result = default_runner(ctx, PipelineCallbacks())
    mgr._adopt_result(job, result)
    print("rallies", len(result.rallies), "dvw", result.dvw_path, "hud", result.hud_path)


if __name__ == "__main__":
    main(sys.argv[1])
