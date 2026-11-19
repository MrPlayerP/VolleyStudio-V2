import argparse
import sys
from pathlib import Path

from backend.api.jobs import JobManager, default_runner
from backend.api.settings import ApiSettings
from backend.pipeline.types import PipelineCallbacks, RunContext


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("job_id")
    ap.add_argument("--ball-model", choices=["fast", "v4c"], default=None)
    ap.add_argument("--person-model", choices=["small", "large"], default=None)
    ap.add_argument("--contact-engine", choices=["legacy", "unified"], default=None)
    args = ap.parse_args(argv)

    mgr = JobManager(ApiSettings())
    job = mgr.get(args.job_id)
    updates = {
        k: v
        for k, v in (
            ("ball_model", args.ball_model),
            ("person_model", args.person_model),
            ("contact_engine", args.contact_engine),
        )
        if v is not None
    }
    req = job.request.model_copy(update=updates) if updates else job.request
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
    main(sys.argv[1:])
