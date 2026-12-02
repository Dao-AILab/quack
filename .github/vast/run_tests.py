"""Run the suite once; replace a lost box, never retry a remote exit code."""

import os
from pathlib import Path
import sys
from time import monotonic

import gpubox
from gpubox.cli import github_output
from gpubox.job import new_job_id

import rent


def test_on_box(run, compile_jobs):
    box = run.box()
    env = {k: os.environ[k] for k in ("REPO_URL", "SHA", "REUSE")}
    env["COMPILE_JOBS"] = str(compile_jobs)
    env["PYTEST_WORKERS"] = str(run.meta["num_gpus"] if os.environ["LEG"] == "rtx5090" else 2)
    script = Path(__file__).with_name("test_remote.sh").read_text()
    job_id = new_job_id()
    try:
        job = box.start(script, env, job_id=job_id, timeout_min=40)
    except gpubox.BoxLost as launch_error:
        # SSH may have lost only the acknowledgment. Never start a second suite
        # on this box, or follow its newest job (it might belong to a prior SHA).
        print(f"Looking for the original job {job_id} after launch lost SSH", flush=True)
        try:
            return box.job(job_id).wait()
        except gpubox.NoSuchJob as missing:
            raise launch_error from missing
    return job.wait()  # gpubox already reconnects while following a started job.


def main():
    deadline = monotonic() + 60 * int(os.environ["VAST_TEST_MINUTES"])
    rent.interrupt_on_sigterm()
    run = gpubox.attach()
    try:
        rc = test_on_box(run, os.environ["COMPILE_JOBS"])
    except gpubox.BoxLost as exc:
        print(f"{exc}; releasing {run.id}", flush=True)
        run.down()  # Must confirm destruction before publishing a new receipt.
        # Check after teardown: allow 7.5 min for admission, 2 for launch, 40 for
        # the suite, 10 for reconnect, and a little slack before Actions cuts us off.
        remaining = deadline - monotonic()
        if remaining < 62 * 60:
            print(f"Only {remaining / 60:.1f} min left; not renting a replacement", flush=True)
            raise
        jobs = rent.rent_from_env(replacement=True)
        rc = test_on_box(gpubox.attach(), jobs)
    if rc == 41:
        github_output(pytest_failed="true")
        return 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
