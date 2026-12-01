"""One short-lived, authenticated gpubox handoff between serialized main jobs."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from cryptography.fernet import Fernet, InvalidToken


env = os.environ
token_file = Path("rental.fernet")  # The ONLY file published to the Actions cache.
state = Path(".gpubox")


def context(job):
    return [
        str(job),
        env["GITHUB_REPOSITORY"],
        env["IMAGE_CU132"],
        json.loads(env["RENTAL_CONFIG"]),
    ]


def output(**fields):
    with open(env["GITHUB_OUTPUT"], "a") as f:
        for key, value in fields.items():
            print(f"{key}={value}", file=f)


def state_files(run):
    # gpubox 0.2.3: only the manifest and this run's SSH identity/host pins travel.
    keys = Path("keys") / run
    return [Path("run.json"), *(keys / f for f in ("id_ed25519", "id_ed25519.pub", "known_hosts"))]


def offer():
    group = f"vast-{env['LEG']}-main"
    url = f"repos/{env['GITHUB_REPOSITORY']}/actions/concurrency_groups/{group}"
    queue = json.loads(subprocess.check_output(["gh", "api", url]))["group_members"]
    job = next((m["job_id"] for m in queue if m["status"] == "pending" and m.get("job_id")), None)
    if job is None:
        return  # Empty queue: normal down step destroys the rental immediately.
    cipher = Fernet(env["HANDOFF_KEY"])
    manifest = json.loads((state / "run.json").read_text())
    if env.get("PYTEST_FAILED") == "true":
        # A red test doesn't necessarily mean a bad box. Use a fresh CUDA context
        # on every GPU we rented (including the two-B200 fallback); .item() syncs.
        probe = """\
import sys, torch
n = int(sys.argv[1])
if torch.cuda.device_count() != n:
    sys.exit(1)
for i in range(n):
    if (torch.ones(8, device=f'cuda:{i}') + 1).sum().item() != 16:
        sys.exit(1)
"""
        cmd = [
            "gpubox",
            "ssh",
            "--",
            "timeout",
            "45",
            "python3",
            "-c",
            probe,
            str(manifest["meta"]["num_gpus"]),
        ]
        if subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT).returncode:
            print("::warning::Post-failure CUDA check did not pass; releasing the rental")
            return
        print("Post-failure CUDA check passed; offering the rental")
    subprocess.run(["gpubox", "renew", "--ttl-min", "4"], check=True)
    run = manifest["run"]
    data = [
        context(job),
        int(env["COMPILE_JOBS"]),
        [(state / f).read_text() for f in state_files(run)],
    ]
    token_file.write_bytes(cipher.encrypt(json.dumps(data).encode()))
    output(next_job=job)


def claim():
    try:
        raw = Fernet(env["HANDOFF_KEY"]).decrypt(token_file.read_bytes(), ttl=240)
    except (InvalidToken, ValueError):
        return False
    recipient, compile_jobs, files = json.loads(raw)
    if recipient != context(env["JOB_ID"]):
        return False
    run = json.loads(files[0])["run"]
    # Match `gpubox up`: cancellation during renewal must still trigger down by tag.
    output(run_id=run)
    with TemporaryDirectory(dir=".") as tmp:
        restored = Path(tmp) / "state"
        for path, text in zip(state_files(run), files, strict=True):
            path = restored / path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        # Publish state only after both SSH and the Vast lease renewal succeed.
        args = ["--state-dir", str(restored)]
        if subprocess.run(["gpubox", "renew", *args, "--ttl-min", "65"]).returncode:
            subprocess.run(["gpubox", "down", *args, "--run-id", run], check=False)
            return False
        restored.rename(state)
    output(compile_jobs=compile_jobs)
    print(f"Reusing Vast rental {run}")
    return True


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "offer":
        offer()
    else:
        sys.exit(0 if claim() else 1)
