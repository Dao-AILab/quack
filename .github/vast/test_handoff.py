"""Offline lifecycle tests: real encrypted payload, no GitHub credentials or rentals."""

import json
from pathlib import Path
from unittest.mock import Mock

from cryptography.fernet import Fernet
import pytest

import handoff as h


@pytest.fixture
def rental(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for k, v in dict(
        HANDOFF_KEY=Fernet.generate_key().decode(),
        LEG="b200",
        JOB_ID="123",
        RENTAL_CONFIG='{"leg":"b200"}',
        GITHUB_REPOSITORY="owner/repo",
        IMAGE_CU132="image",
        COMPILE_JOBS="24",
        GITHUB_OUTPUT=str(tmp_path / "outputs"),
    ).items():
        monkeypatch.setenv(k, v)
    run = "quack-ci.test.0123456789ab"
    manifest = json.dumps({"run": run, "meta": {"num_gpus": 2}})
    for f, text in zip(h.state_files(run), [manifest, "secret", "public", "host"]):
        path = h.state / f
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    proc = Mock()
    proc.check_output.return_value = b'{"group_members":[{"status":"pending","job_id":123}]}'
    proc.run.return_value.returncode = 0
    monkeypatch.setattr(h, "subprocess", proc)
    return proc, run


def test_handoff(rental):
    proc, run = rental
    h.offer()
    proc.run.assert_called_once_with(["gpubox", "renew", "--ttl-min", "4"], check=True)
    assert b"secret" not in h.token_file.read_bytes()
    h.state.rename("original")  # The receiving GitHub-hosted runner starts with no state.
    assert h.claim()
    assert proc.run.call_args.args[0][-2:] == ["--ttl-min", "65"]
    for f in h.state_files(run):
        assert (h.state / f).read_bytes() == (Path("original") / f).read_bytes()
    assert Path("outputs").read_text().splitlines() == [
        "next_job=123",
        f"run_id={run}",
        "compile_jobs=24",
    ]


@pytest.mark.parametrize("miss", ["job", "image", "config", "tampered", "expired", "offline"])
def test_miss_leaves_no_state(rental, monkeypatch, miss):
    proc, _ = rental
    h.offer()
    h.state.rename("original")
    if miss in ("job", "image", "config"):
        k = {"job": "JOB_ID", "image": "IMAGE_CU132", "config": "RENTAL_CONFIG"}[miss]
        monkeypatch.setenv(k, '"other"')
    elif miss == "tampered":
        h.token_file.write_bytes(b"not a valid handoff")
    elif miss == "expired":
        cipher = Fernet(h.env["HANDOFF_KEY"])
        h.token_file.write_bytes(
            cipher.encrypt_at_time(cipher.decrypt(h.token_file.read_bytes()), 0)
        )
    else:
        proc.run.return_value.returncode = 75
    assert not h.claim()
    assert not h.state.exists()
    assert proc.run.call_count == (3 if miss == "offline" else 1)


def test_empty_queue(rental):
    proc, _ = rental
    proc.check_output.return_value = b'{"group_members":[{"status":"in_progress","job_id":42}]}'
    h.offer()
    proc.run.assert_not_called()
    assert not h.token_file.exists()
    assert not Path("outputs").exists()


@pytest.mark.parametrize(
    "probe_exit", [0, 1, 124, 255], ids=["healthy", "unhealthy", "timeout", "ssh"]
)
def test_offer_after_failed_tests(rental, monkeypatch, probe_exit):
    proc, _ = rental
    monkeypatch.setenv("PYTEST_FAILED", "true")
    proc.run.return_value.returncode = probe_exit
    h.offer()
    commands = [call.args[0] for call in proc.run.call_args_list]
    assert commands[0][:3] == ["gpubox", "ssh", "--"]
    assert commands[0][-1] == "2"  # actual rental size, not the preferred B200 count
    if probe_exit == 0:
        assert commands[1:] == [["gpubox", "renew", "--ttl-min", "4"]]
        assert Path("outputs").read_text() == "next_job=123\n"
    else:
        assert len(commands) == 1
        assert not Path("outputs").exists()
    assert h.token_file.exists() == (probe_exit == 0)


def test_cleanup_after_failed_renewal(rental):
    proc, run = rental
    h.offer()
    h.state.rename("original")

    def renew_or_down(cmd, *, check=False):
        # A cancellation during renew must leave the outer cleanup step a run ID.
        assert f"run_id={run}" in Path("outputs").read_text().splitlines()
        return Mock(returncode=75 if cmd[1] == "renew" else 0)

    proc.run.reset_mock()
    proc.run.side_effect = renew_or_down
    assert not h.claim()
    renew, down = [call.args[0] for call in proc.run.call_args_list]
    assert renew[:3] == ["gpubox", "renew", "--state-dir"]
    assert down == ["gpubox", "down", "--state-dir", renew[3], "--run-id", run]
    assert not h.state.exists()
