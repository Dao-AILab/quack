"""Exercise the actual workflow matrix offline; no provider credentials or GPUs needed."""

import json
from pathlib import Path
import signal
from unittest.mock import Mock

import gpubox
from gpubox.launch import Attempt, Result
import pytest
import yaml

import rent


WORKFLOW = Path(__file__).resolve().parents[1] / "workflows/ci.yml"
JOB = yaml.safe_load(WORKFLOW.read_text())["jobs"]["test-vast"]
CONFIG = {c["leg"]: c for c in JOB["strategy"]["matrix"]["include"]}
# Keep the dormant B200 acquisition/replacement paths tested without scheduling rentals.
CONFIG.setdefault(
    "b200",
    dict(
        leg="b200",
        gpu="B200",
        gpu_counts=[1, 2],
        capability="10.0",
        min_vram_mib=175000,
        max_dph=12,
    ),
)
SIZES = {"b200": [1, 2], "rtx5090": [2, 4, 1]}
CASES = [(leg, n) for leg, sizes in SIZES.items() for n in sizes]


@pytest.fixture
def provider(monkeypatch, tmp_path):
    calls = Mock()
    monkeypatch.setattr(gpubox, "up", calls.up)
    monkeypatch.setattr(gpubox, "down", calls.down)
    monkeypatch.setattr(rent, "time", Mock(monotonic=Mock(side_effect=[0, 0, 320, 640])))
    outputs = tmp_path / "outputs"
    monkeypatch.setenv("GITHUB_OUTPUT", str(outputs))
    return calls, outputs


@pytest.mark.parametrize("leg,winner", CASES)
def test_rent(provider, leg, winner, monkeypatch, tmp_path, capsys):
    calls, outputs = provider
    sizes = SIZES[leg]
    summary = tmp_path / "summary"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))

    def up(spec, *, on_run_id, on_result, **kwargs):
        on_run_id(f"run-{spec.num_gpus}")
        a = Attempt(1, "unanswered-tag", 10, 20, 42, 1.0)
        on_result(Result([], [a], 30, left=[123], unanswered=[a]), None)
        if spec.num_gpus != winner:
            raise gpubox.NoBoxes("no healthy box")

    calls.up.side_effect = up
    rent.rent(CONFIG[leg], "image", "ci")
    expected = sizes[: sizes.index(winner) + 1]
    assert [c.args[0].num_gpus for c in calls.up.call_args_list] == expected
    assert [c[0] for c in calls.mock_calls] == ["up", "down"] * (len(expected) - 1) + ["up"]
    budgets = [450, 580] if leg == "b200" else [450, 515, 710]
    for i, call in enumerate(calls.up.call_args_list):
        spec, policy = call.args[0], call.kwargs["policy"]
        assert spec.capability == ((10, 0) if leg == "b200" else (12, 0))
        assert spec.min_cuda == 13.2 and spec.must_reach == ("https://github.com/",)
        assert spec.min_ram_gb == max(64, 32 * expected[i])
        assert spec.max_dph_per_gpu == (12 if leg == "b200" else 0.85)
        assert policy.overall_timeout == budgets[i]
        assert spec.ttl_min * 60 >= policy.overall_timeout + policy.min_lease
        assert policy.attempts >= policy.count
        assert policy.max_live * spec.num_gpus <= 2 * sizes[0]
    jobs = 24 if (leg, winner) == ("b200", 1) else 8 * winner
    assert outputs.read_text().splitlines() == [
        *(f"run_id=run-{n}" for n in expected),
        f"compile_jobs={jobs}",
    ]
    log = capsys.readouterr().out
    assert "::warning::Instance 123" in log and "unanswered-tag" in log
    assert f"{winner}x" in summary.read_text()


@pytest.mark.parametrize("leg", SIZES)
@pytest.mark.parametrize("failure", ["config", "cleanup", "last", "too_late"])
def test_fail_closed(provider, leg, failure, monkeypatch):
    calls, outputs = provider
    sizes = SIZES[leg]

    def up(spec, *, on_run_id, **kwargs):
        on_run_id(f"run-{spec.num_gpus}")
        if failure == "config":
            raise gpubox.ConfigError("invalid account")
        raise gpubox.NoBoxes("no healthy box")

    calls.up.side_effect = up
    error = gpubox.NoBoxes
    if failure == "config":
        error = gpubox.ConfigError
    elif failure == "cleanup":
        error = gpubox.TeardownIncomplete
        calls.down.side_effect = error("not confirmed gone")
    elif failure == "too_late":
        error = TimeoutError
        # Time remains, but not enough for startup + cleanup. Do not incur another bill.
        monkeypatch.setattr(rent.time.monotonic, "side_effect", [0, 0, 450 * len(sizes) - 90])
    with pytest.raises(error):
        rent.rent(CONFIG[leg], "image", "ci")
    attempts = len(sizes) if failure == "last" else 1
    assert calls.up.call_count == attempts
    assert calls.down.call_count == {"last": len(sizes) - 1, "config": 0}.get(failure, 1)
    assert outputs.read_text().splitlines()[-1] == f"run_id=run-{sizes[attempts - 1]}"


def test_sigterm_interrupts_up(provider, monkeypatch):
    calls, outputs = provider
    for k, v in dict(
        RENTAL_CONFIG=json.dumps(CONFIG["rtx5090"]),
        IMAGE_CU132="image",
        GITHUB_RUN_ID="1",
        GITHUB_RUN_ATTEMPT="1",
        LEG="rtx5090",
    ).items():
        monkeypatch.setenv(k, v)

    def cancel(spec, *, on_run_id, **kwargs):
        on_run_id("open-run")
        signal.raise_signal(signal.SIGTERM)

    calls.up.side_effect = cancel
    previous = signal.getsignal(signal.SIGTERM)
    try:
        with pytest.raises(KeyboardInterrupt):
            rent.main()
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert calls.up.call_count == 1 and not calls.down.called
    assert outputs.read_text() == "run_id=open-run\n"


@pytest.mark.parametrize("leg,jobs", [("rtx5090", 8), ("b200", 24)])
def test_replacement_budget(provider, leg, jobs):
    calls, outputs = provider
    calls.up.side_effect = lambda *a, on_run_id, **kw: on_run_id("replacement")
    assert rent.rent(CONFIG[leg], "image", "ci", replacement=True) == jobs
    calls.up.assert_called_once()
    spec, policy = calls.up.call_args.args[0], calls.up.call_args.kwargs["policy"]
    assert spec.num_gpus == policy.max_live == policy.attempts == 1
    assert policy.overall_timeout == 450 and spec.ttl_min == 55
    assert spec.max_dph_per_gpu == CONFIG[leg]["max_dph"]
    assert outputs.read_text() == f"run_id=replacement\ncompile_jobs={jobs}\n"
