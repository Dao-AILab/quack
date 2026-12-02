from unittest.mock import Mock

import gpubox
import pytest

import run_tests as ci


@pytest.fixture
def runs(monkeypatch, tmp_path):
    old, new = Mock(id="original", meta={"num_gpus": 4}), Mock(id="new", meta={"num_gpus": 1})
    attach = Mock(side_effect=[old, new])
    monkeypatch.setattr(ci.gpubox, "attach", attach)
    monkeypatch.setattr(ci.rent, "interrupt_on_sigterm", lambda: None)

    def replace(*, replacement):
        assert replacement
        old.down.assert_called_once_with()  # No overlapping rentals.
        return 8

    monkeypatch.setattr(ci.rent, "rent_from_env", Mock(side_effect=replace))
    monkeypatch.setenv("VAST_TEST_MINUTES", "100")
    for k, v in dict(
        REPO_URL="repo", SHA="commit", REUSE="true", LEG="rtx5090", COMPILE_JOBS="32"
    ).items():
        monkeypatch.setenv(k, v)
    outputs = tmp_path / "outputs"
    outputs.touch()
    monkeypatch.setenv("GITHUB_OUTPUT", str(outputs))
    return old, new, outputs


@pytest.mark.parametrize(
    "leg,n", [("b200", 1), ("b200", 2), ("rtx5090", 1), ("rtx5090", 2), ("rtx5090", 4)]
)
def test_workers(runs, leg, n, monkeypatch):
    old, _, _ = runs
    monkeypatch.setenv("LEG", leg)
    old.meta["num_gpus"] = n
    box = old.box()
    box.start.return_value.wait.return_value = 0
    assert ci.main() == 0
    script, env = box.start.call_args.args
    assert '-n "$PYTEST_WORKERS"' in script
    assert env["PYTEST_WORKERS"] == str(2 if leg == "b200" else n)
    box.start.return_value.wait.assert_called_once_with()


@pytest.mark.parametrize("rc", [0, 1, 2, 41, 75, 124, 255])
def test_ambiguous_launch_recovers_original_result(runs, rc):
    old, _, outputs = runs
    box = old.box()
    box.start.side_effect = gpubox.BoxLost("lost launch acknowledgment")
    box.job.return_value.wait.return_value = rc
    assert ci.main() == (1 if rc == 41 else rc)
    box.start.assert_called_once()
    box.job.assert_called_once_with(box.start.call_args.kwargs["job_id"])
    box.job.return_value.wait.assert_called_once_with()
    assert outputs.read_text() == ("pytest_failed=true\n" if rc == 41 else "")
    old.down.assert_not_called()
    ci.rent.rent_from_env.assert_not_called()


@pytest.mark.parametrize(
    "failure", ["missing_after_launch", "offline_after_launch", "disconnected_during_wait"]
)
@pytest.mark.parametrize("rc", [0, 41])
def test_replace(runs, failure, rc):
    old, new, outputs = runs
    box = old.box()
    if failure == "disconnected_during_wait":
        box.start.return_value.wait.side_effect = gpubox.BoxLost("box gone")
    else:
        box.start.side_effect = gpubox.BoxLost("no acknowledgment")
        err = gpubox.NoSuchJob if failure == "missing_after_launch" else gpubox.BoxLost
        box.job.return_value.wait.side_effect = err("could not recover job")
    new.box().start.return_value.wait.return_value = rc
    assert ci.main() == (1 if rc == 41 else rc)
    ci.rent.rent_from_env.assert_called_once_with(replacement=True)
    assert outputs.read_text() == ("pytest_failed=true\n" if rc == 41 else "")
    script, env = box.start.call_args.args
    assert new.box().start.call_args.args == (
        script,
        {**env, "PYTEST_WORKERS": "1", "COMPILE_JOBS": "8"},
    )
    assert env["SHA"] == "commit"


@pytest.mark.parametrize("over_budget", [False, True])
def test_remaining_budget_after_teardown(runs, monkeypatch, over_budget):
    old, new, _ = runs
    clock = Mock(return_value=1000)
    monkeypatch.setattr(ci, "monotonic", clock)
    old.box().start.return_value.wait.side_effect = gpubox.BoxLost("box gone")
    # Teardown can consume the last of the budget before the next purchase.
    old.down.side_effect = lambda: setattr(clock, "return_value", 1000 + 38 * 60 + int(over_budget))
    new.box().start.return_value.wait.return_value = 0
    if over_budget:
        with pytest.raises(gpubox.BoxLost, match="box gone"):
            ci.main()
        ci.rent.rent_from_env.assert_not_called()
    else:
        assert ci.main() == 0
        ci.rent.rent_from_env.assert_called_once_with(replacement=True)
    old.down.assert_called_once_with()


@pytest.mark.parametrize(
    "failure", ["cleanup", "admission", "second_loss", "wrapper_killed", "cancelled"]
)
def test_fail_closed(runs, failure):
    old, new, _ = runs
    old.box().start.return_value.wait.side_effect = gpubox.BoxLost("disconnected")
    if failure == "cleanup":
        error = gpubox.TeardownIncomplete("not confirmed gone")
        old.down.side_effect = error
    elif failure == "admission":
        error = gpubox.NoBoxes("no replacement")
        ci.rent.rent_from_env.side_effect = error
    elif failure == "second_loss":
        error = gpubox.BoxLost("replacement disconnected")
        new.box().start.return_value.wait.side_effect = error
    else:
        error = (
            gpubox.JobLost("wrapper killed") if failure == "wrapper_killed" else KeyboardInterrupt()
        )
        old.box().start.return_value.wait.side_effect = error
    with pytest.raises(type(error)):
        ci.main()
    assert ci.rent.rent_from_env.call_count == int(failure in ("admission", "second_loss"))
