import argparse
import json
import math
import sys
from types import SimpleNamespace

import pytest

from tools.qk import bench


def _args(*argv):
    parser = argparse.ArgumentParser()
    bench.register(parser.add_subparsers())
    return parser.parse_args(["bench", *argv])


def test_bench_help(capsys):
    with pytest.raises(SystemExit) as exc:
        _args("--help")
    assert exc.value.code == 0
    assert "target interval radius in percent" in capsys.readouterr().out


def _block(ratio, second=1.0, control=1.0):
    # A and B share a changing clock. In a separate effect, slot two is slower.
    result = []
    for i, order in enumerate(["ba", "ab", "bb", "aa"] * 3, 1):
        us = {"a": 10.0 * i, "b": 10.0 * i * ratio}
        scale = control if order[0] == order[1] else second
        result.append((order, us[order[0]], us[order[1]] * scale))
    return result


@pytest.mark.parametrize("ratio,verdict", [(0.8, "faster"), (1, "inconclusive"), (1.2, "slower")])
def test_paired_estimate_cancels_drift_and_slot_bias(ratio, verdict):
    block = _block(ratio, second=1.04, control=1.04)
    block[0] = ("ba", 99999, 1)  # One interrupted pair and one bad block.
    result = bench.analyze([block] * 15 + [_block(10)])
    assert result["b_over_a"] == pytest.approx(ratio)
    assert result["interval_95"] == pytest.approx([ratio, ratio])
    assert result["noise_floor_pct"] == pytest.approx(4)
    assert result["verdict"] == verdict


@pytest.mark.parametrize("second,control", [(1, 1.05), (1.05, 1)])
def test_control_or_order_noise_vetoes_apparent_improvement(second, control):
    result = bench.analyze([_block(0.98, second, control)] * 16)
    assert result["control_second_over_first"] == pytest.approx({"aa": control, "bb": control})
    assert result["interval_95"][1] < 1
    assert result["noise_floor_pct"] == pytest.approx(5)
    assert result["noise_sources_pct"]["order" if second > 1 else "aa"] == pytest.approx(5)
    assert result["verdict"] == "inconclusive"


def test_sign_interval_accounts_for_planned_looks():
    # For 16 fair signs, P(X<=3)=697/65536 and P(X<=2)=137/65536.
    blocks = [_block(k / 10) for k in range(1, 17)]
    assert bench.analyze(blocks)["interval_95"] == pytest.approx([0.4, 1.3])
    assert bench.analyze(blocks, looks=4)["interval_95"] == pytest.approx([0.3, 1.4])


def test_adaptive_precision_cap_and_json_reanalysis():
    sizes = bench._looks(12, 40)
    assert sizes == [12, 24, 40]
    varied = [_block(0.5), _block(1.5)] * 20
    stable = [_block(0.9)] * 40
    for source, count, reason in (
        (stable, 12, "precision"),
        ([_block(1)] * 40, 40, "max_blocks"),
        (varied[:12] + stable, 40, "precision"),
        (varied, 40, "max_blocks"),
    ):
        report = bench._sample(iter(source), sizes, target_pct=1)
        assert report["stop"] == reason
        assert report["summary"]["blocks"] == count
        saved = json.loads(json.dumps(report, allow_nan=False))
        assert bench.analyze(saved["blocks_us"], looks=len(sizes)) == report["summary"]


@pytest.mark.parametrize("value", [math.nan, math.inf, 0, -1])
def test_invalid_timings_and_incomplete_blocks_fail_closed(value):
    block = _block(1)
    block[0] = ("ba", 1, value)
    with pytest.raises(ValueError, match="positive finite"):
        bench.analyze([block] * 16)
    with pytest.raises(ValueError, match="unbalanced"):
        bench.analyze([block[1:]] * 16)


def test_cuda_schedule_retries_starved_block_and_converts_units(monkeypatch):
    # Simulate event timestamps in ms. The host drains the first runway only.
    clock = 0
    burners = []

    class Event:
        def record(self):
            self.ms = clock

        def query(self):
            return len(burners) == 1

        def synchronize(self):
            pass

        def elapsed_time(self, other):
            return other.ms - self.ms

    def replay(ms):
        nonlocal clock
        clock += ms

    cuda = SimpleNamespace(
        Event=lambda enable_timing: Event(), current_stream=Event, _sleep=burners.append
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    graphs = {
        "a": SimpleNamespace(replay=lambda: replay(4)),
        "b": SimpleNamespace(replay=lambda: replay(3)),
    }
    source = bench._measure(graphs, seed=7, calls=4, warmup_ms=0)
    blocks = [next(source) for _ in range(16)]
    assert burners[0] < burners[1] and len(burners) == 17
    assert blocks[0] != blocks[1]
    summary = bench.analyze(blocks)
    assert summary["median_us"] == {"a": 1000, "b": 750}
    assert summary["b_over_a"] == pytest.approx(0.75)


def test_artifact_provenance_and_argument_validation(tmp_path):
    obj = tmp_path / "input.o"
    obj.write_bytes(b"abc")
    assert bench._artifact(obj) == {
        "path": str(obj.resolve()),
        "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    }
    for argv in (
        ("--a", str(obj)),
        ("--calls", "0"),
        ("--min-blocks", "9"),
        ("--target-pct", "nan"),
    ):
        args = _args(*argv)
        with pytest.raises(ValueError):
            args.run(args)


def test_cuda_precompiled_softmax(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from cutlass import BFloat16
    from quack.cache import EXPORT_FUNC_NAME
    from quack.softmax import Softmax

    a, b = tmp_path / "a.o", tmp_path / "b.o"
    for path, vec in ((a, 8), (b, 4)):
        kernel = Softmax.compile.__wrapped__(BFloat16, BFloat16, 4096, vec)
        kernel.export_to_c(object_file_path=str(path), function_name=EXPORT_FUNC_NAME)
    args = _args(
        "softmax",
        "--a",
        str(a),
        "--b",
        str(b),
        "--warmup-ms",
        "1",
        "--max-blocks",
        "16",
        "--rotate",
    )
    report = args.run(args)
    assert report["provenance"]["calls_per_graph"] == report["provenance"]["buffers"]
    assert report["provenance"]["artifacts"] == {"a": bench._artifact(a), "b": bench._artifact(b)}
    # Regenerate the exact reference to bound the absolute errors of both measured replays.
    case = bench.softmax(args.seed, a, b)
    ref = case.reference(*case.inputs)
    for label, fn in (("a", case.a), ("b", case.b)):
        case.out.fill_(math.nan)
        fn(*case.inputs, case.out)
        torch.testing.assert_close(case.out.float(), ref, atol=case.atol, rtol=case.rtol)
        assert (
            report["correctness"]["max_abs_error"][label]
            == (case.out.float() - ref).abs().max().item()
        )
    case.b = lambda x, out: None
    with torch.cuda.stream(torch.cuda.Stream()), pytest.raises(ValueError, match="b eager"):
        bench._capture(case, calls=1)
