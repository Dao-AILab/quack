"""Paired CUDA-graph measurements. See BENCH.md for the case and result contracts."""

from __future__ import annotations

import hashlib
import importlib
import inspect
import math
import random
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


@dataclass
class Case:
    inputs: tuple[Tensor, ...]
    out: Tensor
    reference: Callable[..., Tensor]  # (*inputs) -> float32 ground truth
    a: Callable[..., object]  # (*inputs, out), overwriting out
    b: Callable[..., object]
    atol: float
    rtol: float
    description: str


# Each pair is stored in *launch order*, with times in us/call.
Block = list[tuple[str, float, float]]
_ORDERS = ("ab", "ba", "aa", "bb")
_PAIRS_PER_ORDER = 3


def _median_interval(values: list[float], looks: int) -> tuple[float, float]:
    """Two-sided sign-test interval; split 5% over both tails and all planned looks."""
    n = len(values)
    ordered = sorted(values)
    tail = 0
    for k in range(n // 2):
        tail += math.comb(n, k)
        if tail * 40 * looks > 2**n:
            if not k:
                raise ValueError("too few blocks for a finite median interval")
            return ordered[k - 1], ordered[-k]
    raise ValueError("invalid block count or number of looks")


def analyze(blocks: list[Block], *, looks: int = 1) -> dict:
    """Summarize paired samples without torch. Ratios > 1 mean B is slower."""
    ratios = []
    controls = {"aa": [], "bb": []}
    skew = []
    times = {"a": [], "b": []}
    for block in blocks:
        logs = {order: [] for order in _ORDERS}
        for order, first, second in block:
            if order not in logs or not all(math.isfinite(t) and t > 0 for t in (first, second)):
                raise ValueError("expected a known order and positive finite CUDA times")
            logs[order].append(math.log(second / first))
            if order in ("ab", "ba"):
                times[order[0]].append(first)
                times[order[1]].append(second)
        if {len(v) for v in logs.values()} != {_PAIRS_PER_ORDER}:
            raise ValueError("incomplete or unbalanced block")
        # Reverse BA, then give both directions equal weight even under slot bias.
        ab, ba = median(logs["ab"]), -median(logs["ba"])
        ratios.append((ab + ba) / 2)
        skew.append((ab - ba) / 2)
        for order in controls:
            controls[order].append(median(logs[order]))

    low, high = _median_interval(ratios, looks)
    center = median(ratios)
    # Don't call differences smaller than typical same-image noise or order effects.
    floors = {k: median(map(abs, v)) for k, v in {**controls, "order": skew}.items()}
    noise = max(floors.values())
    return {
        "blocks": len(blocks),
        "median_us": {k: median(v) for k, v in times.items()},
        "b_over_a": math.exp(center),
        "interval_95": [math.exp(low), math.exp(high)],
        "radius_pct": 100 * math.expm1(max(center - low, high - center)),
        "control_second_over_first": {k: math.exp(median(v)) for k, v in controls.items()},
        "noise_floor_pct": 100 * math.expm1(noise),
        "noise_sources_pct": {k: 100 * math.expm1(v) for k, v in floors.items()},
        "verdict": "faster" if high < -noise else "slower" if low > noise else "inconclusive",
    }


def _looks(min_blocks: int, max_blocks: int) -> list[int]:
    if not 12 <= min_blocks <= max_blocks <= 4096:
        raise ValueError("require 12 <= min-blocks <= max-blocks <= 4096")
    sizes = [min_blocks]
    while sizes[-1] < max_blocks:
        sizes.append(min(max_blocks, sizes[-1] * 2))
    return sizes


def _sample(source: Iterator[Block], sizes: list[int], target_pct: float) -> dict:
    blocks = []
    for size in sizes:
        blocks.extend(next(source) for _ in range(size - len(blocks)))
        summary = analyze(blocks, looks=len(sizes))
        if summary["radius_pct"] <= target_pct and summary["verdict"] != "inconclusive":
            stop = "precision"
            break
    else:
        stop = "max_blocks"
    return {
        "summary": summary,
        "stop": stop,
        "planned_looks": sizes,
        "target_pct": target_pct,
        "blocks_us": blocks,
    }


def softmax(seed: int, a: Path | None, b: Path | None) -> Case:
    """Torch vs QuACK, or two trusted QuACK Softmax.compile object files."""
    import torch

    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(2048, 4096, device="cuda", dtype=torch.bfloat16, generator=gen)
    if a is None:
        from quack.softmax import _softmax_fwd

        baseline = lambda x, out: torch.softmax(x, dim=-1, out=out)
        candidate = _softmax_fwd
    else:
        from quack.cache.jit import _load

        baseline, candidate = _load(a), _load(b)
    return Case(
        (x,),
        torch.empty_like(x),
        lambda x: x.float().softmax(-1),
        baseline,
        candidate,
        atol=1e-6,
        rtol=0.02,
        description="row softmax, standard normal",
    )


def _capture(case: Case, calls: int, rotation=()) -> tuple[dict, dict]:
    import torch

    device = torch.device("cuda", torch.cuda.current_device())
    if any(t.device != device for t in (*case.inputs, case.out)):
        raise ValueError("inputs and output must be on the current CUDA device")
    if not case.out.is_floating_point() or not case.out.numel():
        raise ValueError("expected a nonempty floating-point output")
    if not all(math.isfinite(t) and t >= 0 for t in (case.atol, case.rtol)):
        raise ValueError("invalid numerical tolerance")
    original = [x.clone() for x in case.inputs]
    expected = case.reference(*case.inputs).clone()
    if expected.dtype != torch.float32 or not torch.isfinite(expected).all().item():
        raise ValueError("expected a finite float32 reference")

    buffers = [(*case.inputs, case.out), *rotation]

    def check(label, *args):
        *inputs, out = args
        try:
            torch.testing.assert_close(out.float(), expected, atol=case.atol, rtol=case.rtol)
        except AssertionError as exc:
            raise ValueError(f"{label}: {exc}") from exc
        for x, y in zip(inputs, original, strict=True):
            # Compare bits (including signed zeros and unchanged NaN payloads).
            if not torch.equal(x.flatten().view(torch.uint8), y.flatten().view(torch.uint8)):
                raise ValueError(f"{label}: input mutated")

    graphs, errors = {}, {}
    for label, fn in (("a", case.a), ("b", case.b)):
        for args in buffers:
            args[-1].fill_(math.nan)
            fn(*args)
            check(f"{label} eager", *args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(
            graph, stream=torch.cuda.current_stream(), capture_error_mode="thread_local"
        ):
            for _ in range(calls):
                for args in buffers:
                    fn(*args)
        for args in buffers:
            args[-1].fill_(math.nan)  # A stale eager result must not validate an empty graph.
        graph.replay()
        for args in buffers:
            check(f"{label} replay", *args)
        errors[label] = (case.out.float() - expected).abs().max().item()
        graphs[label] = graph
    return graphs, errors


def _measure(graphs: dict, seed: int, calls: int, warmup_ms: float) -> Iterator[Block]:
    import torch

    rng = random.Random(seed)
    orders = list(_ORDERS) * _PAIRS_PER_ORDER
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2 * len(orders) + 1)]
    for event in events:
        event.record()  # Allocate all CUDA events before timing.
    stream = torch.cuda.current_stream()
    stream.synchronize()
    start = time.perf_counter()
    batch = 1
    while (time.perf_counter() - start) * 1000 < warmup_ms:
        for _ in range(batch):
            graphs["a"].replay()
            graphs["b"].replay()
        stream.synchronize()
        batch = min(16, 2 * batch)

    cycles = 2_000_000
    while True:
        rng.shuffle(orders)
        launches = [graphs[k] for k in "".join(orders)]
        while True:
            torch.cuda._sleep(cycles)
            events[0].record()
            for i, graph in enumerate(launches, 1):
                graph.replay()
                events[i].record()
            # Prove the whole block was submitted before timing began. Retry the
            # same order (not a fresh draw) if a host stall drained the runway.
            ready = events[0].query()
            events[-1].synchronize()
            if not ready:
                break
            cycles *= 2
            if cycles > 32_000_000:
                raise RuntimeError("could not enqueue a full CUDA block behind the burner")
        us = [s.elapsed_time(e) * 1000 / calls for s, e in zip(events, events[1:])]
        yield list(zip(orders, us[::2], us[1::2], strict=True))


def _artifact(path: Path) -> dict:
    with path.open("rb") as f:
        return {"path": str(path.resolve()), "sha256": hashlib.file_digest(f, "sha256").hexdigest()}


def run(args) -> dict:
    sizes = _looks(args.min_blocks, args.max_blocks)
    if not math.isfinite(args.target_pct) or args.target_pct <= 0 or args.calls < 1:
        raise ValueError("target-pct and calls must be positive and finite")
    if not math.isfinite(args.warmup_ms) or args.warmup_ms < 0:
        raise ValueError("warmup-ms must be nonnegative and finite")
    if (args.a is None) != (args.b is None):
        raise ValueError("supply both --a and --b, or neither")
    artifacts = {} if args.a is None else {"a": _artifact(args.a), "b": _artifact(args.b)}
    module, _, name = args.case.partition(":")
    if args.case != "softmax" and not (module and name):
        raise ValueError("case must be softmax or module:factory")

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("bench requires PyTorch with CUDA support") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("bench requires CUDA")
    from quack.bench.bench_utils import (
        clone_l2_rotate_inputs,
        collect_gpu_env,
        pick_l2_rotate_count,
    )

    try:
        factory = (
            softmax if args.case == "softmax" else getattr(importlib.import_module(module), name)
        )
    except (ImportError, AttributeError) as exc:
        raise ValueError(f"cannot load {args.case}: {exc}") from exc
    provenance = {
        "case": args.case,
        "factory": _artifact(Path(inspect.getfile(factory))),
        "artifacts": artifacts,
        "same_artifact": artifacts["a"]["sha256"] == artifacts["b"]["sha256"]
        if artifacts
        else None,
        "env": collect_gpu_env(),
        "cuda": torch.version.cuda,
        "seed": args.seed,
        "warmup_ms": args.warmup_ms,
    }
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        case = factory(args.seed, args.a, args.b)
        tensors = (*case.inputs, case.out)
        count = pick_l2_rotate_count(tensors, {}) if args.rotate else 1
        # Retain cloned storage until after the last graph replay.
        rotation, _ = clone_l2_rotate_inputs(tensors, {}, count - 1)
        graphs, errors = _capture(case, args.calls, rotation)
        calls = count * args.calls
        provenance.update(
            calls_per_graph=calls,
            buffers=count,
            rotate=args.rotate,
        )
        result = _sample(_measure(graphs, args.seed, calls, args.warmup_ms), sizes, args.target_pct)
    return {
        **result,
        "provenance": {
            **provenance,
            "description": case.description,
            "tensors": [
                {"shape": list(x.shape), "stride": list(x.stride()), "dtype": str(x.dtype)}
                for x in (*case.inputs, case.out)
            ],
        },
        "correctness": {"max_abs_error": errors, "atol": case.atol, "rtol": case.rtol},
    }


def register(subparsers):
    parser = subparsers.add_parser("bench", help="compare two CUDA graphs on matched inputs")
    parser.add_argument("case", nargs="?", default="softmax", help="softmax or module:factory")
    parser.add_argument("--a", type=Path, help="trusted baseline artifact")
    parser.add_argument("--b", type=Path, help="trusted candidate artifact")
    parser.add_argument("--seed", type=int, default=444)
    parser.add_argument("--warmup-ms", type=float, default=500)
    parser.add_argument("--calls", type=int, default=1, help="calls per buffer in each graph")
    parser.add_argument("--rotate", action="store_true", help="rotate storage targeting 3x L2")
    parser.add_argument("--min-blocks", type=int, default=16)
    parser.add_argument("--max-blocks", type=int, default=128)
    parser.add_argument(
        "--target-pct", type=float, default=1, help="target interval radius in percent"
    )
    parser.set_defaults(run=run)
