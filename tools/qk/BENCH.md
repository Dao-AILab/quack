# Is B faster than A?

```bash
python -m tools.qk -o run.json bench softmax --rotate   # torch vs QuACK
python -m tools.qk -o ab.json bench softmax --a old.o --b new.o
```

`summary.b_over_a = 0.97` means B took 3% less time. Check `interval_95`,
`verdict` and `noise_sources_pct` (same-image AA, BB and order bias). A verdict
requires the whole interval to clear the largest noise source. Swap A and B
and repeat on a quiet GPU before claiming a small win.

For `softmax`, supply two **trusted** QuACK `.o` files built for BF16, 4096
columns and this GPU/ABI; see the [export example](tests/test_bench.py).
`same_artifact` compares supplied file hashes, not the executed instruction bytes.

## Custom cases

`bench my_cases:build` imports `build(seed, a, b)` from `my_cases.py` once on
a private CUDA stream under `no_grad`. `a` and `b` are the two supplied paths
or both `None`. The factory is responsible for binding them. For example:

```python
import torch
from quack.cache.jit import _load
from tools.qk.bench import Case


def build(seed, a, b):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(512, 4096, generator=gen, device="cuda", dtype=torch.bfloat16)
    return Case(
        (x,),
        torch.empty_like(x),
        lambda x: x.float().softmax(-1),
        _load(a),
        _load(b),
        atol=1e-6,
        rtol=0.02,
        description="BF16 row softmax",
    )
```

Both `fn(*inputs, out)` callables must be graph-capturable, leave inputs
unchanged and fully overwrite one floating output. Results are checked eagerly
and on graph replay against a finite FP32 reference after poisoning the output.

## Timing

CUDA events measure µs/call. `--rotate` uses [QuACK's clone and sizing helpers](../../quack/bench/bench_utils.py)
to target 3× L2, capped by memory and 64 buffers; check `provenance.buffers`
and `provenance.env.l2_bytes`. Cold cache isn't guaranteed. `--calls` repeats
the whole buffer rotation per graph. Default: one buffer and one call.

Each block shuffles three each of AB/BA/AA/BB behind a checked GPU backlog.
Average the median log(B/A) of each ordering per block. The reported ratio is
the exponentiated median across blocks. The sign interval assumes independent
blocks with a common median, splitting 5% across both tails and planned looks.
Double from `--min-blocks` to `--max-blocks` until both `--target-pct` radius
and a verdict are reached. Recompute from saved JSON `r` with
`bench.analyze(r['blocks_us'], looks=len(r['planned_looks']))`.

[PyTorch Timer](https://docs.pytorch.org/docs/stable/benchmark_utils.html) and
[Triton do_bench](https://github.com/triton-lang/triton/blob/main/python/triton/testing.py)
time single callables. We use CUDA graphs and events directly to pair launches
under shared clock drift, following the `epi-layout` experiments.
