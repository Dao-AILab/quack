# Can these stages share storage?

```bash
python -m tools.qk pipeline tools/qk/examples/pipeline.json --trace /tmp/base.json
python -m tools.qk pipeline tools/qk/examples/pipeline.json --duration load1=120 --trace /tmp/slow.json
```

Open the traces in [Perfetto](https://ui.perfetto.dev/). In the [example](examples/pipeline.json),
`mma1` waits for both AB and empty accumulator columns. A 40 ns slower load
increases the makespan by 30 ns (390 → 420). Remove `acc_empty0` from `mma1.wait`:
even with zero measured overlap the checker reports a missing release.

Model one unrolled window, including ring wrap and drain:

* `ops`: `id`, `lane`, duration `ns`, optional `after` (op IDs), `wait` (phase
  names). **One lane means strictly serial through completion.** Put asynchronous
  transfers on separate lanes; issuing a TMA store doesn't release its source.
* `barriers`: phase → list of ops that must all finish. Use a fresh name per
  generation. `wait_ns` is delay beyond lane and `after` readiness.
* `buffers`: `id`, `space` (`smem` bytes or `tmem` columns), `offset`, `size`,
  `write` op and `reads`. A value occupies its range from issue through the last
  reader. `missing_publish` means unordered write/read; `unsafe_reuse` means
  neither generation is proven finished before the other's write.

`--iket capture.trace.json` replaces durations of ops tagged `"iket":"range_name"`
with lower medians over matching ranges in `launches` and `graphLaunches`. Use
a homogeneous [IKET capture](../../examples/example_iket_trace.py); a zero median
is below timer resolution. `--duration OP=NS` overrides calibration. `baseline_ns`
is available if all durations were known before overrides.

`--pack` proposes contiguous placements under the same dependency constraints
using [OR-Tools CP-SAT](https://developers.google.com/optimization/scheduling/job_shop)
(`pip install 'ortools>=9.12'`). Starts align to 128 bytes or 32 columns; use
`pack(model, tmem_alignment=64)` in Python for stricter requirements. `optimal:
false` means feasible but unproven in five seconds. Check capacity, instruction
constraints and periodicity separately. The trace still shows the input placement.

This checks the supplied graph, not CUDA fence semantics or unmodeled work.
Reuse [QuACK's arrival-count checks](../../quack/pipeline_checks.py) for barrier
arithmetic and [IKET](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/guides/iket_profiling.html)
for measured timings. The timeline is a model, not a reconstruction from markers.
