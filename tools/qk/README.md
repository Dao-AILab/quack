# qk — kernel development tools

Run from the checkout root. Nothing is imported by `quack` at runtime.

```bash
qk() { python -m tools.qk "$@"; }
qk --help
```

For offline use install Python ≥3.11, NumPy and `pyelftools` (for cubins).
`pip install -e '.[dev]'` in a QuACK development environment includes these.
On a laptop without CUDA you can use
`uv run --no-project --with numpy --with pyelftools python -m tools.qk --help`.
Only `pipeline --pack` additionally needs `ortools>=9.12`. CUDA workloads need
their normal runtime; for complete captures put `nvdisasm` and `cuobjdump` on
`PATH`. Run the toolkit tests with `python -m pytest -q tools/qk/tests`.

| Question | Command | What it uses |
| --- | --- | --- |
| Did generated code change? | `qk diff old new` | ELF `.text`, PTX, SASS and resource snapshots (below) |
| Which SMEM bytes and TMEM columns does this MMA use? | [sass --events](SASS.md) | Symbolic R/UR propagation, partial descriptor bits, optional bindings |
| Are these copies equivalent? | [layout](LAYOUT.md) | CuTe trace-time capture and offline bit/owner/slot enumeration |
| What contributes to register pressure? | [sass --listing](SASS.md) | Per-PC live-in plot, RAW producer PCs and loop footprints |
| When can I overwrite a stage? | [pipeline](PIPELINE.md) | Dependency and alias checks, IKET durations, Perfetto export, optional CP-SAT packing |
| Is B measurably faster? | [bench](BENCH.md) | Correctness-checked CUDA graphs, balanced paired trials, A/A and B/B controls |
| Can I shrink this numerical failure? | [numerics](NUMERICS.md) | Coordinate, padding and cancellation probes, ULP/tile diagnostics, greedy reduction |
| Can I rerun just these compiles? | [coverage](COVERAGE.md) | pytest/xdist request sets, inclusion-minimal test selection, opt-in trusted replay |

Reports are JSON on stdout. Use `qk -o out/new/reports/result.json ...` to keep
a report beside a capture. Exit 1 means a failed check (layout mismatch, pipeline
issue, numerical mismatch, failed replay, or a diff gated by `--fail-on-change`).
Exit 2 means an invocation or tool error. Each guide notes related projects.

## First use: check a layout change

```bash
# On the target GPU, compile a pinned BF16 linear, residual add and ReGLU GEMM.
# Compare a trusted git revision with the working directory, including edits.
qk diff main . --suite gemm-epi --summary

# Or keep both captures, including actual artifacts and launch information.
qk capture --source main --suite gemm-epi out/before
qk capture --suite gemm-epi out/after
qk -o out/diff.json diff out/before out/after --fail-on-change
qk -o out/regs.json sass out/after/job-0/*.sass --listing out/annotated.txt
```

`--source` accepts an existing checkout directory or a commit-ish. Commit-ish
sources run from a temporary `git archive` (no checkout/reset); use a directory
when `.git` isn't mounted, as in some GPU containers. `--suite` executes the same
[driver](examples/gemm_epi.py) on both sides, **not** an arbitrary test matrix.
It checks eager and graph outputs exactly against FP32 using small integral inputs,
queries the CUDA graph launch for dynamic shared memory and occupancy limits,
and observes three-mode position-independent copies during tracing. The layout
keys denote direction and encounter order within that direction. We compare
register ownership over the physical SMEM layout. The diff lists only mismatches;
`layouts_checked: 0` means no paired observations, not a proof of equivalence.

To capture another workload, use a fresh directory, a pinned config and `--case`
for a stable label across CuTe symbol changes. `--case` requires one file group.
The command runs in the selected source directory. Use a separate capture for
each architecture. A staged dump is not a request log: if two compiles write the
same name only the last survives, so isolate them in separate jobs.

```bash
qk capture --case softmax out/softmax -- python -m pytest -q \
  tests/test_softmax.py::test_softmax_numerical_stability -k False
qk -o out/index.json snapshot path/to/existing/dumps
qk diff before.cubin after.cubin
qk diff old-dumps/ new-dumps/ --by-name --control restored-addressing/
```

To go from a test to an isolated codegen experiment, record requests with
`coverage record --capture`, then wrap one replay in `capture`:

```bash
qk coverage record --capture out/cov -- -q tests/test_softmax.py::test_softmax_numerical_stability -k False
# For multiple requests add --sha FULL_HASH to the replay command.
qk capture --case softmax out/replayed -- python -m tools.qk coverage replay out/cov --trusted
```

Only execute trusted workloads, revisions, binaries, factories and replay archives.
Recording compiler arguments is opt-in. Do not publish private dumps or pickles.

## How to read a diff

* `snapshot()` in [snapshot.py](snapshot.py) reads a `.cubin`, `.ptx`, `.sass`,
  `.live`, dump directory or portable `snapshot.json`. Files are grouped by relative
  stem, accounting for CuTe's `.sm_100a` suffix. `--by-name` ignores worker
  subdirectories **only if** case names are unique. Explicit single files are
  paired even if renamed; compare directories to include companion files. A
  directory containing a manifest reads that frozen manifest, not changed files.
* [codegen.compare](codegen.py) matches functions by name, or by singleton within
  one case. Missing cases and functions are reported, not silently discarded.
  `text_equal` compares SHA-256 of each complete ELF code section **including
  scheduling bits and padding**. It's absent without both cubins. This excludes
  constant data and relocations. Nonzero `.nv.constantN` banks and observed launch
  resources are compared separately; equality is not a correctness or performance
  guarantee. `ptx_equal` compares raw file bytes,
  so even comments or renamed symbols count. The SASS view ignores PC/encoding
  comments, whitespace and explicit references to the enclosing function name.
  Local targets resolve to instruction indices when labels are present. Registers,
  predicates and immediates are preserved. Opcode deltas are after minus
  before. An unchanged listing need not imply unchanged instruction bytes.
* Resource pairs are `[before, after]`, `null` means unavailable. `local_ops`
  counts static LDL/STL sites, not proven spills. `peak_live` is nvdisasm's GPR
  peak from `.live`, not the separate static approximation in `qk sass`.
  `max_ctas_per_sm` is the driver occupancy limit, not measured occupancy.
  `--control` reports which ablation restored the original `.text`; it doesn't
  imply a unique cause. `--fail-on-change` exits 1 on any reported case change;
  build-environment differences are reported separately.

## Codegen survey and reuse decision

* Reuse [pyelftools](https://github.com/eliben/pyelftools) rather than hand-parse
  ELF headers. Read CUDA `.nv.info` register/frame records offline and augment
  with [NVIDIA binary utilities](https://docs.nvidia.com/cuda/cuda-binary-utilities/)
  during capture. No CUDA runtime is needed to compare saved manifests.
* [FlashAttention's sass_diff](https://github.com/Dao-AILab/flash-attention/blob/main/tools/sass_diff.py)
  is useful for human-readable normalized hunks, but per-instruction register
  normalization can conceal changes of interest here. [kerndiff](https://github.com/alityb/kerndiff)
  combines CUDA/Triton timing, PTX and Nsight Compute counters;
  [cuxray](https://pypi.org/project/cuxray/) offers offline resource and occupancy
  analysis. Neither is required to match named CuTe cases to observed layouts,
  compare exact instruction bytes and test ablation hashes together.
* Adapted the capture conventions of [dump_sass.py](../dump_sass.py) and the
  `epi-layout/out/deep-review` audit. Keep that script for quick interactive
  dumps; `qk capture` never clears an existing dump directory. The toolkit has
  no runtime dependency on other worktrees.
