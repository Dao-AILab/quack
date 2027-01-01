# Reading a kernel from SASS

`qk sass` analyzes saved **text** on the CPU; it doesn't need a GPU, cubin,
CUDA installation or kernel inputs. Use `cuobjdump -sass` or ordinary
`nvdisasm` output with `/*hex PC*/ instruction ;` lines.

```sh
python -m tools.qk -o report.json sass dump.sass --function gemm --listing annotated.txt
python -m tools.qk sass dump.sass --events --bind UR27=0
```

`--listing` writes a plain-text listing with decoded operands; without `--events`,
it also shows live-in counts and a GPR bar relative to the function peak.
`--function` is a case-sensitive substring. Each `Function :` or `.text.NAME`
section gets an independent result in `functions`, even for duplicate names.
PCs and byte counts in JSON are integers. No match is an error. For a diff,
`tools.qk.sass.instructions(text)` returns ordered strings including guards
and operands but not PC comments, semicolons or encodings.

```python
from pathlib import Path
from tools.qk.sass import analyze

text = Path("dump.sass").read_text()
for fn in analyze(text)["functions"]:
    print(fn["name"], fn["peak_live"])
    for loop in sorted(fn["loops"], key=lambda x: -x["bytes"])[:3]:
        print(hex(loop["start"]), loop["bytes"], loop["ops"])
    for row in fn["instructions"]:
        if "mma" in row:
            print(hex(row["pc"]), row["mma"], row["memory"], row["raw"])
```

## Reading the result

- `loops` are **candidate** hot regions, not measured execution counts. Each
  direct backward branch contributes `[start, end)` including the 16-byte
  branch. Nested and overlapping spans count separately. Tail self-branches
  are excluded. `ops` counts base mnemonics. `local_memory_ops` counts
  LDL/STL sites, not proven spills.
- `reads`/`writes` are register names. `raw` maps each read to possible producer
  PCs (read-after-write), including loop-carried producers. Empty lists mean no
  local producer found. The backward traversal marks a register live up to a
  definite write. `live_in` counts live R, UR, P and UP registers immediately
  before a PC; `peak_live` is the maximum per class, not allocated registers
  or occupancy. Predicated writes generally preserve the old producer too.
- `values` are candidate results **if executed**, not an execution trace.
  `guard` reports a predicate value/expression. `?R2` denotes an unresolved
  input; `?R2@0x40` is an opaque result at PC 0x40. Long expressions are
  abbreviated without discarding known bits. `null` means a number could not
  be proved. A dynamic instruction descriptor can still have known M and N.
- `--events` (Python: `events=True`) replaces the instruction listing and
  statistics with `events` in program order. `wait` includes phase checks,
  explicit waits, DEPBAR and syncs; `commit` includes UTCBAR and arrivals.
  `memory` identifies operands by zero-based index, address expression and
  value. For `gdesc`, `smem_bytes` is `(low_word & 0x3fff) << 4`, **not**
  adjusted for a presumed CTA window. `tmem.column` is the low 16 bits.
  For Blackwell UTC* MMA, `mma` includes CTA count, accumulation predicate,
  instruction descriptor, M/N, and A/B major bits (0 = K, 1 = MN); see
  [CUTLASS descriptor definitions](https://github.com/NVIDIA/cutlass/blob/main/include/cute/arch/mma_sm100_desc.hpp).
  Do not assume a K or data format from these fields alone.

### Resolving a stage index

On the `mxfp4.k64_1cta.sass` capture, at PC `0x2160` the first `gdesc` is
`((?UR27<<10)+0x10c80)`. `--bind UR27=0` resolves `smem_bytes` to 51,200;
`--bind UR27=1` gives 67,584. These are **hypotheses**, not inferred iterations.
Repeat `--bind REG=INT` or pass `bindings={"UR27": 0}`. Values are unsigned
32-bit integers (predicates: 0 or 1). Bindings apply at every free input use
of that name, including loop-carried reads, across matching functions.
They don't replace computed results, including opaque loads and partial
values. Check `assumptions[REG].use_pcs`: the compiler may reuse the same
register for unrelated roles. An empty list means no use was bound.

## Limits

This is a static approximation for recent SASS, not a simulator or scheduler.
The graph follows direct numeric/label branches, exits and annotated BRX
target lists. Conditional edges aren't pruned by predicate values. Calls,
unresolved targets (`unresolved_control`), divergence/reconvergence, indirect
jumps and multiple entry points can leave missing or spurious paths. Loop
values are not unrolled. Instruction counts include dead/padding code.

The evaluator covers common 32-bit MOV, special-register reads, adds, LEA,
IMAD, shift, LOP3, compare and select forms. It does not model memory contents,
lanes, carry chains, 64-bit arithmetic beyond selected low halves, or FP math.
Unknown opcodes with operands (`unknown_ops`) normally read all explicit
registers and weakly clobber a possible first destination. Implicit groups are
expanded for common widths, descriptor pairs, LDTM/STTM, LDSM/STSM, HMMA.16816,
QMMA.16832.F32 and some GMMA forms, not every ISA variant or TMA tuple.
Explicit `.64` addresses stay unknown: a known low word isn't a pointer.
No memory alias edges,
scoreboard control-bit decoding, WAR/WAW hazards or timing claims. Cross-check
pressure with `nvdisasm -plr` when the cubin is available.

## Related tools and reuse decision

- [ptx-sass-simulator](https://github.com/Ubospica/ptx-sass-simulator) executes
  Blackwell SASS numerically with NumPy, launch parameters and memory; unsupported
  instructions error. [Accel-Sim](https://github.com/accel-sim/accel-sim-framework)
  replays captured SASS traces for performance simulation. Neither fits symbolic
  analysis from text alone.
- [nvdisasm](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html#nvdisasm-life-ranges)
  offers CFG and register life ranges from a binary. [sasskit](https://github.com/kacper-daftcode/sasskit)
  includes hot-loop extraction and symbolic register allocation for rewriting;
  symbolic register names are different from computing descriptor **values**.
  [CuAssembler](https://github.com/cloudcores/CuAssembler) targets assembly
  and encoding. None is imported or vendored here.
- Local references: `tools/sass/sm90asm` (CuAssembler patcher and block-local
  RAW stall miner), `AI/cudnn_bwd/decode_mma.py` (straight-line descriptor
  evaluation) and `AI/bwm-icache/sass_loops.py` (backedge footprints) in sibling
  worktrees. Reuse the footprint and descriptor conventions, not their scripts:
  one small standard-library parser and shared flow analysis keep the diff,
  liveness and symbolic views consistent without machine-specific paths.
