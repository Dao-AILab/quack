# How QuACK organizes GEMM kernels

SM90 and SM120 use different matrix multiply-accumulate (MMA) instructions but
share one kernel loop. SM100 and SM120 both support block scaling but use
different loops. **What determines the kernel family is who owns each tile and
when its storage can be reused.**

For example, on SM90 and SM120 the threads that accumulate a product also run
its epilogue. They can read the result from their own registers. On SM100, an
MMA warp produces the result in tensor memory (TMEM) and other warps read it.
Those warps must tell the producer when it can overwrite the result. Swapping
out the MMA instruction alone wouldn't introduce that handoff.

This guide covers the kernel side of the [GEMM interface](gemm_interface_design.md).
The examples use **CTA** for a thread block, **SMEM** for its shared memory and
**TMA** for the Tensor Memory Accelerator that copies tiles between global memory
and SMEM. A *stage* is one reusable slot in a pipeline. To understand a schedule,
ask who fills each stage, who waits for it and who releases it.

## Where the code is shared

```text
GemmBase
├── GemmSm80                         non-TMA path (not yet implemented)
└── GemmTmaBase
    ├── GemmSm100                    TMEM accumulators (SM10x and SM110)
    └── GemmRegAccTmaBase            register accumulators
        ├── GemmSm90                 asynchronous warpgroup MMA
        └── GemmSm120                synchronous warp MMA
```

The classes in [`gemm_kernel/`](../quack/gemm_kernel/) cover more than the K
loop. The launch must reserve space for the same stages the device code will
use, and the epilogue may be the last reader of a stage the next iteration
needs. Keeping those decisions together lets each base class make a specific
set of assumptions:

- [`GemmBase`](../quack/gemm_kernel/base.py) defines how to interpret operands,
  schedule work and visit the result. The epilogue asks for one accumulator
  subtile at a time, so it needn't know where the accumulator lives.
- [`GemmTmaBase`](../quack/gemm_kernel/tma.py) builds descriptors and pipelines.
  It can implement a transfer without deciding which warps participate in it.
  For instance, a scheduler barrier needs an arrival count, but only the kernel
  knows whether an extra warp is loading C or prefetching gather indices.
- [`GemmRegAccTmaBase`](../quack/gemm_kernel/reg_acc.py) owns a complete launch
  and device loop. The producer warps load operands, and the consumer warpgroups
  compute and store results. SM90 and SM120 agree on how to assign work to those
  groups, advance the pipelines and run the epilogue.

This makes SM90 and SM120 siblings. Neither needs to accept the other's MMA
formats or inherit its register budget. Likewise, [SM80](../quack/gemm_kernel/sm80.py)
shares operand conventions but has no TMA. Its class currently stops before launch.

## Why SM100 has its own loop

In [`GemmSm100`](../quack/gemm_kernel/sm100.py), the MMA warp can start a tile
while the epilogue warps are still reading the previous result. A separate
accumulator pipeline tracks their progress. With a two-CTA MMA instruction,
epilogue warps in **both** CTAs must signal the leader before it can reclaim
the stage. Counting only the local readers would allow a write to race a
remote read.

Even the meaning of “finished reading” depends on how the kernel uses TMEM.
For example, one block-scaled schedule alternates the accumulator between two
halves of TMEM. The next tile's scales will overwrite only the first columns
of the current result. The epilogue can release the stage as soon as it has
read past those columns, then keep reading the rest while the next MMA starts.
A generic release at the end of the epilogue would serialize that work.

In a [launch with fallback clusters](../tests/test_gemm_fallback_cluster.py),
some clusters may get the preferred shape while others get a smaller one.
Each cluster must use matching load descriptors, multicast masks and barrier
counts. Otherwise a warp can wait for a CTA that doesn't exist. The TMA base
builds the pipeline; SM100 selects the participants for the granted shape.

## How a tile moves through the register kernel

The producer warps fill a ring of A/B stages. The first load warp also
distributes work tiles. Before filling a stage, the producer waits for the
previous consumer to release it. The consumer waits for the data, uses it for
MMA and releases the stage once it no longer needs the operands in SMEM.
Releasing early can let a copy overwrite a live operand. Missing a release
can stall the producer the next time it wraps around the ring.

The shared loop delegates two operations to the architecture class:

1. `_init_mma_state` runs once in the consumer code, before the work-tile loop.
   It returns the accumulator and a tuple of fragments, copy views and callables.
   Only the architecture that builds that tuple needs to unpack it. CuTe traces
   these choices at compile time; the tuple isn't a runtime dispatch object.
2. `_mma_tile` consumes the assigned range of K tiles, advances the A/B read state
   by exactly that count and leaves a complete accumulator for the epilogue.
   An empty range contributes zero. The method also owns the MMA handoff in
   pingpong mode.

In **cooperative** mode the consumer warps work on the same tile. In **pingpong**
mode two warpgroups alternate tiles. One can issue MMA while the other runs its
epilogue. They pass two separate permissions to each other:

- **Start issuing MMA.** [SM90](../quack/gemm_kernel/sm90.py) can signal after
  issuing its last WGMMA, before waiting for outstanding results. Waiting until
  `_mma_tile` returns would leave the peer idle during that drain.
  [SM120](../quack/gemm_kernel/sm120.py) clears its registers before waiting for
  its turn and signals after its synchronous warp MMAs. This is why the leaf
  controls both the wait and the signal, even on a tile with no MMA work.
- **Reuse the epilogue buffers.** The two groups have private registers but
  share the C/D buffers in SMEM. A TMA store can still be reading a buffer after
  the issuing warp has moved on. The shared loop drains these stores before
  handing the buffers to the peer.

### Why a warpgroup sometimes reads its peer's work record

Each warpgroup must find its next A/B stage even though the producer loads
tiles for **both** groups. With fixed K, no split-K and software scheduling,
a group can skip the peer's record and advance by a known count. That count
comes from B: a transform can pack A into a buffer whose second dimension
no longer represents logical K.

With ragged K or split-K the peer may consume a different number of stages.
Both groups then read every record and account for the peer's work. Cluster
Launch Control (CLC) also requires this path: its slots contain hardware
responses, not software tile records. The distinction matters at termination.
The software skip protocol writes an extra invalid record for the trailing
group. A CTA with no initial work under CLC may issue no query at all, so
waiting for a response in that case would hang.

## Why split-K wraps the accumulator load

Suppose `D = relu(A @ B + C)`, with two K tiles and five splits. The
[scheduler](../quack/tile_scheduler.py) assigns K-tile counts `[1, 1, 0, 0, 0]`.
For in-kernel `SERIAL` and `PARALLEL` reduction, the last split by **index**
finalizes D. It has no multiplies to do in this example.

| Split | A/B stages consumed | Responsibility |
|---|---:|---|
| 0, 1 | 1 each | Commit a partial sum and signal completion. |
| 2, 3 | 0 | Contribute zero and still signal completion. |
| 4 | 0 | Finalize: combine all four commits and apply the epilogue with C. |

Skipping empty splits would lose the output or leave a waiter blocked. Loading
C for every split would also be wrong: only the finalizer consumes C stages.
The load warps, MMA warps and pingpong bookkeeping all get their K range from
`get_split_k_tile_range`. They count C stages separately: only split 4 needs
them, even though its A/B count is zero.

`GemmBase.epilogue_split_k` wraps `load_acc_subtile` so the finalizer sees the
completed sum. The ordinary epilogue then adds C once and applies ReLU **after**
the sum. A statistics prepass sees that same sum. On SM100 the prepass requests
`no_release=True`, since the store pass still needs to read TMEM. On register
kernels the same request requires no extra synchronization.

An empty split also bypasses the normal A/B wait. With Programmatic Dependent
Launch, that wait can be the consumer's only ordering guarantee against a
predecessor kernel. The [PDL rules](pdl_wait_design.md) explain when an explicit
wait is needed. [Separate reduction](gemm_interface_design.md#split-k) uses a
different protocol: each split writes raw partials and a second kernel finalizes.
That reducer doesn't support block-scaled inputs.

## What belongs to a layout, not a schedule

**Sequence bounds.** In a packed ragged-M matrix, the row after one sequence
can be a valid row of the next. A plain offset into the matrix therefore does
not protect a load that crosses the boundary. `GemmTmaBase._tma_view` gives the
variable axis a [ragged descriptor](../quack/copy_utils.py), and
[`VarlenManager`](../quack/varlen_utils.py) positions each sequence against its
bound. Epilogue matrices always use ragged descriptors so overhanging loads read
zero and stores drop the excess; on SM90 `varlen_m`, generated `@gemm_epilogue`
kernels without active M-folding reductions omit the ragged wrapper on `A` and
use a plain 2D `domain_offset` instead (hand-written epilogue classes retain
ragged `A` unless `_epi_ops_complete = True`). The ragged axis can't be the
contiguous one, which is why a residual C with variable M must have unit stride
along N. Gathered A uses indices instead, and scale buffers have their own
padded offsets.

**Block scales.** SM100 and SM120 can read the same packed scale bytes.
[`blocked_sf_view`](../quack/blockscaled/layout.py) reconstructs one operand's
logical scale coordinates from its strides and a layout atom supplied by the
consumer. The atom describes how a small block of scales repeats and broadcasts
over the values it scales. SM100 copies scales from SMEM into TMEM; SM120 loads
them into registers. Sharing the coordinate calculation doesn't require sharing
the copies or the lifetime of those registers.

Consider MXFP8 with `K = 96`. Each row needs three scales, one per 32 values,
but the last scale atom contains four slots. TMA zero-fills the missing **values**;
the fourth **scale** is still in bounds and may encode NaN. Multiplying zero by
that scale can poison the whole result. SM100 skips wholly padded MMA instructions.
SM120 replaces the corresponding scale bytes with finite values in registers so
it can issue the warp MMAs without branching around a large live accumulator.
Neither technique discards a partially valid instruction: any padding scales
it consumes must be finite.

## How specialization fits around the schedule

The [frontend](../quack/epilogue/frontend.py) selects an architecture class
from `_SM_BASE` and combines it with an epilogue mixin at specialization time.
The class selects a schedule, not an exact device: SM10x and SM110 both map to
`GemmSm100`. An instruction available on only one target must be gated on the
actual compile target, not on `GemmSm100.arch`.

An epilogue can also pass a `kernel_mixin`, which goes in front of both. For
[symmetric GEMM](../quack/gemm_symmetric.py), a
[decorated epilogue](gemm_interface_design.md#writing-an-epilogue) with a mixin,
the generated class is equivalent to:

```python
class SymmetricSm90(SymmetricKernelMixin, _EpiModMixinBase, GemmSm90):
    pass
```

The mixin comes first so it can select triangular traversal and call
`super().rotate_batch_last(...)` before deriving a transposed view of D. The
normal epilogue can now mirror off-diagonal tiles without a second output
argument or a symmetric variant of the MMA loop. An
[A transform](../quack/operand_transform/transform.py) is a separate object:
it can change how a packed operand becomes an MMA fragment independently of
what happens to the result.

These choices are independent in the API, but they compete for the same hardware
resources. For example, the register kernels size their pipelines in this order:

1. The architecture chooses default register budgets. A transform can then
   adjust them and the target number of resident CTAs.
2. The kernel resolves the MMA layout, SMEM storage types and epilogue tile.
   A packed FP4 operand that TMA expands to a byte per element needs twice the
   SMEM its global storage size would suggest.
3. The [active epilogue operations](../quack/epilogue/mixin.py) report their
   SMEM needs. The kernel budgets space for them and fits A/B stages, including
   any scales and auxiliary data, into the remaining per-CTA capacity.

When adding an instruction, start in the architecture class. If it can consume
the assigned stages and release them at the existing handoffs, the shared loop
needn't change. If it introduces a new reader or a different buffer lifetime,
work out the new schedule before trying to reuse that loop.

Test the boundary that changed. For scheduling, include
[empty final splits](../tests/test_gemm_split_k.py) and
[grids with idle CTAs](../tests/test_linear_varlen_k.py). For scale layouts,
use [pitched buffers](../tests/test_gemm_sm100_blockscaled.py) and
[poisoned padding](../tests/test_gemm_sm120_mxfp8.py). A numerical match on a
full tile won't exercise either failure mode.
