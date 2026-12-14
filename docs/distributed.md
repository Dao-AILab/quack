# Distributed operators (Remora)

Multi-GPU fused kernels composed from QuACK's GEMMs. Each communication collective (all-gather, reduce-scatter,
all-reduce, MoE dispatch and combine) is a distributed operator that attaches to the persistent GEMM through
four hooks and inherits its speed, data formats (bf16, mxfp8, nvfp4) and epilogue fusion (SwiGLU, RMSNorm, ...),
on Hopper and Blackwell GPUs.

## Usage

A GEMM call becomes the fused multi-GPU kernel by adding two arguments. Single GPU, then GEMM + reduce-scatter
with each rank holding a K shard of `A` and `B`:

```python
gemm(A, B, D, None, None, tile_M, tile_N, 1, 1)

rs = ReduceScatterRunner(M, N, torch.bfloat16, tile_M, tile_N)  # once: owns the symmetric buffers
gemm(A, B, rs.d, None, None, tile_M, tile_N, 1, 1,
     dist_op=rs.op, dist_op_args=rs.prepare())                  # rs.d: this rank's M slab of the sum
```

The data format and the epilogue stay the GEMM's own arguments, so a call that already has them gains the same
two. An mxfp8 GEMM with a fused residual and RMSNorm statistic, single GPU and then with the reduce-scatter:

```python
mod = sq_reduce_mod(has_c=True, has_rowvec=True, has_aux=False)

mod.gemm(A.qdata, B.qdata, D, C, epi_args=epi_args, SFA=A.scale, SFB=B.scale, ...)

mod.gemm(A.qdata, B.qdata, rs.d, C, epi_args=epi_args, SFA=A.scale, SFB=B.scale, ...,
         dist_op=rs.op, dist_op_args=rs.prepare())
```

Every operator follows this pattern: a runner is built once and owns the operator's buffers, `prepare()` is
called per GEMM and returns that call's arguments. All-gather's `prepare(a_shard)` is a context manager that
also yields the gathered operand the GEMM reads.

## Operators

The operators live in `quack/distributed/`. Each benchmark (`benchmarks/`) runs the base bf16 fused kernel next
to its NCCL baseline; the tests (`tests/`) cover the supported formats and epilogues:

| Operator | Runner | Benchmark | Tests |
|---|---|---|---|
| all-gather + GEMM | `AllGatherRunner`, `BlockScaledAllGatherRunner` | `benchmark_all_gather_gemm.py`, `benchmark_blockscaled_all_gather_gemm.py` | `test_distributed_gemm.py`, `test_blockscaled_distributed_gemm.py` |
| GEMM + reduce-scatter | `ReduceScatterRunner` | `benchmark_gemm_reduce_scatter.py` | `test_reduce_scatter_gemm.py` |
| GEMM + all-reduce | `AllReduceRunner` (two-shot), `AllReduceOneShotRunner` | `benchmark_gemm_all_reduce.py` | `test_all_reduce_gemm.py`, `test_all_reduce_lamport_gemm.py` |
| MoE dispatch + combine | `DispatchRunner`, `CombineRunner` | `benchmark_moe.py` | `test_gemm_dispatch.py`, `test_gemm_combine.py`, `test_moe_backward.py` |

## Examples

One rank per GPU, from the repository root:

```bash
torchrun --nproc_per_node=8 examples/example_gemm_reduce_scatter.py  # TP: mxfp8 GEMM + reduce-scatter + RMSNorm
torchrun --nproc_per_node=8 examples/example_dispatch_fc1.py         # EP: nvfp4 MoE dispatch + FC1 + ReLU^2
```

## Writing an operator

An operator is a `DistOp` (`quack/gemm_base.py`). It owns four hooks; the GEMM keeps the mainloop, the epilogue
and the staging of the store.

| Hook | Where it runs | What the operator does |
|---|---|---|
| `wait_tile` | load warp, per tile | waits for the tile's input to arrive (all-gather) |
| `store_tile` | epilogue warps, per tile | where the staged tile is stored |
| `signal_tile` | epilogue warps, per tile | tells the other ranks the tile is published |
| `comm_warps` | the operator's own warps | sums the tile across ranks, then runs the GEMM's epilogue |
