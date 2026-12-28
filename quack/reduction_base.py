# Copyright (c) 2025, Wentao Guo, Ted Zadouri, Tri Dao.

import math
from typing import Type, Tuple, Optional

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Float32, const_expr

import quack.copy_utils as copy_utils
from quack.cute_dsl_utils import max_cluster_size


class ReductionBase:
    """Tiling and buffers shared by kernels that reduce over a row of ``N`` elements.

    Subclasses choose the tile: ``_num_threads`` in a CTA, ``_threads_per_row``, and
    ``cluster_n``, which is 1 unless the kernel calls ``_set_cluster_n`` to split a wide row
    over the CTAs of a cluster."""

    def __init__(
        self, dtype: Type[cutlass.Numeric], N: int, stage: int = 1, reduction_dtype=Float32
    ):
        self.dtype = dtype
        self.N = N
        self.stage = stage
        self.reduction_dtype = reduction_dtype
        self.cluster_n = 1

    def _num_threads(self) -> int:
        raise NotImplementedError()

    def _threads_per_row(self) -> int:
        raise NotImplementedError()

    def _set_cluster_n(self) -> None:
        raise NotImplementedError()

    def _cap_cluster_n(self, vecsize: int) -> None:
        """Cap ``cluster_n`` so every peer CTA owns a distinct, non-empty N-tile.

        A clustered launch splits the row across ``cluster_n`` CTAs. If
        ``threads_per_row * cluster_n`` exceeds the number of vector blocks in the
        row (``N // vecsize``), one CTA tile already spans the whole row
        (``tiler_mn[1] >= N``); local_tile then collapses every peer onto tile 0,
        so the peers re-reduce the same columns and double-count in the cluster
        reduction. Capping to ``(N // vecsize) // threads_per_row`` guarantees
        ``tiler_mn[1] < N`` whenever the resulting ``cluster_n > 1``.
        """
        max_cluster_n = max(1, (self.N // vecsize) // self._threads_per_row())
        self.cluster_n = min(self.cluster_n, max_cluster_n)

    def _get_tiled_copy(self, vecsize: int = 1):
        assert self.N % vecsize == 0, f"Input N {self.N} is not divisible by vector size {vecsize}"
        threads_per_row = self._threads_per_row()
        num_threads = self._num_threads()
        assert num_threads % cute.arch.WARP_SIZE == 0
        num_blocks_N = cute.ceil_div(self.N // vecsize, threads_per_row * self.cluster_n)
        tiler_mn = (num_threads // threads_per_row, vecsize * num_blocks_N * threads_per_row)
        tiled_copy = copy_utils.tiled_copy_2d(self.dtype, threads_per_row, num_threads, vecsize)
        return tiled_copy, tiler_mn, threads_per_row

    def _get_reduction_buffer_layout(
        self, tv_layout: cute.Layout, cluster_n: int, num_slots: Optional[int] = None
    ):
        """num_slots overrides the buffer slot count when it differs from the number
        of sync stages (e.g. several values reduced per stage through one barrier)."""
        num_warps = cute.size(tv_layout, mode=[0]) // cute.arch.WARP_SIZE
        warps_per_row = (
            num_warps
            if cute.rank(tv_layout.shape[0]) == 1
            else max(tv_layout.shape[0][0] // cute.arch.WARP_SIZE, 1)
        )
        if num_slots is None:
            num_slots = self.stage
        return cute.make_ordered_layout(
            (num_warps // warps_per_row, (warps_per_row, cluster_n), num_slots),
            order=(1, 0, 2),
        )

    def _allocate_reduction_buffer_and_mbar(
        self, smem: cutlass.memory.SmemAllocator, tv_layout: cute.Layout
    ) -> Tuple[cute.Tensor, Optional[cute.Pointer]]:
        """Single-shot (non-persistent) reduction: full barriers only. Persistent
        kernels use quack.pipeline.PipelineStasAsync instead, which also manages
        empty barriers for buffer reuse across iterations."""
        reduction_buffer = smem.allocate_tensor(
            self.reduction_dtype,
            self._get_reduction_buffer_layout(tv_layout, self.cluster_n),
            byte_alignment=8,
        )
        if const_expr(self.cluster_n > 1):
            mbar_ptr = smem.allocate_array(Int64, num_elems=self.stage)
        else:
            mbar_ptr = None
        return reduction_buffer, mbar_ptr

    @cute.jit
    def _initialize_cluster(self, tidx: Int32, mbar_ptr: cute.Pointer, num_warps: int):
        if const_expr(self.cluster_n > 1):
            if tidx < self.stage:  # Initialize full barrier
                cute.arch.mbarrier_init(mbar_ptr + tidx, 1)
            cute.arch.mbarrier_init_fence()
            # Cluster arrive after barrier init
            cute.arch.cluster_arrive_relaxed()


class TableReduction(ReductionBase):
    """A reduction that picks its tile from the row width, and its cluster from the width,
    dtype and arch. Kernels override the parts where they differ."""

    # (widest row, threads per row) in a 128-thread CTA. A row wider than the last entry
    # has a 256-thread CTA to itself.
    THREADS_PER_ROW = ((64, 8), (128, 16), (3072, 32), (6144, 64), (16384, 128))

    @classmethod
    def _threads_per_row_for(cls, N: int) -> int:
        return next((threads for limit, threads in cls.THREADS_PER_ROW if N <= limit), 256)

    @classmethod
    def _num_threads_for(cls, N: int) -> int:
        return 128 if N <= cls.THREADS_PER_ROW[-1][0] else 256

    @staticmethod
    def _max_single_cta_n(arch_major: int, dtype_width: int) -> int:
        """Widest row that one CTA reduces by itself. SM12x has 99 KB of shared memory, so
        fp32 rows are split as early as 16-bit ones there."""
        return 16 * 1024 if dtype_width == 16 or arch_major == 12 else 32 * 1024

    @classmethod
    def _compute_cluster_n(cls, arch_major: int, dtype_width: int, N: int) -> int:
        """Smallest power of two of CTAs with at most ``_max_single_cta_n`` elements each, up
        to the largest cluster of the arch (1 on SM8x, which has none)."""
        cluster_n = 1 << ((N - 1) // cls._max_single_cta_n(arch_major, dtype_width)).bit_length()
        return min(cluster_n, max_cluster_size(arch_major))

    def _threads_per_row(self):
        return self._threads_per_row_for(self.N)

    def _num_threads(self):
        return self._num_threads_for(self.N)

    def _set_cluster_n(self):
        arch = cutlass.base_dsl.BaseDSL._get_dsl().get_arch_enum()
        self.cluster_n = self._compute_cluster_n(arch.major, self.dtype.width, self.N)


def online_softmax_smem_bytes(num_threads: int, cluster_n: int) -> int:
    # One packed (max, sum) per warp and peer CTA, and a barrier when clustered.
    return (num_threads // 32) * cluster_n * 8 + (8 if cluster_n > 1 else 0)


def online_softmax_hint(num_threads: int, cluster_n: int, *, tile_bytes: int = 0) -> dict:
    """Target 768 threads/SM (80 registers/thread) if the CTAs fit in shared memory."""
    occupancy = 768 // num_threads
    # Match CuTe's automatic carveout without querying a live GPU in async
    # compile workers. CUDA reserves 1 KiB per CTA; capacity excludes one.
    smem_per_cta = tile_bytes + online_softmax_smem_bytes(num_threads, cluster_n) + 1024
    smem_per_sm = cutlass.memory.get_smem_capacity_in_bytes() + 1024
    carveout = math.ceil(100 * occupancy * smem_per_cta / smem_per_sm)
    if carveout > 100:
        return {}
    return dict(min_blocks_per_mp=occupancy, preferred_smem_carveout=carveout)
