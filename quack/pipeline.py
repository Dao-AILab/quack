# Copyright (c) 2025-2026, Tri Dao.

from contextlib import nullcontext
from typing import Optional
from dataclasses import dataclass

import cutlass.cute as cute
from cutlass import Boolean, Int32, const_expr
from cutlass.cutlass_dsl import if_generate, and_, dsl_user_op
from cutlass.cute.typing import Pointer
from cutlass.experimental import primitives as prims
from cutlass.pipeline import PipelineState
from cutlass.pipeline import Agent, CooperativeGroup, PipelineOp
from cutlass.pipeline import agent_sync, alloc_reserved_mbarrier
from cutlass.pipeline import NamedBarrier as NamedBarrierOg
from cutlass.pipeline import PipelineAsync as PipelineAsyncOg
from cutlass.pipeline import PipelineCpAsync as PipelineCpAsyncOg
from cutlass.pipeline import PipelineTmaAsync as PipelineTmaAsyncOg
from cutlass.pipeline import PipelineTmaStore as PipelineTmaStoreOg
from cutlass.pipeline import PipelineTmaUmma as PipelineTmaUmmaOg
from cutlass.pipeline import PipelineUmmaAsync as PipelineUmmaAsyncOg
from cutlass.pipeline import PipelineAsyncUmma as PipelineAsyncUmmaOg

from quack.sync.mbarrier import (
    ClusterProxy,
    _validate_cluster_proxy,
    fence_sync_restrict,
    mbarrier_arrive_release_cluster,
    mbarrier_wait_cluster,
)


# ── Shared helpers ───────────────────────────────────────────────────────────


def _override_create(parent_cls, child_cls):
    """Create a static factory that constructs parent_cls then re-classes to child_cls."""

    @staticmethod
    def create(*args, **kwargs):
        obj = parent_cls.create(*args, **kwargs)
        # Can't assign to __class__ directly since the dataclass is frozen
        object.__setattr__(obj, "__class__", child_cls)
        return obj

    return create


def _make_state(index: Int32, phase: Int32) -> PipelineState:
    """Construct a PipelineState from index and phase (count/stages unused by callers)."""
    return PipelineState(stages=0, count=Int32(0), index=index, phase=phase)


def _call_with_elect_one(parent_method, self, state, elect_one, syncwarp, loc, ip):
    """Optionally wrap a parent pipeline method call in sync_warp + elect_one."""
    if const_expr(elect_one):
        if const_expr(syncwarp):
            cute.arch.sync_warp()
        with cute.arch.elect_one():
            parent_method(self, state, loc=loc, ip=ip)
    else:
        parent_method(self, state, loc=loc, ip=ip)


# ── Mixin: _w_index / _w_index_phase variants ───────────────────────────────


class _PipelineIndexPhaseMixin:
    """Mixin providing _w_index_phase / _w_index methods that delegate to PipelineState-based parents.

    Used by downstream kernels (e.g. flash-attention, mamba-cute) that track stage index
    and phase explicitly rather than via a PipelineState object.
    """

    @dsl_user_op
    def producer_acquire_w_index_phase(
        self,
        index: Int32,
        phase: Int32,
        try_acquire_token: Optional[Boolean] = None,
        *,
        loc=None,
        ip=None,
    ):
        state = _make_state(index, phase)
        self.producer_acquire(state, try_acquire_token, loc=loc, ip=ip)

    @dsl_user_op
    def producer_commit_w_index(self, index: Int32, *, loc=None, ip=None):
        state = _make_state(index, Int32(0))
        self.producer_commit(state, loc=loc, ip=ip)

    @dsl_user_op
    def consumer_wait_w_index_phase(
        self,
        index: Int32,
        phase: Int32,
        try_wait_token: Optional[Boolean] = None,
        *,
        loc=None,
        ip=None,
    ):
        state = _make_state(index, phase)
        self.consumer_wait(state, try_wait_token, loc=loc, ip=ip)

    @dsl_user_op
    def consumer_release_w_index(self, index: Int32, *, loc=None, ip=None):
        state = _make_state(index, Int32(0))
        self.consumer_release(state, loc=loc, ip=ip)


# ── NamedBarrier ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class NamedBarrier(NamedBarrierOg):
    """NamedBarrier with indexed arrive / arrive_and_wait (used by flash-attention)."""

    @dsl_user_op
    def arrive_w_index(self, index: Int32, *, loc=None, ip=None) -> None:
        """
        The aligned flavor of arrive is used when all threads in the CTA will execute the
        same instruction. See PTX documentation.
        """
        cute.arch.barrier_arrive(
            barrier_id=self.barrier_id + index,
            number_of_threads=self.num_threads,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def arrive_and_wait_w_index(self, index: Int32, *, loc=None, ip=None) -> None:
        cute.arch.barrier(
            barrier_id=self.barrier_id + index,
            number_of_threads=self.num_threads,
            loc=loc,
            ip=ip,
        )


# ── PipelineAsync ────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class PipelineAsync(_PipelineIndexPhaseMixin, PipelineAsyncOg):
    """
    PipelineAsync with optional elect_one for producer_commit and consumer_release.

    When elect_one_*=True (set at create time), only one elected thread per warp
    signals the barrier arrive. This is useful when the mask count is set to 1 per warp.

    Args (to create):
        elect_one_commit: If True, only elected thread signals producer_commit.
        syncwarp_before_commit: If True (default), issue syncwarp before elect_one.
        elect_one_release: If True, only elected thread signals consumer_release.
        syncwarp_before_release: If True (default), issue syncwarp before elect_one.
            Set syncwarp to False when threads are already converged (e.g. after wgmma wait_group).
    """

    _elect_one_commit: bool = False
    _syncwarp_before_commit: bool = True
    _elect_one_release: bool = False
    _syncwarp_before_release: bool = True

    @staticmethod
    def create(
        *args,
        elect_one_commit: bool = False,
        syncwarp_before_commit: bool = True,
        elect_one_release: bool = False,
        syncwarp_before_release: bool = True,
        **kwargs,
    ):
        obj = PipelineAsyncOg.create(*args, **kwargs)
        object.__setattr__(obj, "__class__", PipelineAsync)
        object.__setattr__(obj, "_elect_one_commit", elect_one_commit)
        object.__setattr__(obj, "_syncwarp_before_commit", syncwarp_before_commit)
        object.__setattr__(obj, "_elect_one_release", elect_one_release)
        object.__setattr__(obj, "_syncwarp_before_release", syncwarp_before_release)
        return obj

    @dsl_user_op
    def producer_commit(self, state: PipelineState, *, loc=None, ip=None):
        _call_with_elect_one(
            PipelineAsyncOg.producer_commit,
            self,
            state,
            self._elect_one_commit,
            self._syncwarp_before_commit,
            loc,
            ip,
        )

    @dsl_user_op
    def consumer_release(self, state: PipelineState, *, loc=None, ip=None):
        _call_with_elect_one(
            PipelineAsyncOg.consumer_release,
            self,
            state,
            self._elect_one_release,
            self._syncwarp_before_release,
            loc,
            ip,
        )


# ── PipelineClusterAsync ─────────────────────────────────────────────────────


@dataclass(frozen=True)
class PipelineClusterAsync(PipelineAsync):
    """1-to-N cluster broadcast pipeline (e.g. TileScheduler STAS or multicast CLC).

    One producer CTA broadcasts into every peer CTA's local smem via transaction-armed
    barriers (STAS or multicast CLC), and consumers across all CTAs in the cluster
    release the producer CTA's empty barrier (at rank ``consumer_mask``).

    Uses cluster-scope restricted shared-memory fences + relaxed cluster mbarrier ops
    (``quack.sync.mbarrier``) instead of ``PipelineAsync``'s CTA-scope ops:

    - ``proxy="generic"``: STAS broadcast (generic-proxy writer & reader) — generic
      shared::cluster acquire/release on both full and empty barriers.
    - ``proxy="async"``: multicast CLC (async-proxy writer, generic-proxy reader) —
      generic shared::cluster acquire on full wait, and directed async::generic proxy
      release/acquire on the empty (WAR) handoff.
    """

    _proxy: ClusterProxy = "generic"

    @staticmethod
    def create(
        *args,
        proxy: ClusterProxy = "generic",
        elect_one_release: bool = False,
        **kwargs,
    ):
        _validate_cluster_proxy(proxy)
        # PipelineAsyncOg.create(defer_sync=False) only syncs at CTA scope;
        # cluster pipelines need a cluster barrier after mbarrier init.
        caller_defer_sync = kwargs.get("defer_sync", False)
        if not caller_defer_sync:
            kwargs = {**kwargs, "defer_sync": True}
        obj = PipelineAsyncOg.create(*args, **kwargs)
        if obj.consumer_mask is None:
            raise ValueError(
                "PipelineClusterAsync requires consumer_mask (target CTA rank in cluster)"
            )
        if not caller_defer_sync:
            cute.arch.mbarrier_init_fence()
            agent_sync(Agent.ThreadBlockCluster, is_relaxed=True)
        object.__setattr__(obj, "__class__", PipelineClusterAsync)
        object.__setattr__(obj, "_elect_one_commit", False)
        object.__setattr__(obj, "_syncwarp_before_commit", True)
        object.__setattr__(obj, "_elect_one_release", elect_one_release)
        object.__setattr__(obj, "_syncwarp_before_release", True)
        object.__setattr__(obj, "_proxy", proxy)
        return obj

    @dsl_user_op
    def producer_acquire(
        self,
        state: PipelineState,
        try_acquire_token: Optional[Boolean] = None,
        *,
        loc=None,
        ip=None,
    ):
        assert try_acquire_token is None, (
            "CTA-scope try_acquire_token cannot skip cluster-scope acquire"
        )
        mbarrier_wait_cluster(
            self.sync_object_empty.get_barrier(state.index, loc=loc, ip=ip),
            state.phase,
            proxy=self._proxy,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def producer_commit(self, state: PipelineState, *, loc=None, ip=None):
        raise NotImplementedError(
            "PipelineClusterAsync commits via transaction-armed STAS/CLC "
            "(mbarrier_arrive_and_expect_tx_cluster), not producer_commit"
        )

    @dsl_user_op
    def consumer_wait(
        self,
        state: PipelineState,
        try_wait_token: Optional[Boolean] = None,
        *,
        loc=None,
        ip=None,
    ):
        assert try_wait_token is None, "CTA-scope try_wait_token cannot skip cluster-scope acquire"
        # Consumer reads local smem in the generic proxy (for both STAS and CLC),
        # so full-barrier RAW acquire is always generic-proxy shared::cluster.
        mbarrier_wait_cluster(
            self.sync_object_full.get_barrier(state.index, loc=loc, ip=ip),
            state.phase,
            proxy="generic",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def consumer_release(self, state: PipelineState, *, loc=None, ip=None):
        with ip if ip is not None else nullcontext():
            empty_bar = self.sync_object_empty.get_barrier(state.index, loc=loc)
            if const_expr(self._elect_one_release):
                # Always sync_warp before an elected cluster release: non-elected lanes'
                # smem reads need a warp-wide memory-ordering edge before the elected
                # lane's release fence and remote arrive (convergence alone is insufficient).
                cute.arch.sync_warp(loc=loc)
                fence_sync_restrict(prims.MemOrder.RELEASE, self._proxy, loc=loc)
                with cute.arch.elect_one(loc=loc):
                    mbarrier_arrive_release_cluster(
                        empty_bar,
                        self.consumer_mask,
                        proxy=self._proxy,
                        fence=False,
                        loc=loc,
                    )
            else:
                mbarrier_arrive_release_cluster(
                    empty_bar,
                    self.consumer_mask,
                    proxy=self._proxy,
                    loc=loc,
                )

    @dsl_user_op
    def producer_tail(self, state: PipelineState, *, loc=None, ip=None):
        for _ in range(self.num_stages):
            self.producer_acquire(state, loc=loc, ip=ip)
            state.advance(loc=loc, ip=ip)


# ── PipelineCpAsync ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class PipelineCpAsync(_PipelineIndexPhaseMixin, PipelineCpAsyncOg):
    _elect_one_release: bool = False
    _syncwarp_before_release: bool = True

    @staticmethod
    def create(
        *args,
        barrier_storage: Optional[cute.Pointer] = None,
        elect_one_release: bool = False,
        syncwarp_before_release: bool = True,
        **kwargs,
    ):
        obj = PipelineCpAsyncOg.create(*args, barrier_storage=barrier_storage, **kwargs)
        object.__setattr__(obj, "__class__", PipelineCpAsync)
        object.__setattr__(obj, "_elect_one_release", elect_one_release)
        object.__setattr__(obj, "_syncwarp_before_release", syncwarp_before_release)
        return obj

    @dsl_user_op
    def consumer_release(self, state: PipelineState, *, loc=None, ip=None):
        _call_with_elect_one(
            PipelineCpAsyncOg.consumer_release,
            self,
            state,
            self._elect_one_release,
            self._syncwarp_before_release,
            loc,
            ip,
        )


# ── PipelineTmaAsync ────────────────────────────────────────────────────────


@dataclass(frozen=True)
class PipelineTmaAsync(_PipelineIndexPhaseMixin, PipelineTmaAsyncOg):
    """PipelineTmaAsync with expected_tx plus optional elected consumer release."""

    _elect_one_release: bool = False
    _syncwarp_before_release: bool = True

    @staticmethod
    def create(
        *args,
        elect_one_release: bool = False,
        syncwarp_before_release: bool = True,
        **kwargs,
    ):
        obj = PipelineTmaAsyncOg.create(*args, **kwargs)
        object.__setattr__(obj, "__class__", PipelineTmaAsync)
        object.__setattr__(obj, "_elect_one_release", elect_one_release)
        object.__setattr__(obj, "_syncwarp_before_release", syncwarp_before_release)
        return obj

    @dsl_user_op
    def producer_acquire(
        self,
        state: PipelineState,
        try_acquire_token: Optional[Boolean] = None,
        *,
        expected_tx: Optional[Int32] = None,
        loc=None,
        ip=None,
    ):
        """
        TMA producer commit conditionally waits on buffer empty and sets the transaction barrier for leader threadblocks.
        """
        if_generate(
            try_acquire_token is None or try_acquire_token == 0,
            lambda: self.sync_object_empty.wait(state.index, state.phase, loc=loc, ip=ip),
            loc=loc,
            ip=ip,
        )
        if const_expr(expected_tx is None):
            self.sync_object_full.arrive(state.index, self.producer_mask, loc=loc, ip=ip)
        else:
            self.sync_object_full.arrive_and_expect_tx(state.index, expected_tx, loc=loc, ip=ip)

    @dsl_user_op
    def consumer_release(self, state: PipelineState, *, loc=None, ip=None):
        _call_with_elect_one(
            PipelineTmaAsyncOg.consumer_release,
            self,
            state,
            self._elect_one_release,
            self._syncwarp_before_release,
            loc,
            ip,
        )


# ── PipelineStasAsync ───────────────────────────────────────────────────────


@dataclass(frozen=True)
class PipelineStasAsync(PipelineClusterAsync):
    """Pipeline for a symmetric all-to-all cluster exchange via st.async (STAS).

    Models the reduction-buffer exchange of persistent cluster kernels (e.g.
    RMSNorm/LayerNorm bwd): every CTA is simultaneously producer and consumer.
    Each stage, every warp's lanes < cluster_n STAS values into every peer
    CTA's buffer(s), crediting the peer's transaction (full) barrier; each CTA
    then reads its own buffer(s) and multicast-releases every peer's empty
    barrier.

    Inherits cluster-scope ``producer_acquire``, ``consumer_wait``, and
    ``producer_tail`` from :class:`PipelineClusterAsync` (with ``_proxy="generic"``
    since ``st.async`` operates in the generic proxy, PTX §9.7.10.12), overriding
    only ``create`` (ergonomic ``(num_stages, num_warps, cluster_n)`` setup) and
    ``consumer_release`` (all-to-all ``lane_idx < cluster_n`` remote release instead
    of releasing a single ``consumer_mask`` rank).

    Sync slots are decoupled from data slots: a stage owns ONE (full, empty)
    barrier pair, which may guard several reduction-buffer slots — the issuer
    arms the barrier with the combined byte count and one wait covers them all
    (LayerNorm bwd reduces ``sum(x_hat * wdy)`` and ``sum(wdy)`` per stage
    through one barrier this way).
    """

    cluster_n: int = 1

    @staticmethod
    def create(
        *,
        num_stages: int,
        num_warps: int,
        cluster_n: int,
        barrier_storage: Optional[Pointer] = None,
        defer_sync: bool = False,
    ) -> "PipelineStasAsync":
        """Allocates num_stages (full, empty) barrier pairs, from the reserved smem
        partition when ``barrier_storage`` is None. With ``defer_sync=True`` the
        caller must fence the barrier init and arrive + wait on the cluster
        barrier itself before first use (lets the cluster sync overlap other
        setup work)."""
        if barrier_storage is None:
            barrier_storage = alloc_reserved_mbarrier(num_stages)
        # The full barrier's single arrive is the STAS issuer's
        # arrive_and_expect_tx; the pipeline itself never arrives on it.
        producer = (PipelineOp.AsyncThread, CooperativeGroup(Agent.Thread, 1))
        consumer = (
            PipelineOp.AsyncThread,
            CooperativeGroup(Agent.Thread, num_warps * cluster_n),
        )
        sync_object_full = PipelineAsyncOg._make_sync_object(
            barrier_storage.align(min_align=8), num_stages, producer
        )
        sync_object_empty = PipelineAsyncOg._make_sync_object(
            barrier_storage.align(min_align=8) + num_stages, num_stages, consumer
        )
        if not defer_sync:
            cute.arch.mbarrier_init_fence()
            agent_sync(Agent.ThreadBlockCluster, is_relaxed=True)
        return PipelineStasAsync(
            sync_object_full,
            sync_object_empty,
            num_stages,
            None,
            None,
            cluster_n=cluster_n,
        )

    @dsl_user_op
    def producer_commit(self, state: PipelineState, *, loc=None, ip=None):
        """No-op: the STAS transactions complete the full barrier."""
        pass

    @dsl_user_op
    def consumer_release(self, state: PipelineState, *, loc=None, ip=None):
        # One lane per warp arrives on each peer (cheaper than all-lane arrives;
        # empty arrive counts match). Fence across all lanes before the lane-predicated
        # relaxed cluster arrive so every lane's local smem reads are released.
        with ip if ip is not None else nullcontext():
            cute.arch.sync_warp(loc=loc)
            fence_sync_restrict(prims.MemOrder.RELEASE, "generic", loc=loc)
            lane_idx = cute.arch.lane_idx(loc=loc)
            empty_bar = self.sync_object_empty.get_barrier(state.index, loc=loc)
            if_generate(
                lane_idx < self.cluster_n,
                lambda: mbarrier_arrive_release_cluster(empty_bar, lane_idx, fence=False, loc=loc),
                loc=loc,
            )


# ── PipelineTmaStore ────────────────────────────────────────────────────────


@dataclass(frozen=True)
class PipelineTmaStore(PipelineTmaStoreOg):
    """PipelineTmaStore with configurable cp.async.bulk wait read flag."""

    _read: bool = True

    @staticmethod
    def create(*args, read: bool = True, **kwargs):
        obj = PipelineTmaStoreOg.create(*args, **kwargs)
        object.__setattr__(obj, "__class__", PipelineTmaStore)
        object.__setattr__(obj, "_read", read)
        return obj

    @dsl_user_op
    def producer_acquire(self, *, loc=None, ip=None) -> None:
        cute.arch.cp_async_bulk_wait_group(self.num_stages - 1, read=self._read, loc=loc, ip=ip)

    @dsl_user_op
    def producer_tail(self, *, loc=None, ip=None) -> None:
        cute.arch.cp_async_bulk_wait_group(0, read=self._read, loc=loc, ip=ip)


# ── PipelineTmaUmma ─────────────────────────────────────────────────────────


@dataclass(frozen=True)
class PipelineTmaUmma(_PipelineIndexPhaseMixin, PipelineTmaUmmaOg):
    """PipelineTmaUmma whose producer_acquire takes is_tma_warp and expected_tx."""

    @dsl_user_op
    def producer_acquire(
        self,
        state: PipelineState,
        try_acquire_token: Optional[Boolean] = None,
        is_tma_warp: Optional[Boolean] = True,
        *,
        expected_tx: Optional[Int32] = None,
        loc=None,
        ip=None,
    ):
        """
        TMA producer commit conditionally waits on buffer empty and sets the transaction barrier for leader threadblocks.
        """
        if_generate(
            try_acquire_token is None or try_acquire_token == 0,
            lambda: self.sync_object_empty.wait(state.index, state.phase, loc=loc, ip=ip),
            loc=loc,
            ip=ip,
        )
        # This is the difference between this and PipelineTmaAsync: we could have multiple
        # warps calling this, but only 1 warp should do the arrive on the full barrier
        if const_expr(expected_tx is None):
            if_generate(
                and_(self.is_leader_cta, is_tma_warp),
                lambda: self.sync_object_full.arrive(
                    state.index, self.producer_mask, loc=loc, ip=ip
                ),
                loc=loc,
                ip=ip,
            )
        else:
            if_generate(
                and_(self.is_leader_cta, is_tma_warp),
                lambda: self.sync_object_full.arrive_and_expect_tx(
                    state.index, expected_tx, loc=loc, ip=ip
                ),
                loc=loc,
                ip=ip,
            )


PipelineTmaUmma.create = _override_create(PipelineTmaUmmaOg, PipelineTmaUmma)


# ── PipelineUmmaAsync ───────────────────────────────────────────────────────


@dataclass(frozen=True)
class PipelineUmmaAsync(_PipelineIndexPhaseMixin, PipelineUmmaAsyncOg):
    """
    PipelineUmmaAsync with optional elect_one for producer_commit and
    consumer_release, mirroring PipelineAsync.
    """

    _elect_one_commit: bool = False
    _syncwarp_before_commit: bool = True
    _elect_one_release: bool = False
    _syncwarp_before_release: bool = True

    @staticmethod
    def create(
        *args,
        elect_one_commit: bool = False,
        syncwarp_before_commit: bool = True,
        elect_one_release: bool = False,
        syncwarp_before_release: bool = True,
        **kwargs,
    ):
        obj = PipelineUmmaAsyncOg.create(*args, **kwargs)
        object.__setattr__(obj, "__class__", PipelineUmmaAsync)
        object.__setattr__(obj, "_elect_one_commit", elect_one_commit)
        object.__setattr__(obj, "_syncwarp_before_commit", syncwarp_before_commit)
        object.__setattr__(obj, "_elect_one_release", elect_one_release)
        object.__setattr__(obj, "_syncwarp_before_release", syncwarp_before_release)
        return obj

    @dsl_user_op
    def producer_commit(self, state: PipelineState, *, loc=None, ip=None):
        _call_with_elect_one(
            PipelineUmmaAsyncOg.producer_commit,
            self,
            state,
            self._elect_one_commit,
            self._syncwarp_before_commit,
            loc,
            ip,
        )

    @dsl_user_op
    def consumer_release(self, state: PipelineState, *, loc=None, ip=None):
        _call_with_elect_one(
            PipelineUmmaAsyncOg.consumer_release,
            self,
            state,
            self._elect_one_release,
            self._syncwarp_before_release,
            loc,
            ip,
        )


# ── PipelineAsyncUmma ───────────────────────────────────────────────────────


@dataclass(frozen=True)
class PipelineAsyncUmma(_PipelineIndexPhaseMixin, PipelineAsyncUmmaOg):
    """
    PipelineAsyncUmma with optional elect_one for producer_commit and
    consumer_release, mirroring PipelineAsync.
    """

    _elect_one_commit: bool = False
    _syncwarp_before_commit: bool = True
    _elect_one_release: bool = False
    _syncwarp_before_release: bool = True

    @staticmethod
    def create(
        *args,
        elect_one_commit: bool = False,
        syncwarp_before_commit: bool = True,
        elect_one_release: bool = False,
        syncwarp_before_release: bool = True,
        **kwargs,
    ):
        obj = PipelineAsyncUmmaOg.create(*args, **kwargs)
        object.__setattr__(obj, "__class__", PipelineAsyncUmma)
        object.__setattr__(obj, "_elect_one_commit", elect_one_commit)
        object.__setattr__(obj, "_syncwarp_before_commit", syncwarp_before_commit)
        object.__setattr__(obj, "_elect_one_release", elect_one_release)
        object.__setattr__(obj, "_syncwarp_before_release", syncwarp_before_release)
        return obj

    @dsl_user_op
    def producer_commit(self, state: PipelineState, *, loc=None, ip=None):
        _call_with_elect_one(
            PipelineAsyncUmmaOg.producer_commit,
            self,
            state,
            self._elect_one_commit,
            self._syncwarp_before_commit,
            loc,
            ip,
        )

    @dsl_user_op
    def consumer_release(self, state: PipelineState, *, loc=None, ip=None):
        _call_with_elect_one(
            PipelineAsyncUmmaOg.consumer_release,
            self,
            state,
            self._elect_one_release,
            self._syncwarp_before_release,
            loc,
            ip,
        )


# ── PipelineTmaCpAsync ──────────────────────────────────────────────────────


@dataclass(frozen=True)
class PipelineTmaCpAsync(_PipelineIndexPhaseMixin, PipelineTmaAsyncOg):
    """
    PipelineTmaCpAsync is used for CpAsync + TMA producers and AsyncThread consumers.
    Compared to PipelineTmaAsync, producer_acquire gates the full-barrier arrive on is_tma_warp.
    """

    @dsl_user_op
    def producer_acquire(
        self,
        state: PipelineState,
        try_acquire_token: Optional[Boolean] = None,
        is_tma_warp: Optional[Boolean] = True,
        *,
        loc=None,
        ip=None,
    ):
        if_generate(
            try_acquire_token is None or try_acquire_token == 0,
            lambda: self.sync_object_empty.wait(state.index, state.phase, loc=loc, ip=ip),
            loc=loc,
            ip=ip,
        )
        # This is the difference between this and PipelineTmaAsync: we could have multiple
        # warps calling this, but only 1 warp should do the arrive on the full barrier
        if_generate(
            is_tma_warp,
            lambda: self.sync_object_full.arrive(state.index, self.producer_mask, loc=loc, ip=ip),
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def producer_cpasync_commit(self, state: PipelineState, *, loc=None, ip=None):
        """We need the mbarrier to track the completion of cp.async."""
        cute.arch.cp_async_mbarrier_arrive_noinc(
            self.producer_get_barrier(state, loc=loc, ip=ip), loc=loc, ip=ip
        )


PipelineTmaCpAsync.create = _override_create(PipelineTmaAsyncOg, PipelineTmaCpAsync)


# ── PipelineTmaCpAsyncUmma ──────────────────────────────────────────────────


@dataclass(frozen=True)
class PipelineTmaCpAsyncUmma(PipelineTmaUmma):
    """
    PipelineTmaCpAsyncUmma is used for CpAsync + TMA producers and UMMA consumers
    (e.g. Blackwell mainloops). Inherits producer_acquire(is_tma_warp=...) from
    PipelineTmaUmma.
    """

    @dsl_user_op
    def producer_cpasync_commit(self, state: PipelineState, *, loc=None, ip=None):
        """
        We need the mbarrier to track the completion of cp.async
        """
        cute.arch.cp_async_mbarrier_arrive_noinc(
            self.producer_get_barrier(state, loc=loc, ip=ip), loc=loc, ip=ip
        )


PipelineTmaCpAsyncUmma.create = _override_create(PipelineTmaUmmaOg, PipelineTmaCpAsyncUmma)
