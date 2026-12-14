# Copyright (c) 2026, Tri Dao.

"""Cluster-scope shared-memory mbarrier helpers for CuTe DSL kernels.

Stock ``cute.arch.mbarrier_{wait,arrive,arrive_and_expect_tx}`` default to
``.cta`` scope, which cannot establish a cross-CTA ``synchronizes-with`` edge
under the PTX memory model. Unrestricted ``.cluster`` release/acquire ops avoid
that gap but also synchronize global memory (emitting ``MEMBAR.ALL.GPU`` on
release and ``CCTL.IVALL`` on acquire).

These helpers implement the PTX restricted-fence pattern for cross-CTA shared
memory (local smem / DSMEM):

- **Release:** ``fence[.proxy.async::generic].release.sync_restrict::shared::cta.cluster``
  followed by ``mbarrier.arrive.relaxed.cluster.shared::cluster``
  (:func:`mbarrier_arrive_release_cluster`).
- **Acquire:** ``mbarrier.try_wait.parity.relaxed.cluster`` retry loop followed
  by ``fence[.proxy.async::generic].acquire.sync_restrict::shared::cluster.cluster``
  (:func:`mbarrier_wait_cluster`, where the acquire fence lowers to 0 SASS
  instructions).
- **Transaction arm:** ``mbarrier.arrive.expect_tx.relaxed.cluster``
  (:func:`mbarrier_arrive_and_expect_tx_cluster`).
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Literal, Optional

from cutlass import Boolean, const_expr
from cutlass.cutlass_dsl import dsl_user_op, while_generate, yield_out
from cutlass.cute.typing import Int, Pointer
from cutlass.experimental import primitives as prims

ClusterProxy = Literal["generic", "async"]


def _validate_cluster_proxy(proxy: ClusterProxy) -> None:
    if proxy not in ("generic", "async"):
        raise ValueError(f"Expected proxy in ('generic', 'async'), got {proxy!r}")


@dsl_user_op
def fence_sync_restrict(
    order: prims.MemOrder,
    proxy: ClusterProxy = "generic",
    *,
    loc=None,
    ip=None,
) -> None:
    """Emit a cluster-scoped shared-memory restricted fence (generic or async::generic proxy).

    - ``proxy="generic"``: ``fence.{acquire|release}.sync_restrict::shared::{cluster|cta}.cluster``
    - ``proxy="async"``: ``fence.proxy.async::generic.{acquire|release}.sync_restrict::shared::{cluster|cta}.cluster``
    """
    _validate_cluster_proxy(proxy)
    if const_expr(proxy == "generic"):
        prims.fence_sync_restrict(order, loc=loc, ip=ip)
    else:
        prims.fence_proxy_sync_restrict(order, loc=loc, ip=ip)


@dsl_user_op
def mbarrier_arrive_and_expect_tx_cluster(
    mbar_ptr: Pointer,
    tx_bytes: Int,
    peer_cta_rank_in_cluster: Optional[Int] = None,
    *,
    loc=None,
    ip=None,
) -> None:
    """Arm a cluster-participating transaction mbarrier with relaxed cluster scope.

    Emits ``mbarrier.arrive.expect_tx.relaxed.cluster`` (on local ``shared::cta``
    or peer ``shared::cluster`` via ``mapa``). ``cute.arch.mbarrier_arrive_and_expect_tx``
    defaults to ``.release.cta``, which is not morally strong with a peer CTA's
    ``complete-tx`` if a STAS or multicast write lands before the arm (negative
    tx-count). Relaxed suffices because the peer's ``complete-tx`` performs the
    release; lowers to identical SASS.
    """
    addr = (
        prims.mapa(
            mbar_ptr.to_llvm_ptr(loc=loc, ip=ip),
            peer_cta_rank_in_cluster,
            loc=loc,
            ip=ip,
        )
        if const_expr(peer_cta_rank_in_cluster is not None)
        else mbar_ptr
    )
    prims.mbarrier_arrive_expect_tx(
        addr,
        tx_bytes,
        scope=prims.MemScope.CLUSTER,
        relaxed=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mbarrier_arrive_release_cluster(
    mbar_ptr: Pointer,
    peer_cta_rank_in_cluster: Int,
    *,
    proxy: ClusterProxy = "generic",
    fence: bool = True,
    loc=None,
    ip=None,
) -> None:
    """Arrive on a peer CTA's mbarrier with cluster-scope shared-memory release semantics.

    ``cute.arch.mbarrier_arrive`` with a peer rank emits ``mbarrier.arrive`` with
    the default ``.release.cta`` semantics, which does not order this CTA's smem
    accesses with the peer CTA's accesses. Emit a restricted release fence
    (``fence.release.sync_restrict::shared::cta.cluster`` for ``proxy="generic"``,
    or ``fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster``
    for ``proxy="async"``) followed by
    ``mbarrier.arrive.relaxed.cluster.shared::cluster``. Pair on the consumer
    side with :func:`mbarrier_wait_cluster` (matching proxy) to complete the
    release-acquire relation without the ``MEMBAR.GPU`` of
    ``mbarrier.arrive.release.cluster``.

    Set ``fence=False`` when the caller already issued
    :func:`fence_sync_restrict` across all warp lanes before a lane-predicated
    or elected-lane arrive.
    """
    _validate_cluster_proxy(proxy)
    if const_expr(fence):
        fence_sync_restrict(prims.MemOrder.RELEASE, proxy, loc=loc, ip=ip)
    remote_ptr = prims.mapa(
        mbar_ptr.to_llvm_ptr(loc=loc, ip=ip), peer_cta_rank_in_cluster, loc=loc, ip=ip
    )
    prims.mbarrier_arrive(remote_ptr, scope=prims.MemScope.CLUSTER, relaxed=True, loc=loc, ip=ip)


@dsl_user_op
def mbarrier_wait_cluster(
    mbar_ptr: Pointer,
    phase: Int,
    *,
    proxy: ClusterProxy = "generic",
    loc=None,
    ip=None,
) -> None:
    """Wait for an mbarrier phase and acquire shared memory at cluster scope.

    Pairs with a cluster-scope release performed by another CTA, e.g. the
    ``complete-tx`` of a DSMEM ``st.async`` (``utils.store_shared_remote``),
    multicast CLC, or :func:`mbarrier_arrive_release_cluster`.
    ``cute.arch.mbarrier_wait`` acquires at CTA scope only, which cannot
    synchronize with a peer CTA's release under the PTX memory model.

    Emits a retry loop on ``mbarrier.try_wait.parity.relaxed.cluster`` (with the
    10 ms hardware suspend hint) followed by
    ``fence.acquire.sync_restrict::shared::cluster.cluster`` (``proxy="generic"``)
    or ``fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster``
    (``proxy="async"``): the PTX memory model's acquire pattern restricted to
    shared memory. Unlike ``.acquire.cluster`` waits (which emit ``CCTL.IVALL``
    L1 invalidations on sm_90a/sm_100a), both restricted acquire fences lower to
    no SASS instruction and keep a single-instruction fall-through fast path.
    """
    _validate_cluster_proxy(proxy)
    with ip if ip is not None else nullcontext():
        with while_generate([Boolean(False)], lambda done: done == Boolean(False), loc=loc) as (_,):
            done = prims.mbarrier_try_wait_parity(
                mbar_ptr,
                phase,
                scope=prims.MBarrierScope.CLUSTER,
                order=prims.MemOrder.RELAXED,
                loc=loc,
            )
            yield_out([done])
        fence_sync_restrict(prims.MemOrder.ACQUIRE, proxy, loc=loc)


__all__ = [
    "ClusterProxy",
    "fence_sync_restrict",
    "mbarrier_arrive_and_expect_tx_cluster",
    "mbarrier_arrive_release_cluster",
    "mbarrier_wait_cluster",
]
