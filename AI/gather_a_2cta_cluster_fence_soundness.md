# gather_A 2-CTA relay: cluster-scope fence soundness (issue #63)

Context: https://github.com/Dao-AILab/quack/issues/63 reported that the `cp.async`
`gather_A` + 2-CTA MMA path (`gather_A and use_2cta_instrs and not use_tma_gather`)
relayed the "AB buffer full" signal from the non-leader CTA to the leader with a plain
`mbarrier.arrive` (default `.release.cta`), which cannot synchronize with the leader's
wait across CTAs.

The fix (`quack/sync/mbarrier.py`: `mbarrier_arrive_release_cluster(..., proxy="async")` and
`mbarrier_wait_cluster(..., proxy="async")`; called in `gemm_sm100.py::mma`) uses the
PTX restricted-fence release/acquire pattern:

```
Relay (non-leader CTA, after local wait on its own full barrier):
    fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster
    mbarrier.arrive.relaxed.cluster.shared::cluster   [leader's full barrier]

Leader (MMA warp, after the regular cta-scope consumer_wait):
    loop: mbarrier.try_wait.parity.relaxed.cluster    [same barrier, same phase]
    fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster
```

The same `quack/sync/mbarrier.py` helpers (with `proxy="generic"` or `proxy="async"`) also
back the other cross-CTA shared-memory sync paths in `quack` (DSMEM reductions in
`reduce.py`, `PipelineStasAsync`, and `TileScheduler` STAS/CLC). This note records why
the 2-CTA `gather_A` relay is sound from both the PTX memory model (PTX ISA 9.3) and
the hardware's point of view.

## View 1: PTX memory model

Operations:

- `W_data` — `cp.async` writes into CTA1's (non-leader's) smem (generic proxy)
- `Wt`     — relay warp's local wait on CTA1's own barrier (fed by `cp.async.mbarrier.arrive`)
- `F1`     — `fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster` (relay)
- `W_arr`  — `mbarrier.arrive.relaxed.cluster.shared::cluster` on leader's barrier `B0`
- `R_wait` — leader's `mbarrier.try_wait.parity.relaxed.cluster` loop on `B0`
- `F2`     — `fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster` (leader)
- `R_mma`  — `tcgen05.mma.cta_group::2` reads of CTA1's smem over DSMEM (async proxy)

### Link 1: `W_data` -> relay warp (intra-CTA mbarrier contract)

Not generic release-acquire; it is the mbarrier's own CTA-local guarantee (PTX
§9.7.15.16.19, `test_wait`/`try_wait`):

> "All `cp.async` operations requested prior, in program order, to
> `cp.async.mbarrier.arrive` during the completed phase by the participating threads
> **of the CTA** are performed and made visible to the executing thread."

Every enumerated mbarrier guarantee is CTA-local ("of the CTA"). That is why the
original `.release.cta` relay was unsound: no mbarrier rule carries `cp.async` data
across CTAs; cross-CTA visibility must be built from cluster-scope release/acquire
patterns.

### Link 2: relay -> leader (cross-CTA edge)

Three spec rules compose:

1. **Release pattern (§8.9):** a release fence followed in program order by a strong
   write on `M` (`fence.release; atom.relaxed [M]`). `F1; W_arr` has this exact form
   (an mbarrier arrive is a strong RMW on the barrier word).
   `sync_restrict::shared::cta` narrows the release set to CTA1's local smem (where
   `W_data` lives), and `proxy.async::generic` bridges the generic-proxy writes to the
   async proxy. Cumulativity extends the release to `W_data` (written by CTA1's load
   warps and observed by the relay via Link 1).
2. **Acquire pattern (§8.9):** a strong read on `M` followed in program order by an
   acquire fence (`ld.relaxed [M]; fence.acquire`). `R_wait; F2`
   (`mbarrier.try_wait.parity.relaxed.cluster` returning True, followed by
   `fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster`) has this
   exact form, restricted to shared memory across the cluster and bridging into the
   async proxy.
3. **Synchronizes-with (§8.9.4):** release pattern `X` synchronizes with acquire
   pattern `Y` when a write in `X` precedes a read in `Y` in observation order and the
   first op of `X` and last op of `Y` are morally strong:
   - Moral strength of `(F1, F2)`: both strong, both `.cluster` scope (each scope set
     includes the other CTA — what `.cta` scope failed), matching `async::generic`
     proxy fences; complete-overlap is vacuous for fences.
   - Observation order of `(W_arr, R_wait)`: §8.9.2's RMW-chain rule chains an arrive
     through subsequent barrier RMWs to `R_wait` **provided each intermediate read-from
     hop is morally strong**. `W_arr` and `R_wait` are morally strong (`.cluster`/`.cluster`,
     same proxy, same `b64` word), so if `W_arr` is the last arrival (or only followed
     by cluster-scope ops such as TMA `complete-tx`) the chain holds strictly. Note
     Caveat 4 below for the case where the leader's own CTA-scope arrivals land on `B0`
     *after* `W_arr`.

### Link 3: leader waits -> `R_mma`

The leader executes two waits on `B0` before issuing `R_mma`:

1. `ab_pipeline.consumer_wait` (CTA-scope): preserves the CTA-local mbarrier guarantee
   for the leader's own `cp.async.mbarrier.arrive` (§9.7.15.16.19) and waits until the
   phase is complete.
2. `mbarrier_wait_cluster(..., proxy="async")` (`R_wait; F2`): observes the already
   completed phase at `.cluster` scope (succeeding on iteration 1) and executes `F2`.

Because acquire synchronization orders operations in program order after the last
instruction of the acquire pattern (`F2`), and `R_mma` follows `F2`, we have:

`W_data -(Link 1)-> F1; W_arr -(sync-with)-> R_wait; F2 -(po)-> R_mma`.

By the Causality axiom, `R_mma` cannot observe stale bytes from CTA1's smem.

### Remaining caveats (shared with existing `cp.async` / UMMA pipelines, plus reused `B0`)

1. **Intra-CTA `cp.async` -> UMMA proxy bridge (forward path fenced; reverse WAR separate):**
   `F1` and `F2` bridge generic -> async proxy for the *peer* CTA's `cp.async` writes,
   and the leader's own intra-CTA `cp.async` writes (both 1-CTA and 2-CTA `gather_A`,
   as well as SM90 SS `wgmma`) now issue `cute.arch.fence_view_async_shared()`
   (`fence.proxy.async.shared::cta`) immediately after `ab_pipeline.consumer_wait`
   (`NVIDIA/cutlass#3799`/`#3948`). Note two nuances: (a) consumer-side placement relies
   on §9.7.15.16.19 + Lustig et al. ISCA '22 §5.4 (upstream `#3799` flags observer-side
   placement as not explicit in PTX prose, and `#3948` is verifier evidence for 1SM),
   and (b) on SM100 the *reverse* reuse edge (`tcgen05.mma` async read -> next generic
   `cp.async` overwrite) is separate and unaddressed (unlike `wgmma`, `tcgen05` has no
   explicit implicit-completion proxy-fence statement in PTX; see `#3799`, `triton#12339`).
   This local fence also adds nothing for the peer CTA (Caveats 2 and 4 remain).
2. **`tcgen05.fence::after_thread_sync`:** the tcgen05 chapter's canonical consumer
   pattern places `tcgen05.fence::after_thread_sync` between the mbarrier wait and
   `tcgen05.mma`. Neither stock CUTLASS DSL pipelines nor `quack` emit it in the
   mainloop (hardware/SASS relies on control dependence behind the wait branch, which is
   not a formal PTX execution-order guarantee).
3. **Link 1 formality:** the formal axioms do not model `cp.async.mbarrier.arrive`;
   Link 1 rests on the mbarrier prose contract, as in every `cp.async` pipeline.
4. **Shared `B0` RMW-chain intermediate hops (§8.9.2):** PTX §8.9.2 requires moral
   strength on **each** read-from hop in an RMW chain, not just its endpoints. On `B0`,
   the leader's TMA arm (`MbarrierArray.arrive_and_expect_tx` in CUTLASS 4.8.1 defaults
   to `.release.cta`) and `cp.async.mbarrier.arrive.noinc` (which has no `.cluster` scope
   in PTX) are CTA-scoped. If either executes *after* `W_arr`, the hop from `W_arr` into
   that CTA-scoped arrive is not formally morally strong under §8.9.2. In hardware, SM0's
   mbarrier unit serializes all arrivals atomically on the single SMEM word (View 2);
   closing this formal gap strictly would require isolating the odd-CTA relay onto its
   own dedicated cluster mbarrier (see Design note below).

## View 2: physical / hardware

**Memory structures.** SMEM is a physical array inside each SM, cached nowhere. A DSMEM
access (`tcgen05.mma.cta_group::2`'s peer reads; the relay's remote arrive) routes over
the GPC's SM-to-SM interconnect to the *owning* SM's array. Because there is one copy and
no reader-side cache, **there is nothing to invalidate anywhere in this path**. The only
hazard is *ordering*: the arrive reaching SM0 before SM1's SMEM array has committed all
A-tile bytes.

**What each SASS instruction does** (sm_100a / sm_103a):

- `MEMBAR.ALL.CTA` (from `F1`): drains SM1's local write path (LSU queues / store
  buffers) until prior writes are committed to SM1's SMEM array. Local and cheap.
- `FENCE.VIEW.ASYNC.S` (from `F1`): reconciles the generic and async-proxy views of SM1's
  SMEM (the async engines access SMEM through a separate port/view; without this fence,
  `st.shared` -> TMA can observably read stale bytes). Both `fence.release.sync_restrict`
  and `fence.proxy.async::generic.release.sync_restrict` assemble to the exact same
  `MEMBAR.ALL.CTA ; FENCE.VIEW.ASYNC.S` pair.
- Avoiding `MEMBAR.ALL.GPU` (why `sync_restrict::shared::cta` on the relay): an
  *unrestricted* `mbarrier.arrive.release.cluster` must cover prior **global** stores,
  whose cross-SM ordering point is L2 (hundreds of ns per k-tile). Restricting the
  release to `shared::cta` keeps the drain SM-local.
- Avoiding `CCTL.IVALL` (why relaxed `try_wait` + `sync_restrict::shared::cluster` on
  the leader): an *unrestricted* `.acquire.cluster` wait (`try_wait` or `test_wait`)
  must also cover subsequent weak global reads that could hit stale L1 lines, so ptxas
  on sm_90a/sm_100a appends `CCTL.IVALL` (an L1 invalidation). Splitting into
  `mbarrier.try_wait.parity.relaxed.cluster` + `F2` emits the same
  `SYNCS.PHASECHK.TRANS64.TRYWAIT` opcode as a CTA-scope wait, drops `CCTL.IVALL`, and
  lowers `F2` itself to **no SASS instruction**.

**Cost.** The consumer side has no extra fence or cache invalidation (just the
single-iteration fall-through phase check); the only runtime cost is the relay's
SM-local drain (`MEMBAR.ALL.CTA ; FENCE.VIEW.ASYNC.S`). On B300 (bf16, 256x256, cluster
2x1), even the earlier revision (which still paid `CCTL.IVALL`) measured ~0% on
`varlen_m` gather configs and ~1.3% on short-K `varlen_k` (4096, 4096, 512, L=64).

**Why the sequence closes the race.** `cp.async` deposits bytes via LDGSTS/DMA and
credits its mbarrier *on commit*, so by the time `Wt` returns the bytes are in SM1's
array. `F1` drains any local buffering and syncs the async view; `W_arr`
(`SYNCS.ARRIVE.TRANS64.RED`) then crosses the interconnect; SM0's `PHASECHK` observes it
only after arrival; and SM0's UTCHMMA reads travel back to SM1 and hit an array that
committed strictly earlier.

**Why the buggy version never visibly failed.** On current silicon that chain is already
physically ordered without the fences. The real exposure is (a) ptxas reordering across
an arrive declared only `.cta`, (b) future architectures with store buffering between
local visibility and remote SMEM commit, and (c) async-view divergence for generically
written smem.

## Design note: reuse `ab_pipeline` barrier vs dedicated relay mbarrier

Considered giving the non-leader -> leader relay its own mbarrier; rejected because
reusing the leader's `ab_pipeline` full barrier (`B0`) is equally sound and strictly
cheaper on the consumer side:

- **Soundness:** a dedicated cluster barrier is strictly stronger under the formal PTX
  §8.9.2 RMW-chain rule because `W_arr` and `R_wait` are the only ops on it (no
  CTA-scoped intermediate arrives like `cp.async.mbarrier.arrive.noinc` or `.release.cta`
  TMA arms — see Caveat 4). Reusing `B0` relies on SM0's barrier unit serializing all
  arrivals on one word (View 2) and requires the asymmetric `producer_cnt` in
  `make_ab_pipeline` (+2 leader / +0 non-leader).
- **SASS:** relay side is identical either way. On the leader, `B0`'s completion already
  implies the relay arrived, so `mbarrier_wait_cluster` succeeds on iteration 1
  (single-instruction fall-through `SYNCS.PHASECHK.TRANS64.TRYWAIT`, and the loop
  back-edge prevents ptxas from DCE'ing it). A dedicated barrier would add a second real
  waiting loop per k-tile, extra phase/index state, `ab_stage * 8` bytes of smem, and
  another `mbarrier_init`.

## Verification recipe

- **PTX:** `CUTE_DSL_KEEP=ptx CUTE_DSL_DUMP_DIR=<dir> python ...`, then grep for:
  - `fence.proxy.async::generic.release.sync_restrict`
  - `arrive.relaxed.cluster`
  - `try_wait.parity.relaxed.cluster`
  - `fence.proxy.async::generic.acquire.sync_restrict`
- **SASS:** carve the cubin from the newest `quack_cache` `.o` (payload after the second
  `\x7fELF` magic) and run `nvdisasm -c`:
  - Relay: `MEMBAR.ALL.CTA ; FENCE.VIEW.ASYNC.S ; @P0 SYNCS.ARRIVE.TRANS64.RED` on the
    `mapa`'d remote barrier.
  - Leader: fall-through `SYNCS.PHASECHK.TRANS64.TRYWAIT` loop (with **no**
    `CCTL.IVALL`) between `ab_pipeline.consumer_wait` and `UTCHMMA.2CTAs`.
- **Gotchas:**
  - Do not replace `mbarrier_wait_cluster` with `mbarrier.test_wait.parity.acquire.cluster`:
    it emits `CCTL.IVALL` on sm_90a/sm_100a, and ptxas DCEs a `test_wait` whose
    predicate does not feed control flow.
  - `cute.arch.mbarrier_arrive(bar, peer_rank)`, `cute.arch.mbarrier_wait`, and
    `cute.arch.mbarrier_arrive_and_expect_tx` in cutlass-dsl default to `.cta` scope
    even for cluster-participating barriers; always use the `*_cluster` helpers in
    `quack/sync/mbarrier.py` for cross-CTA sync.
