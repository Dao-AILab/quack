# Copyright (c) 2026, Han Guo, Tri Dao.
"""Device half of the fn epilogue frontend: the traced per-element visit /
prepass loops of minted ``@gemm_epilogue`` kernels. The minted class (see
:mod:`quack.epilogue.frontend`) supplies the fn and the operand/output/sink
signatures as class attributes; everything here is generic over them. Loop
shapes mirror the hand-written mixins exactly (packed f32x2 lanes on SM100,
pair views for gated/dgated) — see the frontend module docstring for the
contract and the speed-of-light rules."""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, const_expr

from quack.epilogue.math import F2, F16Lanes, Pair
from quack.epilogue.mixin import ComposableEpiMixin
from quack.epilogue.ops import DStore, TileLoad, TileStore
from quack.rounding import RoundingMode


def _pair_views(frag):
    """Split adjacent lanes before the loop: SM100 vectorization needs unit-stride indexing."""
    pair = cute.flat_divide(frag, cute.make_layout(2))
    return pair[0, ...], pair[1, ...]


@cute.jit
def _pack_double_elem_frag(buf, orig_dtype, convert, dst_frag):
    """Convert (if requested) a 2-lane register buffer and pack into its storage fragment."""
    f_orig = buf.to(orig_dtype) if const_expr(convert) else buf
    dst_frag.store(cute.recast_tensor(f_orig, dst_frag.element_type).load())


class _EpiModMixinBase(ComposableEpiMixin):
    """Generic hooks for minted epilogue-mod kernels. The minted class supplies
    ``_epi_ops``, ``_epi_mod_fn``, ``_epi_mod_operands`` ((name, kind) pairs),
    ``_epi_mod_outputs``, and ``EpilogueArguments``."""

    _epi_mod_fn = None
    _epi_mod_operands = ()
    _epi_mod_inactive_defaults = ()  # ((name, None), ...) for inactive optional fn params
    _epi_mod_outputs = ()
    _epi_mod_sinks = ()  # names of sink-port ops (fn returns them; op consumes)
    _epi_mod_group_n = 1  # 2 = fn consumes adjacent-N pairs
    _epi_mod_prepass_fn = None  # fn run over the raw accumulator before any store
    _epi_mod_prepass_operands = ()  # ((name, kind), ...) subset the prepass fn reads
    _epi_mod_prepass_inactive_defaults = ()
    _epi_mod_prepass_outs = ()  # sink-op names the prepass fn returns
    _epi_mod_rounding = RoundingMode.RN  # kernel-global rounding (D store + default for TileStores)
    _epi_mod_vectorize = None  # False = keep the SM100 loop vectorizer off (escape hatch)
    _epi_mod_d_store = DStore()  # D store op (convert_dtype=False lets fn return raw d_dtype)
    _extra_param_fields = ()  # the fn is a class attr, not a param

    def _epi_d_store(self):
        return self._epi_mod_d_store

    @property
    def _epi_returns_d(self):
        return (
            not self._epi_mod_d_store.convert_dtype
            and self._epi_mod_d_store.elems_per_acc != 2
            and self.d_dtype is not None
            and self.d_dtype != self.acc_dtype
        )

    @property
    def _epi_has_double_elems(self):
        return self._epi_mod_d_store.elems_per_acc == 2 or any(
            getattr(op, "elems_per_acc", 1) == 2 for op in self._epi_ops
        )

    def epi_to_underlying_arguments(self, args, *, loc=None, ip=None):
        self.rounding_mode = self._epi_mod_rounding
        self.epi_needs_acc_prepass = self._epi_mod_prepass_fn is not None
        if self._epi_mod_d_store.elems_per_acc == 2 and self.d_dtype is not None:
            assert self._d_elem_dtype.width == 16, "elems_per_acc=2 D lanes must be 16-bit"
            assert self.d_dtype.width == 32, "elems_per_acc=2 D storage must be 32-bit (f32 view)"
        for op in self._epi_ops:
            if isinstance(op, (TileLoad, TileStore)) and op.elems_per_acc == 2:
                arg = getattr(args, op.name, None)
                if arg is not None:
                    orig_dt = getattr(self, f"_tile_elem_dtype_{op.name}")
                    assert orig_dt.width == 16, f"elems_per_acc=2 '{op.name}' lanes must be 16-bit"
                    assert arg.element_type.width == 32, (
                        f"elems_per_acc=2 '{op.name}' storage must be 32-bit (f32 view)"
                    )
        # Aux-output constraints (gated n-major, SM90 tile_N alignment) are
        # asserted by each TileStore op in to_params; the store path itself is
        # the generic ComposableEpiMixin/TileStore one.
        d = self._epi_ops_to_params_dict(args)
        d["split_k_semaphore"] = getattr(args, "split_k_semaphore", None)
        d["split_k_workspace"] = getattr(args, "split_k_workspace", None)
        return self.EpilogueParams(**d)

    def _make_sink_tmps(self, ops_by_name, shape, alt_shape=None, alt_epa=None, split_base=False):
        """Allocate per-sink collection fragments and their loop views.

        ``scaled`` reduces get a ``(val, scale)`` fragment pair so the fold is a
        single fused FMA. When ``alt_epa`` is given (``0.5`` in ``acc_pair`` or
        ``2`` in ``has_double``), sinks with ``elems_per_acc == alt_epa`` use
        ``alt_shape``; 2-lane sinks get ``_pair_views`` loop views."""
        tmps = []
        views = []
        for s in self._epi_mod_sinks:
            op = ops_by_name[s]
            is_alt = alt_epa is not None and getattr(op, "elems_per_acc", 1) == alt_epa
            s_shape = alt_shape if is_alt else shape
            if getattr(op, "scaled", False):
                t = (
                    cute.make_rmem_tensor(s_shape, self.acc_dtype),
                    cute.make_rmem_tensor(s_shape, self.acc_dtype),
                )
                tmps.append(t)
                views.append(t)
            else:
                t = cute.make_rmem_tensor(s_shape, self.acc_dtype)
                tmps.append(t)
                is_pair_view = (alt_epa == 2 and is_alt) or (split_base and not is_alt)
                views.append(_pair_views(t) if is_pair_view else t)
        return tuple(tmps), tuple(views)

    @cute.jit
    def _flush_sinks(self, ops_by_name, epi_loop_tensors, sink_tmps):
        for sname, stmp in zip(self._epi_mod_sinks, sink_tmps):
            if const_expr(isinstance(stmp, tuple)):
                ops_by_name[sname].fn_sink_flush(
                    self, epi_loop_tensors[sname], stmp[0], scale=stmp[1]
                )
            else:
                ops_by_name[sname].fn_sink_flush(self, epi_loop_tensors[sname], stmp)

    @cute.jit
    def epi_prepass_subtile(self, params, epi_tensors, tRS_rD, epi_coord, epi_idx):
        """Driver prepass hook (epi_needs_acc_prepass): run the prepass fn over
        this subtile's raw accumulator, collect its returns, flush to the
        prepass sink ops. Scalar unrolled loop — the prepass is a statistics
        sweep, not the store path."""
        pfn = self._epi_mod_prepass_fn
        ops_by_name = {op.name: op for op in self._epi_ops}
        frags = {}
        for name, kind in self._epi_mod_prepass_operands:
            state = ops_by_name[name].begin_loop(self, epi_tensors[name], epi_coord)
            if const_expr(kind == "tile" and ops_by_name[name].convert_dtype):
                state = state.to(self.acc_dtype)
            frags[name] = state
        sink_states = {
            name: ops_by_name[name].begin_loop(self, epi_tensors[name], epi_coord)
            for name in self._epi_mod_prepass_outs
        }
        tmps = {
            name: cute.make_rmem_tensor(tRS_rD.layout.shape, self.acc_dtype)
            for name in self._epi_mod_prepass_outs
        }
        base_pkw = dict(self._epi_mod_prepass_inactive_defaults)
        for i in cutlass.range(cute.size(tRS_rD), unroll_full=True):
            kw = {
                name: (frags[name] if kind == "scalar" else frags[name][i])
                for name, kind in self._epi_mod_prepass_operands
            }
            res = pfn(tRS_rD[i], **base_pkw, **kw)
            for name in self._epi_mod_prepass_outs:
                tmps[name][i] = res[name]
        for name in self._epi_mod_prepass_outs:
            ops_by_name[name].fn_sink_flush(self, sink_states[name], tmps[name])

    @cute.jit
    def epi_prepass_end(self, params, epi_tensors):
        # Flush register-accumulated statistics to smem (ops that batch the
        # prepass sweep in registers expose fn_prepass_end), then order every
        # thread's raw partial-plane stores before register resolution and any
        # direct stats-output fold reads them.
        ops_by_name = {op.name: op for op in self._epi_ops}
        for name in self._epi_mod_prepass_outs:
            op = ops_by_name[name]
            if const_expr(hasattr(op, "fn_prepass_end")):
                op.fn_prepass_end(self, epi_tensors[name])
        self.epilogue_barrier.arrive_and_wait()
        # Resolve pass (grouped stats under a split-N warp layout): after the
        # barrier publishes every raw partial plane, each consumer warp folds
        # the planes into its own finalized register values. There are no
        # shared writes, so no second barrier is needed.
        resolve = [
            name
            for name in self._epi_mod_prepass_outs
            if hasattr(ops_by_name[name], "fn_prepass_resolve")
            and ops_by_name[name].prepass_resolve_needed(self)
        ]
        for name in resolve:
            ops_by_name[name].fn_prepass_resolve(self, epi_tensors[name])

    @cute.jit
    def epi_visit_subtile(self, params, epi_loop_tensors, tRS_rD):
        fn = self._epi_mod_fn
        base_kw = dict(self._epi_mod_inactive_defaults)
        ops_by_name = {op.name: op for op in self._epi_ops}
        paired = self._epi_mod_group_n == 2
        has_double = self._epi_has_double_elems
        # SM100 element mode with 16-bit full-tile inputs (TileLoad, incl. C):
        # keep them unwidened and hand the fn F16Lanes pairs — additive uses
        # lower to mixed-precision scalar adds (FHADD.BF16/.F16: the promote
        # folds into the add, exactly, saving the cvt/PRMT per lane); every
        # other use sees the promoted F2 and the unused promotes are DCE'd.
        mixed_lanes_ok = const_expr(
            self.arch == 100
            and not paired
            and not has_double
            and self.acc_dtype == Float32
            and cute.size(tRS_rD) % 2 == 0  # only the packed-lane loop consumes F16Lanes
        )
        mixed_names = set()
        raw_names = set()
        frags = {}
        for name, kind in self._epi_mod_operands:
            if const_expr(kind == "apply"):
                # Apply-port op: per-subtile port state; the fn gets a callable.
                frags[name] = ops_by_name[name].fn_prepare(self, epi_loop_tensors[name], paired)
            elif const_expr(kind == "tile"):
                raw_tile = epi_loop_tensors[name]
                if const_expr(getattr(ops_by_name[name], "elems_per_acc", 1) == 2):
                    # elems_per_acc=2: recast/unpacked into a Pair in the double-elem branch below.
                    frags[name] = raw_tile
                elif const_expr(not ops_by_name[name].convert_dtype):
                    frags[name] = raw_tile
                    raw_names.add(name)
                elif const_expr(mixed_lanes_ok and raw_tile.element_type.width == 16):
                    frags[name] = raw_tile
                    mixed_names.add(name)
                else:
                    frags[name] = raw_tile.to(self.acc_dtype)
            elif const_expr(kind == "value"):
                # Custom value-source op: fn_prepare turns its begin_loop state
                # into the dense per-element fragment the loops index (default
                # fn_prepare is identity for ops whose begin_loop IS the frag).
                frags[name] = ops_by_name[name].fn_prepare(self, epi_loop_tensors[name], paired)
            else:  # "row" / "col" fragments are already acc dtype; "scalar" is a value
                frags[name] = epi_loop_tensors[name]

        def _out_dtype(oname):
            op = ops_by_name[oname]
            return self.acc_dtype if op.convert_dtype else getattr(self, op._dtype_gemm_attr())

        if const_expr(paired or has_double):
            # Vectorized loop shared by mode="acc_pair" (2 adjacent-N accs per
            # call) and elems_per_acc=2 ops (2-element-per-acc tiles / 2-lane
            # reduces with 1 acc per call). Every 2-lane operand, output, D, or
            # sink is represented as a 2-tuple of views and dispatched uniformly.
            raw_d = const_expr(self._epi_returns_d)
            d_is_double = const_expr(
                not paired and self._epi_mod_d_store.elems_per_acc == 2 and self.d_dtype is not None
            )
            if const_expr(paired):
                acc0, acc1 = _pair_views(tRS_rD)
                n_iters = cute.size(acc0)
                alt_shape = cute.recast_layout(2, 1, tRS_rD.layout).shape
            else:
                n_iters = cute.size(tRS_rD)
                alt_shape = cute.recast_tensor(tRS_rD, cutlass.BFloat16).layout

            def _dense(view):
                # Broadcast-vector fragments have zero-stride modes, which the
                # vectorizer rejects as loop loads; materialize a stride-1 copy
                # with an unrolled scalar loop (legal on zero-stride views).
                out = cute.make_rmem_tensor(n_iters, self.acc_dtype)
                for j in cutlass.range(n_iters, unroll_full=True):
                    out[j] = view[j]
                return out

            views = {}
            for name, kind in self._epi_mod_operands:
                if const_expr(kind in ("scalar", "apply")):
                    views[name] = frags[name]
                elif const_expr(paired):
                    lo, hi = _pair_views(frags[name])
                    if const_expr(kind == "col"):
                        views[name] = _dense(lo)
                    elif const_expr(kind == "row"):
                        views[name] = (_dense(lo), _dense(hi))
                    else:  # tile / value views are dense by construction
                        views[name] = (lo, hi)
                elif const_expr(kind in ("row", "col")):
                    views[name] = _dense(frags[name])
                elif const_expr(
                    kind == "tile" and getattr(ops_by_name[name], "elems_per_acc", 1) == 2
                ):
                    xy_elem = cute.recast_tensor(
                        frags[name], getattr(self, f"_tile_elem_dtype_{name}")
                    )
                    views[name] = _pair_views(
                        xy_elem.to(Float32)
                        if const_expr(ops_by_name[name].convert_dtype)
                        else xy_elem
                    )
                else:
                    views[name] = frags[name]

            if const_expr(d_is_double):
                d_elem_dtype = self._d_elem_dtype
                d_convert = self._epi_mod_d_store.convert_dtype
                dxy = cute.make_rmem_tensor(
                    alt_shape, Float32 if const_expr(d_convert) else d_elem_dtype
                )
                d_view = _pair_views(dxy)
                d_out = None
            else:
                d_out = (
                    cute.make_rmem_tensor(tRS_rD.layout.shape, self.d_dtype)
                    if const_expr(raw_d)
                    else tRS_rD
                )
                d_view = _pair_views(d_out) if const_expr(paired) else d_out

            out_bufs = []
            out_views = []
            for oname in self._epi_mod_outputs:
                op = ops_by_name[oname]
                if const_expr(op.elems_per_acc == 2):
                    o_dt = (
                        Float32
                        if const_expr(op.convert_dtype)
                        else getattr(self, f"_tile_elem_dtype_{oname}")
                    )
                    obuf = cute.make_rmem_tensor(alt_shape, o_dt)
                    oview = _pair_views(obuf)
                elif const_expr(op.elems_per_acc == 0.5):
                    obuf = cute.make_rmem_tensor(alt_shape, _out_dtype(oname))
                    oview = obuf
                else:
                    obuf = cute.make_rmem_tensor(tRS_rD.layout.shape, _out_dtype(oname))
                    oview = _pair_views(obuf) if const_expr(paired) else obuf
                out_bufs.append(obuf)
                out_views.append(oview)

            sink_tmps, sink_views = self._make_sink_tmps(
                ops_by_name,
                tRS_rD.layout.shape,
                alt_shape=alt_shape,
                alt_epa=0.5 if paired else 2,
                split_base=paired,
            )
            vectorize = const_expr(self.arch == 100 and self._epi_mod_vectorize is not False)
            for i in cutlass.range(n_iters, unroll_full=paired, vectorize=vectorize):
                kw = {
                    name: (
                        (lambda v, _n=name, _i=i: ops_by_name[_n].fn_apply(self, views[_n], _i, v))
                        if kind == "apply"
                        else views[name]
                        if kind == "scalar"
                        else Pair(views[name][0][i], views[name][1][i])
                        if isinstance(views[name], tuple)
                        else views[name][i]
                    )
                    for name, kind in self._epi_mod_operands
                }
                acc_val = Pair(acc0[i], acc1[i]) if const_expr(paired) else tRS_rD[i]
                res = fn(acc_val, **base_kw, **kw)
                if const_expr("D" in res):
                    d = res["D"]
                    if const_expr(isinstance(d_view, tuple)):
                        d_view[0][i], d_view[1][i] = d[0], d[1]
                    else:
                        d_view[i] = d
                for oname, oview in zip(self._epi_mod_outputs, out_views):
                    v = res[oname]
                    if const_expr(isinstance(oview, tuple)):
                        if const_expr(paired):
                            assert isinstance(v, Pair), (
                                f"output {oname!r} has elems_per_acc=1 (expects a Pair in "
                                "mode='acc_pair'); pass elems_per_acc=0.5 for a half-width scalar"
                            )
                        oview[0][i], oview[1][i] = v[0], v[1]
                    else:
                        if const_expr(paired):
                            assert not isinstance(v, Pair), (
                                f"output {oname!r} has elems_per_acc=0.5 (expects a scalar); "
                                "pass elems_per_acc=1 for a Pair"
                            )
                        oview[i] = v
                for sname, sview in zip(self._epi_mod_sinks, sink_views):
                    v = res[sname]
                    if const_expr(isinstance(sview, tuple)):
                        sview[0][i], sview[1][i] = v[0], v[1]
                    else:
                        sview[i] = v

            if const_expr(d_is_double):
                _pack_double_elem_frag(dxy, d_elem_dtype, d_convert, tRS_rD)
            outs = []
            for oname, obuf in zip(self._epi_mod_outputs, out_bufs):
                op = ops_by_name[oname]
                if const_expr(op.elems_per_acc == 2):
                    ofrag = cute.make_rmem_tensor(tRS_rD.layout.shape, Float32)
                    _pack_double_elem_frag(
                        obuf, getattr(self, f"_tile_elem_dtype_{oname}"), op.convert_dtype, ofrag
                    )
                    outs.append(ofrag)
                else:
                    outs.append(obuf)
            outs = tuple(outs)
            self._flush_sinks(ops_by_name, epi_loop_tensors, sink_tmps)
            return ((d_out,) + outs) if const_expr(raw_d) else outs

        outs = tuple(
            cute.make_rmem_tensor(tRS_rD.layout.shape, _out_dtype(oname))
            for oname in self._epi_mod_outputs
        )
        raw_d = const_expr(self._epi_returns_d)
        d_out = (
            cute.make_rmem_tensor(tRS_rD.layout.shape, self.d_dtype)
            if const_expr(raw_d)
            else tRS_rD
        )
        # Sink values are collected into a plain fragment per sink op (a
        # (val, scale) fragment pair for scaled reduces), then handed to the
        # op's fn_sink_flush (fragment-level: the op owns the fold into its —
        # possibly aliased, possibly coupled — accumulators).
        sink_tmps, _ = self._make_sink_tmps(ops_by_name, tRS_rD.layout.shape)
        # Names written by the fn, in collection order after "D".
        val_names = self._epi_mod_outputs + self._epi_mod_sinks
        val_frags = outs + sink_tmps
        if const_expr(self.arch == 100 and cute.size(tRS_rD) % 2 == 0):
            # Packed f32x2 lanes: same loop shape as the hand-written SM100 mixins.
            for i in cutlass.range(cute.size(tRS_rD) // 2, unroll_full=True):
                kw = {
                    name: (
                        (lambda v, _n=name, _i=i: ops_by_name[_n].fn_apply(self, frags[_n], _i, v))
                        if kind == "apply"
                        else frags[name]
                        if kind == "scalar"
                        else (
                            F2(frags[name][2 * i], frags[name][2 * i + 1])
                            if frags[name].element_type == Float32
                            else (frags[name][2 * i], frags[name][2 * i + 1])
                        )
                        if name in raw_names
                        else F16Lanes(frags[name][2 * i], frags[name][2 * i + 1])
                        if name in mixed_names
                        else F2(frags[name][2 * i], frags[name][2 * i + 1])
                    )
                    for name, kind in self._epi_mod_operands
                }
                res = fn(F2(tRS_rD[2 * i], tRS_rD[2 * i + 1]), **base_kw, **kw)
                if const_expr("D" in res):
                    d = res["D"]
                    d_out[2 * i], d_out[2 * i + 1] = d[0], d[1]
                for vname, vfrag in zip(val_names, val_frags):
                    if const_expr(isinstance(vfrag, tuple)):
                        v, s = res[vname]
                        vfrag[0][2 * i], vfrag[0][2 * i + 1] = v[0], v[1]
                        vfrag[1][2 * i], vfrag[1][2 * i + 1] = s[0], s[1]
                    else:
                        v = res[vname]
                        vfrag[2 * i], vfrag[2 * i + 1] = v[0], v[1]
        else:
            for i in cutlass.range(cute.size(tRS_rD), unroll_full=True):
                kw = {
                    name: (
                        (lambda v, _n=name, _i=i: ops_by_name[_n].fn_apply(self, frags[_n], _i, v))
                        if kind == "apply"
                        else (frags[name] if kind == "scalar" else frags[name][i])
                    )
                    for name, kind in self._epi_mod_operands
                }
                res = fn(tRS_rD[i], **base_kw, **kw)
                if const_expr("D" in res):
                    d_out[i] = res["D"]
                for vname, vfrag in zip(val_names, val_frags):
                    if const_expr(isinstance(vfrag, tuple)):
                        v, s = res[vname]
                        vfrag[0][i], vfrag[1][i] = v, s
                    else:
                        vfrag[i] = res[vname]
        self._flush_sinks(ops_by_name, epi_loop_tensors, sink_tmps)
        return ((d_out,) + outs) if const_expr(raw_d) else outs
