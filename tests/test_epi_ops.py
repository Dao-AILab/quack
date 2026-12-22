import cutlass
import cutlass.cute as cute
import pytest

from quack.epilogue.ops import ColVecReduce, DStore, EpiSmemBytes, RowVecLoad, TileLoad, TileStore
from quack.layout_utils import convert_layout_zero_stride
from quack.testing.trace import run_traced

# smem_bytes needs a live MLIR context for cute layout algebra. run_traced,
# not `with ir.Context()`: raw contexts corrupt the process (see
# quack.testing.trace).


class _ArgTensor:
    element_type = cutlass.Float32


def test_colvec_reduce_smem_bytes_default_to_direct_write_path():
    op = ColVecReduce("mColVecReduce")

    def check():
        assert op.smem_bytes(_ArgTensor(), (64, 128, 64), (64, 32)) == EpiSmemBytes()

    run_traced(check)


def test_colvec_reduce_smem_bytes_use_atom_layout_n_warp_staging():
    op = ColVecReduce("mColVecReduce")

    # op.smem_bytes is only called for active (non-None) args by the framework;
    # ComposableEpiMixin.epi_smem_bytes filters from `args` before calling.
    def check():
        assert op.smem_bytes(_ArgTensor(), (64, 128, 64), (64, 32), (4, 2, 1)) == EpiSmemBytes(
            unstaged=64 * 1 * 4
        )

    run_traced(check)


def test_vecload_smem_bytes_are_unstaged():
    op = RowVecLoad("mRowVecBroadcast")

    def check():
        assert op.smem_bytes(_ArgTensor(), (64, 128, 64), (64, 32)) == EpiSmemBytes(
            unstaged=128 * 4
        )

    run_traced(check)


def test_tile_store_smem_bytes_are_d_staged():
    op = TileStore("mAuxOut")

    def check():
        assert op.smem_bytes(_ArgTensor(), (64, 128, 64), (64, 32)) == EpiSmemBytes(
            d_stage=64 * 32 * 4
        )

    run_traced(check)


def test_tile_load_smem_accounting_is_c_stage():
    op = TileLoad("mTile")

    def check():
        assert op.smem_bytes(_ArgTensor(), (64, 128, 64), (64, 32)) == EpiSmemBytes(
            c_stage=64 * 32 * 4
        )

    run_traced(check)


def test_convert_dtype_config_keys_and_validation():
    assert TileLoad("c").convert_dtype is True
    assert TileLoad("c", convert_dtype=False).convert_dtype is False
    assert TileLoad("c").config_key() != TileLoad("c", convert_dtype=False).config_key()
    assert TileLoad("c").config_key() != TileLoad("c", elems_per_acc=2).config_key()
    assert TileStore("aux").config_key() != TileStore("aux", convert_dtype=False).config_key()
    assert TileStore("aux").config_key() != TileStore("aux", elems_per_acc=0.5).config_key()
    assert TileStore("aux").config_key() != TileStore("aux", elems_per_acc=2).config_key()
    assert DStore().config_key() != DStore(convert_dtype=False).config_key()
    assert DStore().config_key() != DStore(elems_per_acc=2).config_key()
    assert TileLoad("c", convert_dtype=False).supports_swap_ab is True
    assert TileLoad("c", elems_per_acc=2).supports_swap_ab is False
    assert TileStore("aux", elems_per_acc=0.5).supports_swap_ab is False
    assert TileStore("aux", elems_per_acc=2).supports_swap_ab is False
    with pytest.raises(ValueError, match="elems_per_acc"):
        TileLoad("c", elems_per_acc=0.5)
    with pytest.raises(ValueError, match="elems_per_acc"):
        DStore(elems_per_acc=0.5)
    with pytest.raises(ValueError, match="elems_per_acc"):
        TileStore("aux", elems_per_acc=True)
    with pytest.raises(ValueError, match="elems_per_acc"):
        TileStore("aux", elems_per_acc=4)


def test_convert_layout_zero_stride():
    """Verify convert_layout_zero_stride element-by-element across matched,
    mismatched-compact, degenerate, coordinate-tensor, and rejected cases."""

    def _ref_map(inp_layout, ref_layout):
        ref_flat = cute.flatten(ref_layout)
        shapes = [int(ref_flat[i].shape) for i in range(cute.rank(ref_flat))]
        nz = [i for i in range(len(shapes)) if int(ref_flat[i].stride) != 0 and shapes[i] != 1]
        z = [i for i in range(len(shapes)) if i not in nz]
        weights = []
        w = 1
        for s in shapes:
            weights.append(w)
            w *= s

        def _flat_from_digits(val, indices):
            off = 0
            for idx in indices:
                off += (val % shapes[idx]) * weights[idx]
                val //= shapes[idx]
            return off

        n_m = 1
        for i in nz:
            n_m *= shapes[i]
        n_n = 1
        for i in z:
            n_n *= shapes[i]
        expected = {}
        for m in range(n_m):
            for n in range(n_n):
                flat_i = _flat_from_digits(m, nz) + _flat_from_digits(n, z)
                expected[(m, n)] = int(cute.crd2idx(flat_i, inp_layout))
        return n_m, n_n, expected

    def check():
        cases = [
            # 16dp TMEM load reduce state vs tRS_rD-shaped fragment
            (
                cute.make_layout(((8, 4), 1, 1), stride=((1, 8), 0, 0)),
                cute.make_layout((((2, 2, 8), 1), 1, 1), stride=(((0, 8, 0), 0), 0, 0)),
            ),
            # Col-major bf16 D reduce state vs tRS_rD-shaped fragment (1-CTA M=128 / 2-CTA)
            (
                cute.make_layout(((8, 2), 2, 1), stride=((1, 8), 16, 0)),
                cute.make_layout((((2, 2, 4), 1), 2, 1), stride=(((0, 4, 0), 0), 8, 0)),
            ),
            # Aliasing reduce state against itself
            (
                cute.make_layout((((2, 2, 8), 1), 1, 1), stride=(((0, 8, 0), 0), 0, 0)),
                cute.make_layout((((2, 2, 8), 1), 1, 1), stride=(((0, 8, 0), 0), 0, 0)),
            ),
            # 32dp all-zero ref against tRS_rD-shaped fragment
            (
                cute.make_layout(((8, 4), 1, 1), stride=((1, 8), 0, 0)),
                cute.make_layout(((32, 1), 1, 1), stride=((0, 0), 0, 0)),
            ),
            # All-nonzero ref (no zero-stride modes)
            (
                cute.make_layout(((8, 4), 1, 1), stride=((1, 8), 0, 0)),
                cute.make_layout((4, 8), stride=(1, 4)),
            ),
            # Size-1 degenerate and size-1 nonzero mode
            (
                cute.make_layout((1, 1), stride=(0, 0)),
                cute.make_layout((1, 1), stride=(0, 0)),
            ),
            (
                cute.make_layout((2, 1, 2, 4), stride=(1, 0, 2, 4)),
                cute.make_layout((2, 1, 2, 4), stride=(0, 1, 8, 0)),
            ),
            # Non-contiguous matched-shape input with interleaved multi-mode nonzero ref
            (
                cute.make_layout((2, 3, 2, 4), stride=(1, 10, 50, 100)),
                cute.make_layout((2, 3, 2, 4), stride=(0, 1, 0, 3)),
            ),
            # Uniform non-unit stride 1D-coalesceable mismatched input
            (
                cute.make_layout((8, 4), stride=(2, 16)),
                cute.make_layout((((2, 2, 8), 1), 1, 1), stride=(((0, 8, 0), 0), 0, 0)),
            ),
        ]
        for inp, ref in cases:
            out = convert_layout_zero_stride(inp, ref)
            n_m, n_n, expected = _ref_map(inp, ref)
            assert cute.rank(out) == 2
            assert int(cute.size(out, mode=[0])) == n_m
            assert int(cute.size(out, mode=[1])) == n_n
            for m in range(n_m):
                for n in range(n_n):
                    assert int(cute.crd2idx((m, n), out)) == expected[(m, n)]

        # Tensor inputs: rmem fragment + ScaledBasis identity tensor + [None, 0] slice
        ref_16dp = cute.make_layout((((2, 2, 8), 1), 1, 1), stride=(((0, 8, 0), 0), 0, 0))
        rfrag = cute.make_rmem_tensor(((8, 4), 1, 1), cutlass.Float32)
        rfrag_mn = convert_layout_zero_stride(rfrag, ref_16dp)
        assert isinstance(rfrag_mn, cute.Tensor)
        assert int(cute.size(rfrag_mn[None, 0])) == 2

        id_t = cute.make_identity_tensor((2, 2, 8))
        id_ref = cute.make_layout((2, 2, 8), stride=(0, 8, 0))
        id_mn = convert_layout_zero_stride(id_t, id_ref)
        assert isinstance(id_mn, cute.Tensor)
        assert int(cute.size(id_mn, mode=[0])) == 2
        assert int(cute.size(id_mn, mode=[1])) == 16
        assert int(cute.size(id_mn[None, 0])) == 2

        # Non-compact mismatched input must be rejected (would silently corrupt offsets)
        with pytest.raises(AssertionError, match="compact"):
            convert_layout_zero_stride(
                cute.make_layout((3, 4), stride=(1, 8)),
                cute.make_layout((2, 6), stride=(0, 1)),
            )

    run_traced(check)


def test_runtime_epi_loop_selection():
    """Host-only check of EpiOp.supports_runtime_epi_idx and GemmBase._use_runtime_epi_loop."""
    from quack.epilogue.ops import ColVecLoad, RowVecReduce, Scalar
    from quack.epilogue.quantize_out import BlockScaleFactorStore
    from quack.epilogue.rotary import RotaryCosSinTMALoad
    from quack.gemm_kernel.base import GemmBase
    from quack.gemm_kernel.sm100 import GemmSm100

    class _CustomTileLoad(TileLoad):
        pass

    class _CustomTileStore(TileStore):
        pass

    class _CustomDStore(DStore):
        pass

    for op in (
        Scalar("alpha"),
        RowVecLoad("bias"),
        ColVecLoad("rstd"),
        TileLoad("c"),
        TileStore("postact"),
        DStore(),
    ):
        assert op.supports_runtime_epi_idx() is True

    for op in (
        _CustomTileLoad("c"),
        _CustomTileStore("aux"),
        _CustomDStore(),
        RotaryCosSinTMALoad("cs"),
        ColVecReduce("sqsum"),
        RowVecReduce("dbias"),
        BlockScaleFactorStore("sfd"),
    ):
        assert op.supports_runtime_epi_idx() is False

    class _StubGemm(GemmBase):
        _runtime_epi_min_tiles = GemmSm100._runtime_epi_min_tiles

        def __init__(self, ops, *, d_store=None, **kw):
            self._epi_ops = tuple(ops)
            self._d_store = DStore() if d_store is None else d_store
            self.is_persistent = kw.get("is_persistent", True)
            self.use_clc_persistence = kw.get("use_clc_persistence", True)
            self.epi_needs_acc_prepass = kw.get("epi_needs_acc_prepass", False)
            self.split_k = kw.get("split_k", 1)

        def _epi_d_store(self):
            return self._d_store

    ok_ops = (TileLoad("c"), ColVecLoad("rstd"), RowVecLoad("bias"), TileStore("postact"))
    g = _StubGemm(ok_ops)
    assert GemmBase._runtime_epi_min_tiles is None
    assert GemmSm100._runtime_epi_min_tiles == 4
    assert g._use_runtime_epi_loop(4, has_D=True, inline_epi_load=False) is True
    assert g._use_runtime_epi_loop(8, has_D=False, inline_epi_load=False) is True
    assert g._use_runtime_epi_loop(3, has_D=True, inline_epi_load=False) is False
    assert g._use_runtime_epi_loop(4, has_D=True, inline_epi_load=True) is False
    assert (
        _StubGemm((TileLoad("c"),))._use_runtime_epi_loop(4, has_D=True, inline_epi_load=False)
        is False
    )
    assert (
        _StubGemm(ok_ops, is_persistent=False)._use_runtime_epi_loop(
            4, has_D=True, inline_epi_load=False
        )
        is False
    )
    assert (
        _StubGemm(ok_ops, use_clc_persistence=False)._use_runtime_epi_loop(
            4, has_D=True, inline_epi_load=False
        )
        is False
    )
    assert (
        _StubGemm(ok_ops, epi_needs_acc_prepass=True)._use_runtime_epi_loop(
            4, has_D=True, inline_epi_load=False
        )
        is False
    )
    assert (
        _StubGemm(ok_ops, split_k=2)._use_runtime_epi_loop(4, has_D=True, inline_epi_load=False)
        is False
    )
    assert (
        _StubGemm((TileStore("postact"), BlockScaleFactorStore("sf")))._use_runtime_epi_loop(
            4, has_D=False, inline_epi_load=False
        )
        is False
    )
    assert (
        _StubGemm((_CustomTileStore("aux"),))._use_runtime_epi_loop(
            4, has_D=False, inline_epi_load=False
        )
        is False
    )
    assert (
        _StubGemm((TileStore("postact"),), d_store=_CustomDStore())._use_runtime_epi_loop(
            4, has_D=True, inline_epi_load=False
        )
        is False
    )
    assert (
        _StubGemm((TileStore("postact"),), d_store=_CustomDStore())._use_runtime_epi_loop(
            4, has_D=False, inline_epi_load=False
        )
        is True
    )
