# Copyright (c) 2025, Tri Dao.

import pytest
import torch

import cutlass
import cutlass.cute as cute
from cutlass import Float32
from cutlass.cute.runtime import from_dlpack

import cutlass.cute.tensor as cute_tensor

from quack.dsl import cute_tensor_indexing
from quack.dsl.cute_tensor_indexing import _canonicalize_cute_tensor_index
from quack.testing.trace import run_traced


def test_canonicalize_colon_and_ellipsis() -> None:
    assert _canonicalize_cute_tensor_index((1, slice(None), 2)) == (1, None, 2)
    assert _canonicalize_cute_tensor_index((Ellipsis, 2), (4, 5, 6)) == (None, None, 2)
    assert _canonicalize_cute_tensor_index((1, Ellipsis), (4, 5, 6)) == (1, None, None)
    assert _canonicalize_cute_tensor_index((1, Ellipsis, 2), (4, 5, 6, 7)) == (
        1,
        None,
        None,
        2,
    )


def test_canonicalize_hierarchical_colon_and_ellipsis() -> None:
    assert _canonicalize_cute_tensor_index(((1, slice(None)), 2)) == ((1, None), 2)
    assert _canonicalize_cute_tensor_index(((Ellipsis, 1), 2), ((4, 5), 6)) == (
        (None, 1),
        2,
    )
    assert _canonicalize_cute_tensor_index((Ellipsis, (1, slice(None), 2)), (4, (5, 6, 7))) == (
        None,
        (1, None, 2),
    )
    assert _canonicalize_cute_tensor_index(
        (((1, slice(None)), slice(None)), Ellipsis), (((2, 3), 4), 5, 6)
    ) == (((1, None), None), None, None)


def test_canonicalize_single_full_slice() -> None:
    assert _canonicalize_cute_tensor_index(slice(None)) is None
    assert _canonicalize_cute_tensor_index(Ellipsis, (4, 5, 6)) == (None, None, None)


def test_patched_getitem_reaches_real_cute_tensor() -> None:
    # run_traced, not `with ir.Context()`: raw contexts corrupt the process
    # (see quack.testing.trace).
    def check() -> None:
        tensor = cute.make_identity_tensor((2, 3, 4))
        assert str(tensor[:, 1, 2]) == str(tensor[None, 1, 2])
        assert str(tensor[0, ..., 2]) == str(tensor[0, None, 2])

        hierarchical = cute.make_identity_tensor(((2, 3), 4))
        assert str(hierarchical[(..., 1), 2]) == str(hierarchical[(None, 1), 2])

    run_traced(check)


def test_patch_is_idempotent() -> None:
    patched_getitem = cute_tensor._Tensor.__getitem__
    cute_tensor_indexing.patch_cute_tensor_indexing()
    assert cute_tensor._Tensor.__getitem__ is patched_getitem


def test_patched_setitem_forwards_canonicalized_index(monkeypatch) -> None:
    """End-to-end check that the patched __setitem__ canonicalizes `:`/`...`
    and forwards to CuTe's original. Guards against signature regressions in
    cute._Tensor.__setitem__ that would otherwise only surface in kernel code.
    """
    captured: list[tuple[object, object]] = []

    def spy(self, idx, data, *, loc=None, ip=None):
        captured.append((idx, data))

    monkeypatch.setattr(cute_tensor._Tensor, "_quack_original_setitem", spy, raising=False)
    monkeypatch.setattr(cute_tensor._Tensor, "__setitem__", cute_tensor_indexing._make_setitem(spy))

    def check() -> None:
        tensor = cute.make_identity_tensor((2, 3, 4))
        tensor[:, 1, 2] = "sentinel"
        tensor[0, ..., 2] = "sentinel2"

    run_traced(check)

    assert captured == [((None, 1, 2), "sentinel"), ((0, None, 2), "sentinel2")]


def test_rejects_unsupported_python_slices() -> None:
    with pytest.raises(ValueError, match="only supports full slices"):
        _canonicalize_cute_tensor_index((1, slice(0, 2)))
    with pytest.raises(ValueError, match="only supports full slices"):
        _canonicalize_cute_tensor_index(((1, slice(0, 2)), 3))


@pytest.mark.parametrize("idx", [(Ellipsis, Ellipsis), (0, Ellipsis, Ellipsis)])
def test_rejects_multiple_ellipses(idx) -> None:
    with pytest.raises(ValueError, match="at most one ellipsis"):
        _canonicalize_cute_tensor_index(idx, (2, 3, 4))


def test_ellipsis_error_message_includes_offending_index() -> None:
    with pytest.raises(ValueError, match=r"in \(Ellipsis, 2\)"):
        _canonicalize_cute_tensor_index((Ellipsis, 2))
    with pytest.raises(ValueError, match="expand ellipsis"):
        _canonicalize_cute_tensor_index(Ellipsis)


def test_tensor_ssa_top_level_slices_reach_upstream_unchanged() -> None:
    captured: list[object] = []

    def spy(self, idx, *, loc=None, ip=None):
        captured.append(idx)

    getitem = cute_tensor_indexing._make_getitem(spy, forward_top_level_slices=True)

    def check() -> None:
        frg = cute.full((4, 2), 1.0, Float32)
        for idx in (slice(2, 6), slice(None), (slice(None), 1), Ellipsis):
            getitem(frg, idx)

    run_traced(check)

    assert captured == [slice(2, 6), slice(None), (None, 1), (None, None)]


def _upstream_tensor_ssa_supports_linear_slices() -> bool:
    # Clean up once QuACK requires >= 4.9.0 (linear slices are always supported there).
    supported: list[bool] = []

    def check() -> None:
        frg = cute.full((4, 2), 1.0, Float32)
        try:
            cute_tensor.TensorSSA._quack_original_getitem(frg, slice(2, 6))
        except ValueError:
            supported.append(False)
        else:
            supported.append(True)

    run_traced(check)
    return supported[0]


# Index spellings applied to a (4, 2) TensorSSA. Slices are not hashable on all supported
# Pythons, so the kernel takes the spelling as a Constexpr key into this table.
_TENSOR_SSA_INDICES = {
    "[2:6]": slice(2, 6),
    "[1:7:2]": slice(1, 7, 2),
    "[:]": slice(None),
    "[...]": Ellipsis,
    "[:, 1]": (slice(None), 1),
    "[1, :]": (1, slice(None)),
    "[..., 1]": (Ellipsis, 1),
}
_traced_result_shapes: list[object] = []


@cute.kernel
def _tensor_ssa_index_kernel(x: cute.Tensor, out: cute.Tensor, key: cutlass.Constexpr):
    frg = cute.make_rmem_tensor(cute.make_layout((4, 2)), x.element_type)
    cute.autovec_copy(cute.make_tensor(x.iterator, frg.layout), frg)
    res = frg.load()[_TENSOR_SSA_INDICES[key]]
    _traced_result_shapes.append(res.shape)
    res_frg = cute.make_rmem_tensor(res.shape, x.element_type)
    res_frg.store(res)
    cute.autovec_copy(res_frg, cute.make_tensor(out.iterator, res_frg.layout))


@cute.jit
def _launch_tensor_ssa_index(x: cute.Tensor, out: cute.Tensor, key: cutlass.Constexpr):
    _tensor_ssa_index_kernel(x, out, key).launch(grid=(1, 1, 1), block=(1, 1, 1))


def _run_tensor_ssa_index(key: str) -> tuple[torch.Tensor, object]:
    # Element k of the (4, 2) fragment (column-major, same order as frg[k]) is x[k].
    x = torch.arange(1, 9, dtype=torch.float32, device="cuda")
    out = torch.full((8,), -1.0, dtype=torch.float32, device="cuda")
    _traced_result_shapes.clear()
    cute.compile(_launch_tensor_ssa_index, from_dlpack(x), from_dlpack(out), key)(
        from_dlpack(x), from_dlpack(out)
    )
    torch.cuda.synchronize()
    return out.cpu(), _traced_result_shapes[-1]


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@requires_cuda
@pytest.mark.parametrize(
    "key, expected_idx",
    [("[2:6]", [2, 3, 4, 5]), ("[1:7:2]", [1, 3, 5]), ("[:]", list(range(8)))],
)
def test_tensor_ssa_top_level_slice_is_upstream_linear_slice(key, expected_idx) -> None:
    """frg[a:b:c] and frg[:] keep CuTe's meaning: a 1-D run in frg[k] order on CuTe-DSL
    versions that support it (>= 4.9), an error on versions that do not."""
    if not _upstream_tensor_ssa_supports_linear_slices():
        with pytest.raises(ValueError, match="Expected Coord"):
            _run_tensor_ssa_index(key)
        return
    out, shape = _run_tensor_ssa_index(key)
    n = len(expected_idx)
    assert shape == (n,)
    expected = torch.arange(1, 9, dtype=torch.float32)[expected_idx]
    torch.testing.assert_close(out[:n], expected, rtol=0, atol=0)
    assert torch.all(out[n:] == -1.0)


@requires_cuda
@pytest.mark.parametrize(
    "key, expected_shape, expected_idx",
    [
        ("[...]", (4, 2), list(range(8))),
        ("[:, 1]", (4,), [4, 5, 6, 7]),
        ("[1, :]", (2,), [1, 5]),
        ("[..., 1]", (4,), [4, 5, 6, 7]),
    ],
)
def test_tensor_ssa_keep_mode_sugar(key, expected_shape, expected_idx) -> None:
    out, shape = _run_tensor_ssa_index(key)
    n = len(expected_idx)
    assert shape == expected_shape
    expected = torch.arange(1, 9, dtype=torch.float32)[expected_idx]
    torch.testing.assert_close(out[:n], expected, rtol=0, atol=0)
    assert torch.all(out[n:] == -1.0)
