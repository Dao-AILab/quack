# Copyright (c) 2026, QuACK team.
"""Helpers shared by the dispatch tests."""

from __future__ import annotations

import torch
from quack.dispatch.runtime import OPS
from quack.softmax import _softmax_fwd
from quack.rmsnorm import (
    rmsnorm_fwd,
    rmsnorm_ref,
)


DTYPES = [torch.bfloat16, torch.float16, torch.float32]


TOL = {torch.bfloat16: 2e-2, torch.float16: 2e-3, torch.float32: 1e-5}


def _fwd_op():
    return OPS["quack::_softmax_fwd"]


def _delta(op, before):
    after = op.stats()
    return {k: after[k] - before[k] for k in after if after[k] != before[k]}


def _ref(x):
    return torch.softmax(x.float(), dim=-1)


def _check_fwd(x, out=None):
    out = torch.empty_like(x, memory_format=torch.contiguous_format) if out is None else out
    ref = _ref(x)  # before the call: x may alias out
    _softmax_fwd(x, out)
    torch.testing.assert_close(out.float(), ref, atol=TOL[x.dtype], rtol=TOL[x.dtype])
    return out


def _layouts(dtype, M=5, N=256):
    """name -> (x, out) pairs covering what the key must tell apart."""
    g = lambda *s: torch.randn(*s, device="cuda", dtype=dtype)
    cases = {"contiguous": (g(M, N), None)}
    buf = g(M * N + 1)
    cases["misaligned_ptr"] = (buf[1:].view(M, N), None)
    cases["padded_rows"] = (g(M, N + 8)[:, :N], None)
    cases["odd_row_pitch"] = (g(M, N + 3)[:, :N], None)
    cases["transposed"] = (g(N, M).t(), None)
    cases["row_step"] = (g(2 * M, N)[::2], None)
    obuf = torch.empty(M * N + 1, device="cuda", dtype=dtype)
    cases["misaligned_out"] = (g(M, N), obuf[1:].view(M, N))
    x = g(M, N)
    cases["in_place"] = (x, x)
    return cases


BF = torch.bfloat16


def _gemm_op():
    return OPS["quack::gemm_epi_n"]


def _g(*shape, dtype=BF, scale=0.05):
    return torch.randn(*shape, device="cuda", dtype=dtype) * scale


def _close(got, ref, tol=2e-2):
    torch.testing.assert_close(got.float(), ref, atol=tol, rtol=tol)


def _mm(a, b):
    return a.float() @ b.float()


_KEYS_OP = None


def _keys_op():
    global _KEYS_OP
    if _KEYS_OP is None:
        from quack.dispatch import BODY, Dispatch
        from quack.dispatch.runtime import DispatchOp

        def sig(s, ins, outs, fs, ints, dyn, eps, flag, opt):
            pass

        _KEYS_OP = DispatchOp(
            "quack_test::keys",
            "(str s, Tensor[] ins, Tensor(a2!)[] outs, float[] fs, int[] ints, str dyn, "
            "float eps, bool flag, Tensor? opt) -> ()",
            Dispatch(lambda k: BODY, pass_scalars=("fs", "eps"), policy_arg="dyn"),
            sig,
        )
    return _KEYS_OP


def _key_args(M=48, N=96, **over):
    g = lambda *s: torch.randn(*s, device="cuda", dtype=torch.bfloat16)
    a = dict(
        s="digest-0123456789abcdef-meta",
        ins=[g(M, 32), g(32, N), g(N)],
        outs=[torch.empty(M, N, device="cuda", dtype=torch.float32)],
        fs=[0.5, 2.0],
        ints=[3],
        dyn="9,-2,3,8,64,512",  # slots 0 (ins[0]) and 3 (outs[0]): M bucketed
        eps=1e-6,
        flag=True,
        opt=None,
    )
    a.update(over)
    return tuple(a.values())


def _stats_delta(name, before):
    return _delta(OPS[name], before)


def _tup(v):
    return v if isinstance(v, tuple) else (v,)


def _varlen_ref(a, b, cu):
    e = cu.tolist()
    return torch.cat([_mm(a[e[i] : e[i + 1]], b[i]) for i in range(len(e) - 1)])


def _rms_ref(a, b):
    acc = _mm(a, b)
    return acc, torch.rsqrt(acc.square().mean(dim=-1) + 1e-6)


def _rms_fwd(x, w):
    return rmsnorm_fwd(x, weight=w, store_rstd=True)[0]


def _rms_close(got, x, w, same_kernel=True):
    """Against the float32 reference, and bit for bit against eager quack when both ran
    the same kernel (kernels of different vector widths may round an element apart)."""
    if same_kernel:
        eager = _rms_fwd(x, w)
        diff = (got.float() - eager.float()).abs()
        assert torch.equal(got, eager), (
            f"compiled result differs from eager quack: max {diff.max().item()}, "
            f"{int((diff > 0).sum())} of {diff.numel()} elements"
        )
    ref = rmsnorm_ref(x.float(), w.float())
    torch.testing.assert_close(got.float(), ref, atol=5e-2, rtol=5e-2)
