# Copyright (c) 2026, QuACK team.
"""The dispatch key: what a call looks like to the code that picks its kernel.

A key reduces each tensor argument to its dtype, rank, device, pointer alignment (bytes,
capped at 256), whether it is empty / contiguous / shares storage with an earlier
argument, and per dim a size and a stride divisibility. A dim declared FREE is reduced to
*which other dynamic dims it equals*; a bucketed dim additionally to its bucket. Scalars
declared pass-through are absent.

:class:`KeyLayout` turns live arguments into key tokens (``encode``, the Python mirror
of ``NativeOp::make_key`` in ``_dispatch.cpp``, token for token) and tokens into the
:class:`KeyView` a ``resolve`` function receives (``decode``). The view is built from the
tokens alone, so a resolve function cannot read anything the key leaves out.
"""

from __future__ import annotations

import functools
import math
import re
import struct
from typing import Any, NamedTuple, Optional, Sequence

import torch

__all__ = [
    "DynamicDim",
    "KeyLayout",
    "KeyView",
    "PASSED",
    "TensorKey",
    "key_vecsize",
    "parse_policies",
]

MAX_KEY = 512  # tokens; calls needing more go to the op's body
MAX_BINS = 200  # bin edges per dim policy (a bucket index must fit its 8 key bits)
MAX_POLICIES = 16  # dim policy records per call
MAX_POLICY_INTS = 128  # ints in a call's dim policies
MAX_SLOTS = 32  # tensors per call
MAX_DYN = 16  # distinct dynamic sizes in one key
MAX_POOL = 64  # elements in all of a call's float lists, and in all its int lists
MAX_RANK = 8

# Token tags (first token of each non-tensor argument), shared with _dispatch.cpp.
T_NONE_TENSOR = -1  # an absent optional tensor (it still owns a tensor slot)
T_FLOAT = 2
T_INT = 3
T_BOOL = 4
T_STR = 5
T_TENSOR_LIST = 6
T_FLOAT_LIST = 7
T_INT_LIST = 8
T_EMPTY_LIST = 9
T_NONE = 10  # an absent optional scalar
# A tensor starts with a header token >= 1 << 32 (dtype code in the high bits).

# dtype vocabulary shared with _dispatch.cpp: (DLPack code << 8) | bits.
DTYPE_CODE = {
    torch.float32: (2 << 8) | 32,
    torch.float16: (2 << 8) | 16,
    torch.bfloat16: (4 << 8) | 16,
    torch.float64: (2 << 8) | 64,
    torch.int8: (0 << 8) | 8,
    torch.int16: (0 << 8) | 16,
    torch.int32: (0 << 8) | 32,
    torch.int64: (0 << 8) | 64,
    torch.uint8: (1 << 8) | 8,
    torch.bool: (6 << 8) | 8,
}
for _name, _code in (
    ("float8_e4m3fn", (10 << 8) | 8),
    ("float8_e5m2", (12 << 8) | 8),
    ("float8_e8m0fnu", (14 << 8) | 8),
    ("float4_e2m1fn_x2", (17 << 8) | 4),
):
    if hasattr(torch, _name):
        DTYPE_CODE[getattr(torch, _name)] = _code
CODE_DTYPE = {v: k for k, v in DTYPE_CODE.items()}


# The tensor types whose metadata methods are torch's own.
_PLAIN_TENSORS = (torch.Tensor, torch.nn.Parameter)


class Sentinel:
    def __init__(self, name: str):
        self._name = name

    def __repr__(self):
        return self._name


PASSED = Sentinel("PASSED")  # a scalar declared pass-through: not readable in resolve()


class DynamicDim(Exception):
    """resolve() tried to read a size its op declared FREE (or bucketed)."""


def f64_bits(v: float) -> int:
    return struct.unpack("<q", struct.pack("<d", float(v)))[0]


def bits_f64(b: int) -> float:
    return struct.unpack("<d", struct.pack("<q", b))[0]


def stride_token(s: int) -> int:
    """A stride as its divisibility: 0, 1, -1 (odd, not 1), or gcd(stride, 128)."""
    return s if s <= 1 else (-1 if s & 1 else min(s & -s, 128))


class _Dim(NamedTuple):
    size: Optional[int]  # exact size, or None when dynamic
    eq: Optional[int]  # equality class among dynamic dims
    lo: Optional[int]  # bucket (lo, hi]; hi None past the last edge
    hi: Optional[int]
    rep: Optional[int]  # bucket representative (the upper edge, like bucket_dim)
    stride: int  # see stride_token


class TensorKey:
    """What resolve() may know about one tensor argument."""

    __slots__ = (
        "dtype",
        "ndim",
        "device",
        "align",
        "empty",
        "contiguous",
        "alias",
        "same_view",
        "_dims",
    )

    def __init__(self, dtype, ndim, device, align, empty, contiguous, alias, same_view, dims):
        self.dtype = dtype
        self.ndim = ndim
        self.device = device
        self.align = align  # pointer alignment in bytes, capped at 256
        self.empty = empty  # numel() == 0
        self.contiguous = contiguous
        self.alias = alias  # earliest slot sharing this storage, or None
        self.same_view = same_view  # ... and it is the identical view (dtype included)
        self._dims = dims

    @classmethod
    def fresh(cls, dims: Sequence[_Dim], dtype, device, empty: bool) -> "TensorKey":
        """The key of a tensor about to be allocated with these dims: contiguous,
        256-byte aligned, aliasing nothing. Only its leading dim may be dynamic."""
        if any(d.size is None for d in dims[1:]):
            raise DynamicDim("an output may only be dynamic in its leading dim")
        out, stride = [], 1
        for d in reversed(dims):
            out.append(d._replace(stride=stride_token(stride)))
            stride *= d.size if d.size is not None else 1
        return cls(dtype, len(dims), device, 256, empty, True, None, False, tuple(out[::-1]))

    def _d(self, d: int) -> _Dim:
        return self._dims[d]

    def _leading_dim(self, d: int) -> int:
        if not -self.ndim <= d < self.ndim:
            raise IndexError(f"leading dim {d} out of range for rank {self.ndim}")
        return d % self.ndim

    # ------------------------------------------------------------------ sizes
    def size(self, d: int) -> int:
        """Exact size of a dim (raises :class:`DynamicDim` for FREE / bucketed dims)."""
        s = self._d(d).size
        if s is None:
            raise DynamicDim(f"dim {d} is dynamic; resolve() may not depend on its size")
        return s

    def is_dynamic(self, d: int) -> bool:
        return self._d(d).size is None

    def bucket(self, d: int) -> tuple:
        """``(lo, hi]`` of a bucketed dim (``hi`` None past the last edge)."""
        dim = self._d(d)
        if dim.rep is None:
            raise DynamicDim(f"dim {d} is not bucketed")
        return dim.lo, dim.hi

    def rep(self, d: int) -> int:
        """A size standing for the dim's whole class: exact, or the bucket representative."""
        dim = self._d(d)
        if dim.size is not None:
            return dim.size
        if dim.rep is None:
            raise DynamicDim(f"dim {d} is FREE; it has no representative size")
        return dim.rep

    def same_size(self, d: int, other: "TensorKey", od: int) -> bool:
        a, b = self._d(d), other._d(od)
        if a.size is not None or b.size is not None:
            return a.size == b.size
        return a.eq == b.eq

    def same_shape(self, other: "TensorKey") -> bool:
        return self.ndim == other.ndim and all(
            self.same_size(d, other, d) for d in range(self.ndim)
        )

    # ----------------------------------------------------------------- layout
    def stride1(self, d: int) -> bool:
        return self._d(d).stride == 1

    def stride_div(self, d: int) -> int:
        """Largest power of two (<= 128) dividing the stride; 0 for a stride of 0."""
        return abs(self._d(d).stride)

    def rows_contiguous(self) -> bool:
        """Unit stride along the last dim (or that dim has at most one element): what
        ``ensure_last_dim_contiguous`` would leave untouched."""
        last = self._dims[-1]
        return last.stride == 1 or (last.size is not None and last.size <= 1)

    def align_elems(self, leading_dim: int = -1, max_bytes: int = 16) -> int:
        """Key-side :func:`quack.compile_utils.tensor_align_elems`: element divisibility
        guaranteed by the pointer and every non-leading stride."""
        elem = self.dtype.itemsize
        if elem < 1 or elem > max_bytes or self.align % elem != 0:
            return 1
        ld = self._leading_dim(leading_dim)
        g = math.gcd(max_bytes // elem, self.align // elem)
        for d in range(self.ndim):
            if d != ld:
                g = math.gcd(g, self.stride_div(d))
        return g

    def fits(self, div: int = 1, leading_dim: Optional[int] = -1, broadcast: bool = False) -> bool:
        """Does the key prove the layout contract of ``make_fake_tensor(dtype, shape, div,
        leading_dim)``: unit stride on ``leading_dim``, every other stride a multiple of
        ``div`` elements, and a base pointer aligned to ``div`` elements? Strides of dims
        with an exact size <= 1 are not constrained.

        A stride of 0 on another dim (rows that are one row) is refused unless
        ``broadcast``: a kernel that reads element by element or row by row does not mind
        it, one that describes the tensor to the hardware (TMA) does. A fully dynamic
        scalar layout (no leading dim, div=1) accepts it either way."""
        if self.ndim == 0 or (leading_dim is None and div == 1):
            return True
        ld = None if leading_dim is None else self._leading_dim(leading_dim)
        for d in range(self.ndim):
            dim = self._dims[d]
            if dim.size is not None and dim.size <= 1:
                continue
            if d == ld:
                # torch calls a tensor contiguous whatever the stride of a dim that holds
                # one element. The key cannot see that of a FREE last dim, so it takes
                # torch's word: contiguous means unit stride there wherever it matters.
                if dim.stride != 1 and not (self.contiguous and d == self.ndim - 1):
                    return False
            elif (dim.stride == 0 and not broadcast) or (div > 1 and abs(dim.stride) % div != 0):
                return False
        return div <= 1 or self.align % (div * self.dtype.itemsize) == 0

    def __repr__(self):
        dims = ", ".join(
            f"{'?' if x.size is None else x.size}"
            + (f"~{x.rep}" if x.size is None and x.rep is not None else "")
            + f"/{x.stride}"
            for x in self._dims
        )
        return f"TensorKey({self.dtype}, [{dims}], align={self.align})"


def key_vecsize(N: int, *keys: Optional[TensorKey]) -> int:
    """Key-side :func:`quack.compile_utils.common_vecsize`: the largest vector width
    dividing ``N`` and every (non-None) tensor's pointer and row-stride alignment."""
    return math.gcd(N, *(k.align_elems() for k in keys if k is not None))


class KeyView:
    """Decoded key handed to resolve(): one entry per op argument, by name."""

    def __init__(self, names: Sequence[str], values: Sequence[Any]):
        # Schema names own the attribute namespace. Call helpers as KeyView.tensors(view)
        # etc., since a perfectly valid argument can itself be named "tensors".
        self.__dict__.update(zip(names, values, strict=True))

    def __getitem__(self, name: str) -> Any:
        return vars(self)[name]

    def tensors(self):
        """Every tensor key in the view, in slot order."""
        for v in vars(self).values():
            for t in v if isinstance(v, tuple) else (v,):
                if isinstance(t, TensorKey):
                    yield t

    def slots(self, tensor_arg: Sequence[bool]) -> dict:
        """``(argument position, list element or None) -> flat tensor slot``. Slots are
        numbered in argument order; an absent optional tensor still owns one."""
        out, n = {}, 0
        for p, v in enumerate(vars(self).values()):
            if isinstance(v, TensorKey) or (v is None and tensor_arg[p]):
                out[(p, None)] = n
                n += 1
            elif isinstance(v, tuple) and v and isinstance(v[0], TensorKey):
                for j in range(len(v)):
                    out[(p, j)] = n + j
                n += len(v)
        return out

    def __repr__(self):
        return "KeyView(" + ", ".join(f"{n}={v!r}" for n, v in vars(self).items()) + ")"


def parse_policies(spec) -> list[tuple[int, int, tuple]]:
    """Dim policies as flat ``slot_mask, dim, nbins, *bins`` records (a list of ints, or
    the comma-separated string a ``policy_arg`` carries) -> ``[(slot_mask, dim, bins)]``.
    Bit s of slot_mask selects flat tensor slot s; no bins means FREE. Raises ValueError
    for records the native runtime would not accept either."""
    if isinstance(spec, str):
        if spec and not _POLICY_STR.fullmatch(spec):
            raise ValueError(f"malformed dim policies: {spec!r}")
        spec = [int(v) for v in spec.split(",")] if spec else []
    recs, i = [], 0
    ok = len(spec) <= MAX_POLICY_INTS and all(
        type(v) is int and -(1 << 62) < v < 1 << 62 for v in spec
    )
    while ok and i < len(spec):
        mask, dim, nb = (*spec[i : i + 3], -1, -1, -1)[:3]  # -1: the record is cut short
        ok = (
            0 <= nb <= MAX_BINS
            and i + 3 + nb <= len(spec)
            and len(recs) < MAX_POLICIES
            and 0 <= mask < 1 << MAX_SLOTS
            and -MAX_RANK <= dim < MAX_RANK
        )
        edges = tuple(spec[i + 3 : i + 3 + max(nb, 0)])
        ok = ok and all(a < b for a, b in zip((0, *edges), edges))
        recs.append((mask, dim, edges))
        i += 3 + nb
    if not ok:
        raise ValueError(
            f"malformed dim policies (at most {MAX_BINS} bins per dim, {MAX_POLICY_INTS} "
            f"numbers and {MAX_POLICIES} dims per call): {spec}"
        )
    return recs


_POLICY_STR = re.compile(r"-?[0-9]+(,-?[0-9]+)*")
# An op's static policies, or the few strings its call sites pass: parsed once each.
_policies = functools.lru_cache(maxsize=1024)(parse_policies)


def _policy(recs, slot: int, dim: int, ndim: int) -> Optional[tuple]:
    for mask, d, b in recs:
        if (mask >> slot) & 1 and (d + ndim if d < 0 else d) == dim:
            return b
    return None


def _storage_base(t: torch.Tensor) -> int:
    """Address of the tensor's storage (0 when it has none): two tensors share storage
    exactly when these match."""
    ptr = t.data_ptr()
    return ptr - t.storage_offset() * t.element_size() if ptr else 0


class KeyLayout(NamedTuple):
    """How one op's arguments map to a key."""

    names: tuple  # argument names, in schema order
    float_arg: tuple  # per argument: declared float / float? / float[]
    tensor_arg: tuple  # per argument: declared Tensor / Tensor? (owns a slot even when None)
    pass_arg: tuple  # per argument: a pass-through scalar, absent from the key
    policy: tuple  # static dim policies (flat records, see parse_policies)
    policy_arg: int  # index of the str argument carrying per-call policies, or -1

    def fingerprint(self, args: Sequence[Any]) -> Optional[tuple]:
        """Everything :meth:`encode` reads from the arguments, unprocessed: the key is a
        function of this, so the Python runtime memoizes keys by it and a repeated call
        shape skips the encoding. None when there is no cheap exact fingerprint: only
        plain tensors and builtin scalars have one (a subclass may answer differently)."""
        try:
            return self._fingerprint(args)
        except RuntimeError:  # a tensor that does not answer for its storage or shape
            return None

    def _fingerprint(self, args: Sequence[Any]) -> Optional[tuple]:
        out: list = []
        bases: list = []
        ptrs: list = []
        for i, v in enumerate(args):
            listed = type(v) in (list, tuple)
            as_float, skip = self.float_arg[i], self.pass_arg[i]
            for t in v if listed else (v,):
                kind = type(t)
                if kind in _PLAIN_TENSORS:
                    if as_float or t.layout is not torch.strided:
                        return None  # a tensor standing for a number is read by value
                    dt, ptr = t.dtype, t.data_ptr()
                    base = ptr - t.storage_offset() * dt.itemsize if ptr else 0
                    alias = bases.index(base) if base and base in bases else -1
                    same_ptr = alias >= 0 and ptrs[alias] == ptr
                    bases.append(base)
                    ptrs.append(ptr)
                    # ptr & 255 fixes the alignment class (capped at 256 bytes).
                    out.append((dt, t.device, t.shape, t.stride(), ptr & 255, alias, same_ptr))
                elif t is None:
                    bases.append(0)  # keeps alias indices aligned with the tensor slots
                    ptrs.append(0)
                    out.append(None)
                elif kind is float or (as_float and kind in (int, bool)):
                    # By bit pattern, as the key has it: 0.0 == -0.0 and nan != nan.
                    out.append(float if skip else (float, f64_bits(t)))
                elif kind is int or kind is bool:
                    out.append(kind if skip else (kind, t))
                elif kind is str:
                    out.append((kind, t))
                else:
                    return None
            if listed:
                out.append(len(v))
        return tuple(out)

    def encode(self, args: Sequence[Any]) -> Optional[tuple]:
        """Live arguments -> key tokens; None for arguments the key cannot describe."""
        try:
            recs = _policies(args[self.policy_arg] if self.policy_arg >= 0 else self.policy)
        except ValueError:
            return None
        out: list[int] = []
        slots: list[Optional[torch.Tensor]] = []
        dyn: list[int] = []
        n_floats = n_ints = 0

        def tensor(t: Optional[torch.Tensor]) -> bool:
            slot = len(slots)
            if slot >= MAX_SLOTS:
                return False
            slots.append(t)
            if t is None:
                out.append(T_NONE_TENSOR)
                return True
            dt = DTYPE_CODE.get(t.dtype)
            if dt is None or not t.is_cuda or t.layout is not torch.strided or t.ndim > MAX_RANK:
                return False
            # Earliest slot sharing this tensor's storage. Only "the identical view" is
            # told apart from "some other overlap": offsets may depend on free dims.
            alias = same_view = 0
            base = _storage_base(t)
            for j in range(slot if base else 0):
                o = slots[j]
                if o is not None and _storage_base(o) == base:
                    alias = j + 1
                    same_view = int(
                        o.data_ptr() == t.data_ptr()
                        and o.dtype == t.dtype
                        and o.shape == t.shape
                        and o.stride() == t.stride()
                    )
                    break
            flags = int(t.numel() == 0) | (2 if t.is_contiguous() else 0) | (4 if same_view else 0)
            ptr = t.data_ptr()
            align = 256 if ptr == 0 else min(ptr & -ptr, 256)
            ndim = t.ndim
            out.append((dt << 32) | (ndim << 24) | (alias << 16) | (flags << 8) | 1)
            out.append((t.get_device() << 16) | align)
            for i, (size, s) in enumerate(zip(t.shape, t.stride())):
                b = _policy(recs, slot, i, ndim)
                if b is None:
                    out.append(size)
                else:
                    # -(1 + bucket + 256 * eq): bucket 0 = FREE, else 1 + index of the
                    # first bin edge >= size (1 + nbins past the last edge); eq = which
                    # earlier dynamic dim has exactly this size.
                    bucket = 0
                    if b:
                        bucket = 1 + next((k for k, e in enumerate(b) if size <= e), len(b))
                    if size not in dyn:
                        if len(dyn) >= MAX_DYN:
                            return False
                        dyn.append(size)
                    out.append(-(1 + bucket + 256 * dyn.index(size)))
                out.append(stride_token(s))
            return True

        for i, v in enumerate(args):
            skip = self.pass_arg[i]
            if self.float_arg[i] and v is not None:
                # The schema types a scalar, not the value passed for it (1 for 1.0).
                v = [float(x) for x in v] if isinstance(v, (list, tuple)) else float(v)
            if v is None:
                if self.tensor_arg[i]:
                    if not tensor(None):
                        return None
                else:
                    out.append(T_NONE)
            elif isinstance(v, torch.Tensor):
                if not tensor(v):
                    return None
            elif isinstance(v, (list, tuple)):
                if not v:
                    out.append(T_EMPTY_LIST)
                elif isinstance(v[0], torch.Tensor):
                    out += [T_TENSOR_LIST, len(v)]
                    if not all(tensor(t) for t in v):
                        return None
                elif isinstance(v[0], float):
                    n_floats += len(v)
                    if n_floats > MAX_POOL:
                        return None
                    out += [T_FLOAT_LIST, len(v)]
                    if not skip:
                        out += [f64_bits(x) for x in v]
                elif isinstance(v[0], int) and not isinstance(v[0], bool):
                    n_ints += len(v)
                    if n_ints > MAX_POOL:
                        return None
                    out += [T_INT_LIST, len(v)]
                    if not skip:
                        out += [int(x) for x in v]
                else:
                    return None
            elif isinstance(v, bool):
                out.append(T_BOOL)
                if not skip:
                    out.append(int(v))
            elif isinstance(v, float):
                out.append(T_FLOAT)
                if not skip:
                    out.append(f64_bits(v))
            elif isinstance(v, int):
                out.append(T_INT)
                if not skip:
                    out.append(v)
            elif isinstance(v, str):
                raw = v.encode()
                out += [T_STR, len(raw)]
                for j in range(0, len(raw), 8):
                    chunk = raw[j : j + 8].ljust(8, b"\0")
                    out.append(int.from_bytes(chunk, "little", signed=True))
            else:
                return None
        return tuple(out) if len(out) <= MAX_KEY else None

    def decode(self, key: Sequence[int]) -> KeyView:
        """Key tokens -> the view a resolve function receives."""
        raw: list[Any] = []  # per argument, before dim policies are applied
        pos = 0

        def tensor():
            nonlocal pos
            if key[pos] == T_NONE_TENSOR:
                pos += 1
                return None
            h, h2 = key[pos], key[pos + 1]
            ndim = (h >> 24) & 0xFF
            dims = [(key[pos + 2 + 2 * i], key[pos + 3 + 2 * i]) for i in range(ndim)]
            pos += 2 + 2 * ndim
            return (h, h2, dims)

        for skip in self.pass_arg:
            tag = key[pos]
            if tag == T_NONE_TENSOR or tag >= (1 << 32):
                raw.append(("t", tensor()))
            elif tag in (T_NONE, T_EMPTY_LIST):
                pos += 1
                raw.append(("v", None if tag == T_NONE else ()))
            elif tag == T_TENSOR_LIST:
                n = key[pos + 1]
                pos += 2
                raw.append(("tl", [tensor() for _ in range(n)]))
            elif tag in (T_FLOAT_LIST, T_INT_LIST):
                n = key[pos + 1]
                pos += 2
                if skip:
                    raw.append(("v", (PASSED,) * n))
                else:
                    vals = key[pos : pos + n]
                    pos += n
                    floats = tag == T_FLOAT_LIST
                    raw.append(("v", tuple(bits_f64(b) for b in vals) if floats else tuple(vals)))
            elif tag in (T_FLOAT, T_INT, T_BOOL):
                pos += 1
                if skip:
                    raw.append(("v", PASSED))
                else:
                    value = key[pos]
                    if tag == T_FLOAT:
                        value = bits_f64(value)
                    elif tag == T_BOOL:
                        value = bool(value)
                    raw.append(("v", value))
                    pos += 1
            elif tag == T_STR:
                n = key[pos + 1]
                chunks = key[pos + 2 : pos + 2 + (n + 7) // 8]
                pos += 2 + (n + 7) // 8
                data = b"".join(c.to_bytes(8, "little", signed=True) for c in chunks)[:n]
                raw.append(("v", data.decode()))
            else:
                raise ValueError(f"malformed dispatch key at token {pos}: {tag}")
        if pos != len(key):
            raise ValueError("malformed dispatch key: trailing tokens")

        recs = _policies(raw[self.policy_arg][1] if self.policy_arg >= 0 else self.policy)
        slot = 0

        def view(t):
            nonlocal slot
            s = slot
            slot += 1
            if t is None:
                return None
            h, h2, dims = t
            ndim = (h >> 24) & 0xFF
            alias = (h >> 16) & 0xFF
            flags = (h >> 8) & 0xFF
            out = []
            for i, (size, stride) in enumerate(dims):
                if size >= 0:
                    out.append(_Dim(size, None, None, None, None, stride))
                    continue
                v = -size - 1
                bucket, eq = v % 256, v // 256
                b = _policy(recs, s, i, ndim) or ()
                if bucket == 0:
                    out.append(_Dim(None, eq, None, None, None, stride))
                else:
                    lo = b[bucket - 2] if bucket >= 2 else 0
                    hi = b[bucket - 1] if bucket <= len(b) else None
                    out.append(_Dim(None, eq, lo, hi, hi if hi is not None else 2 * b[-1], stride))
            return TensorKey(
                CODE_DTYPE[h >> 32],
                ndim,
                h2 >> 16,
                h2 & 0xFFFF,
                bool(flags & 1),
                bool(flags & 2),
                alias - 1 if alias else None,
                bool(flags & 4),
                tuple(out),
            )

        values = []
        for kind, v in raw:
            if kind == "t":
                values.append(view(v))
            elif kind == "tl":
                values.append(tuple(view(t) for t in v))
            else:
                values.append(v)
        return KeyView(self.names, values)
