# Copyright (c) 2026, QuACK team.
"""The native runtime (``_dispatch.cpp``): build, load, and the wire format it shares
with Python.

The extension is built against PyTorch's stable ABI with a plain C++ compiler and driven
through ctypes, so it needs neither pybind11 nor ``Python.h``.
"""

from __future__ import annotations

import atexit
import ctypes as C
import hashlib
import os
import platform
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Optional, Sequence

import torch

# ---- wire format, mirrored by the enums in _dispatch.cpp (tests/dispatch/test_dispatch_key.py checks)
# Argument kinds, by schema type.
ARG_KINDS = {
    "float": 0,
    "int": 1,
    "bool": 2,
    "str": 3,
    "Tensor": 4,
    "Optional[Tensor]": 5,
    "List[Tensor]": 6,
    "List[float]": 7,
    "List[int]": 8,
    "Optional[int]": 9,
    "Optional[float]": 10,
}
# Launch recipe nodes: (kind, idx, aux, bits).
N_NONE = 0
N_TENSOR = 1  # idx = flat tensor slot
N_SCALAR = 2  # idx = op argument, aux = list element or -1, bits = S_*: forwarded at launch
N_OUT = 3  # idx = which freshly allocated output (functional ops)
N_FLOAT = 5  # bits = IEEE-754 double
N_INT = 6
N_BOOL = 7
N_TUPLE = 8  # children[idx : idx + aux]
# What a miss resolved to.
A_BODY, A_NOOP, A_LAUNCH, A_ERROR = 0, 1, 2, -1
# Output dims: (D_CONST, size, 0) or (D_LIKE, slot, dim).
D_CONST, D_LIKE = 0, 1
# How a forwarded scalar reaches the kernel: as declared, or converted.
S_AS_IS, S_FLOAT, S_INT = 0, 1, 2
# Kernel arguments (and elements of a tuple argument) a recipe may have; the key's own
# limits are in key.py.
MAX_KERNEL_ARGS = 32

MIN_TORCH = (2, 14)  # the stable ABI the extension is written against

_I64P, _U8P = C.POINTER(C.c_int64), C.POINTER(C.c_uint8)
_MISS = C.CFUNCTYPE(C.c_int32, C.c_int64, _I64P, C.c_int64)
_RELEASE = C.CFUNCTYPE(None, C.c_uint64)
_SIGNATURES = {
    "quack_last_error": ([], C.c_char_p),
    "quack_set_miss": ([_MISS], None),
    "quack_set_release": ([_RELEASE], None),
    "quack_register_op": (
        [C.c_char_p, C.c_char_p, C.POINTER(C.c_int32), C.c_int64, C.c_int64]
        + [_I64P, C.c_int64, _U8P, C.c_int32],
        C.c_int64,
    ),
    "quack_set_recipe": ([C.c_uint64, _I64P, C.c_int64, _I64P, C.c_int64, _I64P, C.c_int64], None),
    "quack_set_error": ([C.c_char_p], None),
    "quack_stats": ([C.c_int64, C.POINTER(C.c_uint64)], None),
    "quack_clear": ([C.c_int64], None),
    "quack_set_max_entries": ([C.c_int64, C.c_uint64], None),
    "quack_set_debug": ([C.c_int64, C.c_int32], None),
    "quack_last_key": ([C.c_int64, _I64P, C.c_int64], C.c_int64),
    "quack_shutdown": ([], None),
}


def _array(ctype, values: Sequence):
    return (ctype * max(len(values), 1))(*values)


def _artifact() -> tuple[Path, list]:
    """The extension's path for this source, torch, tvm_ffi and CPU, and the command that
    builds it (without the output)."""
    import tvm_ffi

    if tuple(int(v) for v in torch.__version__.split("+")[0].split(".")[:2]) < MIN_TORCH:
        need = ".".join(map(str, MIN_TORCH))
        raise RuntimeError(f"it needs torch >= {need}, and this is torch {torch.__version__}")
    src = Path(__file__).with_name("_dispatch.cpp")
    troot = Path(torch.__file__).parent
    vinc = tvm_ffi.libinfo.find_include_path()
    vlib = os.path.dirname(tvm_ffi.libinfo.find_libtvm_ffi())
    # One binary should serve every torch >= its target version; until that is tested,
    # the cache is keyed by the torch and tvm_ffi versions too.
    # ... and by the CPU architecture: a cache directory may be shared between machines.
    tag = hashlib.sha256(
        src.read_bytes()
        + torch.__version__.encode()
        + tvm_ffi.__version__.encode()
        + platform.machine().encode()
    ).hexdigest()[:12]
    from quack.cache.jit import _mark_in_use, get_cache_path

    # Next to the compiled kernels, so that whatever persists those persists this.
    out_dir = Path(os.environ.get("QUACK_DISPATCH_BUILD_DIR") or get_cache_path() / "dispatch")
    out_dir.mkdir(parents=True, exist_ok=True)
    _mark_in_use(out_dir)  # as a kernel cache directory is: a pruner goes by mtime
    cmd = [
        os.environ.get("CXX", "g++"),
        *("-O3", "-shared", "-fPIC", "-std=c++17", "-fvisibility=hidden"),
        *("-DTORCH_STABLE_ONLY", "-DUSE_CUDA"),
        *(f"-I{troot / 'include'}", f"-I{vinc}", str(src)),
        *(f"-L{troot / 'lib'}", "-ltorch", "-ltorch_cpu", "-ltorch_cuda"),
        *(f"-Wl,-rpath,{troot / 'lib'}", f"-L{vlib}", "-ltvm_ffi", f"-Wl,-rpath,{vlib}"),
    ]
    # Even for BUILD_DIR=., dlopen needs a path, not a bare library name.
    return out_dir.absolute() / f"quack_dispatch_{tag}.so", cmd


def _identity(path: Path) -> Optional[tuple]:
    """Which file is at ``path`` now (None: none), to tell it from one that replaces it."""
    try:
        st = path.stat()
    except OSError:
        return None
    return st.st_ino, st.st_mtime_ns, st.st_size


@contextmanager
def _build_lock(so: Path):
    """One builder per extension file, with the kernel cache's lock: the others wait and
    then find it built. Without the lock (a builder that outlasts the timeout, a
    filesystem that has none) builders only repeat each other's work, see :func:`build`."""
    from quack.cache.jit import LOCK_TIMEOUT, FileLock

    lock = FileLock(so.with_suffix(".lock"), exclusive=True, timeout=LOCK_TIMEOUT)
    try:
        lock.__enter__()
    except (OSError, RuntimeError):
        lock = None
    try:
        yield
    finally:
        if lock is not None:
            lock.__exit__()


def build(*, unusable: Optional[tuple] = None) -> Path:
    """Compile ``_dispatch.cpp`` (once per source / torch / tvm_ffi version) and return
    the shared library's path. A file already there is kept, unless it is the one
    ``unusable`` identifies: the one :func:`load` could not load."""
    so, cmd = _artifact()
    missing = lambda: _identity(so) in (None, unusable)
    if not missing():
        return so
    with _build_lock(so):
        if missing():  # nobody built it while this process waited
            # Link into a directory of this builder's own, then publish the whole file at
            # once: a reader never sees part of one, and two builders never share an
            # output (PIDs repeat across the hosts and containers that share a cache).
            with tempfile.TemporaryDirectory(dir=so.parent) as work:
                tmp = Path(work) / so.name
                r = subprocess.run([*cmd, "-o", str(tmp)], capture_output=True, text=True)
                if r.returncode != 0:
                    raise RuntimeError("build failed: " + r.stderr.strip()[-800:])
                os.replace(tmp, so)
    return so


def load() -> C.CDLL:
    """Build if needed and load the native runtime. A cached binary that does not load
    here (cut short, or linked against another machine's system libraries) is a miss, as
    a corrupt kernel object is: it is replaced once, by whichever process gets there."""
    so = build()
    seen = _identity(so)
    try:
        return C.CDLL(str(so))
    except OSError:
        return C.CDLL(str(build(unusable=seen)))


class Native:
    """The loaded extension. ``on_miss(op_id, key) -> A_*`` is called once per new key;
    before returning ``A_LAUNCH`` it must call :meth:`set_recipe`, before ``A_ERROR``
    :meth:`set_error`. ``on_release(handle)`` is called once for every recipe set, when
    the kernel has dropped the entry made from it. Neither callback may raise."""

    def __init__(self, on_miss: Callable[[int, tuple], int], on_release: Callable[[int], None]):
        lib = load()
        for name, (argtypes, restype) in _SIGNATURES.items():
            fn = getattr(lib, name)
            fn.argtypes, fn.restype = argtypes, restype
        self._lib = lib
        # The C callbacks must stay referenced.
        self._miss = _MISS(lambda op_id, key, n: on_miss(op_id, tuple(key[:n])))
        self._release = _RELEASE(on_release)
        lib.quack_set_miss(self._miss)
        lib.quack_set_release(self._release)
        atexit.register(lib.quack_shutdown)

    def register(self, ns, name, kinds, n_returns, policy, pass_arg, policy_arg) -> int:
        op_id = self._lib.quack_register_op(
            ns.encode(),
            name.encode(),
            _array(C.c_int32, kinds),
            len(kinds),
            n_returns,
            _array(C.c_int64, list(policy)),
            len(policy),
            _array(C.c_uint8, [int(p) for p in pass_arg]),
            policy_arg,
        )
        if op_id < 0:
            raise RuntimeError(self._lib.quack_last_error().decode())
        return op_id

    def set_recipe(self, handle: int, nodes, children, outs) -> None:
        """``nodes`` / ``children``: (kind, idx, aux, bits) records; ``outs``: per output
        ``(dtype code, [(D_*, a, b), ...])``."""
        flat = lambda recs: _array(C.c_int64, [v for r in recs for v in r])
        outs_flat = [
            v for code, dims in outs for v in (code, len(dims), *(x for d in dims for x in d))
        ]
        self._lib.quack_set_recipe(
            handle,
            flat(nodes),
            len(nodes),
            flat(children),
            len(children),
            _array(C.c_int64, outs_flat),
            len(outs),
        )

    def set_error(self, msg: str) -> None:
        data = msg.encode(errors="replace")
        if len(data) > 4000:
            # Never end the native exception text halfway through a UTF-8 character.
            data = data[:4000].decode(errors="ignore").encode()
        self._lib.quack_set_error(data)

    def stats(self, op_id: int) -> tuple:
        buf = (C.c_uint64 * 5)()
        self._lib.quack_stats(op_id, buf)
        return tuple(buf)

    def clear(self, op_id: int) -> None:
        self._lib.quack_clear(op_id)

    def set_max_entries(self, op_id: int, n: int) -> None:
        self._lib.quack_set_max_entries(op_id, n)

    def last_key(self, op_id: int, run: Callable[[], None]) -> tuple:
        """The key computed for the outermost op call made by ``run()`` (test helper)."""
        self._lib.quack_set_debug(op_id, 1)
        try:
            run()
            buf = (C.c_int64 * 512)()
            n = self._lib.quack_last_key(op_id, buf, 512)
            return tuple(buf[: min(n, 512)])
        finally:
            self._lib.quack_set_debug(op_id, 0)
