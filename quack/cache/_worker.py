# Copyright (c) 2026, Tri Dao.
"""CPU worker entry point and process startup for async compilation.

The forkserver is shared with unrelated multiprocessing users. Preload
imports there, but change CUDA visibility and pin the DSL only in our workers.
"""

from __future__ import annotations

import importlib
import json
import os
import pickle
import sys
import threading
import traceback
import types
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from multiprocessing import get_context, process
from pathlib import Path
from typing import NamedTuple

from quack.cache import jit


def _initialize(dispatch: str, target: str):
    os.environ.update(CUDA_VISIBLE_DEVICES="", QUACK_ARCH=dispatch, CUTE_DSL_ARCH=target)
    from cutlass.cutlass_dsl import CuTeDSL

    # CUTLASS >= 4.6.2 snapshots CUTE_DSL_ARCH on import, before the initializer
    # runs under both spawn and forkserver. Pin the already-built singleton too.
    CuTeDSL._get_dsl().envar.arch = target


class WorkerError(NamedTuple):
    message: str
    incompatible: bool = False


def _origin(module):
    # Hashing registered source trees does not prove which checkout a
    # long-lived worker imported. Compare the actual compiler module as well.
    filename = getattr(module, "__file__", None)
    if not filename:
        return None
    path = Path(filename).resolve()
    package = Path(jit.__file__).resolve().parents[1]
    return path.relative_to(package) if path.is_relative_to(package) else path


def compile_artifact(
    path: Path, module: str, qualname: str, payload: bytes, roots: tuple[Path, ...], origin: Path
) -> WorkerError | None:
    """Build the submitter's artifact without re-entering its cache decorator."""
    try:
        actual = jit._fingerprint(roots)
        if actual != path.parent.name:
            return WorkerError(
                f"incompatible compile environment: expected {path.parent.name}, "
                f"got {actual} (worker: {jit.__file__}, arch: {jit._arch_env()})",
                incompatible=True,
            )
        obj = importlib.import_module(module)
        actual_origin = _origin(obj)
        if origin is None or actual_origin != origin:
            return WorkerError(f"compiler origin mismatch: expected {origin}, got {actual_origin}")
        fn = jit._compiler_binding(obj, qualname)
        args, kwargs = pickle.loads(payload)
        jit._build(path, lambda: fn(*args, **kwargs), worker=True)
        return None
    except Exception as exc:
        # Keep worker-only failures diagnosable without transporting tracebacks.
        tail = "".join(traceback.format_exception(exc)[-4:]).strip().replace("\n", " | ")
        return WorkerError(f"{type(exc).__name__}: {exc} [worker: {tail[-600:]}]")


def make_executor(jobs):
    default = "spawn" if sys.platform == "win32" else "forkserver"
    ctx = get_context(os.environ.get("QUACK_ASYNC_COMPILE_START", default))
    if ctx.get_start_method() == "forkserver":
        # Importing quack.cache pulls in torch, CUTLASS and TVM FFI without
        # initializing CUDA. Workers share those imports by copy-on-write.
        ctx.set_forkserver_preload(["quack.cache._forkserver"])
    executor = ProcessPoolExecutor(
        max_workers=jobs,
        mp_context=ctx,
        initializer=_initialize,
        initargs=jit._arch_env(),
    )
    return executor, ctx.get_start_method()


def stop_stalled(executor: ProcessPoolExecutor):
    """Stop an owned, disabled pool. Cancelling futures can't stop a running compile."""
    if hasattr(executor, "kill_workers"):  # Python 3.14+
        executor.kill_workers()
        return
    # CPython 3.11–3.13 has no public equivalent. As in kill_workers(),
    # snapshot only this executor's children before shutdown drops the table.
    workers = (executor._processes or {}).copy()
    executor.shutdown(wait=False, cancel_futures=True)
    for worker in workers.values():
        try:
            if worker.is_alive():
                worker.kill()
        except (ProcessLookupError, ValueError):
            pass  # The manager already reaped or closed it.


# Process.start captures __main__ synchronously. An empty module prevents child
# prep from replaying a CUDA-using application. Serialize the process-global
# changes across all pools, not just concurrent submits for the same key.
_start_lock = threading.RLock()


@contextmanager
def _neutral_main():
    with _start_lock:
        main = sys.modules.get("__main__")
        sys.modules["__main__"] = types.ModuleType("__main__")
        try:
            yield
        finally:
            if main is None:
                del sys.modules["__main__"]
            else:
                sys.modules["__main__"] = main


def _start_sidecar():
    """Older CPython forkservers drop sys_path and import from cwd (#225)."""
    from multiprocessing import forkserver

    original = Path(process.ORIGINAL_DIR or os.getcwd())
    paths = [str(original / p) for p in sys.path if isinstance(p, str)]
    root = str(Path(__file__).resolve().parents[2])
    if root not in paths:
        paths.insert(0, root)
    env = {"PYTHONPATH": os.pathsep.join(paths), "PYTHONSAFEPATH": "1"}
    saved = {k: os.getenv(k) for k in env}
    # The server is a separate interpreter. Restore there too, before it
    # starts any children for other multiprocessing users.
    env["_QUACK_SIDECAR_PATHS"] = json.dumps(saved)
    saved["_QUACK_SIDECAR_PATHS"] = os.getenv("_QUACK_SIDECAR_PATHS")
    try:
        os.environ.update(env)
        forkserver.ensure_running()
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def prewarm(executor, method):
    with _neutral_main():
        if method == "forkserver":
            _start_sidecar()  # overlaps imports with pytest collection, unlike a no-op submit
        elif method == "spawn":
            executor.submit(os.getpid)


def submit(executor, path, fn, payload):
    roots = jit._source_roots()
    origin = _origin(sys.modules.get(fn.__module__))
    with _neutral_main():
        return executor.submit(
            compile_artifact, path, fn.__module__, fn.__qualname__, payload, roots, origin
        )
