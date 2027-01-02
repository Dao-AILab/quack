# Copyright (c) 2025-2026, Tri Dao.
"""Filesystem primitives shared by the compiled-kernel and autotuning caches.

Writers publish complete files atomically. Only callers that need to avoid
duplicate work across processes take a lock around the work itself.
"""

from __future__ import annotations

import errno
import hashlib
import os
import sys
import tempfile
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from getpass import getuser
from pathlib import Path

if sys.platform == "win32":
    import quack.cache._filelock as fcntl
else:
    import fcntl


def _cache_user() -> str:
    """Username for the default cache path, or the numeric uid if none is available."""
    try:
        return getuser()
    except (KeyError, OSError):
        # No passwd entry and no LOGNAME/USER, e.g. docker --user <uid>.
        return str(os.getuid())


def get_cache_path() -> Path:
    """Kernel cache root. Consumers may change CACHE_DIR after import."""
    from quack.cache import CACHE_DIR

    if CACHE_DIR is not None:
        cache_dir = Path(CACHE_DIR)
    else:
        cache_dir = Path(tempfile.gettempdir()) / _cache_user() / "quack_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def default_cache_dir() -> str:
    """Default autotune root when neither cache directory is configured."""
    return os.path.join(os.getenv("QUACK_HOME", Path.home()), ".quack", "cache")


def autotune_cache_dir() -> str:
    """CI can share the kernel cache but keep tuning results per run."""
    for var in ("QUACK_AUTOTUNE_CACHE_DIR", "QUACK_CACHE_DIR"):
        if cache_dir := os.getenv(var, "").strip():
            return cache_dir
    return default_cache_dir()


def key_digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@contextmanager
def atomic_output(path: Path) -> Iterator[Path]:
    """Write beside the destination so replacement is atomic on the same filesystem.

    The caller closes the temporary file before leaving the block. Writers can
    share a PID across hosts or containers, so each attempt gets a unique name.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{uuid.uuid4().hex}")
    try:
        yield tmp
        tmp.replace(path)
    finally:
        with suppress(OSError):
            tmp.unlink(missing_ok=True)


# A failed nonblocking flock only indicates contention for these errors.
_LOCK_BUSY = (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES)


class FileLock:
    """Advisory file lock using fcntl.flock with timeout."""

    def __init__(self, lock_path: Path, exclusive: bool, timeout: float = 15):
        self.lock_path = lock_path
        self.exclusive = exclusive
        self.timeout = timeout
        self._fd: int = -1

    def __enter__(self) -> "FileLock":
        flags = os.O_WRONLY | os.O_CREAT if self.exclusive else os.O_RDONLY | os.O_CREAT
        lock_type = fcntl.LOCK_EX if self.exclusive else fcntl.LOCK_SH
        self._fd = os.open(str(self.lock_path), flags)
        deadline = time.monotonic() + self.timeout
        try:
            while True:
                try:
                    fcntl.flock(self._fd, lock_type | fcntl.LOCK_NB)
                    return self
                except OSError as exc:
                    # Unsupported locks won't start working after a long wait.
                    if exc.errno not in _LOCK_BUSY:
                        raise
                    if time.monotonic() >= deadline:
                        raise RuntimeError(f"Timed out waiting for lock: {self.lock_path}") from exc
                    time.sleep(0.1)
        except BaseException:
            os.close(self._fd)
            self._fd = -1
            raise

    def __exit__(self, *exc) -> None:
        if self._fd >= 0:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            finally:
                os.close(self._fd)
                self._fd = -1


def flock_held_exclusively(lock_path: str) -> bool:
    """True if some process currently holds the flock exclusively.

    Used to detect "another process is compiling this key right now" so the
    consumer defers instead of submitting a duplicate compile to its own
    pool (a duplicate would occupy a pool slot blocked on the same flock).
    """
    try:
        fd = os.open(lock_path, os.O_RDONLY)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    except OSError as exc:
        return exc.errno in _LOCK_BUSY
    finally:
        os.close(fd)
