"""Validate regular wheels without importing CUDA dependencies."""

import importlib.util
import os
import subprocess
import sys
import textwrap
import zipfile
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def wheel():
    wheels = list((Path(__file__).resolve().parents[2] / "dist").glob("*.whl"))
    if not wheels:
        pytest.skip("Build a regular wheel with python -m build --wheel first")
    assert len(wheels) == 1, wheels
    with zipfile.ZipFile(wheels[0]) as archive:
        yield archive


def test_wheel_contents(wheel):
    assert wheel.testzip() is None
    names = wheel.namelist()
    assert "quack/cache/_filelock.py" in names
    assert "quack/torch_ffi/_torch_ffi.cpp" in names
    assert not any("__editable__" in name for name in names)
    for name in names:
        if name.endswith(".py"):
            compile(wheel.read(name), name, "exec")


@pytest.fixture
def locks(wheel, tmp_path):
    if sys.platform != "win32":
        pytest.skip("Windows LockFileEx")
    module_path = tmp_path / "_filelock.py"
    module_path.write_bytes(wheel.read("quack/cache/_filelock.py"))
    spec = importlib.util.spec_from_file_location("wheel_filelock", module_path)
    lock = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lock)
    lock_file = tmp_path / "lock"
    first = os.open(lock_file, os.O_CREAT | os.O_WRONLY)
    second = os.open(lock_file, os.O_CREAT | os.O_RDONLY)
    try:
        yield lock, first, second, module_path, lock_file
    finally:
        os.close(second)
        os.close(first)


def test_packaged_exclusive_lock(locks):
    lock, first, second, _, _ = locks
    lock.flock(first, lock.LOCK_EX | lock.LOCK_NB)
    with pytest.raises(BlockingIOError):
        lock.flock(second, lock.LOCK_SH | lock.LOCK_NB)
    with pytest.raises(BlockingIOError):
        lock.flock(second, lock.LOCK_EX | lock.LOCK_NB)
    lock.flock(first, lock.LOCK_UN | lock.LOCK_NB)
    lock.flock(first, lock.LOCK_UN)  # idempotent unlock matches POSIX flock
    lock.flock(second, lock.LOCK_SH)
    lock.flock(second, lock.LOCK_UN)


def test_packaged_shared_lock(locks):
    lock, first, second, _, lock_file = locks
    lock.flock(first, lock.LOCK_SH | lock.LOCK_NB)
    lock.flock(second, lock.LOCK_SH | lock.LOCK_NB)
    lock.flock(second, lock.LOCK_UN)
    with pytest.raises(BlockingIOError):
        lock.flock(second, lock.LOCK_EX | lock.LOCK_NB)
    lock.flock(first, lock.LOCK_UN)
    # File-object .fileno() support (matches fcntl.flock)
    with open(lock_file, "rb") as f:
        lock.flock(f, lock.LOCK_SH | lock.LOCK_NB)
        lock.flock(f, lock.LOCK_UN)


def test_packaged_cross_process_lock(locks):
    lock, first, _, module_path, lock_file = locks
    probe_code = textwrap.dedent(
        f"""
        import importlib.util, os, sys
        spec = importlib.util.spec_from_file_location("fl", {str(module_path)!r})
        fl = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fl)
        fd = os.open({str(lock_file)!r}, os.O_RDONLY | os.O_CREAT)
        try:
            fl.flock(fd, fl.LOCK_SH | fl.LOCK_NB)
            fl.flock(fd, fl.LOCK_UN)
            sys.exit(0)
        except BlockingIOError:
            sys.exit(2)
        finally:
            os.close(fd)
        """
    )
    lock.flock(first, lock.LOCK_EX | lock.LOCK_NB)
    try:
        held = subprocess.run([sys.executable, "-c", probe_code], check=False)
        assert held.returncode == 2
    finally:
        lock.flock(first, lock.LOCK_UN)
    free = subprocess.run([sys.executable, "-c", probe_code], check=False)
    assert free.returncode == 0


@pytest.mark.parametrize("operation", [0, 3, 4, 10, 16])
def test_packaged_invalid_operation(locks, operation):
    lock, first, _, _, _ = locks
    with pytest.raises(ValueError):
        lock.flock(first, operation)
