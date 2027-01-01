"""CPU-only coverage tests, including a real nested pytest + jit_cache run."""

import argparse
import json
import pickle
import sys
from pathlib import Path
from types import ModuleType

import pytest

from tools.qk import coverage


def _run(*argv):
    parser = argparse.ArgumentParser()
    coverage.register(parser.add_subparsers())
    args = parser.parse_args(["coverage", *map(str, argv)])
    return args.run(args)


def _cpu_jit(patch):
    # Import the real disk.py and jit.py, but not the CUDA package initializers.
    root = Path(coverage.__file__).resolve().parents[2] / "quack"
    for name in ("quack.cache.disk", "quack.cache.jit"):
        patch.setitem(sys.modules, name, None)  # restore original modules on teardown
        del sys.modules[name]
    for name in ("quack", "quack.cache", "cutlass", "cutlass.cute", "tvm_ffi"):
        patch.setitem(sys.modules, name, ModuleType(name))
    sys.modules["quack"].__path__ = [str(root)]
    cache = sys.modules["quack"].cache = sys.modules["quack.cache"]
    cache.__path__ = [str(root / "cache")]
    cache.CACHE_ENABLED = False
    patch.setitem(sys.modules, "cloudpickle", pickle)
    from quack.cache import jit

    jit._device_guard = False
    cache.jit_cache = jit.jit_cache
    return jit


def test_record_and_recompile(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    Path("conftest.py").write_text("""
import pytest
from tools.qk.tests.test_coverage import _cpu_jit
_cpu_jit(pytest.MonkeyPatch())
""")
    Path("toy_compiler.py").write_text("""
from quack.cache import jit_cache

results = []

@jit_cache
def affine(x, *, scale, bias):
    results.append(x * scale + bias)
    return results[-1]

class Unshippable:
    def __quack_cache_key__(self):
        return 17

    def __reduce__(self):
        raise TypeError('no transport')

    def __mul__(self, scale):
        return 17 * scale
""")
    Path("test_toy.py").write_text("""
import pytest
from toy_compiler import affine, results, Unshippable
from quack.cache.jit import jit_cache

@pytest.mark.parametrize('i', [0, 1], ids=['first case', 'second'])
def test_warm(i):
    assert affine(3, scale=4, bias=1) == 13
    assert affine(3, bias=1, scale=4) == 13
    assert results == [13]

def test_both():
    assert affine(3, bias=1, scale=4) == 13
    assert affine(3, bias=-1, scale=4) == 11

def test_fallback(record_property):
    record_property('quack_async_fallback', [[None, 'affine', 'worker_failed', 'oops', 0.25]])
    assert affine(Unshippable(), bias=2, scale=2) == 36

def test_local():
    @jit_cache
    def local(x):
        return x * x
    assert local(5) == 25
""")
    run = tmp_path / "run"
    report = _run("record", "--capture", run, "--", "-q", "test_toy.py")
    assert (report["tests"], report["kernels"], report["captured"]) == (5, 3, 2)
    assert {f["reason"] for f in report["fallbacks"]} == {
        "no transport",
        "worker_failed",
        "compiler is not importable",
    }
    nodes = json.loads(Path(report["manifest"]).read_text())["nodes"]
    (one,) = nodes["test_toy.py::test_warm[first case]"]
    assert nodes["test_toy.py::test_warm[second]"] == [one]
    assert one in nodes["test_toy.py::test_both"] and len(nodes["test_toy.py::test_both"]) == 2
    assert nodes["test_toy.py::test_local"] == []
    subset = _run("subset", run)
    assert not subset["complete"]
    assert subset["nodes"] == [
        "test_toy.py::test_both",
        "test_toy.py::test_fallback",
        "test_toy.py::test_local",
    ]
    same = _run("compare", run, run)
    assert not same["complete"] and same["restore_nodes"] == subset["nodes"][1:]

    plain = tmp_path / "plain"
    assert _run("record", plain, "--", "test_toy.py::test_warm")["captured"] == 0
    assert _run("replay", plain, "--trusted")["missing"] == [one]
    assert _run("compare", run, plain)["restore_nodes"] == subset["nodes"]
    with pytest.raises(FileExistsError):
        _run("record", plain, "--", "test_toy.py")

    _cpu_jit(monkeypatch)
    monkeypatch.syspath_prepend(str(tmp_path))
    import toy_compiler

    try:
        replay = _run("replay", run, "--trusted")
        assert sorted(toy_compiler.results) == [11, 13]
        assert replay["compiled"] == nodes["test_toy.py::test_both"]
        assert replay["missing"] == nodes["test_toy.py::test_fallback"]
        assert replay["retry_nodes"] == subset["nodes"][1:]
        assert not replay["complete"]
        assert _run("replay", run, "--trusted", "--sha", one)["complete"]
        assert toy_compiler.results.pop() == 13
        assert not replay["failed"]
        (run / f"{one}.pkl").write_bytes(pickle.dumps(((9,), dict(scale=4, bias=1))))
        failed = _run("replay", run, "--trusted", "--sha", one)
        assert "key mismatch" in failed["failed"][one]
        assert sorted(toy_compiler.results) == [11, 13]
    finally:
        sys.modules.pop("toy_compiler", None)


def test_compare_and_merge_worker_shards(tmp_path, monkeypatch):
    a, b, c = (ch * 64 for ch in "abc")
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    for worker, nodes in enumerate([{"both": [a], "warm": [a]}, {"both": [a, b], "empty": []}]):
        keys = {k: {"arguments": k[:1]} for row in nodes.values() for k in row}
        (old / f"worker-{worker}.json").write_text(
            json.dumps(dict(nodes=nodes, kernels=keys, fallbacks=[]))
        )
    merged = coverage._merge(old)
    assert merged["nodes"] == {"both": [a, b], "empty": [], "warm": [a]}
    (old / "coverage.json").write_text(json.dumps(merged))
    (new / "coverage.json").write_text(
        json.dumps(dict(nodes={"new": [a, c]}, kernels={a: {}, c: {}}, fallbacks=[]))
    )
    (old / f"{b}.pkl").write_bytes(b"not trusted")
    monkeypatch.setattr(pickle, "loads", lambda _: pytest.fail("unexpected deserialization"))
    with pytest.raises(ValueError, match="--trusted"):
        _run("replay", old)
    assert _run("subset", old)["nodes"] == ["both"]
    diff = _run("compare", old, new)
    assert diff["missing"] == {b: {"arguments": "b"}}
    assert diff["added"] == {c: {}}
    assert diff["restore_nodes"] == ["both"]
    assert not _run("compare", old, old)["changed"]


def test_cover_is_minimal_and_independent_of_node_order():
    nodes = dict(a="12", b="23", c="13", d="4", e="4", f="5")
    wanted = set("1234")
    selected = coverage._cover(nodes, wanted)
    assert coverage._cover(dict(reversed(nodes.items())), wanted) == selected
    hits = lambda tests: set().union(*(nodes[t] for t in tests))
    assert hits(selected) == wanted
    for node in selected:
        assert hits(set(selected) - {node}) < wanted
