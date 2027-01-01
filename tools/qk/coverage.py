"""Map pytest items to requested QuACK specializations and replay trusted compile calls."""

import functools
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from collections import Counter, defaultdict
from pathlib import Path


def _identity(jit, fn, args, kwargs):
    # Match jit._resolve, including downstream origins and semantic __quack_cache_key__s.
    origin = jit._origin(sys.modules[fn.__module__])
    key = (fn.__module__, origin, fn.__qualname__, args, tuple(sorted(kwargs.items())))
    return jit._key_to_hash(key), str(origin)


class _Recorder:
    def __init__(self, directory, capture, jit):
        self.directory = directory
        self.capture = capture
        self.jit = jit
        self.nodes = defaultdict(set)
        self.kernels = {}
        self.fallbacks = []
        self.lock = threading.RLock()

    def observe(self, fn, args, kwargs):
        current = os.environ.get("PYTEST_CURRENT_TEST")
        if not current:
            return  # collection or session work, not a test request
        node = current.rsplit(" ", 1)[0]  # remove only the final (setup/call/teardown)
        with self.lock:
            try:
                if not self.jit._importable(fn):
                    raise ValueError("compiler is not importable")
                sha, origin = _identity(self.jit, fn, args, kwargs)
            except Exception as exc:
                self.fallbacks.append(dict(node=node, compiler=fn.__qualname__, reason=str(exc)))
                return
            self.nodes[node].add(sha)
            if sha in self.kernels:
                return
            info = dict(module=fn.__module__, qualname=fn.__qualname__, origin=origin)
            self.kernels[sha] = info
            try:
                info["arguments"] = " ".join(repr((args, kwargs)).split())
                if self.capture:
                    import cloudpickle
                    from quack.cache.disk import atomic_output

                    # The async pool sends the actual arguments, NOT jit._disk_key(key).
                    with atomic_output(self.directory / f"{sha}.pkl") as tmp:
                        tmp.write_bytes(cloudpickle.dumps((args, kwargs)))
            except Exception as exc:
                self.fallbacks.append(dict(node=node, sha=sha, reason=str(exc)))

    def pytest_runtest_logreport(self, report):
        self.nodes.setdefault(report.nodeid, set())  # include tests with no JIT requests
        for name, entries in report.user_properties:
            if name == "quack_async_fallback":
                for sha, compiler, reason, detail, seconds in entries:
                    self.fallbacks.append(
                        dict(
                            node=report.nodeid,
                            sha=sha,
                            compiler=compiler,
                            reason=reason,
                            detail=detail,
                            seconds=seconds,
                        )
                    )

    def pytest_sessionfinish(self):
        shard = self.directory / f"worker-{os.getpid()}.json"
        nodes = {node: sorted(keys) for node, keys in self.nodes.items()}
        shard.write_text(
            json.dumps(dict(nodes=nodes, kernels=self.kernels, fallbacks=self.fallbacks))
        )


def pytest_configure(config):
    """Loaded by record with -p, after tests/conftest.py assigns each xdist worker's GPU."""
    if not hasattr(config, "workerinput") and getattr(config.option, "numprocesses", None):
        return  # the xdist controller also receives reports, but runs no tests
    import pytest
    import quack.cache as cache
    from quack.cache import jit

    recorder = _Recorder(Path(os.environ["QK_COVERAGE_DIR"]), os.environ["QK_CAPTURE"] == "1", jit)
    config.pluginmanager.register(recorder)
    decorate = jit.jit_cache

    def instrument(fn):
        cached = decorate(fn)

        @functools.wraps(cached)
        def requested(*args, **kwargs):
            # _key_to_hash alone misses memory hits, including later tests in this worker.
            recorder.observe(fn, args, kwargs)
            return cached(*args, **kwargs)

        return requested

    patch = pytest.MonkeyPatch()
    config.add_cleanup(patch.undo)
    patch.setattr(cache, "jit_cache", instrument)
    patch.setattr(jit, "jit_cache", instrument)


def _merge(directory):
    nodes = defaultdict(set)
    kernels, fallbacks = {}, []
    for path in sorted(directory.glob("worker-*.json")):
        shard = json.loads(path.read_text())
        for node, keys in shard["nodes"].items():
            nodes[node].update(keys)
        kernels.update(shard["kernels"])
        fallbacks.extend(shard["fallbacks"])
    return dict(
        nodes={n: sorted(v) for n, v in sorted(nodes.items())}, kernels=kernels, fallbacks=fallbacks
    )


def _record(args):
    directory = args.directory.resolve()
    directory.mkdir(mode=0o700, parents=True)  # never mix runs or reuse stale pickle files
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ, QK_COVERAGE_DIR=str(directory), QK_CAPTURE=str(int(args.capture)))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(root), env.get("PYTHONPATH")]))
    env.pop("PYTEST_CURRENT_TEST", None)
    cmd = [sys.executable, "-m", "pytest", "-p", "tools.qk.coverage", *args.pytest_args]
    log = directory / "pytest.log"
    with tempfile.TemporaryDirectory() as tuning, log.open("w") as output:
        env["QUACK_AUTOTUNE_CACHE_DIR"] = tuning  # a previous run mustn't spare us its sweeps
        result = subprocess.run(cmd, env=env, stdout=output, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"pytest exited {result.returncode}; see {log}")
    data = _merge(directory)
    if not data["nodes"]:
        raise RuntimeError(f"no pytest item reports; see {log}")
    manifest = directory / "coverage.json"
    manifest.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")
    return dict(
        manifest=str(manifest),
        tests=len(data["nodes"]),
        kernels=len(data["kernels"]),
        captured=len(list(directory.glob("*.pkl"))),
        fallbacks=data["fallbacks"],
    )


def _load(directory):
    data = json.loads((directory / "coverage.json").read_text())
    # A transport failure can still have a valid key. A request without a
    # key is invisible to set arithmetic: never prune its test as redundant.
    data["unkeyed"] = {f["node"] for f in data["fallbacks"] if not f.get("sha")}
    return data


def _cover(nodes, wanted, keep=()):
    """Discard smaller redundant tests first; always retain unkeyable requests."""
    hits = {node: wanted.intersection(keys) for node, keys in nodes.items()}
    counts = Counter(key for keys in hits.values() for key in keys)
    selected = []
    for node in sorted(hits, key=lambda n: (len(hits[n]), n)):
        if node in keep or any(counts[key] == 1 for key in hits[node]):
            selected.append(node)  # its unique key will still be unique at the end
        else:
            counts.subtract(hits[node])
    return sorted(selected)


def _subset(args):
    data = _load(args.directory)
    keys = set(data["kernels"])
    return dict(
        nodes=_cover(data["nodes"], keys, data["unkeyed"]),
        complete=not data["unkeyed"],
        total_tests=len(data["nodes"]),
        kernels=len(keys),
        fallbacks=data["fallbacks"],
    )


def _compare(args):
    old, new = _load(args.old), _load(args.new)
    before, after = old["kernels"], new["kernels"]
    if not before and not old["unkeyed"]:
        raise ValueError("baseline contains no kernel requests")
    missing, added = before.keys() - after.keys(), after.keys() - before.keys()
    return dict(
        old=len(before),
        new=len(after),
        changed=bool(missing or added),
        complete=not (old["unkeyed"] or new["unkeyed"]),
        missing={key: before[key] for key in sorted(missing)},
        added={key: after[key] for key in sorted(added)},
        restore_nodes=_cover(old["nodes"], missing, old["unkeyed"]),
        fallbacks=dict(old=old["fallbacks"], new=new["fallbacks"]),
    )


def _compile(sha, info, payload):
    import importlib
    import pickle
    from quack.cache import jit

    module = importlib.import_module(info["module"])
    origin = jit._origin(module)
    if origin is None or str(origin) != info["origin"]:
        raise ValueError("compiler origin mismatch")
    fn = jit._compiler_binding(module, info["qualname"])
    args, kwargs = pickle.loads(payload)
    if _identity(jit, fn, args, kwargs)[0] != sha:
        raise ValueError("specialization key mismatch")
    fn(*args, **kwargs)  # bypass the cache, even when the original .o exists


def _replay(args):
    if not args.trusted:
        raise ValueError("replay requires --trusted: imports and pickle payloads can execute code")
    data = _load(args.directory)
    compiled, missing, failed = [], [], {}
    for sha in sorted(set(args.sha or data["kernels"])):
        if not re.fullmatch("[0-9a-f]{64}", sha):
            raise ValueError(f"invalid specialization hash: {sha}")
        path = args.directory / f"{sha}.pkl"
        if sha not in data["kernels"] or not path.is_file():
            missing.append(sha)
            continue
        try:
            _compile(sha, data["kernels"][sha], path.read_bytes())
            compiled.append(sha)
        except Exception as exc:
            failed[sha] = f"{type(exc).__name__}: {exc}"
    keep = () if args.sha else data["unkeyed"]
    return dict(
        complete=bool(compiled) and not (keep or missing or failed),
        compiled=compiled,
        missing=missing,
        failed=failed,
        fallbacks=data["fallbacks"],
        retry_nodes=_cover(data["nodes"], set(missing) | failed.keys(), keep),
    )


def register(subparsers):
    parser = subparsers.add_parser("coverage", help=__doc__)
    sub = parser.add_subparsers(required=True)
    record = sub.add_parser("record", help="run pytest and save per-node specialization sets")
    record.add_argument("directory", type=Path, help="new output directory")
    record.add_argument(
        "--capture", action="store_true", help="also save pickle payloads for replay"
    )
    record.add_argument("pytest_args", nargs="*", help="pytest arguments (after --)")
    record.set_defaults(run=_record)
    compare = sub.add_parser("compare", help="show dropped and added specializations")
    compare.add_argument("old", type=Path)
    compare.add_argument("new", type=Path)
    compare.add_argument("--fail-on-change", action="store_true")
    compare.set_defaults(run=_compare)
    subset = sub.add_parser("subset", help="pick an inclusion-minimal cover")
    subset.add_argument("directory", type=Path)
    subset.set_defaults(run=_subset)
    replay = sub.add_parser("replay", allow_abbrev=False, help="recompile trusted recorded calls")
    replay.add_argument("directory", type=Path)
    replay.add_argument("--trusted", action="store_true", help="allow arbitrary code execution")
    replay.add_argument("--sha", action="append", help="restrict to this full hash (repeatable)")
    replay.set_defaults(run=_replay, failed=lambda r: not r["complete"])
