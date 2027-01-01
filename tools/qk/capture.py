"""Capture one workload per fresh process and annotate its CuTe artifacts."""

import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .snapshot import digest, snapshot


def _query(*command, cwd=None):
    if not shutil.which(command[0]):
        return None
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


@contextmanager
def _source(source):
    if Path(source).is_dir():
        root = Path(source).resolve()
        revision = _query("git", "rev-parse", "HEAD", cwd=root)
        dirty = _query("git", "status", "--porcelain", cwd=root)
        yield (
            root,
            {
                "source": str(root),
                "revision": revision,
                "dirty": bool(dirty) if dirty is not None else None,
            },
        )
        return
    revision = _query("git", "rev-parse", "--verify", "--end-of-options", source + "^{commit}")
    if not revision:
        raise ValueError(f"not a checkout or commit: {source}")
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryFile() as archive:
        subprocess.run(["git", "archive", revision], stdout=archive, check=True)
        archive.seek(0)
        with tarfile.open(fileobj=archive) as tar:
            tar.extractall(tmp, filter="data")
        yield Path(tmp), {"source": source, "revision": revision, "dirty": False}


def _annotate(folder):
    for file in folder.rglob("*.cubin"):
        for tool, flags, suffix in (
            ("cuobjdump", ["--dump-resource-usage"], ".usage"),
            ("nvdisasm", ["-c", "-lrm", "count"], ".live"),
        ):
            if shutil.which(tool):
                text = subprocess.check_output([tool, *flags, str(file)], text=True)
                # nvdisasm pads lines out to the length of the longest symbol.
                file.with_suffix(suffix).write_text(
                    "\n".join(" ".join(line.split()) for line in text.splitlines()) + "\n"
                )


def capture(output, source=".", command=(), *, case=None, suite=None):
    if bool(command) == bool(suite) or (suite and case):
        raise ValueError("specify a command after -- (optionally --case NAME), or --suite")
    if suite:
        driver = Path(__file__).with_name("examples") / "gemm_epi.py"
        jobs = {name: [sys.executable, str(driver), name] for name in ("linear", "add", "reglu")}
    else:
        jobs = {case: list(command)}
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    packages = {}
    for pkg in ("torch", "nvidia-cutlass-dsl", "apache-tvm-ffi"):
        try:
            packages[pkg] = version(pkg)
        except PackageNotFoundError:
            pass
    keep = ",".join(filter(None, (os.getenv("CUTE_DSL_KEEP"), "cubin,ptx,sass")))
    env = dict(os.environ, QUACK_CACHE_ENABLED="0", CUTE_DSL_KEEP=keep)
    manifest = {
        "schema": 1,
        "cases": {},
        "packages": packages,
        "compiler": {t: _query(t, "--version") for t in ("ptxas", "nvdisasm")},
        "environment": {
            k: env[k]
            for k in (
                "QUACK_ARCH",
                "CUTE_DSL_ARCH",
                "CUTE_DSL_PTXAS_PATH",
                "CUTE_DSL_PTXAS_OPTIONS",
            )
            if k in env
        },
        "jobs": [],
    }
    if suite:
        manifest["driver_sha256"] = digest(driver.read_bytes())
    with _source(source) as (root, provenance):
        manifest.update(provenance)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(root), env.get("PYTHONPATH"))))
        for i, (name, argv) in enumerate(jobs.items()):
            folder = output / f"job-{i}"
            folder.mkdir()
            env["CUTE_DSL_DUMP_DIR"] = str(folder)
            # Do not let workload output corrupt the CLI's JSON stream.
            subprocess.run(argv, cwd=root, env=env, check=True, stdout=sys.stderr)
            _annotate(folder)
            cases = snapshot(folder, case=name)["cases"]
            job = {"argv": argv, "cases": list(cases), "folder": folder.name}
            metadata = folder / "metadata.json"
            if metadata.exists():
                job["metadata"] = json.loads(metadata.read_text())
                if suite:
                    entry = cases[name]
                    entry["layouts"] = job["metadata"].pop("layouts")
                    # The graph describes the launch, not any helper functions.
                    entry["launch"] = job["metadata"].pop("resources")
            manifest["jobs"].append(job)
            manifest["cases"].update(cases)
    path = output / "snapshot.json"
    path.write_text(json.dumps(manifest, separators=(",", ":"), allow_nan=False))
    return {
        "snapshot": str(path),
        "sha256": digest(path.read_bytes()),
        "cases": list(manifest["cases"]),
    }
