#!/usr/bin/env python3
"""Dump PTX and SASS of cute-dsl kernels from a script or Python module.

Runs the target with CUTE_DSL_KEEP=ptx,sass and the QuACK persistent kernel cache
disabled (a cached kernel is not compiled, so it dumps nothing). CuTe-DSL finds
nvdisasm itself: the nvidia-cutlass-dsl[sass] wheel or a local CUDA toolkit.

Usage::

    python tools/dump_sass.py benchmarks/benchmark_gemm.py -- --mnkl 4096,4096,4096,1
    python tools/dump_sass.py benchmarks/benchmark_gemm.py -o /tmp/sass -- --mnkl 4096,4096,4096,1
    python tools/dump_sass.py benchmarks/benchmark_gemm.py --ptx-only -- --mnkl 4096,4096,4096,1
    python tools/dump_sass.py -m pytest -- -q 'tests/test_linear.py::test_gemm_gated_pingpong_configs' -s
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    argv = sys.argv[1:]
    if "--" in argv:
        idx = argv.index("--")
        our_argv, target_args = argv[:idx], argv[idx + 1 :]
    else:
        our_argv, target_args = argv, []

    parser = argparse.ArgumentParser(
        description="Dump PTX and SASS of cute-dsl kernels.",
        usage=(
            "%(prog)s SCRIPT [-o DIR] [--ptx-only] [-- SCRIPT_ARGS...]\n"
            "       %(prog)s [-o DIR] [--ptx-only] -m MODULE [-- MODULE_ARGS...]"
        ),
    )
    parser.add_argument("script", nargs="?", help="Python script to run")
    parser.add_argument("-m", "--module", help="Python module to run")
    parser.add_argument("-o", "--output-dir", default="dump_sass_out", help="Output directory")
    parser.add_argument("--ptx-only", action="store_true", help="Skip SASS (no nvdisasm needed)")
    args = parser.parse_args(our_argv)
    if args.module is not None:
        if args.script is not None:
            parser.error("module arguments must come after --")
        cmd = [sys.executable, "-m", args.module, *target_args]
    else:
        if args.script is None:
            parser.error("expected SCRIPT or -m MODULE")
        script = Path(args.script)
        if not script.is_file():
            print(f"Error: {script} not found", file=sys.stderr)
            sys.exit(1)
        cmd = [sys.executable, str(script), *target_args]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("*.ptx", "*.cubin", "*.sass"):
        for f in out_dir.glob(ext):
            f.unlink()

    keep = "ptx" if args.ptx_only else "ptx,sass"
    env = {
        **os.environ,
        "QUACK_CACHE_ENABLED": "0",
        "CUTE_DSL_KEEP": ",".join(filter(None, [os.getenv("CUTE_DSL_KEEP"), keep])),
        "CUTE_DSL_DUMP_DIR": str(out_dir.resolve()),
    }
    print(f"Running: {' '.join(cmd)}\n", flush=True)
    returncode = subprocess.run(cmd, env=env).returncode

    print(f"\nDumped to {out_dir.resolve()}:")
    for ext in ("*.ptx", "*.sass"):
        for f in sorted(out_dir.glob(ext)):
            print(f"  {f.name}  ({f.stat().st_size:,} bytes)")
    sys.exit(returncode)


if __name__ == "__main__":
    main()
