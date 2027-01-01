"""Command line entry point for the kernel development tools."""

import argparse
import json
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

from . import bench, codegen, coverage, layout, numerics, pipeline, sass


def main(argv=None):
    parser = argparse.ArgumentParser(prog="qk", description=__doc__)
    parser.add_argument("-o", "--output", type=Path, help="write report JSON instead of stdout")
    sub = parser.add_subparsers(dest="tool", required=True)
    for module in (codegen, sass, layout, pipeline, bench, numerics, coverage):
        module.register(sub)
    args = parser.parse_args(argv)
    try:
        if args.output:
            args.output.parent.mkdir(exist_ok=True, parents=True)
            if args.output.is_dir():
                parser.error(f"output is a directory: {args.output}")
        # A custom benchmark factory or reduction predicate may print progress.
        with redirect_stdout(sys.stderr):
            report = args.run(args)
        text = json.dumps(report, indent=2, allow_nan=False)
        if args.output:
            try:
                args.output.write_text(text + "\n")
            except OSError:
                print(text)
                raise
        else:
            print(text)
        if getattr(args, "fail_on_change", False):
            return int(bool(report["changed"]) or not report.get("complete", True))
        if hasattr(args, "failed"):
            return int(args.failed(report))
    except (ValueError, KeyError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"qk: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
