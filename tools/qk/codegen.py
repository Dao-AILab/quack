"""Compare code separately from build metadata, PTX and resource changes."""

import tempfile
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

from .capture import capture
from .layout import compare as compare_layouts
from .snapshot import snapshot


def _compare_section(a, b):
    code = [s.get("text_sha256") for s in (a, b)]
    before, after = a.get("instructions"), b.get("instructions")
    row = {}
    if all(code):
        row["text_equal"] = code[0] == code[1]
    if a.get("constants", {}) != b.get("constants", {}):
        row["constants_changed"] = True
    if before is not None and before == after:
        row["sass"] = "same listing"
    elif before is not None and after is not None:
        if a["opcodes"] != b["opcodes"]:
            row["sass"] = "opcode counts"
            delta = Counter(b["opcodes"])
            delta.subtract(a["opcodes"])
            row["opcode_delta"] = {k: v for k, v in sorted(delta.items()) if v}
        elif a["order_sha256"] != b["order_sha256"]:
            row["sass"] = "opcode order"
        else:
            row["sass"] = "operands/predication"
        for i, (x, y) in enumerate(zip_longest(before, after)):
            if x != y:
                row["first_change"] = {"index": i, "before": x, "after": y}
                break
    x, y = a["resources"], b["resources"]
    row["resource_changes"] = {
        k: [x.get(k), y.get(k)] for k in sorted(x.keys() | y.keys()) if x.get(k) != y.get(k)
    }
    return row


def _names(left, right):
    # A renamed singleton is unambiguous *within a named case*. Never pair
    # by position or by size in a multi-function cubin.
    if len(left) == len(right) == 1:
        yield next(iter(left)), next(iter(right))
    else:
        for key in sorted(left.keys() | right.keys()):
            yield key, key


def _compare_case(key, x, y, controls):
    if x is None or y is None:
        return {"status": "added" if x is None else "removed"}
    row = {"sections": {}}
    changes = set()
    if x.get("launch") != y.get("launch"):
        changes.add("launch")
        row["launch"] = [x.get("launch"), y.get("launch")]
    a, b = x.get("layouts", {}), y.get("layouts", {})
    row["layouts_checked"] = len(a.keys() & b.keys())
    for name in sorted(a.keys() | b.keys()):
        if a.get(name) == b.get(name):
            continue
        if name in a and name in b:
            check = compare_layouts(a[name], b[name])
            if check["equivalent"]:
                continue
        else:
            check = "removed" if name in a else "added"
        row.setdefault("layouts", {})[name] = check
        changes.add("layout")
    if lost := x["files"].keys() ^ y["files"].keys():
        changes.add("unpaired artifacts")
        row["unpaired"] = sorted(lost)
    if "ptx" in x["files"] and "ptx" in y["files"]:
        row["ptx_equal"] = x["files"]["ptx"]["sha256"] == y["files"]["ptx"]["sha256"]
        if not row["ptx_equal"]:
            changes.add("ptx")
    before, after = x["sections"], y["sections"]
    for old, new in _names(before, after):
        if old not in before or new not in after:
            changes.add("unpaired function")
            row["sections"][new] = "removed" if old in before else "added"
            continue
        detail = _compare_section(before[old], after[new])
        row["sections"][new] = detail
        if detail.get("constants_changed"):
            changes.add("constants")
        if detail.get("text_equal") is False:
            changes.add(".text")
            for label, control in controls.items():
                sections = control["cases"].get(key, {}).get("sections", {})
                match = (
                    next(iter(sections.values()))
                    if len(sections) == len(before) == 1
                    else sections.get(old)
                )
                if match and match.get("text_sha256") == before[old]["text_sha256"]:
                    detail.setdefault("restores_text", []).append(label)
        if "first_change" in detail:
            changes.add(detail["sass"])
        if detail["resource_changes"]:
            changes.add("resources")
    row["status"] = ", ".join(sorted(changes)) or "unchanged"
    return row


def compare(left, right, *, controls=None):
    """Diff two snapshot dictionaries. Controls are named snapshots of ablations."""
    a, b = left["cases"], right["cases"]
    rows = {}
    groups = defaultdict(list)
    for key in sorted(a.keys() | b.keys()):
        row = _compare_case(key, a.get(key), b.get(key), controls or {})
        groups[row["status"]].append(key)
        rows[key] = row
    drift = {
        k: [left.get(k), right.get(k)]
        for k in ("packages", "compiler", "environment", "driver_sha256")
        if left.get(k) != right.get(k)
    }
    return {
        "total": len(rows),
        "changed": len(rows) - len(groups.get("unchanged", [])),
        "build_differences": drift,
        "groups": dict(groups),
        "cases": rows,
    }


def _diff(args):
    def load(path):
        snap = snapshot(path)
        if Path(path).is_file() and Path(path).suffix != ".json":
            snap["cases"] = {"kernel": next(iter(snap["cases"].values()))}
        elif args.by_name:
            cases = {Path(k).name: v for k, v in snap["cases"].items()}
            if len(cases) != len(snap["cases"]):
                raise ValueError(f"duplicate case names in {path}; omit --by-name")
            snap["cases"] = cases
        return snap

    controls = {str(path): load(path) for path in args.control}
    with tempfile.TemporaryDirectory() as work:
        pair = []
        for i, path in enumerate([args.before, args.after]):
            if args.suite:
                path = capture(Path(work) / str(i), path, suite=args.suite)["snapshot"]
            pair.append(load(path))
        report = compare(*pair, controls=controls)
    if args.summary:
        report.pop("cases")
    return report


def register(subparsers):
    index = subparsers.add_parser("snapshot", help="index existing dumps into a portable manifest")
    index.add_argument("path")
    index.add_argument("--case", help="stable alias for a single dump")
    index.set_defaults(run=lambda a: snapshot(a.path, case=a.case))
    run = subparsers.add_parser("capture", help="compile in a fresh process and save a snapshot")
    run.add_argument("--source", default=".", help="checkout directory or trusted git revision")
    run.add_argument("--suite", choices=["gemm-epi"])
    run.add_argument("--case", help="stable alias for a single dump")
    run.add_argument("directory", help="new output directory")
    run.add_argument("command", nargs="*", help="-- python script.py [args ...]")
    run.set_defaults(
        run=lambda a: capture(a.directory, a.source, a.command, case=a.case, suite=a.suite)
    )
    diff = subparsers.add_parser("diff", help="compare dumps, directories, or captured snapshots")
    diff.add_argument("before")
    diff.add_argument("after")
    diff.add_argument(
        "--control", action="append", default=[], help="ablation dump directory or manifest"
    )
    diff.add_argument(
        "--suite", choices=["gemm-epi"], help="compile trusted revisions/checkouts first"
    )
    diff.add_argument("--summary", action="store_true")
    diff.add_argument(
        "--by-name", action="store_true", help="ignore worker directories if case names are unique"
    )
    diff.add_argument("--fail-on-change", action="store_true")
    diff.set_defaults(run=_diff)
