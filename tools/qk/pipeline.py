"""Check SMEM/TMEM reuse and schedule an unrolled pipeline on serial lanes."""

import json
from graphlib import CycleError, TopologicalSorter
from itertools import combinations
from pathlib import Path
from statistics import median_low


def _name(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _fields(row, allowed):
    if not isinstance(row, dict) or not row.keys() <= allowed:
        raise ValueError(f"expected an object with fields {sorted(allowed)}, got {row!r}")


def _index(rows, fields):
    if not isinstance(rows, list):
        raise ValueError("ops and buffers must be arrays")
    result = {}
    for row in rows:
        _fields(row, fields | {"id"})
        name = row.get("id")
        if not _name(name) or name in result:
            raise ValueError(f"missing, invalid or duplicate id: {name!r}")
        result[name] = row
    return result


def _refs(names, known, label):
    if not isinstance(names, list) or not all(_name(n) and n in known for n in names):
        raise ValueError(f"{label}: expected a list of known names, got {names!r}")
    return names


def _dependencies(ops, barriers):
    if not isinstance(barriers, dict):
        raise ValueError("barriers must map phase names to arriving ops")
    for phase, arrivals in barriers.items():
        if not _name(phase) or not _refs(arrivals, ops, phase):
            raise ValueError(f"invalid or empty barrier phase: {phase!r}")

    last, ready, deps = {}, {}, {}
    for name, op in ops.items():
        lane = op.get("lane")
        if not _name(lane):
            raise ValueError(f"{name}: expected lane name")
        ready[name] = list(_refs(op.get("after", []), ops, f"{name}.after"))
        if lane in last:
            ready[name].append(last[lane])
        last[lane] = name
        phases = _refs(op.get("wait", []), barriers, f"{name}.wait")
        deps[name] = ready[name] + [src for phase in phases for src in barriers[phase]]
    return ready, deps


def _schedule(ops, barriers, durations):
    ready, deps = _dependencies(ops, barriers)
    try:
        order = list(TopologicalSorter(deps).static_order())
    except CycleError as exc:
        raise ValueError("dependency cycle: " + " -> ".join(exc.args[1])) from exc

    timeline, end, parent, ancestors = {}, {}, {}, {}
    for name in order:
        op = ops[name]
        ns = durations.get(name, op.get("ns"))
        if type(ns) is not int or ns <= 0:
            raise ValueError(f"{name}: ns must be a positive integer")
        ancestors[name] = set(deps[name])
        for src in deps[name]:
            ancestors[name].update(ancestors[src])
        parent[name] = max(deps[name], key=end.get, default=None)
        start = end.get(parent[name], 0)
        end[name] = start + ns
        # All waits are simultaneous. Attribute only the delay beyond lane/after readiness.
        available = max((end[src] for src in ready[name]), default=0)
        timeline[name] = {
            "lane": op["lane"],
            "start_ns": start,
            "end_ns": end[name],
            "wait_ns": start - available,
            "barrier_ready_ns": {
                phase: max(end[src] for src in barriers[phase]) for phase in op.get("wait", [])
            },
        }
    tail = max(end, key=end.get)
    path = []
    while tail is not None:
        path.append(tail)
        tail = parent[tail]
    return {
        "makespan_ns": max(end.values()),
        "critical_path": path[::-1],
        "timeline": timeline,
    }, ancestors


def _lifetimes(buffers, timeline, ancestors):
    lives, issues, accesses = {}, [], {}
    for name, buf in buffers.items():
        space, offset, size = buf.get("space"), buf.get("offset"), buf.get("size")
        if space not in ("smem", "tmem") or type(offset) is not int or offset < 0:
            raise ValueError(f"{name}: expected smem or tmem and a nonnegative integer offset")
        if type(size) is not int or size <= 0:
            raise ValueError(f"{name}: size must be a positive integer")
        (write,) = _refs([buf.get("write")], timeline, f"{name}.write")
        reads = _refs(buf.get("reads", []), timeline, f"{name}.reads")
        accesses[name] = {write, *reads}
        issue = timeline[write]["start_ns"]
        land = timeline[write]["end_ns"]
        release = max(timeline[op]["end_ns"] for op in accesses[name])
        lives[name] = {
            "space": space,
            "range": [offset, offset + size],
            "issue_ns": issue,
            "land_ns": land,
            "release_ns": release,
            "hold_ns": release - land,
        }
        for read in reads:
            if write not in ancestors[read]:
                issues.append(
                    {
                        "kind": "missing_publish",
                        "buffer": name,
                        "write": write,
                        "read": read,
                        "gap_ns": timeline[read]["start_ns"] - land,
                    }
                )

    # A favorable schedule isn't a proof: *every* access must precede the next writer.
    for a, b in combinations(lives, 2):
        x, y = lives[a], lives[b]
        lo = max(x["range"][0], y["range"][0])
        hi = min(x["range"][1], y["range"][1])
        if x["space"] != y["space"] or lo >= hi:
            continue
        missing_before_b = accesses[a] - ancestors[buffers[b]["write"]]
        missing_before_a = accesses[b] - ancestors[buffers[a]["write"]]
        if missing_before_b and missing_before_a:
            overlap = min(x["release_ns"], y["release_ns"]) - max(x["issue_ns"], y["issue_ns"])
            issues.append(
                {
                    "kind": "unsafe_reuse",
                    "space": x["space"],
                    "range": [lo, hi],
                    "missing_before_write": {
                        a: sorted(missing_before_a),
                        b: sorted(missing_before_b),
                    },
                    "overlap_ns": max(0, overlap),
                }
            )
    return lives, issues


def analyze(model: dict, durations: dict[str, int] | None = None) -> dict:
    """Schedule at earliest legal starts; independently check declared buffer protocols."""
    _fields(model, {"ops", "barriers", "buffers"})
    ops = _index(model.get("ops"), {"lane", "ns", "after", "wait", "iket"})
    buffers = _index(model.get("buffers", []), {"space", "offset", "size", "write", "reads"})
    if not ops:
        raise ValueError("expected at least one op")
    durations = durations or {}
    _refs(list(durations), ops, "duration overrides")
    report, ancestors = _schedule(ops, model.get("barriers", {}), durations)
    report["lifetimes"], report["issues"] = _lifetimes(buffers, report["timeline"], ancestors)
    return report


def pack(model, *, smem_alignment=128, tmem_alignment=32):
    """Minimize each address span without inserting new synchronization."""
    try:
        from ortools.sat.python import cp_model
    except ImportError as exc:
        raise RuntimeError("install ortools>=9.12 for --pack") from exc

    # Put every buffer at zero to ask the checker for *all* unordered pairs.
    # Even nonoverlapping timestamps cannot justify aliasing such a pair.
    buffers = [dict(b, offset=0) for b in model.get("buffers", [])]
    # Packing only uses dependency paths. A model need not have timings yet.
    conflicts = analyze(dict(model, buffers=buffers), {op["id"]: 1 for op in model["ops"]})[
        "issues"
    ]
    if any(issue["kind"] == "missing_publish" for issue in conflicts):
        raise ValueError("cannot pack before fixing missing publications")
    result = {}
    for space, align in (("smem", smem_alignment), ("tmem", tmem_alignment)):
        if type(align) is not int or align < 1:
            raise ValueError("expected a positive alignment")
        sizes = {b["id"]: b["size"] for b in buffers if b["space"] == space}
        if not sizes:
            continue
        cp = cp_model.CpModel()
        limit = sum((n + align - 1) // align for n in sizes.values())
        starts = {k: cp.new_int_var(0, limit, k) * align for k in sizes}
        span = cp.new_int_var(0, limit * align, "span")
        for k, size in sizes.items():
            cp.add(starts[k] + size <= span)
        for issue in conflicts:
            if issue["space"] == space:
                a, b = issue["missing_before_write"]
                first = cp.new_bool_var(f"{a} below {b}")
                cp.add(starts[a] + sizes[a] <= starts[b]).only_enforce_if(first)
                cp.add(starts[b] + sizes[b] <= starts[a]).only_enforce_if(first.Not())
        cp.minimize(span)
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = 5
        solver.parameters.num_search_workers = 1
        status = solver.solve(cp)
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            raise RuntimeError(f"packing {space}: {solver.status_name(status)}")
        result[space] = dict(
            span=solver.value(span),
            optimal=status == cp_model.OPTIMAL,
            offsets={k: solver.value(x) for k, x in starts.items()},
        )
    return result


def perfetto(report: dict) -> dict:
    """Chrome complete events take microseconds, even with displayTimeUnit=ns."""
    events, tracks = [], {}

    def span(track, name, start, end, args):
        if end == start:
            return
        if track not in tracks:
            tracks[track] = len(tracks) + 1
            events.append(
                {
                    "ph": "M",
                    "pid": 1,
                    "tid": tracks[track],
                    "name": "thread_name",
                    "args": {"name": track},
                }
            )
        events.append(
            {
                "ph": "X",
                "pid": 1,
                "tid": tracks[track],
                "name": name,
                "ts": start / 1000,
                "dur": (end - start) / 1000,
                "args": args,
            }
        )

    for name, op in report["timeline"].items():
        track = "lane: " + op["lane"]
        start = op["start_ns"]
        span(track, f"wait: {name}", start - op["wait_ns"], start, op["barrier_ready_ns"])
        span(track, name, start, op["end_ns"], {"critical": name in report["critical_path"]})
    for name, buf in report["lifetimes"].items():
        lo, hi = buf["range"]
        track = f"{buf['space']} [{lo},{hi}): {name}"
        span(track, "in flight", buf["issue_ns"], buf["land_ns"], {})
        span(track, "hold", buf["land_ns"], buf["release_ns"], {})
    return {"traceEvents": events, "displayTimeUnit": "ns"}


def _iket_durations(doc, ops):
    """Calibrate only explicitly named ranges in IKET graph replay traces."""
    try:
        selected = {op["id"]: op["iket"] for op in ops if "iket" in op}
        if not selected or not all(map(_name, selected.values())):
            raise ValueError("--iket needs ops with nonempty iket range names")
        samples = {name: [] for name in selected.values()}
        for launches in [doc.get("launches", []), *doc.get("graphLaunches", {}).values()]:
            for launch in launches:
                for event in launch["ranges"]:
                    index = event["rangeNameIdx"]
                    if type(index) is not int or index < 0:
                        raise ValueError(f"invalid IKET rangeNameIdx: {index!r}")
                    name = doc["stringTable"][index]
                    if name in samples:
                        dt = event["endTs"] - event["startTs"]
                        if type(dt) is not int or dt < 0:
                            raise ValueError(f"invalid IKET duration for {name!r}: {dt!r}")
                        samples[name].append(dt)
    except (AttributeError, TypeError, KeyError, IndexError) as exc:
        raise ValueError(f"expected an IKET graphLaunches trace: {exc}") from exc
    for name, values in samples.items():
        if not values:
            raise ValueError(f"no IKET samples for {name!r}")
        if not median_low(values):
            raise ValueError(f"median duration for {name!r} below IKET timer resolution")
    return {op: median_low(samples[name]) for op, name in selected.items()}


def run(args) -> dict:
    model = json.loads(args.model.read_bytes())
    measured = (
        _iket_durations(json.loads(args.iket.read_bytes()), model["ops"]) if args.iket else {}
    )
    overrides = {}
    for spec in args.duration or ():
        name, _, ns = spec.rpartition("=")
        if not name or not ns.isdecimal():
            raise ValueError(f"expected OP=NS, got {spec!r}")
        overrides[name] = int(ns)
    report = analyze(model, measured | overrides)
    if overrides and all("ns" in op or op["id"] in measured for op in model["ops"]):
        report["baseline_ns"] = analyze(model, measured)["makespan_ns"]
    if measured:
        report["iket_ns"] = measured
    if args.pack:
        report["packing"] = pack(model)
    if args.trace:
        args.trace.write_text(json.dumps(perfetto(report)))
    return report


def register(subparsers):
    parser = subparsers.add_parser("pipeline", help=__doc__)
    parser.add_argument("model", type=Path, help="pipeline JSON (see tools/qk/PIPELINE.md)")
    parser.add_argument("--iket", type=Path, help="calibrate named ranges from an IKET graph trace")
    parser.add_argument(
        "--duration", metavar="OP=NS", action="append", help="what-if duration (repeatable)"
    )
    parser.add_argument("--trace", type=Path, help="write a Perfetto-compatible Chrome trace")
    parser.add_argument(
        "--pack", action="store_true", help="solve for aligned buffer offsets (OR-Tools)"
    )
    parser.set_defaults(run=run, failed=lambda r: bool(r["issues"]))
