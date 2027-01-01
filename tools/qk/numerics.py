"""Offline numerical probes, mismatch localization and predicate-guided reduction."""

import importlib
import json
import math
from collections import deque
from copy import deepcopy
from pathlib import Path

import numpy as np


def as_numpy(value, *, raw=False):
    """Accept NumPy arrays or dense torch tensors without importing torch at startup."""
    if hasattr(value, "detach"):
        value = value.detach().cpu()
        if value.is_floating_point() and (
            value.element_size() == 1 or str(value.dtype) == "torch.bfloat16"
        ):
            import torch

            if raw:
                value = value.view(torch.uint8 if value.element_size() == 1 else torch.uint16)
            else:
                value = value.float()
    a = np.asarray(value)
    if a.dtype.kind not in "biuf" or a.itemsize > 8:
        raise ValueError(f"expected real numeric data, got {a.dtype}")
    return a.view(f"{a.dtype.byteorder}u{a.itemsize}") if raw else a


def probe(kind, width=192, block=32):
    """FP32 rows for a reduction, or A for a GEMM with a controlled B."""
    if min(width, block) < 1:
        raise ValueError("width and block must be positive")
    if kind == "onehot":
        return np.eye(width, dtype=np.float32)
    if kind in ("coordinates", "poison"):
        # Encode indices in base 128 so every digit survives even a BF16 copy.
        digits = max(1, ((width - 1).bit_length() + 6) // 7)
        pitch = width if kind == "coordinates" else (width // block + 1) * block
        a = np.full((digits, pitch), np.nan, np.float32)
        index = np.arange(width)
        for row in a:
            row[:width] = index % 128
            index //= 128
        return a
    if kind == "cancellation":
        if width < 97:
            raise ValueError("cancellation needs K >= 97")
        a = np.zeros((3, width), np.float32)
        a[0, [0, 64, 96]] = a[1, [0, 32, 64]] = [2**24, 1, -(2**24)]
        a[2, [0, 64]] = [36, -6 * 2**-34]
        return a
    if kind == "edges":
        a = np.zeros((7, width), np.float32)
        a[0, ::block] = np.finfo(np.float32).max
        a[1, block - 1 :: block] = a[1, -1] = -np.finfo(np.float32).max
        a[2, ::2] = -0.0
        a[3] = np.finfo(np.float32).smallest_subnormal
        a[4, -1] = -np.inf
        a[5, ::block] = np.nan
        a[6] = np.nan
        return a
    raise ValueError(f"unknown probe: {kind}")


def _ordered(a, dtype):
    # Fold negative IEEE encodings around zero. Both signed zeros map to the sign bit.
    bits = a.view(a.dtype.str.replace("f", "u"))
    if dtype == "bfloat16":
        bits = (bits >> 16).astype(np.uint16)
    sign = 1 << (8 * bits.itemsize - 1)
    return np.where(bits & sign, ~bits + 1, bits | sign)


def _number(x):
    return x.item() if np.isfinite(x) else str(x)


def compare(actual, expected, *, atol=0.0, rtol=0.0, equal_nan=False, bitwise=False, tile=None):
    """Return a JSON-safe, bounded report. No broadcasting or implicit tolerance."""
    packed = str(getattr(actual, "dtype", "")).startswith("torch.float4")
    if packed and not bitwise:
        raise ValueError("compare packed FP4 with --bitwise or unpack it first")
    a, b = as_numpy(actual, raw=packed), as_numpy(expected, raw=packed)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    if not all(math.isfinite(t) and t >= 0 for t in (atol, rtol)):
        raise ValueError("tolerances must be finite and nonnegative")
    if tile is not None and (len(tile) != a.ndim or min(tile, default=0) <= 0):
        raise ValueError("tile needs a positive size per dimension")
    dtype = str(getattr(actual, "dtype", a.dtype)).removeprefix("torch.")
    reference_dtype = str(getattr(expected, "dtype", b.dtype)).removeprefix("torch.")
    same_dtype = dtype == reference_dtype
    if bitwise:
        if not same_dtype or atol or rtol or equal_nan:
            raise ValueError("bitwise needs identical dtypes and no tolerance or equal_nan")
        x, y = (a, b) if packed else (as_numpy(actual, raw=True), as_numpy(expected, raw=True))
        bad = x != y
    elif a.dtype.kind != "f" or b.dtype.kind != "f":
        if a.dtype != b.dtype or atol or rtol:
            raise ValueError("integer comparisons require identical dtypes and no tolerance")
        bad = a != b
    elif not (atol or rtol or equal_nan):
        bad = a != b
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            bad = ~np.isclose(a.astype(np.float64), b.astype(np.float64), rtol, atol, equal_nan)

    flat = np.flatnonzero(bad)
    report = dict(
        shape=list(a.shape),
        elements=a.size,
        mismatches=flat.size,
        actual_dtype=dtype,
        expected_dtype=reference_dtype,
    )
    if not flat.size:
        return report
    coords = np.array(np.unravel_index(flat, a.shape)).T if a.ndim else np.empty((1, 0), int)

    def sample(i):
        j = flat[i]
        row = dict(index=coords[i].tolist(), actual=_number(a.flat[j]), expected=_number(b.flat[j]))
        if bitwise:
            row.update(actual_bits=hex(x.flat[j]), expected_bits=hex(y.flat[j]))
        return row

    report.update(first=sample(0), bounds=[coords.min(0).tolist(), coords.max(0).tolist()])
    if tile is not None:
        ids, counts = np.unique(coords // tile, axis=0, return_counts=True)
        report["hot_tiles"] = [
            dict(tile=ids[i].tolist(), mismatches=int(counts[i]))
            for i in np.argsort(-counts, kind="stable")[:5]
        ]
    if packed:
        return report  # Byte differences are not arithmetic differences of packed values.
    u, v = a.flat[flat], b.flat[flat]
    finite = np.isfinite(u) & np.isfinite(v)
    report["nonfinite_mismatches"] = int((~finite).sum())
    if (
        same_dtype
        and flat.size <= 1_000_000
        and finite.all()
        and not bitwise
        and not (rtol or atol)
    ):
        report["same_mismatched_values_unordered"] = bool(np.array_equal(np.sort(u), np.sort(v)))
    if finite.any():
        u, v = u[finite], v[finite]
        if a.dtype.kind == "f":
            with np.errstate(over="ignore"):
                diff = np.abs(u.astype(np.float64) - v.astype(np.float64))
            if same_dtype and not dtype.startswith("float8"):
                p, q = _ordered(u, dtype), _ordered(v, dtype)
                report["max_ulp"] = int((np.maximum(p, q) - np.minimum(p, q)).max())
        else:
            diff = np.maximum(u, v).astype(np.uint64) - np.minimum(u, v).astype(np.uint64)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            rel = np.where(diff == 0, 0, diff / np.abs(v.astype(np.float64)))
        report.update(
            max_abs=_number(diff.max()),
            max_rel=_number(rel.max()),
            worst_abs=sample(np.flatnonzero(finite)[diff.argmax()]),
        )
    return report


def _dimensions(inputs, axes):
    groups = {}
    if axes.keys() - inputs.keys():
        raise ValueError("unknown input in axes")
    for name, labels in axes.items():
        if not isinstance(labels, str) or len(labels) != inputs[name].ndim:
            raise ValueError(f"expected one axis label per dimension of {name}")
        for axis, label in enumerate(labels):
            if label != "-":
                groups.setdefault(label, []).append((name, axis))
    for label, group in groups.items():
        if len({inputs[k].shape[d] for k, d in group}) != 1:
            raise ValueError(f"inconsistent extents for axis {label}")
    return groups.values()


def _fails(predicate, inputs, config):
    result = predicate({k: v.copy() for k, v in inputs.items()}, deepcopy(config))
    if not isinstance(result, (bool, np.bool_)):
        raise ValueError("failure predicate must return a boolean")
    return bool(result)


def minimize(inputs, config, fails, *, axes=None, defaults=None, max_calls=256):
    """Greedily simplify config, trim linked prefixes, then zero chunks without shifting lanes."""
    if not isinstance(config, dict) or not all(
        obj is None or isinstance(obj, dict) for obj in (axes, defaults)
    ):
        raise ValueError("config, axes and defaults must be mappings")
    if any(
        str(getattr(v, "dtype", "")).startswith(("torch.bfloat16", "torch.float8", "torch.float4"))
        for v in inputs.values()
    ):
        raise ValueError("use as_numpy(t, raw=True) and restore the dtype in your predicate")
    inputs = {k: as_numpy(v).copy() for k, v in inputs.items()}
    groups = _dimensions(inputs, axes or {})
    calls = 0

    class BudgetReached(Exception):
        pass

    def accept(candidate, cfg):
        nonlocal calls
        if calls >= max_calls:
            raise BudgetReached
        calls += 1
        return _fails(fails, candidate, cfg)

    if max_calls < 1 or not accept(inputs, config):
        raise ValueError("need a positive budget and a failing initial case")
    try:
        changed = True
        while changed:
            changed = False
            for k, default in (defaults or {}).items():
                if k in config and config[k] != default:
                    trial = config | {k: default}
                    if accept(inputs, trial):
                        config, changed = trial, True
            for group in groups:
                name, axis = group[0]
                size = inputs[name].shape[axis]
                for power in reversed(range((size - 1).bit_length())):
                    end = size - (1 << power)
                    if end < 1:
                        continue
                    smaller = inputs.copy()
                    for k, d in group:
                        smaller[k] = smaller[k][(slice(None),) * d + (slice(end),)]
                    if accept(smaller, config):
                        inputs, size, changed = smaller, end, True
            # Breadth first: try large chunks of every operand before individual lanes.
            queue = deque((k, np.flatnonzero(as_numpy(v, raw=True))) for k, v in inputs.items())
            while queue:
                name, idx = queue.popleft()
                if not idx.size:
                    continue
                a = inputs[name].copy()
                a.flat[idx] = 0
                smaller = inputs | {name: a}
                if accept(smaller, config):
                    inputs, changed = smaller, True
                elif idx.size > 1:
                    mid = idx.size // 2
                    queue.extend(((name, idx[:mid]), (name, idx[mid:])))
    except BudgetReached:
        pass
    return inputs, config, calls


def _run(args):
    if args.action == "probe":
        array = probe(args.kind, args.width, args.block)
        with args.out.open("wb") as f:
            np.save(f, array)
        return dict(path=str(args.out), shape=list(array.shape), kind=args.kind)
    if args.action == "compare":
        return compare(
            np.load(args.actual),
            np.load(args.expected),
            atol=args.atol,
            rtol=args.rtol,
            bitwise=args.bitwise,
            equal_nan=args.equal_nan,
            tile=args.tile,
        )
    module, name = args.predicate.split(":")
    try:
        fails = getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError) as exc:
        raise ValueError(f"cannot load {args.predicate}: {exc}") from exc
    archive = np.load(args.inputs, allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError("expected a .npz of named input arrays")
    with archive:
        inputs = dict(archive)
    if args.action == "replay":
        config = json.loads(inputs.pop("__config__").item())
        return dict(reproduced=_fails(fails, inputs, config))
    if {"__config__", "allow_pickle", "file"} & inputs.keys():
        raise ValueError("__config__, allow_pickle and file are reserved for the repro")
    inputs, cfg, calls = minimize(
        inputs, args.config, fails, axes=args.axes, defaults=args.defaults, max_calls=args.max_calls
    )
    with args.out.open("wb") as f:
        np.savez_compressed(f, __config__=json.dumps(cfg, allow_nan=False), **inputs)
    return dict(
        path=str(args.out),
        calls=calls,
        budget_exhausted=calls == args.max_calls,
        config=cfg,
        shapes={k: list(v.shape) for k, v in inputs.items()},
        active_words={k: int(np.count_nonzero(as_numpy(v, raw=True))) for k, v in inputs.items()},
        replay=["numerics", "replay", str(args.out), args.predicate],
    )


def register(subparsers):
    parser = subparsers.add_parser("numerics", help="probe, compare or minimize numerical failures")
    parser.set_defaults(run=_run)
    actions = parser.add_subparsers(dest="action", required=True)
    p = actions.add_parser("probe", help="write FP32 probe rows to .npy")
    p.add_argument("kind", choices=("onehot", "cancellation", "edges", "coordinates", "poison"))
    p.add_argument("out", type=Path)
    p.add_argument("--width", type=int, default=192)
    p.add_argument("--block", type=int, default=32)
    p = actions.add_parser("compare", help="localize differing .npy outputs")
    p.set_defaults(failed=lambda r: bool(r["mismatches"]))
    p.add_argument("actual", type=Path)
    p.add_argument("expected", type=Path)
    p.add_argument("--atol", type=float, default=0.0)
    p.add_argument("--rtol", type=float, default=0.0)
    p.add_argument("--bitwise", action="store_true")
    p.add_argument("--equal-nan", action="store_true")
    p.add_argument("--tile", type=int, nargs="+")
    for action in ("replay", "minimize"):
        p = actions.add_parser(action, help=f"{action} a failing .npz with a Python predicate")
        p.add_argument("inputs", type=Path)
        p.add_argument("predicate", metavar="module:function")
        if action == "replay":
            p.set_defaults(failed=lambda r: not r["reproduced"])
        if action == "minimize":
            p.add_argument("out", type=Path)
            p.add_argument("--config", type=json.loads, default={})
            p.add_argument("--defaults", type=json.loads, default={})
            p.add_argument(
                "--axes",
                type=json.loads,
                default={},
                help='linked dimensions, e.g. {"a":"mk","b":"nk"}',
            )
            p.add_argument("--max-calls", type=int, default=256)
