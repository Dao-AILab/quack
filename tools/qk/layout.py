"""Enumerate static CuTe layouts and thread/value copies. See LAYOUT.md for units."""

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _pair(layout):
    return layout.shape, layout.stride


def from_cute(layout, *, bits=None, sw=None, tv=None, copy=None, side=None) -> dict:
    """Pass an SMEM tensor, or a static layout with explicit width and pointer swizzle."""
    if hasattr(layout, "iterator"):
        if bits is not None or sw is not None:
            raise ValueError("a tensor already supplies its width and pointer swizzle")
        bits = layout.element_type.width
        sw = getattr(layout.iterator.type, "swizzle_type", None)
        layout = layout.layout
    if bits is None:
        raise ValueError("supply bits for a bare layout")
    spec = {"bits": bits}
    if hasattr(layout, "outer"):
        if (sw is not None and sw.num_bits) or not hasattr(layout.inner, "num_bits"):
            raise ValueError("expected a single composed Swizzle")
        spec.update(offset=layout.offset, sw_unit="element")
        sw, layout = layout.inner, layout.outer
    if sw is not None and sw.num_bits:
        spec["sw"] = (sw.num_bits, sw.num_base, sw.num_shift)
    spec["shape"], spec["strides"] = _pair(layout)
    if copy is not None:
        if tv is not None or side not in ("src", "dst"):
            raise ValueError("copy requires side='src' or 'dst' and no separate tv")
        import cutlass.cute as cute

        tv = copy.layout_src_tv_tiled if side == "src" else copy.layout_dst_tv_tiled
        tiles = [t if hasattr(t, "stride") else cute.make_layout(t) for t in copy.tiler_mn]
        spec["tiles"] = [_pair(t) for t in tiles]
        spec["reps"] = [
            _pair(cute.complement(t, cute.size(layout, mode=[i]))) for i, t in enumerate(tiles)
        ]
        if "Matrix" in type(getattr(copy, "op", None)).__name__:
            spec["matrix"] = True
    elif side is not None:
        raise ValueError("side requires a tiled copy")
    if tv is not None:
        spec["tv"] = _pair(tv)
    return spec


def _check_size(n):
    if n > 1 << 20:
        raise ValueError("layout exceeds enumeration limit (2^20 entries)")


def _digits(shape, strides):
    if isinstance(shape, (tuple, list)) and shape and isinstance(strides, (tuple, list)):
        for s, d in zip(shape, strides, strict=True):
            yield from _digits(s, d)
    elif type(shape) is int and shape > 0 and type(strides) is int and strides >= 0:
        yield shape, strides
    else:
        raise ValueError("expected congruent positive static shapes and nonnegative strides")


def _offsets(pair):
    """Evaluate a nested layout at all CuTe integer coordinates (first leaf fastest)."""
    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
        raise ValueError("expected [shape, strides]")
    digits = list(_digits(*pair))
    size = math.prod(s for s, _ in digits)
    _check_size(size)
    if sum((s - 1) * d for s, d in digits) >= 1 << 52:
        raise ValueError("layout offset too large")
    index = np.arange(size)
    result = np.zeros_like(index)
    for s, d in digits:
        if s > 1:
            result += (index % s) * d
            index //= s
    return result


def _modes(pair):
    if not isinstance(pair, (tuple, list)) or len(pair) != 2:
        raise ValueError("expected [shape, strides]")
    if type(pair[0]) is int:
        return [pair]
    if not all(isinstance(x, (tuple, list)) and x for x in pair):
        raise ValueError("expected nonempty modes")
    return list(zip(*pair, strict=True))


def _owners(tv, dims, tiles, reps):
    thread, value = map(_offsets, _modes(tv))
    _check_size(thread.size * value.size)
    index = thread[:, None] + value
    if tiles is None and reps is None:
        if index.max() >= math.prod(dims):
            raise ValueError("TV index outside layout")
        return index

    # Expand tile coordinates independently of the physical layout. Value slots
    # run fastest, followed by repetitions in mode order (including trailing stages).
    if not all(isinstance(x, (tuple, list)) and 0 < len(x) <= len(dims) for x in (tiles, reps)):
        raise ValueError("expected tiles and reps for the tiled modes")
    modes = list(zip(tiles, reps, strict=True))
    modes.extend(((1, 0), (size, 1)) for size in dims[len(modes) :])
    base = np.zeros_like(index)
    repeats = np.array([0])
    scale = 1
    for (tile, rep), size in zip(modes, dims, strict=True):
        t, r = _offsets(tile), _offsets(rep)
        _check_size(index.size * repeats.size * r.size)
        coord = t[index % t.size]
        if coord.max() + r.max() >= size:
            raise ValueError("tile or repetition outside layout")
        base += scale * coord
        repeats = (repeats + scale * r[:, None]).ravel()
        index //= t.size
        scale *= size
    if index.any():
        raise ValueError("TV index outside tiler")
    return (base[:, None, :] + repeats[:, None]).reshape(thread.size, -1)


@dataclass
class _Table:
    dims: list[int]
    bits: int
    address: np.ndarray  # logical ordinal -> first physical bit
    tv: np.ndarray | None  # [thread, slot] -> logical ordinal
    matrix: bool = False


def _table(spec):
    allowed = {
        "shape",
        "strides",
        "bits",
        "offset",
        "sw",
        "sw_unit",
        "tv",
        "tiles",
        "reps",
        "matrix",
    }
    if not isinstance(spec, dict) or set(spec) - allowed:
        raise ValueError(f"expected layout object with fields {sorted(allowed)}")
    pair = spec["shape"], spec["strides"]
    bits, offset = spec["bits"], spec.get("offset", 0)
    if type(bits) is not int or bits not in (1, 2, 4, 8, 16, 32, 64, 128):
        raise ValueError("bits must be a power of two from 1 to 128")
    if type(offset) is not int or not 0 <= offset < 1 << 52:
        raise ValueError("expected nonnegative static element offset < 2^52")
    address = (_offsets(pair) + offset) * bits
    dims = [math.prod(s for s, _ in _digits(*mode)) for mode in _modes(pair)]
    if "sw" in spec or "sw_unit" in spec:
        sw, unit = spec["sw"], spec.get("sw_unit", "byte")
        if not isinstance(sw, (list, tuple)) or not all(type(v) is int for v in sw):
            raise ValueError("expected sw=[bits, base, shift]")
        b, m, s = sw
        if unit not in ("byte", "element") or b < 0 or m < 0 or abs(s) < b:
            raise ValueError("invalid CuTe swizzle or sw_unit")
        m += 3 if unit == "byte" else bits.bit_length() - 1
        if b and (m < bits.bit_length() - 1 or m + b + abs(s) > 62):
            raise ValueError("swizzle splits an element or exceeds address range")
        if b:
            source = (address >> (m + max(0, s))) & ((1 << b) - 1)
            address ^= source << (m - min(0, s))
    tv = None
    if {"tv", "tiles", "reps"} & spec.keys():
        tv = _owners(spec["tv"], dims, spec.get("tiles"), spec.get("reps"))
    return _Table(dims, bits, address, tv, spec.get("matrix", False))


def _coverage(index, start, size, step=1):
    unique, counts = np.unique(index, return_counts=True)
    result = {"holes": size - unique.size, "duplicates": index.size - unique.size}
    if result["holes"]:
        # Find the first gap without allocating the potentially sparse address span.
        i = np.count_nonzero(unique == start + step * np.arange(unique.size))
        result["first_hole"] = int(start + step * i)
    if result["duplicates"]:
        value = unique[np.argmax(counts > 1)]
        result["first_duplicate"] = int(value)
        result["duplicate_at"] = np.argwhere(index == value)[:2].tolist()
    return result


def _access(address, bits):
    """Ordinary lane accesses: largest common aligned vector, then warp/phase estimates."""
    threads, slots = address.shape
    vec = 128 // bits
    limit = None
    while vec > 1:
        if slots % vec:
            limit = dict(reason="slot_count", vector_bits=bits * vec)
        else:
            groups = address.reshape(threads, -1, vec)
            misaligned = groups[:, :, 0] % (bits * vec) != 0
            bad = misaligned | (np.diff(groups) != bits).any(axis=2)
            if not bad.any():
                break
            t, g = divmod(int(bad.argmax()), slots // vec)
            limit = dict(
                reason="alignment" if misaligned[t, g] else "stride",
                vector_bits=bits * vec,
                thread=t,
                slot=g * vec,
                address_bits=groups[t, g].tolist(),
            )
        vec //= 2
    width = vec * bits
    lanes = min(32, 1024 // width)
    sectors = vectors = phases = waves = worst = 0
    conflict = None
    for t in range(0, threads, 32):
        for slot in range(0, slots, vec):
            warp = address[t : t + 32, slot]
            # Aligned power-of-two vectors neither straddle a sector nor partially overlap.
            starts = set(map(int, warp))
            vectors += len(starts)
            sectors += len({a // 256 for a in starts})
            for lane in range(0, warp.size, lanes):
                starts = warp[lane : lane + lanes] // 32
                # Count distinct 32-bit words, not requests: a broadcast costs one.
                words = {int(w) + i for w in starts for i in range(max(1, width // 32))}
                bank, cost = Counter(w % 32 for w in sorted(words)).most_common(1)[0]
                phases += 1
                waves += cost
                if cost > worst:
                    worst = cost
                    if cost > 1:
                        conflict = dict(
                            first_thread=t + lane,
                            slot=slot,
                            bank=bank,
                            words=sorted(w for w in words if w % 32 == bank),
                        )
    return dict(
        vector_bits=width,
        vector_limit=limit,
        warp_instructions=math.ceil(threads / 32) * (slots // vec),
        sectors_32B=sectors,
        sector_utilization=vectors * width / (256 * sectors),
        phases=phases,
        wavefronts=waves,
        max_bank_conflict=worst,
        worst_conflict=conflict,
    )


def _report(table, dump):
    a, bits, tv = table.address, table.bits, table.tv
    start = int(a.min())
    span = int(a.max()) + bits - start
    report = dict(
        dims=table.dims,
        bits=bits,
        start_bit=start,
        span_bits=span,
        physical=_coverage(a, start, span // bits, bits),
    )
    if tv is not None:
        report.update(
            threads=tv.shape[0],
            slots=tv.shape[1],
            logical=_coverage(tv, 0, a.size),
            access=None if table.matrix else _access(a[tv], bits),
        )
    if dump:
        report["address_bits"] = a.tolist()
        if tv is not None:
            report["thread_slots"] = tv.tolist()
    return report


def analyze(spec: dict, *, dump=False) -> dict:
    """Check physical coverage and, if given, logical TV coverage and access costs."""
    return _report(_table(spec), dump)


def _expand(table, axis, unit):
    """Split wide elements along one logical axis and in each thread's slot order."""
    factor = table.bits // unit
    if factor == 1:
        return table
    dims = table.dims.copy()
    dims[axis] *= factor
    _check_size(math.prod(dims))
    stride = math.prod(dims[:axis])
    sub = np.arange(factor)
    a = table.address.reshape(-1, 1, stride) + (unit * sub[:, None])
    tv = table.tv
    if tv is not None:
        _check_size(tv.size * factor)
        idx = tv[:, :, None]
        tv = (idx % stride + (idx // stride * factor + sub) * stride).reshape(len(tv), -1)
    return _Table(dims, unit, a.ravel(), tv)


def _point(table, ordinal):
    coord = np.unravel_index(ordinal, table.dims, order="F")
    return dict(coord=list(map(int, coord)), address_bit=int(table.address[ordinal]))


def compare(left: dict, right: dict, *, pack_axis=None, dump=False) -> dict:
    """Compare logical bit addresses and thread/slot ownership independently."""
    x, y = _table(left), _table(right)
    if pack_axis is None:
        # A packed view can only differ in the extent of the split axis.
        axes = [i for i, (m, n) in enumerate(zip(x.dims, y.dims)) if m != n]
        pack_axis = axes[0] if len(axes) == 1 else 0
    if not 0 <= pack_axis < min(len(x.dims), len(y.dims)):
        raise ValueError("pack axis outside layout")
    unit = min(x.bits, y.bits)
    result = dict(left=_report(x, dump), right=_report(y, dump), unit_bits=unit, equivalent=False)
    a, b = (_expand(t, pack_axis, unit) for t in (x, y))
    if a.dims != b.dims:
        return dict(result, domain_mismatch=[a.dims, b.dims])

    diff = a.address != b.address
    result["same_addresses"] = not diff.any()
    if diff.any():
        i = diff.argmax()
        result["address_mismatch"] = dict(left=_point(a, i), right=_point(b, i))

    tv, other = a.tv, b.tv
    if tv is None and other is None:
        return dict(result, equivalent=result["same_addresses"])
    if tv is None or other is None or tv.shape != other.shape:
        return dict(
            result, tv_domain_mismatch=[None if t is None else list(t.shape) for t in (tv, other)]
        )
    diff = tv != other
    result["same_slots"] = not diff.any()
    result["same_owners"] = np.array_equal(np.sort(tv), np.sort(other))
    if diff.any():
        t, v = divmod(int(diff.argmax()), tv.shape[1])
        result["slot_mismatch"] = dict(
            thread=t, slot=v, left=_point(a, tv[t, v]), right=_point(b, other[t, v])
        )
    return dict(result, equivalent=result["same_addresses"] and result["same_slots"])


def run(args) -> dict:
    left = json.loads(args.left.read_text())
    if args.right is None:
        return analyze(left, dump=args.dump)
    return compare(
        left, json.loads(args.right.read_text()), pack_axis=args.pack_axis, dump=args.dump
    )


def register(subparsers):
    parser = subparsers.add_parser("layout", help="debug or compare static CuTe layout JSON")
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path, nargs="?")
    parser.add_argument("--pack-axis", type=int, help="mode to split (default: infer from extents)")
    parser.add_argument("--dump", action="store_true", help="include address and TV tables")
    parser.set_defaults(run=run, failed=lambda r: not r.get("equivalent", True))
