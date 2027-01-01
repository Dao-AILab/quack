import argparse
import json
import sys
from types import SimpleNamespace

import pytest

from tools.qk.layout import analyze, compare, from_cute, register


def test_nested_modes_and_address_witness():
    # Submode 0 bits are stored on opposite sides of mode 1.
    left = dict(shape=[[2, 2], 3], strides=[[1, 6], 2], bits=4)
    right = dict(shape=[4, 3], strides=[1, 4], bits=4)
    result = compare(left, right, dump=True)
    assert result["left"]["address_bits"] == [0, 4, 24, 28, 8, 12, 32, 36, 16, 20, 40, 44]
    assert not result["equivalent"]
    assert result["address_mismatch"] == {
        "left": {"coord": [2, 0], "address_bit": 24},
        "right": {"coord": [2, 0], "address_bit": 8},
    }
    assert compare(dict(left, strides=[[1, 2], 4]), right)["equivalent"]


def test_cute_composed_and_pointer_units():
    outer = SimpleNamespace(shape=(4, 2), stride=(1, 4))
    inner = SimpleNamespace(num_bits=1, num_base=0, num_shift=1)
    composed = SimpleNamespace(outer=outer, inner=inner, offset=2)
    spec = from_cute(composed, bits=16)
    ptr = SimpleNamespace(num_bits=1, num_base=1, num_shift=1)
    pointer = from_cute(outer, bits=16, sw=ptr)
    tensor = SimpleNamespace(
        layout=outer,
        element_type=SimpleNamespace(width=16),
        iterator=SimpleNamespace(type=SimpleNamespace(swizzle_type=ptr)),
    )
    assert from_cute(tensor) == pointer
    result = compare(spec, dict(pointer, offset=2), dump=True)
    assert result["left"]["address_bits"] == [48, 32, 64, 80, 112, 96, 128, 144]
    assert result["equivalent"]
    # Negative shift: XOR bit 0 into bit 1, not vice versa.
    reverse = dict(spec, sw=[1, 0, -1], offset=0)
    assert analyze(reverse, dump=True)["address_bits"] == [0, 48, 32, 16, 64, 112, 96, 80]


def test_recast_in_second_mode_and_stages():
    wide = dict(shape=[3, 2, 2], strides=[2, 1, 6], bits=32, sw=[1, 2, 1], tv=[[3, 4], [1, 3]])
    native = dict(shape=[3, 4, 2], strides=[4, 1, 12], bits=16, sw=[1, 2, 1], tv=[[3, 8], [1, 3]])
    assert compare(wide, native, pack_axis=0)["domain_mismatch"] == [[6, 2, 2], [3, 4, 2]]
    assert compare(wide, native)["equivalent"]
    assert compare(native, wide, pack_axis=1)["equivalent"]
    mismatch = compare(wide, dict(native, strides=[4, 1, 13]), pack_axis=1)
    assert mismatch["same_slots"] and not mismatch["equivalent"]
    assert mismatch["address_mismatch"]["left"] == {"coord": [0, 0, 1], "address_bit": 224}
    assert mismatch["address_mismatch"]["right"]["address_bit"] == 240


def test_thread_and_slot_changes():
    base = dict(shape=8, strides=1, bits=8, tv=[[2, 4], [4, 1]])
    reordered = compare(base, dict(base, tv=[[2, [2, 2]], [4, [2, 1]]]))
    assert not reordered["equivalent"] and reordered["same_owners"]
    assert reordered["slot_mismatch"] == {
        "thread": 0,
        "slot": 1,
        "left": {"coord": [1], "address_bit": 8},
        "right": {"coord": [2], "address_bit": 16},
    }
    moved = compare(base, dict(base, tv=[[2, 4], [1, 2]]))
    assert moved["same_addresses"] and not moved["same_slots"] and not moved["same_owners"]
    assert compare(base, dict(base, tv=[[4, 2], [2, 1]]))["tv_domain_mismatch"] == [[2, 4], [4, 2]]
    assert compare(base, dict(shape=8, strides=1, bits=8))["tv_domain_mismatch"] == [[2, 4], None]


def test_capture_tiled_copy(monkeypatch):
    # Stand in for trace-time properties; the real DSL is not an offline dependency.
    def layout(shape, stride=1):
        return SimpleNamespace(shape=shape, stride=stride)

    def complement(tile, size):
        assert size == 4 and tile.shape == 2
        return layout(2, 3 - tile.stride)

    cute = SimpleNamespace(
        make_layout=layout, complement=complement, size=lambda x, mode: x.shape[mode[0]]
    )
    monkeypatch.setitem(sys.modules, "cutlass", SimpleNamespace(cute=cute))
    monkeypatch.setitem(sys.modules, "cutlass.cute", cute)
    copy = SimpleNamespace(
        tiler_mn=(layout(2, 2), 2),
        layout_src_tv_tiled=layout((2, 2), (1, 2)),
        layout_dst_tv_tiled=layout((2, 2), (2, 1)),
    )
    tensor = layout((4, 4, 2), (1, 4, 16))
    src, dst = [from_cute(tensor, bits=16, copy=copy, side=s) for s in ("src", "dst")]
    report = compare(json.loads(json.dumps(src)), dst, dump=True)
    assert report["left"]["thread_slots"] == [
        [
            t + m + 4 * (n + v) + 16 * stage
            for stage in range(2)
            for n in (0, 2)
            for m in (0, 1)
            for v in (0, 1)
        ]
        for t in (0, 2)
    ]
    assert not report["same_owners"]
    assert report["right"]["thread_slots"][1][:4] == [4, 6, 5, 7]
    copy.op = type("StMatrix8x8x16bOp", (), {})()
    matrix = from_cute(tensor, bits=16, copy=copy, side="src")
    assert analyze(matrix)["access"] is None
    assert compare(matrix, src)["same_slots"]


def test_physical_and_logical_coverage():
    spec = dict(shape=[2, 2], strides=[0, 3], bits=8, tv=[[2, 2], [0, 2]])
    report = analyze(spec)
    assert report["physical"] == dict(
        holes=2, duplicates=2, first_hole=8, first_duplicate=0, duplicate_at=[[0], [1]]
    )
    assert report["logical"] == dict(
        holes=2, duplicates=2, first_hole=1, first_duplicate=0, duplicate_at=[[0, 0], [1, 0]]
    )
    # A missing suffix isn't visible in the min..max of observed TV ordinals.
    assert analyze(dict(spec, tv=[[1, 2], [0, 1]]))["logical"]["first_hole"] == 2


def test_bank_conflicts_broadcast_and_sectors():
    spec = dict(shape=32, strides=32, bits=32, tv=[[32, 1], [1, 0]])
    access = analyze(spec)["access"]
    assert access["wavefronts"] == access["max_bank_conflict"] == access["sectors_32B"] == 32
    assert access["sector_utilization"] == 1 / 8
    assert access["worst_conflict"]["words"] == list(range(0, 1024, 32))
    broadcast = analyze(dict(spec, strides=0))["access"]
    assert broadcast["wavefronts"] == broadcast["sectors_32B"] == 1
    assert broadcast["sector_utilization"] == 1 / 8
    swizzled = analyze(dict(spec, sw=[3, 4, 3]))["access"]
    assert swizzled["wavefronts"] == 4
    assert swizzled["worst_conflict"]["words"] == [0, 256, 512, 768]


def test_vector_alignment_and_partial_warps():
    spec = dict(shape=132, strides=1, bits=32, tv=[[33, 4], [4, 1]])
    access = analyze(spec)["access"]
    assert access["vector_bits"] == 128 and access["warp_instructions"] == 2
    assert access["phases"] == access["wavefronts"] == 5
    assert access["sectors_32B"] == 17
    assert access["sector_utilization"] == pytest.approx(132 / 136)
    assert analyze(dict(spec, offset=2))["access"]["vector_bits"] == 64
    misaligned = analyze(dict(spec, offset=1))["access"]
    assert misaligned["vector_bits"] == 32 and misaligned["vector_limit"]["reason"] == "alignment"
    strided = analyze(dict(spec, tv=[[33, 4], [1, 33]]))["access"]
    assert strided["vector_bits"] == 32
    assert strided["vector_limit"] == dict(
        reason="stride", vector_bits=64, thread=0, slot=0, address_bits=[0, 1056]
    )


@pytest.mark.parametrize(
    "bad",
    [
        dict(shape=[2, 2]),
        dict(shape=0),
        dict(bits=3),
        dict(strides=-1),
        dict(shape=2**21),
        dict(sw=[2, 1, 1]),
        dict(sw=[1, 0, 1]),
        dict(tv=[[3, 2], [2, 1]]),
        dict(tv=[[2, 2], [2, 1]], tiles=[[2, 1]], reps=[[1, 0]]),
        dict(tv=[[1, 2], [0, 1]], tiles=[[2, 1]], reps=[[2, 3]]),
        dict(swizzle=[1, 2, 1]),
    ],
)
def test_reject_invalid_or_out_of_bounds(bad):
    with pytest.raises(ValueError):
        analyze(dict(shape=4, strides=1, bits=32) | bad)


def test_cli_json(tmp_path):
    parser = argparse.ArgumentParser()
    register(parser.add_subparsers())
    path = tmp_path / "layout.json"
    path.write_text('{"shape": 4, "strides": 1, "bits": 4}')
    args = parser.parse_args(["layout", str(path), "--dump"])
    assert args.run(args)["address_bits"] == [0, 4, 8, 12]
    args = parser.parse_args(["layout", str(path), str(path)])
    assert json.loads(json.dumps(args.run(args)))["equivalent"]
