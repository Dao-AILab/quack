import argparse
import json

import numpy as np
import pytest

from tools.qk import numerics as n


def cli(*args):
    parser = argparse.ArgumentParser()
    n.register(parser.add_subparsers())
    ns = parser.parse_args(list(map(str, args)))
    return json.loads(json.dumps(ns.run(ns), allow_nan=False))


def grouped_sum(a, width):
    # Round once per group, not per term. Not an MMA emulator.
    out = np.zeros(len(a), np.float32)
    for k in range(0, a.shape[1], width):
        out += a[:, k : k + width].sum(axis=1, dtype=np.float64)
    return out


def test_cancellation_cli(tmp_path):
    path = tmp_path / "rows.npy"
    cli("numerics", "probe", "cancellation", path)
    rows = np.load(path)
    np.testing.assert_array_equal(rows.sum(axis=1, dtype=np.float64), [1, 1, 36 - 6 * 2**-34])
    np.testing.assert_array_equal(grouped_sum(rows, 64), [1, 0, 36])
    np.testing.assert_array_equal(grouped_sum(rows, 96), [0, 1, 36])
    np.save(tmp_path / "actual.npy", grouped_sum(rows, 96))
    np.save(tmp_path / "expected.npy", rows.sum(axis=1, dtype=np.float64))
    report = cli(
        "numerics", "compare", tmp_path / "actual.npy", tmp_path / "expected.npy", "--atol", 1e-8
    )
    assert report["mismatches"] == 1
    assert report["first"] == {"index": [0], "actual": 0, "expected": 1}
    assert "max_ulp" not in report


def test_edge_probes_ragged_tail():
    rows = n.probe("edges", 9, block=4)
    np.testing.assert_array_equal(n.probe("onehot", 9) @ np.arange(9), np.arange(9))
    np.testing.assert_array_equal(np.flatnonzero(rows[0]), [0, 4, 8])
    np.testing.assert_array_equal(np.flatnonzero(rows[1]), [3, 7, 8])
    np.testing.assert_array_equal(rows[1, [3, 7, 8]], -np.finfo(np.float32).max)
    np.testing.assert_array_equal(np.signbit(rows[2]), np.arange(9) % 2 == 0)
    np.testing.assert_array_equal(rows[3].view(np.uint32), 1)
    assert rows[4, -1] == -np.inf
    np.testing.assert_array_equal(np.flatnonzero(np.isnan(rows[5])), [0, 4, 8])
    assert np.isnan(rows[6]).all()


def test_localization_and_tolerance():
    ref = np.ones((5, 6), np.float32)
    a = ref.copy()
    a[0, 0] = 1.125
    a[0, 1] = 2
    a[4, 3:6] = [3, 5, 4]
    report = n.compare(a, ref, rtol=0.125, tile=(2, 3))
    assert report["mismatches"] == 4
    assert report["bounds"] == [[0, 1], [4, 5]]
    assert report["hot_tiles"] == [dict(tile=[2, 1], mismatches=3), dict(tile=[0, 0], mismatches=1)]
    assert report["worst_abs"] == dict(index=[4, 4], actual=5, expected=1)
    assert report["max_abs"] == report["max_rel"] == 4
    with pytest.raises(ValueError, match="shape"):
        n.compare(a, ref[0])


def test_coordinate_permutation_and_padding():
    padded = n.probe("poison", width=257, block=32)
    assert np.isnan(padded[:, 257:]).all() and padded.shape[1] == 288
    coords = n.probe("coordinates", width=257)
    np.testing.assert_array_equal(padded[:, :257], coords)
    np.testing.assert_array_equal(coords[0] + coords[1] * 128, np.arange(257))
    moved = coords[:, ::-1]
    assert n.compare(moved, coords)["same_mismatched_values_unordered"]
    assert not n.compare(moved + 1, coords)["same_mismatched_values_unordered"]


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_ulp_both_signs_and_zero(dtype):
    tiny = np.finfo(dtype).smallest_subnormal
    a = np.array([-1, 1, tiny], dtype)
    b = np.nextafter(a, dtype(-np.inf))
    assert n.compare(a, b)["max_ulp"] == 1
    assert n.compare(-tiny, tiny)["max_ulp"] == 2
    assert n.compare(dtype(0), dtype(-0.0), bitwise=True)["max_ulp"] == 0


def test_nonfinite_and_byte_identity():
    a = np.array([-0.0, np.inf, np.nan, np.nan], np.float32)
    b = np.array([0.0, -np.inf, np.nan, 0.0], np.float32)
    b.view(np.uint32)[2] += 1
    report = n.compare(a, b, bitwise=True)
    assert report["first"]["actual_bits"] == "0x80000000"
    assert report["mismatches"] == 4 and report["nonfinite_mismatches"] == 3
    assert n.compare(a, b, equal_nan=True)["mismatches"] == 2
    assert n.compare(a, b)["mismatches"] == 3
    assert n.compare(a, a, bitwise=True)["mismatches"] == 0
    json.dumps([report, n.compare(a[1:], b[1:]), n.compare(1.0, 0.0)], allow_nan=False)
    assert n.compare(np.uint64(2**63 + 1), np.uint64(2**63))["max_abs"] == 1


def test_torch_bfloat16():
    torch = pytest.importorskip("torch")
    a = torch.tensor([1 + 2**-7, -0.0], dtype=torch.bfloat16, requires_grad=True)
    b = torch.tensor([1, 0], dtype=torch.bfloat16)
    np.testing.assert_array_equal(n.as_numpy(a, raw=True), [0x3F81, 0x8000])
    assert n.compare(a, b)["max_ulp"] == 1
    assert n.compare(a, b, bitwise=True)["mismatches"] == 2
    with pytest.raises(ValueError, match="restore the dtype"):
        n.minimize({"a": a}, {}, lambda *_: True)


def test_packed_fp4_storage():
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "float4_e2m1fn_x2"):
        pytest.skip("torch lacks packed FP4")
    a = torch.tensor([1, 0x57], dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    b = torch.tensor([1, 0x17], dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    report = n.compare(a, b, bitwise=True)
    assert report["mismatches"] == 1 and report["first"]["actual_bits"] == "0x57"
    assert "max_abs" not in report


def test_reducer_shares_budget(tmp_path):
    inputs = {"a": np.ones(512), "b": np.ones(2)}
    result, _, calls = n.minimize(inputs, {}, lambda x, _: x["a"].all(), max_calls=3)
    assert calls == 3 and not result["b"].any() and result["a"].all()


def cancellation_fails(inputs, cfg):
    a, b = inputs["a"], inputs["b"]
    assert a.shape[1] == len(b)
    terms = a * b
    return grouped_sum(terms, cfg["width"])[0] == 0 and terms[0].sum(dtype=np.float64) == 1


def test_linked_dimensions_minimize_replay(tmp_path):
    src, dst = tmp_path / "in.npz", tmp_path / "repro.npz"
    a = n.probe("cancellation")
    a[0, 7:9] = [8, -8]
    np.savez(src, a=a, b=np.ones(192, np.float32))
    result = cli(
        "numerics",
        "minimize",
        src,
        f"{__name__}:cancellation_fails",
        dst,
        "--axes",
        '{"a":"mk","b":"k"}',
        "--config",
        '{"width":96,"split":8}',
        "--defaults",
        '{"width":64,"split":1}',
    )
    assert result["config"] == {"width": 96, "split": 1}
    assert result["shapes"] == {"a": [1, 97], "b": [97]}
    assert result["active_words"] == {"a": 3, "b": 3}
    assert cli(*result["replay"])["reproduced"]
    with np.load(dst, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["a"], n.probe("cancellation", 97)[:1])
        np.testing.assert_array_equal(data["b"], (data["a"][0] != 0).astype(np.float32))


def test_predicate_guards_and_call_budget():
    a = np.array([-0.0, 3.0])

    def fails(inputs, cfg):
        sign = np.signbit(inputs["a"][0])
        inputs["a"].fill(42)  # Simulate a kernel using an in-place output.
        return sign

    reduced, _, calls = n.minimize({"a": a}, {}, fails, max_calls=2)
    assert calls == 2
    np.testing.assert_array_equal(reduced["a"], a)
    reduced, _, _ = n.minimize({"a": a}, {}, fails)
    np.testing.assert_array_equal(n.as_numpy(reduced["a"], raw=True), [2**63, 0])
    with pytest.raises(ValueError, match="failing initial"):
        n.minimize({"a": abs(a)}, {}, fails)
    with pytest.raises(ValueError, match="inconsistent"):
        n.minimize({"a": a, "b": a[:1]}, {}, fails, axes={"a": "k", "b": "k"})
    with pytest.raises(ValueError, match="boolean"):
        n.minimize({"a": a}, {}, lambda inputs, cfg: n.compare(inputs["a"], a))
