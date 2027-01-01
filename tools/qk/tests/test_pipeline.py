import argparse
import json
from pathlib import Path

import pytest

from tools.qk import pipeline


EXAMPLE = Path(__file__).parents[1] / "examples" / "pipeline.json"


def cli(*argv):
    parser = argparse.ArgumentParser()
    pipeline.register(parser.add_subparsers())
    args = parser.parse_args(["pipeline", *map(str, argv)])
    return args.run(args)


def test_pipeline_two_tiles():
    result = cli(EXAMPLE)
    assert result["issues"] == []
    assert result["makespan_ns"] == 390
    assert result["critical_path"] == ["load0", "mma0", "epi0", "mma1", "epi1"]
    # MMA is available at 150; both full and empty phases must be ready.
    assert result["timeline"]["mma1"] == {
        "lane": "MMA",
        "start_ns": 240,
        "end_ns": 300,
        "wait_ns": 90,
        "barrier_ready_ns": {"ab_full1": 230, "acc_empty0": 240},
    }
    assert result["lifetimes"]["AB1"] == {
        "space": "smem",
        "range": [0, 32768],
        "issue_ns": 150,
        "land_ns": 230,
        "release_ns": 300,
        "hold_ns": 70,
    }


@pytest.mark.parametrize("load_ns,overlap_ns", [(80, 10), (90, 0), (120, 0)])
def test_tmem_reuse_requires_happens_before_even_with_a_gap(load_ns, overlap_ns):
    model = json.loads(EXAMPLE.read_bytes())
    model["ops"][4]["wait"].remove("acc_empty0")
    model["buffers"][3]["offset"] = 48
    result = pipeline.analyze(model, {"load1": load_ns})
    assert result["issues"] == [
        {
            "kind": "unsafe_reuse",
            "space": "tmem",
            "range": [48, 64],
            "missing_before_write": {"D0": ["epi1", "mma1"], "D1": ["epi0"]},
            "overlap_ns": overlap_ns,
        }
    ]
    model["buffers"][3]["offset"] = 64
    assert not pipeline.analyze(model)["issues"]  # adjacent columns


def test_smem_all_readers_must_release():
    model = json.loads(EXAMPLE.read_bytes())
    model["ops"].append({"id": "peer", "lane": "peer", "ns": 65, "after": ["load0"]})
    model["buffers"][0]["reads"].append("peer")
    (issue,) = pipeline.analyze(model)["issues"]
    assert issue["missing_before_write"]["AB1"] == ["peer"]
    assert issue["overlap_ns"] == 15
    # Forward reference across lanes; waiting on a phase must include its last arrival.
    model["barriers"]["ab_empty0"].append("peer")
    result = pipeline.analyze(model)
    assert result["issues"] == []
    assert result["timeline"]["load1"]["wait_ns"] == 65
    assert result["makespan_ns"] == 395


def test_transitive_release_with_handoff_latency():
    model = json.loads(EXAMPLE.read_bytes())
    model["buffers"].reverse()  # storage declarations are not a schedule
    model["ops"].append({"id": "handoff", "lane": "proxy", "after": ["epi0"], "ns": 20})
    model["barriers"]["acc_empty0"] = ["handoff"]
    result = pipeline.analyze(model)
    assert result["issues"] == []
    assert result["timeline"]["mma1"]["start_ns"] == 260
    assert result["makespan_ns"] == 410


def test_pack_minimizes_only_ordered_reuse():
    pytest.importorskip("ortools.sat.python.cp_model")
    solution = cli(EXAMPLE, "--pack")["packing"]
    assert solution["smem"]["span"] == 32768
    assert solution["tmem"]["span"] == 64
    model = json.loads(EXAMPLE.read_bytes())
    model["ops"][4]["wait"].remove("acc_empty0")
    model["ops"][3]["ns"] = 200  # timing alone would allow reuse
    result = pipeline.pack(model, tmem_alignment=128)["tmem"]
    assert result["optimal"] and result["span"] == 192
    assert sorted(result["offsets"].values()) == [0, 128]
    for b in model["buffers"]:
        if b["space"] == "tmem":
            b["offset"] = result["offsets"][b["id"]]
    assert not pipeline.analyze(model)["issues"]
    del model["ops"][1]["wait"]
    with pytest.raises(ValueError, match="missing publications"):
        pipeline.pack(model)


def test_missing_publish_is_not_silently_scheduled():
    model = json.loads(EXAMPLE.read_bytes())
    del model["ops"][1]["wait"]
    assert pipeline.analyze(model)["issues"] == [
        {
            "kind": "missing_publish",
            "buffer": "AB0",
            "write": "load0",
            "read": "mma0",
            "gap_ns": -100,
        }
    ]


def test_what_if_perfetto_units_and_wait_track(tmp_path):
    trace = tmp_path / "timeline.json"
    result = cli(EXAMPLE, "--duration", "load1=120", "--trace", trace)
    assert (result["baseline_ns"], result["makespan_ns"]) == (390, 420)
    assert result["critical_path"] == ["load0", "mma0", "load1", "mma1", "epi1"]
    events = json.loads(trace.read_bytes())["traceEvents"]
    tracks = {e["tid"]: e["args"]["name"] for e in events if e["ph"] == "M"}
    spans = {(tracks[e["tid"]], e["name"]): (e["ts"], e["dur"]) for e in events if e["ph"] == "X"}
    assert spans["lane: MMA", "wait: mma1"] == (0.15, 0.12)
    assert spans["lane: MMA", "mma1"] == (0.27, 0.06)
    assert spans["tmem [0,64): D1", "hold"] == (0.33, 0.09)


def test_iket_graph_calibration_before_what_if(tmp_path):
    model = json.loads(EXAMPLE.read_bytes())
    model["ops"][2]["iket"] = "epi_math"
    del model["ops"][2]["ns"]
    source, trace = tmp_path / "model.json", tmp_path / "example.trace.json"
    source.write_text(json.dumps(model))
    ranges = [{"rangeNameIdx": 0, "startTs": 7, "endTs": t} for t in (117, 207, 107, 607)]
    ranges.append({"rangeNameIdx": 1, "startTs": 0, "endTs": 1})
    doc = {
        "stringTable": ["epi_math", "other"],
        "graphLaunches": {"graph_exec_1:0": [{"ranges": ranges}]},
    }
    trace.write_text(json.dumps(doc))
    result = cli(source, "--iket", trace, "--duration", "epi0=80", "--duration", "epi1=50")
    assert result["iket_ns"] == {"epi0": 110}
    assert (result["baseline_ns"], result["makespan_ns"]) == (410, 340)
    ranges[0]["endTs"] = 0
    trace.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="invalid IKET duration"):
        cli(source, "--iket", trace)
    doc["stringTable"][0] = "unknown"
    trace.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="no IKET samples for 'epi_math'"):
        cli(source, "--iket", trace)


def test_iket_eager_resolution():
    ranges = [{"rangeNameIdx": 0, "startTs": 7, "endTs": t} for t in (7, 39, 71)]
    doc = {"stringTable": ["loop"], "launches": [{"ranges": ranges}], "graphLaunches": {}}
    ops = [{"id": "x", "iket": "loop"}]
    assert pipeline._iket_durations(doc, ops) == {"x": 32}
    ranges.pop()
    with pytest.raises(ValueError, match="timer resolution"):
        pipeline._iket_durations(doc, ops)


@pytest.mark.parametrize(
    "patch,match",
    [
        ({"wait": ["ab_empty0"]}, "cycle"),
        ({"wait": ["typo"]}, "load0.wait"),
        ({"after": ["typo"]}, "load0.after"),
        ({"id": "mma0"}, "duplicate"),
        ({"ns": False}, "positive integer"),
        ({"waits": []}, "fields"),
    ],
)
def test_invalid_pipeline(patch, match):
    model = json.loads(EXAMPLE.read_bytes())
    model["ops"][0].update(patch)
    with pytest.raises(ValueError, match=match):
        pipeline.analyze(model)
