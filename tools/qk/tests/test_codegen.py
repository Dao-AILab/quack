"""CPU-only regressions for byte identity, pairing and capture."""

import json
import struct
import sys

import pytest

from tools.qk.__main__ import main
from tools.qk.capture import capture
from tools.qk.codegen import compare
from tools.qk.snapshot import digest, snapshot


def _cubin(code, symbol="func", registers=64, literal=b"\0"):
    # Minimal 64-bit CUDA ELF with one entry and EIATTR_REGCOUNT.
    info = struct.pack("<BBHII", 4, 0x2F, 8, 3, registers)
    names = f"\0.shstrtab\0.nv.info\0.text.{symbol}\0.nv.constant2.{symbol}\0".encode()
    table = 64 + len(names + info + literal + code)
    header = struct.pack(
        "<16sHHIQQQIHHHHHH", b"\x7fELF\x02\x01\x01", 2, 190, 1, 0, 0, table, 0, 64, 0, 0, 64, 5, 1
    )

    def section(name, kind, offset, size, index=0):
        return struct.pack(
            "<IIQQQQIIQQ", names.index(name), kind, 0, 0, offset, size, 0, index, 1, 0
        )

    return (
        header
        + names
        + info
        + literal
        + code
        + bytes(64)
        + section(b".shstrtab", 3, 64, len(names))
        + section(b".nv.info", 1, 64 + len(names), len(info))
        + section(b".text.", 1, table - len(code), len(code), 3)
        + section(b".nv.constant2.", 1, 64 + len(names + info), len(literal))
    )


def test_text_and_resources_are_independent(tmp_path):
    file = tmp_path / "x.sm_100a.cubin"
    file.write_bytes(_cubin(bytes(16)))
    (tmp_path / "x.sass").write_text("/*0000*/ MOV R2, R3 ;")
    a = snapshot(tmp_path)
    section = a["cases"]["x"]["sections"]["func"]
    assert section["resources"] == {"text_bytes": 16, "registers": 64, "non_nop": 1, "local_ops": 0}
    assert section["text_sha256"] == digest(bytes(16))
    file.write_bytes(_cubin(bytes(16), "renamed"))
    assert compare(a, snapshot(tmp_path))["changed"] == 0
    file.write_bytes(_cubin(bytes(16), literal=b"\x01"))
    assert compare(a, snapshot(tmp_path))["groups"] == {"constants": ["x"]}
    file.write_bytes(_cubin(bytes(15) + b"\x80", "renamed", 65))
    report = compare(a, snapshot(tmp_path), controls={"revert": a})
    assert report["changed"] == 1
    detail = report["cases"]["x"]["sections"]["renamed"]
    assert detail == {
        "text_equal": False,
        "sass": "same listing",
        "resource_changes": {"registers": [64, 65]},
        "restores_text": ["revert"],
    }


@pytest.mark.parametrize(
    "line,kind", [("@P0 MOV R2, R1 ;", "operands/predication"), ("STL [R3], R2 ;", "opcode counts")]
)
def test_listing_changes(tmp_path, line, kind):
    file = tmp_path / "x.sass"
    file.write_text("Function : f\n/*0000*/ MOV R2, R1 ;\n/*0010*/ EXIT ;")
    a = snapshot(file)
    file.write_text(f"Function : f\n/*0000*/ {line}\n/*0010*/ EXIT ;")
    detail = compare(a, snapshot(file))["cases"]["x"]["sections"]["f"]
    assert detail["sass"] == kind and "text_equal" not in detail
    assert detail["first_change"]["after"] == line.removesuffix(" ;")
    if kind == "opcode counts":
        assert detail["resource_changes"]["local_ops"] == [0, 1]
        assert detail["opcode_delta"] == {"MOV": -1, "STL": 1}
    file.write_text("Function : f\n/*0000*/ EXIT ;\n/*0010*/ MOV R2, R1 ;")
    assert compare(a, snapshot(file))["cases"]["x"]["status"] == "opcode order"


def test_capture_and_diff(tmp_path):
    command = [
        sys.executable,
        "-c",
        """
import os, pathlib
assert os.getenv('QUACK_CACHE_ENABLED') == '0'
out = pathlib.Path(os.environ['CUTE_DSL_DUMP_DIR'])
(out / 'name.sm_90a.ptx').write_text('v1')
(out / 'name.sass').write_text('/*0000*/ EXIT ;')
""",
    ]
    a, b = tmp_path / "old", tmp_path / "new"
    assert main(["capture", "--case", "test", str(a), "--", *command]) == 0
    capture(b, command=[*command[:-1], command[-1].replace("v1", "v2")], case="test")
    assert compare(snapshot(a), snapshot(b))["groups"] == {"ptx": ["test"]}
    output = b / "reports/diff.json"
    assert main(["-o", str(output), "diff", str(a), str(b), "--fail-on-change"]) == 1
    assert json.loads(output.read_text())["changed"] == 1
    assert snapshot(a, case="renamed")["jobs"][0]["cases"] == ["renamed"]
    with pytest.raises(FileExistsError):
        capture(a, command=command)


def test_do_not_silently_drop_unmatched_cases(tmp_path):
    with pytest.raises(ValueError, match="no kernel"):
        snapshot(tmp_path)
    (tmp_path / "a.ptx").write_text("entry a")
    old = snapshot(tmp_path)
    (tmp_path / "b.ptx").write_text("entry b")
    new = snapshot(tmp_path)
    assert compare(old, new)["groups"] == {"unchanged": ["a"], "added": ["b"]}
    assert compare(new, old)["groups"]["removed"] == ["b"]
    with pytest.raises(ValueError, match="expected one"):
        snapshot(tmp_path, case="x")
    (tmp_path / "a.sm_90.ptx").write_text("entry a")
    with pytest.raises(ValueError, match="ambiguous"):
        snapshot(tmp_path)


def test_layout_diff_even_with_identical_code(tmp_path):
    (tmp_path / "x.sass").write_text("/*0000*/ MOV R2, R3 ;")
    a, b = snapshot(tmp_path), snapshot(tmp_path)
    layout = dict(shape=[4, 2], strides=[1, 4], bits=16, tv=[[4, 2], [1, 4]])
    a["cases"]["x"]["layouts"] = {"store:0": layout}
    b["cases"]["x"]["layouts"] = {"store:0": dict(layout, strides=[2, 1])}
    result = compare(a, b)["cases"]["x"]
    assert result["status"] == "layout"
    change = result["layouts"]["store:0"]
    assert change["same_slots"] and not change["same_addresses"]
    assert change["address_mismatch"]["right"] == {"coord": [1, 0], "address_bit": 32}


def test_resharded_cases_and_self_references(tmp_path):
    a, b = tmp_path / "old", tmp_path / "new"
    for i, folder in enumerate((a, b)):
        worker = folder / str(i)
        worker.mkdir(parents=True)
        (worker / "test.live").write_text(
            f"Function : gemm{i}\n/*0000*/ RET.REL.NODEC R2 `(gemm{i}) ; // | 28 |"
        )
    args = ["diff", str(a), str(b), "--fail-on-change"]
    assert main(args) == 1
    assert main([*args, "--by-name"]) == 0
    (a / "test.ptx").write_text("entry other")
    assert main([*args, "--by-name"]) == 2


def test_sass_diff_tracks_branch_destination_not_label_spelling(tmp_path):
    file = tmp_path / "branch.sass"

    def listing(label, target):
        lines = [f"/*0000*/ BRA `({label}) ;", "/*0010*/ STS [R1], R2 ;", "/*0020*/ EXIT ;"]
        lines.insert(target, label + ":")
        file.write_text("\n".join(lines))
        return snapshot(file)

    original = listing(".L_x_1", 1)
    assert compare(original, listing(".L_x_1", 2))["changed"] == 1
    assert compare(original, listing(".L_x_9", 1))["changed"] == 0


def test_cli_findings_keep_json(tmp_path, capsys):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    for path, stride in ((a, 1), (b, 2)):
        path.write_text(json.dumps(dict(shape=2, strides=stride, bits=32)))
    assert main(["layout", str(a), str(b)]) == 1
    mismatch = json.loads(capsys.readouterr().out)["address_mismatch"]
    assert mismatch["left"]["address_bit"] == 32 and mismatch["right"]["address_bit"] == 64
