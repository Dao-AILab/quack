"""CPU-only checks on cuobjdump and nvdisasm syntax, graph edges and decoded values."""

import argparse
import json

import pytest

from tools.qk.sass import analyze, instructions, listing, register


def _function(text):
    (fn,) = analyze(text)["functions"]
    return fn


def test_instructions_and_cli(tmp_path):
    text = """
    Function : first
    /*0000*/   @!P0   MOV R8, 0x7 ;  /* 0x0000000000087919 */
                                      /* 0x000e2e0000002100 */
    /*0010*/ EXIT ;
    .section .debug_frame,"",@progbits
    /*0000*/ .byte 0x42
    .section .text.second,"ax",@progbits
    .text.second:
    /*0000*/ STS [R8+0x40], RZ ;  // | 1 | 0 |
    """
    assert instructions(text) == ["@!P0 MOV R8, 0x7", "EXIT", "STS [R8+0x40], RZ"]
    assert [f["instruction_count"] for f in analyze(text)["functions"]] == [2, 1]
    file = tmp_path / "dump.sass"
    file.write_text(text)
    parser = argparse.ArgumentParser()
    register(parser.add_subparsers())
    args = parser.parse_args(["sass", str(file), "--function", "sec"])
    (fn,) = json.loads(json.dumps(args.run(args)))["functions"]
    assert fn["name"] == "second"
    assert fn["instructions"][0]["memory"][0]["value"] is None
    with pytest.raises(ValueError, match="no SASS instructions"):
        analyze(text, "missing")


def test_smem_wait_commit_and_predicates():
    rows = _function("""
    /*0000*/ MOV R2, 0x3 ;
    /*0010*/ R2UR UR4, R2 ;
    /*0020*/ ULEA UR5, UR4, 0x400, 0x3 ;
    /*0030*/ UIADD3 UR6, UP2, UPT, UR5, -0x8, URZ ;
    /*0040*/ UISETP.GT.U32.AND UP0, UPT, UR5, UR6, UPT ;
    /*0050*/ USEL UR8, URZ, UR6, !UP0 ;
    /*0060*/ SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [R2.X4+UR8+0x10], RZ ;
    /*0070*/ @!P0 UTCBAR.2CTA [UR5-0x8], URZ ;
    /*0080*/ DEPBAR.LE SB2, 0x36 ;
    """)["instructions"]
    assert rows[3]["values"]["UR6"] == hex(0x400 + 3 * 8 - 8)
    assert rows[3]["writes"] == ["UP2", "UR6"]
    assert rows[4]["values"]["UP0"] == "0x1"
    assert rows[5]["values"]["UR8"] == "0x410"
    assert rows[6]["wait"] == "SYNCS.PHASECHK.TRANS64.TRYWAIT"
    assert rows[6]["memory"][0]["value"] == 3 * 4 + 0x410 + 16
    assert rows[7]["commit"] == "UTCBAR.2CTA"
    assert rows[7]["memory"][0]["value"] == 0x410
    assert rows[7]["raw"] == {"P0": [0x60], "UR5": [0x20]}
    assert rows[8]["wait"] == "DEPBAR.LE"


def test_loop_carried_raw_and_liveness():
    fn = _function("""
    .text.loop:
    /*0000*/ MOV R2, 0x4 ;
    .L_x_1:
    /*0010*/ LDS.128 R4, [R2] ;
    /*0020*/ IADD3 R2, R2, 0x10, RZ ;
    /*0030*/ STS.128 [UR8], R4 ;
    /*0040*/ BRA.U !UP1, `(.L_x_1) ;
    /*0050*/ BRA 0x50 ;
    """)
    assert fn["loops"] == [
        dict(start=16, end=80, bytes=64, ops={"LDS": 1, "IADD3": 1, "STS": 1, "BRA": 1})
    ]
    rows = fn["instructions"]
    assert rows[1]["raw"] == {"R2": [0, 0x20]}
    assert rows[1]["memory"][0]["value"] is None
    assert rows[2]["live_in"] == fn["peak_live"] == {"R": 5, "UR": 1, "UP": 1}
    assert rows[3]["raw"] == {"UR8": [], **{f"R{i}": [16] for i in range(4, 8)}}
    assert rows[4]["live_in"] == {"R": 1, "UR": 1, "UP": 1}


def test_unknown_weak_writes_and_control_flow():
    fn = _function("""
    /*0000*/ MOV R1, 0x4 ;
    /*0010*/ @P0 BRA 0x30 ;
    /*0020*/ MOV R1, 0x8 ;
    /*0030*/ LDS R2, [R1] ;
    /*0040*/ MOV R3, 0x10 ;
    /*0050*/ @P1 MOV R3, 0x20 ;
    /*0060*/ LDS R4, [R3] ;
    /*0070*/ MYSTERY.FOO R1, R3 ;
    /*0080*/ LDS R5, [R1] ;
    /*0090*/ BRA 0xb0 ;
    /*00a0*/ MOV R5, 0x1234 ;
    /*00b0*/ STS [R5], RZ ;
    """)
    rows = fn["instructions"]
    assert fn["unknown_ops"] == ["MYSTERY.FOO"]
    assert rows[3]["raw"]["R1"] == [0, 0x20]
    assert rows[6]["raw"]["R3"] == [0x40, 0x50]
    assert rows[8]["raw"]["R1"] == [0, 0x20, 0x70]
    assert rows[11]["raw"]["R5"] == [0x80]
    assert all(rows[i]["memory"][0]["value"] is None for i in (3, 6, 8, 11))


def test_annotated_brx_and_dynamic_descriptor():
    fn = _function("""
    /*0000*/ S2UR UR4, SR_CgaCtaId ;
    /*0010*/ ULEA UR5, UR4, 0x400, 0x18 ;
    /*0020*/ BRX R4 -0x30 (*"BRANCH_TARGETS .L_x_1,.L_x_2"*);
    .L_x_1:
    /*0030*/ EXIT ;
    .L_x_2:
    /*0040*/ USHF.R.U32.HI UR8, URZ, 0x4, UR5 ;
    /*0050*/ ULOP3.LUT UR8, UR8, 0x3fc0, URZ, 0xc0, !UPT ;
    /*0060*/ USEL UR10, 0x8a02480, 0x8a00480, UP0 ;
    /*0070*/ ULOP3.LUT UR11, UR12, 0x60000000, URZ, 0xc0, !UPT ;
    /*0080*/ ULOP3.LUT UR13, UR10, UR11, URZ, 0xfc, !UPT ;
    /*0090*/ UTCOMMA gdesc[UR8], gdesc[UR14], tmem[URZ+0x80], tmem[URZ], idesc[UR13], tmem[URZ], !UPT ;
    """)
    mma = fn["instructions"][-1]
    assert fn["unresolved_control"] == []
    assert mma["reads"] == ["UR13", "UR14", "UR15", "UR8", "UR9"]
    assert mma["memory"][0]["smem_bytes"] == 0x400
    assert mma["memory"][1]["smem_bytes"] is None
    assert mma["memory"][2]["column"] == 128
    assert mma["mma"] == dict(
        idesc=None, m=128, n=128, a_major=0, b_major=0, ctas=1, accumulate="0x0"
    )


def test_known_mma_and_wide_dependencies():
    desc = (16 << 24) | (32 << 17) | (1 << 15)
    rows = _function(f"""
    /*0000*/ UMOV UR6, {desc:#x} ;
    /*0010*/ UTCHMMA.2CTA tmem[URZ], gdesc[UR4], tmem[UR2], tmem[URZ], idesc[UR6], UR8, UPT ;
    /*0020*/ LDTM.x32 R4, tmem[UR2] ;
    /*0030*/ STG.E.64 desc[UR8][R2.64+0x20], R34 ;
    """)["instructions"]
    assert rows[1]["mma"] == dict(
        idesc=desc, m=256, n=256, a_major=1, b_major=0, ctas=2, accumulate="0x1"
    )
    assert set(rows[2]["writes"]) == {f"R{i}" for i in range(4, 36)}
    assert rows[3]["raw"] == {"R2": [], "R3": [], "R34": [32], "R35": [32], "UR8": [], "UR9": []}


def test_listing_shows_pressure_and_converted_units():
    lines = list(
        listing(
            analyze("""
    /*0000*/ UMOV UR2, 0x41 ;
    /*0010*/ UTCCP.T.S.4x32dp128bit tmem[URZ+0x100], gdesc[UR2] ;
    /*0020*/ STS [URZ], R0 ;
    """)
        )
    )
    assert "tmem col 256, smem@0x410" in lines[3]
    assert "#" * 20 in lines[4]


def test_sm120_matrix_groups_kill_old_addresses():
    rows = _function("""
    /*0000*/ MOV R5, 0x7 ;
    /*0010*/ LDSM.16.MT88.4 R4, [R0] ;
    /*0020*/ STS [R5], RZ ;
    /*0030*/ LDSM.16.M88.2 R8, [R0] ;
    /*0040*/ QMMA.SF.16832.F32.E4M3.E4M3.E8 R12, R4, R8, RZ, R0, R3, URZ ;
    /*0050*/ STSM.16.M88.4 [R2], R12 ;
    /*0060*/ IMAD.WIDE.U32 R4, P0, R1, R2, R6 ;
    /*0070*/ LDSM.8.MT1616.2 R168, [R168] ;
    /*0080*/ MOV R17, R171 ;
    """)["instructions"]
    assert rows[2]["memory"][0]["value"] is None
    assert rows[2]["raw"]["R5"] == [0x10]
    assert rows[4]["raw"]["R7"] == [0x10] and rows[4]["raw"]["R9"] == [0x30]
    assert rows[5]["raw"] == {"R2": [], **{f"R{i}": [0x40] for i in range(12, 16)}}
    assert rows[6]["reads"] == ["R1", "R2", "R6", "R7"]
    assert rows[8]["raw"] == {"R171": [0x70]}


def test_divergent_branch_and_listing_warning():
    report = analyze("""
    /*0000*/ MOV R1, 0x1 ;
    /*0010*/ BRA.DIV UR2, 0x30 ;
    /*0020*/ MOV R1, 0x2 ;
    /*0030*/ STS [R1], RZ ;
    /*0040*/ CALL 0x100 ;
    """)
    store = report["functions"][0]["instructions"][3]
    assert store["raw"]["R1"] == [0, 0x20] and store["memory"][0]["value"] is None
    assert "1 unresolved" in list(listing(report))[1]


def test_implicit_outputs_and_address_reads():
    rows = _function("""
    /*0000*/ MOV R4, 0x400 ;
    /*0010*/ SYNCS.ARRIVE.TRANS64.A1T0 [R4], R2 ;
    /*0020*/ LDGSTS [R4], [R2.64] ;
    /*0030*/ LDG.E.128 P0, R4, [R2.64+0x20] ;
    /*0040*/ SHFL.BFLY PT, R8, R7, 0x1, 0x1f ;
    /*0050*/ LOP3.LUT P0, R3, R8, 0x0, RZ, 0xc0, !PT ;
    /*0060*/ ULEA UR4, UR27, 0x40, 0x8 ;
    /*0070*/ UIMAD.IADD UR5, UR4, 0x1, 0x10 ;
    /*0080*/ ULOP3.LUT UR6, UR5, 0xff, URZ, 0xc0 ;
    """)["instructions"]
    assert rows[1]["memory"][0]["value"] == 1024
    assert rows[2]["reads"] == ["R2", "R3", "R4"]
    assert rows[4]["raw"]["R7"] == [0x30]
    assert rows[5]["raw"]["R8"] == [0x40] and rows[5]["values"]["R3"] == "0x0"
    assert rows[8]["values"]["UR6"] == "0x50"


def test_bind_loop_stage_events_and_preserve_known_values(tmp_path):
    text = """
    /*0000*/ UMOV UR27, URZ ;
    /*0010*/ UMOV UR23, 0x10c80 ;
    /*0020*/ ULEA UR40, UR27, UR23, 0xa ;
    /*0030*/ UTCOMMA gdesc[UR40], gdesc[UR42], tmem[UR19], tmem[UR38], idesc[UR39], tmem[UR14], UP2 ;
    /*0040*/ UIADD3 UR27, UPT, UPT, UR27, 0x1, URZ ;
    /*0050*/ @P0 BRA 0x20 ;
    /*0060*/ DEPBAR.LE SB2, 0x36 ;
    """
    assert _function(text)["instructions"][3]["memory"][0]["smem_bytes"] is None
    file = tmp_path / "loop.sass"
    file.write_text(text)
    parser = argparse.ArgumentParser()
    register(parser.add_subparsers())
    args = parser.parse_args(
        ["sass", str(file), "--events", "--bind", "UR27=0x1", "--bind", "UR23=0"]
    )
    (fn,) = args.run(args)["functions"]
    assert fn["assumptions"] == {
        "UR27": {"value": 1, "use_pcs": [0x20, 0x40]},
        "UR23": {"value": 0, "use_pcs": []},
    }
    mma, wait = fn["events"]
    assert mma["memory"][0]["smem_bytes"] == (0xC80 + (1 << 10)) * 16
    assert wait["pc"] == 0x60 and wait["wait"] == "DEPBAR.LE"
    assert "instructions" not in fn
    with pytest.raises(ValueError, match="invalid register binding"):
        analyze(text, bindings={"P1": 2})
