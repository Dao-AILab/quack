"""Static SASS register flow, loop footprints and symbolic addresses. See SASS.md."""

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from . import symbolic

_FUNCTION = re.compile(r"\s*(?:Function\s*:\s*(\S+)|\.section\s+\.text\.([^,\s]+)|\.text\.(\S+):)")
_LINE = re.compile(r"\s*/\*([\da-fA-F]+)\*/\s*([@A-Z][^;]*);")
_REG = re.compile(r"\b(U?[RP])(\d+)\b")
_PRED = re.compile(r"!?U?P(?:T|\d+)$")
_NO_DEST = set(
    """
    BRA BRX BRXU JMP JMX CALL RET EXIT BSSY BSYNC BAR WARPSYNC DEPBAR LDGDEPBAR UTCBAR
    UTCCP RED REDG REDS FENCE NANOSLEEP BPT UGETNEXTWORKID UVIRTCOUNT MEMBAR CCTL RPCMOV
    ST STG STS STL STTM STSM STAS LDGSTS
""".split()
)
_ONE_DEST = set(
    """
    MOV UMOV S2R S2UR CS2R R2UR UR2R SYNCS SEL USEL IADD VIADD VIADDMNMX SHF USHF SHL SHR
    IMUL FLO UFLO PRMT UPRMT MUFU REDUX FADD FMUL FFMA HFMA2 HADD2 HMUL2 F2I I2FP I2F F2FP
    F2F HMMA IMMA QMMA HGMMA QGMMA IGMMA DFMA DADD DMUL POPC USETMAXREG
""".split()
)


def instructions(text: str) -> list[str]:
    """Ordered, whitespace-normalized disassembly without addresses/encodings."""
    return [line for _, code, _, _ in sections(text) for _, line in code]


def sections(text):
    """Share the lightweight listing parser with snapshot; only sass needs dataflow."""
    name, code, labels, peak = None, [], {}, None
    for line in text.splitlines():
        if m := _FUNCTION.match(line):
            if code:
                yield name, code, labels, peak
            name, code, labels, peak = next(g for g in m.groups() if g), [], {}, None
        elif m := re.match(r"\s*([.$\w]+):", line):
            labels[m[1]] = len(code)
        elif m := _LINE.match(line):
            code.append((int(m[1], 16), " ".join(m[2].split())))
            if count := re.search(r"//\s*\|\s*(\d+)\s*\|", line):
                peak = max(peak or 0, int(count[1]))
    if code:
        yield name, code, labels, peak


@dataclass
class _Instruction:
    pc: int
    text: str
    guard: str
    op: str
    base: str
    args: list[str]
    reads: set[str]
    writes: set[str]
    uncertain: bool


def _destinations(base, args):
    """Number of leading outputs, or None for unknown semantics (weak writes)."""
    if (
        not args
        or base.startswith("UTMA")
        or base in _NO_DEST
        or (base.startswith("UTC") and base.endswith("MMA"))
    ):
        return 0
    if base.endswith("SETP") or base in {"PLOP3", "UPLOP3", "ELECT", "SHFL"}:
        return 2
    if base in {"LOP3", "ULOP3", "UTCATOMSWS", "LDG"}:
        return 2 if _PRED.fullmatch(args[0]) else 1
    if base in {"VOTE", "VOTEU"}:
        return 1 if _PRED.fullmatch(args[0]) else 2
    if base in {"LEA", "ULEA", "IADD3", "UIADD3", "IMAD", "UIMAD"}:
        n = 1
        while n < len(args) and _PRED.fullmatch(args[n]):
            n += 1
        return n
    if base.startswith(("LD", "ULD", "ATOM")) or base in _ONE_DEST:
        return 1
    return None


def _registers(arg, width=1):
    regs = set()
    for m in _REG.finditer(arg):
        count = width
        if arg[m.end() :].startswith(".64") or arg[: m.start()] in {"gdesc[", "desc["}:
            count = 2
        for i in range(count if m[1].endswith("R") else 1):
            regs.add(f"{m[1]}{int(m[2]) + i}")
    return regs


def _width(op, base, i, outputs):
    if base in {"DFMA", "DADD", "DMUL", "DSETP"}:
        return 2
    if op in {"UIADD3.64", "IADD3.64", "MOV.64", "UMOV.64"}:
        return 2
    data_index = 1 if base.startswith("ST") or (base == "LDG" and outputs == 2) else 0
    if i == data_index and base in {"LDTM", "STTM", "LDSM", "STSM"}:
        # LDSM.16.MT88.4 and LDTM.x32 both name only the first register.
        if base.endswith("TM"):
            return int(m[1]) if (m := re.search(r"\.x(\d{1,3})\b", op)) else 1
        # A 16x16 b8 matrix contains two words/lane, an 8x8 b16 only one.
        matrices = int(m[1]) if (m := re.search(r"\.([24])\b", op)) else 1
        return matrices * (2 if ".8.MT1616" in op else 1)
    if base == "QMMA" and ".16832.F32" in op:
        return (4, 4, 2, 4)[i] if i < 4 else 1
    if base == "HMMA" and ".16816." in op:
        return {1: 4, 2: 2}.get(i, 2 if ".F16" in op else 4)
    if base.endswith("GMMA") and (m := re.search(r"\.64x(\d{1,3})x", op)):
        if i in (0, 2):
            return int(m[1]) // (4 if ".F16" in op else 2)
    if ".WIDE" in op and base in {"IMAD", "UIMAD"} and i in (0, outputs + 2):
        return 2
    if op == "CS2R" and i == 0:
        return 2
    if i == data_index and base not in {"SYNCS", "SHF", "USHF"}:
        if m := re.search(r"\.(64|128|256)\b", op):
            return int(m[1]) // 32
    return 1


def _parse(pc, text):
    guard, body = text[1:].split(" ", 1) if text.startswith("@") else ("", text)
    op, _, operands = body.partition(" ")
    base = op.split(".")[0]
    args = re.split(r",\s*(?![^{}]*\})", operands) if operands else []
    n = _destinations(base, args)
    reads, writes = _registers(guard), set()
    for i, arg in enumerate(args):
        regs = _registers(arg, _width(op, base, i, n))
        if n is None or i >= n or "[" in arg:
            reads.update(regs)
        if i < (1 if n is None else n) and "[" not in arg:
            writes.update(regs)
    if guard in {"!PT", "!UPT"}:
        reads.clear()
        writes.clear()
    return _Instruction(pc, text, guard, op, base, args, reads, writes, n is None)


def _flow(code, labels):
    by_pc = {ins.pc: i for i, ins in enumerate(code)}
    edges = [[] for _ in code]
    loops, unresolved = [], []
    for i, ins in enumerate(code):
        guards = [ins.guard]
        if ins.base in {"BRA", "JMP"}:
            guards.extend(a for a in ins.args if _PRED.fullmatch(a))
        if any(g in {"!PT", "!UPT"} for g in guards):
            if i + 1 < len(code):
                edges[i].append(i + 1)
            continue
        conditional = any(g not in {"", "PT", "UPT"} for g in guards) or bool(
            {"DIV", "ANY", "CONV"}.intersection(ins.op.split("."))
        )
        if ins.base in {"BRA", "JMP"} and ins.args:
            ref = ins.args[-1].strip("`()")
            target = (
                by_pc.get(int(ref, 16)) if re.fullmatch(r"0x[\da-fA-F]+", ref) else labels.get(ref)
            )
            if target is not None and target < len(code):
                edges[i].append(target)
                if target < i:
                    start, end = code[target].pc, ins.pc + 16
                    ops = Counter(x.base for x in code[target : i + 1])
                    loops.append(dict(start=start, end=end, bytes=end - start, ops=dict(ops)))
            else:
                unresolved.append(ins.pc)
        elif ins.base in {"BRX", "BRXU", "JMX"} and (
            m := re.search(r'BRANCH_TARGETS ([^"]+)', ins.text)
        ):
            for label in m[1].split(","):
                target = labels.get(label.strip())
                if target is not None and target < len(code):
                    edges[i].append(target)
                else:
                    unresolved.append(ins.pc)
            if not conditional:
                continue
        elif ins.base in {"BRX", "BRXU", "JMX", "CALL"}:
            unresolved.append(ins.pc)
        if i + 1 < len(code) and (conditional or ins.base not in {"BRA", "JMP", "RET", "EXIT"}):
            edges[i].append(i + 1)
    # Do not let dead fallthrough code contribute definitions at a reachable join.
    preds = [[] for _ in code]
    pending, seen = [0], set()
    while pending:
        i = pending.pop()
        if i not in seen:
            seen.add(i)
            for target in edges[i]:
                preds[target].append(i)
                pending.append(target)
    return preds, loops, unresolved


def _trace(i, reg, code, preds, live):
    """Walk every path back to a strong definition, marking live-in PCs en route."""
    pending, seen, writers = [i], set(), set()
    while pending:
        j = pending.pop()
        if j in seen:
            continue
        seen.add(j)
        live[j].add(reg)
        if not preds[j] or j == 0:
            writers.add(None)  # may be live on entry, including a loop at PC zero
        for k in preds[j]:
            ins = code[k]
            if reg in ins.writes:
                writers.add(k)
                if not ins.uncertain and ins.guard in {"", "PT", "UPT"}:
                    continue
            if ins.base == "CALL" or (
                ins.base in {"BRX", "BRXU", "JMX"} and "BRANCH_TARGETS" not in ins.text
            ):
                writers.add(None)
            pending.append(k)
    return writers


def _analyze(name, code, labels, bindings, events_only):
    preds, loops, unresolved = _flow(code, labels)
    live = [set() for _ in code]
    rows, results = [], []
    assumptions = {reg: {"value": val, "use_pcs": []} for reg, val in bindings.items()}
    for i, ins in enumerate(code):
        raw, inputs = {}, {}
        for reg in sorted(ins.reads) if i == 0 or preds[i] else ():
            defs = _trace(i, reg, code, preds, live)
            raw[reg] = sorted(code[d].pc for d in defs if d is not None)
            # A backedge can carry a different value on every iteration.
            if any(d is not None and d >= i for d in defs):
                # A stage binding substitutes this iteration's loop input.
                defs = {None}
            if None in defs and reg not in bindings:
                continue
            candidates = [results[d][reg] for d in sorted(defs - {None})]
            if None in defs:
                candidates.append(symbolic.constant(bindings[reg]))
                assumptions[reg]["use_pcs"].append(ins.pc)
            if candidates:
                inputs[reg] = symbolic.merge(reg, candidates)
        values, events = symbolic.evaluate(ins, inputs)
        results.append(values)
        if events_only:
            if events.keys() & {"memory", "mma", "wait", "commit"}:
                rows.append(dict(pc=ins.pc, text=ins.text) | events)
            continue
        row = dict(
            pc=ins.pc, text=ins.text, reads=sorted(ins.reads), writes=sorted(ins.writes), raw=raw
        )
        if values:
            row["values"] = {reg: str(v) for reg, v in values.items()}
        rows.append(row | events)

    report = dict(
        name=name,
        instruction_count=len(code),
        unresolved_control=unresolved,
        unknown_ops=sorted({ins.op for ins in code if ins.uncertain}),
        assumptions=assumptions,
    )
    if events_only:
        return report | {"events": rows}
    peak = Counter()
    for row, regs in zip(rows, live):
        counts = Counter(r.rstrip("0123456789") for r in regs)
        row["live_in"] = dict(counts)
        peak |= counts
    ops = Counter(ins.base for ins in code)
    return report | dict(
        ops=dict(ops),
        peak_live=dict(peak),
        local_memory_ops=ops["LDL"] + ops["STL"],
        loops=loops,
        instructions=rows,
    )


def analyze(
    text: str, function: str = "", *, bindings: dict[str, int] | None = None, events: bool = False
) -> dict:
    """Analyze each matching disassembly section independently, preserving duplicates."""
    bindings = bindings or {}
    for reg, value in bindings.items():
        limit = 1 if "P" in reg else 0xFFFFFFFF
        if not _REG.fullmatch(reg) or not isinstance(value, int) or not 0 <= value <= limit:
            raise ValueError(f"invalid register binding: {reg}={value}")
    reports = [
        _analyze(name or "<anonymous>", [_parse(*line) for line in code], labels, bindings, events)
        for name, code, labels, _ in sections(text)
        if function in (name or "<anonymous>")
    ]
    if not reports:
        raise ValueError(f"no SASS instructions found matching function {function!r}")
    return {"functions": reports}


def listing(report):
    """A grep-friendly annotated listing. The bar is scaled to this function's GPR peak."""
    for fn in report["functions"]:
        yield f"// {fn['name']}  assumptions={fn['assumptions']}"
        if fn["unresolved_control"] or fn["unknown_ops"]:
            yield (
                f"// Incomplete model: {len(fn['unresolved_control'])} unresolved branches/calls; "
                f"unknown ops: {', '.join(fn['unknown_ops']) or 'none'}"
            )
        if "peak_live" in fn:
            yield "//   PC   R  UR | estimated live-in  | instruction"
        for row in fn.get("instructions", fn.get("events")):
            pressure = ""
            if "live_in" in row:
                gpr = row["live_in"].get("R", 0)
                uniform = row["live_in"].get("UR", 0)
                bar = "#" * round(20 * gpr / fn["peak_live"].get("R", 1))
                pressure = f"{gpr:3} {uniform:3} |{bar:20}| "
            notes = []
            if mma := row.get("mma"):
                notes.append(f"{mma['ctas']}cta {mma['m'] or '?'}x{mma['n'] or '?'}")
            for item in row.get("memory", []):
                if item.get("smem_bytes") is not None:
                    notes.append(f"smem@{item['smem_bytes']:#x}")
                elif item.get("column") is not None:
                    notes.append(f"tmem col {item['column']}")
                else:
                    notes.append(f"{item['kind']}={item['expr']}")
            suffix = "  // " + ", ".join(notes) if notes else ""
            yield f"{row['pc']:05x}  {pressure}{row['text']};{suffix}"


def run(args):
    bindings = {}
    for item in args.bind:
        reg, _, value = item.partition("=")
        if reg in bindings or not value:
            raise ValueError(f"expected one REG=INT per binding: {item}")
        bindings[reg] = int(value, 0)
    report = analyze(args.file.read_text(), args.function, bindings=bindings, events=args.events)
    if args.listing:
        args.listing.write_text("\n".join(listing(report)) + "\n")
    return report


def register(subparsers):
    parser = subparsers.add_parser("sass", help="analyze SASS registers, loops and addresses")
    parser.add_argument("file", type=Path, help="cuobjdump -sass or nvdisasm text")
    parser.add_argument("--function", default="", help="function name substring")
    parser.add_argument("--listing", type=Path, help="write annotated SASS and a pressure plot")
    parser.add_argument(
        "--bind",
        action="append",
        default=[],
        metavar="REG=INT",
        help="assume a value for an unresolved input register (repeatable)",
    )
    parser.add_argument(
        "--events", action="store_true", help="only report memory, MMA, wait and commit events"
    )
    parser.set_defaults(run=run)
