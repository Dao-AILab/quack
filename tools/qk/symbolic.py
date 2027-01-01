"""32-bit symbolic values for SASS. Keep known descriptor fields even in dynamic words."""

import re
from dataclasses import dataclass

_MASK = 0xFFFFFFFF


@dataclass(frozen=True)
class _Value:
    bits: int
    known: int = _MASK
    expr: str = ""

    def __str__(self):
        return hex(self.bits) if self.known == _MASK else self.expr

    def field(self, start=0, width=32, scale=1):
        mask = ((1 << width) - 1) << start
        if self.known & mask == mask:
            return ((self.bits & mask) >> start) * scale
        return None

    def __add__(self, other):
        if other.field() == 0:
            return self
        if self.field() == 0:
            return other
        # A carry into bit i is monotone in the two low i-bit operands. Compare
        # the carry vectors with all unknowns set to zero vs all set to one.
        a, b = self.bits, other.bits
        x, y = a | (_MASK ^ self.known), b | (_MASK ^ other.known)
        carry_diff = (a ^ b ^ (a + b)) ^ (x ^ y ^ (x + y))
        known = self.known & other.known & ~carry_diff
        return _Value((a + b) & known, known, f"({self}+{other})")

    def shift(self, n):
        if n >= 0:
            known = ((self.known << n) | ((1 << n) - 1)) & _MASK
            return _Value((self.bits << n) & _MASK, known, f"({self}<<{n})")
        known = (self.known >> -n) | (_MASK ^ (_MASK >> -n))
        return _Value(self.bits >> -n, known, f"({self}>>{-n})")


def constant(value: int) -> _Value:
    return _Value(value)


def _unknown(tag):
    return _Value(0, 0, f"?{tag}")


def merge(tag, values):
    """Only retain bits common to all reaching definitions."""
    first = values[0]
    if all(v == first for v in values):
        return first
    known = first.known
    for v in values[1:]:
        known &= v.known & ~(first.bits ^ v.bits)
    return _Value(first.bits & known, known, f"?{tag}")


def _operand(token, inputs):
    token = token.removesuffix(".reuse")
    if token in ("RZ", "URZ", "SRZ", "!PT", "!UPT"):
        return _Value(0)
    if token in ("PT", "UPT"):
        return _Value(1)
    if re.fullmatch(r"-?(?:0x[\da-fA-F]+|\d+)", token):
        return _Value(int(token, 0) & _MASK)
    if token.startswith("SR_"):
        return _Value(0, 0, token)
    if token.startswith(("-", "!", "~")):
        v = _operand(token[1:], inputs)
        if v.field() is not None:
            return _Value({"-": -v.bits, "!": int(not v.bits), "~": ~v.bits}[token[0]] & _MASK)
        return _Value(0, 0, f"{token[0]}{v}")
    return inputs.get(token, _unknown(token))


def _lut(a, b, c, lut):
    # Bit-sliced truth table: for each input triple mark every output bit
    # where that triple is possible. Only one possible output means known.
    possible = [0, 0]
    for i in range(8):
        mask = _MASK
        for v, bit in ((a, 4), (b, 2), (c, 1)):
            mask &= v.bits | ~v.known if i & bit else ~v.bits
        possible[(lut >> i) & 1] |= mask
    return _Value(
        possible[1] & ~possible[0], possible[0] ^ possible[1], f"lut{lut:#x}({a},{b},{c})"
    )


def _compute(ins, inputs, args):
    """Evaluate the primary destination only; never guess flags or high halves."""
    op = ins.op.removeprefix("U") if ins.base != "UR2R" else ins.op
    if ins.base in {"UIADD3", "IADD3", "LEA", "ULEA"}:
        args = [a for a in args if not re.fullmatch(r"!?U?P(?:T|\d+)", a)]
    v = [_operand(x, inputs) for x in args]
    if op in {"MOV", "MOV.64", "R2UR", "UR2R", "S2R", "S2UR", "CS2R.32"} and len(v) == 1:
        return v[0]
    if op in {"IADD3", "IADD3.64", "IADD", "VIADD"} and len(v) in (2, 3):
        return sum(v, _Value(0))
    if op == "LEA" and len(v) == 3 and v[2].known == _MASK and v[2].bits < 32:
        return v[0].shift(v[2].bits) + v[1]
    if op in {"SHF.R.U32.HI", "SHF.L.U32"} and len(v) == 3 and v[1].field() in range(32):
        return v[2].shift(-v[1].bits) if ".R." in op else v[0].shift(v[1].bits)
    if (
        op in {"IMAD", "IMAD.U32", "IMAD.IADD", "IMAD.MOV", "IMAD.MOV.U32", "IMAD.SHL.U32"}
        and len(v) == 3
    ):
        a, b, c = v
        if a.field() is not None and b.field() is not None:
            return _Value((a.bits * b.bits) & _MASK) + c
        for factor, value in ((a.field(), b), (b.field(), a)):
            if factor == 0:
                return c
            if factor is not None and factor.bit_count() == 1:
                return value.shift(factor.bit_length() - 1) + c
        return _Value(0, 0, f"({a}*{b})") + c
    if op == "LOP3.LUT" and len(v) in (4, 5) and v[3].field() is not None:
        return _lut(*v[:3], v[3].bits)
    if op == "SEL" and len(v) == 3:
        a, b, pred = v
        if pred.field() is not None:
            return a if pred.bits else b
        return merge(f"sel({pred},{a},{b})", [a, b])
    if op.startswith("ISETP.") and len(v) == 4 and ".EX" not in op:
        _, a, b, pred = v
        if all(x.field() is not None for x in (a, b, pred)):
            sign = 0 if ".U32" in op else 1 << 31
            x, y = a.bits ^ sign, b.bits ^ sign
            result = {
                "EQ": x == y,
                "NE": x != y,
                "GE": x >= y,
                "GT": x > y,
                "LT": x < y,
                "LE": x <= y,
            }.get(op.split(".")[1])
            if result is not None:
                return {
                    "AND": _Value(result & pred.bits),
                    "OR": _Value(result | pred.bits),
                    "XOR": _Value(result ^ pred.bits),
                }.get(op.split(".")[-1])
    return None


def _address(expr, inputs):
    # Do not present just the low half of a 64-bit pointer as its address.
    if ".64" in expr:
        return _unknown(expr)
    terms = re.findall(r"[+-]?[^+-]+", expr.replace(" ", ""))
    total = _Value(0)
    for term in terms:
        name, _, scale = term.lstrip("+").partition(".X")
        value = _operand(name, inputs)
        if scale:
            if scale not in {"2", "4", "8", "16"}:
                return _unknown(expr)
            value = value.shift(int(scale).bit_length() - 1)
        total += value
    return total if terms else _unknown(expr)


def _events(ins, inputs):
    events, memory = {}, []
    if ins.guard:
        events["guard"] = str(_operand(ins.guard, inputs))
    if (
        "WAIT" in ins.op
        or "PHASECHK" in ins.op
        or ins.base in {"DEPBAR", "BSYNC", "WARPSYNC"}
        or ins.op.startswith("BAR.SYNC")
    ):
        events["wait"] = ins.op
    if ins.base == "UTCBAR" or ".ARRIVE" in ins.op:
        events["commit"] = ins.op
    space = ""
    if ins.base.startswith(("LDS", "STS", "ATOMS", "SYNCS", "UTCBAR")):
        space = "smem"
    elif ins.base in {"LDG", "STG", "REDG", "ATOMG"}:
        space = "gmem"
    elif ins.base in {"LDL", "STL"}:
        space = "local"
    for i, arg in enumerate(ins.args):
        for kind, expr in re.findall(r"(\w*)\[([^\]]+)\]", arg):
            kind = kind or space
            if kind not in {"smem", "gmem", "local", "gdesc", "tmem", "idesc"}:
                continue
            v = _address(expr, inputs)
            record = dict(operand=i, kind=kind, expr=str(v), value=v.field())
            if kind == "gdesc":
                record["smem_bytes"] = v.field(0, 14, 16)
            elif kind == "tmem":
                record["column"] = v.field(0, 16)
            elif kind == "idesc" and ins.base.startswith("UTC") and ins.base.endswith("MMA"):
                events["mma"] = dict(
                    idesc=v.field(),
                    m=v.field(24, 5, 16),
                    n=v.field(17, 6, 8),
                    a_major=v.field(15, 1),
                    b_major=v.field(16, 1),
                    ctas=2 if ".2CTA" in ins.op else 1,
                    accumulate=str(_operand(ins.args[-1], inputs)),
                )
            memory.append(record)
    if memory:
        events["memory"] = memory
    return events


def evaluate(ins, inputs):
    values = {r: _unknown(f"{r}@{ins.pc:#x}") for r in sorted(ins.writes)}
    if not values or ins.uncertain:
        return values, _events(ins, inputs)
    dest, *args = ins.args
    if ins.base in ("ULOP3", "LOP3") and re.fullmatch(r"U?P(?:T|\d+)", dest):
        dest, *args = args  # optional predicate output precedes the GPR
    if dest in values:
        v = _compute(ins, inputs, args)
        if v is not None:
            if len(str(v)) > 128:
                v = _Value(v.bits, v.known, values[dest].expr)
            values[dest] = v
    return values, _events(ins, inputs)
