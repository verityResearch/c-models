"""Bitwise composable primitives for the high-diversity strict-C generator.

Domain: bitwise. Each primitive reduces its incoming scalar ``int`` carry into a
small NON-NEGATIVE range FIRST, then performs only well-defined bit operations on
those small non-negative operands (ISO C11 6.5.7: ``<<``/``>>`` on a non-negative
value with a small, in-range shift count is well-defined; ``&``/``|``/``^`` on
non-negative operands are value-preserving). The output is masked/bounded into a
small compile-time-constant range so the gate's domain-boundary audit is provable.

Mirrors scripts/composition/primitives.py emit_c/oracle style exactly: every
local/helper name is suffixed with ``stage`` so two composed instances never
collide, and the %-format uses ``%%`` for a literal C ``%``.
"""
from composition.primitives import Primitive, _ent


# --------------------------------------------------------------------------- #
# 1. xorshift-mix (bounded)                                                    #
# --------------------------------------------------------------------------- #
def _xorshift_mix_emit(st, iv, ov, p):
    # Reduce into [0, 2^bits); xorshift within that bit width; mask back.
    # All shifts are by small constants < bits, on a non-negative value -> defined.
    b = (f"    {{ int m_{st} = {p['mask']};\n"
         f"      int x_{st} = (({iv} %% (m_{st} + 1)) + (m_{st} + 1)) %% (m_{st} + 1);\n"
         f"      x_{st} = (x_{st} ^ (x_{st} << {p['a']})) & m_{st};\n"
         f"      x_{st} = (x_{st} ^ (x_{st} >> {p['b']})) & m_{st};\n"
         f"      x_{st} = (x_{st} ^ (x_{st} << {p['c']})) & m_{st};\n"
         f"      {ov} = x_{st} & m_{st}; }}\n") % ()
    return ("", b)


def _xorshift_mix_oracle(v, p):
    m = p['mask']
    x = ((v % (m + 1)) + (m + 1)) % (m + 1)
    x = (x ^ (x << p['a'])) & m
    x = (x ^ (x >> p['b'])) & m
    x = (x ^ (x << p['c'])) & m
    return x & m


xorshift_mix = Primitive(
    name="xorshift_mix", kind="capped", max_complexity=1,
    emit_c=_xorshift_mix_emit, oracle=_xorshift_mix_oracle,
    out_bound=lambda b, p: p['mask'],
    # mask is 2^bits-1 with bits in [8,11]; shift constants kept small (< bits).
    params_for=lambda idx, st: (lambda bits, a, b, c: {
        "mask": (1 << (8 + bits)) - 1,
        "a": 1 + a, "b": 1 + b, "c": 1 + c})(*_ent(idx, st, 4, 3, 3, 3)),
    cites=("ISO C11 6.5.7", "SEI CERT INT34-C"))


# --------------------------------------------------------------------------- #
# 2. popcount of a reduced value                                              #
# --------------------------------------------------------------------------- #
def _popcount_emit(st, iv, ov, p):
    b = (f"    {{ int x_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int cnt_{st} = 0;\n"
         f"      while (x_{st} > 0) {{ cnt_{st} += x_{st} & 1; x_{st} >>= 1; }}\n"
         f"      {ov} = cnt_{st}; }}\n") % ()
    return ("", b)


def _popcount_oracle(v, p):
    x = ((v % p['mod']) + p['mod']) % p['mod']
    cnt = 0
    while x > 0:
        cnt += x & 1
        x >>= 1
    return cnt


popcount = Primitive(
    name="popcount", kind="unbounded", max_complexity=9,
    emit_c=_popcount_emit, oracle=_popcount_oracle,
    # mod < 1024 -> at most 10 set bits; bound generously by bit-length of mod-1.
    out_bound=lambda b, p: (p['mod'] - 1).bit_length(),
    params_for=lambda idx, st: {"mod": 100 + _ent(idx, st, 900)[0]},
    cites=("ISO C11 6.5.7", "SEI CERT INT13-C"))


# --------------------------------------------------------------------------- #
# 3. bit-reverse of low N bits                                                #
# --------------------------------------------------------------------------- #
def _bit_reverse_emit(st, iv, ov, p):
    n = p['bits']
    b = (f"    {{ int x_{st} = (({iv} %% (1 << {n})) + (1 << {n})) %% (1 << {n});\n"
         f"      int r_{st} = 0;\n"
         f"      for (int i_{st} = 0; i_{st} < {n}; ++i_{st}) {{\n"
         f"          r_{st} = (r_{st} << 1) | (x_{st} & 1);\n"
         f"          x_{st} >>= 1;\n"
         f"      }}\n"
         f"      {ov} = r_{st}; }}\n") % ()
    return ("", b)


def _bit_reverse_oracle(v, p):
    n = p['bits']
    x = ((v % (1 << n)) + (1 << n)) % (1 << n)
    r = 0
    for _ in range(n):
        r = (r << 1) | (x & 1)
        x >>= 1
    return r


bit_reverse = Primitive(
    name="bit_reverse", kind="unbounded", max_complexity=9,
    emit_c=_bit_reverse_emit, oracle=_bit_reverse_oracle,
    out_bound=lambda b, p: (1 << p['bits']) - 1,
    # bits in {8, 16}: reverse the low byte or low halfword.
    params_for=lambda idx, st: {"bits": 8 if _ent(idx, st, 2)[0] == 1 else 16},
    cites=("ISO C11 6.5.7", "SEI CERT INT34-C"))


# --------------------------------------------------------------------------- #
# 4. and-mask fold                                                            #
# --------------------------------------------------------------------------- #
def _and_mask_fold_emit(st, iv, ov, p):
    # Reduce, then fold high bits onto low bits via shift+AND, masking to keep small.
    b = (f"    {{ int x_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int folded_{st} = (x_{st} ^ (x_{st} >> {p['shift']})) & {p['mask']};\n"
         f"      {ov} = folded_{st} & {p['mask']}; }}\n") % ()
    return ("", b)


def _and_mask_fold_oracle(v, p):
    x = ((v % p['mod']) + p['mod']) % p['mod']
    folded = (x ^ (x >> p['shift'])) & p['mask']
    return folded & p['mask']


and_mask_fold = Primitive(
    name="and_mask_fold", kind="capped", max_complexity=1,
    emit_c=_and_mask_fold_emit, oracle=_and_mask_fold_oracle,
    out_bound=lambda b, p: p['mask'],
    params_for=lambda idx, st: (lambda mbits, sh, m: {
        "mask": (1 << (4 + mbits)) - 1,
        "shift": 1 + sh,
        "mod": 256 + m})(*_ent(idx, st, 4, 5, 700)),
    cites=("ISO C11 6.5.10", "SEI CERT INT34-C"))


# --------------------------------------------------------------------------- #
# 5. or-accumulate over a built array                                         #
# --------------------------------------------------------------------------- #
def _or_accum_emit(st, iv, ov, p):
    # Build n small values into a local array, then OR-fold them.  Each built
    # value is masked to mask, so the OR-accumulator stays in [0, mask].
    b = (f"    {{ int base_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int buf_{st}[{p['n']}];\n"
         f"      for (int i_{st} = 0; i_{st} < {p['n']}; ++i_{st}) {{\n"
         f"          buf_{st}[i_{st}] = (base_{st} + i_{st} * {p['step']}) & {p['mask']};\n"
         f"      }}\n"
         f"      int acc_{st} = 0;\n"
         f"      for (int j_{st} = 0; j_{st} < {p['n']}; ++j_{st}) {{\n"
         f"          acc_{st} |= buf_{st}[j_{st}];\n"
         f"      }}\n"
         f"      {ov} = acc_{st} & {p['mask']}; }}\n") % ()
    return ("", b)


def _or_accum_oracle(v, p):
    base = ((v % p['mod']) + p['mod']) % p['mod']
    buf = [(base + i * p['step']) & p['mask'] for i in range(p['n'])]
    acc = 0
    for x in buf:
        acc |= x
    return acc & p['mask']


or_accum = Primitive(
    name="or_accum", kind="unbounded", max_complexity=9,
    emit_c=_or_accum_emit, oracle=_or_accum_oracle,
    out_bound=lambda b, p: p['mask'],
    params_for=lambda idx, st: (lambda n, mbits, step, m: {
        "n": 4 + n,
        "mask": (1 << (4 + mbits)) - 1,
        "step": 1 + step,
        "mod": 256 + m})(*_ent(idx, st, 8, 4, 7, 700)),
    cites=("ISO C11 6.5.12", "SEI CERT INT34-C"))


PRIMS = [xorshift_mix, popcount, bit_reverse, and_mask_fold, or_accum]
