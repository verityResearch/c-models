"""Encoding-domain composable primitives for the high-diversity strict-C generator.

Each primitive is a small encoding/hashing transform with a C emitter and an EXACTLY
mirroring Python oracle. The inter-primitive wire is a scalar ``int`` carry. Every
local/helper name is suffixed with ``stage`` so two composed instances never collide.

Safety contract (every primitive obeys, or the gate rejects + parity breaks):
  * reduce the incoming carry into a small range FIRST (``((v % MOD) + MOD) % MOD``,
    MOD < ~1000) before any arithmetic -- also fixes C-truncation vs Python-floor ``%``;
  * never multiply two unbounded values; keep products small (small*small, each < ~1000);
  * output is in [0, out_bound] with out_bound a small compile-time constant.

Primitives:
  * caesar_sum  -- build a fixed char string, caesar-shift each char (mod 26), checksum mod.
  * rle_pairs   -- run-length-encode a derived digit string, count the (value,run) pairs.
  * poly_hash   -- rolling polynomial (Horner) hash over a derived digit string, bounded mod.
  * xor_fold    -- fold a derived byte sequence with rotating XOR/add, mask to a byte.
"""
from composition.primitives import Primitive


def _ent(idx, st, *mods):
    """A small deterministic int from (idx, stage), reduced into each modulus given.

    Mirrors the private helper in primitives.py so this module is self-contained.
    """
    base = (idx * 2654435761 + st * 40503 + 12345) & 0x7FFFFFFF
    return [1 + (base % m) for m in mods]


# --------------------------------------------------------------------------- #
# caesar_sum -- caesar-shift a built lowercase string, checksum mod K          #
# --------------------------------------------------------------------------- #
# Build LEN characters deterministically from the reduced carry, caesar-shift each
# by SHIFT within the 26-letter alphabet, sum the shifted letter ordinals, take mod K.
def _caesar_sum_emit(st, iv, ov, p):
    b = (f"    {{ int seed_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int sum_{st} = 0;\n"
         f"      for (int i_{st} = 0; i_{st} < {p['len']}; ++i_{st}) {{\n"
         f"          int ch_{st} = (seed_{st} + i_{st} * {p['step']}) %% 26;\n"
         f"          int shifted_{st} = (ch_{st} + {p['shift']}) %% 26;\n"
         f"          sum_{st} += shifted_{st};\n"
         f"      }}\n"
         f"      {ov} = sum_{st} %% {p['k']}; }}\n") % ()
    return ("", b)


def _caesar_sum_oracle(v, p):
    seed = ((v % p['mod']) + p['mod']) % p['mod']
    total = 0
    for i in range(p['len']):
        ch = (seed + i * p['step']) % 26
        shifted = (ch + p['shift']) % 26
        total += shifted
    return total % p['k']


caesar_sum = Primitive(
    name="caesar_sum", kind="unbounded", max_complexity=6,
    emit_c=_caesar_sum_emit, oracle=_caesar_sum_oracle,
    out_bound=lambda b, p: p['k'] - 1,
    params_for=lambda idx, st: (lambda ln, step, shift, k, m: {
        "len": 4 + ln, "step": step, "shift": shift, "k": 7 + k, "mod": 200 + m})(
        *_ent(idx, st, 12, 25, 25, 90, 500)),
    cites=("ISO C11 6.8.5", "SEI CERT INT30-C"))


# --------------------------------------------------------------------------- #
# rle_pairs -- run-length-encode a derived digit string, count the pairs       #
# --------------------------------------------------------------------------- #
# Derive a LEN-long sequence of small values (mod BASE) from the reduced carry,
# then count maximal runs of equal consecutive values (the RLE pair count).
def _rle_pairs_emit(st, iv, ov, p):
    b = (f"    {{ int seed_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int runs_{st} = 0;\n"
         f"      int prev_{st} = -1;\n"
         f"      for (int i_{st} = 0; i_{st} < {p['len']}; ++i_{st}) {{\n"
         f"          int sym_{st} = ((seed_{st} / ({p['div']} + i_{st})) + i_{st} * {p['step']}) %% {p['base']};\n"
         f"          if (sym_{st} != prev_{st}) {{ ++runs_{st}; prev_{st} = sym_{st}; }}\n"
         f"      }}\n"
         f"      {ov} = runs_{st}; }}\n") % ()
    return ("", b)


def _rle_pairs_oracle(v, p):
    seed = ((v % p['mod']) + p['mod']) % p['mod']
    runs = 0
    prev = -1
    for i in range(p['len']):
        sym = ((seed // (p['div'] + i)) + i * p['step']) % p['base']
        if sym != prev:
            runs += 1
            prev = sym
    return runs


rle_pairs = Primitive(
    name="rle_pairs", kind="unbounded", max_complexity=6,
    emit_c=_rle_pairs_emit, oracle=_rle_pairs_oracle,
    out_bound=lambda b, p: p['len'],
    params_for=lambda idx, st: (lambda ln, base, step, div, m: {
        "len": 6 + ln, "base": 2 + base, "step": step, "div": 1 + div, "mod": 300 + m})(
        *_ent(idx, st, 14, 5, 4, 6, 600)),
    cites=("ISO C11 6.8.5", "SEI CERT INT30-C"))


# --------------------------------------------------------------------------- #
# poly_hash -- rolling polynomial (Horner) hash, bounded mod                    #
# --------------------------------------------------------------------------- #
# Horner-evaluate a LEN-long derived digit string under base PRIME modulo MOD:
# h = (h * PRIME + digit) % MOD at each step. PRIME and digit are both small so
# h*PRIME stays small*small (h < MOD < ~1000, PRIME < 100).
def _poly_hash_emit(st, iv, ov, p):
    b = (f"    {{ int seed_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int h_{st} = 0;\n"
         f"      for (int i_{st} = 0; i_{st} < {p['len']}; ++i_{st}) {{\n"
         f"          int d_{st} = (seed_{st} + i_{st} * {p['step']}) %% 10;\n"
         f"          h_{st} = (h_{st} * {p['prime']} + d_{st} + 1) %% {p['hmod']};\n"
         f"      }}\n"
         f"      {ov} = h_{st}; }}\n") % ()
    return ("", b)


def _poly_hash_oracle(v, p):
    seed = ((v % p['mod']) + p['mod']) % p['mod']
    h = 0
    for i in range(p['len']):
        d = (seed + i * p['step']) % 10
        h = (h * p['prime'] + d + 1) % p['hmod']
    return h


poly_hash = Primitive(
    name="poly_hash", kind="unbounded", max_complexity=6,
    emit_c=_poly_hash_emit, oracle=_poly_hash_oracle,
    out_bound=lambda b, p: p['hmod'] - 1,
    params_for=lambda idx, st: (lambda ln, prime, step, hm, m: {
        "len": 5 + ln, "prime": 7 + prime, "step": step, "hmod": 97 + hm, "mod": 250 + m})(
        *_ent(idx, st, 11, 24, 6, 400, 500)),
    cites=("ISO C11 6.5.5", "SEI CERT INT30-C"))


# --------------------------------------------------------------------------- #
# xor_fold -- rotating XOR/add fold over a derived byte sequence, mask to byte  #
# --------------------------------------------------------------------------- #
# Fold a LEN-long derived byte stream into an 8-bit accumulator with a rotating
# XOR then add-of-small, masking to a byte each step. Every operand is < 256 so
# no value ever leaves the byte range; output is a single byte in [0,255].
def _xor_fold_emit(st, iv, ov, p):
    b = (f"    {{ int seed_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int acc_{st} = {p['init']};\n"
         f"      for (int i_{st} = 0; i_{st} < {p['len']}; ++i_{st}) {{\n"
         f"          int byte_{st} = (seed_{st} + i_{st} * {p['step']}) %% 256;\n"
         f"          acc_{st} = (acc_{st} ^ byte_{st}) & 255;\n"
         f"          acc_{st} = (acc_{st} + {p['add']}) & 255;\n"
         f"      }}\n"
         f"      {ov} = acc_{st}; }}\n") % ()
    return ("", b)


def _xor_fold_oracle(v, p):
    seed = ((v % p['mod']) + p['mod']) % p['mod']
    acc = p['init']
    for i in range(p['len']):
        byte = (seed + i * p['step']) % 256
        acc = (acc ^ byte) & 255
        acc = (acc + p['add']) & 255
    return acc


xor_fold = Primitive(
    name="xor_fold", kind="unbounded", max_complexity=6,
    emit_c=_xor_fold_emit, oracle=_xor_fold_oracle,
    out_bound=lambda b, p: 255,
    params_for=lambda idx, st: (lambda ln, init, step, add, m: {
        "len": 4 + ln, "init": init, "step": step, "add": add, "mod": 200 + m})(
        *_ent(idx, st, 13, 200, 30, 60, 600)),
    cites=("ISO C11 6.5.11", "SEI CERT INT30-C"))


PRIMS = [caesar_sum, rle_pairs, poly_hash, xor_fold]
