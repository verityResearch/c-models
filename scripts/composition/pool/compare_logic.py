"""compare_logic pool: comparison/threshold/saturation primitives.

Each primitive reduces the incoming int carry into a small range FIRST, then performs
bounded comparison logic, and emits an output in [0, out_bound] for a compile-time
constant out_bound. The Python oracle mirrors the emitted C bit-for-bit (floored modulo
and integer ``//`` so C truncation/wraparound can never diverge from Python bignum).

Diversity theme: saturation, sign/ordinal classification, threshold counting over a
built array, and clamp-into-band (clamping vs wrapping) variants.
"""
from composition.primitives import Primitive


def _ent(idx, st, *mods):
    """A small deterministic int from (idx, stage), reduced into each modulus given.

    Replicated from composition.primitives so this module is self-contained (the base
    module does not export it)."""
    base = (idx * 2654435761 + st * 40503 + 12345) & 0x7FFFFFFF
    return [1 + (base % m) for m in mods]


# --------------------------------------------------------------------------- #
# saturating_add: bounded add that saturates at a compile-time cap            #
# --------------------------------------------------------------------------- #
def _sat_add_emit(st, iv, ov, p):
    b = (f"    {{ int v_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int s_{st} = v_{st} + {p['add']};\n"
         f"      if (s_{st} > {p['cap']}) s_{st} = {p['cap']};\n"
         f"      {ov} = s_{st}; }}\n") % ()
    return ("", b)


def _sat_add_oracle(v, p):
    x = ((v % p['mod']) + p['mod']) % p['mod']
    s = x + p['add']
    if s > p['cap']:
        s = p['cap']
    return s


# v in [0, mod-1], add in [1, mod], so s in [add, mod-1+add]; cap < that range top so
# saturation actually fires for some inputs. Output is in [0, cap].
saturating_add = Primitive(
    name="saturating_add", kind="capped", max_complexity=1,
    emit_c=_sat_add_emit, oracle=_sat_add_oracle,
    out_bound=lambda b, p: p['cap'],
    params_for=lambda idx, st: (lambda mod, add, capspan: {
        "mod": 40 + mod, "add": 1 + add, "cap": 20 + capspan})(*_ent(idx, st, 60, 30, 40)),
    cites=("ISO C11 6.5.6", "SEI CERT INT30-C"))


# --------------------------------------------------------------------------- #
# sign_classify: ordinal classify vs a midpoint into {0,1,2}                   #
# --------------------------------------------------------------------------- #
def _sign_classify_emit(st, iv, ov, p):
    b = (f"    {{ int v_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int d_{st} = v_{st} - {p['mid']};\n"
         f"      int r_{st};\n"
         f"      if (d_{st} < 0) r_{st} = 0;\n"
         f"      else if (d_{st} == 0) r_{st} = 1;\n"
         f"      else r_{st} = 2;\n"
         f"      {ov} = r_{st}; }}\n") % ()
    return ("", b)


def _sign_classify_oracle(v, p):
    x = ((v % p['mod']) + p['mod']) % p['mod']
    d = x - p['mid']
    if d < 0:
        return 0
    if d == 0:
        return 1
    return 2


# Classifies (v - mid) into below/equal/above -> {0,1,2}. mid is inside [0, mod-1] so all
# three outcomes are reachable. Output is in [0, 2].
# Per sp T02:09Z 12th-pass dedup: sibling sign_classify_pivot lives at
# arith_extra.py with different parameter contract (`pivot` not `mid`); renamed
# to disambiguate at the pool level (audit-trail + random.choice weight).
sign_classify_mid = Primitive(
    name="sign_classify_mid", kind="capped", max_complexity=1,
    emit_c=_sign_classify_emit, oracle=_sign_classify_oracle,
    out_bound=lambda b, p: 2,
    params_for=lambda idx, st: (lambda mod, midf: {
        "mod": 50 + mod, "mid": midf})(*_ent(idx, st, 80, 40)),
    cites=("ISO C11 6.5.8",))


# --------------------------------------------------------------------------- #
# threshold_count: build a small array from v, count entries above a threshold #
# --------------------------------------------------------------------------- #
def _threshold_count_emit(st, iv, ov, p):
    b = (f"    {{ int base_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int buf_{st}[{p['n']}];\n"
         f"      for (int i_{st} = 0; i_{st} < {p['n']}; ++i_{st})\n"
         f"          buf_{st}[i_{st}] = (base_{st} + i_{st} * {p['step']}) %% {p['mod']};\n"
         f"      int cnt_{st} = 0;\n"
         f"      for (int i_{st} = 0; i_{st} < {p['n']}; ++i_{st})\n"
         f"          if (buf_{st}[i_{st}] >= {p['thr']}) ++cnt_{st};\n"
         f"      {ov} = cnt_{st}; }}\n") % ()
    return ("", b)


def _threshold_count_oracle(v, p):
    base = ((v % p['mod']) + p['mod']) % p['mod']
    buf = [(base + i * p['step']) % p['mod'] for i in range(p['n'])]
    return sum(1 for x in buf if x >= p['thr'])


# Builds an n-element array buf[i] = (base + i*step) % mod, counts entries >= thr. step and
# base are small (each < mod < ~1000), so i*step is small*small. Output is in [0, n].
threshold_count = Primitive(
    name="threshold_count", kind="unbounded", max_complexity=9,
    emit_c=_threshold_count_emit, oracle=_threshold_count_oracle,
    out_bound=lambda b, p: p['n'],
    params_for=lambda idx, st: (lambda n, step, mod, thrf: {
        "n": 5 + n, "step": 1 + step, "mod": 40 + mod, "thr": thrf})(
            *_ent(idx, st, 10, 9, 50, 30)),
    cites=("ISO C11 6.8.5", "SEI CERT ARR30-C"))


# --------------------------------------------------------------------------- #
# clamp_band: clamp into a [lo, hi] band (hard-clamp variant)                  #
# --------------------------------------------------------------------------- #
def _clamp_band_emit(st, iv, ov, p):
    b = (f"    {{ int v_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int lo_{st} = {p['lo']};\n"
         f"      int hi_{st} = {p['hi']};\n"
         f"      int r_{st} = v_{st} < lo_{st} ? lo_{st} : (v_{st} > hi_{st} ? hi_{st} : v_{st});\n"
         f"      {ov} = r_{st}; }}\n") % ()
    return ("", b)


def _clamp_band_oracle(v, p):
    x = ((v % p['mod']) + p['mod']) % p['mod']
    if x < p['lo']:
        return p['lo']
    if x > p['hi']:
        return p['hi']
    return x


# Ternary hard-clamp into [lo, hi]. Distinct from base ``clamp`` by using nested ?: and an
# independent param schedule. Output is in [0, hi].
clamp_band = Primitive(
    name="clamp_band", kind="capped", max_complexity=1,
    emit_c=_clamp_band_emit, oracle=_clamp_band_oracle,
    out_bound=lambda b, p: p['hi'],
    params_for=lambda idx, st: (lambda lo, span, mod: {
        "lo": 5 + lo, "hi": 5 + lo + span, "mod": 60 + mod})(*_ent(idx, st, 25, 30, 50)),
    cites=("SEI CERT INT30-C",))


# --------------------------------------------------------------------------- #
# wrap_band: fold value into a band of fixed width (wrap variant of clamp)     #
# --------------------------------------------------------------------------- #
def _wrap_band_emit(st, iv, ov, p):
    b = (f"    {{ int v_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      int w_{st} = {p['width']};\n"
         f"      int r_{st} = {p['lo']} + (v_{st} %% w_{st});\n"
         f"      {ov} = r_{st}; }}\n") % ()
    return ("", b)


def _wrap_band_oracle(v, p):
    x = ((v % p['mod']) + p['mod']) % p['mod']
    return p['lo'] + (x % p['width'])


# Wraps v into [lo, lo+width-1] via modulo (the cyclic counterpart of clamp_band). v >= 0
# and width >= 1, so C ``%%`` is well-defined and matches Python ``%``. Output is in
# [0, lo + width - 1].
wrap_band = Primitive(
    name="wrap_band", kind="capped", max_complexity=1,
    emit_c=_wrap_band_emit, oracle=_wrap_band_oracle,
    out_bound=lambda b, p: p['lo'] + p['width'] - 1,
    params_for=lambda idx, st: (lambda lo, width, mod: {
        "lo": 3 + lo, "width": 2 + width, "mod": 60 + mod})(*_ent(idx, st, 20, 25, 50)),
    cites=("ISO C11 6.5.5", "SEI CERT INT30-C"))


PRIMS = [saturating_add, sign_classify_mid, threshold_count, clamp_band, wrap_band]
