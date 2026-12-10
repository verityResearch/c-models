"""string_ops pool: decimal-string primitives for the composition generator.

Each primitive FIRST reduces the incoming int carry into a small range, renders it
as a decimal string (into a stage-local stack buffer via the standard library
``%d`` conversion), then walks that string. The wire type stays scalar ``int``:
input is the carry, output is a small count / checksum bounded by a compile-time
constant. Every local/helper name is suffixed with ``stage`` so two instances of
the same primitive composed back-to-back never collide.

Safety contract obeyed by all primitives here:
  * reduce ``v = ((v %% MOD) + MOD) %% MOD`` with MOD < ~1000 BEFORE rendering;
  * the rendered string is at most 4 chars (MOD < 1000 -> at most 3 digits, plus a
    guaranteed-nonnegative value so no sign char), so the fixed-size buffers and the
    walk bounds are compile-time safe (SEI CERT STR31-C);
  * outputs are counts (<= number of digits) or a mod result (<= mod-1) -- small
    compile-time constants.

The Python oracle mirrors each emitter bit-for-bit using ``str(reduced_value)`` --
which is exactly what C's ``snprintf(.., "%%d", v)`` produces for a nonnegative int.
"""
from composition.primitives import Primitive


def _ent(idx, st, *mods):
    """A small deterministic int from (idx, stage), reduced into each modulus given.

    Mirrors ``composition.primitives._ent`` so this module is self-contained."""
    base = (idx * 2654435761 + st * 40503 + 12345) & 0x7FFFFFFF
    return [1 + (base % m) for m in mods]


# A reduced value v in [0, MOD) with MOD < 1000 renders to at most 3 chars; +1 for
# the NUL terminator snprintf writes. Used by every emitter below.
_BUF = 8  # comfortably covers 3 digits + NUL with strict-overrun headroom.


# --------------------------------------------------------------------------- #
# count a chosen digit char                                                    #
# --------------------------------------------------------------------------- #
def _count_digit_char_emit(st, iv, ov, p):
    b = (f"    {{ int rv_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      char buf_{st}[{_BUF}];\n"
         f"      int len_{st} = snprintf(buf_{st}, sizeof buf_{st}, \"%%d\", rv_{st});\n"
         f"      int cnt_{st} = 0;\n"
         f"      for (int i_{st} = 0; i_{st} < len_{st}; ++i_{st}) {{\n"
         f"          if (buf_{st}[i_{st}] == '0' + {p['digit']}) ++cnt_{st};\n"
         f"      }}\n"
         f"      {ov} = cnt_{st}; }}\n") % ()
    return ("#include <stdio.h>\n", b)


def _count_digit_char_oracle(v, p):
    rv = ((v % p['mod']) + p['mod']) % p['mod']
    return str(rv).count(str(p['digit']))


count_digit_char = Primitive(
    name="count_digit_char", kind="unbounded", max_complexity=4,
    emit_c=_count_digit_char_emit, oracle=_count_digit_char_oracle,
    # a value < 1000 renders to <= 3 chars, so the count is <= 3.
    out_bound=lambda b, p: 3,
    params_for=lambda idx, st: (lambda d, m: {"digit": d % 10, "mod": 100 + m})(
        *_ent(idx, st, 10, 900)),
    cites=("ISO C11 7.21.6.5", "SEI CERT STR31-C"))


# --------------------------------------------------------------------------- #
# count 'high' digits (digit char value >= threshold)                          #
# --------------------------------------------------------------------------- #
def _count_high_digits_emit(st, iv, ov, p):
    b = (f"    {{ int rv_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      char buf_{st}[{_BUF}];\n"
         f"      int len_{st} = snprintf(buf_{st}, sizeof buf_{st}, \"%%d\", rv_{st});\n"
         f"      int cnt_{st} = 0;\n"
         f"      for (int i_{st} = 0; i_{st} < len_{st}; ++i_{st}) {{\n"
         f"          if (buf_{st}[i_{st}] - '0' >= {p['thr']}) ++cnt_{st};\n"
         f"      }}\n"
         f"      {ov} = cnt_{st}; }}\n") % ()
    return ("#include <stdio.h>\n", b)


def _count_high_digits_oracle(v, p):
    rv = ((v % p['mod']) + p['mod']) % p['mod']
    return sum(1 for c in str(rv) if (ord(c) - ord('0')) >= p['thr'])


count_high_digits = Primitive(
    name="count_high_digits", kind="unbounded", max_complexity=4,
    emit_c=_count_high_digits_emit, oracle=_count_high_digits_oracle,
    out_bound=lambda b, p: 3,
    params_for=lambda idx, st: (lambda t, m: {"thr": 5 + (t % 4), "mod": 100 + m})(
        *_ent(idx, st, 4, 900)),
    cites=("ISO C11 7.21.6.5", "SEI CERT STR31-C"))


# --------------------------------------------------------------------------- #
# longest run of equal chars                                                    #
# --------------------------------------------------------------------------- #
def _longest_equal_run_emit(st, iv, ov, p):
    b = (f"    {{ int rv_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      char buf_{st}[{_BUF}];\n"
         f"      int len_{st} = snprintf(buf_{st}, sizeof buf_{st}, \"%%d\", rv_{st});\n"
         f"      int best_{st} = (len_{st} > 0) ? 1 : 0;\n"
         f"      int run_{st} = best_{st};\n"
         f"      for (int i_{st} = 1; i_{st} < len_{st}; ++i_{st}) {{\n"
         f"          if (buf_{st}[i_{st}] == buf_{st}[i_{st} - 1]) ++run_{st};\n"
         f"          else run_{st} = 1;\n"
         f"          if (run_{st} > best_{st}) best_{st} = run_{st};\n"
         f"      }}\n"
         f"      {ov} = best_{st}; }}\n") % ()
    return ("#include <stdio.h>\n", b)


def _longest_equal_run_oracle(v, p):
    rv = ((v % p['mod']) + p['mod']) % p['mod']
    s = str(rv)
    best = 1 if len(s) > 0 else 0
    run = best
    for i in range(1, len(s)):
        if s[i] == s[i - 1]:
            run += 1
        else:
            run = 1
        if run > best:
            best = run
    return best


longest_equal_run = Primitive(
    name="longest_equal_run", kind="unbounded", max_complexity=4,
    emit_c=_longest_equal_run_emit, oracle=_longest_equal_run_oracle,
    # a value < 1000 renders to <= 3 chars, so the longest run is <= 3.
    out_bound=lambda b, p: 3,
    params_for=lambda idx, st: {"mod": 100 + _ent(idx, st, 900)[0]},
    cites=("ISO C11 7.21.6.5", "SEI CERT STR31-C"))


# --------------------------------------------------------------------------- #
# simple char checksum mod                                                      #
# --------------------------------------------------------------------------- #
def _char_checksum_mod_emit(st, iv, ov, p):
    b = (f"    {{ int rv_{st} = (({iv} %% {p['mod']}) + {p['mod']}) %% {p['mod']};\n"
         f"      char buf_{st}[{_BUF}];\n"
         f"      int len_{st} = snprintf(buf_{st}, sizeof buf_{st}, \"%%d\", rv_{st});\n"
         f"      int sum_{st} = 0;\n"
         f"      for (int i_{st} = 0; i_{st} < len_{st}; ++i_{st}) {{\n"
         f"          sum_{st} = (sum_{st} + (buf_{st}[i_{st}] - '0')) %% {p['k']};\n"
         f"      }}\n"
         f"      {ov} = sum_{st}; }}\n") % ()
    return ("#include <stdio.h>\n", b)


def _char_checksum_mod_oracle(v, p):
    rv = ((v % p['mod']) + p['mod']) % p['mod']
    s = 0
    for c in str(rv):
        s = (s + (ord(c) - ord('0'))) % p['k']
    return s


char_checksum_mod = Primitive(
    name="char_checksum_mod", kind="unbounded", max_complexity=4,
    emit_c=_char_checksum_mod_emit, oracle=_char_checksum_mod_oracle,
    out_bound=lambda b, p: p['k'] - 1,
    params_for=lambda idx, st: (lambda k, m: {"k": 2 + k, "mod": 100 + m})(
        *_ent(idx, st, 30, 900)),
    cites=("ISO C11 7.21.6.5", "SEI CERT INT30-C"))


PRIMS = [count_digit_char, count_high_digits, longest_equal_run, char_checksum_mod]
