"""Candidate-template family for strict-C generator, COMPLEXITY-TIERED.

Topic: Standard Library & Numerics: memmove vs memcpy and overlapping-region rules

Four structurally DISTINCT skeletons (not just different constants), all on-topic
for the overlapping-region rule -- every tier performs an in-place transform of a
byte buffer whose source and destination regions OVERLAP, which is well defined
only with memmove (ISO C11 7.24.2.2) and undefined with memcpy (7.24.2.1):

  complexity 0 -- baseline: build a seed-dependent byte ramp, do ONE in-place
                  overlapping left-shift with memmove, zero-fill the vacated tail,
                  and return the byte sum modulo 256. Compact multi-step routine.
  complexity 1 -- + a pre-processing FILTER stage: first compact the buffer in
                  place (drop bytes divisible by 3) using overlapping memmove of
                  the surviving suffix, THEN do the overlapping left-shift, then
                  the modular checksum. Two overlapping-memmove passes + helper.
  complexity 2 -- a richer transform folding in a SECOND computed quantity: do a
                  block ROTATE-left (an overlapping memmove plus a disjoint save/
                  restore of the head block) and ALSO accumulate a position-
                  weighted digest, combining both into the result. Extra helper.
  complexity 3 -- heap variant + two passes: malloc the working buffer, build it,
                  run a recursive overlapping "ripple" (each level memmoves the
                  shrinking overlapping tail), then a second pass digests the
                  result; free on every path. Most elaborate (heap + recursion).

Every level: self-complete warning-clean ISO C11 (only bare <angle-bracket>
includes; own helpers), entry fn f_{idx}(int seed) returning a scalar int,
discriminating (>=3 asserts over distinct seeds with >=2 distinct expected values
from a Python oracle that EXACTLY mirrors the C byte-for-byte), F6-overflow-safe
(every byte in [0,256) and every running sum reduced mod 256 so nothing can
overflow), and every malloc is freed (no ASan leak). Deterministic in idx;
structure/constants vary by idx so bodies are globally unique.

NOTE on implementation: the C source is assembled by plain string concatenation
with explicit str(...) interpolation -- the printf-style ``%`` operator is NEVER
applied to a code string, so literal C ``%`` operators stay single and need no
escaping. This is what keeps every tier warning-clean.
"""


def family_topic_27(idx, complexity=0):
    """Return a verified strict-C quadruplet for the memmove-overlap family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex.
    """
    topic = ("Standard Library & Numerics: memmove vs memcpy and "
             "overlapping-region rules")
    complexity = max(0, min(int(complexity), 3))
    fn = "f_" + str(idx)

    if complexity == 0:
        return _level0(idx, fn, topic)
    if complexity == 1:
        return _level1(idx, fn, topic)
    if complexity == 2:
        return _level2(idx, fn, topic)
    return _level3(idx, fn, topic)


# Seeds the discriminating testbench asserts on (>=2 distinct expected values).
_SEEDS = [3, 17, 42, 8, 100]


# --------------------------------------------------------------------------- #
# Shared oracle helper: the seed-dependent byte ramp every tier starts from.  #
# Mirrors the C exactly: buf[i] = ((seed % 13) + base + i*step) % 13 (< 13).   #
# --------------------------------------------------------------------------- #
def _ramp(seed, n, base, step):
    s = ((seed % 13) + 13) % 13      # floored modulo so negative seeds agree
    return [(s + base + i * step) % 13 for i in range(n)]


def _topic_27_params(idx, complexity):
    """Return tier constants shared by C rendering and the Python oracle."""
    complexity = max(0, min(int(complexity), 3))
    base = idx % 7
    step = 1 + (idx % 4)
    if complexity == 0:
        return 8 + (idx % 5), 1 + (idx % 3), 0, base, step
    if complexity == 1:
        return 9 + (idx % 5), 1 + (idx % 3), 0, base, step
    if complexity == 2:
        return 10 + (idx % 4), 1 + (idx % 4), 0, base, step
    return 10 + (idx % 5), 1 + (idx % 2), 2 + (idx % 3), base, step


def _oracle_topic_27(seed, idx, complexity=0):
    """Mirror the selected overlapping-region transform exactly."""
    complexity = max(0, min(int(complexity), 3))
    n, amount, levels, base, step = _topic_27_params(idx, complexity)
    buf = _ramp(seed, n, base, step)

    if complexity == 0:
        return sum(buf[amount:] + [0] * amount) % 256

    if complexity == 1:
        i = 0
        live = n
        while i < live:
            if buf[i] % 3 == 0:
                buf[i:live - 1] = buf[i + 1:live]
                live -= 1
            else:
                i += 1
        buf = buf[:live]
        if live > amount:
            buf = buf[amount:] + [0] * amount
        else:
            buf = [0] * live
        return sum(buf) % 256

    if complexity == 2:
        buf = buf[amount:] + buf[:amount]
        plain = sum(buf) % 256
        digest = sum((i + 1) * value for i, value in enumerate(buf)) % 256
        return (plain + digest) % 256

    def ripple(off, remaining):
        if remaining == 0 or off >= n:
            return
        count = n - off - amount
        if count > 0:
            buf[off:off + count] = buf[off + amount:n]
            buf[off + count:n] = [0] * (n - off - count)
        else:
            buf[off:n] = [0] * (n - off)
        ripple(off + amount, remaining - 1)

    ripple(0, levels)
    return sum((i % 5 + 1) * value for i, value in enumerate(buf)) % 256


def _ramp_c(base, step):
    """C snippet filling buf[i] from the seed (mirrors _ramp byte-for-byte)."""
    return (
        "        buf[i] = (unsigned char)(((((unsigned)(seed % 13) + 13u) % 13u) + "
        + str(base) + "u + (unsigned)i * " + str(step) + "u) % 13u);\n"
    )


# --------------------------------------------------------------------------- #
# Level 0 -- baseline: one overlapping left-shift via memmove, modular sum.   #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, topic):
    n = 8 + (idx % 5)            # 8..12
    shift = 1 + (idx % 3)        # 1..3
    base = idx % 7
    step = 1 + (idx % 4)         # 1..4
    N, S = str(n), str(shift)

    exps = [_oracle_topic_27(s, idx, 0) for s in _SEEDS]

    code = (
        "#include <string.h>\n"
        "#include <stddef.h>\n\n"
        "int " + fn + "(int seed) {\n"
        "    unsigned char buf[" + N + "];\n"
        "    for (size_t i = 0; i < " + N + "u; ++i) {\n"
        + _ramp_c(base, step) +
        "    }\n"
        "    /* In-place left shift by " + S + ": the source region buf+" + S + " and the\n"
        "       destination buf overlap, so memmove is mandatory -- memcpy would\n"
        "       be undefined behaviour here (ISO C11 7.24.2.1 vs 7.24.2.2). */\n"
        "    memmove(buf, buf + " + S + ", (size_t)(" + N + " - " + S + "));\n"
        "    memset(buf + (" + N + " - " + S + "), 0, (size_t)" + S + ");\n"
        "    unsigned sum = 0u;\n"
        "    for (size_t i = 0; i < " + N + "u; ++i) {\n"
        "        sum = (sum + buf[i]) % 256u;\n"
        "    }\n"
        "    return (int)sum;\n"
        "}\n"
    )
    reasoning = (
        "f_" + str(idx) + " builds a " + N + "-byte ramp buf[i]=((seed%13)+" + str(base) + "+i*"
        + str(step) + ")%13 (so every byte is < 13) and performs ONE in-place left shift by " + S
        + ". Because the source buf+" + S + " and destination buf overlap, ISO C11 7.24.2.2 requires "
        "memmove -- it copies as if through a temporary so overlap is well defined -- whereas memcpy "
        "(7.24.2.1) leaves the result undefined for overlapping objects (SEI CERT EXP43-C / MEM31-C on "
        "aliased copies). The vacated " + S + " tail byte(s) are zeroed, and the checksum is accumulated "
        "modulo 256 at every step, so per SEI CERT INT30-C/INT32-C no overflow can occur. Distinct "
        "seeds yield distinct ramps and thus distinct checksums, so the testbench discriminates against "
        "any constant-return stub."
    )
    instruction = (
        "Implement int " + fn + "(int seed): build a " + N + "-byte buffer buf[i]=((seed%13)+"
        + str(base) + "+i*" + str(step) + ")%13, left-shift it in place by " + S + " using memmove over "
        "the OVERLAPPING source/destination regions (memcpy would be undefined behaviour), zero-fill "
        "the vacated tail, and return the sum of the bytes modulo 256."
    )
    return _pack(fn, code, reasoning, instruction, topic, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- pre-filter compaction (overlapping memmove) THEN left-shift.     #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, topic):
    n = 9 + (idx % 5)            # 9..13
    shift = 1 + (idx % 3)        # 1..3
    base = idx % 7
    step = 1 + (idx % 4)         # 1..4
    N, S, I = str(n), str(shift), str(idx)

    exps = [_oracle_topic_27(s, idx, 1) for s in _SEEDS]

    code = (
        "#include <string.h>\n"
        "#include <stddef.h>\n\n"
        "/* Drop bytes divisible by 3 in place, memmove-ing the surviving suffix\n"
        "   left over each removed byte (overlapping source/dest -> memmove). */\n"
        "static size_t compact_" + I + "(unsigned char *a, size_t n) {\n"
        "    size_t i = 0;\n"
        "    size_t m = n;\n"
        "    while (i < m) {\n"
        "        if (a[i] % 3u == 0u) {\n"
        "            memmove(a + i, a + i + 1, (size_t)(m - i - 1));\n"
        "            --m;\n"
        "        } else {\n"
        "            ++i;\n"
        "        }\n"
        "    }\n"
        "    return m;\n"
        "}\n\n"
        "int " + fn + "(int seed) {\n"
        "    unsigned char buf[" + N + "];\n"
        "    for (size_t i = 0; i < " + N + "u; ++i) {\n"
        + _ramp_c(base, step) +
        "    }\n"
        "    /* Stage 1: in-place compaction via overlapping memmove passes. */\n"
        "    size_t m = compact_" + I + "(buf, " + N + "u);\n"
        "    /* Stage 2: overlapping left-shift of the compacted region by " + S + ". */\n"
        "    if (m > " + S + "u) {\n"
        "        memmove(buf, buf + " + S + ", (size_t)(m - " + S + "));\n"
        "        memset(buf + (m - " + S + "), 0, (size_t)" + S + ");\n"
        "    } else {\n"
        "        memset(buf, 0, m);\n"
        "    }\n"
        "    unsigned sum = 0u;\n"
        "    for (size_t i = 0; i < m; ++i) {\n"
        "        sum = (sum + buf[i]) % 256u;\n"
        "    }\n"
        "    return (int)sum;\n"
        "}\n"
    )
    reasoning = (
        "f_" + I + " runs a two-stage in-place pipeline on a " + N + "-byte ramp buf[i]=((seed%13)+"
        + str(base) + "+i*" + str(step) + ")%13 (every byte < 13). Stage 1 (compact) drops each byte "
        "divisible by 3 by memmove-ing the surviving suffix left over it; source a+i+1 and destination "
        "a+i overlap, so ISO C11 7.24.2.2 mandates memmove (memcpy would be undefined per 7.24.2.1, cf. "
        "SEI CERT EXP43-C/MEM31-C). Stage 2 left-shifts the compacted prefix by " + S + " with another "
        "overlapping memmove, zero-filling the tail. The checksum is reduced modulo 256 at each step so "
        "per SEI CERT INT30-C/INT32-C nothing overflows. Distinct seeds yield distinct survivors and "
        "thus distinct checksums, so the testbench discriminates against any constant-return stub."
    )
    instruction = (
        "Implement int " + fn + "(int seed): build a " + N + "-byte buffer buf[i]=((seed%13)+"
        + str(base) + "+i*" + str(step) + ")%13, first compact it in place by removing bytes divisible "
        "by 3 (memmove the overlapping survivor suffix left), then left-shift the remaining bytes by "
        + S + " using memmove over the overlapping regions, zero-fill the vacated tail, and return the "
        "sum of the live bytes modulo 256."
    )
    return _pack(fn, code, reasoning, instruction, topic, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- block rotate via overlapping memmove + position-weighted digest. #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, topic):
    n = 10 + (idx % 4)          # 10..13
    rot = 1 + (idx % 4)         # 1..4 (rotate-left amount, < n)
    base = idx % 7
    step = 1 + (idx % 4)        # 1..4
    N, R, I = str(n), str(rot), str(idx)

    exps = [_oracle_topic_27(s, idx, 2) for s in _SEEDS]

    code = (
        "#include <string.h>\n"
        "#include <stddef.h>\n\n"
        "/* Position-weighted digest of n bytes, accumulated modulo 256. */\n"
        "static int digest_" + I + "(const unsigned char *a, size_t n) {\n"
        "    unsigned d = 0u;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        d = (d + (unsigned)(i + 1u) * a[i]) % 256u;\n"
        "    }\n"
        "    return (int)d;\n"
        "}\n\n"
        "int " + fn + "(int seed) {\n"
        "    unsigned char buf[" + N + "];\n"
        "    for (size_t i = 0; i < " + N + "u; ++i) {\n"
        + _ramp_c(base, step) +
        "    }\n"
        "    /* Block rotate-left by " + R + ". Save the head block, then memmove the tail\n"
        "       left over the OVERLAPPING region (memcpy would be UB per ISO C11\n"
        "       7.24.2.1; memmove is well defined per 7.24.2.2), then restore the\n"
        "       saved head into the vacated tail (disjoint, so memcpy is fine). */\n"
        "    unsigned char head[" + R + "];\n"
        "    memcpy(head, buf, (size_t)" + R + ");\n"
        "    memmove(buf, buf + " + R + ", (size_t)(" + N + " - " + R + "));\n"
        "    memcpy(buf + (" + N + " - " + R + "), head, (size_t)" + R + ");\n"
        "    unsigned plain = 0u;\n"
        "    for (size_t i = 0; i < " + N + "u; ++i) plain = (plain + buf[i]) % 256u;\n"
        "    int dig = digest_" + I + "(buf, " + N + "u);\n"
        "    return (int)((plain + (unsigned)dig) % 256u);\n"
        "}\n"
    )
    reasoning = (
        "f_" + I + " builds a " + N + "-byte ramp buf[i]=((seed%13)+" + str(base) + "+i*" + str(step)
        + ")%13 (every byte < 13) and block-rotates it left by " + R + ": it saves the head block, then "
        "memmoves the tail buf+" + R + " down to buf over the OVERLAPPING region -- ISO C11 7.24.2.2 "
        "makes memmove well defined for overlap while memcpy (7.24.2.1) is undefined (SEI CERT "
        "EXP43-C/MEM31-C) -- and finally memcpys the saved head into the now-DISJOINT vacated tail. It "
        "then folds in a SECOND quantity, a position-weighted digest sum((i+1)*buf[i]), combining it "
        "with the plain byte sum. Every accumulation is reduced modulo 256 and the weight (i+1)<=" + N
        + " times a byte < 13 stays tiny, so per SEI CERT INT30-C/INT32-C no overflow occurs. Distinct "
        "seeds yield distinct rotations and digests and thus distinct results, so the testbench "
        "discriminates against any constant-return stub."
    )
    instruction = (
        "Implement int " + fn + "(int seed): build a " + N + "-byte buffer buf[i]=((seed%13)+"
        + str(base) + "+i*" + str(step) + ")%13, rotate it left by " + R + " (save the head, memmove "
        "the overlapping tail down, restore the head at the end), then return (sum of the bytes + a "
        "position-weighted digest sum((i+1)*buf[i])) all taken modulo 256."
    )
    return _pack(fn, code, reasoning, instruction, topic, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- heap buffer + recursive overlapping "ripple" + second digest.    #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, topic):
    n = 10 + (idx % 5)          # 10..14
    shift = 1 + (idx % 2)       # 1..2 (per-level overlapping shift)
    levels = 2 + (idx % 3)      # 2..4 recursion depth
    base = idx % 7
    step = 1 + (idx % 4)        # 1..4
    N, S, L, I = str(n), str(shift), str(levels), str(idx)

    exps = [_oracle_topic_27(s, idx, 3) for s in _SEEDS]

    code = (
        "#include <string.h>\n"
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "/* Recursive overlapping ripple: at each level, left-shift the suffix at\n"
        "   offset `off` by SHIFT over the OVERLAPPING source/dest (memmove required\n"
        "   per ISO C11 7.24.2.2; memcpy would be UB per 7.24.2.1), zero its tail,\n"
        "   then recurse on the shrinking window. */\n"
        "static void ripple_" + I + "(unsigned char *a, size_t n, size_t off, int lvl) {\n"
        "    if (lvl == 0 || off >= n) return;\n"
        "    if (n - off > " + S + "u) {\n"
        "        size_t cnt = (n - off) - " + S + "u;\n"
        "        memmove(a + off, a + off + " + S + ", cnt);\n"
        "        memset(a + off + cnt, 0, (size_t)" + S + ");\n"
        "    } else {\n"
        "        memset(a + off, 0, n - off);\n"
        "    }\n"
        "    ripple_" + I + "(a, n, off + " + S + "u, lvl - 1);\n"
        "}\n\n"
        "/* Second pass: position-weighted digest, accumulated modulo 256. */\n"
        "static int digest_" + I + "(const unsigned char *a, size_t n) {\n"
        "    unsigned d = 0u;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        d = (d + (unsigned)(i % 5u + 1u) * a[i]) % 256u;\n"
        "    }\n"
        "    return (int)d;\n"
        "}\n\n"
        "int " + fn + "(int seed) {\n"
        "    size_t n = " + N + "u;\n"
        "    unsigned char *buf = malloc(n);\n"
        "    if (buf == NULL) return -1;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _ramp_c(base, step) +
        "    }\n"
        "    ripple_" + I + "(buf, n, 0, " + L + ");\n"
        "    int result = digest_" + I + "(buf, n);\n"
        "    free(buf);\n"
        "    return result;\n"
        "}\n"
    )
    reasoning = (
        "f_" + I + " malloc's a " + N + "-byte buffer, fills it with the ramp buf[i]=((seed%13)+"
        + str(base) + "+i*" + str(step) + ")%13 (every byte < 13), then runs a RECURSIVE overlapping "
        "ripple for " + L + " levels: each level left-shifts the suffix at the current offset by " + S
        + " using memmove over the OVERLAPPING source/destination -- ISO C11 7.24.2.2 makes this well "
        "defined while memcpy (7.24.2.1) is undefined on overlap (SEI CERT EXP43-C/MEM31-C) -- "
        "zero-fills the freed tail, and recurses on the shrinking window. A second pass computes a "
        "position-weighted digest sum((i%5+1)*buf[i]) reduced modulo 256, where the weight <= 5 times a "
        "byte < 13 keeps every intermediate tiny, so per SEI CERT INT30-C/INT32-C no overflow occurs. "
        "The heap buffer is freed on every path (including the OOM early return) per SEI CERT MEM31-C, "
        "so there is no leak. Distinct seeds yield distinct ripples and digests and thus distinct "
        "results, so the testbench discriminates against any constant-return stub."
    )
    instruction = (
        "Implement int " + fn + "(int seed): malloc a " + N + "-byte buffer buf[i]=((seed%13)+"
        + str(base) + "+i*" + str(step) + ")%13, run a recursive ripple of " + L + " levels where each "
        "level left-shifts the current suffix by " + S + " using memmove over the overlapping regions "
        "and zero-fills its tail, then return a position-weighted digest sum((i%5+1)*buf[i]) modulo "
        "256; free the buffer before returning."
    )
    return _pack(fn, code, reasoning, instruction, topic, exps)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly. f_{idx}(int seed) is asserted on several seeds   #
# whose expected values include >=2 distinct ints, so a constant-return stub   #
# fails the testbench (gate's distinct-output adequacy check).                 #
# --------------------------------------------------------------------------- #
def _pack(fn, code, reasoning, instruction, topic, exps):
    asserts = "\n".join(
        "    assert(" + fn + "(" + str(s) + ") == " + str(e) + ");"
        for s, e in zip(_SEEDS, exps)
    )
    testbench = (
        "#include <assert.h>\n"
        "int " + fn + "(int seed);\n"
        "int main(void) {\n" + asserts + "\n    return 0;\n}\n"
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": topic,
    }


def gen_topic_27_tests(idx, complexity=0):
    """Spec-derived seeds spanning overlapping-region transforms."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_27(seed, idx, complexity),
            discriminates_because=f"memmove-overlap-seed:{seed}",
        )
        for seed in _SEEDS
    ]


family_topic_27.gen_tests = gen_topic_27_tests


def gen_topic_27_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for overlapping-region outputs."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    sample_inputs = tuple(_SEEDS)
    positive_quad = family_topic_27(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_27(seed, idx, complexity),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_27.gen_negatives = gen_topic_27_negatives
