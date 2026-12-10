"""Undefined-Behavior Cartography family: detecting out-of-bounds and
one-past-the-end pointer UB WITHOUT ever invoking it.

Complexity-tiered into four structurally DISTINCT skeletons (complexity 0..3,
clamped internally). Every tier builds a small bounded int buffer on the stack
or heap and *classifies* candidate index/offsets against the valid-access region
using integer arithmetic on the index only -- it never forms or dereferences an
invalid pointer. Per ISO C11 6.5.6 p8, a pointer one PAST the last element is
valid for comparison but must NOT be dereferenced; a pointer further out (or
before the first element) is itself UB to even form. Per SEI CERT ARR30-C the
index is bounds-checked BEFORE any pointer is formed.

  Level 0 -- baseline: a single stack array, classify ONE seed-derived offset
    into {in-bounds -> 100+element, one-past -> 1, out-of-bounds -> 2}, summing
    the live element only on the proven-in-bounds branch.
  Level 1 -- baseline + a pre-pass sweep: classify EVERY offset in the probe
    window [-1, n] with a helper, count how many fall in each region, and fold
    the counts plus the seed-offset classification into the result (a second
    helper + a filter/count pass).
  Level 2 -- a 2-D region map: build a {lo,hi,code} ValidRegion descriptor and a
    second computed quantity (the safe clamp of the offset to the last
    dereferenceable index) folded into the result alongside the classification
    (a richer struct + a second derived value).
  Level 3 -- heap buffer + a checked-iterator second pass: malloc the buffer,
    walk it with an explicit one-past-the-end sentinel pointer (formed, compared,
    never dereferenced), accumulate a bounded checksum over the live range, then
    classify the seed offset and fold the checksum in; every malloc is freed.

Every level: self-complete warning-clean ISO C11, entry fn f_{idx}(int off),
scalar int return, discriminating (>=4 asserts, >=2 distinct expected from a
Python oracle that EXACTLY mirrors the C), F6-overflow-safe (the raw offset is
mapped into the bounded probe window by floored modulo before use, array values
are small bounded constants, accumulators are kept modular), and every malloc is
freed (no ASan leak).
"""


def family_topic_37(idx, complexity=0):
    """Return a verified strict-C quadruplet for the UB-cartography family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    # Deterministic, small, bounded geometry varied by idx.
    n, arr = _topic_37_geometry(idx)

    if complexity == 0:
        return _level0(idx, fn, n, arr)
    if complexity == 1:
        return _level1(idx, fn, n, arr)
    if complexity == 2:
        return _level2(idx, fn, n, arr)
    return _level3(idx, fn, n, arr)


TOPIC = ("Undefined Behavior Cartography: Detecting out-of-bounds and "
         "one-past-the-end pointer UB")


def _map_off(raw, n):
    """Floored map of an UNBOUNDED raw offset into the probe window [-1, n].

    The window has (n + 2) positions (-1 .. n); we take a non-negative floored
    modulo so the Python oracle matches C's truncated `%` for ANY sign of `raw`
    (including INT_MAX from the F6 forced-edge audit), then shift by -1. This
    keeps the classified offset provably in [-1, n] -- no pointer is ever formed
    further out, and no arithmetic can overflow.
    """
    w = n + 2
    return (((raw % w) + w) % w) - 1


def _topic_37_geometry(idx):
    n = 3 + (idx % 5)
    base = 1 + (idx % 9)
    step = 1 + (idx % 3)
    return n, [base + step * i for i in range(n)]


def _topic_37_probes(n):
    """Inputs covering live, one-past, low-OOB, and wrap regions."""
    return (1, n, n + 1, 0, -1, 2 * (n + 2))


def _oracle_topic_37(raw, idx, complexity=0):
    """Tier-specific pointer-bounds oracle shared by every output path."""
    complexity = max(0, min(int(complexity), 3))
    n, arr = _topic_37_geometry(idx)
    off = _map_off(raw, n)
    if complexity == 0:
        if off < 0 or off > n:
            return 2
        if off == n:
            return 1
        return 100 + arr[off]
    if complexity == 1:
        if 0 <= off < n:
            return 100 + arr[off] + (n - 2)
        if off == n:
            return 1 + n
        return 3
    if complexity == 2:
        clamp = min(max(off, 0), n - 1)
        if 0 <= off < n:
            return 100 + arr[off] + arr[clamp]
        if off == n:
            return 1 + arr[clamp]
        return 2 + arr[clamp]
    checksum = sum(arr) % 97
    if 0 <= off < n:
        return 100 + arr[off] + checksum
    if off == n:
        return 1 + checksum
    return 2 + checksum


# --- shared C snippet: the floored map, identical to _map_off above ----------
def _c_map_off(n):
    w = n + 2
    return (
        "    /* INT30-C/INT32-C: fold the unbounded raw offset into the probe\n"
        "       window [-1, %d] with a floored modulo BEFORE any pointer logic,\n"
        "       so no intermediate overflows and no pointer is formed out of\n"
        "       range. (off %% w) can be negative for negative off, so the\n"
        "       ((x %% w) + w) %% w idiom yields a non-negative residue. */\n"
        "    int w = %d;\n"
        "    int off = (((raw %% w) + w) %% w) - 1;\n"
    ) % (n, w)


# --------------------------------------------------------------------------- #
# Level 0 -- baseline: classify ONE offset, single forward branch.            #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, arr):
    arr_lit = ", ".join(str(v) for v in arr)

    def ref(raw):
        return _oracle_topic_37(raw, idx, 0)

    code = (
        "#include <stddef.h>\n\n"
        "int %s(int raw) {\n" % fn +
        "    int arr[%d] = {%s};\n" % (n, arr_lit) +
        "    const int n = %d;\n" % n +
        _c_map_off(n) +
        "    /* ARR30-C: validate the integer index BEFORE forming any pointer. */\n"
        "    if (off < 0 || off > n) {\n"
        "        return 2;            /* out-of-bounds: forming the pointer is UB */\n"
        "    }\n"
        "    if (off == n) {\n"
        "        return 1;            /* one-past-the-end: valid ptr, NOT dereferenceable */\n"
        "    }\n"
        "    /* off is now proven in [0, n-1]: arr[off] is a live element. */\n"
        "    return 100 + arr[(size_t)off];\n"
        "}\n"
    )
    reasoning = (
        "f_%d holds a stack int array of length %d and is given an UNBOUNDED integer offset `raw`. "
        "It first folds `raw` into the probe window [-1, %d] with a floored modulo "
        "(((raw %% w) + w) %% w) - 1 per SEI CERT INT30-C/INT32-C, so the classified offset is "
        "provably in [-1, %d] and no intermediate can overflow even for raw == INT_MAX. ISO C11 "
        "6.5.6 paragraph 8 states a pointer one past the last element compares safely but shall not "
        "be dereferenced, and forming a pointer beyond that (or before the first element) is "
        "undefined; SEI CERT ARR30-C requires bounds-checking the index BEFORE pointer formation. "
        "f_%d therefore tests the integer offset against [0, %d] using only comparisons, never "
        "constructing an invalid pointer, and dereferences arr[off] only on the proven-in-bounds "
        "branch (returning 100+element, a probeable live-read witness)." % (idx, n, n, n, idx, n)
    )
    instruction = (
        "Implement int %s(int raw): hold an int array of length %d ({%s}); fold `raw` into the "
        "probe window [-1, %d] by floored modulo, then WITHOUT forming an invalid pointer classify "
        "the offset and return 100+element if in-bounds, 1 if one-past-the-end, or 2 if "
        "out-of-bounds." % (fn, n, arr_lit, n)
    )
    return _pack(idx, fn, n, code, reasoning, instruction, ref, TOPIC)


# --------------------------------------------------------------------------- #
# Level 1 -- baseline + a region-census pre-pass (second helper + count loop). #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, arr):
    arr_lit = ", ".join(str(v) for v in arr)

    def ref(raw):
        return _oracle_topic_37(raw, idx, 1)

    code = (
        "#include <stddef.h>\n\n"
        "/* Region classifier: 0 in-bounds, 1 one-past-the-end, 2 out-of-bounds. */\n"
        "static int classify_%d(int off, int n) {\n" % idx +
        "    if (off < 0 || off > n) return 2;\n"
        "    if (off == n) return 1;\n"
        "    return 0;\n"
        "}\n\n"
        "int %s(int raw) {\n" % fn +
        "    int arr[%d] = {%s};\n" % (n, arr_lit) +
        "    const int n = %d;\n" % n +
        _c_map_off(n) +
        "    /* Pre-pass census: classify EVERY offset in the window [-1, n]\n"
        "       using only integer comparisons (no pointer is ever formed). */\n"
        "    int in_b = 0, one_past = 0, oob = 0;\n"
        "    for (int o = -1; o <= n; ++o) {\n"
        "        int rc = classify_%d(o, n);\n" % idx +
        "        if (rc == 0) ++in_b;\n"
        "        else if (rc == 1) ++one_past;\n"
        "        else ++oob;\n"
        "    }\n"
        "    /* Fold the census signature with the seed-offset classification. */\n"
        "    int c = classify_%d(off, n);\n" % idx +
        "    if (c == 0) {\n"
        "        /* proven in [0, n-1]: arr[off] is live. */\n"
        "        return 100 + arr[(size_t)off] + (in_b - one_past - oob);\n"
        "    }\n"
        "    if (c == 1) return 1 + in_b;\n"
        "    return 2 + oob;\n"
        "}\n"
    )
    reasoning = (
        "f_%d folds the unbounded `raw` into the probe window [-1, %d] by floored modulo per SEI "
        "CERT INT30-C/INT32-C, then runs a region census: a helper classify_%d maps each integer "
        "offset in [-1, n] to 0 (in-bounds), 1 (one-past-the-end) or 2 (out-of-bounds) using ONLY "
        "integer comparisons -- per ISO C11 6.5.6 p8 and SEI CERT ARR30-C no invalid pointer is "
        "ever formed. A pre-pass counts how many offsets land in each region (each count <= n+2, so "
        "the bounded fold cannot overflow), then the seed offset's class selects which census "
        "quantity to fold into the result; only the proven-in-bounds branch reads arr[off]. Distinct "
        "seeds yield distinct census folds, so the testbench discriminates against a constant-return "
        "stub." % (idx, n, idx)
    )
    instruction = (
        "Implement int %s(int raw): hold an int array of length %d ({%s}); fold `raw` into [-1, %d] "
        "by floored modulo; census every offset in the window into in-bounds/one-past/out-of-bounds "
        "counts with a helper; then classify the seed offset and return a bounded fold of "
        "100+element (in-bounds), 1, or 2 with the matching census count." % (fn, n, arr_lit, n)
    )
    return _pack(idx, fn, n, code, reasoning, instruction, ref, TOPIC)


# --------------------------------------------------------------------------- #
# Level 2 -- a ValidRegion descriptor + a second derived quantity (clamp).     #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, arr):
    arr_lit = ", ".join(str(v) for v in arr)

    def ref(raw):
        return _oracle_topic_37(raw, idx, 2)

    code = (
        "#include <stddef.h>\n\n"
        "/* A 2-D-style region descriptor: the valid-access map of the array. */\n"
        "struct ValidRegion_%d {\n" % idx +
        "    int lo;     /* first dereferenceable index (0)            */\n"
        "    int hi;     /* last  dereferenceable index (n-1)          */\n"
        "    int past;   /* one-past-the-end sentinel index (n)        */\n"
        "};\n\n"
        "int %s(int raw) {\n" % fn +
        "    int arr[%d] = {%s};\n" % (n, arr_lit) +
        "    const int n = %d;\n" % n +
        _c_map_off(n) +
        "    struct ValidRegion_%d reg = { 0, n - 1, n };\n" % idx +
        "    /* Region code from the descriptor (integer comparisons only). */\n"
        "    int code_r;\n"
        "    if (off < reg.lo || off > reg.past) code_r = 2;\n"
        "    else if (off == reg.past)          code_r = 1;\n"
        "    else                                code_r = 0;\n"
        "    /* Second derived quantity: clamp the offset to the last\n"
        "       dereferenceable index -- a safe-access witness, computed purely\n"
        "       arithmetically so the read below is ALWAYS in [0, n-1]. */\n"
        "    int clamp = off;\n"
        "    if (clamp < reg.lo) clamp = reg.lo;\n"
        "    if (clamp > reg.hi) clamp = reg.hi;\n"
        "    int clamped_elem = arr[(size_t)clamp];\n"
        "    if (code_r == 0) {\n"
        "        return 100 + arr[(size_t)off] + clamped_elem;\n"
        "    }\n"
        "    if (code_r == 1) return 1 + clamped_elem;\n"
        "    return 2 + clamped_elem;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a ValidRegion descriptor {lo=0, hi=n-1, past=n} mapping the array's "
        "dereferenceable range and its one-past-the-end sentinel index, after folding the unbounded "
        "`raw` into the probe window [-1, %d] by floored modulo per SEI CERT INT30-C/INT32-C. Per "
        "ISO C11 6.5.6 p8 the region code is derived from the descriptor with integer comparisons "
        "only (out-of-bounds -> 2, one-past -> 1, in-bounds -> 0) so no invalid pointer is formed "
        "(ARR30-C). A SECOND derived quantity, the offset clamped to [lo, hi], is a safe-access "
        "witness whose read arr[clamp] is ALWAYS in [0, n-1] by construction; it is folded into the "
        "result alongside the classification. All array values are small constants so the bounded "
        "sums cannot overflow, and distinct seeds yield distinct folds so the testbench "
        "discriminates against a constant-return stub." % (idx, n)
    )
    instruction = (
        "Implement int %s(int raw): hold an int array of length %d ({%s}); fold `raw` into [-1, %d] "
        "by floored modulo; build a ValidRegion {lo,hi,past} descriptor; classify the offset from it; "
        "also compute the offset clamped to the last dereferenceable index and read that element; "
        "return a bounded fold of the classification and the clamped element." %
        (fn, n, arr_lit, n)
    )
    return _pack(idx, fn, n, code, reasoning, instruction, ref, TOPIC)


# --------------------------------------------------------------------------- #
# Level 3 -- heap buffer + checked-iterator second pass (one-past sentinel).   #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, arr):
    arr_lit = ", ".join(str(v) for v in arr)
    csum_mod = 97

    def ref(raw):
        return _oracle_topic_37(raw, idx, 3)

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "/* Bounded modular checksum over [begin, end): `end` is the\n"
        "   one-past-the-end sentinel -- it is FORMED and COMPARED but never\n"
        "   dereferenced, exactly as ISO C11 6.5.6 p8 permits. */\n"
        "static int checksum_%d(const int *begin, const int *end, int mod) {\n" % idx +
        "    int acc = 0;\n"
        "    for (const int *p = begin; p != end; ++p) {\n"
        "        acc = (acc + *p) %% mod;\n"
        "    }\n"
        "    return acc;\n"
        "}\n\n"
        "int %s(int raw) {\n" % fn +
        "    const int n = %d;\n" % n +
        "    int *buf = malloc((size_t)n * sizeof *buf);\n"
        "    if (buf == NULL) return -1;\n"
        "    static const int seed_vals[%d] = {%s};\n" % (n, arr_lit) +
        "    for (int i = 0; i < n; ++i) buf[i] = seed_vals[i];\n"
        + _c_map_off(n) +
        "    /* Second pass: walk [buf, buf + n) -- buf + n is the one-past-the-end\n"
        "       sentinel, compared against but never dereferenced. */\n"
        "    int csum = checksum_%d(buf, buf + n, %d);\n" % (idx, csum_mod) +
        "    /* ARR30-C: classify the integer offset BEFORE forming a pointer. */\n"
        "    int code_r;\n"
        "    if (off < 0 || off > n) code_r = 2;\n"
        "    else if (off == n)      code_r = 1;\n"
        "    else                     code_r = 0;\n"
        "    int result;\n"
        "    if (code_r == 0)      result = 100 + buf[(size_t)off] + csum;\n"
        "    else if (code_r == 1) result = 1 + csum;\n"
        "    else                  result = 2 + csum;\n"
        "    free(buf);\n"
        "    return result;\n"
        "}\n"
    )
    reasoning = (
        "f_%d mallocs a heap int buffer of length %d, fills it from bounded seed constants, and "
        "folds the unbounded `raw` into the probe window [-1, %d] by floored modulo per SEI CERT "
        "INT30-C/INT32-C. A second pass -- checksum_%d -- walks the live range [buf, buf + n) with "
        "an explicit one-past-the-end sentinel pointer `buf + n`: per ISO C11 6.5.6 p8 that sentinel "
        "is FORMED and COMPARED (p != end) but never dereferenced, the canonical well-defined "
        "iteration; the checksum is kept modulo %d so it cannot overflow. The seed offset is then "
        "classified by integer comparison BEFORE any pointer is formed (ARR30-C): out-of-bounds -> "
        "2, one-past -> 1, in-bounds reads buf[off] (proven live). The malloc is freed on every path "
        "per SEI CERT MEM31-C (no leak), and distinct seeds yield distinct checksums and elements so "
        "the testbench discriminates against a constant-return stub." % (idx, n, n, idx, csum_mod)
    )
    instruction = (
        "Implement int %s(int raw): malloc an int buffer of length %d filled from {%s}; fold `raw` "
        "into [-1, %d] by floored modulo; in a second pass walk [buf, buf+n) with a one-past-the-end "
        "sentinel (formed and compared, never dereferenced) accumulating a checksum mod %d; then "
        "classify the offset and return a bounded fold of 100+element/1/2 with the checksum; free "
        "the buffer." % (fn, n, arr_lit, n, csum_mod)
    )
    return _pack(idx, fn, n, code, reasoning, instruction, ref, TOPIC)


# --- shared quadruplet assembly ---------------------------------------------
def _pack(idx, fn, n, code, reasoning, instruction, ref, topic):
    # Probe offsets that GUARANTEE the map lands in every region across the
    # window, so the expected set has >= 2 distinct values and a constant-return
    # stub fails. Map: off = (((raw % w) + w) % w) - 1, w = n + 2.
    #   raw = 1            -> off = 0           (in-bounds, returns 100+...)
    #   raw = n            -> off = n - 1       (in-bounds, last live element)
    #   raw = n + 1        -> off = n           (one-past-the-end)
    #   raw = 0            -> off = -1          (out-of-bounds low)
    #   raw = -1           -> off = n           (one-past, via floored modulo)
    #   raw = 2 * (n + 2)  -> off = -1          (wrap witness, out-of-bounds)
    probes = _topic_37_probes(n)
    asserts = "\n".join(
        "    assert(%s(%d) == %d);" % (fn, raw, ref(raw)) for raw in probes
    )
    testbench = (
        "#include <assert.h>\n"
        "int %s(int raw);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": topic,
    }


def gen_topic_37_tests(idx, complexity=0):
    """Spec-derived inputs spanning every pointer-bound region."""
    from sample_test_entry import TestEntry

    n, _ = _topic_37_geometry(idx)
    return [
        TestEntry(
            input=raw,
            expected=_oracle_topic_37(raw, idx, complexity),
            discriminates_because=f"pointer-bound-offset:{raw}",
        )
        for raw in _topic_37_probes(n)
    ]


family_topic_37.gen_tests = gen_topic_37_tests


def gen_topic_37_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for pointer-bound classification."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    n, _ = _topic_37_geometry(idx)
    sample_inputs = _topic_37_probes(n)
    positive_quad = family_topic_37(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int raw)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda raw: _oracle_topic_37(raw, idx, complexity),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_37.gen_negatives = gen_topic_37_negatives
