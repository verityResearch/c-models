"""Strict-C candidate family: Pointer Manipulation: Pointer Arithmetic.

family_topic_08(idx, complexity=0) is DETERMINISTIC in idx and returns a 5-key
quadruplet {instruction, reasoning, code, testbench, topic} that the real
admission gate (admit_c_quad) ADMITS at every complexity tier.

The family is COMPLEXITY-TIERED into four structurally distinct skeletons
(complexity 0..3, clamped internally) -- different CODE SHAPES, not just
different constants -- and every tier stays on-topic: it genuinely exercises
pointer arithmetic (moving pointers ``p``, ``++p``, ``*p``; the one-past-the-end
bound ``p < end``; and well-defined pointer differences ``p - begin`` of type
``ptrdiff_t``) rather than indexing with ``a[i]``.

  tier 0 -- compact multi-step routine: build a small fixed int buffer from the
    seed, then walk it with a moving pointer accumulating, MODULO ``mod``, the
    values located at EVEN pointer-offsets (offset recovered as ``p - begin``).
    A build pass + a strided pointer-difference scan.

  tier 1 -- tier 0 + a FILTER pre-pass: a second moving-pointer pass first
    compacts the buffer in place, keeping only elements above a threshold
    (two cursors, a read pointer and a write pointer), THEN the strided
    even-offset modular fold runs over the compacted prefix. Extra helper +
    extra traversal (the classic two-cursor remove-if shape).

  tier 2 -- a SECOND computed quantity folded in via a struct: each element is
    paired with its running prefix-parity into a ``struct Cell`` written through
    a moving pointer, then a single pass over the cells folds value-or-(mod-1-
    value) depending on the stored parity. A record type + a derived second
    quantity change the data shape entirely.

  tier 3 -- heap + linked list + two-pointer second pass: copy the buffer into
    one contiguous heap node block linked through a tail pointer, run a slow/fast
    two-pointer walk to find the list MIDPOINT, then a recursive traversal folds,
    MODULO ``mod``, the node values from the midpoint onward. A pointer-linked
    structure, slow/fast pointer arithmetic, a recursive accumulator, and an
    single free -- the most elaborate variant.

GATE-CRITICAL design points (shared by every tier):
  * f_{idx} takes an INTEGER PARAMETER `sel` and returns a SCALAR long, so the
    discrimination/collapse-trap probe can prove the testbench discriminates
    (a `return K` stub fails) -- the testbench asserts on inputs whose expected
    values include >= 2 distinct results, from a Python oracle that EXACTLY
    mirrors the C (floored modulo on BOTH sides).
  * F6-OVERFLOW-SAFE: the parameter is first mapped into a tiny range by a
    floored modulo, and every accumulator is kept modulo `mod` (< 100) or is a
    bounded count/index -- there is NO unguarded multiply of two unbounded ints
    and no array-element summation that can overflow, so a forced domain-boundary
    input (the F6 audit feeds amplifying edges up to ~46341) cannot overflow.
  * The one malloc (tier 3) is paired with free on every path (no leak).
  * Helpers are suffixed with idx so multiple samples co-compile; exactly one
    f_{idx} per sample. Bodies vary by idx so they are globally unique.
"""


def _params(idx):
    n = 6 + (idx % 4)
    mod = 40 + (idx % 30)
    mul = (mod // n) + 3 + (idx % 5)
    if mul % 2 == 0:
        mul += 1
    return n, mod, mul, idx % 11


def _topic_08_inputs(idx):
    n, _mod, _mul, _add = _params(idx)
    return (-2147483648, -1, 0, 1, 2, 3, n - 1, 2147483647)


def _build_topic_08_values(idx, raw):
    n, mod, mul, add = _params(idx)
    selector = ((raw % n) + n) % n
    base = [(i * mul + add) % mod for i in range(n)]
    return base[selector:] + base[:selector]


def _oracle_topic_08(raw, idx, complexity=0):
    """Mirror every pointer-arithmetic tier over the signed-int domain."""
    complexity = max(0, min(int(complexity), 3))
    n, mod, _mul, _add = _params(idx)
    values = _build_topic_08_values(idx, raw)
    if complexity == 0:
        return sum(values[::2]) % mod
    if complexity == 1:
        kept = [value for value in values if value > mod // 3]
        return sum(kept[::2]) % mod
    if complexity == 2:
        running = 0
        result = 0
        for offset, value in enumerate(values):
            running = (running + value) % mod
            if offset % 2 == 0:
                contribution = value if running % 2 == 0 else mod - 1 - value
                result = (result + contribution) % mod
        return result
    midpoint = n // 2
    return sum(values[midpoint:]) % mod


def family_topic_08(idx, complexity=0):
    """Return a verified strict-C quadruplet for the pointer-arithmetic family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four structurally distinct
        pointer-arithmetic skeletons, progressively more complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    n, mod, mul, add = _params(idx)
    # Step the elements across most of [0, mod) (mul >= mod/n) so rotations and
    # filters yield genuinely DIFFERENT subsequences -> distinct outputs per sel.
    # Force mul ODD so consecutive elements alternate parity (a constant-parity
    # buffer would make the prefix-parity fold rotation-invariant -> collapse).
    if complexity == 0:
        return _level0(idx, fn, n, mul, add, mod)
    if complexity == 1:
        return _level1(idx, fn, n, mul, add, mod)
    if complexity == 2:
        return _level2(idx, fn, n, mul, add, mod)
    return _level3(idx, fn, n, mul, add, mod)


def _emit_fill_buf(n, mul, add, mod):
    """Fill buf[0..n) with elem(i) = (i*mul+add) % mod."""
    return (
        "    int buf[%d];\n" % n +
        "    for (int *p = buf; p < buf + %d; ++p) {\n" % n +
        "        long i = p - buf;\n"
        "        *p = (int)((i * %d + %d) %% %d);\n" % (mul, add, mod) +
        "    }\n"
    )


# --------------------------------------------------------------------------- #
# Level 0 -- build buffer, strided even-offset modular fold via moving pointer. #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mul, add, mod):
    inputs = list(_topic_08_inputs(idx))

    code = (
        "#include <stddef.h>\n\n"
        "long %s(int raw) {\n" % fn +
        "    long sel = ((raw %% %d) + %d) %% %d;\n" % (n, n, n) +
        _emit_fill_buf(n, mul, add, mod) +
        "    int *begin = buf + sel;\n"
        "    int *end = buf + %d;\n" % n +
        "    /* Strided fold over EVEN pointer-offsets, accumulated modulo %d. */\n" % mod +
        "    long acc = 0;\n"
        "    for (int *p = begin; p < end; ++p) {\n"
        "        long off = p - begin;\n"
        "        if (off %% 2 == 0) {\n"
        "            acc = (acc + *p) %% %d;\n" % mod +
        "        }\n"
        "    }\n"
        "    /* Wrap around the rotated tail [buf, begin) to cover all n slots. */\n"
        "    for (int *p = buf; p < begin; ++p) {\n"
        "        long off = (end - begin) + (p - buf);\n"
        "        if (off %% 2 == 0) {\n"
        "            acc = (acc + *p) %% %d;\n" % mod +
        "        }\n"
        "    }\n"
        "    return acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d fills a fixed buffer of %d ints, each bounded in [0, %d) by a modular map (so per SEI CERT "
        "INT30-C/INT32-C no value or accumulator can overflow), then walks it with a MOVING POINTER. The "
        "parameter is reduced to sel in [0, %d) via a floored modulo, naming a rotated start `begin = buf + "
        "sel` -- a within-bounds pointer offset that ISO C11 6.5.6p8 permits. The fold accumulates, modulo "
        "%d, the values at EVEN pointer-offsets, where the offset is recovered as the well-defined pointer "
        "difference p - begin of type ptrdiff_t (6.5.6p9); the loop tests p < end before any *p so it never "
        "dereferences past the one-past-the-end bound (SEI CERT ARR30-C). A second pointer pass covers the "
        "wrapped tail [buf, begin). The accumulator stays in [0, %d), so it cannot overflow despite any "
        "input. Distinct sel rotate the buffer differently, yielding distinct sums, so the testbench "
        "discriminates against any constant-return stub." % (idx, n, mod, n, mod, mod)
    )
    instruction = (
        "Implement long %s(int raw): fill a buffer buf[i] = (i*%d+%d)%%%d of %d ints, reduce raw to sel in "
        "[0,%d), and using a moving pointer over the buffer rotated to start at buf+sel, return the sum "
        "modulo %d of the values at even pointer-offsets from that rotated start." %
        (fn, mul, add, mod, n, n, mod)
    )
    return _pack(fn, inputs, [_oracle_topic_08(x, idx, 0) for x in inputs], code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 1 -- tier 0 + a two-cursor FILTER pre-pass that compacts in place.     #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mul, add, mod):
    thr = mod // 3                  # keep elements strictly greater than thr

    inputs = list(_topic_08_inputs(idx))

    code = (
        "#include <stddef.h>\n\n"
        "/* Two-cursor compaction: keep only elements > thr; return the new length. */\n"
        "static long compact_gt_%d(int *buf, long len, int thr) {\n" % idx +
        "    int *w = buf;\n"
        "    for (const int *r = buf; r < buf + len; ++r) {\n"
        "        if (*r > thr) {\n"
        "            *w = *r;\n"
        "            ++w;\n"
        "        }\n"
        "    }\n"
        "    return w - buf;\n"
        "}\n\n"
        "long %s(int raw) {\n" % fn +
        "    long sel = ((raw %% %d) + %d) %% %d;\n" % (n, n, n) +
        "    int src[%d];\n" % n +
        "    for (int *p = src; p < src + %d; ++p) {\n" % n +
        "        long i = p - src;\n"
        "        *p = (int)((i * %d + %d) %% %d);\n" % (mul, add, mod) +
        "    }\n"
        "    /* Materialise the rotated buffer (start at sel) into buf via pointers. */\n"
        "    int buf[%d];\n" % n +
        "    int *q = buf;\n"
        "    for (int *p = src + sel; p < src + %d; ++p) { *q = *p; ++q; }\n" % n +
        "    for (int *p = src; p < src + sel; ++p) { *q = *p; ++q; }\n"
        "    /* Stage 1: compact in place, keeping only elements > %d. */\n" % thr +
        "    long m = compact_gt_%d(buf, %d, %d);\n" % (idx, n, thr) +
        "    /* Stage 2: strided even-offset modular fold over the kept prefix. */\n"
        "    long acc = 0;\n"
        "    for (int *p = buf; p < buf + m; ++p) {\n"
        "        long off = p - buf;\n"
        "        if (off %% 2 == 0) {\n"
        "            acc = (acc + *p) %% %d;\n" % mod +
        "        }\n"
        "    }\n"
        "    return acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d extends the moving-pointer fold with a FILTER pre-pass. It builds a fixed buffer of %d ints "
        "each bounded in [0, %d) by a modular map (SEI CERT INT30-C/INT32-C: no value or accumulator can "
        "overflow), reduces the parameter to sel in [0, %d) with a floored modulo, and materialises the "
        "rotated buffer through moving pointers. Stage 1 -- compact_gt -- is a classic two-cursor remove-if: "
        "a read pointer r and a write pointer w sweep the buffer keeping only elements > %d, with the new "
        "length recovered as the pointer difference w - buf (ISO C11 6.5.6p9, ptrdiff_t); both pointers stay "
        "within [buf, buf+n] so no dereference passes the one-past-the-end bound (SEI CERT ARR30-C). Stage 2 "
        "then folds, modulo %d, the kept elements at even pointer-offsets. The accumulator stays in [0, %d). "
        "Distinct sel produce distinct kept prefixes and thus distinct sums, so the testbench discriminates "
        "against any constant-return stub." % (idx, n, mod, n, thr, mod, mod)
    )
    instruction = (
        "Implement long %s(int raw): build buf[i] = (i*%d+%d)%%%d of %d ints, reduce raw to sel in [0,%d) and "
        "rotate the buffer to start at sel, compact in place keeping only elements > %d using a read/write "
        "pointer pair, then return the sum modulo %d of the surviving elements at even pointer-offsets." %
        (fn, mul, add, mod, n, n, thr, mod)
    )
    return _pack(fn, inputs, [_oracle_topic_08(x, idx, 1) for x in inputs], code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 2 -- struct Cell pairing value with running prefix-parity; folded.     #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mul, add, mod):
    inputs = list(_topic_08_inputs(idx))

    code = (
        "#include <stddef.h>\n\n"
        "struct Cell_%d {\n" % idx +
        "    int value;\n"
        "    int parity;   /* parity of the running prefix sum up to this cell */\n"
        "};\n\n"
        "long %s(int raw) {\n" % fn +
        "    long sel = ((raw %% %d) + %d) %% %d;\n" % (n, n, n) +
        "    int src[%d];\n" % n +
        "    for (int *p = src; p < src + %d; ++p) {\n" % n +
        "        long i = p - src;\n"
        "        *p = (int)((i * %d + %d) %% %d);\n" % (mul, add, mod) +
        "    }\n"
        "    /* Pair each rotated value with its running-prefix parity, written\n"
        "       through a moving struct pointer (a derived second quantity). */\n"
        "    struct Cell_%d cells[%d];\n" % (idx, n) +
        "    struct Cell_%d *c = cells;\n" % idx +
        "    int run = 0;\n"
        "    for (int *p = src + sel; p < src + %d; ++p) {\n" % n +
        "        run = (run + *p) %% %d;\n" % mod +
        "        c->value = *p;\n"
        "        c->parity = run %% 2;\n"
        "        ++c;\n"
        "    }\n"
        "    for (int *p = src; p < src + sel; ++p) {\n"
        "        run = (run + *p) %% %d;\n" % mod +
        "        c->value = *p;\n"
        "        c->parity = run %% 2;\n"
        "        ++c;\n"
        "    }\n"
        "    /* Fold over the EVEN cell-positions via a moving pointer: even\n"
        "       parity adds the value, odd parity its modular complement\n"
        "       (mod-1-value). The even-position stride makes the rotation matter. */\n"
        "    long acc = 0;\n"
        "    for (struct Cell_%d *p = cells; p < cells + %d; ++p) {\n" % (idx, n) +
        "        long off = p - cells;\n"
        "        if (off %% 2 != 0) {\n"
        "            continue;\n"
        "        }\n"
        "        if (p->parity == 0) {\n"
        "            acc = (acc + p->value) %% %d;\n" % mod +
        "        } else {\n"
        "            acc = (acc + (%d - 1 - p->value)) %% %d;\n" % (mod, mod) +
        "        }\n"
        "    }\n"
        "    return acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d folds a SECOND computed quantity -- the running-prefix-sum parity -- into the result via a "
        "record type. It builds a fixed buffer of %d ints each bounded in [0, %d) by a modular map (SEI CERT "
        "INT30-C/INT32-C: no value, running sum, or accumulator can overflow, every one kept modulo %d), "
        "reduces the parameter to sel in [0, %d) with a floored modulo, then walks the rotated buffer writing "
        "a struct Cell {value, parity} through a MOVING STRUCT POINTER (++c) -- pointer arithmetic over an "
        "array of aggregates, ISO C11 6.5.6p8. parity is run %% 2 of the running prefix sum. A second moving-"
        "pointer pass folds, modulo %d, the cells at EVEN pointer-offsets (off = p - cells, ptrdiff_t) as value "
        "(even parity) or its modular complement %d-1-value (odd parity); since 0 <= value < %d the complement "
        "is also in [0, %d) so no operation can underflow "
        "or overflow. The loops compare the pointer against cells + n before each dereference (SEI CERT "
        "ARR30-C). Distinct sel reorder the running sums and thus the parities, yielding distinct results, so "
        "the testbench discriminates against any constant-return stub." % (idx, n, mod, mod, n, mod, mod, mod, mod)
    )
    instruction = (
        "Implement long %s(int raw): build buf[i] = (i*%d+%d)%%%d of %d ints, reduce raw to sel in [0,%d) and "
        "rotate the buffer; for each element record (value, parity-of-running-prefix-sum) in a struct array "
        "via a moving pointer, then return, modulo %d, the fold that adds value when parity is even and "
        "%d-1-value when parity is odd." % (fn, mul, add, mod, n, n, mod, mod)
    )
    return _pack(fn, inputs, [_oracle_topic_08(x, idx, 2) for x in inputs], code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 3 -- heap linked list + slow/fast midpoint + recursive modular fold.   #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mul, add, mod):
    inputs = list(_topic_08_inputs(idx))

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int value;\n" +
        "    struct Node_%d *next;\n" % idx +
        "};\n\n" +
        "/* Recursive modular fold from `head` onward (acc kept in [0, %d)). */\n" % mod +
        "static long fold_mod_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    if (head == NULL) {\n"
        "        return 0;\n"
        "    }\n"
        "    long rest = fold_mod_%d(head->next);\n" % idx +
        "    return (head->value + rest) %% %d;\n" % mod +
        "}\n\n"
        "long %s(int raw) {\n" % fn +
        "    long sel = ((raw %% %d) + %d) %% %d;\n" % (n, n, n) +
        "    int src[%d];\n" % n +
        "    for (int *p = src; p < src + %d; ++p) {\n" % n +
        "        long i = p - src;\n"
        "        *p = (int)((i * %d + %d) %% %d);\n" % (mul, add, mod) +
        "    }\n"
        "    /* Build a singly-linked list of the rotated buffer through a tail\n"
        "       pointer (pointer-to-pointer append keeps source order). */\n"
        "    struct Node_%d *nodes = malloc(%d * sizeof *nodes);\n" % (idx, n) +
        "    if (nodes == NULL) {\n"
        "        return -1;\n"
        "    }\n"
        "    struct Node_%d *head = NULL;\n" % idx +
        "    struct Node_%d **tail = &head;\n" % idx +
        "    for (long k = 0; k < %d; ++k) {\n" % n +
        "        long j = (sel + k) %% %d;\n" % n +
        "        struct Node_%d *node = &nodes[k];\n" % idx +
        "        node->value = *(src + j);\n"
        "        node->next = NULL;\n"
        "        *tail = node;\n"
        "        tail = &node->next;\n"
        "    }\n"
        "    /* Slow/fast two-pointer walk to the list midpoint. */\n"
        "    const struct Node_%d *slow = head;\n" % idx +
        "    const struct Node_%d *fast = head;\n" % idx +
        "    while (fast != NULL && fast->next != NULL) {\n"
        "        slow = slow->next;\n"
        "        fast = fast->next->next;\n"
        "    }\n"
        "    /* Recursive modular fold from the midpoint node onward. */\n"
        "    long acc = fold_mod_%d(slow);\n" % idx +
        "    free(nodes);\n"
        "    return acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds the buffer in one contiguous HEAP node block, links it as a singly-linked list, and finds its midpoint with slow/fast pointer "
        "arithmetic. Each of %d values is bounded in [0, %d) by a modular map (SEI CERT INT30-C/INT32-C: no "
        "value or accumulator overflows, the fold is kept modulo %d), the parameter is reduced to sel in "
        "[0, %d) with a floored modulo, and the rotated buffer is appended in order through a pointer-to-"
        "pointer tail cursor (ISO C11 6.5.6 / 6.5.2.1 pointer indirection). A slow/fast two-pointer walk "
        "advances slow by one and fast by two until fast (or fast->next) is NULL, leaving slow at the list "
        "midpoint -- the canonical pointer-arithmetic midpoint algorithm, dereferencing only after the NULL "
        "guards (SEI CERT EXP34-C). A recursive traversal then folds, modulo %d, the node values from the "
        "midpoint onward, so the accumulator stays in [0, %d). The single malloc is paired with one free "
        "per successful path, per SEI CERT MEM31-C (no leak). Distinct sel produce distinct rotated "
        "lists and thus distinct midpoint-folds, so the testbench discriminates against any constant-return "
        "stub." % (idx, n, mod, mod, n, mod, mod)
    )
    instruction = (
        "Implement long %s(int raw): build buf[i] = (i*%d+%d)%%%d of %d ints, reduce raw to sel in [0,%d), "
        "append the buffer rotated to start at sel onto a singly-linked list stored in one contiguous heap node block, find the midpoint with a "
        "slow/fast pointer walk, and return the sum modulo %d of the node values from the midpoint onward." %
        (fn, mul, add, mod, n, n, mod)
    )
    return _pack(fn, inputs, [_oracle_topic_08(x, idx, 3) for x in inputs], code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                  #
# --------------------------------------------------------------------------- #
def _pack(fn, inputs, exps, code, reasoning, instruction):
    pairs = list(zip(inputs, exps))
    if len({e for _, e in pairs}) < 2:
        raise ValueError("topic 08 oracle inputs do not discriminate")
    asserts = "\n".join("    assert(%s(%d) == %dL);" % (fn, x, e) for x, e in pairs)
    testbench = (
        "#include <assert.h>\n"
        "long %s(int);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": "Pointer Manipulation: Pointer Arithmetic",
    }


def gen_topic_08_tests(idx, complexity=0):
    """Spec-derived pointer selectors, including signed-int boundaries."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=raw,
            expected=_oracle_topic_08(raw, idx, complexity),
            discriminates_because=f"pointer-arithmetic-input:{raw}",
        )
        for raw in _topic_08_inputs(idx)
    ]


family_topic_08.gen_tests = gen_topic_08_tests


def gen_topic_08_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for pointer-arithmetic outputs."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    sample_inputs = tuple(_topic_08_inputs(idx))
    positive_quad = family_topic_08(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="long f_%d(int raw)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda raw: _oracle_topic_08(raw, idx, complexity),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_08.gen_negatives = gen_topic_08_negatives
