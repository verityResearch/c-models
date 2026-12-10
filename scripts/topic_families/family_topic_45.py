"""Candidate-template family for the strict-C generator, COMPLEXITY-TIERED.

Topic: "Type System & Integer Semantics: Compile-time invariants with _Static_assert"

Every tier uses C11 _Static_assert (ISO C11 6.7.10) to encode type-system and
integer-semantics invariants -- 8-bit bytes (CHAR_BIT), a representable nonzero
modulus, unsigned wraparound modulo 2^N (ISO C11 6.2.5p9), and exact-width
integer types -- as constant expressions that fail the BUILD rather than at
runtime. The runtime body of each tier then performs a progressively more
elaborate bounded-integer computation whose result the discrimination probe can
poison, so the testbench DISCRIMINATES.

Four structurally DISTINCT skeletons (not just different constants), selected by
`complexity` (0..3, clamped):

  tier 0 -- compact multi-step routine: reduce two scalar inputs through a
            floored modular map into a small fixed buffer, then fold the buffer
            with a residue-counting pass. One helper + the entry point.

  tier 1 -- tier 0 + an extra pre/post stage: a second helper applies a
            transform-and-filter pass (keep buffer entries that satisfy a
            predicate, sum a transformed value of the survivors), then carries
            one normalized-input witness into the scalar result.

  tier 2 -- richer data structure + a SECOND computed quantity: parse into a
            struct-array of {value, rank} records, insertion-sort by value,
            then fold TWO quantities (a ranked weighted sum and a parity count)
            into one scalar result.

  tier 3 -- heap / linked-list variant: malloc one node arena, link its records,
            run two traversals (one to derive an integer mean threshold, one
            recursive accumulator summing nodes at/below it), free every node.

F6-OVERFLOW-SAFE everywhere: every scalar input is immediately reduced by a
FLOORED modulo into [0, MOD) with MOD < ~1000 BEFORE any arithmetic, so the
forced-edge audit's amplifying boundary inputs (INT_MAX, 46341, ...) cannot
overflow -- the largest intermediate is bounded by a small compile-time
constant. The Python oracle mirrors the C bit-for-bit (floored modulo on both
sides). Every malloc is paired with free on every path (no leak).
"""

from functools import lru_cache

TOPIC = "Type System & Integer Semantics: Compile-time invariants with _Static_assert"


def _params(idx):
    step = idx % 5 + 1
    bias = idx % 7
    modulus = idx % 4 + 2
    mod = 40 + idx % 30
    return step, bias, modulus, bias % modulus, mod, 5 + idx % 4


def _oracle_topic_45(a, b, idx, complexity=0):
    """Mirror all four bounded computations without building transient nodes."""
    complexity = max(0, min(int(complexity), 3))
    step, bias, modulus, residue, mod, n = _params(idx)
    reduce_mod = mod if complexity == 0 else modulus
    ra = _floored(a, reduce_mod)
    rb = _floored(b, reduce_mod)
    value_mod = modulus if complexity == 1 else mod
    values = [(i * step + bias + ra + rb) % value_mod for i in range(n)]
    if complexity == 0:
        acc = 0
        for i, value in enumerate(values):
            acc = (acc + (i + 1) * value) % mod
            if value % modulus == residue:
                acc = (acc + 1) % mod
        return acc
    if complexity == 1:
        total = sum(
            value + i
            for i, value in enumerate(values)
            if value != residue and value % 3 != 0
        )
        return total + ra
    if complexity == 2:
        records = sorted(
            ((value, rank) for rank, value in enumerate(values)),
            key=lambda record: record[0],
        )
        weighted = 0
        parity = 0
        for pos, (value, rank) in enumerate(records):
            weighted = (
                weighted + (pos + 1) * (value % modulus) + rank
            ) % mod
            parity += value % 2 == 0
        return weighted + parity
    mean = sum(values) // n
    return sum(value for value in values if value <= mean)


@lru_cache(maxsize=None)
def _pairs_for_idx(idx):
    """Return exactly eight signed pairs discriminating every tier."""
    selected = [(-2147483648, 2147483647), (2147483647, -2147483648)]
    candidates = (
        (-2147483648, -2147483648),
        (2147483647, 2147483647),
        (-1, 0), (0, -1), (0, 0), (1, 0), (0, 1),
        (3, 5), (17, 2), (42, 9), (8, 0), (100, 7),
    )
    unresolved = {
        tier for tier in range(4)
        if len({_oracle_topic_45(a, b, idx, tier) for a, b in selected}) < 2
    }
    while unresolved:
        best = max(
            (pair for pair in candidates if pair not in selected),
            key=lambda pair: sum(
                _oracle_topic_45(pair[0], pair[1], idx, tier)
                != _oracle_topic_45(selected[0][0], selected[0][1], idx, tier)
                for tier in unresolved
            ),
        )
        selected.append(best)
        unresolved = {
            tier for tier in unresolved
            if len({_oracle_topic_45(a, b, idx, tier) for a, b in selected}) < 2
        }
    for pair in candidates:
        if len(selected) == 8:
            return tuple(selected)
        if pair not in selected:
            selected.append(pair)
    raise ValueError("topic 45 cannot find eight signed pairs")


def family_topic_45(idx, complexity=0):
    """Return a verified strict-C quadruplet for the _Static_assert family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four distinct skeletons.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    # idx-derived constants (deterministic; vary structure/constants by idx).
    step, bias, modulus, residue, mod, n = _params(idx)

    if complexity == 0:
        return _tier0(idx, fn, step, bias, modulus, residue, mod, n)
    if complexity == 1:
        return _tier1(idx, fn, step, bias, modulus, residue, mod, n)
    if complexity == 2:
        return _tier2(idx, fn, step, bias, modulus, residue, mod, n)
    return _tier3(idx, fn, step, bias, modulus, residue, mod, n)


def _floored(x, m):
    """Floored (non-negative) modulo -- matches the C ((x % m) + m) % m bit-for-bit
    for any sign of x, so the forced-edge audit's negative/extreme inputs agree."""
    return ((x % m) + m) % m


def _static_asserts(modulus, residue):
    """Shared compile-time invariant block (the TOPIC) -- emitted by every tier."""
    return (
        "/* Compile-time invariants (ISO C11 6.7.10 _Static_assert). */\n"
        "_Static_assert(CHAR_BIT == 8, \"platform must use 8-bit bytes\");\n"
        "_Static_assert(sizeof(unsigned) >= 4,\n"
        "               \"unsigned must be at least 32 bits for the count domain\");\n"
        "_Static_assert((unsigned)(UINT_MAX + 1u) == 0u,\n"
        "               \"unsigned arithmetic must wrap modulo 2^N (ISO C11 6.2.5p9)\");\n"
        "_Static_assert(sizeof(uint32_t) == 4 && UINT32_MAX == 4294967295u,\n"
        "               \"uint32_t must be an exact 32-bit unsigned type\");\n"
        "_Static_assert((unsigned)%d != 0u, \"modulus must be nonzero (no div-by-zero)\");\n" % modulus +
        "_Static_assert((unsigned)%d < (unsigned)%d, \"residue must lie in [0, modulus)\");\n"
        % (residue, modulus)
    )


def _reduce_snippet(idx, modulus):
    """C: reduce a raw int parameter into [0, modulus) with floored modulo."""
    return (
        "static int reduce_%d(int x) {\n" % idx +
        "    int r = x %% %d;\n" % modulus +
        "    if (r < 0) r += %d;\n" % modulus +
        "    return r;\n"
        "}\n\n"
    )


# --------------------------------------------------------------------------- #
# tier 0 -- compact: build a small modular buffer, count residue matches.     #
# --------------------------------------------------------------------------- #
def _tier0(idx, fn, step, bias, modulus, residue, mod, n):
    code = (
        "#include <limits.h>\n"
        "#include <stdint.h>\n\n"
        + _static_asserts(modulus, residue) + "\n"
        + _reduce_snippet(idx, mod) +
        "int %s(int a, int b) {\n" % fn +
        "    int ra = reduce_%d(a);\n" % idx +
        "    int rb = reduce_%d(b);\n" % idx +
        "    int acc = 0;\n"
        "    for (int i = 0; i < %d; ++i) {\n" % n +
        "        int v = (i * %d + %d + ra + rb) %% %d;\n" % (step, bias, mod) +
        "        acc = (acc + (i + 1) * v) %% %d;\n" % mod +
        "        if ((v %% %d) == %d) acc = (acc + 1) %% %d;\n" % (modulus, residue, mod) +
        "    }\n"
        "    return acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d encodes its type-system and integer-semantics preconditions as ISO C11 6.7.10 "
        "_Static_assert constant expressions (CHAR_BIT==8, a nonzero modulus %d, unsigned "
        "wraparound modulo 2^N per ISO C11 6.2.5p9, and residue %d in [0, modulus)) so a "
        "mismatch fails the build, not runtime. Both int parameters are first reduced to "
        "[0, %d) by a floored modulo (matching truncated %% for any sign), so each buffer value "
        "v is below %d; the accumulator is reduced modulo %d every step and the per-step term "
        "(i+1)*v is at most %d*%d < 1000*70, so per SEI CERT INT30-C/INT32-C no signed overflow "
        "can occur even for forced-edge inputs like INT_MAX. The body folds a position-weighted "
        "checksum and bumps it whenever v hits the residue class; distinct inputs yield distinct "
        "checksums, so the testbench discriminates against any constant-return stub."
        % (idx, modulus, residue, mod, mod, mod, n, mod)
    )
    instruction = (
        "Implement int %s(int a, int b): reduce a and b modulo %d (floored), then over i in "
        "[0, %d) compute v=(i*%d+%d+ra+rb) mod %d, accumulate (acc+(i+1)*v) mod %d, and add 1 "
        "(mod %d) whenever (v mod %d)==%d. Return the final accumulator. Use C11 _Static_assert "
        "to enforce the byte width, nonzero modulus, and unsigned-wraparound invariants at "
        "compile time." % (fn, mod, n, step, bias, mod, mod, mod, modulus, residue)
    )
    return _pack(idx, fn, code, reasoning, instruction, 0)


# --------------------------------------------------------------------------- #
# tier 1 -- tier 0 + a transform-and-filter post-pass (second helper).        #
# --------------------------------------------------------------------------- #
def _tier1(idx, fn, step, bias, modulus, residue, mod, n):
    code = (
        "#include <limits.h>\n"
        "#include <stdint.h>\n\n"
        + _static_asserts(modulus, residue) + "\n"
        + _reduce_snippet(idx, modulus) +
        "/* Predicate: keep a value iff it is not a multiple of 3. */\n"
        "static int keep_%d(int v) {\n" % idx +
        "    return (v %% 3) != 0;\n"
        "}\n\n"
        "int %s(int a, int b) {\n" % fn +
        "    int ra = reduce_%d(a);\n" % idx +
        "    int rb = reduce_%d(b);\n" % idx +
        "    int buf[%d];\n" % n +
        "    for (int i = 0; i < %d; ++i) {\n" % n +
        "        buf[i] = (i * %d + %d + ra + rb) %% %d;\n" % (step, bias, modulus) +
        "    }\n"
        "    /* Post-pass: transform-and-filter the buffer. */\n"
        "    int total = 0;\n"
        "    for (int i = 0; i < %d; ++i) {\n" % n +
        "        int v = buf[i];\n"
        "        if (v != %d && keep_%d(v)) {\n" % (residue, idx) +
        "            total += v + i;\n"
        "        }\n"
        "    }\n"
        "    /* Preserve one bounded input witness so the fold cannot collapse. */\n"
        "    return total + ra;\n"
        "}\n"
    )
    reasoning = (
        "f_%d adds a transform-and-filter post-pass over the tier-0 modular buffer. The "
        "compile-time invariants are the same ISO C11 6.7.10 _Static_assert constant expressions "
        "(CHAR_BIT==8, nonzero modulus %d, unsigned wraparound per ISO C11 6.2.5p9, residue in "
        "range). Both int inputs are reduced to [0, %d) by a floored modulo, so each buffer entry "
        "is below %d and the per-survivor transform v+index is below %d+%d, hence the bounded sum "
        "of at most %d terms cannot overflow int per SEI CERT INT30-C/INT32-C even at forced-edge "
        "inputs. Stage 2 keeps entries that miss the residue and are not multiples of 3, summing "
        "(value+index) of the survivors (ISO C11 6.5.5 modular arithmetic), then adds the bounded "
        "normalized-a witness ra (< modulus). This preserves explicit input dependence even when "
        "the filter removes every entry; the selected test pairs yield distinct results, so the "
        "testbench discriminates against any constant-return stub."
        % (idx, modulus, modulus, modulus, modulus, n, n)
    )
    instruction = (
        "Implement int %s(int a, int b): reduce a and b modulo %d (floored), build a buffer of %d "
        "values (i*%d+%d+ra+rb) mod %d, then return the sum of (value+index) over entries that are "
        "not equal to %d and not multiples of 3, plus the reduced-a witness ra. Use C11 "
        "_Static_assert for the compile-time "
        "type/integer invariants." % (fn, modulus, n, step, bias, modulus, residue)
    )
    return _pack(idx, fn, code, reasoning, instruction, 1)


# --------------------------------------------------------------------------- #
# tier 2 -- struct-array of records, insertion-sort, two folded quantities.   #
# --------------------------------------------------------------------------- #
def _tier2(idx, fn, step, bias, modulus, residue, mod, n):
    code = (
        "#include <limits.h>\n"
        "#include <stdint.h>\n\n"
        + _static_asserts(modulus, residue) + "\n"
        + _reduce_snippet(idx, modulus) +
        "struct Rec_%d {\n" % idx +
        "    int value;\n"
        "    int rank;\n"
        "};\n\n"
        "/* Ascending insertion sort over n records by value. */\n"
        "static void sort_recs_%d(struct Rec_%d *r, int n) {\n" % (idx, idx) +
        "    for (int i = 1; i < n; ++i) {\n"
        "        struct Rec_%d key = r[i];\n" % idx +
        "        int j = i - 1;\n"
        "        while (j >= 0 && r[j].value > key.value) {\n"
        "            r[j + 1] = r[j];\n"
        "            --j;\n"
        "        }\n"
        "        r[j + 1] = key;\n"
        "    }\n"
        "}\n\n"
        "int %s(int a, int b) {\n" % fn +
        "    int ra = reduce_%d(a);\n" % idx +
        "    int rb = reduce_%d(b);\n" % idx +
        "    struct Rec_%d recs[%d];\n" % (idx, n) +
        "    for (int i = 0; i < %d; ++i) {\n" % n +
        "        recs[i].value = (i * %d + %d + ra + rb) %% %d;\n" % (step, bias, mod) +
        "        recs[i].rank = i;\n"
        "    }\n"
        "    sort_recs_%d(recs, %d);\n" % (idx, n) +
        "    /* Fold two quantities: a ranked weighted sum and a parity count. */\n"
        "    int weighted = 0;\n"
        "    int parity = 0;\n"
        "    for (int pos = 0; pos < %d; ++pos) {\n" % n +
        "        int val = recs[pos].value;\n"
        "        weighted = (weighted + (pos + 1) * (val %% %d) + recs[pos].rank) %% %d;\n" % (modulus, mod) +
        "        if (val % 2 == 0) ++parity;\n"
        "    }\n"
        "    return weighted + parity;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a struct-array of {value, rank} records, insertion-sorts ascending by value, "
        "then folds TWO quantities into one scalar, with each record's original rank load-bearing. The compile-time invariants stay the same ISO "
        "C11 6.7.10 _Static_assert constant expressions (CHAR_BIT==8, nonzero modulus %d, unsigned "
        "wraparound per ISO C11 6.2.5p9, residue in range). Both inputs are reduced to [0, %d), so "
        "each record value is in [0, %d); the weighted accumulator is kept in [0, %d) by reducing "
        "modulo %d every step and the per-step term (pos+1)*(val%%%d)+original_rank is below %d*%d+%d, so "
        "per SEI CERT INT30-C/INT32-C nothing overflows int even at forced-edge inputs. The parity "
        "count is bounded by %d. The result is weighted + parity. Distinct inputs yield distinct "
        "sorted folds, so the testbench discriminates against any constant-return stub."
        % (idx, modulus, modulus, mod, mod, mod, modulus, n, modulus, n, n)
    )
    instruction = (
        "Implement int %s(int a, int b): reduce a and b modulo %d (floored), build %d records "
        "{(i*%d+%d+ra+rb) mod %d, i}, insertion-sort ascending by value, then return a ranked "
        "weighted sum (sum of (pos+1)*(value mod %d)+original_rank modulo %d) plus the count of even values. "
        "Use C11 _Static_assert for the compile-time invariants."
        % (fn, modulus, n, step, bias, mod, modulus, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, 2)


# --------------------------------------------------------------------------- #
# tier 3 -- malloc'd singly-linked list, two traversals, recursive sum, free. #
# --------------------------------------------------------------------------- #
def _tier3(idx, fn, step, bias, modulus, residue, mod, n):
    code = (
        "#include <limits.h>\n"
        "#include <stdint.h>\n"
        "#include <stdlib.h>\n\n"
        + _static_asserts(modulus, residue) + "\n"
        + _reduce_snippet(idx, modulus) +
        "struct Node_%d {\n" % idx +
        "    int value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "/* Traversal 1: integer mean of the list values (0 for an empty list). */\n"
        "static int list_mean_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    int sum = 0;\n"
        "    int count = 0;\n"
        "    for (const struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        sum += cur->value;\n"
        "        ++count;\n"
        "    }\n"
        "    if (count == 0) return 0;\n"
        "    return sum / count;\n"
        "}\n\n"
        "/* Traversal 2 (recursive): sum nodes whose value is <= thresh. */\n"
        "static int sum_le_%d(const struct Node_%d *head, int thresh) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    int rest = sum_le_%d(head->next, thresh);\n" % idx +
        "    if (head->value <= thresh) return head->value + rest;\n"
        "    return rest;\n"
        "}\n\n"
        "int %s(int a, int b) {\n" % fn +
        "    int ra = reduce_%d(a);\n" % idx +
        "    int rb = reduce_%d(b);\n" % idx +
        "    struct Node_%d *nodes = malloc((size_t)%d * sizeof *nodes);\n" % (idx, n) +
        "    if (nodes == NULL) return -1;\n"
        "    struct Node_%d *head = NULL;\n" % idx +
        "    for (int i = 0; i < %d; ++i) {\n" % n +
        "        nodes[i].value = (i * %d + %d + ra + rb) %% %d;\n" % (step, bias, mod) +
        "        nodes[i].next = head;\n"
        "        head = &nodes[i];\n"
        "    }\n"
        "    int thresh = list_mean_%d(head);\n" % idx +
        "    int total = sum_le_%d(head, thresh);\n" % idx +
        "    free(nodes);\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d links one malloc'd arena of %d nodes, then makes two traversals. The "
        "compile-time invariants are the same ISO C11 6.7.10 _Static_assert constant expressions "
        "(CHAR_BIT==8, nonzero modulus %d, unsigned wraparound per ISO C11 6.2.5p9, residue in "
        "range). Both inputs are reduced to [0, %d), so each node value is in [0, %d); the list "
        "length is the fixed %d, so the traversal-1 sum is below %d*%d and per SEI CERT "
        "INT30-C/INT32-C neither the sum, the integer-mean threshold, nor the bounded recursive "
        "sum-at-or-below can overflow int even at forced-edge inputs. Traversal 1 derives the "
        "integer mean (ISO C11 6.5.6 additive ops); the recursive traversal 2 sums nodes at or "
        "below it. The node arena is freed before return per SEI CERT MEM31-C; allocation failure "
        "returns before ownership exists. Distinct inputs yield distinct lists and thresholds, so "
        "the testbench discriminates against any constant-return stub."
        % (idx, n, modulus, modulus, mod, n, n, mod)
    )
    instruction = (
        "Implement int %s(int a, int b): reduce a and b modulo %d (floored), build a singly-linked "
        "list of %d nodes in one arena (node i = (i*%d+%d+ra+rb) mod %d, linked onto the head), compute the "
        "integer mean of the node values, then return the sum of all node values that are at most "
        "that mean. Use C11 _Static_assert for the compile-time invariants and free every node."
        % (fn, modulus, n, step, bias, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, 3)


# --------------------------------------------------------------------------- #
# shared quadruplet assembly                                                   #
# --------------------------------------------------------------------------- #
def _pack(idx, fn, code, reasoning, instruction, complexity):
    pairs = _pairs_for_idx(idx)
    asserts = []
    seen = set()
    for (a, b) in pairs:
        e = _oracle_topic_45(a, b, idx, complexity)
        seen.add(e)
        asserts.append("    assert(%s(%d, %d) == %d);" % (fn, a, b, e))
    if len(pairs) != 8 or len(seen) < 2:
        raise ValueError("topic 45 oracle pairs do not discriminate")
    asserts_block = "\n".join(asserts)
    testbench = (
        "#include <assert.h>\n"
        "int %s(int a, int b);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts_block
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": TOPIC,
    }


def gen_topic_45_tests(idx, complexity=0):
    """Spec-derived scalar pairs including signed-int boundaries."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=pair,
            expected=_oracle_topic_45(pair[0], pair[1], idx, complexity),
            discriminates_because=f"static-assert-params:{pair[0]}:{pair[1]}",
        )
        for pair in _pairs_for_idx(idx)
    ]


family_topic_45.gen_tests = gen_topic_45_tests


def gen_topic_45_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for static-invariant computations."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    pairs = _pairs_for_idx(idx)
    positive_quad = family_topic_45(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int a, int b)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda pair: _oracle_topic_45(
                pair[0], pair[1], idx, complexity,
            ),
            sample_inputs=pairs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=pairs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_45.gen_negatives = gen_topic_45_negatives
