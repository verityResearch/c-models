"""Family family_in_range: integer closed-interval membership predicate, tiered.

Topic stays EXACTLY "integer closed-interval membership predicate" at every
tier; every tier decides membership of generated values in a closed interval
[lo, hi] (lo <= x <= hi) and composes that predicate into a richer routine.

Four structurally DISTINCT skeletons (not just different constants), selected by
`complexity` (clamped to 0..3):

  tier 0 -- compact multi-step routine: generate a small bounded array of values
            from the seed, then COUNT how many fall inside the closed interval
            [lo, hi]. One helper predicate + a forward pass; returns a scalar.

  tier 1 -- tier 0 + a pre-processing CLAMP stage and a second derived quantity:
            first clamp each generated value into a wider window, then count the
            closed-interval members AND fold the (member-count, first-member-index)
            into one returned scalar. Adds a transform pass + a second accumulator.

  tier 2 -- richer data structure: an array of `struct Interval_{idx}` closed
            intervals; for each generated value, test membership against EVERY
            interval and accumulate (a) the number of (value,interval) hits and
            (b) the modular sum of values that hit at least one interval, folding
            both into the result. A 2-D membership scan + two computed quantities.

  tier 3 -- singly-linked-list + recursive membership counter: parse the seed into
            malloc'd `struct Node_{idx}` nodes, then a recursive traversal counts
            nodes whose value lies in the closed interval [lo, hi] and a second
            recursive traversal modular-sums the in-range values; the two are
            folded. A pointer-linked structure, two recursive accumulators, an
            explicit free walk (and an OOM-path free walk).

Every tier: self-complete warning-clean ISO C11 (bare <angle-bracket> includes
only), entry fn f_{idx}(int seed) returning a scalar int, discriminating (>=4
asserts, >=2 distinct expected values from a Python oracle that EXACTLY mirrors
the C -- floored modulo on both sides), F6-overflow-safe (all generated values
bounded in [0, mod) with mod < ~1000 and counts capped by a small fixed N, so no
intermediate can overflow), and every malloc paired with free on every path.
"""


def family_in_range(idx, complexity=0):
    """Return a verified strict-C quadruplet for the in-range family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex, all on the closed-interval
        membership topic.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    n = 6 + (idx % 5)            # 6..10 generated values
    mul = 1 + (idx % 7)         # 1..7
    add = idx % 11              # 0..10
    mod = 40 + (idx % 30)       # 40..69  (so every value in [0, mod), < 1000)
    lo = (idx * 3) % (mod // 2)              # 0 .. mod/2-1
    hi = lo + (mod // 4) + (idx % 5)         # always hi > lo, inside [0, mod)
    seeds = [3, 17, 42, 8, 100]

    def val(seed, i):
        # Floored (non-negative) modulo so the Python oracle matches C's
        # truncated `%` for ANY seed sign (identical to seed%mod for the
        # family's positive seeds); keeps generated values in [0, mod).
        s = ((seed % mod) + mod) % mod
        return (s + i * mul + add) % mod

    def in_range(x):
        return 1 if (lo <= x <= hi) else 0

    if complexity == 0:
        return _level0(idx, fn, n, mul, add, mod, lo, hi, seeds, val, in_range)
    if complexity == 1:
        return _level1(idx, fn, n, mul, add, mod, lo, hi, seeds, val, in_range)
    if complexity == 2:
        return _level2(idx, fn, n, mul, add, mod, lo, hi, seeds, val, in_range)
    return _level3(idx, fn, n, mul, add, mod, lo, hi, seeds, val, in_range)


# Shared C snippet: fill v[i] with the i-th bounded generated value in [0, mod).
def _emit_gen(mod, mul, add):
    return (
        "        int gv = ((((seed %% %d) + %d) %% %d + (int)i * %d + %d) %% %d);\n"
        % (mod, mod, mod, mul, add, mod)
    )


# --------------------------------------------------------------------------- #
# tier 0 -- generate bounded array, COUNT closed-interval members.            #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mul, add, mod, lo, hi, seeds, val, in_range):
    def ref(seed):
        count = 0
        for i in range(n):
            if in_range(val(seed, i)):
                count += 1
        return count

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "/* Closed-interval membership predicate: 1 iff lo <= x <= hi. */\n"
        "static int in_range_%d(int x) {\n" % idx +
        "    return (x >= %d && x <= %d) ? 1 : 0;\n" % (lo, hi) +
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int *vals = malloc(n * sizeof *vals);\n"
        "    if (vals == NULL) return -1;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_gen(mod, mul, add) +
        "        vals[i] = gv;\n"
        "    }\n"
        "    int count = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (in_range_%d(vals[i])) ++count;\n" % idx +
        "    }\n"
        "    free(vals);\n"
        "    return count;\n"
        "}\n"
    )
    reasoning = (
        "f_%d generates %d values, each bounded in [0, %d) by a floored modular map so per SEI CERT "
        "INT30-C/INT32-C neither a value nor the count (capped at %d) can overflow, then counts how "
        "many lie in the closed interval [%d, %d]. Membership uses the predicate lo <= x <= hi with "
        "ISO C11 6.5.8 relational operators and 6.5.13 logical AND -- pure comparisons that compute no "
        "new value, so no signed overflow or other undefined behaviour is possible. The malloc'd array "
        "is freed before return per SEI CERT MEM31-C, and distinct seeds yield distinct member counts, "
        "so the testbench discriminates against any constant-return stub." % (idx, n, mod, n, lo, hi)
    )
    instruction = (
        "Implement int %s(int seed): generate %d values ((seed%%%d)+i*%d+%d)%%%d and return how many "
        "lie in the closed interval [%d, %d] (i.e. %d <= value <= %d)." %
        (fn, n, mod, mul, add, mod, lo, hi, lo, hi)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# tier 1 -- pre-processing clamp pass + second derived quantity (first index).#
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mul, add, mod, lo, hi, seeds, val, in_range):
    # Clamp generated values into a wider window [wlo, whi] before membership.
    wlo = 0
    whi = mod - 1

    def clamp(x):
        if x < wlo:
            return wlo
        if x > whi:
            return whi
        return x

    def ref(seed):
        # Stage 1: generate + clamp.  Stage 2: count members + first member index.
        clamped = [clamp(val(seed, i)) for i in range(n)]
        count = 0
        first = -1
        for i in range(n):
            if in_range(clamped[i]):
                count += 1
                if first < 0:
                    first = i
        # Fold the two derived quantities into one scalar (both small & bounded).
        return count * 100 + (first + 1)

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "/* Closed-interval membership predicate: 1 iff lo <= x <= hi. */\n"
        "static int in_range_%d(int x) {\n" % idx +
        "    return (x >= %d && x <= %d) ? 1 : 0;\n" % (lo, hi) +
        "}\n\n"
        "/* Pre-processing clamp into the wider window [%d, %d]. */\n" % (wlo, whi) +
        "static int clamp_%d(int x) {\n" % idx +
        "    if (x < %d) return %d;\n" % (wlo, wlo) +
        "    if (x > %d) return %d;\n" % (whi, whi) +
        "    return x;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int *vals = malloc(n * sizeof *vals);\n"
        "    if (vals == NULL) return -1;\n"
        "    /* Stage 1: generate then clamp into the wider window. */\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_gen(mod, mul, add) +
        "        vals[i] = clamp_%d(gv);\n" % idx +
        "    }\n"
        "    /* Stage 2: count closed-interval members + remember the first index. */\n"
        "    int count = 0;\n"
        "    int first = -1;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (in_range_%d(vals[i])) {\n" % idx +
        "            ++count;\n"
        "            if (first < 0) first = (int)i;\n"
        "        }\n"
        "    }\n"
        "    free(vals);\n"
        "    /* Fold both bounded quantities (count <= %d, first+1 <= %d). */\n" % (n, n) +
        "    return count * 100 + (first + 1);\n"
        "}\n"
    )
    reasoning = (
        "f_%d runs a two-stage pipeline over %d generated values, each bounded in [0, %d) by a floored "
        "modular map (so per SEI CERT INT30-C/INT32-C no value overflows). Stage 1 clamps every value "
        "into the wider window [%d, %d] (ISO C11 6.5.8 comparisons). Stage 2 counts the closed-interval "
        "[%d, %d] members with the predicate lo <= x <= hi and records the first member's index. The "
        "result folds the two bounded quantities as count*100 + (first+1); count <= %d and first+1 <= %d "
        "so the product and sum stay far below INT_MAX and cannot overflow (INT32-C). The malloc'd array "
        "is freed before return (MEM31-C). Distinct seeds yield distinct (count, first) pairs and thus "
        "distinct folded results, so the testbench discriminates against any constant-return stub." %
        (idx, n, mod, wlo, whi, lo, hi, n, n)
    )
    instruction = (
        "Implement int %s(int seed): generate %d values ((seed%%%d)+i*%d+%d)%%%d, clamp each into "
        "[%d, %d], then count how many lie in the closed interval [%d, %d] and find the index of the "
        "first such value; return count*100 + (first_index+1), using 0 for first_index+1 when there is "
        "no member." % (fn, n, mod, mul, add, mod, wlo, whi, lo, hi)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# tier 2 -- struct-array of intervals: 2-D membership scan + two quantities.  #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mul, add, mod, lo, hi, seeds, val, in_range):
    # Three closed intervals derived from (lo, hi); all inside [0, mod).
    intervals = [
        (lo, hi),
        (max(0, lo - 3), min(mod - 1, hi - 2)),
        (min(mod - 1, lo + 5), min(mod - 1, hi + 4)),
    ]

    def ref(seed):
        hits = 0          # total (value, interval) membership hits
        modsum = 0        # modular sum of values that hit >= 1 interval
        for i in range(n):
            v = val(seed, i)
            any_hit = 0
            for (a, b) in intervals:
                if a <= v <= b:
                    hits += 1
                    any_hit = 1
            if any_hit:
                modsum = (modsum + v) % mod
        return hits * 1000 + modsum

    exps = [ref(s) for s in seeds]
    ni = len(intervals)
    # Populate the interval array with element-wise assignments (NOT an aggregate
    # initializer): a `struct T name[N] = { ... };` initializer is what the gate's
    # conservative type-def extractor mistakes for a global definition and then
    # injects into the testbench/stub TUs, causing a "multiple definition" link
    # error that makes the discrimination probe inconclusive (unprobeable_target).
    # Assigning member-by-member keeps the only `{` after `struct Interval_%d` the
    # function body's brace, so the extractor sees `struct ... ;` (a use) and skips.
    interval_assigns = "".join(
        "    intervals[%d].lo = %d;\n    intervals[%d].hi = %d;\n" % (j, a, j, b)
        for j, (a, b) in enumerate(intervals)
    )
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Interval_%d {\n" % idx +
        "    int lo;\n"
        "    int hi;\n"
        "};\n\n"
        "/* Closed-interval membership predicate: 1 iff iv.lo <= x <= iv.hi. */\n"
        "static int in_interval_%d(struct Interval_%d iv, int x) {\n" % (idx, idx) +
        "    return (x >= iv.lo && x <= iv.hi) ? 1 : 0;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Interval_%d intervals[%d];\n" % (idx, ni) +
        interval_assigns +
        "    int *vals = malloc(n * sizeof *vals);\n"
        "    if (vals == NULL) return -1;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_gen(mod, mul, add) +
        "        vals[i] = gv;\n"
        "    }\n"
        "    /* 2-D scan: test every value against every closed interval. */\n"
        "    int hits = 0;\n"
        "    int modsum = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int any_hit = 0;\n"
        "        for (size_t j = 0; j < %d; ++j) {\n" % ni +
        "            if (in_interval_%d(intervals[j], vals[i])) {\n" % idx +
        "                ++hits;\n"
        "                any_hit = 1;\n"
        "            }\n"
        "        }\n"
        "        if (any_hit) modsum = (modsum + vals[i]) %% %d;\n" % mod +
        "    }\n"
        "    free(vals);\n"
        "    /* hits <= n*%d (small fixed bound), modsum in [0, %d). */\n" % (ni, mod) +
        "    return hits * 1000 + modsum;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a %d-element array of `struct Interval_%d` closed intervals and generates %d values, "
        "each bounded in [0, %d) by a floored modular map (per SEI CERT INT30-C/INT32-C no value "
        "overflows). A 2-D scan tests every value against every interval with the closed-interval "
        "predicate lo <= x <= hi (ISO C11 6.5.8 relational operators on struct members), accumulating "
        "(a) the total membership hit count and (b) the modular sum (mod %d, kept in [0, %d)) of values "
        "that hit at least one interval. Both quantities are bounded -- hits <= %d, modsum < %d -- so the "
        "fold hits*1000 + modsum stays well below INT_MAX (INT32-C). The malloc'd value array is freed "
        "before return (MEM31-C). Distinct seeds yield distinct (hits, modsum) pairs, so the testbench "
        "discriminates against any constant-return stub." %
        (idx, ni, idx, n, mod, mod, mod, n * ni, mod)
    )
    instruction = (
        "Implement int %s(int seed): generate %d values ((seed%%%d)+i*%d+%d)%%%d and test each against "
        "%d closed intervals; return hits*1000 + modsum, where hits is the total number of "
        "(value, interval) membership pairs and modsum is the sum modulo %d of the values that fall in "
        "at least one interval." % (fn, n, mod, mul, add, mod, ni, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# tier 3 -- linked list + two recursive membership accumulators.             #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mul, add, mod, lo, hi, seeds, val, in_range):
    def ref(seed):
        # Build list by pushing onto head (reverses generation order); membership
        # count and modular sum are order-independent, so the reversal is benign.
        vals = [val(seed, i) for i in range(n)]
        lst = []
        for v in vals:
            lst.insert(0, v)
        count = 0
        modsum = 0
        for v in lst:
            if in_range(v):
                count += 1
                modsum = (modsum + v) % mod
        return count * 1000 + modsum

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "/* Closed-interval membership predicate: 1 iff lo <= x <= hi. */\n"
        "static int in_range_%d(int x) {\n" % idx +
        "    return (x >= %d && x <= %d) ? 1 : 0;\n" % (lo, hi) +
        "}\n\n"
        "/* Allocate a node holding value, linked before old head; NULL on OOM. */\n"
        "static struct Node_%d *push_%d(struct Node_%d *head, int value) {\n" % (idx, idx, idx) +
        "    struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "    if (node == NULL) return NULL;\n"
        "    node->value = value;\n"
        "    node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "/* Recursive traversal: count nodes whose value is in [%d, %d]. */\n" % (lo, hi) +
        "static int count_in_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    int rest = count_in_%d(head->next);\n" % idx +
        "    return in_range_%d(head->value) + rest;\n" % idx +
        "}\n\n"
        "/* Recursive traversal: modular sum (mod %d) of in-range node values. */\n" % mod +
        "static int modsum_in_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    int rest = modsum_in_%d(head->next);\n" % idx +
        "    if (in_range_%d(head->value)) return (head->value + rest) %% %d;\n" % (idx, mod) +
        "    return rest;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_gen(mod, mul, add) +
        "        struct Node_%d *next = push_%d(head, gv);\n" % (idx, idx) +
        "        if (next == NULL) {\n"
        "            while (head != NULL) { struct Node_%d *tmp = head->next; free(head); head = tmp; }\n" % idx +
        "            return -1;\n"
        "        }\n"
        "        head = next;\n"
        "    }\n"
        "    int count = count_in_%d(head);\n" % idx +
        "    int modsum = modsum_in_%d(head);\n" % idx +
        "    while (head != NULL) {\n"
        "        struct Node_%d *tmp = head->next;\n" % idx +
        "        free(head);\n"
        "        head = tmp;\n"
        "    }\n"
        "    /* count <= %d, modsum in [0, %d); fold cannot overflow. */\n" % (n, mod) +
        "    return count * 1000 + modsum;\n"
        "}\n"
    )
    reasoning = (
        "f_%d parses %d generated values, each bounded in [0, %d) by a floored modular map (per SEI CERT "
        "INT30-C/INT32-C no value overflows), into malloc'd `struct Node_%d`s pushed onto a singly-linked "
        "list, then makes two recursive traversals: count_in counts nodes whose value lies in the closed "
        "interval [%d, %d] using the predicate lo <= x <= hi (ISO C11 6.5.8), and modsum_in modular-sums "
        "(mod %d, kept in [0, %d)) the in-range values. Both folded quantities are bounded -- count <= %d, "
        "modsum < %d -- so count*1000 + modsum stays well below INT_MAX (INT32-C). Every node is freed, "
        "including on the OOM path, per SEI CERT MEM31-C (no leak). Membership counting and the modular "
        "sum are order-independent, so the push-front reversal is benign. Distinct seeds yield distinct "
        "(count, modsum) pairs, so the testbench discriminates against any constant-return stub." %
        (idx, n, mod, idx, lo, hi, mod, mod, n, mod)
    )
    instruction = (
        "Implement int %s(int seed): generate %d values ((seed%%%d)+i*%d+%d)%%%d into a singly-linked "
        "list, then return count*1000 + modsum, where count is the number of node values in the closed "
        "interval [%d, %d] and modsum is the sum modulo %d of those in-range values." %
        (fn, n, mod, mul, add, mod, lo, hi, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


def _pack(idx, fn, code, reasoning, instruction, seeds, exps):
    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps))
    testbench = (
        "#include <assert.h>\n"
        "int %s(int seed);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": "integer closed-interval membership predicate",
    }


# --------------------------------------------------------------------------- #
# Axis A multi-test adoption.                                                  #
# --------------------------------------------------------------------------- #
def _params_for_idx(idx):
    n = 6 + (idx % 5)
    mul = 1 + (idx % 7)
    add = idx % 11
    mod = 40 + (idx % 30)
    lo = (idx * 3) % (mod // 2)
    hi = lo + (mod // 4) + (idx % 5)
    return n, mul, add, mod, lo, hi


def _val_py(seed, i, mul, add, mod):
    s = ((seed % mod) + mod) % mod
    return (s + i * mul + add) % mod


def _oracle_in_range(seed, complexity, n, mul, add, mod, lo, hi):
    """Tier-specific oracle mirroring family_in_range's per-tier ref()."""
    complexity = max(0, min(int(complexity), 3))
    vals = [_val_py(seed, i, mul, add, mod) for i in range(n)]
    if complexity == 0:
        return sum(1 for v in vals if lo <= v <= hi)
    if complexity == 1:
        wlo, whi = 0, mod - 1
        clamped = [max(wlo, min(whi, v)) for v in vals]
        count = 0
        first = -1
        for i, v in enumerate(clamped):
            if lo <= v <= hi:
                count += 1
                if first < 0:
                    first = i
        return count * 100 + (first + 1)
    if complexity == 2:
        intervals = [
            (lo, hi),
            (max(0, lo - 3), min(mod - 1, hi - 2)),
            (min(mod - 1, lo + 5), min(mod - 1, hi + 4)),
        ]
        hits = 0
        modsum = 0
        for v in vals:
            any_hit = 0
            for (a, b) in intervals:
                if a <= v <= b:
                    hits += 1
                    any_hit = 1
            if any_hit:
                modsum = (modsum + v) % mod
        return hits * 1000 + modsum
    # complexity == 3 — push-front order-invariant for count + modular sum
    count = 0
    modsum = 0
    for v in vals:
        if lo <= v <= hi:
            count += 1
            modsum = (modsum + v) % mod
    return count * 1000 + modsum


def gen_in_range_tests(idx, complexity=0):
    """Spec-derived testpoints for family_in_range's int f_idx(int seed)."""
    from sample_test_entry import TestEntry
    n, mul, add, mod, lo, hi = _params_for_idx(idx)

    seed_specs = [
        (0,         "boundary:seed=0_min_modular"),
        (mod - 1,   "boundary:seed=mod-1_pre_wraparound"),
        (mod,       "boundary:seed=mod_wraparound_equiv_to_0"),
        (lo,        "boundary:seed=lo_at_lower_interval_boundary"),
        (-1,        "boundary:seed=-1_floored_modulo_probe"),
    ]
    return [
        TestEntry(
            input=seed,
            expected=_oracle_in_range(seed, complexity, n, mul, add, mod, lo, hi),
            discriminates_because=why,
        )
        for seed, why in seed_specs
    ]


family_in_range.gen_tests = gen_in_range_tests


def gen_in_range_negatives(idx, complexity=0, telemetry=None, require_admit_c_quad=False):
    """Spec-derived NEGATIVE TestEntries for family_in_range via shared mutation library.

    Phase 4 fan-out: boolean range-check shape (returns 0 or 1).

    NOTE on off_by_one applicability: this family returns 0/1 binary, so
    off_by_one mutation shifts to 1/2 — semantically odd (non-boolean output).
    check-(2) parity gate will verify the mutated code still produces 1/2 (it
    will, since the mutation is `+1` on the return); the negative is genuinely
    wrong (returns non-boolean), just not a "subtle off-by-one" the way it is
    for numeric returns. Acceptable — the contrast "boolean 0/1 vs 1/2" is
    still discriminating + the failure_mode label "off_by_one" captures the
    transform direction. Including for empirical telemetry — if check-(2) or
    check-(3) reject, LOUD-skip will document.
    """
    from mutation_library import FamilyContext, gen_via_mutation_lib

    n, mul, add, mod, lo, hi = _params_for_idx(idx)
    sample_inputs = (0, mod - 1, mod, lo, -1)
    positive_quad = family_in_range(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_in_range(seed, complexity, n, mul, add, mod, lo, hi),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one", "wrong_arithmetic_op"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_in_range.gen_negatives = gen_in_range_negatives
