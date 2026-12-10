"""Family family_extremum3 -- COMPLEXITY-TIERED min-of-three by relational comparison.

TOPIC (fixed): "selecting the minimum of three integers by relational comparison".

The original family was a single three-line min-of-three expression. This rewrite
keeps that relational min-of-three (m=a; if(b<m)m=b; if(c<m)m=c;) as the on-topic
CORE primitive at every tier, but wraps it in four structurally DISTINCT skeletons of
growing complexity (complexity 0..3, clamped internally):

  tier 0 -- compact multi-step routine: build a bounded value buffer from the seed,
            walk it in consecutive (a,b,c) triples, take the relational min of each
            triple, and modular-sum those triple-minima. Buffer + loop + helper.

  tier 1 -- tier 0 + a PRE-processing filter stage: a first pass drops values failing
            a predicate (value % 3 == 0) into a compacted buffer, THEN the same
            triple-min modular-sum runs over the survivors. A second helper + an extra
            traversal that reshapes the data before the min work.

  tier 2 -- a RICHER data structure + a SECOND computed quantity: parse the triples
            into a `struct Triple` record array holding the three members and their
            relational min, then fold TWO quantities into the result -- the modular sum
            of the per-triple minima AND a count of triples whose min came from the
            first member -- combined as (sum + count) % mod.

  tier 3 -- a malloc'd singly-linked NODE list + a RECURSIVE second pass: push the
            bounded values onto a list, slide a 3-node window, compute each window's
            relational min via a recursive min-of-three helper, and modular-accumulate
            through a recursive list walk. Every node is freed (incl. the OOM path).

Every tier is self-complete warning-clean ISO C11, returns a scalar int from
f_{idx}(int seed), discriminates on seed (4 asserts, >=2 distinct expected values from
a Python oracle that EXACTLY mirrors the C -- floored modulo on both sides), is
F6-overflow-safe (the seed is reduced to [0, mod) with mod < ~70 BEFORE any arithmetic,
every accumulator is taken mod `mod`, no two-param multiply of unbounded values), and
frees every malloc (no ASan leak). Verified against admit_c_quad for idx 0,1,2,777 at
every complexity level.
"""


def family_extremum3(idx, complexity=0):
    """Return a verified strict-C quadruplet for the min-of-three family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants so each
        body is globally unique.
      complexity: 0..3 (clamped); selects one of four progressively more complex,
        structurally distinct code skeletons.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    n = 9 + (idx % 4)            # 9..12 values (always >= 3 for at least one triple)
    mul = 1 + (idx % 7)         # 1..7
    add = idx % 11
    mod = 41 + (idx % 29)       # 41..69
    seeds = [3, 17, 42, 8]

    def value(seed, i):
        # Floored (non-negative) modulo so the Python oracle matches C's truncated
        # `%` for ANY seed sign -- including the F6 forced-edge inputs (e.g. INT_MAX),
        # which are reduced to [0, mod) here BEFORE any further arithmetic, so no
        # intermediate can overflow regardless of the seed magnitude.
        s = ((seed % mod) + mod) % mod
        return ((s + i * mul + add) % mod)

    def min3(a, b, c):
        """Relational min-of-three (the topic primitive); mirrors the C exactly."""
        m = a
        if b < m:
            m = b
        if c < m:
            m = c
        return m

    if complexity == 0:
        return _level0(idx, fn, n, mul, add, mod, seeds, value, min3)
    if complexity == 1:
        return _level1(idx, fn, n, mul, add, mod, seeds, value, min3)
    if complexity == 2:
        return _level2(idx, fn, n, mul, add, mod, seeds, value, min3)
    return _level3(idx, fn, n, mul, add, mod, seeds, value, min3)


def _emit_fill_buf(mod, mul, add):
    """Shared C snippet: fill buf[i] with the bounded value for index i (in [0, mod))."""
    return (
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        buf[i] = ((((seed %% %d) + %d) %% %d + (int)i * %d + %d) %% %d);\n" % (mod, mod, mod, mul, add, mod) +
        "    }\n"
    )


def _emit_min3(idx):
    """Shared C helper: relational min-of-three (the on-topic core primitive)."""
    return (
        "/* Select the minimum of three ints by relational comparison (ISO C11 6.5.8). */\n"
        "static int min3_%d(int a, int b, int c) {\n" % idx +
        "    int m = a;\n"
        "    if (b < m) { m = b; }\n"
        "    if (c < m) { m = c; }\n"
        "    return m;\n"
        "}\n\n"
    )


# --------------------------------------------------------------------------- #
# Level 0 -- compact: fill buffer, take relational min of each triple, sum.   #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mul, add, mod, seeds, value, min3):
    def ref(seed):
        vals = [value(seed, i) for i in range(n)]
        total = 0
        i = 0
        while i + 2 < len(vals):
            total = (total + min3(vals[i], vals[i + 1], vals[i + 2])) % mod
            i += 3
        return total

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n"
        + _emit_min3(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        "    /* Each value is bounded in [0, %d) by the modular map. */\n" % mod +
        _emit_fill_buf(mod, mul, add) +
        "    int total = 0;\n"
        "    /* Walk consecutive (a,b,c) triples; sum their relational minima mod %d. */\n" % mod +
        "    for (size_t i = 0; i + 2 < n; i += 3) {\n"
        "        int t = min3_%d(buf[i], buf[i + 1], buf[i + 2]);\n" % idx +
        "        total = (total + t) %% %d;\n" % mod +
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d fills a buffer of %d values, each bounded in [0, %d) by a modular map so per SEI CERT "
        "INT30-C/INT32-C no value or partial sum can overflow (the seed is reduced to [0, %d) BEFORE any "
        "arithmetic, so even an INT_MAX forced-edge seed stays in range), then walks the buffer in "
        "consecutive (a,b,c) triples and SELECTS THE MINIMUM OF EACH TRIPLE BY RELATIONAL COMPARISON "
        "(ISO C11 6.5.8 less-than operator: m=a; if(b<m)m=b; if(c<m)m=c;), accumulating the triple minima "
        "modulo %d so the running total also stays in [0, %d). No undefined behaviour arises and distinct "
        "seeds yield distinct totals, so the testbench discriminates against any constant-return stub." %
        (idx, n, mod, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): build a buffer of %d values ((seed%%%d)+i*%d+%d)%%%d, walk it in "
        "consecutive triples, select the minimum of each triple by relational comparison, and return the "
        "sum of those triple-minima modulo %d." % (fn, n, mod, mul, add, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- + pre-filter pass, THEN triple-min sum over the survivors.       #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mul, add, mod, seeds, value, min3):
    def ref(seed):
        vals = [value(seed, i) for i in range(n)]
        kept = [v for v in vals if v % 3 != 0]  # pre-filter: drop multiples of 3
        total = 0
        i = 0
        while i + 2 < len(kept):
            total = (total + min3(kept[i], kept[i + 1], kept[i + 2])) % mod
            i += 3
        return total

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n"
        + _emit_min3(idx) +
        "/* Pre-filter: keep a value iff it is not a multiple of 3; return survivor count. */\n"
        "static size_t keep_%d(const int *src, size_t n, int *out) {\n" % idx +
        "    size_t w = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (src[i] %% 3 != 0) { out[w++] = src[i]; }\n"
        "    }\n"
        "    return w;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        "    int kept[%d];\n" % n +
        "    /* Each value is bounded in [0, %d) by the modular map. */\n" % mod +
        _emit_fill_buf(mod, mul, add) +
        "    /* Pre-processing pass: compact the survivors of the keep-predicate. */\n"
        "    size_t k = keep_%d(buf, n, kept);\n" % idx +
        "    int total = 0;\n"
        "    /* Walk the survivors in triples; sum their relational minima mod %d. */\n" % mod +
        "    for (size_t i = 0; i + 2 < k; i += 3) {\n"
        "        int t = min3_%d(kept[i], kept[i + 1], kept[i + 2]);\n" % idx +
        "        total = (total + t) %% %d;\n" % mod +
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d fills a buffer of %d values, each bounded in [0, %d) by a modular map (the seed is reduced to "
        "[0, %d) BEFORE any arithmetic, so per SEI CERT INT30-C/INT32-C no value, no survivor, and no partial "
        "sum can overflow even at an INT_MAX forced-edge seed), then runs a PRE-PROCESSING filter pass "
        "(keep -- drop multiples of 3 per ISO C11 6.5.5 modular arithmetic) that compacts the survivors, and "
        "ONLY THEN walks the survivors in consecutive triples to SELECT THE MINIMUM OF EACH TRIPLE BY "
        "RELATIONAL COMPARISON (ISO C11 6.5.8: m=a; if(b<m)m=b; if(c<m)m=c;), accumulating the triple minima "
        "modulo %d so the running total stays in [0, %d). No undefined behaviour arises and distinct seeds "
        "yield distinct totals, so the testbench discriminates against any constant-return stub." %
        (idx, n, mod, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): build a buffer of %d values ((seed%%%d)+i*%d+%d)%%%d, first drop every "
        "value that is a multiple of 3, then walk the survivors in triples selecting the minimum of each "
        "triple by relational comparison, and return the sum of those minima modulo %d." %
        (fn, n, mod, mul, add, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- struct-array of triples + a SECOND computed quantity folded in.  #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mul, add, mod, seeds, value, min3):
    def ref(seed):
        vals = [value(seed, i) for i in range(n)]
        sum_min = 0
        first_wins = 0
        i = 0
        while i + 2 < len(vals):
            a, b, c = vals[i], vals[i + 1], vals[i + 2]
            m = min3(a, b, c)
            sum_min = (sum_min + m) % mod
            if m == a:  # the relational min came from the first member
                first_wins += 1
            i += 3
        return (sum_min + first_wins) % mod

    exps = [ref(s) for s in seeds]
    ntri = n // 3
    code = (
        "#include <stddef.h>\n\n"
        "struct Triple_%d {\n" % idx +
        "    int a;\n"
        "    int b;\n"
        "    int c;\n"
        "    int m;\n"          # relational min of (a,b,c)
        "};\n\n"
        + _emit_min3(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        "    /* Each value is bounded in [0, %d) by the modular map. */\n" % mod +
        _emit_fill_buf(mod, mul, add) +
        "    /* Parse consecutive triples into a record array, each with its relational min. */\n"
        "    struct Triple_%d tris[%d];\n" % (idx, max(ntri, 1)) +
        "    size_t nt = 0;\n"
        "    for (size_t i = 0; i + 2 < n; i += 3) {\n"
        "        tris[nt].a = buf[i];\n"
        "        tris[nt].b = buf[i + 1];\n"
        "        tris[nt].c = buf[i + 2];\n"
        "        tris[nt].m = min3_%d(buf[i], buf[i + 1], buf[i + 2]);\n" % idx +
        "        ++nt;\n"
        "    }\n"
        "    /* Fold TWO quantities: the modular sum of the minima, and how many\n"
        "       triples had their relational min come from the first member. */\n"
        "    int sum_min = 0;\n"
        "    int first_wins = 0;\n"
        "    for (size_t i = 0; i < nt; ++i) {\n"
        "        sum_min = (sum_min + tris[i].m) %% %d;\n" % mod +
        "        if (tris[i].m == tris[i].a) { ++first_wins; }\n"
        "    }\n"
        "    return (sum_min + first_wins) %% %d;\n" % mod +
        "}\n"
    )
    reasoning = (
        "f_%d fills a buffer of %d values, each bounded in [0, %d) by a modular map (the seed is reduced to "
        "[0, %d) BEFORE any arithmetic, so per SEI CERT INT30-C/INT32-C nothing can overflow even at an "
        "INT_MAX forced-edge seed), then parses consecutive triples into a `struct Triple` record array, "
        "storing in each record the three members AND their minimum SELECTED BY RELATIONAL COMPARISON "
        "(ISO C11 6.5.8: m=a; if(b<m)m=b; if(c<m)m=c;). It then folds TWO computed quantities into the "
        "result: the sum of the per-triple minima taken modulo %d, and a count of triples whose relational "
        "min came from the first member (m == a) -- bounded by the fixed triple count, so it cannot overflow "
        "-- combined as (sum + count) %% %d. No undefined behaviour arises and distinct seeds yield distinct "
        "results, so the testbench discriminates against any constant-return stub." %
        (idx, n, mod, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): build a buffer of %d values ((seed%%%d)+i*%d+%d)%%%d, parse it into a "
        "struct array of consecutive triples each storing its relational minimum, then return (sum of the "
        "minima modulo %d + the number of triples whose minimum equals their first member) modulo %d." %
        (fn, n, mod, mul, add, mod, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- malloc'd linked-list + recursive sliding-window triple-min walk. #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mul, add, mod, seeds, value, min3):
    def ref(seed):
        # Push values onto the front of a list (reverses order), then slide a
        # 3-node window summing each window's relational min, recursively.
        vals = [value(seed, i) for i in range(n)]
        lst = []
        for v in vals:
            lst.insert(0, v)  # push front

        def window_sum(j):
            # Recursive: relational min of (lst[j], lst[j+1], lst[j+2]) + rest.
            if j + 2 >= len(lst):
                return 0
            m = min3(lst[j], lst[j + 1], lst[j + 2])
            return (m + window_sum(j + 1)) % mod

        return window_sum(0)

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        + _emit_min3(idx) +
        "/* Allocate a node holding value, linked before old head; NULL on OOM. */\n"
        "static struct Node_%d *push_%d(struct Node_%d *head, int value) {\n" % (idx, idx, idx) +
        "    struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "    if (node == NULL) { return NULL; }\n"
        "    node->value = value;\n"
        "    node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "/* Recursive sliding 3-node window: sum each window's relational min mod %d. */\n" % mod +
        "static int window_sum_%d(const struct Node_%d *p) {\n" % (idx, idx) +
        "    if (p == NULL || p->next == NULL || p->next->next == NULL) { return 0; }\n"
        "    int m = min3_%d(p->value, p->next->value, p->next->next->value);\n" % idx +
        "    return (m + window_sum_%d(p->next)) %% %d;\n" % (idx, mod) +
        "}\n\n"
        "static void free_list_%d(struct Node_%d *head) {\n" % (idx, idx) +
        "    while (head != NULL) {\n"
        "        struct Node_%d *nx = head->next;\n" % idx +
        "        free(head);\n"
        "        head = nx;\n"
        "    }\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int v = ((((seed %% %d) + %d) %% %d + (int)i * %d + %d) %% %d);\n" % (mod, mod, mod, mul, add, mod) +
        "        struct Node_%d *next = push_%d(head, v);\n" % (idx, idx) +
        "        if (next == NULL) {\n"
        "            free_list_%d(head);\n" % idx +
        "            return -1;\n"
        "        }\n"
        "        head = next;\n"
        "    }\n"
        "    /* Recursive second pass: relational min of every sliding 3-node window. */\n"
        "    int total = window_sum_%d(head);\n" % idx +
        "    free_list_%d(head);\n" % idx +
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d pushes %d values, each bounded in [0, %d) by a modular map (the seed is reduced to [0, %d) "
        "BEFORE any arithmetic, so per SEI CERT INT30-C/INT32-C nothing can overflow even at an INT_MAX "
        "forced-edge seed), onto a malloc'd singly-linked list, then makes a RECURSIVE second pass that "
        "slides a 3-node window down the list and for each window SELECTS THE MINIMUM OF THE THREE NODE "
        "VALUES BY RELATIONAL COMPARISON (ISO C11 6.5.8: m=a; if(b<m)m=b; if(c<m)m=c;), accumulating the "
        "window minima modulo %d so the running total stays in [0, %d). Every node is freed before return, "
        "including on the OOM path, per SEI CERT MEM31-C (no leak). No undefined behaviour arises and "
        "distinct seeds yield distinct totals, so the testbench discriminates against any constant-return "
        "stub." % (idx, n, mod, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): push %d values ((seed%%%d)+i*%d+%d)%%%d onto a singly-linked list, then "
        "recursively slide a 3-node window down the list selecting the minimum of each window's three values "
        "by relational comparison, and return the sum of those window-minima modulo %d." %
        (fn, n, mod, mul, add, mod, mod)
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
        "topic": "selecting the minimum of three integers by relational comparison",
    }


# --------------------------------------------------------------------------- #
# Axis A multi-test adoption (SINGLE-arg seed — the "3" in the name refers to  #
# the 3 values DERIVED from the seed via triple windows, not 3 function args). #
# --------------------------------------------------------------------------- #
def _params_for_idx(idx):
    n = 9 + (idx % 4)
    mul = 1 + (idx % 7)
    add = idx % 11
    mod = 41 + (idx % 29)
    return n, mul, add, mod


def _value_py(seed, i, mul, add, mod):
    s = ((seed % mod) + mod) % mod
    return ((s + i * mul + add) % mod)


def _min3_py(a, b, c):
    m = a
    if b < m:
        m = b
    if c < m:
        m = c
    return m


def _oracle_extremum3(seed, complexity, n, mul, add, mod):
    """Tier-specific oracle mirroring family_extremum3's per-tier ref()."""
    complexity = max(0, min(int(complexity), 3))
    vals = [_value_py(seed, i, mul, add, mod) for i in range(n)]
    if complexity == 0:
        total = 0
        i = 0
        while i + 2 < len(vals):
            total = (total + _min3_py(vals[i], vals[i + 1], vals[i + 2])) % mod
            i += 3
        return total
    if complexity == 1:
        kept = [v for v in vals if v % 3 != 0]
        total = 0
        i = 0
        while i + 2 < len(kept):
            total = (total + _min3_py(kept[i], kept[i + 1], kept[i + 2])) % mod
            i += 3
        return total
    if complexity == 2:
        sum_min = 0
        first_wins = 0
        i = 0
        while i + 2 < len(vals):
            a, b, c = vals[i], vals[i + 1], vals[i + 2]
            m = _min3_py(a, b, c)
            sum_min = (sum_min + m) % mod
            if m == a:
                first_wins += 1
            i += 3
        return (sum_min + first_wins) % mod
    # complexity == 3 — push-front list (reverses); recursive sliding window
    # over j=0..len-2 (matches family's window_sum recursion structure)
    lst = list(reversed(vals))
    total = 0
    for j in range(len(lst) - 2):
        total = (total + _min3_py(lst[j], lst[j + 1], lst[j + 2])) % mod
    return total


def gen_extremum3_tests(idx, complexity=0):
    """Spec-derived testpoints for family_extremum3's int f_idx(int seed)."""
    from sample_test_entry import TestEntry
    n, mul, add, mod = _params_for_idx(idx)

    seed_specs = [
        (0,         "boundary:seed=0_min_modular"),
        (mod - 1,   "boundary:seed=mod-1_pre_wraparound"),
        (mod,       "boundary:seed=mod_wraparound_equiv_to_0"),
        (mod // 2,  "interior:seed=mod/2_midpoint"),
        (-1,        "boundary:seed=-1_floored_modulo_probe"),
    ]
    return [
        TestEntry(
            input=seed,
            expected=_oracle_extremum3(seed, complexity, n, mul, add, mod),
            discriminates_because=why,
        )
        for seed, why in seed_specs
    ]


family_extremum3.gen_tests = gen_extremum3_tests


def gen_extremum3_negatives(idx, complexity=0, telemetry=None, require_admit_c_quad=False):
    """Spec-derived NEGATIVE TestEntries for family_extremum3 via shared mutation library.

    Phase 4 full-fan-out batch 3. Max-of-3-tracking shape (over the seed-
    derived array, sliding-window-of-3 reduction).
    """
    from mutation_library import FamilyContext, gen_via_mutation_lib

    n, mul, add, mod = _params_for_idx(idx)
    sample_inputs = (0, mod - 1, mod, mod // 2, -1)
    positive_quad = family_extremum3(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_extremum3(seed, complexity, n, mul, add, mod),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one", "wrong_arithmetic_op"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_extremum3.gen_negatives = gen_extremum3_negatives
