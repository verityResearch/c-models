"""Topic family: clamping an integer into an inclusive range.

COMPLEXITY-TIERED into four structurally DISTINCT skeletons (complexity 0..3,
clamped internally). Every tier stays on-topic -- the load-bearing primitive is
clamp(x, lo, hi) = (x < lo) ? lo : (x > hi) ? hi : x -- but each tier wraps it in
a progressively richer routine instead of the original single-expression body:

  tier 0 -- compact multi-step routine: build a small array of seed-derived
            values (each bounded in [0, mod) by a modular map), clamp every value
            into [lo, hi] with a static helper, and return the SUM of the clamped
            values. Array + helper + accumulation loop (not a single expression).

  tier 1 -- tier 0 + a pre/post pipeline: a first pass OFFSETS each raw value
            (raw + bias, still bounded), a second helper clamps, and a final
            filter pass sums only the values that were actually moved by the
            clamp (i.e. saturated at a bound). Extra transform helper + filter.

  tier 2 -- richer data structure + a second computed quantity: parse values into
            a `struct Item {int raw; int clamped; int saturated;}` array, then
            fold TWO quantities into the result -- the sum of clamped values and
            the count of saturated items -- returning (clamped_sum + saturated_cnt).

  tier 3 -- singly-linked node list + recursion + two traversals: push seed values
            onto a malloc'd `struct Node` list, traverse once to clamp each node's
            value in place, then a RECURSIVE traversal sums the clamped values that
            lie strictly inside (lo, hi). A pointer-linked structure, a node
            builder, a recursive accumulator, and an explicit free walk.

Every tier is self-complete warning-clean ISO C11 (only bare <angle-bracket>
includes in code.c), the entry fn is f_{idx}(int seed) returning a scalar int,
discriminates on seed (4 asserts, >=2 distinct expected values from a Python
oracle that EXACTLY mirrors the C bit-for-bit, floored modulo on both sides), is
F6-overflow-safe (all values bounded in [0, mod) with mod < ~80 and a small fixed
count, so the bounded sum cannot overflow a 32-bit int; no two-param multiply of
unbounded values), and frees every malloc on every path.
"""


def family_clamp(idx, complexity=0):
    """Return a verified strict-C quadruplet for the integer-clamp family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants so
        every body is globally unique.
      complexity: 0..3 (clamped internally); selects one of four progressively
        more elaborate but on-topic code skeletons.

    Returns:
      A dict with keys instruction, reasoning, code, testbench, topic.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    # Deterministic, distinct per-idx parameters (kept small so everything stays
    # provably in range). lo < hi is guaranteed.
    n = 5 + (idx % 4)            # 5..8 values
    mul = 1 + (idx % 7)         # 1..7
    add = idx % 11              # 0..10
    mod = 40 + (idx % 30)       # 40..69  (values bounded in [0, mod), mod < 80)
    lo = idx % 13               # 0..12
    span = 8 + (idx % 17)       # 8..24
    hi = lo + span              # hi > lo always, hi < mod-ish but bound proved below

    def value_at(seed, i):
        # Floored (non-negative) modulo so the Python oracle matches C's truncated
        # `%` for ANY seed sign. For the family's positive seeds this equals the
        # plain modulo; it future-proofs C/Python parity against a negative seed.
        s = ((seed % mod) + mod) % mod
        return ((s + i * mul + add) % mod)

    def clamp(x):
        if x < lo:
            return lo
        if x > hi:
            return hi
        return x

    seeds = [3, 17, 42, 8]

    if complexity == 0:
        return _level0(idx, fn, n, mul, add, mod, lo, hi, seeds, value_at, clamp)
    if complexity == 1:
        return _level1(idx, fn, n, mul, add, mod, lo, hi, seeds, value_at, clamp)
    if complexity == 2:
        return _level2(idx, fn, n, mul, add, mod, lo, hi, seeds, value_at, clamp)
    return _level3(idx, fn, n, mul, add, mod, lo, hi, seeds, value_at, clamp)


# --------------------------------------------------------------------------- #
# Shared reasoning preamble: states the overflow bound once, cited everywhere. #
# --------------------------------------------------------------------------- #
def _bound_clause(n, mod, lo, hi):
    return (
        "Every input value is mapped into [0, %d) by a floored modular map, and "
        "clamp() returns one of lo=%d, hi=%d, or an in-range value, so each clamped "
        "value is bounded in [%d, %d]; the running sum of the %d clamped values is "
        "therefore bounded by %d, far below INT_MAX, so per SEI CERT INT30-C "
        "(unsigned wrap is avoided) and INT32-C (signed overflow cannot occur) no "
        "arithmetic overflows. clamp() itself uses only ISO C11 6.5.8 relational "
        "comparisons, which yield 0/1 and perform no arithmetic on the input."
        % (mod, lo, hi, lo, hi, n, n * hi)
    )


# --------------------------------------------------------------------------- #
# Level 0 -- compact: build value array, clamp each, sum. Helper + loop.       #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mul, add, mod, lo, hi, seeds, value_at, clamp):
    def ref(seed):
        total = 0
        for i in range(n):
            total += clamp(value_at(seed, i))
        return total

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n"
        "/* Clamp x into the inclusive range [lo, hi]. */\n"
        "static int clamp_%d(int x, int lo, int hi) {\n" % idx +
        "    if (x < lo) return lo;\n"
        "    if (x > hi) return hi;\n"
        "    return x;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int vals[%d];\n" % n +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int s = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "        vals[i] = (s + (int)i * %d + %d) %% %d;\n" % (mul, add, mod) +
        "    }\n"
        "    int total = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        total += clamp_%d(vals[i], %d, %d);\n" % (idx, lo, hi) +
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds an array of %d seed-derived values, clamps each into the "
        "inclusive range [%d, %d] with a static clamp helper, and returns the sum "
        "of the clamped values. %s Distinct seeds yield distinct clamped sums, so "
        "the testbench discriminates against any constant-return stub."
        % (idx, n, lo, hi, _bound_clause(n, mod, lo, hi))
    )
    instruction = (
        "Implement int %s(int seed): build %d values ((seed%%%d)+i*%d+%d)%%%d, clamp "
        "each into the inclusive range [%d, %d], and return the sum of the clamped "
        "values." % (fn, n, mod, mul, add, mod, lo, hi)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- tier0 + offset transform stage + saturated-only filter sum.       #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mul, add, mod, lo, hi, seeds, value_at, clamp):
    bias = 1 + (idx % 5)        # 1..5, keeps offset value bounded

    def ref(seed):
        total = 0
        for i in range(n):
            raw = value_at(seed, i)
            shifted = (raw + bias) % mod       # transform stage (still in [0, mod))
            c = clamp(shifted)
            if c != shifted:                   # only saturated (moved) values count
                total += c
        return total

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n"
        "/* Pre-process: shift a raw value by a bias, keeping it in [0, mod). */\n"
        "static int shift_%d(int raw, int bias, int mod) {\n" % idx +
        "    return (raw + bias) %% mod;\n"
        "}\n\n"
        "/* Clamp x into the inclusive range [lo, hi]. */\n"
        "static int clamp_%d(int x, int lo, int hi) {\n" % idx +
        "    if (x < lo) return lo;\n"
        "    if (x > hi) return hi;\n"
        "    return x;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int shifted[%d];\n" % n +
        "    /* Stage 1: build + offset-transform each value. */\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int s = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "        int raw = (s + (int)i * %d + %d) %% %d;\n" % (mul, add, mod) +
        "        shifted[i] = shift_%d(raw, %d, %d);\n" % (idx, bias, mod) +
        "    }\n"
        "    /* Stage 2: clamp, then filter -- sum only values the clamp moved. */\n"
        "    int total = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int c = clamp_%d(shifted[i], %d, %d);\n" % (idx, lo, hi) +
        "        if (c != shifted[i]) {\n"
        "            total += c;\n"
        "        }\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d runs a three-stage pipeline on %d seed-derived values: stage 1 offsets "
        "each raw value by a bias of %d modulo %d (a transform that keeps it in "
        "[0, %d)), stage 2 clamps each shifted value into [%d, %d], and a filter then "
        "sums only the values that the clamp actually moved (saturated at a bound). "
        "%s Distinct seeds yield distinct saturated sums, so the testbench "
        "discriminates against any constant-return stub."
        % (idx, n, bias, mod, mod, lo, hi, _bound_clause(n, mod, lo, hi))
    )
    instruction = (
        "Implement int %s(int seed): build %d values ((seed%%%d)+i*%d+%d)%%%d, shift "
        "each by +%d modulo %d, clamp into [%d, %d], and return the sum of only the "
        "values that the clamp changed (those saturated at a bound)."
        % (fn, n, mod, mul, add, mod, bias, mod, lo, hi)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- struct-array record + TWO folded quantities.                      #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mul, add, mod, lo, hi, seeds, value_at, clamp):
    def ref(seed):
        items = []
        for i in range(n):
            raw = value_at(seed, i)
            c = clamp(raw)
            items.append((raw, c, 1 if c != raw else 0))
        clamped_sum = 0
        saturated_cnt = 0
        for raw, c, sat in items:
            clamped_sum += c
            saturated_cnt += sat
        return clamped_sum + saturated_cnt

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n"
        "struct Item_%d {\n" % idx +
        "    int raw;\n"
        "    int clamped;\n"
        "    int saturated;\n"
        "};\n\n"
        "/* Clamp x into the inclusive range [lo, hi]. */\n"
        "static int clamp_%d(int x, int lo, int hi) {\n" % idx +
        "    if (x < lo) return lo;\n"
        "    if (x > hi) return hi;\n"
        "    return x;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Item_%d items[%d];\n" % (idx, n) +
        "    /* Build records: raw value, its clamp, and whether it saturated. */\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int s = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "        int raw = (s + (int)i * %d + %d) %% %d;\n" % (mul, add, mod) +
        "        int c = clamp_%d(raw, %d, %d);\n" % (idx, lo, hi) +
        "        items[i].raw = raw;\n"
        "        items[i].clamped = c;\n"
        "        items[i].saturated = (c != raw) ? 1 : 0;\n"
        "    }\n"
        "    /* Fold TWO quantities: sum of clamped values + count of saturated. */\n"
        "    int clamped_sum = 0;\n"
        "    int saturated_cnt = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        clamped_sum += items[i].clamped;\n"
        "        saturated_cnt += items[i].saturated;\n"
        "    }\n"
        "    return clamped_sum + saturated_cnt;\n"
        "}\n"
    )
    reasoning = (
        "f_%d parses %d seed-derived values into a `struct Item` record array, each "
        "record holding the raw value, its clamp into [%d, %d], and a saturated flag "
        "(set when the clamp moved the value). It then folds TWO quantities into the "
        "result: the sum of the clamped values plus the count of saturated items. "
        "%s The saturated count is at most %d, so adding it keeps the result well "
        "within range. Distinct seeds yield distinct (sum + count) results, so the "
        "testbench discriminates against any constant-return stub."
        % (idx, n, lo, hi, _bound_clause(n, mod, lo, hi), n)
    )
    instruction = (
        "Implement int %s(int seed): build %d values ((seed%%%d)+i*%d+%d)%%%d into a "
        "struct array recording each value's clamp into [%d, %d] and whether it "
        "saturated, then return the sum of the clamped values plus the number of "
        "saturated values." % (fn, n, mod, mul, add, mod, lo, hi)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- linked list + clamp-in-place traversal + recursive interior sum.  #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mul, add, mod, lo, hi, seeds, value_at, clamp):
    def ref(seed):
        # Push values onto head (order does not affect the final sum here).
        vals = [value_at(seed, i) for i in range(n)]
        lst = []
        for v in vals:
            lst.insert(0, v)
        # Traversal 1: clamp each node value in place.
        clamped = [clamp(v) for v in lst]
        # Traversal 2 (recursive in C): sum values strictly inside (lo, hi).
        total = 0
        for c in clamped:
            if lo < c < hi:
                total += c
        return total

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "/* Clamp x into the inclusive range [lo, hi]. */\n"
        "static int clamp_%d(int x, int lo, int hi) {\n" % idx +
        "    if (x < lo) return lo;\n"
        "    if (x > hi) return hi;\n"
        "    return x;\n"
        "}\n\n"
        "/* Allocate a node holding value, linked before old head; NULL on OOM. */\n"
        "static struct Node_%d *push_%d(struct Node_%d *head, int value) {\n" % (idx, idx, idx) +
        "    struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "    if (node == NULL) return NULL;\n"
        "    node->value = value;\n"
        "    node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "/* Traversal 2 (recursive): sum node values strictly inside (lo, hi). */\n"
        "static int sum_interior_%d(const struct Node_%d *head, int lo, int hi) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    int rest = sum_interior_%d(head->next, lo, hi);\n" % idx +
        "    if (head->value > lo && head->value < hi) return head->value + rest;\n"
        "    return rest;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Node_%d *head = NULL;\n" % idx +
        "    /* Build the list of seed-derived values. */\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int s = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "        int v = (s + (int)i * %d + %d) %% %d;\n" % (mul, add, mod) +
        "        struct Node_%d *next = push_%d(head, v);\n" % (idx, idx) +
        "        if (next == NULL) {\n"
        "            while (head != NULL) { struct Node_%d *tmp = head->next; free(head); head = tmp; }\n" % idx +
        "            return -1;\n"
        "        }\n"
        "        head = next;\n"
        "    }\n"
        "    /* Traversal 1: clamp every node value in place into [%d, %d]. */\n" % (lo, hi) +
        "    for (struct Node_%d *p = head; p != NULL; p = p->next) {\n" % idx +
        "        p->value = clamp_%d(p->value, %d, %d);\n" % (idx, lo, hi) +
        "    }\n"
        "    /* Traversal 2: recursively sum the values strictly inside (lo, hi). */\n"
        "    int total = sum_interior_%d(head, %d, %d);\n" % (idx, lo, hi) +
        "    while (head != NULL) {\n"
        "        struct Node_%d *tmp = head->next;\n" % idx +
        "        free(head);\n"
        "        head = tmp;\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d pushes %d seed-derived values onto a malloc'd singly-linked list, then "
        "makes two traversals: traversal 1 clamps every node's value in place into "
        "[%d, %d], and a recursive traversal 2 sums only the clamped values that lie "
        "strictly inside the open interval (%d, %d). %s Every node is freed before "
        "return (including on the OOM path) per SEI CERT MEM31-C, so there is no leak. "
        "Distinct seeds yield distinct interior sums, so the testbench discriminates "
        "against any constant-return stub."
        % (idx, n, lo, hi, lo, hi, _bound_clause(n, mod, lo, hi))
    )
    instruction = (
        "Implement int %s(int seed): push %d values ((seed%%%d)+i*%d+%d)%%%d onto a "
        "linked list, clamp every node's value into [%d, %d], then return the sum of "
        "the clamped values that fall strictly inside the open interval (%d, %d)."
        % (fn, n, mod, mul, add, mod, lo, hi, lo, hi)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                  #
# --------------------------------------------------------------------------- #
def _pack(idx, fn, code, reasoning, instruction, seeds, exps):
    asserts = "\n".join(
        "    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps)
    )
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
        "topic": "clamping an integer into an inclusive range",
    }


# --------------------------------------------------------------------------- #
# Axis A multi-test (gen-PR iter-1, spec.md §2 + §5; rule-9 Option (b))        #
#                                                                              #
# gen_clamp_tests yields spec-derived testpoints for the family's int f_idx(   #
# int seed) entry. Per rule-9 Option (b) + sp's binding parity-check (62c6c40),#
# testpoints are derived from the family's bounded input domain (NOT teacher-  #
# LLM-generated), and the test oracle is THIS function's own deterministic     #
# Python mirror — exactly what verify_testpoint_generators vets at family-vet  #
# time. Spec-derived seed picks exercise discrimination at:                    #
#   - seed=0 (minimum non-negative)                                            #
#   - seed=lo (sits at the lower clamp boundary)                               #
#   - seed=hi (sits at the upper clamp boundary)                               #
#   - seed=mod-1 (max seed before modular wraparound)                          #
#   - seed=mod (wraparound; oracle invariance test — should equal seed=0)      #
#                                                                              #
# The oracle MUST stay in sync with the four _level* oracles above. We mirror  #
# the per-tier logic here intentionally rather than refactor the 400-line      #
# family (a refactor is risk-vs-reward unfavorable for one family); sp's       #
# parity-check at family-vet time catches any drift (oracle disagrees with     #
# itself across the two implementations) before the family is admitted.        #
# --------------------------------------------------------------------------- #
def _params_for_idx(idx):
    """Mirror of the parameter derivation in family_clamp(). Single source-of-
    truth would be cleaner but requires the 400-LOC refactor; sp's parity-check
    is the drift-detector for the duplication."""
    n = 5 + (idx % 4)
    mul = 1 + (idx % 7)
    add = idx % 11
    mod = 40 + (idx % 30)
    lo = idx % 13
    span = 8 + (idx % 17)
    hi = lo + span
    bias = 1 + (idx % 5)  # only used at complexity 1
    return n, mul, add, mod, lo, hi, bias


def _clamp_py(x, lo, hi):
    if x < lo: return lo
    if x > hi: return hi
    return x


def _value_at_py(seed, i, n, mul, add, mod):
    s = ((seed % mod) + mod) % mod
    return ((s + i * mul + add) % mod)


def _oracle_clamp(seed, complexity, n, mul, add, mod, lo, hi, bias):
    """Tier-specific oracle. Must produce the same int as f_idx(seed) under
    every tier; sp's parity-check (62c6c40) gates this at family-vet time."""
    complexity = max(0, min(int(complexity), 3))
    vals_raw = [_value_at_py(seed, i, n, mul, add, mod) for i in range(n)]
    if complexity == 0:
        return sum(_clamp_py(v, lo, hi) for v in vals_raw)
    if complexity == 1:
        # Stage 1: shift each value; Stage 2: clamp; sum only saturated values
        total = 0
        for raw in vals_raw:
            shifted = (raw + bias) % mod
            c = _clamp_py(shifted, lo, hi)
            if c != shifted:
                total += c
        return total
    if complexity == 2:
        # Sum of clamped + count of saturated
        clamped_sum = 0
        saturated_cnt = 0
        for raw in vals_raw:
            c = _clamp_py(raw, lo, hi)
            clamped_sum += c
            if c != raw:
                saturated_cnt += 1
        return clamped_sum + saturated_cnt
    # complexity == 3
    # Sum clamped values strictly INSIDE the open interval (lo, hi)
    total = 0
    for raw in vals_raw:
        c = _clamp_py(raw, lo, hi)
        if lo < c < hi:
            total += c
    return total


def gen_clamp_tests(idx, complexity=0):
    """Spec-derived testpoints for family_clamp's int f_idx(int seed) entry.

    Per rule-9 Option (b): testpoints are derived from the family's BOUNDED
    INPUT DOMAIN (the seed's modular-mapped value space), not from teacher-LLM
    generation. The oracle (_oracle_clamp) is this module's deterministic
    Python mirror of the family's per-tier ref() — sp's parity-check
    (verify_testpoint_generators, 62c6c40) gates that the two stay in sync.

    Returns 5 spec-derived TestEntries per (idx, complexity), each tagged with
    discriminates_because so the deterministic trace renderer (axis D §3.4)
    can build the <thought> derivation from the field."""
    # Import inside the function to avoid load-time circular: scripts/all_families
    # imports candidate_families, which imports topic_families/* at glob time.
    from sample_test_entry import TestEntry
    n, mul, add, mod, lo, hi, bias = _params_for_idx(idx)

    # Spec-derived seed picks — each named via discriminates_because so the
    # trace renderer can cite WHY this seed pins a particular boundary.
    seed_specs = [
        (0,         "boundary:seed=0_min_nonneg"),
        (lo,        "boundary:seed=lo_at_lower_clamp_boundary"),
        (hi,        "boundary:seed=hi_at_upper_clamp_boundary"),
        (mod - 1,   "boundary:seed=mod-1_pre_wraparound"),
        (mod,       "boundary:seed=mod_wraparound_equiv_to_0"),
    ]
    return [
        TestEntry(
            input=seed,
            expected=_oracle_clamp(seed, complexity, n, mul, add, mod, lo, hi, bias),
            discriminates_because=why,
        )
        for seed, why in seed_specs
    ]


# Adoption (per spec.md §5.1 + the generate_candidates dispatcher at 6a79249):
# attaching gen_tests as a callable attribute is what the dispatcher's
# _has_gen_tests inspector picks up. _gen_tests_accepts_complexity then sees
# the `complexity` parameter and threads complexity through (237309c).
family_clamp.gen_tests = gen_clamp_tests


def gen_clamp_negatives(idx, complexity=0, telemetry=None, require_admit_c_quad=False):
    """Spec-derived NEGATIVE TestEntries for family_clamp via shared mutation library.

    Per c-models lead's iter-2 cadence Q4 redirect (2026-06-28T15:30Z): family
    role is DECLARE applicable failure modes + provide family-specific context;
    NOT re-implement mutation logic. Shared SSOT in scripts/mutation_library.py.

    Phase 1b (lead's mutate_code contract T16:30Z): passes ctx.original_code
    so the shared mutator's mutate_code can transform CORRECT source into
    BUGGY source for the DPO `rejected` payload. The 3 pre-emission gates
    in gen_via_mutation_lib enforce: (1) structural-differ + (2) oracle↔code
    parity + (3) full admit_c_quad round-trip rejection.

    family_clamp's applicable modes (iter-2 POC scope):
      - off_by_one          — clamp output +1 (mutate_code: +1 on all returns)
      - wrong_arithmetic_op — output *2 (mutate_code: first `+`↔`*` swap)
    """
    from mutation_library import FamilyContext, gen_via_mutation_lib

    n, mul, add, mod, lo, hi, bias = _params_for_idx(idx)
    sample_inputs = (0, lo, hi, mod - 1, mod, -1)
    # Build the positive quad to extract its `code` field as original_code.
    # Same idx/complexity invocation the candidate-pipeline uses for the
    # positive sample — the family's correct C source flows through here
    # via the same code path, ensuring oracle/code drift stays impossible.
    positive_quad = family_clamp(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            lo_boundary=lo,
            hi_boundary=hi,
            oracle=lambda seed: _oracle_clamp(seed, complexity, n, mul, add, mod, lo, hi, bias),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one", "wrong_arithmetic_op"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_clamp.gen_negatives = gen_clamp_negatives
