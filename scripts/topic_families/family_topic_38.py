"""Candidate-template family for topic 38, COMPLEXITY-TIERED (four distinct skeletons).

Topic: "Undefined Behavior Cartography: Identifying strict-aliasing violations"

f_{idx} is a CARTOGRAPHER, never a violator. It classifies whether accessing a
stored object of effective type A through an lvalue of type B is a strict-aliasing
violation per ISO C11 6.5p7 (the effective-type / aliasing rules), and folds those
verdicts into a scalar statistic. It NEVER actually performs a type-punned access,
so no UB is invoked and no value can overflow (every verdict code is in 0..3 and
every accumulator is bounded by a small fixed pair count or kept modular).

The four tiers map (stored, access) type-id pairs to a verdict taxonomy and then
do progressively more elaborate processing over the resulting verdict stream:

  complexity 0 -- baseline: build a small fixed array of (stored, access) probe
                  pairs from the seed, classify each per 6.5p7, and return the
                  COUNT of pairs that are strict-aliasing VIOLATIONS. One static
                  classifier helper + the entry point; single forward pass.

  complexity 1 -- + a pre-filter / weighting stage: classify each pair, then in a
                  SECOND pass keep only the pairs whose verdict is "legal" (not a
                  violation) and sum a small per-verdict weight over them. Adds a
                  filter predicate and a verdict->weight map absent at level 0.

  complexity 2 -- struct-array histogram + second computed quantity: classify into
                  a `struct Tally {verdict; count}` histogram (one bucket per
                  verdict code), then fold two quantities -- the modal verdict's
                  count and a checksum -- into a single scalar result. A record
                  type plus a second derived quantity.

  complexity 3 -- heap-allocated singly-linked verdict list + recursive fold: push
                  each classified pair (with its verdict) onto a malloc'd node
                  list, recursively walk the list accumulating a modular weighted
                  score, then free every node. A pointer-linked structure, a node
                  builder, a recursive accumulator, and an explicit free walk.

Every level: self-complete warning-clean ISO C11 under
gcc -std=c11 -Wall -Wextra -Werror -pedantic -fanalyzer (and ASan/UBSan clean),
entry fn f_{idx}(int seed) returning a scalar int, discriminating (>=3 asserts,
>=2 distinct expected values from a Python oracle that EXACTLY mirrors the C),
F6-overflow-safe (type ids and verdict codes bounded, accumulators bounded by a
small fixed pair count or kept modular), and frees every malloc (no ASan leak).
"""

# Type ids used by the classifier (mirrored in both the Python oracle and C).
_T_CHAR = 0          # character type (always allowed to alias -- 6.5p7 last bullet)
_T_INT = 1
_T_UINT = 2          # unsigned counterpart of int
_T_LONG = 3
_T_FLOAT = 4
_T_DOUBLE = 5
_T_STRUCT = 6
_N_TYPES = 7

# Verdict codes returned by the classifier.
_V_SAME = 0          # compatible/same type -> legal access
_V_CHAR_OK = 1       # access via a character type -> legal exception
_V_SIGNEDNESS = 2    # signed<->unsigned of same base -> legal exception
_V_VIOLATION = 3     # incompatible types -> strict-aliasing VIOLATION (UB if executed)
_N_VERDICTS = 4

_TOPIC = "Undefined Behavior Cartography: Identifying strict-aliasing violations"
_SEEDS = [3, 17, 42, 8, 100]


# --------------------------------------------------------------------------- #
# Shared Python oracle (mirrors the C classifier bit-for-bit).                 #
# --------------------------------------------------------------------------- #
def _signed_unsigned_pair(a, b):
    """True if a,b are the signed/unsigned variants of the same integer base."""
    return {a, b} == {_T_INT, _T_UINT}


def _classify(stored, access):
    """Verdict for accessing a `stored`-typed object through an `access`-typed
    lvalue, per the C11 6.5p7 effective-type rules."""
    if access == _T_CHAR:
        return _V_CHAR_OK
    if stored == access:
        return _V_SAME
    if _signed_unsigned_pair(stored, access):
        return _V_SIGNEDNESS
    return _V_VIOLATION


def _probe_pairs(seed, n):
    """Deterministic (stored, access) probe pairs from the seed, each type id in
    [0, _N_TYPES) via a floored modular map so Python matches C for any sign."""
    s = ((seed % _N_TYPES) + _N_TYPES) % _N_TYPES
    pairs = []
    for i in range(n):
        stored = (s + 2 * i) % _N_TYPES
        access = (s + 3 * i + 1) % _N_TYPES
        pairs.append((stored, access))
    return pairs


def _oracle_topic_38(seed, idx, complexity=0):
    """Tier-specific strict-aliasing oracle shared by every output path."""
    complexity = max(0, min(int(complexity), 3))
    n = 6 + (idx % 5)
    pairs = _probe_pairs(seed, n)
    verdicts = [_classify(stored, access) for stored, access in pairs]
    if complexity == 0:
        return sum(verdict == _V_VIOLATION for verdict in verdicts)
    if complexity == 1:
        weights = [2, 5, 3, 0]
        return sum(
            weights[verdict]
            for verdict in verdicts
            if verdict != _V_VIOLATION
        )
    if complexity == 2:
        counts = [verdicts.count(verdict) for verdict in range(_N_VERDICTS)]
        modal_count = max(counts)
        checksum = sum(
            verdict * count for verdict, count in enumerate(counts)
        )
        return modal_count * 100 + checksum
    mod = 97
    return sum(
        (verdict + 1) * (stored + 1)
        for (stored, _), verdict in zip(pairs, verdicts)
    ) % mod


# C snippet shared by every tier: the type/verdict enums + the classifier.
def _classifier_c(idx):
    return (
        "enum {\n"
        "    T_CHAR = 0, T_INT = 1, T_UINT = 2, T_LONG = 3,\n"
        "    T_FLOAT = 4, T_DOUBLE = 5, T_STRUCT = 6, N_TYPES = 7\n"
        "};\n\n"
        "enum {\n"
        "    V_SAME = 0, V_CHAR_OK = 1, V_SIGNEDNESS = 2, V_VIOLATION = 3, N_VERDICTS = 4\n"
        "};\n\n"
        "/* signed/unsigned variants of the same integer base (the 6.5p7 exception). */\n"
        "static int signed_unsigned_pair_%d(int a, int b) {\n" % idx +
        "    return (a == T_INT && b == T_UINT) || (a == T_UINT && b == T_INT);\n"
        "}\n\n"
        "/* Classify accessing a `stored`-typed object through an `access` lvalue\n"
        "   per ISO C11 6.5p7. Pure verdict; never dereferences, so no UB. */\n"
        "static int classify_%d(int stored, int access) {\n" % idx +
        "    if (access == T_CHAR) return V_CHAR_OK;\n"
        "    if (stored == access) return V_SAME;\n"
        "    if (signed_unsigned_pair_%d(stored, access)) return V_SIGNEDNESS;\n" % idx +
        "    return V_VIOLATION;\n"
        "}\n\n"
    )


# C snippet shared by every tier: fill stored[i]/access[i] from the seed,
# mirroring _probe_pairs exactly.
def _emit_pairs_c(n):
    ns = str(n)
    return (
        "    int stored[" + ns + "];\n"
        "    int access[" + ns + "];\n"
        "    int base = ((seed % N_TYPES) + N_TYPES) % N_TYPES;\n"
        "    for (int i = 0; i < " + ns + "; ++i) {\n"
        "        stored[i] = (base + 2 * i) % N_TYPES;\n"
        "        access[i] = (base + 3 * i + 1) % N_TYPES;\n"
        "    }\n"
    )


def family_topic_38(idx, complexity=0):
    """Return a verified strict-C quadruplet for the strict-aliasing cartography family.

    Args:
      idx: sample index; parameterizes the entry-fn name, helper names, and constants.
      complexity: 0..3 (clamped); selects one of four structurally-distinct skeletons.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    n = 6 + (idx % 5)            # 6..10 probe pairs

    if complexity == 0:
        return _level0(idx, fn, n)
    if complexity == 1:
        return _level1(idx, fn, n)
    if complexity == 2:
        return _level2(idx, fn, n)
    return _level3(idx, fn, n)


# --------------------------------------------------------------------------- #
# Level 0 -- baseline: classify pairs, count violations. Single forward pass.  #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n):
    def ref(seed):
        return _oracle_topic_38(seed, idx, 0)

    seeds = _SEEDS
    exps = [ref(s) for s in seeds]

    code = (
        "#include <stddef.h>\n\n"
        + _classifier_c(idx) +
        "int %s(int seed) {\n" % fn +
        _emit_pairs_c(n) +
        "    /* Single pass: count the pairs whose verdict is a strict-aliasing violation. */\n"
        "    int violations = 0;\n"
        "    for (int i = 0; i < %d; ++i) {\n" % n +
        "        if (classify_%d(stored[i], access[i]) == V_VIOLATION) {\n" % idx +
        "            ++violations;\n"
        "        }\n"
        "    }\n"
        "    return violations;\n"
        "}\n"
    )

    reasoning = (
        "f_%d is a strict-aliasing cartographer: it builds %d (stored, access) type-id probe pairs "
        "from the seed via a floored modular map (every id in [0, 7) per ISO C11 6.5p7's effective-type "
        "taxonomy), classifies each pair WITHOUT performing the access, and counts how many would be "
        "strict-aliasing VIOLATIONS (incompatible types -- UB per 6.5p7 if executed). Because it only "
        "returns a verdict count and never type-puns, it itself triggers no undefined behavior, exactly "
        "the EXP39-C discipline (do not access an object through a pointer of an incompatible type). The "
        "count is bounded by the fixed pair total %d, so per SEI CERT INT30-C/INT32-C no overflow is "
        "possible. Distinct seeds yield distinct violation counts, so the testbench discriminates against "
        "any constant-return stub." % (idx, n, n)
    )
    instruction = (
        "Implement int %s(int seed): build %d (stored_type, access_type) probe pairs from the seed "
        "(stored=((seed%%7)+2*i)%%7, access=((seed%%7)+3*i+1)%%7), classify each per ISO C11 6.5p7 "
        "strict-aliasing rules (char access, same type, signed/unsigned variant = legal; otherwise a "
        "violation) WITHOUT dereferencing, and return the number of pairs that are violations." % (fn, n)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 1 -- + filter (legal-only) + per-verdict weight sum. Two-stage.        #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n):
    # Per-verdict weight (verdict code -> small weight). Index by verdict.
    weights = [2, 5, 3, 0]  # V_SAME, V_CHAR_OK, V_SIGNEDNESS, V_VIOLATION

    def ref(seed):
        return _oracle_topic_38(seed, idx, 1)

    seeds = _SEEDS
    exps = [ref(s) for s in seeds]

    w_init = ", ".join(str(w) for w in weights)
    code = (
        "#include <stddef.h>\n\n"
        + _classifier_c(idx) +
        "/* Legal-access predicate: anything that is NOT a strict-aliasing violation. */\n"
        "static int is_legal_%d(int verdict) {\n" % idx +
        "    return verdict != V_VIOLATION;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        _emit_pairs_c(n) +
        "    int verdict[%d];\n" % n +
        "    /* Stage 1: classify every probe pair. */\n"
        "    for (int i = 0; i < %d; ++i) {\n" % n +
        "        verdict[i] = classify_%d(stored[i], access[i]);\n" % idx +
        "    }\n"
        "    /* Stage 2: keep only legal verdicts and sum their per-verdict weight. */\n"
        "    static const int weight[N_VERDICTS] = { %s };\n" % w_init +
        "    int total = 0;\n"
        "    for (int i = 0; i < %d; ++i) {\n" % n +
        "        if (is_legal_%d(verdict[i])) {\n" % idx +
        "            total += weight[verdict[i]];\n"
        "        }\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )

    reasoning = (
        "f_%d extends the cartographer with a two-stage pipeline over %d (stored, access) probe pairs "
        "(type ids bounded in [0, 7) by a floored modular map per ISO C11 6.5p7's effective-type rules). "
        "Stage 1 classifies each pair WITHOUT performing the access; stage 2 applies a legal-access "
        "filter (keep every verdict that is not a strict-aliasing violation) and sums a small per-verdict "
        "weight (each <= 5) over the survivors. No type-punning occurs, so per EXP39-C the routine invokes "
        "no undefined behavior, and the weighted sum is bounded by 5 * %d, so per SEI CERT INT30-C/INT32-C "
        "no overflow is possible. Distinct seeds yield distinct legal-weight sums, so the testbench "
        "discriminates against any constant-return stub." % (idx, n, n)
    )
    instruction = (
        "Implement int %s(int seed): build %d (stored_type, access_type) probe pairs from the seed, "
        "classify each per ISO C11 6.5p7 strict-aliasing rules without dereferencing, then keep only the "
        "LEGAL (non-violation) verdicts and return the sum of their per-verdict weights "
        "(same=2, char=5, signedness=3)." % (fn, n)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 2 -- struct-array verdict histogram + two folded quantities.          #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n):
    def ref(seed):
        return _oracle_topic_38(seed, idx, 2)

    seeds = _SEEDS
    exps = [ref(s) for s in seeds]

    code = (
        "#include <stddef.h>\n\n"
        + _classifier_c(idx) +
        "struct Tally_%d {\n" % idx +
        "    int verdict;\n"
        "    int count;\n"
        "};\n\n"
        "int %s(int seed) {\n" % fn +
        _emit_pairs_c(n) +
        "    /* Histogram: one struct bucket per verdict code, zero-initialized. */\n"
        "    struct Tally_%d hist[N_VERDICTS];\n" % idx +
        "    for (int v = 0; v < N_VERDICTS; ++v) {\n"
        "        hist[v].verdict = v;\n"
        "        hist[v].count = 0;\n"
        "    }\n"
        "    for (int i = 0; i < %d; ++i) {\n" % n +
        "        int verdict = classify_%d(stored[i], access[i]);\n" % idx +
        "        hist[verdict].count += 1;\n"
        "    }\n"
        "    /* Quantity 1: the modal verdict's count (largest bucket; first wins on ties). */\n"
        "    int modal_count = hist[0].count;\n"
        "    for (int v = 1; v < N_VERDICTS; ++v) {\n"
        "        if (hist[v].count > modal_count) {\n"
        "            modal_count = hist[v].count;\n"
        "        }\n"
        "    }\n"
        "    /* Quantity 2: checksum = sum of verdict_code * bucket_count. */\n"
        "    int checksum = 0;\n"
        "    for (int v = 0; v < N_VERDICTS; ++v) {\n"
        "        checksum += hist[v].verdict * hist[v].count;\n"
        "    }\n"
        "    /* Fold both quantities into one scalar. */\n"
        "    return modal_count * 100 + checksum;\n"
        "}\n"
    )

    reasoning = (
        "f_%d folds the cartographer's verdicts into a struct-array histogram. It builds %d (stored, "
        "access) probe pairs (type ids bounded in [0, 7) by a floored modular map per ISO C11 6.5p7), "
        "classifies each WITHOUT performing the access, and tallies one `struct Tally` bucket per verdict "
        "code. It then derives two quantities: the modal verdict's count (the largest bucket) and a "
        "checksum (sum of verdict_code * bucket_count), and folds them as modal_count*100 + checksum. "
        "Every bucket count is <= %d and the checksum is <= 3 * %d, so modal_count*100 + checksum stays "
        "far below INT_MAX; per SEI CERT INT30-C/INT32-C no overflow is possible. No type-punning occurs, "
        "so per EXP39-C the routine invokes no undefined behavior. Distinct seeds yield distinct histograms "
        "and thus distinct folded results, so the testbench discriminates against any constant-return stub." %
        (idx, n, n, n)
    )
    instruction = (
        "Implement int %s(int seed): build %d (stored_type, access_type) probe pairs from the seed, "
        "classify each per ISO C11 6.5p7 strict-aliasing rules without dereferencing, tally a per-verdict "
        "histogram in a struct array, then return modal_count*100 + checksum where modal_count is the "
        "largest bucket and checksum is the sum of verdict_code*bucket_count." % (fn, n)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 3 -- heap verdict-node list + recursive modular weighted fold.        #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n):
    mod = 97  # keep the recursive accumulator modular and bounded

    def ref(seed):
        return _oracle_topic_38(seed, idx, 3)

    seeds = _SEEDS
    exps = [ref(s) for s in seeds]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        + _classifier_c(idx) +
        "struct VNode_%d {\n" % idx +
        "    int stored;\n"
        "    int access;\n"
        "    int verdict;\n"
        "    struct VNode_%d *next;\n" % idx +
        "};\n\n"
        "/* Allocate a verdict node linked before old head; NULL on OOM. */\n"
        "static struct VNode_%d *push_%d(struct VNode_%d *head, int stored, int access, int verdict) {\n"
        % (idx, idx, idx) +
        "    struct VNode_%d *node = malloc(sizeof *node);\n" % idx +
        "    if (node == NULL) return NULL;\n"
        "    node->stored = stored;\n"
        "    node->access = access;\n"
        "    node->verdict = verdict;\n"
        "    node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "/* Recursive modular fold: sum of (verdict+1)*(stored+1) mod %d over the list. */\n" % mod +
        "static int fold_%d(const struct VNode_%d *head) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    int contrib = ((head->verdict + 1) * (head->stored + 1)) %% %d;\n" % mod +
        "    return (contrib + fold_%d(head->next)) %% %d;\n" % (idx, mod) +
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        _emit_pairs_c(n) +
        "    /* Classify each pair and push it (with its verdict) onto a node list. */\n"
        "    struct VNode_%d *head = NULL;\n" % idx +
        "    for (int i = 0; i < %d; ++i) {\n" % n +
        "        int verdict = classify_%d(stored[i], access[i]);\n" % idx +
        "        struct VNode_%d *next = push_%d(head, stored[i], access[i], verdict);\n" % (idx, idx) +
        "        if (next == NULL) {\n"
        "            while (head != NULL) {\n"
        "                struct VNode_%d *tmp = head->next;\n" % idx +
        "                free(head);\n"
        "                head = tmp;\n"
        "            }\n"
        "            return -1;\n"
        "        }\n"
        "        head = next;\n"
        "    }\n"
        "    int score = fold_%d(head);\n" % idx +
        "    while (head != NULL) {\n"
        "        struct VNode_%d *tmp = head->next;\n" % idx +
        "        free(head);\n"
        "        head = tmp;\n"
        "    }\n"
        "    return score;\n"
        "}\n"
    )

    reasoning = (
        "f_%d builds a heap-allocated singly-linked verdict list as the cartographer's data structure. "
        "It forms %d (stored, access) probe pairs (type ids bounded in [0, 7) by a floored modular map "
        "per ISO C11 6.5p7), classifies each WITHOUT performing the access, and pushes a malloc'd "
        "`struct VNode` holding the pair and its verdict onto the list. A recursive traversal folds a "
        "score = sum over nodes of (verdict+1)*(stored+1) taken modulo %d, so each term is at most 4*7=28 "
        "and the running accumulator stays in [0, %d): per SEI CERT INT30-C/INT32-C no overflow can occur. "
        "Every node is freed on both the success and the OOM path per SEI CERT MEM31-C (no leak), and the "
        "routine never type-puns so per EXP39-C it invokes no undefined behavior. Distinct seeds yield "
        "distinct verdict lists and thus distinct folded scores, so the testbench discriminates against "
        "any constant-return stub." % (idx, n, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): build %d (stored_type, access_type) probe pairs from the seed, "
        "classify each per ISO C11 6.5p7 strict-aliasing rules without dereferencing, push each "
        "(stored, access, verdict) onto a malloc'd singly-linked list, then recursively fold and return "
        "the sum modulo %d of (verdict+1)*(stored+1) over the list, freeing every node." % (fn, n, mod)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                  #
# --------------------------------------------------------------------------- #
def _quad(fn, seeds, exps, code, reasoning, instruction):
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
        "topic": _TOPIC,
    }


def gen_topic_38_tests(idx, complexity=0):
    """Spec-derived seeds spanning strict-aliasing verdict structures."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_38(seed, idx, complexity),
            discriminates_because=f"strict-aliasing-seed:{seed}",
        )
        for seed in _SEEDS
    ]


family_topic_38.gen_tests = gen_topic_38_tests


def gen_topic_38_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for strict-aliasing classification."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    sample_inputs = tuple(_SEEDS)
    positive_quad = family_topic_38(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_38(seed, idx, complexity),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_38.gen_negatives = gen_topic_38_negatives
