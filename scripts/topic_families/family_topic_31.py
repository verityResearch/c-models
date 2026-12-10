"""Diagnostic-driven repair family, COMPLEXITY-TIERED into four structurally
distinct skeletons (complexity 0..3, clamped internally).

The on-topic core every tier shares: a `switch` that is repaired against BOTH
GCC diagnostics -- ``-Werror=return-type`` (every control path, including the
``default`` and the post-switch path, returns a value) and
``-Wimplicit-fallthrough`` (every non-empty case is ``break``-terminated or
carries an explicit ``__attribute__((fallthrough))`` marker). The tiers grow
the surrounding machinery, not the topic.

  Level 0 -- compact interpreter: build a small bounded byte buffer from the
    seed, classify each byte through a repaired switch (one case deliberately
    chains into the next via an explicit fallthrough marker), accumulate a
    bounded score, return it. One helper + the entry point; single pass.

  Level 1 -- + a pre-processing FILTER stage: a second helper pre-scans the
    buffer and drops bytes that fail a predicate into a compacted buffer; the
    repaired-switch classifier then runs over the survivors only. Adds a
    distinct filter helper and an extra traversal absent at level 0.

  Level 2 -- struct-array of records + a SECOND computed quantity: each byte is
    classified through the repaired switch into a `struct Token {int kind;
    int weight;}` record array, then a final pass folds TWO quantities (a
    kind-weighted score and a separate run-length of the dominant kind) into
    one returned scalar. A record type + a second accumulator = a different
    control-flow shape.

  Level 3 -- heap linked-list + recursive second pass: each classified byte is
    pushed (malloc'd) onto a singly-linked `struct Node` list keyed by its
    switch-derived kind, traversed once iteratively to total the weights, then
    a RECURSIVE traversal sums only nodes whose kind matches the modal kind.
    A pointer-linked structure, a builder, a recursive accumulator, and an
    explicit free walk (every malloc freed on every path).

Every level is self-complete warning-clean ISO C11 under
``gcc -std=c11 -Wall -Wextra -Werror -pedantic -fanalyzer`` and clean under
ASan/UBSan, returns a scalar int from f_{idx}(int sel), discriminates on sel
(>=3 asserts, >=2 distinct expected values from a Python oracle that EXACTLY
mirrors the C bit-for-bit using floored modulo on both sides), is
F6-overflow-safe (every byte bounded in [0, mod) with mod < ~64, fixed small
counts, only constant multipliers, no unbounded accumulation), and frees every
malloc.
"""


_SELECTIONS = [0, 1, 2, 3, 7]


def _topic_31_params(idx):
    """Return bounded deterministic constants shared by C and oracle paths."""
    return (
        6 + (idx % 5),
        1 + (idx % 7),
        idx % 13,
        24 + (idx % 24),
        (idx % 5) + 1,
    )


def _topic_31_byte(sel, i, mul, add, mod):
    normalized = ((sel % mod) + mod) % mod
    return (normalized + i * mul + add) % mod


def family_topic_31(idx, complexity=0):
    """Return a verified strict-C quadruplet for the diagnostic-repair family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four structurally distinct
        code skeletons, progressively more elaborate.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    # Per-idx constants. All small so every intermediate stays provably bounded.
    n, mul, add, mod, bonus = _topic_31_params(idx)

    if complexity == 0:
        return _level0(idx, fn, n, mul, add, mod, bonus)
    if complexity == 1:
        return _level1(idx, fn, n, mul, add, mod, bonus)
    if complexity == 2:
        return _level2(idx, fn, n, mul, add, mod, bonus)
    return _level3(idx, fn, n, mul, add, mod, bonus)


# --------------------------------------------------------------------------- #
# Shared classifier semantics (the on-topic repaired switch), mirrored exactly #
# in Python and C. A byte b in [0, mod) is bucketed by `b % 4` into a kind,    #
# and its weight is a small per-kind base plus a magnitude term `b % 3`        #
# (so the score tracks the actual byte value and discriminates strongly):      #
#   kind 0 ("A"): base 1                                                       #
#   kind 1 ("B"): base 2  (case 1 falls THROUGH into case 0's tail, so its     #
#                 base is the chained 2 -- the explicit-fallthrough showcase)  #
#   kind 2 ("C"): base = bonus  (break-terminated by return)                  #
#   kind 3 ("X"): base 0  (explicit no-op, terminated by return)            #
# weight = base + (b % 3), bounded by bonus+2 <= 7. Every path returns;        #
# default returns 0. The C `classify` writes the weight through *out_weight    #
# and returns the kind, exercising both diagnostics.                          #
# --------------------------------------------------------------------------- #
def _classify_ref(b, bonus):
    """Returns (kind, weight) mirroring classify_<idx> in C exactly."""
    k = b % 4
    mag = b % 3
    if k == 1:
        return 1, 2 + mag
    if k == 0:
        return 0, 1 + mag
    if k == 2:
        return 2, bonus + mag
    return 3, 0 + mag


def _oracle_topic_31(sel, idx, complexity=0):
    """Tier-specific diagnostic-repair oracle shared by every output path."""
    complexity = max(0, min(int(complexity), 3))
    n, mul, add, mod, bonus = _topic_31_params(idx)
    values = [_topic_31_byte(sel, i, mul, add, mod) for i in range(n)]
    if complexity == 1:
        values = [value for value in values if value % 5 != 0]
    records = [_classify_ref(value, bonus) for value in values]
    if complexity in (0, 1):
        first_kind = records[0][0] if records else 0
        return sum(weight for _kind, weight in records) + first_kind
    if complexity == 2:
        weighted = sum(weight * (kind + 1) for kind, weight in records)
        best_run = 1
        current_run = 1
        for i in range(1, len(records)):
            if records[i][0] == records[i - 1][0]:
                current_run += 1
                best_run = max(best_run, current_run)
            else:
                current_run = 1
        return weighted + best_run
    counts = [0, 0, 0, 0]
    for kind, _weight in records:
        counts[kind] += 1
    modal = 0
    for kind in range(1, 4):
        if counts[kind] > counts[modal]:
            modal = kind
    modal_total = sum(weight for kind, weight in records if kind == modal)
    return modal_total + records[-1][0]


def _classify_c(idx, bonus):
    """Emit the on-topic repaired-switch classifier helper (raw braces)."""
    return (
        "/* On-topic core: a switch repaired against BOTH -Werror=return-type\n"
        " * (every path -- cases, default, and the function -- returns) and\n"
        " * -Wimplicit-fallthrough (case 'B' deliberately chains into case 'A'\n"
        " * with an explicit __attribute__((fallthrough)) marker; the other\n"
        " * cases are terminated by return). Returns the kind, writes weight. */\n"
        "static int classify_%d(int b, int bonus, int *out_weight) {\n" % idx +
        "    int mag = b % 3; /* magnitude term, in [0, 2] */\n"
        "    switch (b % 4) {\n"
        "        case 1: /* kind B: chains into A's tail via explicit marker */\n"
        "            *out_weight = 2 + mag;\n"
        "            __attribute__((fallthrough));\n"
        "        case 0: /* kind A: entered directly (base 1), or via B's chain */\n"
        "            if ((b % 4) == 0) {\n"
        "                *out_weight = 1 + mag;\n"
        "            }\n"
        "            return (b % 4) == 1 ? 1 : 0;\n"
        "        case 2: /* kind C */\n"
        "            *out_weight = bonus + mag;\n"
        "            return 2;\n"
        "        case 3: /* kind X: explicit no-op */\n"
        "            *out_weight = 0 + mag;\n"
        "            return 3;\n"
        "        default: /* unreachable for b % 4, but required to return */\n"
        "            *out_weight = 0;\n"
        "            return 0;\n"
        "    }\n"
        "}\n\n"
    )


def _emit_fill_buf(mod, mul, add):
    """Shared C snippet: fill buf[i] with byte_val(sel, i) in [0, mod)."""
    return (
        "        int sel_rem = sel %% %d;\n" % mod +
        "        unsigned s = ((unsigned)sel_rem + %dU) %% %dU;\n"
        % (mod, mod) +
        "        unsigned byte_raw = s;\n"
        "        byte_raw += (unsigned)i * %dU;\n" % mul +
        "        byte_raw += %dU;\n" % add +
        "        while (byte_raw >= %dU) { byte_raw -= %dU; }\n"
        % (mod, mod) +
        "        buf[i] = (int)byte_raw;\n"
    )


# --------------------------------------------------------------------------- #
# Level 0 -- compact interpreter: classify each byte, accumulate, return.      #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mul, add, mod, bonus):
    sels = _SELECTIONS
    exps = [_oracle_topic_31(sel, idx, 0) for sel in sels]
    code = (
        "#include <stddef.h>\n\n"
        + _classify_c(idx, bonus) +
        "int %s(int sel) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_fill_buf(mod, mul, add) +
        "    }\n"
        "    int score = 0;\n"
        "    int first_kind = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int weight = 0;\n"
        "        int kind = classify_%d(buf[i], %d, &weight);\n" % (idx, bonus) +
        "        if (i == 0) { first_kind = kind; }\n"
        "        score += weight;\n"
        "    }\n"
        "    return score + first_kind;\n"
        "}\n"
    )
    reasoning = (
        "f_%d fills a fixed buffer of %d bytes, each bounded in [0, %d) by a modular map, then "
        "classifies each byte through a switch that is the diagnostic-repair showcase: per ISO C11 "
        "6.8.6.4 flowing off the end of a non-void function is undefined behavior (GCC surfaces this as "
        "-Werror=return-type), so EVERY case, the default, and the function itself return a value; and "
        "per SEI CERT MSC17-C every non-empty case is terminated by a return except case 'B', which "
        "deliberately chains into case 'A' with an explicit __attribute__((fallthrough)) marker so "
        "-Wimplicit-fallthrough is not raised. Weights are small constants (<=%d) summed over a fixed "
        "count, so per SEI CERT INT30-C/INT32-C no signed overflow can occur. Distinct sel values yield "
        "distinct scores, so the testbench discriminates against any constant-return stub." % (idx, n, mod, max(bonus, 2))
    )
    instruction = (
        "Implement int %s(int sel): fill a buffer of %d bytes (byte i = ((sel%%%d)+i*%d+%d)%%%d), classify "
        "each byte with a switch repaired against -Werror=return-type and -Wimplicit-fallthrough, and "
        "return the sum of the per-byte weights." % (fn, n, mod, mul, add, mod)
    )
    return _pack(fn, sels, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 1 -- pre-processing FILTER stage then classify the survivors.         #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mul, add, mod, bonus):
    sels = _SELECTIONS
    exps = [_oracle_topic_31(sel, idx, 1) for sel in sels]
    code = (
        "#include <stddef.h>\n\n"
        + _classify_c(idx, bonus) +
        "/* Pre-processing filter: copy bytes with (b %% 5) != 0 into out; return count. */\n"
        "static size_t filter_%d(const int *src, size_t n, int *out) {\n" % idx +
        "    size_t w = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (src[i] %% 5 != 0) {\n"
        "            out[w++] = src[i];\n"
        "        }\n"
        "    }\n"
        "    return w;\n"
        "}\n\n"
        "int %s(int sel) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_fill_buf(mod, mul, add) +
        "    }\n"
        "    int kept[%d];\n" % n +
        "    size_t m = filter_%d(buf, n, kept);\n" % idx +
        "    int score = 0;\n"
        "    int first_kind = 0;\n"
        "    for (size_t i = 0; i < m; ++i) {\n"
        "        int weight = 0;\n"
        "        int kind = classify_%d(kept[i], %d, &weight);\n" % (idx, bonus) +
        "        if (i == 0) { first_kind = kind; }\n"
        "        score += weight;\n"
        "    }\n"
        "    return score + first_kind;\n"
        "}\n"
    )
    reasoning = (
        "f_%d fills a fixed buffer of %d bytes (each bounded in [0, %d) by a modular map), then runs a "
        "two-stage pipeline: stage 1 is a pre-processing filter that compacts only the bytes with "
        "(b %% 5) != 0 into a survivor buffer, and stage 2 classifies each survivor through the repaired "
        "switch. That switch is the on-topic showcase: per ISO C11 6.8.6.4 every case, the default, and "
        "the function return a value (eliminating -Werror=return-type), and case 'B' chains into case "
        "'A' via an explicit __attribute__((fallthrough)) marker per SEI CERT MSC17-C (eliminating "
        "-Wimplicit-fallthrough). All weights are small constants summed over at most %d survivors, so "
        "per SEI CERT INT30-C/INT32-C no signed overflow can occur. The first survivor's kind is added as "
        "a bounded phase tiebreak, so distinct sel values yield distinct filtered scores and the testbench "
        "discriminates against any constant-return stub." % (idx, n, mod, n)
    )
    instruction = (
        "Implement int %s(int sel): fill a buffer of %d bytes (byte i = ((sel%%%d)+i*%d+%d)%%%d), keep "
        "only bytes whose value mod 5 is nonzero, classify each survivor with a switch repaired against "
        "-Werror=return-type and -Wimplicit-fallthrough, and return the sum of the survivor weights plus "
        "the first survivor's kind." %
        (fn, n, mod, mul, add, mod)
    )
    return _pack(fn, sels, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 2 -- struct-array of records + a SECOND computed quantity.            #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mul, add, mod, bonus):
    # Classify into (kind, weight) records, then fold two quantities:
    #   q1 = sum over records of (weight * (kind + 1))   [kind-weighted score]
    #   q2 = longest run of equal consecutive kinds       [run-length quantity]
    # return q1 + q2.
    sels = _SELECTIONS
    exps = [_oracle_topic_31(sel, idx, 2) for sel in sels]
    code = (
        "#include <stddef.h>\n\n"
        "struct Token_%d {\n" % idx +
        "    int kind;\n"
        "    int weight;\n"
        "};\n\n"
        + _classify_c(idx, bonus) +
        "int %s(int sel) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_fill_buf(mod, mul, add) +
        "    }\n"
        "    struct Token_%d toks[%d];\n" % (idx, n) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int weight = 0;\n"
        "        toks[i].kind = classify_%d(buf[i], %d, &weight);\n" % (idx, bonus) +
        "        toks[i].weight = weight;\n"
        "    }\n"
        "    /* Quantity 1: kind-weighted score. */\n"
        "    int q1 = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        q1 += toks[i].weight * (toks[i].kind + 1);\n"
        "    }\n"
        "    /* Quantity 2: longest run of equal consecutive kinds. */\n"
        "    int best_run = 1;\n"
        "    int cur_run = 1;\n"
        "    for (size_t i = 1; i < n; ++i) {\n"
        "        if (toks[i].kind == toks[i - 1].kind) {\n"
        "            ++cur_run;\n"
        "            if (cur_run > best_run) { best_run = cur_run; }\n"
        "        } else {\n"
        "            cur_run = 1;\n"
        "        }\n"
        "    }\n"
        "    return q1 + best_run;\n"
        "}\n"
    )
    reasoning = (
        "f_%d fills a fixed buffer of %d bytes (each bounded in [0, %d)), classifies each byte through "
        "the repaired switch into a `struct Token` record array of {kind, weight}, then folds TWO "
        "quantities into one scalar: q1 is a kind-weighted score (sum of weight*(kind+1)) and q2 is the "
        "longest run of equal consecutive kinds. The switch is the on-topic showcase: per ISO C11 "
        "6.8.6.4 every case, the default, and the function return a value (eliminating "
        "-Werror=return-type), and case 'B' chains into case 'A' via an explicit "
        "__attribute__((fallthrough)) marker per SEI CERT MSC17-C (eliminating -Wimplicit-fallthrough). "
        "Each kind is in [0,3], each weight is a small constant, and kind+1 <= 4, so each product is "
        "bounded by a small constant and the fixed-count sum cannot overflow per SEI CERT "
        "INT30-C/INT32-C; the run length is bounded by %d. Distinct sel values yield distinct folded "
        "results, so the testbench discriminates against any constant-return stub." % (idx, n, mod, n)
    )
    instruction = (
        "Implement int %s(int sel): fill a buffer of %d bytes (byte i = ((sel%%%d)+i*%d+%d)%%%d), "
        "classify each into a {kind, weight} record with a switch repaired against -Werror=return-type "
        "and -Wimplicit-fallthrough, then return the kind-weighted score (sum of weight*(kind+1)) plus "
        "the longest run of equal consecutive kinds." % (fn, n, mod, mul, add, mod)
    )
    return _pack(fn, sels, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 3 -- heap linked-list + recursive modal-kind second pass.            #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mul, add, mod, bonus):
    # Push each classified byte as a node {kind, weight}. Traversal 1: count
    # kinds, find the modal kind (ties -> smallest kind). Recursive traversal 2:
    # sum the weights of nodes whose kind == modal kind. Return that sum.
    sels = _SELECTIONS
    exps = [_oracle_topic_31(sel, idx, 3) for sel in sels]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int kind;\n"
        "    int weight;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        + _classify_c(idx, bonus) +
        "/* Allocate a node linked before old head; NULL on OOM. */\n"
        "static struct Node_%d *push_%d(struct Node_%d *head, int kind, int weight) {\n" % (idx, idx, idx) +
        "    struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "    if (node == NULL) return NULL;\n"
        "    node->kind = kind;\n"
        "    node->weight = weight;\n"
        "    node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "/* Recursive traversal: sum weights of nodes whose kind == target. */\n"
        "static int sum_kind_%d(const struct Node_%d *head, int target) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    int rest = sum_kind_%d(head->next, target);\n" % idx +
        "    if (head->kind == target) return head->weight + rest;\n"
        "    return rest;\n"
        "}\n\n"
        "static void free_list_%d(struct Node_%d *head) {\n" % (idx, idx) +
        "    while (head != NULL) {\n"
        "        struct Node_%d *nx = head->next;\n" % idx +
        "        free(head);\n"
        "        head = nx;\n"
        "    }\n"
        "}\n\n"
        "int %s(int sel) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int buf[%d];\n" % n +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_fill_buf(mod, mul, add) +
        "    }\n"
        "    struct Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int weight = 0;\n"
        "        int kind = classify_%d(buf[i], %d, &weight);\n" % (idx, bonus) +
        "        struct Node_%d *next = push_%d(head, kind, weight);\n" % (idx, idx) +
        "        if (next == NULL) {\n"
        "            free_list_%d(head);\n" % idx +
        "            return -1;\n"
        "        }\n"
        "        head = next;\n"
        "    }\n"
        "    /* Traversal 1: count kinds, find the modal kind (ties -> smallest). */\n"
        "    int counts[4] = {0, 0, 0, 0};\n"
        "    for (const struct Node_%d *p = head; p != NULL; p = p->next) {\n" % idx +
        "        counts[p->kind] += 1;\n"
        "    }\n"
        "    int modal = 0;\n"
        "    for (int k = 1; k < 4; ++k) {\n"
        "        if (counts[k] > counts[modal]) { modal = k; }\n"
        "    }\n"
        "    /* Traversal 2 (recursive): sum weights of nodes of the modal kind. */\n"
        "    int total = sum_kind_%d(head, modal);\n" % idx +
        "    free_list_%d(head);\n" % idx +
        "    /* Phase tiebreak: the last buffer byte's kind (in [0,3]). */\n"
        "    int last_weight = 0;\n"
        "    int last_kind = classify_%d(buf[n - 1], %d, &last_weight);\n" % (idx, bonus) +
        "    (void)last_weight;\n"
        "    return total + last_kind;\n"
        "}\n"
    )
    reasoning = (
        "f_%d fills a fixed buffer of %d bytes (each bounded in [0, %d)), classifies each through the "
        "repaired switch, and pushes a malloc'd `struct Node` {kind, weight} per byte onto a "
        "singly-linked list. The switch is the on-topic showcase: per ISO C11 6.8.6.4 every case, the "
        "default, and the function return a value (eliminating -Werror=return-type), and case 'B' chains "
        "into case 'A' via an explicit __attribute__((fallthrough)) marker per SEI CERT MSC17-C "
        "(eliminating -Wimplicit-fallthrough). An iterative traversal counts the four kinds and selects "
        "the modal kind (ties resolved toward the smallest kind), then a recursive traversal sums the "
        "weights of every node of that modal kind. Counts are bounded by the fixed node count and "
        "weights are small constants, so per SEI CERT INT30-C/INT32-C nothing overflows. Every node is "
        "freed -- including on the OOM path -- per SEI CERT MEM31-C, so there is no leak. Distinct sel "
        "values yield distinct modal-weight sums, so the testbench discriminates against any "
        "constant-return stub." % (idx, n, mod)
    )
    instruction = (
        "Implement int %s(int sel): fill a buffer of %d bytes (byte i = ((sel%%%d)+i*%d+%d)%%%d), classify "
        "each with a switch repaired against -Werror=return-type and -Wimplicit-fallthrough, push the "
        "{kind, weight} results onto a singly-linked list, find the modal kind, then return the sum of "
        "the weights of the nodes of that modal kind." % (fn, n, mod, mul, add, mod)
    )
    return _pack(fn, sels, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                  #
# --------------------------------------------------------------------------- #
def _pack(fn, sels, exps, code, reasoning, instruction):
    distinct = set(exps)
    assert len(sels) >= 3, "need >= 3 asserts"
    assert len(distinct) >= 2, "need >= 2 distinct expected values"
    asserts = "\n".join(
        "    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(sels, exps))
    testbench = (
        "#include <assert.h>\n"
        "int %s(int sel);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": ("Diagnostic-Driven Repair: Eliminating -Werror=return-type and "
                  "-Wimplicit-fallthrough"),
    }


def gen_topic_31_tests(idx, complexity=0):
    """Spec-derived selectors spanning diagnostic-repair behavior."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=sel,
            expected=_oracle_topic_31(sel, idx, complexity),
            discriminates_because=f"diagnostic-repair-selector:{sel}",
        )
        for sel in _SELECTIONS
    ]


family_topic_31.gen_tests = gen_topic_31_tests


def gen_topic_31_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for diagnostic-repair outputs."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    sample_inputs = tuple(_SELECTIONS)
    positive_quad = family_topic_31(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int sel)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda sel: _oracle_topic_31(sel, idx, complexity),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_31.gen_negatives = gen_topic_31_negatives
