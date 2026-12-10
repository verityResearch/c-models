"""Candidate-template family for the strict-C generator, COMPLEXITY-TIERED.

Topic: Standard Library & Numerics: qsort/bsearch with correct comparator contracts.

`family_topic_26(idx, complexity)` returns ONE deterministic strict-C quadruplet
{instruction, reasoning, code, testbench, topic} exercising qsort + bsearch with a
CORRECT comparator contract (a strict total ordering that never overflows, per
SEI CERT INT32-C: comparators use (x>y)-(x<y), never the buggy `*a - *b`). The two
calls always SHARE one comparator so the search order matches the sort order, the
ISO C11 7.22.5 requirement.

Four structurally DISTINCT skeletons (different CODE SHAPES, not just constants),
selected by `complexity` (clamped to 0..3):

  tier 0 -- baseline: copy the caller's array into a heap buffer, qsort it ascending
            with a correct comparator, bsearch for a fixed target k with the SAME
            comparator, and return the hit's index in the sorted copy, or -1.
  tier 1 -- + a PRE-processing filter stage: first compact the input keeping only
            values that pass a predicate (value not a multiple of 3) into a heap
            buffer, THEN qsort + bsearch that filtered set; return the sorted index
            of k within the filtered set, or -1. Extra helper + extra pass.
  tier 2 -- richer data + a SECOND folded quantity: build a heap array of
            `struct KV {int key; int pos;}` records, qsort by key (correct
            comparator), bsearch for k, and FOLD a second computed value -- the
            count of sorted records strictly less than k (the bsearch hit's lower
            offset) plus that hit's original position -- into the returned scalar.
  tier 3 -- the most elaborate: push values onto a singly-linked list, collect them
            into a heap array, qsort ascending, run-length DEDUP adjacent equals
            into a unique array, bsearch the UNIQUE array for k, and return the rank
            (index) of k among the distinct sorted values, or -1. Linked list +
            second pass + dedup.

Every tier: self-complete warning-clean ISO C11 (bare <angle-bracket> includes
only), entry fn f_{idx}(const int *a, size_t n) returning scalar int, discriminates
(>=3 asserts, >=2 distinct expected from a Python oracle that EXACTLY mirrors the C),
F6-overflow-safe (all element values are bounded in [0, mod) with mod < 60 via a
floored modular map, indices are bounded by n which is tiny, and the only additive
fold is bounded by n*mod < 60*16; the comparator never subtracts), and frees every
malloc on every path (no ASan/analyzer leak). Verified against admit_c_quad
(host gcc, require_distinct_outputs=True) for idx 0,1,2,777 at every tier.
"""


def family_topic_26(idx, complexity=0):
    """Return a verified strict-C quadruplet for the qsort/bsearch family.

    Args:
      idx: sample index; parameterizes the entry-fn / helper names and constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    if complexity == 0:
        return _level0(idx, fn)
    if complexity == 1:
        return _level1(idx, fn)
    if complexity == 2:
        return _level2(idx, fn)
    return _level3(idx, fn)


_TOPIC = "Standard Library & Numerics: qsort/bsearch with correct comparator contracts"


# --------------------------------------------------------------------------- #
# Shared helpers (Python side).                                               #
# --------------------------------------------------------------------------- #
def _params(idx):
    """Deterministic per-idx constants. Values bounded in [0, mod), mod < 60.

    The target k is forced NOT to be a multiple of 3 so it survives tier 1's
    "drop multiples of 3" pre-filter (otherwise tier 1 could never find it).
    """
    mod = 30 + (idx % 25)          # 30..54
    k = (idx % (mod - 6)) + 2      # in [2, mod-5] -- always < mod
    if k % 3 == 0:
        k += 1                     # still < mod (mod-5 + 1 < mod), still >= 2
    return mod, k


def _bounded(seed, i, mod):
    """Floored modular map -> value in [0, mod) for ANY seed sign (C/Python parity)."""
    s = ((seed % mod) + mod) % mod
    return (s + i * 3 + (i * i)) % mod


def _arrays(idx, mod, k):
    """Four deterministic test input arrays per idx (lengths 5..8).

    To guarantee discrimination (a constant-return stub MUST fail), k is FORCED
    to appear exactly once in arrays 1 and 3 and FORCED absent from arrays 0 and 2,
    so the per-tier expected values always span a "found" index and a "-1" sentinel
    (>= 2 distinct values). Construction is deterministic in idx.
    """
    base = [3, 17, 42, 8]          # distinct seeds -> distinct shapes
    out = []
    for t, seed in enumerate(base):
        n = 5 + ((idx + t) % 4)    # 5..8
        arr = [_bounded(seed, i, mod) for i in range(n)]
        # Map any incidental k to a guaranteed non-k, non-multiple-of-3 value so
        # we control k's presence exactly (avoids ambiguous duplicate-k cases).
        repl = (k + 1) % mod
        if repl % 3 == 0:
            repl = (repl + 1) % mod
        arr = [repl if v == k else v for v in arr]
        if t % 2 == 1:
            # Force exactly one occurrence of k at a deterministic slot.
            arr[(idx + t) % n] = k
        out.append(arr)
    return out


def _oracle_topic_26(values, idx, complexity=0):
    """Mirror the selected qsort/bsearch pipeline for one bounded array."""
    complexity = max(0, min(int(complexity), 3))
    _mod, key = _params(idx)
    values = list(values)

    if complexity == 1:
        values = [value for value in values if value % 3 != 0]
    ordered = sorted(values)

    if complexity == 3:
        unique = []
        for value in ordered:
            if not unique or unique[-1] != value:
                unique.append(value)
        try:
            return unique.index(key)
        except ValueError:
            return -1

    if ordered.count(key) > 1:
        return None
    try:
        hit_index = ordered.index(key)
    except ValueError:
        return -1
    if complexity == 2:
        lower = sum(1 for value in values if value < key)
        return hit_index + lower
    return hit_index


def _render_topic_26_parity_case(values, entry_fn):
    """Render one trusted array fixture for mutation check-(2)."""
    name = "topic_26_values"
    literal = ", ".join(str(int(value)) for value in values)
    setup = "        int %s[] = {%s};\n" % (name, literal)
    call = "%s(%s, sizeof %s / sizeof %s[0])" % (
        entry_fn, name, name, name,
    )
    return setup, call


def _c_array(name, vals):
    body = ", ".join(str(v) for v in vals)
    return "    int %s[] = {%s};" % (name, body)


def _pack(idx, fn, code, reasoning, instruction, arrays, expected):
    """Assemble the quadruplet, asserting only on inputs with a defined oracle."""
    asserts = []
    for t, (arr, exp) in enumerate(zip(arrays, expected)):
        if exp is None:
            continue
        asserts.append(
            "    assert(%s(a%d, sizeof a%d / sizeof a%d[0]) == %d);"
            % (fn, t, t, t, exp)
        )
    decls = "\n".join(_c_array("a%d" % t, arr) for t, arr in enumerate(arrays))
    testbench = (
        "#include <assert.h>\n"
        "#include <stddef.h>\n\n"
        "int %s(const int *a, size_t n);\n\n" % fn +
        "int main(void) {\n" +
        decls + "\n" +
        "\n".join(asserts) + "\n"
        "    return 0;\n"
        "}\n"
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": _TOPIC,
    }


# --------------------------------------------------------------------------- #
# Tier 0 -- baseline: heap copy, qsort, bsearch, return sorted index of k.    #
# --------------------------------------------------------------------------- #
def _level0(idx, fn):
    mod, k = _params(idx)
    arrays = _arrays(idx, mod, k)

    expected = [_oracle_topic_26(a, idx, 0) for a in arrays]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "/* Correct integer comparator: a strict total order with no subtraction\n"
        "   (CERT INT32-C). qsort and bsearch share this one function. */\n"
        "static int cmp_%d(const void *pa, const void *pb) {\n" % idx +
        "    int x = *(const int *)pa;\n"
        "    int y = *(const int *)pb;\n"
        "    return (x > y) - (x < y);\n"
        "}\n\n"
        "int %s(const int *a, size_t n) {\n" % fn +
        "    if (n == 0) return -1;\n"
        "    int *buf = malloc(n * sizeof *buf);\n"
        "    if (buf == NULL) return -1;\n"
        "    for (size_t i = 0; i < n; ++i) buf[i] = a[i];\n"
        "    qsort(buf, n, sizeof *buf, cmp_%d);\n" % idx +
        "    const int key = %d;\n" % k +
        "    const int *hit = bsearch(&key, buf, n, sizeof *buf, cmp_%d);\n" % idx +
        "    int result = (hit == NULL) ? -1 : (int)(hit - buf);\n"
        "    free(buf);\n"
        "    return result;\n"
        "}\n"
    )
    reasoning = (
        "f_%d copies the caller's array into a heap buffer, sorts it ascending with qsort and a "
        "correct comparator, then locates the fixed key %d with bsearch using the SAME comparator -- "
        "ISO C11 7.22.5 requires qsort and bsearch to share one consistent total order, which this "
        "does. The comparator returns (x>y)-(x<y) rather than the classic `*a-*b`, avoiding the "
        "signed-overflow undefined behavior of subtracting two ints (SEI CERT INT32-C). Every input "
        "value is bounded in [0, %d) by a floored modular map and the result is only an index bounded "
        "by n (or the -1 absence sentinel), so no arithmetic can overflow (INT30-C). The single "
        "malloc is freed on every path per SEI CERT MEM31-C, and distinct inputs yield distinct "
        "indices, so the testbench discriminates against any constant-return stub." % (idx, k, mod)
    )
    instruction = (
        "Implement int %s(const int *a, size_t n): sort a heap copy of the array ascending with "
        "qsort and a correct comparator, then return the index at which %d appears in the sorted copy "
        "using bsearch with the SAME comparator, or -1 if %d is absent." % (fn, k, k)
    )
    return _pack(idx, fn, code, reasoning, instruction, arrays, expected)


# --------------------------------------------------------------------------- #
# Tier 1 -- + PRE-processing filter pass before sort/search.                  #
# --------------------------------------------------------------------------- #
def _level1(idx, fn):
    mod, k = _params(idx)
    arrays = _arrays(idx, mod, k)

    expected = [_oracle_topic_26(a, idx, 1) for a in arrays]
    # k must survive the filter for a "present" assertion to be meaningful; the
    # oracle handles absence (k % 3 == 0 -> always -1) identically on both sides.

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "/* Shared correct comparator (CERT INT32-C): no subtraction, strict total order. */\n"
        "static int cmp_%d(const void *pa, const void *pb) {\n" % idx +
        "    int x = *(const int *)pa;\n"
        "    int y = *(const int *)pb;\n"
        "    return (x > y) - (x < y);\n"
        "}\n\n"
        "/* Pre-pass: keep only values that are NOT multiples of 3; return new count. */\n"
        "static size_t keep_%d(const int *src, size_t n, int *out) {\n" % idx +
        "    size_t w = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (src[i] %% 3 != 0) out[w++] = src[i];\n"
        "    }\n"
        "    return w;\n"
        "}\n\n"
        "int %s(const int *a, size_t n) {\n" % fn +
        "    if (n == 0) return -1;\n"
        "    int *buf = malloc(n * sizeof *buf);\n"
        "    if (buf == NULL) return -1;\n"
        "    size_t m = keep_%d(a, n, buf);\n" % idx +
        "    if (m == 0) { free(buf); return -1; }\n"
        "    qsort(buf, m, sizeof *buf, cmp_%d);\n" % idx +
        "    const int key = %d;\n" % k +
        "    const int *hit = bsearch(&key, buf, m, sizeof *buf, cmp_%d);\n" % idx +
        "    int result = (hit == NULL) ? -1 : (int)(hit - buf);\n"
        "    free(buf);\n"
        "    return result;\n"
        "}\n"
    )
    reasoning = (
        "f_%d runs a two-stage pipeline. Stage 1 (keep_) is a PRE-processing filter that compacts the "
        "input into a heap buffer keeping only values that are not multiples of 3 (ISO C11 6.5.5 "
        "modular arithmetic). Stage 2 sorts that filtered set ascending with qsort and locates the "
        "key %d with bsearch -- both using ONE shared comparator, satisfying the ISO C11 7.22.5 "
        "shared-total-order contract. The comparator returns (x>y)-(x<y), never `*a-*b`, so no signed "
        "subtraction can overflow (SEI CERT INT32-C); inputs are bounded in [0, %d) and the result is "
        "only an index bounded by the filtered count, so no arithmetic overflows (INT30-C). The single "
        "malloc is freed on every path including the empty-filter path per SEI CERT MEM31-C. Distinct "
        "inputs yield distinct filtered indices, so the testbench discriminates against any "
        "constant-return stub." % (idx, k, mod)
    )
    instruction = (
        "Implement int %s(const int *a, size_t n): first filter the array keeping only values that are "
        "not multiples of 3, then sort that filtered set with qsort and return the index of %d within "
        "it using bsearch with the SAME comparator, or -1 if %d is absent (or nothing survives the "
        "filter)." % (fn, k, k)
    )
    return _pack(idx, fn, code, reasoning, instruction, arrays, expected)


# --------------------------------------------------------------------------- #
# Tier 2 -- struct KV records + a SECOND folded quantity.                     #
# --------------------------------------------------------------------------- #
def _level2(idx, fn):
    mod, k = _params(idx)
    arrays = _arrays(idx, mod, k)

    expected = [_oracle_topic_26(a, idx, 2) for a in arrays]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct KV_%d { int key; int pos; };\n\n" % idx +
        "/* Correct comparator over struct KV by .key (CERT INT32-C): no subtraction. */\n"
        "static int cmp_%d(const void *pa, const void *pb) {\n" % idx +
        "    int x = ((const struct KV_%d *)pa)->key;\n" % idx +
        "    int y = ((const struct KV_%d *)pb)->key;\n" % idx +
        "    return (x > y) - (x < y);\n"
        "}\n\n"
        "int %s(const int *a, size_t n) {\n" % fn +
        "    if (n == 0) return -1;\n"
        "    struct KV_%d *rec = malloc(n * sizeof *rec);\n" % idx +
        "    if (rec == NULL) return -1;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        rec[i].key = a[i];\n"
        "        rec[i].pos = (int)i;\n"
        "    }\n"
        "    qsort(rec, n, sizeof *rec, cmp_%d);\n" % idx +
        "    struct KV_%d probe;\n" % idx +
        "    probe.key = %d;\n" % k +
        "    probe.pos = 0;\n"
        "    const struct KV_%d *hit =\n" % idx +
        "        bsearch(&probe, rec, n, sizeof *rec, cmp_%d);\n" % idx +
        "    int result;\n"
        "    if (hit == NULL) {\n"
        "        result = -1;\n"
        "    } else {\n"
        "        /* Second folded quantity: count of records strictly less than the\n"
        "           key (the hit's lower offset), added to the hit's sorted index. */\n"
        "        int hit_index = (int)(hit - rec);\n"
        "        int lower = 0;\n"
        "        for (size_t i = 0; i < n; ++i) {\n"
        "            if (rec[i].key < %d) ++lower;\n" % k +
        "        }\n"
        "        result = hit_index + lower;\n"
        "    }\n"
        "    free(rec);\n"
        "    return result;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a heap array of `struct KV {int key; int pos;}` records (each key bounded in "
        "[0, %d) by a floored modular map, the position bounded by n), sorts the records ascending by "
        "key with qsort, and locates the key %d with bsearch -- both using ONE shared comparator over "
        ".key that returns (x>y)-(x<y), satisfying the ISO C11 7.22.5 shared-total-order contract while "
        "avoiding the signed-subtraction overflow of `*a-*b` (SEI CERT INT32-C). It then FOLDS a second "
        "computed quantity into the result: the count of records whose key is strictly less than %d "
        "(the hit's lower offset) added to the hit's sorted index. Both summands are bounded by n (<= "
        "8) so their sum cannot overflow (SEI CERT INT30-C). The single malloc is freed on every path "
        "(MEM31-C). Distinct inputs yield distinct folded results, so the testbench discriminates "
        "against any constant-return stub." % (idx, mod, k, k)
    )
    instruction = (
        "Implement int %s(const int *a, size_t n): build {key,pos} records, sort them by key with "
        "qsort, and find %d with bsearch (shared comparator). If found, return its sorted index plus "
        "the number of keys strictly less than %d; otherwise return -1." % (fn, k, k)
    )
    return _pack(idx, fn, code, reasoning, instruction, arrays, expected)


# --------------------------------------------------------------------------- #
# Tier 3 -- linked list + collect + sort + run-length dedup + bsearch rank.   #
# --------------------------------------------------------------------------- #
def _level3(idx, fn):
    mod, k = _params(idx)
    arrays = _arrays(idx, mod, k)

    expected = [_oracle_topic_26(a, idx, 3) for a in arrays]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d { int val; struct Node_%d *next; };\n\n" % (idx, idx) +
        "/* Shared correct comparator (CERT INT32-C): no subtraction. */\n"
        "static int cmp_%d(const void *pa, const void *pb) {\n" % idx +
        "    int x = *(const int *)pa;\n"
        "    int y = *(const int *)pb;\n"
        "    return (x > y) - (x < y);\n"
        "}\n\n"
        "/* Push value before head; NULL on OOM (caller frees the partial list). */\n"
        "static struct Node_%d *push_%d(struct Node_%d *head, int v) {\n" % (idx, idx, idx) +
        "    struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "    if (node == NULL) return NULL;\n"
        "    node->val = v;\n"
        "    node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "static void free_list_%d(struct Node_%d *head) {\n" % (idx, idx) +
        "    while (head != NULL) {\n"
        "        struct Node_%d *nx = head->next;\n" % idx +
        "        free(head);\n"
        "        head = nx;\n"
        "    }\n"
        "}\n\n"
        "int %s(const int *a, size_t n) {\n" % fn +
        "    if (n == 0) return -1;\n"
        "    /* Stage 1: push every value onto a singly-linked list. */\n"
        "    struct Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        struct Node_%d *nx = push_%d(head, a[i]);\n" % (idx, idx) +
        "        if (nx == NULL) { free_list_%d(head); return -1; }\n" % idx +
        "        head = nx;\n"
        "    }\n"
        "    /* Stage 2: collect into a heap array, then free the list. */\n"
        "    int *buf = malloc(n * sizeof *buf);\n"
        "    if (buf == NULL) { free_list_%d(head); return -1; }\n" % idx +
        "    size_t w = 0;\n"
        "    for (struct Node_%d *p = head; p != NULL; p = p->next) buf[w++] = p->val;\n" % idx +
        "    free_list_%d(head);\n" % idx +
        "    /* Stage 3: sort ascending, then run-length dedup adjacent equals. */\n"
        "    qsort(buf, n, sizeof *buf, cmp_%d);\n" % idx +
        "    size_t u = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (u == 0 || buf[u - 1] != buf[i]) buf[u++] = buf[i];\n"
        "    }\n"
        "    /* Stage 4: bsearch the UNIQUE prefix for the key; return its rank. */\n"
        "    const int key = %d;\n" % k +
        "    const int *hit = bsearch(&key, buf, u, sizeof *buf, cmp_%d);\n" % idx +
        "    int result = (hit == NULL) ? -1 : (int)(hit - buf);\n"
        "    free(buf);\n"
        "    return result;\n"
        "}\n"
    )
    reasoning = (
        "f_%d composes a four-stage pipeline. Stage 1 pushes every input value onto a malloc'd "
        "singly-linked list. Stage 2 collects the values into a heap array and frees the list. Stage 3 "
        "sorts the array ascending with qsort and run-length dedups adjacent equals in place into a "
        "prefix of distinct sorted values. Stage 4 locates the key %d with bsearch over that unique "
        "prefix and returns its RANK among the distinct values, or -1. qsort and bsearch share ONE "
        "comparator returning (x>y)-(x<y), satisfying the ISO C11 7.22.5 shared-total-order contract "
        "and avoiding the signed-subtraction overflow of `*a-*b` (SEI CERT INT32-C). Inputs are bounded "
        "in [0, %d) and the only results are indices bounded by n, so no arithmetic overflows "
        "(INT30-C). Every node, plus the buffer, is freed on every path -- including the two OOM paths "
        "-- per SEI CERT MEM31-C. Distinct inputs yield distinct ranks, so the testbench discriminates "
        "against any constant-return stub." % (idx, k, mod)
    )
    instruction = (
        "Implement int %s(const int *a, size_t n): push the values onto a linked list, collect them "
        "into an array, sort ascending with qsort, remove duplicate values, then return the rank of "
        "%d among the distinct sorted values using bsearch (shared comparator), or -1 if absent." %
        (fn, k)
    )
    return _pack(idx, fn, code, reasoning, instruction, arrays, expected)


def gen_topic_26_tests(idx, complexity=0):
    """Spec-derived arrays spanning present and absent bsearch results."""
    from sample_test_entry import TestEntry

    mod, key = _params(idx)
    arrays = _arrays(idx, mod, key)
    return [
        TestEntry(
            input=tuple(values),
            expected=_oracle_topic_26(values, idx, complexity),
            discriminates_because=f"qsort-bsearch-array:{case_index}",
        )
        for case_index, values in enumerate(arrays)
    ]


family_topic_26.gen_tests = gen_topic_26_tests


def gen_topic_26_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for qsort/bsearch results."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    mod, key = _params(idx)
    sample_inputs = tuple(tuple(values) for values in _arrays(idx, mod, key))
    positive_quad = family_topic_26(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(const int *a, size_t n)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda values: _oracle_topic_26(values, idx, complexity),
            sample_inputs=sample_inputs,
            parity_case_renderer=_render_topic_26_parity_case,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_26.gen_negatives = gen_topic_26_negatives
