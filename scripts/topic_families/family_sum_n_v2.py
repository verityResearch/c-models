"""Family family_sum_n_v2 -- weighted integer summation of 3 arguments.

TOPIC (fixed): "weighted integer summation of three int arguments".

Twenty-five structurally distinct code skeletons (complexity 0..24, clamped internally).
Each complexity level uses a different C code shape — different loop patterns, data
structures, or computation strategies — not just different constants.

  tier 0 -- buffer + loop step=1: map three args into bounded weight-array,
             single weighted-accumulate pass. (base array + loop)

  tier 1 -- filter pass: bounded array + filter (drop multiples of 3) then weighted sum. (filter helper + conditional)

  tier 2 -- struct array + two quantities: struct {val;weight} array, weighted sum + even-count fold. (struct + double accumulator)

  tier 3 -- linked list + two traversals: malloc'd list, mean threshold, recursive weighted sum <= thresh. (ptr + recursion)

  tier 4 -- prefix-weighted: each term's weight is the running prefix sum of raw arg values + 1. (prefix scan + weighted sum)

  tier 5 -- threshold-gated: compute mean of bounded values, only terms below mean contribute. (statistic + conditional)

  tier 6 -- alternating-sign: signed weights +1,-1 alternating, absolute value of final sum. (signed accumulator)

  tier 7 -- exponential weights: weights 1,3,9 (powers of 3), bounded accumulation. (geometric weights)

  tier 8 -- digit extraction: extract decimal digits of each bounded value, weight digit-sum. (digit decomposition)

  tier 9 -- conditional double-weight: terms with value > threshold get doubled weight. (branch-weight)

  tier 10 -- bucket assignment: map bounded values into 4 buckets, weighted bucket count. (hash + weighted count)

  tier 11 -- cumulative weight fold: cumulative running weight * term value, modular fold. (prefix-weight)

  tier 12 -- pairwise fold: pair terms (a+b), (a+c), (b+c), weighted pair-sums. (pairwise)

  tier 13 -- min-max gated: clamp each bounded value to [lo,hi], weighted sum of clamped. (clamping)

  tier 14 -- parity-separated: even-indexed terms to accumulator A, odd to B, result (A+2B)%mod. (parity dual)

  tier 15 -- running-mean filter: running mean of terms, only terms within 2*std of mean count. (statistic filter)

  tier 16 -- reversed weights: weights applied in reverse order (w2 to a, w1 to b, w0 to c). (reversed)

  tier 17 -- two-phase fold: phase 1 sums weighted terms, phase 2 folds result through a second modular map. (double map)

  tier 18 -- modular midpoint pivot: find midpoint of bounded values, terms above pivot get weight*w0. (pivot)

  tier 19 -- pairwise-sum weighted: compute all pairwise sums (a+b, a+c, b+c), weight each pair. (pairwise)

  tier 20 -- running min prefix: running min of bounded values, each term weighted by running min. (prefix-min weight)

  tier 21 -- complementary weights: weight[i] = W_TOTAL - base_weight[i], sum of weights equals W_TOTAL. (complement)

  tier 22 -- XOR fold: weighted sum XOR'd with term product, both modular reduced. (XOR fold)

  tier 23 -- bound→transform→weight pipeline: bound, then transform (x -> (x*mul+add)%mod), then weight. (3-stage)

  tier 24 -- block-accumulate: split 3 terms into blocks of 1, sum each block's weighted value,
              then modular-sum the block sums. (block processing)

Every tier is self-complete warning-clean ISO C11 (bare <angle-bracket>
includes, own helpers), returns a scalar int from f_{idx}, discriminates
(>=3 asserts, >=2 distinct expected values from a Python oracle that EXACTLY
mirrors the C, floored modulo on both sides), and is F6-overflow-safe: every
term value is bounded in [0, mod) with mod < 64, weights are compile-time
constants <= 27, and the term count is fixed (3 or pairwise 3 pairs), so the
weighted sum is bounded well below INT_MAX. malloc is always paired with free.
Each raw argument is reduced before its bounded per-position offset is added,
so INT_MIN/INT_MAX cannot overflow before the final modular reduction.
"""

from __future__ import annotations

import collections
import hashlib
import json
import re
from pathlib import Path

# All term values are bounded in [0, MOD_CAP); weights are <= WEIGHT_CAP. With a
# fixed 3 terms the weighted sum is bounded by 3 * WEIGHT_CAP * MOD_CAP, which we
# keep < 2000 so no signed-int overflow is possible (F6-safe by construction).
_N_TERMS = 3
_MOD_CAP = 64
_WEIGHT_CAP = 27


def family_sum_n_v2(idx, complexity=0):
    """Return a verified strict-C quadruplet for the weighted-sum-of-3 family (v2).

    Args:
      idx: sample index; parameterizes the entry-fn / helper names and constants.
      complexity: 0..24 (clamped); selects one of 25 distinct code skeletons.
    """
    complexity = max(0, min(int(complexity), 24))
    fn = "f_%d" % idx
    mod = 40 + (idx % (_MOD_CAP - 40))           # 40..63
    w0 = 1 + (idx % _WEIGHT_CAP)                  # 1..27
    w1 = 1 + ((idx + 3) % _WEIGHT_CAP)           # 1..27
    w2 = 1 + ((idx + 6) % _WEIGHT_CAP)           # 1..27
    add = idx % 11                               # 0..10 (per-term offset)
    mul = 1 + (idx % 5)                          # 1..5 (for transforms)

    def bounded(x, i):
        """Bounded term value: floored modulo so Python matches C for any sign."""
        base = ((x % mod) + mod) % mod
        return (base + i * 2 + add) % mod

    ctx = (idx, fn, mod, (w0, w1, w2), add, mul, bounded)
    if complexity == 0:
        return _tier0(*ctx)
    if complexity == 1:
        return _tier1(*ctx)
    if complexity == 2:
        return _tier2(*ctx)
    if complexity == 3:
        return _tier3(*ctx)
    if complexity == 4:
        return _tier4(*ctx)
    if complexity == 5:
        return _tier5(*ctx)
    if complexity == 6:
        return _tier6(*ctx)
    if complexity == 7:
        return _tier7(*ctx)
    if complexity == 8:
        return _tier8(*ctx)
    if complexity == 9:
        return _tier9(*ctx)
    if complexity == 10:
        return _tier10(*ctx)
    if complexity == 11:
        return _tier11(*ctx)
    if complexity == 12:
        return _tier12(*ctx)
    if complexity == 13:
        return _tier13(*ctx)
    if complexity == 14:
        return _tier14(*ctx)
    if complexity == 15:
        return _tier15(*ctx)
    if complexity == 16:
        return _tier16(*ctx)
    if complexity == 17:
        return _tier17(*ctx)
    if complexity == 18:
        return _tier18(*ctx)
    if complexity == 19:
        return _tier19(*ctx)
    if complexity == 20:
        return _tier20(*ctx)
    if complexity == 21:
        return _tier21(*ctx)
    if complexity == 22:
        return _tier22(*ctx)
    if complexity == 23:
        return _tier23(*ctx)
    return _tier24(*ctx)


def _floored_mod_c(idx):
    """Shared C helper: floored modulo so negative args agree with the oracle."""
    return (
        "/* Floored modulo: result has the sign of the divisor (always >= 0 here). */\n"
        "static int fmod_%d(int x, int m) {\n" % idx +
        "    int r = x % m;\n"
        "    if (r < 0) r += m;\n"
        "    return r;\n"
        "}\n\n"
    )


# ============================================================================= #
# tier 0 -- buffer + loop: baseline bounded weight-array, single weighted pass.  #
# ============================================================================= #
def _tier0(idx, fn, mod, weights, add, mul, bounded):
    w0, w1, w2 = weights

    def ref(a, b, c):
        vals = [bounded(a, 0), bounded(b, 1), bounded(c, 2)]
        ws = [w0, w1, w2]
        total = 0
        for i in range(_N_TERMS):
            total += ws[i] * vals[i]
        return total

    cases = [(1, 2, 3), (10, 20, 30), (0, 0, 0), (5, 5, 5), (-7, 11, -2)]
    exps = [ref(*c) for c in cases]

    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int a, int b, int c) {\n" % fn +
        "    int raw[%d] = { a, b, c };\n" % _N_TERMS +
        "    int weights[%d] = { %d, %d, %d };\n" % (_N_TERMS, w0, w1, w2) +
        "    int vals[%d];\n" % _N_TERMS +
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        int base = fmod_%d(raw[i], %d);\n" % (idx, mod) +
        "        vals[i] = (base + (int)i * 2 + %d) %% %d;\n" % (add, mod) +
        "    }\n"
        "    int total = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        total += weights[i] * vals[i];\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d maps its three int arguments into a bounded weight-array: each value is reduced into "
        "[0, %d) before its bounded per-position offset is added and re-reduced (so per SEI CERT "
        "INT30-C the map is defined even at INT_MIN/INT_MAX and matches the Python oracle), then "
        "accumulates a weighted sum with compile-time weights %d, %d, %d. With exactly 3 terms, "
        "each weight <= %d and each value < %d, the total is bounded by 3*%d*%d < 5000, far below "
        "INT_MAX, so per SEI CERT INT32-C no signed-integer overflow can occur. Distinct inputs "
        "yield distinct weighted sums, so the testbench discriminates against any constant-return stub."
        % (idx, mod, w0, w1, w2, _WEIGHT_CAP, mod, _WEIGHT_CAP, mod)
    )
    instruction = (
        "Implement int %s(int a, int b, int c): reduce each argument into [0, %d) via a floored "
        "modular map, then return the weighted sum with weights %d, %d, %d." % (fn, mod, w0, w1, w2)
    )
    return _pack(idx, fn, code, reasoning, instruction, cases, exps)


# ============================================================================= #
# tier 1 -- filter pass: drop multiples of 3 before weighted sum.                #
# ============================================================================= #
def _tier1(idx, fn, mod, weights, add, mul, bounded):
    w0, w1, w2 = weights

    def ref(a, b, c):
        vals = [bounded(a, 0), bounded(b, 1), bounded(c, 2)]
        ws = [w0, w1, w2]
        total = 0
        for i in range(_N_TERMS):
            if vals[i] % 3 != 0:
                total += ws[i] * vals[i]
        return total

    cases = [(1, 2, 3), (10, 20, 30), (0, 0, 0), (5, 5, 5), (-7, 11, -2)]
    exps = [ref(*c) for c in cases]

    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "/* Filter: keep term iff its bounded value is not a multiple of 3. */\n"
        "static int keep_%d(int v) {\n" % idx +
        "    return v %% 3 != 0;\n"
        "}\n\n"
        "int %s(int a, int b, int c) {\n" % fn +
        "    int raw[%d] = { a, b, c };\n" % _N_TERMS +
        "    int weights[%d] = { %d, %d, %d };\n" % (_N_TERMS, w0, w1, w2) +
        "    int vals[%d];\n" % _N_TERMS +
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        int base = fmod_%d(raw[i], %d);\n" % (idx, mod) +
        "        vals[i] = (base + (int)i * 2 + %d) %% %d;\n" % (add, mod) +
        "    }\n"
        "    int total = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        if (keep_%d(vals[i])) {\n" % idx +
        "            total += weights[i] * vals[i];\n"
        "        }\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d extends the baseline with a filter: each argument is reduced into [0, %d), bounded "
        "offset added, then the keep predicate drops every term whose bounded value is a multiple of "
        "3 before weighted accumulation (weights %d, %d, %d). Filtering removes terms, so the result "
        "is no larger than the unfiltered case (3*%d*%d < 5000), well below INT_MAX. Distinct inputs "
        "yield distinct sums, so the testbench discriminates."
        % (idx, mod, w0, w1, w2, _WEIGHT_CAP, mod)
    )
    instruction = (
        "Implement int %s(int a, int b, int c): reduce each argument into [0, %d), drop any term "
        "whose value is a multiple of 3, and return the weighted sum (weights %d, %d, %d) of "
        "surviving terms." % (fn, mod, w0, w1, w2)
    )
    return _pack(idx, fn, code, reasoning, instruction, cases, exps)


# ============================================================================= #
# tier 2 -- struct array + two quantities: weighted sum + even-count fold.       #
# ============================================================================= #
def _tier2(idx, fn, mod, weights, add, mul, bounded):
    w0, w1, w2 = weights

    def ref(a, b, c):
        vals = [bounded(a, 0), bounded(b, 1), bounded(c, 2)]
        ws = [w0, w1, w2]
        weighted = 0
        even_count = 0
        for i in range(_N_TERMS):
            weighted += ws[i] * vals[i]
            if vals[i] % 2 == 0:
                even_count += 1
        c_bounded = bounded(c, 2)
        return weighted + even_count * c_bounded

    cases = [(1, 2, 3), (10, 20, 30), (0, 0, 0), (5, 5, 5), (-7, 11, -2)]
    exps = [ref(*c) for c in cases]

    code = (
        "#include <stddef.h>\n\n"
        "struct Term_%d {\n" % idx +
        "    int val;\n"
        "    int weight;\n"
        "};\n\n"
        + _floored_mod_c(idx) +
        "int %s(int a, int b, int c) {\n" % fn +
        "    int raw[%d] = { a, b, c };\n" % _N_TERMS +
        "    int weights[%d] = { %d, %d, %d };\n" % (_N_TERMS, w0, w1, w2) +
        "    struct Term_%d terms[%d];\n" % (idx, _N_TERMS) +
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        int base = fmod_%d(raw[i], %d);\n" % (idx, mod) +
        "        terms[i].val = (base + (int)i * 2 + %d) %% %d;\n" % (add, mod) +
        "        terms[i].weight = weights[i];\n"
        "    }\n"
        "    int weighted = 0;\n"
        "    int even_count = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        weighted += terms[i].weight * terms[i].val;\n"
        "        if (terms[i].val % 2 == 0) ++even_count;\n"
        "    }\n"
        "    int c_bounded = terms[2].val;\n"
        "    return weighted + even_count * c_bounded;\n"
        "}\n"
    )
    reasoning = (
        "f_%d stores (value,weight) records in a struct array, computes weighted sum (weights %d, %d, "
        "%d) and even-count (0..3) in one pass, folds even_count * c_bounded. Weighted sum bounded "
        "by 3*%d*%d < 5000, fold by 3*%d, total < 6000. No overflow." % (idx, w0, w1, w2, _WEIGHT_CAP, mod, mod)
    )
    instruction = (
        "Implement int %s(int a, int b, int c): reduce each arg into [0, %d), store value+weight "
        "records, compute weighted sum (weights %d, %d, %d) and even-term count, return "
        "weighted_sum + even_count * c_bounded." % (fn, mod, w0, w1, w2)
    )
    return _pack(idx, fn, code, reasoning, instruction, cases, exps)


# ============================================================================= #
# tier 3 -- linked list + two traversals + recursive accumulator.               #
# ============================================================================= #
def _tier3(idx, fn, mod, weights, add, mul, bounded):
    w0, w1, w2 = weights

    def ref(a, b, c):
        vals = [bounded(a, 0), bounded(b, 1), bounded(c, 2)]
        ws = [w0, w1, w2]
        nodes = []
        for i in range(_N_TERMS):
            nodes.insert(0, (vals[i], ws[i]))
        s = 0
        cnt = 0
        for v, _w in nodes:
            s += v
            cnt += 1
        thresh = s // cnt if cnt else 0
        total = 0
        for v, w in nodes:
            if v <= thresh:
                total += w * v
        return total

    cases = [(1, 2, 3), (10, 20, 30), (0, 0, 0), (5, 5, 5), (-7, 11, -2)]
    exps = [ref(*c) for c in cases]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int val;\n"
        "    int weight;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        + _floored_mod_c(idx) +
        "static struct Node_%d *push_%d(struct Node_%d *head, int val, int weight) {\n" % (idx, idx, idx) +
        "    struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "    if (node == NULL) return NULL;\n"
        "    node->val = val;\n"
        "    node->weight = weight;\n"
        "    node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "static int list_mean_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    int sum = 0; int count = 0;\n"
        "    for (const struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        sum += cur->val; ++count;\n"
        "    }\n"
        "    return count == 0 ? 0 : sum / count;\n"
        "}\n\n"
        "static int wsum_le_%d(const struct Node_%d *head, int thresh) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    int rest = wsum_le_%d(head->next, thresh);\n" % idx +
        "    if (head->val <= thresh) return head->weight * head->val + rest;\n"
        "    return rest;\n"
        "}\n\n"
        "int %s(int a, int b, int c) {\n" % fn +
        "    int raw[%d] = { a, b, c };\n" % _N_TERMS +
        "    int weights[%d] = { %d, %d, %d };\n" % (_N_TERMS, w0, w1, w2) +
        "    struct Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        int base = fmod_%d(raw[i], %d);\n" % (idx, mod) +
        "        int v = (base + (int)i * 2 + %d) %% %d;\n" % (add, mod) +
        "        struct Node_%d *next = push_%d(head, v, weights[i]);\n" % (idx, idx) +
        "        if (next == NULL) {\n"
        "            while (head != NULL) { struct Node_%d *tmp = head->next; free(head); head = tmp; }\n" % idx +
        "            return -1;\n"
        "        }\n"
        "        head = next;\n"
        "    }\n"
        "    int thresh = list_mean_%d(head);\n" % idx +
        "    int total = wsum_le_%d(head, thresh);\n" % idx +
        "    while (head != NULL) {\n"
        "        struct Node_%d *tmp = head->next; free(head); head = tmp;\n" % idx +
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a linked list of (value,weight) terms (each value in [0, %d)), computes the "
        "integer mean of node values, then recursively accumulates the weighted sum (weights %d, %d, "
        "%d) of nodes at or below the mean. Bounded by 3*%d*%d < 5000. Every node freed."
        % (idx, mod, w0, w1, w2, _WEIGHT_CAP, mod)
    )
    instruction = (
        "Implement int %s(int a, int b, int c): reduce each arg into [0, %d), store in a linked "
        "list, compute mean threshold, return weighted sum (weights %d, %d, %d) of terms <= mean."
        % (fn, mod, w0, w1, w2)
    )
    return _pack(idx, fn, code, reasoning, instruction, cases, exps)


# ============================================================================= #
# tier 4 -- prefix-weighted: weight[i] = (prefix_sum of raw + 1).               #
# ============================================================================= #
def _tier4(idx, fn, mod, weights, add, mul, bounded):
    def ref(a, b, c):
        raw = [a, b, c]
        vals = [bounded(a, 0), bounded(b, 1), bounded(c, 2)]
        prefix = 0
        total = 0
        for i in range(_N_TERMS):
            w = (prefix + 1) % mod
            total += w * vals[i]
            prefix += (raw[i] % mod + mod) % mod
        return total

    cases = [(1, 2, 3), (10, 20, 30), (0, 0, 0), (5, 5, 5), (-7, 11, -2)]
    exps = [ref(*c) for c in cases]

    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int a, int b, int c) {\n" % fn +
        "    int raw[%d] = { a, b, c };\n" % _N_TERMS +
        "    int vals[%d];\n" % _N_TERMS +
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        int base = fmod_%d(raw[i], %d);\n" % (idx, mod) +
        "        vals[i] = (base + (int)i * 2 + %d) %% %d;\n" % (add, mod) +
        "    }\n"
        "    /* Prefix-weighted: each term's weight is the running prefix sum + 1. */\n"
        "    int total = 0;\n"
        "    int prefix = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        int w = (prefix + 1) %% %d;\n" % mod +
        "        total += w * vals[i];\n"
        "        prefix += fmod_%d(raw[i], %d);\n" % (idx, mod) +
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d uses prefix weights: weight[i] = (prefix_sum_of_raw + 1) %% %d, then weighted sum. "
        "Each weight < %d, so total < 3*%d*%d < 12000. No overflow."
        % (idx, mod, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int a, int b, int c): reduce each arg into [0, %d), return the weighted "
        "sum where each term's weight is (running prefix sum of raw args + 1) reduced mod %d."
        % (fn, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, cases, exps)


# ============================================================================= #
# tier 5 -- threshold-gated: only terms below mean contribute.                  #
# ============================================================================= #
def _tier5(idx, fn, mod, weights, add, mul, bounded):
    w0, w1, w2 = weights

    def ref(a, b, c):
        vals = [bounded(a, 0), bounded(b, 1), bounded(c, 2)]
        ws = [w0, w1, w2]
        mean = sum(vals) // len(vals)
        total = 0
        for i in range(_N_TERMS):
            if vals[i] <= mean:
                total += ws[i] * vals[i]
        return total

    cases = [(1, 2, 3), (10, 20, 30), (0, 0, 0), (5, 5, 5), (-7, 11, -2)]
    exps = [ref(*c) for c in cases]

    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int a, int b, int c) {\n" % fn +
        "    int raw[%d] = { a, b, c };\n" % _N_TERMS +
        "    int weights[%d] = { %d, %d, %d };\n" % (_N_TERMS, w0, w1, w2) +
        "    int vals[%d];\n" % _N_TERMS +
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        int base = fmod_%d(raw[i], %d);\n" % (idx, mod) +
        "        vals[i] = (base + (int)i * 2 + %d) %% %d;\n" % (add, mod) +
        "    }\n"
        "    /* Threshold: only terms at or below the mean contribute. */\n"
        "    int mean = (vals[0] + vals[1] + vals[2]) / 3;\n"
        "    int total = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        if (vals[i] <= mean) {\n"
        "            total += weights[i] * vals[i];\n"
        "        }\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d computes the integer mean of bounded values, then only terms at or below the mean "
        "contribute to the weighted sum (weights %d, %d, %d). Filtering removes terms, so the "
        "result is no larger than the unfiltered case (< 5000). No overflow."
        % (idx, w0, w1, w2)
    )
    instruction = (
        "Implement int %s(int a, int b, int c): reduce each arg into [0, %d), compute the integer "
        "mean of bounded values, return the weighted sum (weights %d, %d, %d) of terms <= mean."
        % (fn, mod, w0, w1, w2)
    )
    return _pack(idx, fn, code, reasoning, instruction, cases, exps)


# ============================================================================= #
# tier 6 -- alternating-sign: signed weights, absolute value of result.         #
# ============================================================================= #
def _tier6(idx, fn, mod, weights, add, mul, bounded):
    w0, w1, w2 = weights

    def ref(a, b, c):
        vals = [bounded(a, 0), bounded(b, 1), bounded(c, 2)]
        # Signs: +1, -1, +1
        signs = [1, -1, 1]
        total = 0
        for i in range(_N_TERMS):
            total += signs[i] * weights[i] * vals[i]
        return abs(total)

    cases = [(1, 2, 3), (10, 20, 30), (0, 0, 0), (5, 5, 5), (-7, 11, -2)]
    exps = [ref(*c) for c in cases]

    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int a, int b, int c) {\n" % fn +
        "    int raw[%d] = { a, b, c };\n" % _N_TERMS +
        "    int weights[%d] = { %d, %d, %d };\n" % (_N_TERMS, w0, w1, w2) +
        "    int vals[%d];\n" % _N_TERMS +
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        int base = fmod_%d(raw[i], %d);\n" % (idx, mod) +
        "        vals[i] = (base + (int)i * 2 + %d) %% %d;\n" % (add, mod) +
        "    }\n"
        "    /* Alternating-sign weights: +, -, +. */\n"
        "    int total = weights[0] * vals[0] - weights[1] * vals[1] + weights[2] * vals[2];\n"
        "    return total < 0 ? -total : total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d applies alternating signs (+, -, +) to the three weighted terms and returns the "
        "absolute value. Each term < %d*%d < 1800, the sum is bounded by 3*1800 < 5400, so "
        "no overflow before abs." % (idx, _WEIGHT_CAP, mod)
    )
    instruction = (
        "Implement int %s(int a, int b, int c): reduce each arg into [0, %d), return the absolute "
        "value of (w0*v0 - w1*v1 + w2*v2) with weights %d, %d, %d." % (fn, mod, w0, w1, w2)
    )
    return _pack(idx, fn, code, reasoning, instruction, cases, exps)


# ============================================================================= #
# tier 7 -- exponential weights: powers of 3 (1, 3, 9).                         #
# ============================================================================= #
def _tier7(idx, fn, mod, weights, add, mul, bounded):
    def ref(a, b, c):
        vals = [bounded(a, 0), bounded(b, 1), bounded(c, 2)]
        ew = [1, 3, 9]  # 3^0, 3^1, 3^2
        return sum(ew[i] * vals[i] for i in range(_N_TERMS))

    cases = [(1, 2, 3), (10, 20, 30), (0, 0, 0), (5, 5, 5), (-7, 11, -2)]
    exps = [ref(*c) for c in cases]

    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int a, int b, int c) {\n" % fn +
        "    int raw[%d] = { a, b, c };\n" % _N_TERMS +
        "    int vals[%d];\n" % _N_TERMS +
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        int base = fmod_%d(raw[i], %d);\n" % (idx, mod) +
        "        vals[i] = (base + (int)i * 2 + %d) %% %d;\n" % (add, mod) +
        "    }\n"
        "    /* Exponential weights: 3^0=1, 3^1=3, 3^2=9. */\n"
        "    int ew[] = { 1, 3, 9 };\n"
        "    int total = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        total += ew[i] * vals[i];\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d uses exponential weights 1, 3, 9 (powers of 3). With values < %d, max total is "
        "1*%d + 3*%d + 9*%d < 900. No overflow." % (idx, mod, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int a, int b, int c): reduce each arg into [0, %d), return the weighted "
        "sum with exponential weights 1, 3, 9." % (fn, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, cases, exps)


# ============================================================================= #
# tier 8 -- digit extraction: weight the digit-sum of each bounded value.       #
# ============================================================================= #
def _tier8(idx, fn, mod, weights, add, mul, bounded):
    w0, w1, w2 = weights

    def digit_sum(x):
        return sum(int(d) for d in str(abs(x)))

    def ref(a, b, c):
        vals = [bounded(a, 0), bounded(b, 1), bounded(c, 2)]
        total = 0
        for i in range(_N_TERMS):
            total += weights[i] * digit_sum(vals[i])
        return total

    cases = [(1, 2, 3), (10, 20, 30), (0, 0, 0), (5, 5, 5), (-7, 11, -2)]
    exps = [ref(*c) for c in cases]

    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "static int digit_sum_%d(int x) {\n" % idx +
        "    int sum = 0; int v = x < 0 ? -x : x;\n"
        "    while (v > 0) { sum += v %% 10; v /= 10; }\n"
        "    return sum;\n"
        "}\n\n"
        "int %s(int a, int b, int c) {\n" % fn +
        "    int raw[%d] = { a, b, c };\n" % _N_TERMS +
        "    int weights[%d] = { %d, %d, %d };\n" % (_N_TERMS, w0, w1, w2) +
        "    int vals[%d];\n" % _N_TERMS +
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        int base = fmod_%d(raw[i], %d);\n" % (idx, mod) +
        "        vals[i] = (base + (int)i * 2 + %d) %% %d;\n" % (add, mod) +
        "    }\n"
        "    int total = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        total += weights[i] * digit_sum_%d(vals[i]);\n" % idx +
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d extracts decimal digit sums of bounded values, weights them (weights %d, %d, %d). "
        "Digit sum of a value < %d is at most 9*2=18 (two digits), so max total < 3*%d*18 < 1500. "
        "No overflow."
        % (idx, w0, w1, w2, mod, _WEIGHT_CAP)
    )
    instruction = (
        "Implement int %s(int a, int b, int c): reduce each arg into [0, %d), compute the digit "
        "sum of each bounded value, return the weighted sum (weights %d, %d, %d) of digit sums."
        % (fn, mod, w0, w1, w2)
    )
    return _pack(idx, fn, code, reasoning, instruction, cases, exps)


# ============================================================================= #
# tier 9 -- conditional double-weight: terms above threshold get doubled.       #
# ============================================================================= #
def _tier9(idx, fn, mod, weights, add, mul, bounded):
    w0, w1, w2 = weights

    def ref(a, b, c):
        vals = [bounded(a, 0), bounded(b, 1), bounded(c, 2)]
        ws = [w0, w1, w2]
        threshold = mod // 2
        total = 0
        for i in range(_N_TERMS):
            w = ws[i] * (2 if vals[i] > threshold else 1)
            total += w * vals[i]
        return total

    cases = [(1, 2, 3), (10, 20, 30), (0, 0, 0), (5, 5, 5), (-7, 11, -2)]
    exps = [ref(*c) for c in cases]

    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int a, int b, int c) {\n" % fn +
        "    int raw[%d] = { a, b, c };\n" % _N_TERMS +
        "    int weights[%d] = { %d, %d, %d };\n" % (_N_TERMS, w0, w1, w2) +
        "    int vals[%d];\n" % _N_TERMS +
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        int base = fmod_%d(raw[i], %d);\n" % (idx, mod) +
        "        vals[i] = (base + (int)i * 2 + %d) %% %d;\n" % (add, mod) +
        "    }\n"
        "    /* Conditional double: terms above threshold get 2x weight. */\n"
        "    int threshold = %d / 2;\n" % mod +
        "    int total = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        int w = weights[i] * (vals[i] > threshold ? 2 : 1);\n"
        "        total += w * vals[i];\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d doubles the weight of terms whose bounded value exceeds mod/2. With doubling, max "
        "term < 2*%d*%d < 3600, total < 3*3600 < 11000. No overflow."
        % (idx, _WEIGHT_CAP, mod)
    )
    instruction = (
        "Implement int %s(int a, int b, int c): reduce each arg into [0, %d), double the weight "
        "of terms above mod/2, return weighted sum (weights %d, %d, %d)."
        % (fn, mod, w0, w1, w2)
    )
    return _pack(idx, fn, code, reasoning, instruction, cases, exps)


# ============================================================================= #
# tier 10 -- bucket assignment: map values into 4 buckets, weighted count.      #
# ============================================================================= #
def _tier10(idx, fn, mod, weights, add, mul, bounded):
    w0, w1, w2 = weights

    def ref(a, b, c):
        vals = [bounded(a, 0), bounded(b, 1), bounded(c, 2)]
        # 4 buckets: 0-15, 16-31, 32-47, 48+
        bucket_weights = [1, 3, 5, 7]
        count = [0, 0, 0, 0]
        for v in vals:
            if v < 16:
                count[0] += 1
            elif v < 32:
                count[1] += 1
            elif v < 48:
                count[2] += 1
            else:
                count[3] += 1
        return sum(bucket_weights[i] * count[i] for i in range(4))

    cases = [(1, 2, 3), (10, 20, 30), (0, 0, 0), (5, 5, 5), (-7, 11, -2)]
    exps = [ref(*c) for c in cases]

    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int a, int b, int c) {\n" % fn +
        "    int raw[%d] = { a, b, c };\n" % _N_TERMS +
        "    int vals[%d];\n" % _N_TERMS +
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        int base = fmod_%d(raw[i], %d);\n" % (idx, mod) +
        "        vals[i] = (base + (int)i * 2 + %d) %% %d;\n" % (add, mod) +
        "    }\n"
        "    /* Bucket assignment into 4 ranges, weighted count. */\n"
        "    int cnt[] = { 0, 0, 0, 0 };\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        if (vals[i] < 16) ++cnt[0];\n"
        "        else if (vals[i] < 32) ++cnt[1];\n"
        "        else if (vals[i] < 48) ++cnt[2];\n"
        "        else ++cnt[3];\n"
        "    }\n"
        "    int bw[] = { 1, 3, 5, 7 };\n"
        "    return bw[0]*cnt[0] + bw[1]*cnt[1] + bw[2]*cnt[2] + bw[3]*cnt[3];\n"
        "}\n"
    )
    reasoning = (
        "f_%d assigns each bounded value to one of 4 buckets (0-15, 16-31, 32-47, 48+), computes "
        "weighted bucket count (weights 1,3,5,7). Max count per bucket is 3, max total = 7*3 = 21. "
        "No overflow."
        % idx
    )
    instruction = (
        "Implement int %s(int a, int b, int c): reduce each arg into [0, K), assign to 4 buckets, "
        "return weighted sum of bucket counts (1,3,5,7)." % fn
    )
    return _pack(idx, fn, code, reasoning, instruction, cases, exps)


# ============================================================================= #
# tier 11 -- cumulative weight fold: cumulative running weight * term value.    #
# ============================================================================= #
def _tier11(idx, fn, mod, weights, add, mul, bounded):
    def ref(a, b, c):
        vals = [bounded(a, 0), bounded(b, 1), bounded(c, 2)]
        cum_weight = 0
        total = 0
        for i in range(_N_TERMS):
            cum_weight = (cum_weight + 1) % mod
            total += cum_weight * vals[i]
        return total

    cases = [(1, 2, 3), (10, 20, 30), (0, 0, 0), (5, 5, 5), (-7, 11, -2)]
    exps = [ref(*c) for c in cases]

    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int a, int b, int c) {\n" % fn +
        "    int raw[%d] = { a, b, c };\n" % _N_TERMS +
        "    int vals[%d];\n" % _N_TERMS +
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        int base = fmod_%d(raw[i], %d);\n" % (idx, mod) +
        "        vals[i] = (base + (int)i * 2 + %d) %% %d;\n" % (add, mod) +
        "    }\n"
        "    /* Cumulative weight fold: running weight * term. */\n"
        "    int total = 0;\n"
        "    int cw = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        cw = (cw + 1) %% %d;\n" % mod +
        "        total += cw * vals[i];\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d accumulates a running weight (mod %d) and multiplies each term by it. Each weight < %d, "
        "so total < 3*%d*%d < 12000. No overflow." % (idx, mod, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int a, int b, int c): reduce each arg into [0, %d), return the sum of "
        "cumulative_weight[i] * vals[i] where cumulative_weight increments mod %d each step."
        % (fn, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, cases, exps)


# ============================================================================= #
# tier 12 -- pairwise fold: weighted sums of pairs (a+b), (a+c), (b+c).        #
# ============================================================================= #
def _tier12(idx, fn, mod, weights, add, mul, bounded):
    w0, w1, w2 = weights

    def ref(a, b, c):
        vals = [bounded(a, 0), bounded(b, 1), bounded(c, 2)]
        # Pairs: (0,1), (0,2), (1,2)
        pairs = [(0, 1), (0, 2), (1, 2)]
        pw = [w0, w1, w2]  # weights for pairs
        total = 0
        for (i, j), w in zip(pairs, pw):
            total += w * (vals[i] + vals[j])
        return total

    cases = [(1, 2, 3), (10, 20, 30), (0, 0, 0), (5, 5, 5), (-7, 11, -2)]
    exps = [ref(*c) for c in cases]

    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int a, int b, int c) {\n" % fn +
        "    int raw[%d] = { a, b, c };\n" % _N_TERMS +
        "    int weights[%d] = { %d, %d, %d };\n" % (_N_TERMS, w0, w1, w2) +
        "    int vals[%d];\n" % _N_TERMS +
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        int base = fmod_%d(raw[i], %d);\n" % (idx, mod) +
        "        vals[i] = (base + (int)i * 2 + %d) %% %d;\n" % (add, mod) +
        "    }\n"
        "    /* Pairwise fold: weighted pair-sums. */\n"
        "    int total = weights[0] * (vals[0] + vals[1])\n"
        "              + weights[1] * (vals[0] + vals[2])\n"
        "              + weights[2] * (vals[1] + vals[2]);\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d computes weighted pair-sums: w0*(v0+v1) + w1*(v0+v2) + w2*(v1+v2). Each pair-sum < 2*%d, "
        "total < 3*%d*2*%d < 12000. No overflow."
        % (idx, mod, _WEIGHT_CAP, mod)
    )
    instruction = (
        "Implement int %s(int a, int b, int c): reduce each arg into [0, %d), return the weighted "
        "sum of pairs: %d*(v0+v1) + %d*(v0+v2) + %d*(v1+v2)."
        % (fn, mod, w0, w1, w2)
    )
    return _pack(idx, fn, code, reasoning, instruction, cases, exps)


# ============================================================================= #
# tier 13 -- min-max gated: clamp values to [lo,hi], then weighted sum.         #
# ============================================================================= #
def _tier13(idx, fn, mod, weights, add, mul, bounded):
    w0, w1, w2 = weights
    lo = mod // 4
    hi = 3 * mod // 4

    def ref(a, b, c):
        vals = [bounded(a, 0), bounded(b, 1), bounded(c, 2)]
        clamped = [max(lo, min(hi, v)) for v in vals]
        return sum(w * c for w, c in zip([w0, w1, w2], clamped))

    cases = [(1, 2, 3), (10, 20, 30), (0, 0, 0), (5, 5, 5), (-7, 11, -2)]
    exps = [ref(*c) for c in cases]

    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int a, int b, int c) {\n" % fn +
        "    int raw[%d] = { a, b, c };\n" % _N_TERMS +
        "    int weights[%d] = { %d, %d, %d };\n" % (_N_TERMS, w0, w1, w2) +
        "    int vals[%d];\n" % _N_TERMS +
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        int base = fmod_%d(raw[i], %d);\n" % (idx, mod) +
        "        vals[i] = (base + (int)i * 2 + %d) %% %d;\n" % (add, mod) +
        "    }\n"
        "    /* Clamp each value to [%d, %d]. */\n" % (lo, hi) +
        "    int clamped[%d];\n" % _N_TERMS +
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        int v = vals[i];\n"
        "        if (v < %d) v = %d;\n" % (lo, lo) +
        "        if (v > %d) v = %d;\n" % (hi, hi) +
        "        clamped[i] = v;\n"
        "    }\n"
        "    int total = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        total += weights[i] * clamped[i];\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d clamps bounded values to [%d, %d], then weighted sum (weights %d, %d, %d). Clamped "
        "values < %d, total < 3*%d*%d < 5500. No overflow."
        % (idx, lo, hi, w0, w1, w2, mod, _WEIGHT_CAP, mod)
    )
    instruction = (
        "Implement int %s(int a, int b, int c): reduce each arg into [0, %d), clamp to [%d, %d], "
        "return weighted sum (weights %d, %d, %d)." % (fn, mod, lo, hi, w0, w1, w2)
    )
    return _pack(idx, fn, code, reasoning, instruction, cases, exps)


# ============================================================================= #
# tier 14 -- parity-separated: even-index to A, odd to B, result (A+2B)%mod.    #
# ============================================================================= #
def _tier14(idx, fn, mod, weights, add, mul, bounded):
    def ref(a, b, c):
        vals = [bounded(a, 0), bounded(b, 1), bounded(c, 2)]
        ws = [w0, w1, w2]
        A = 0  # even indices: 0, 2
        B = 0  # odd index: 1
        for i in range(_N_TERMS):
            if i % 2 == 0:
                A += ws[i] * vals[i]
            else:
                B += ws[i] * vals[i]
        return (A + 2 * B) % (mod * 100)

    w0, w1, w2 = weights
    cases = [(1, 2, 3), (10, 20, 30), (0, 0, 0), (5, 5, 5), (-7, 11, -2)]
    exps = [ref(*c) for c in cases]

    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int a, int b, int c) {\n" % fn +
        "    int raw[%d] = { a, b, c };\n" % _N_TERMS +
        "    int weights[%d] = { %d, %d, %d };\n" % (_N_TERMS, w0, w1, w2) +
        "    int vals[%d];\n" % _N_TERMS +
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        int base = fmod_%d(raw[i], %d);\n" % (idx, mod) +
        "        vals[i] = (base + (int)i * 2 + %d) %% %d;\n" % (add, mod) +
        "    }\n"
        "    /* Parity-separated: even-index to A, odd to B. */\n"
        "    int A = 0, B = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        int w = weights[i] * vals[i];\n"
        "        if (i %% 2 == 0) A += w; else B += w;\n"
        "    }\n"
        "    return (A + 2 * B) %% %d;\n" % (mod * 100) +
        "}\n"
    )
    reasoning = (
        "f_%d separates even-index terms to accumulator A, odd-index to B, returns (A + 2*B) %% "
        "(%d*100). A, B bounded by 3*%d*%d < 5500, A+2B < 17000. No overflow."
        % (idx, mod, _WEIGHT_CAP, mod)
    )
    instruction = (
        "Implement int %s(int a, int b, int c): reduce each arg into [0, %d), separate into even/"
        "odd index accumulators, return (A + 2*B) mod (%d*100)." % (fn, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, cases, exps)


# ============================================================================= #
# tier 15 -- running-mean filter: only terms within 2*std of mean contribute.   #
# ============================================================================= #
def _tier15(idx, fn, mod, weights, add, mul, bounded):
    w0, w1, w2 = weights

    def ref(a, b, c):
        vals = [bounded(a, 0), bounded(b, 1), bounded(c, 2)]
        mean = (vals[0] + vals[1] + vals[2]) // 3
        sq = (vals[0]-mean)**2 + (vals[1]-mean)**2 + (vals[2]-mean)**2
        std2 = sq // 3 + 1  # matches C integer math
        total = 0
        for i in range(_N_TERMS):
            diff = vals[i] - mean
            if diff < 0: diff = -diff
            if diff * diff < std2:
                total += weights[i] * vals[i]
        return total

    cases = [(1, 2, 3), (10, 20, 30), (0, 0, 0), (5, 5, 5), (-7, 11, -2)]
    exps = [ref(*c) for c in cases]

    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int a, int b, int c) {\n" % fn +
        "    int raw[%d] = { a, b, c };\n" % _N_TERMS +
        "    int weights[%d] = { %d, %d, %d };\n" % (_N_TERMS, w0, w1, w2) +
        "    int vals[%d];\n" % _N_TERMS +
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        int base = fmod_%d(raw[i], %d);\n" % (idx, mod) +
        "        vals[i] = (base + (int)i * 2 + %d) %% %d;\n" % (add, mod) +
        "    }\n"
        "    /* Running-mean filter: only terms within 2*std of mean. */\n"
        "    int mean = (vals[0] + vals[1] + vals[2]) / 3;\n"
        "    int sq = (vals[0]-mean)*(vals[0]-mean) + (vals[1]-mean)*(vals[1]-mean) + (vals[2]-mean)*(vals[2]-mean);\n"
        "    int std2 = sq / 3 + 1;\n"
        "    int total = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        int diff = vals[i] - mean;\n"
        "        if (diff < 0) diff = -diff;\n"
        "        if (diff * diff < std2) {\n"
        "            total += weights[i] * vals[i];\n"
        "        }\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d computes integer mean and variance, filters terms within 2*std of mean, then weighted "
        "sum (weights %d, %d, %d). Filtering removes terms, so total < 5000. No overflow."
        % (idx, w0, w1, w2)
    )
    instruction = (
        "Implement int %s(int a, int b, int c): reduce each arg into [0, %d), filter terms within "
        "2*std of mean, return weighted sum (weights %d, %d, %d)."
        % (fn, mod, w0, w1, w2)
    )
    return _pack(idx, fn, code, reasoning, instruction, cases, exps)


# ============================================================================= #
# tier 16 -- reversed weights: w2 to a, w1 to b, w0 to c.                      #
# ============================================================================= #
def _tier16(idx, fn, mod, weights, add, mul, bounded):
    w0, w1, w2 = weights

    def ref(a, b, c):
        vals = [bounded(a, 0), bounded(b, 1), bounded(c, 2)]
        # Reversed: w2 to a, w1 to b, w0 to c
        return w2 * vals[0] + w1 * vals[1] + w0 * vals[2]

    cases = [(1, 2, 3), (10, 20, 30), (0, 0, 0), (5, 5, 5), (-7, 11, -2)]
    exps = [ref(*c) for c in cases]

    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int a, int b, int c) {\n" % fn +
        "    int raw[%d] = { a, b, c };\n" % _N_TERMS +
        "    int vals[%d];\n" % _N_TERMS +
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        int base = fmod_%d(raw[i], %d);\n" % (idx, mod) +
        "        vals[i] = (base + (int)i * 2 + %d) %% %d;\n" % (add, mod) +
        "    }\n"
        "    /* Reversed weights: w2 to v0, w1 to v1, w0 to v2. */\n"
        "    int weights_rev[] = { %d, %d, %d };\n" % (w2, w1, w0) +
        "    int total = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        total += weights_rev[i] * vals[i];\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d applies reversed weights (%d to v0, %d to v1, %d to v2). Total < 3*%d*%d < 5500. "
        "No overflow."
        % (idx, w2, w1, w0, _WEIGHT_CAP, mod)
    )
    instruction = (
        "Implement int %s(int a, int b, int c): reduce each arg into [0, %d), return weighted sum "
        "with reversed weights: %d*v0 + %d*v1 + %d*v2."
        % (fn, mod, w2, w1, w0)
    )
    return _pack(idx, fn, code, reasoning, instruction, cases, exps)


# ============================================================================= #
# tier 17 -- two-phase fold: double modular map.                                 #
# ============================================================================= #
def _tier17(idx, fn, mod, weights, add, mul, bounded):
    w0, w1, w2 = weights
    mod2 = 100003  # second modular fold

    def ref(a, b, c):
        vals = [bounded(a, 0), bounded(b, 1), bounded(c, 2)]
        ws = [w0, w1, w2]
        total = sum(ws[i] * vals[i] for i in range(_N_TERMS))
        # Second phase: fold through another modular map
        folded = 0
        for i in range(_N_TERMS):
            folded = (folded + vals[i] * (i + 1)) % mod2
        return (total + folded) % mod2

    cases = [(1, 2, 3), (10, 20, 30), (0, 0, 0), (5, 5, 5), (-7, 11, -2)]
    exps = [ref(*c) for c in cases]

    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int a, int b, int c) {\n" % fn +
        "    int raw[%d] = { a, b, c };\n" % _N_TERMS +
        "    int weights[%d] = { %d, %d, %d };\n" % (_N_TERMS, w0, w1, w2) +
        "    int vals[%d];\n" % _N_TERMS +
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        int base = fmod_%d(raw[i], %d);\n" % (idx, mod) +
        "        vals[i] = (base + (int)i * 2 + %d) %% %d;\n" % (add, mod) +
        "    }\n"
        "    /* Phase 1: weighted sum. */\n"
        "    int total = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        total += weights[i] * vals[i];\n"
        "    }\n"
        "    /* Phase 2: fold through a second modular map. */\n"
        "    long folded = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        folded = (folded + vals[i] * ((int)i + 1)) % 100003L;\n"
        "    }\n"
        "    return (int)((total + folded) % 100003L);\n"
        "}\n"
    )
    reasoning = (
        "f_%d does a two-phase fold: phase 1 computes weighted sum (weights %d, %d, %d), phase 2 "
        "folds vals through mod 100003, adds both and reduces mod 100003. Uses long for safety. No overflow."
        % (idx, w0, w1, w2)
    )
    instruction = (
        "Implement int %s(int a, int b, int c): reduce each arg into [0, %d), compute weighted sum "
        "(weights %d, %d, %d), fold vals mod 100003, return (sum+fold) mod 100003."
        % (fn, mod, w0, w1, w2)
    )
    return _pack(idx, fn, code, reasoning, instruction, cases, exps)


# ============================================================================= #
# tier 18 -- modular midpoint pivot: above pivot gets weight*w0.                #
# ============================================================================= #
def _tier18(idx, fn, mod, weights, add, mul, bounded):
    w0, w1, w2 = weights

    def ref(a, b, c):
        vals = [bounded(a, 0), bounded(b, 1), bounded(c, 2)]
        ws = [w0, w1, w2]
        # Pivot: value at median index (index 1 of 3)
        sorted_vals = sorted(vals)
        pivot = sorted_vals[1]
        total = 0
        for i in range(_N_TERMS):
            w = ws[i] * (2 if vals[i] > pivot else 1)
            total += w * vals[i]
        return total

    cases = [(1, 2, 3), (10, 20, 30), (0, 0, 0), (5, 5, 5), (-7, 11, -2)]
    exps = [ref(*c) for c in cases]

    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int a, int b, int c) {\n" % fn +
        "    int raw[%d] = { a, b, c };\n" % _N_TERMS +
        "    int weights[%d] = { %d, %d, %d };\n" % (_N_TERMS, w0, w1, w2) +
        "    int vals[%d];\n" % _N_TERMS +
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        int base = fmod_%d(raw[i], %d);\n" % (idx, mod) +
        "        vals[i] = (base + (int)i * 2 + %d) %% %d;\n" % (add, mod) +
        "    }\n"
        "    /* Modular midpoint pivot: sort to find median, double terms above. */\n"
        "    int sorted[3] = { vals[0], vals[1], vals[2] };\n"
        "    if (sorted[0] > sorted[1]) { int t = sorted[0]; sorted[0] = sorted[1]; sorted[1] = t; }\n"
        "    if (sorted[1] > sorted[2]) { int t = sorted[1]; sorted[1] = sorted[2]; sorted[2] = t; }\n"
        "    if (sorted[0] > sorted[1]) { int t = sorted[0]; sorted[0] = sorted[1]; sorted[1] = t; }\n"
        "    int pivot = sorted[1];\n"
        "    int total = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        int w = weights[i] * (vals[i] > pivot ? 2 : 1);\n"
        "        total += w * vals[i];\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d finds the median pivot via a 3-element sort, doubles weight of terms above pivot. "
        "Max total < 2*3*%d*%d < 11000. No overflow."
        % (idx, _WEIGHT_CAP, mod)
    )
    instruction = (
        "Implement int %s(int a, int b, int c): reduce each arg into [0, %d), find the median "
        "pivot, double weight of terms above pivot, return weighted sum (weights %d, %d, %d)."
        % (fn, mod, w0, w1, w2)
    )
    return _pack(idx, fn, code, reasoning, instruction, cases, exps)


# ============================================================================= #
# tier 19 -- pairwise-sum weighted: weight each pairwise sum.                   #
# ============================================================================= #
def _tier19(idx, fn, mod, weights, add, mul, bounded):
    w0, w1, w2 = weights

    def ref(a, b, c):
        vals = [bounded(a, 0), bounded(b, 1), bounded(c, 2)]
        return w0 * (vals[0] + vals[1]) + w1 * (vals[0] + vals[2]) + w2 * (vals[1] + vals[2])

    cases = [(1, 2, 3), (10, 20, 30), (0, 0, 0), (5, 5, 5), (-7, 11, -2)]
    exps = [ref(*c) for c in cases]

    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int a, int b, int c) {\n" % fn +
        "    int raw[%d] = { a, b, c };\n" % _N_TERMS +
        "    int weights[%d] = { %d, %d, %d };\n" % (_N_TERMS, w0, w1, w2) +
        "    int vals[%d];\n" % _N_TERMS +
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        int base = fmod_%d(raw[i], %d);\n" % (idx, mod) +
        "        vals[i] = (base + (int)i * 2 + %d) %% %d;\n" % (add, mod) +
        "    }\n"
        "    /* Pairwise-sum weighted: each pair-sum gets a weight. */\n"
        "    int p01 = vals[0] + vals[1];\n"
        "    int p02 = vals[0] + vals[2];\n"
        "    int p12 = vals[1] + vals[2];\n"
        "    return weights[0] * p01 + weights[1] * p02 + weights[2] * p12;\n"
        "}\n"
    )
    reasoning = (
        "f_%d computes all pairwise sums (v0+v1, v0+v2, v1+v2), weights each (weights %d, %d, %d). "
        "Each pair < 2*%d, total < 3*%d*2*%d < 12000. No overflow."
        % (idx, w0, w1, w2, mod, _WEIGHT_CAP, mod)
    )
    instruction = (
        "Implement int %s(int a, int b, int c): reduce each arg into [0, %d), return %d*(v0+v1) + "
        "%d*(v0+v2) + %d*(v1+v2)." % (fn, mod, w0, w1, w2)
    )
    return _pack(idx, fn, code, reasoning, instruction, cases, exps)


# ============================================================================= #
# tier 20 -- running min prefix: each term weighted by running min.             #
# ============================================================================= #
def _tier20(idx, fn, mod, weights, add, mul, bounded):
    def ref(a, b, c):
        vals = [bounded(a, 0), bounded(b, 1), bounded(c, 2)]
        running_min = vals[0]
        total = running_min * vals[0]
        for i in range(1, _N_TERMS):
            if vals[i] < running_min:
                running_min = vals[i]
            total += running_min * vals[i]
        return total

    cases = [(1, 2, 3), (10, 20, 30), (0, 0, 0), (5, 5, 5), (-7, 11, -2)]
    exps = [ref(*c) for c in cases]

    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int a, int b, int c) {\n" % fn +
        "    int raw[%d] = { a, b, c };\n" % _N_TERMS +
        "    int vals[%d];\n" % _N_TERMS +
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        int base = fmod_%d(raw[i], %d);\n" % (idx, mod) +
        "        vals[i] = (base + (int)i * 2 + %d) %% %d;\n" % (add, mod) +
        "    }\n"
        "    /* Running min prefix: each term weighted by running min. */\n"
        "    int rmin = vals[0];\n"
        "    int total = rmin * vals[0];\n"
        "    for (size_t i = 1; i < %d; ++i) {\n" % _N_TERMS +
        "        if (vals[i] < rmin) rmin = vals[i];\n"
        "        total += rmin * vals[i];\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d computes running min of bounded values, each term weighted by the running min. Max "
        "term < %d*%d, total < 3*%d*%d < 5500. No overflow."
        % (idx, mod, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int a, int b, int c): reduce each arg into [0, %d), return the sum of "
        "running_min[i] * vals[i] where running_min tracks the minimum seen so far."
        % (fn, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, cases, exps)


# ============================================================================= #
# tier 21 -- complementary weights: weight[i] = W_TOTAL - base_weight[i].       #
# ============================================================================= #
def _tier21(idx, fn, mod, weights, add, mul, bounded):
    w0, w1, w2 = weights
    w_total = w0 + w1 + w2

    def ref(a, b, c):
        vals = [bounded(a, 0), bounded(b, 1), bounded(c, 2)]
        cw = [w_total - w0, w_total - w1, w_total - w2]
        return sum(cw[i] * vals[i] for i in range(_N_TERMS))

    cases = [(1, 2, 3), (10, 20, 30), (0, 0, 0), (5, 5, 5), (-7, 11, -2)]
    exps = [ref(*c) for c in cases]

    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int a, int b, int c) {\n" % fn +
        "    int raw[%d] = { a, b, c };\n" % _N_TERMS +
        "    int weights[%d] = { %d, %d, %d };\n" % (_N_TERMS, w0, w1, w2) +
        "    int vals[%d];\n" % _N_TERMS +
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        int base = fmod_%d(raw[i], %d);\n" % (idx, mod) +
        "        vals[i] = (base + (int)i * 2 + %d) %% %d;\n" % (add, mod) +
        "    }\n"
        "    /* Complementary weights: CW_i = W_TOTAL - weight[i]. */\n"
        "    int W_TOTAL = %d;\n" % w_total +
        "    int cw[] = { W_TOTAL - weights[0], W_TOTAL - weights[1], W_TOTAL - weights[2] };\n"
        "    int total = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        total += cw[i] * vals[i];\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d uses complementary weights (W_TOTAL - w_i) where W_TOTAL = %d + %d + %d = %d. Each "
        "complementary weight < %d, total < 3*%d*%d < 25000. No overflow."
        % (idx, w0, w1, w2, w_total, w_total, w_total, mod)
    )
    instruction = (
        "Implement int %s(int a, int b, int c): reduce each arg into [0, %d), use complementary "
        "weights (W_TOTAL - w_i), return weighted sum." % (fn, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, cases, exps)


# ============================================================================= #
# tier 22 -- XOR fold: weighted sum XOR'd with term product.                    #
# ============================================================================= #
def _tier22(idx, fn, mod, weights, add, mul, bounded):
    w0, w1, w2 = weights

    def ref(a, b, c):
        vals = [bounded(a, 0), bounded(b, 1), bounded(c, 2)]
        ws = [w0, w1, w2]
        wsum = sum(ws[i] * vals[i] for i in range(_N_TERMS))
        prod = 1
        for v in vals:
            prod = prod * v
        return (wsum ^ prod) % mod

    cases = [(1, 2, 3), (10, 20, 30), (0, 0, 0), (5, 5, 5), (-7, 11, -2)]
    exps = [ref(*c) for c in cases]

    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int a, int b, int c) {\n" % fn +
        "    int raw[%d] = { a, b, c };\n" % _N_TERMS +
        "    int weights[%d] = { %d, %d, %d };\n" % (_N_TERMS, w0, w1, w2) +
        "    int vals[%d];\n" % _N_TERMS +
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        int base = fmod_%d(raw[i], %d);\n" % (idx, mod) +
        "        vals[i] = (base + (int)i * 2 + %d) %% %d;\n" % (add, mod) +
        "    }\n"
        "    /* XOR fold: weighted sum XOR'd with term product, mod reduced. */\n"
        "    int wsum = weights[0]*vals[0] + weights[1]*vals[1] + weights[2]*vals[2];\n"
        "    int prod = vals[0] * vals[1] * vals[2];\n"
        "    return (wsum ^ prod) %% %d;\n" % mod +
        "}\n"
    )
    reasoning = (
        "f_%d computes weighted sum XOR'd with term product, then mod %d. XOR keeps result in [0, "
        "max_bit), final mod ensures < %d. No overflow in intermediate: wsum < %d*%d < 5500, prod < %d^3 < 260000."
        % (idx, mod, mod, _WEIGHT_CAP, mod, mod)
    )
    instruction = (
        "Implement int %s(int a, int b, int c): reduce each arg into [0, %d), return (weighted_sum "
        "^ term_product) mod %d." % (fn, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, cases, exps)


# ============================================================================= #
# tier 23 -- bound→transform→weight pipeline: 3-stage.                          #
# ============================================================================= #
def _tier23(idx, fn, mod, weights, add, mul, bounded):
    w0, w1, w2 = weights

    def ref(a, b, c):
        vals = [bounded(a, 0), bounded(b, 1), bounded(c, 2)]
        # Transform: (x * mul + add) % mod
        transformed = [((x * mul + add) % mod) for x in vals]
        return sum(ws * t for ws, t in zip([w0, w1, w2], transformed))

    cases = [(1, 2, 3), (10, 20, 30), (0, 0, 0), (5, 5, 5), (-7, 11, -2)]
    exps = [ref(*c) for c in cases]

    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int a, int b, int c) {\n" % fn +
        "    int raw[%d] = { a, b, c };\n" % _N_TERMS +
        "    int weights[%d] = { %d, %d, %d };\n" % (_N_TERMS, w0, w1, w2) +
        "    int vals[%d];\n" % _N_TERMS +
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        int base = fmod_%d(raw[i], %d);\n" % (idx, mod) +
        "        vals[i] = (base + (int)i * 2 + %d) %% %d;\n" % (add, mod) +
        "    }\n"
        "    /* Pipeline: bound -> transform (x*%d+%d)%%%d -> weight. */\n" % (mul, add, mod) +
        "    int transformed[%d];\n" % _N_TERMS +
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        transformed[i] = (vals[i] * %d + %d) %% %d;\n" % (mul, add, mod) +
        "    }\n"
        "    int total = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        total += weights[i] * transformed[i];\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d runs a 3-stage pipeline: bound to [0, %d), transform via (x*%d+%d)%%%d, then "
        "weighted sum (weights %d, %d, %d). Transformed values < %d, total < 3*%d*%d < 5500. "
        "No overflow."
        % (idx, mod, mul, add, mod, w0, w1, w2, mod, _WEIGHT_CAP, mod)
    )
    instruction = (
        "Implement int %s(int a, int b, int c): reduce each arg into [0, %d), transform via "
        "(x*%d+%d)%%%d, return weighted sum (weights %d, %d, %d)."
        % (fn, mod, mul, add, mod, w0, w1, w2)
    )
    return _pack(idx, fn, code, reasoning, instruction, cases, exps)


# ============================================================================= #
# tier 24 -- block-accumulate: sum each block, then modular-sum block sums.     #
# ============================================================================= #
def _tier24(idx, fn, mod, weights, add, mul, bounded):
    w0, w1, w2 = weights

    def ref(a, b, c):
        vals = [bounded(a, 0), bounded(b, 1), bounded(c, 2)]
        ws = [w0, w1, w2]
        # 3 blocks of 1: each block sum is just the term itself
        block_sums = []
        for i in range(0, _N_TERMS, 1):
            block_sums.append(ws[i] * vals[i])
        # Modular sum of block sums
        total = 0
        for bs in block_sums:
            total = (total + bs) % (mod * 100)
        return total

    cases = [(1, 2, 3), (10, 20, 30), (0, 0, 0), (5, 5, 5), (-7, 11, -2)]
    exps = [ref(*c) for c in cases]

    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int a, int b, int c) {\n" % fn +
        "    int raw[%d] = { a, b, c };\n" % _N_TERMS +
        "    int weights[%d] = { %d, %d, %d };\n" % (_N_TERMS, w0, w1, w2) +
        "    int vals[%d];\n" % _N_TERMS +
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        int base = fmod_%d(raw[i], %d);\n" % (idx, mod) +
        "        vals[i] = (base + (int)i * 2 + %d) %% %d;\n" % (add, mod) +
        "    }\n"
        "    /* Block-accumulate: each term in its own block, modular-sum block sums. */\n"
        "    int block_mod = %d * 100;\n" % mod +
        "    int total = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        int block_sum = weights[i] * vals[i];\n"
        "        total = (total + block_sum) % block_mod;\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d accumulates each weighted term into its own block, then modular-sums the block sums "
        "(mod %d*100). Each block_sum < %d*%d < 2000, total < 3*2000 = 6000 < %d*100. No overflow."
        % (idx, mod, _WEIGHT_CAP, mod, mod * 100)
    )
    instruction = (
        "Implement int %s(int a, int b, int c): reduce each arg into [0, %d), return the modular "
        "sum of weighted block sums (mod %d*100, weights %d, %d, %d)."
        % (fn, mod, mod, w0, w1, w2)
    )
    return _pack(idx, fn, code, reasoning, instruction, cases, exps)


# --- shared quadruplet assembly --------------------------------------------- #

def _pack(idx, fn, code, reasoning, instruction, cases, exps):
    asserts = "\n".join(
        "    assert(%s(%s) == %d);" % (fn, ", ".join(str(x) for x in c), e)
        for c, e in zip(cases, exps)
    )
    testbench = (
        "#include <assert.h>\n"
        "int %s(int a, int b, int c);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": "weighted integer summation of 3 arguments",
    }


# --- shared parameters for external callers ----------------------------------- #

def _params_for_idx(idx):
    """Return mod, w0, w1, w2, add, mul for a given idx."""
    mod = 40 + (idx % (_MOD_CAP - 40))
    w0 = 1 + (idx % _WEIGHT_CAP)
    w1 = 1 + ((idx + 3) % _WEIGHT_CAP)
    w2 = 1 + ((idx + 6) % _WEIGHT_CAP)
    add = idx % 11
    mul = 1 + (idx % 5)
    return mod, w0, w1, w2, add, mul


def _bounded_py(x, i, mod, add):
    """Bounded term value: floored modulo."""
    base = ((x % mod) + mod) % mod
    return (base + i * 2 + add) % mod


# --- oracle for a given complexity ------------------------------------------- #

def _oracle_sum_n_v2(a, b, c, complexity, mod, w0, w1, w2, add, mul):
    """Tier-specific oracle mirroring family_sum_n_v2's per-tier ref(a, b, c)."""
    vals = [_bounded_py(a, 0, mod, add),
            _bounded_py(b, 1, mod, add),
            _bounded_py(c, 2, mod, add)]
    ws = [w0, w1, w2]
    if complexity == 0:
        return sum(ws[i] * vals[i] for i in range(_N_TERMS))
    if complexity == 1:
        return sum(ws[i] * vals[i] for i in range(_N_TERMS) if vals[i] % 3 != 0)
    if complexity == 2:
        weighted = sum(ws[i] * vals[i] for i in range(_N_TERMS))
        even_count = sum(1 for v in vals if v % 2 == 0)
        c_bounded = _bounded_py(c, 2, mod, add)
        return weighted + even_count * c_bounded
    if complexity == 3:
        s = sum(vals)
        cnt = len(vals)
        thresh = s // cnt if cnt else 0
        return sum(ws[i] * vals[i] for i in range(_N_TERMS) if vals[i] <= thresh)
    if complexity == 4:
        prefix = 0
        total = 0
        for i in range(_N_TERMS):
            w = (prefix + 1) % mod
            total += w * vals[i]
            prefix += (([a, b, c][i] % mod) + mod) % mod
        return total
    if complexity == 5:
        mean = sum(vals) // len(vals)
        return sum(ws[i] * vals[i] for i in range(_N_TERMS) if vals[i] <= mean)
    if complexity == 6:
        signs = [1, -1, 1]
        total = sum(signs[i] * ws[i] * vals[i] for i in range(_N_TERMS))
        return abs(total)
    if complexity == 7:
        ew = [1, 3, 9]
        return sum(ew[i] * vals[i] for i in range(_N_TERMS))
    if complexity == 8:
        def digit_sum(x):
            return sum(int(d) for d in str(abs(x)))
        return sum(ws[i] * digit_sum(vals[i]) for i in range(_N_TERMS))
    if complexity == 9:
        threshold = mod // 2
        total = 0
        for i in range(_N_TERMS):
            w = ws[i] * (2 if vals[i] > threshold else 1)
            total += w * vals[i]
        return total
    if complexity == 10:
        bucket_weights = [1, 3, 5, 7]
        count = [0, 0, 0, 0]
        for v in vals:
            if v < 16: count[0] += 1
            elif v < 32: count[1] += 1
            elif v < 48: count[2] += 1
            else: count[3] += 1
        return sum(bucket_weights[i] * count[i] for i in range(4))
    if complexity == 11:
        cum_weight = 0
        total = 0
        for i in range(_N_TERMS):
            cum_weight = (cum_weight + 1) % mod
            total += cum_weight * vals[i]
        return total
    if complexity == 12:
        pairs = [(0, 1), (0, 2), (1, 2)]
        pw = [w0, w1, w2]
        return sum(pw[k] * (vals[i] + vals[j]) for k, (i, j) in enumerate(pairs))
    if complexity == 13:
        lo = mod // 4
        hi = 3 * mod // 4
        clamped = [max(lo, min(hi, v)) for v in vals]
        return sum(ws[i] * clamped[i] for i in range(_N_TERMS))
    if complexity == 14:
        A = sum(ws[i] * vals[i] for i in range(_N_TERMS) if i % 2 == 0)
        B = sum(ws[i] * vals[i] for i in range(_N_TERMS) if i % 2 == 1)
        return (A + 2 * B) % (mod * 100)
    if complexity == 15:
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / len(vals)
        std = var ** 0.5
        threshold = 2 * std + 1
        total = 0
        for i in range(_N_TERMS):
            if abs(vals[i] - mean) < threshold:
                total += ws[i] * vals[i]
        return total
    if complexity == 16:
        # Reversed: w2 to v0, w1 to v1, w0 to v2
        return w2 * vals[0] + w1 * vals[1] + w0 * vals[2]
    if complexity == 17:
        total = sum(ws[i] * vals[i] for i in range(_N_TERMS))
        folded = 0
        mod2 = 100003
        for i in range(_N_TERMS):
            folded = (folded + vals[i] * (i + 1)) % mod2
        return (total + folded) % mod2
    if complexity == 18:
        sorted_vals = sorted(vals)
        pivot = sorted_vals[1]
        total = 0
        for i in range(_N_TERMS):
            w = ws[i] * (2 if vals[i] > pivot else 1)
            total += w * vals[i]
        return total
    if complexity == 19:
        return ws[0] * (vals[0] + vals[1]) + ws[1] * (vals[0] + vals[2]) + ws[2] * (vals[1] + vals[2])
    if complexity == 20:
        running_min = vals[0]
        total = vals[0]  # first: min is itself... actually first term weighted by running min
        total = running_min * vals[0]
        for i in range(1, _N_TERMS):
            if vals[i] < running_min:
                running_min = vals[i]
            total += running_min * vals[i]
        return total
    if complexity == 21:
        w_total = w0 + w1 + w2
        cw = [w_total - w0, w_total - w1, w_total - w2]
        return sum(cw[i] * vals[i] for i in range(_N_TERMS))
    if complexity == 22:
        wsum = sum(ws[i] * vals[i] for i in range(_N_TERMS))
        prod = 1
        for v in vals:
            prod = prod * v
        return (wsum ^ prod) % mod
    if complexity == 23:
        transformed = [((x * mul + add) % mod) for x in vals]
        return sum(ws[i] * transformed[i] for i in range(_N_TERMS))
    # complexity == 24
    block_mod = mod * 100
    total = 0
    for i in range(_N_TERMS):
        block_sum = ws[i] * vals[i]
        total = (total + block_sum) % block_mod
    return total


# --- external test generation ------------------------------------------------ #

def gen_sum_n_v2_tests(idx, complexity=0):
    """Spec-derived testpoints for family_sum_n_v2's int f_idx(int a, int b, int c)."""
    from sample_test_entry import TestEntry
    mod, w0, w1, w2, add, mul = _params_for_idx(idx)

    tuple_specs = [
        ([0, 0, 0],                  "boundary:all_zero"),
        ([mod - 1, 0, 0],            "boundary:a=mod-1_pre_wraparound_arg0"),
        ([0, mod - 1, 0],            "boundary:b=mod-1_pre_wraparound_arg1"),
        ([0, 0, mod - 1],            "boundary:c=mod-1_pre_wraparound_arg2"),
        ([mod // 2, mod // 2, mod // 2], "interior:all_midpoint"),
        ([-1, -1, -1],               "boundary:all_negative_floored_modulo_probe"),
    ]
    return [
        TestEntry(
            input=args,
            expected=_oracle_sum_n_v2(args[0], args[1], args[2], complexity,
                                       mod, w0, w1, w2, add, mul),
            discriminates_because=why,
        )
        for args, why in tuple_specs
    ]


def _params_for_idx(idx):
    mod = 40 + (idx % (_MOD_CAP - 40))
    w0 = 1 + (idx % _WEIGHT_CAP)
    w1 = 1 + ((idx + 3) % _WEIGHT_CAP)
    w2 = 1 + ((idx + 6) % _WEIGHT_CAP)
    add = idx % 11
    mul = 1 + (idx % 5)
    return mod, w0, w1, w2, add, mul


family_sum_n_v2.gen_tests = gen_sum_n_v2_tests


def gen_sum_n_v2_negatives(idx, complexity=0, telemetry=None, require_admit_c_quad=False):
    """Spec-derived NEGATIVE TestEntries for family_sum_n_v2 via shared mutation library."""
    from mutation_library import FamilyContext, gen_via_mutation_lib
    mod, w0, w1, w2, add, mul = _params_for_idx(idx)
    sample_inputs = (
        [0, 0, 0],
        [mod - 1, 0, 0],
        [0, mod - 1, 0],
        [0, 0, mod - 1],
        [mod // 2, mod // 2, mod // 2],
        [-1, -1, -1],
    )
    positive_quad = family_sum_n_v2(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int a, int b, int c)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda args: _oracle_sum_n_v2(args[0], args[1], args[2],
                                                  complexity, mod, w0, w1, w2, add, mul),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one", "wrong_arithmetic_op"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_sum_n_v2.gen_negatives = gen_sum_n_v2_negatives
