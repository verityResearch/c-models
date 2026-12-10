"""Topic family: integer comparison and sign classification, complexity-tiered.

Four structurally DISTINCT skeletons (not merely different constants), selected
by ``complexity`` (0..3, clamped internally). Every tier is on-topic: it derives
a small set of signed integers from the seed and classifies/compares their signs.

  tier 0 -- baseline: build a small stack array of signed values derived from the
            seed, then in a second pass classify each value's sign (-1/0/1) and
            return a weighted fold of the sign tally (sum-of-signs, #positive,
            #negative). Multi-step (build then classify), single scalar return.

  tier 1 -- + a filter PRE-PASS: first compact out the zero-valued elements into a
            second buffer (a distinct stage + helper), THEN classify the survivors,
            and fold in the dropped-count. Adds a filter/transform stage absent at
            tier 0.

  tier 2 -- struct-array + a SECOND computed quantity: parse into a
            `struct Item {int value; int sign;}` array, and fold TWO quantities --
            the signed tally AND the sign of the maximum-magnitude element (an
            argmax comparison) -- into the result. A record type + an extra
            order-statistic comparison.

  tier 3 -- singly-linked node list + two traversals + recursion: push the signed
            values onto a malloc'd `struct Node` list, traverse once to find the
            integer mean (a comparison threshold), then a RECURSIVE traversal
            classifies each node's sign RELATIVE to that threshold and folds the
            tally. A pointer-linked structure, a node builder, a recursive
            accumulator, and an explicit free walk.

Every tier is self-complete warning-clean ISO C11 (bare <angle-bracket> includes,
own helpers), entry fn f_{idx}(int seed) returning a scalar int, discriminating
(>=4 asserts, >=2 distinct expected values from a Python oracle that EXACTLY
mirrors the C bit-for-bit -- floored modulo on both sides), F6-overflow-safe (the
seed is folded into [0, mod) with a small mod < ~120 BEFORE any arithmetic; every
derived value is in (-mod, mod), every tally is bounded by a small fixed element
count, and the only multiplies are by compile-time constants <= 100), and frees
every malloc on every path.
"""


def family_sign_or_abs(idx, complexity=0):
    """Return a verified strict-C quadruplet for the sign-classification family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the per-tier
        constants so every emitted body is globally unique.
      complexity: 0..3 (clamped); selects one of four structurally-distinct code
        skeletons, progressively more complex.

    Returns:
      dict with keys instruction, reasoning, code, testbench, topic.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    # Family constants -- vary structure/constants by idx so bodies are unique.
    n = 5 + (idx % 4)          # 5..8 elements
    mul = 1 + (idx % 7)        # 1..7   (compile-time constant multiplier)
    add = idx % 11             # 0..10
    mod = 40 + (idx % 30)      # 40..69 (< 120: every derived value in (-mod, mod))
    # Center the pivot near mod/2 so derived values straddle zero (a genuine mix of
    # positive/negative/zero), which makes the sign tally vary by seed -> the
    # testbench discriminates. pivot stays in [0, mod) so values remain in (-mod, mod).
    pivot = mod // 2 + (idx % 7)   # ~mod/2, in [0, mod)

    def fold_val(seed, i):
        """One derived signed value in (-mod, mod). Floored modulo on BOTH sides
        so the Python oracle matches C's truncated `%` for any seed sign."""
        s = ((seed % mod) + mod) % mod          # seed folded into [0, mod)
        raw = (s + i * mul + add) % mod          # in [0, mod)
        return raw - pivot                       # in (-mod, mod)

    def sign(v):
        if v > 0:
            return 1
        if v < 0:
            return -1
        return 0

    seeds = [3, 17, 42, 8, 100]

    if complexity == 0:
        return _level0(idx, fn, n, mul, add, mod, pivot, fold_val, sign, seeds)
    if complexity == 1:
        return _level1(idx, fn, n, mul, add, mod, pivot, fold_val, sign, seeds)
    if complexity == 2:
        return _level2(idx, fn, n, mul, add, mod, pivot, fold_val, sign, seeds)
    return _level3(idx, fn, n, mul, add, mod, pivot, fold_val, sign, seeds)


# --------------------------------------------------------------------------- #
# Shared C snippet: fold the seed into [0, mod) and derive value i in          #
# (-mod, mod). Mirrors fold_val exactly (floored modulo).                      #
# --------------------------------------------------------------------------- #
def _emit_value(mod, mul, add, pivot):
    return (
        "        int folded = (((seed %% %d) + %d) %% %d);\n" % (mod, mod, mod) +
        "        int value = ((folded + (int)i * %d + %d) %% %d) - %d;\n" % (mul, add, mod, pivot)
    )


def _emit_sign_helper(idx):
    """A reusable sign() helper, suffixed with idx so samples co-compile."""
    return (
        "/* Classify the sign of v as -1, 0, or +1 (ISO C11 6.5.8 comparisons). */\n"
        "static int sign_%d(int v) {\n" % idx +
        "    if (v > 0) {\n"
        "        return 1;\n"
        "    }\n"
        "    if (v < 0) {\n"
        "        return -1;\n"
        "    }\n"
        "    return 0;\n"
        "}\n\n"
    )


# --------------------------------------------------------------------------- #
# Level 0 -- build signed array, then classify in a second pass.              #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mul, add, mod, pivot, fold_val, sign, seeds):
    def ref(seed):
        vals = [fold_val(seed, i) for i in range(n)]
        sign_sum = 0
        pos = 0
        neg = 0
        for v in vals:
            s = sign(v)
            sign_sum += s
            if s > 0:
                pos += 1
            elif s < 0:
                neg += 1
        return sign_sum * 100 + (pos - neg)

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n"
        + _emit_sign_helper(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int vals[%d];\n" % n +
        "    /* Pass 1: derive each signed value, bounded in (-%d, %d). */\n" % (mod, mod) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_value(mod, mul, add, pivot) +
        "        vals[i] = value;\n"
        "    }\n"
        "    /* Pass 2: classify each value's sign and tally. */\n"
        "    int sign_sum = 0;\n"
        "    int pos = 0;\n"
        "    int neg = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int s = sign_%d(vals[i]);\n" % idx +
        "        sign_sum += s;\n"
        "        if (s > 0) {\n"
        "            ++pos;\n"
        "        } else if (s < 0) {\n"
        "            ++neg;\n"
        "        }\n"
        "    }\n"
        "    return sign_sum * 100 + (pos - neg);\n"
        "}\n"
    )
    reasoning = (
        "f_%d derives %d signed values from the seed: the seed is first folded into [0, %d) by a "
        "floored modular map, so per SEI CERT INT30-C/INT32-C every subsequent value is bounded in "
        "(-%d, %d) and cannot overflow. Pass 1 builds the values; pass 2 classifies each value's sign "
        "in {-1, 0, +1} using ISO C11 6.5.8 relational operators and tallies the signed sum, the "
        "positive count, and the negative count. The returned fold sign_sum*100 + (pos-neg) is bounded "
        "by |sign_sum| <= %d and |pos-neg| <= %d, so multiplying by the compile-time constant 100 and "
        "adding stays far inside int range (no UB possible). Distinct seeds yield distinct sign tallies, "
        "so the testbench discriminates against any constant-return stub." % (idx, n, mod, mod, mod, n, n)
    )
    instruction = (
        "Implement int %s(int seed): derive %d signed values (fold the seed into [0, %d), then "
        "value i = ((folded + i*%d + %d) %% %d) - %d), classify each value's sign as -1, 0, or +1, "
        "and return (sum of signs)*100 + (count_positive - count_negative)." %
        (fn, n, mod, mul, add, mod, pivot)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- tier 0 + a filter PRE-PASS that compacts out the zero values.    #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mul, add, mod, pivot, fold_val, sign, seeds):
    def ref(seed):
        vals = [fold_val(seed, i) for i in range(n)]
        # Filter pre-pass: keep only non-zero values; remember how many dropped.
        kept = [v for v in vals if v != 0]
        dropped = len(vals) - len(kept)
        # Classify survivors.
        sign_sum = 0
        pos = 0
        neg = 0
        for v in kept:
            s = sign(v)
            sign_sum += s
            if s > 0:
                pos += 1
            else:
                neg += 1
        return sign_sum * 100 + (pos - neg) * 10 + dropped

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n"
        + _emit_sign_helper(idx) +
        "/* Filter pre-pass: copy only the non-zero values of src into out; return\n"
        "   the surviving count. A distinct compaction stage. */\n"
        "static size_t compact_nonzero_%d(const int *src, size_t n, int *out) {\n" % idx +
        "    size_t w = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (src[i] != 0) {\n"
        "            out[w] = src[i];\n"
        "            ++w;\n"
        "        }\n"
        "    }\n"
        "    return w;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int vals[%d];\n" % n +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_value(mod, mul, add, pivot) +
        "        vals[i] = value;\n"
        "    }\n"
        "    /* Stage 1 (filter): compact out the zero-valued elements. */\n"
        "    int kept[%d];\n" % n +
        "    size_t m = compact_nonzero_%d(vals, n, kept);\n" % idx +
        "    int dropped = (int)(n - m);\n"
        "    /* Stage 2 (classify): tally the signs of the survivors. */\n"
        "    int sign_sum = 0;\n"
        "    int pos = 0;\n"
        "    int neg = 0;\n"
        "    for (size_t i = 0; i < m; ++i) {\n"
        "        int s = sign_%d(kept[i]);\n" % idx +
        "        sign_sum += s;\n"
        "        if (s > 0) {\n"
        "            ++pos;\n"
        "        } else {\n"
        "            ++neg;\n"
        "        }\n"
        "    }\n"
        "    return sign_sum * 100 + (pos - neg) * 10 + dropped;\n"
        "}\n"
    )
    reasoning = (
        "f_%d derives %d signed values from the seed (folded into [0, %d) by a floored modular map so "
        "per SEI CERT INT30-C/INT32-C each value is bounded in (-%d, %d) and cannot overflow), then "
        "runs a two-stage pipeline. Stage 1 -- compact_nonzero -- is a filter pre-pass that copies only "
        "the non-zero values into a second buffer and records how many zeros were dropped. Stage 2 "
        "classifies the survivors' signs via ISO C11 6.5.8 relational operators and tallies them. The "
        "result sign_sum*100 + (pos-neg)*10 + dropped is bounded by small fixed element counts (|terms| "
        "<= %d) times compile-time constants <= 100, so it stays well inside int range. Distinct seeds "
        "yield distinct tallies, so the testbench discriminates against any constant-return stub." %
        (idx, n, mod, mod, mod, n)
    )
    instruction = (
        "Implement int %s(int seed): derive %d signed values (fold the seed into [0, %d), value i = "
        "((folded + i*%d + %d) %% %d) - %d), filter out the zero values into a second buffer, then "
        "classify the survivors' signs and return (sum of signs)*100 + (pos-neg)*10 + (zeros dropped)." %
        (fn, n, mod, mul, add, mod, pivot)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- struct-array record + a SECOND computed quantity (argmax sign).  #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mul, add, mod, pivot, fold_val, sign, seeds):
    def ref(seed):
        # Build a record array of {value, sign}.
        items = [(v, sign(v)) for v in (fold_val(seed, i) for i in range(n))]
        # Quantity A: the signed tally.
        sign_sum = sum(s for _, s in items)
        # Quantity B: the sign of the maximum-magnitude element. First-wins on a
        # strict-greater comparison (mirrors the C: scan keeping the first max).
        best_mag = -1
        best_sign = 0
        for v, s in items:
            mag = v if v >= 0 else -v        # |v| in [0, mod), no INT_MIN risk
            if mag > best_mag:
                best_mag = mag
                best_sign = s
        return sign_sum * 100 + best_sign

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n"
        + _emit_sign_helper(idx) +
        "struct Item_%d {\n" % idx +
        "    int value;\n"
        "    int sign;\n"
        "};\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Item_%d items[%d];\n" % (idx, n) +
        "    /* Build a record array of {value, classified sign}. */\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_value(mod, mul, add, pivot) +
        "        items[i].value = value;\n"
        "        items[i].sign = sign_%d(value);\n" % idx +
        "    }\n"
        "    /* Quantity A: the signed tally. */\n"
        "    int sign_sum = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        sign_sum += items[i].sign;\n"
        "    }\n"
        "    /* Quantity B: the sign of the maximum-magnitude element (an argmax\n"
        "       comparison; first-wins on ties via strict-greater). */\n"
        "    int best_mag = -1;\n"
        "    int best_sign = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int v = items[i].value;\n"
        "        int mag = (v >= 0) ? v : -v;\n"
        "        if (mag > best_mag) {\n"
        "            best_mag = mag;\n"
        "            best_sign = items[i].sign;\n"
        "        }\n"
        "    }\n"
        "    return sign_sum * 100 + best_sign;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a `struct Item` array of {value, sign} from %d seed-derived values (the seed is "
        "folded into [0, %d) by a floored modular map, so per SEI CERT INT30-C/INT32-C every value is "
        "bounded in (-%d, %d) and cannot overflow). It then folds TWO computed quantities: quantity A is "
        "the signed tally; quantity B is the sign of the maximum-magnitude element, found by an argmax "
        "comparison over |value| (ISO C11 6.5.8). Taking |value| via the conditional is safe because "
        "value is never INT_MIN -- it lies in (-%d, %d) -- so the negation cannot overflow (SEI CERT "
        "INT32-C). The result sign_sum*100 + best_sign is bounded (|sign_sum| <= %d, |best_sign| <= 1) "
        "times the compile-time constant 100, so it never overflows. Distinct seeds yield distinct "
        "(tally, argmax-sign) pairs, so the testbench discriminates against any constant-return stub." %
        (idx, n, mod, mod, mod, mod, mod, n)
    )
    instruction = (
        "Implement int %s(int seed): derive %d signed values (fold the seed into [0, %d), value i = "
        "((folded + i*%d + %d) %% %d) - %d) into a struct array of {value, sign}, then return "
        "(sum of signs)*100 + (sign of the element with the largest absolute value, first on ties)." %
        (fn, n, mod, mul, add, mod, pivot)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- linked-list + two traversals + recursive sign-vs-mean classify.  #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mul, add, mod, pivot, fold_val, sign, seeds):
    def ref(seed):
        vals = [fold_val(seed, i) for i in range(n)]
        # Push onto head (reverses order); mirrors the C push.
        lst = []
        for v in vals:
            lst.insert(0, v)
        # Traversal 1: integer mean (a comparison threshold).
        total = 0
        cnt = 0
        for v in lst:
            total += v
            cnt += 1
        thresh = _trunc_div(total, cnt) if cnt else 0
        # Traversal 2 (recursive in C): classify each value's sign RELATIVE to the
        # threshold and tally. sign(v - thresh): v and thresh both in (-mod, mod),
        # so v - thresh is in (-2*mod, 2*mod) -> no overflow.
        sign_sum = 0
        for v in lst:
            sign_sum += sign(v - thresh)
        return sign_sum * 100 + thresh

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        + _emit_sign_helper(idx) +
        "struct Node_%d {\n" % idx +
        "    int value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "/* Allocate a node holding value, linked before the old head; NULL on OOM. */\n"
        "static struct Node_%d *push_%d(struct Node_%d *head, int value) {\n" % (idx, idx, idx) +
        "    struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "    if (node == NULL) {\n"
        "        return NULL;\n"
        "    }\n"
        "    node->value = value;\n"
        "    node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "/* Traversal 1: integer mean of the list values (0 for an empty list). */\n"
        "static int list_mean_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    int sum = 0;\n"
        "    int count = 0;\n"
        "    for (const struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        sum += cur->value;\n"
        "        ++count;\n"
        "    }\n"
        "    if (count == 0) {\n"
        "        return 0;\n"
        "    }\n"
        "    return sum / count;\n"
        "}\n\n"
        "/* Traversal 2 (recursive): tally sign(value - thresh) over the list. */\n"
        "static int sign_tally_%d(const struct Node_%d *head, int thresh) {\n" % (idx, idx) +
        "    if (head == NULL) {\n"
        "        return 0;\n"
        "    }\n"
        "    int rest = sign_tally_%d(head->next, thresh);\n" % idx +
        "    return sign_%d(head->value - thresh) + rest;\n" % idx +
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_value(mod, mul, add, pivot) +
        "        struct Node_%d *next = push_%d(head, value);\n" % (idx, idx) +
        "        if (next == NULL) {\n"
        "            while (head != NULL) {\n"
        "                struct Node_%d *tmp = head->next;\n" % idx +
        "                free(head);\n"
        "                head = tmp;\n"
        "            }\n"
        "            return -1;\n"
        "        }\n"
        "        head = next;\n"
        "    }\n"
        "    /* Traversal 1: derive the integer-mean comparison threshold. */\n"
        "    int thresh = list_mean_%d(head);\n" % idx +
        "    /* Traversal 2: recursively tally each value's sign relative to it. */\n"
        "    int sign_sum = sign_tally_%d(head, thresh);\n" % idx +
        "    while (head != NULL) {\n"
        "        struct Node_%d *tmp = head->next;\n" % idx +
        "        free(head);\n"
        "        head = tmp;\n"
        "    }\n"
        "    return sign_sum * 100 + thresh;\n"
        "}\n"
    )
    reasoning = (
        "f_%d pushes %d seed-derived signed values onto a malloc'd singly-linked list (the seed is "
        "folded into [0, %d) by a floored modular map, so per SEI CERT INT30-C/INT32-C every node value "
        "is bounded in (-%d, %d)). Traversal 1 -- list_mean -- totals the values (the bounded sum of %d "
        "values each < %d cannot overflow) and derives the integer-mean comparison threshold, itself in "
        "(-%d, %d). A recursive Traversal 2 -- sign_tally -- classifies each value's sign relative to "
        "that threshold via ISO C11 6.5.8 comparisons; value - thresh lies in (-%d, %d) so the "
        "subtraction cannot overflow. Every node is freed before return, including on the OOM path "
        "(SEI CERT MEM31-C, no leak). The result sign_sum*100 + thresh is bounded (|sign_sum| <= %d, "
        "|thresh| < %d) times the compile-time constant 100, so it never overflows. Distinct seeds yield "
        "distinct (tally, threshold) pairs, so the testbench discriminates against any constant-return "
        "stub." % (idx, n, mod, mod, mod, n, mod, mod, mod, 2 * mod, 2 * mod, n, mod)
    )
    instruction = (
        "Implement int %s(int seed): push %d seed-derived signed values (fold the seed into [0, %d), "
        "value i = ((folded + i*%d + %d) %% %d) - %d) onto a linked list, compute the integer mean of "
        "the node values as a threshold, then return (sum over nodes of sign(value - threshold))*100 "
        "+ threshold." % (fn, n, mod, mul, add, mod, pivot)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


def _trunc_div(a, b):
    """C-style truncated integer division (toward zero), matching `/` in C."""
    q = abs(a) // abs(b)
    if (a < 0) != (b < 0):
        q = -q
    return q


def _pack(idx, fn, code, reasoning, instruction, seeds, exps):
    asserts = "\n".join(
        "    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps))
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
        "topic": "integer comparison and sign classification",
    }


# --------------------------------------------------------------------------- #
# Axis A multi-test adoption (gen-PR iter-1; same shape as family_clamp /     #
# family_affine / family_digit_sum / family_gcd).                             #
# --------------------------------------------------------------------------- #
def _params_for_idx(idx):
    n = 5 + (idx % 4)
    mul = 1 + (idx % 7)
    add = idx % 11
    mod = 40 + (idx % 30)
    pivot = mod // 2 + (idx % 7)
    return n, mul, add, mod, pivot


def _fold_val_py(seed, i, mul, add, mod, pivot):
    s = ((seed % mod) + mod) % mod
    raw = (s + i * mul + add) % mod
    return raw - pivot


def _sign_py(v):
    if v > 0:
        return 1
    if v < 0:
        return -1
    return 0


def _oracle_sign_or_abs(seed, complexity, n, mul, add, mod, pivot):
    """Tier-specific oracle mirroring family_sign_or_abs's per-tier ref().
    The four tiers produce different scalar reductions; mirror them exactly."""
    complexity = max(0, min(int(complexity), 3))
    vals = [_fold_val_py(seed, i, mul, add, mod, pivot) for i in range(n)]
    if complexity == 0:
        sign_sum = 0
        pos = 0
        neg = 0
        for v in vals:
            s = _sign_py(v)
            sign_sum += s
            if s > 0:
                pos += 1
            elif s < 0:
                neg += 1
        return sign_sum * 100 + (pos - neg)
    if complexity == 1:
        kept = [v for v in vals if v != 0]
        dropped = len(vals) - len(kept)
        sign_sum = 0
        pos = 0
        neg = 0
        for v in kept:
            s = _sign_py(v)
            sign_sum += s
            if s > 0:
                pos += 1
            else:
                neg += 1
        return sign_sum * 100 + (pos - neg) * 10 + dropped
    if complexity == 2:
        items = [(v, _sign_py(v)) for v in vals]
        sign_sum = sum(s for _, s in items)
        best_mag = -1
        best_sign = 0
        for v, s in items:
            mag = v if v >= 0 else -v
            if mag > best_mag:
                best_mag = mag
                best_sign = s
        return sign_sum * 100 + best_sign
    # complexity == 3 — push-front list, but sum / sign-tally are order-invariant
    total = sum(vals)
    cnt = len(vals)
    if cnt == 0:
        thresh = 0
    else:
        # C-style truncated integer division (matches family's _trunc_div).
        q = abs(total) // abs(cnt)
        if (total < 0) != (cnt < 0):
            q = -q
        thresh = q
    sign_sum = sum(_sign_py(v - thresh) for v in vals)
    return sign_sum * 100 + thresh


def gen_sign_or_abs_tests(idx, complexity=0):
    """Spec-derived testpoints for family_sign_or_abs's int f_idx(int seed).

    Pipeline: seed → folded value in (-mod, mod). Seeds picked to exercise
    sign-classification + pivot boundaries:
      seed=0       (modular minimum)
      seed=mod-1   (max pre-wraparound)
      seed=mod     (wraparound)
      seed=pivot   (raw[0] lands at 0 → zero-sign boundary)
      seed=-1      (floored-modulo invariance probe)
    """
    from sample_test_entry import TestEntry
    n, mul, add, mod, pivot = _params_for_idx(idx)

    seed_specs = [
        (0,         "boundary:seed=0_min_modular"),
        (mod - 1,   "boundary:seed=mod-1_pre_wraparound"),
        (mod,       "boundary:seed=mod_wraparound_equiv_to_0"),
        (pivot,     "boundary:seed=pivot_raw_at_0_zero_sign"),
        (-1,        "boundary:seed=-1_floored_modulo_probe"),
    ]
    return [
        TestEntry(
            input=seed,
            expected=_oracle_sign_or_abs(seed, complexity, n, mul, add, mod, pivot),
            discriminates_because=why,
        )
        for seed, why in seed_specs
    ]


family_sign_or_abs.gen_tests = gen_sign_or_abs_tests


def gen_sign_or_abs_negatives(idx, complexity=0, telemetry=None, require_admit_c_quad=False):
    """Spec-derived NEGATIVE TestEntries for family_sign_or_abs via shared mutation library.

    Phase 4 fan-out: sign-classification + multi-branch shape. Adds
    branchy/conditional flow (sign branching via {-1, 0, +1} categories) to
    the diverse set per lead's T18:00Z cadence framing.

    family_sign_or_abs's applicable modes:
      - off_by_one          — sign_sum +1 catches sign-tally drift
      - wrong_arithmetic_op — sign_sum * 100 + thresh is the entry's main op;
                              swap may produce meaningful contrast
    """
    from mutation_library import FamilyContext, gen_via_mutation_lib

    n, mul, add, mod, pivot = _params_for_idx(idx)
    sample_inputs = (0, mod - 1, mod, pivot, -1)
    positive_quad = family_sign_or_abs(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_sign_or_abs(seed, complexity, n, mul, add, mod, pivot),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one", "wrong_arithmetic_op"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_sign_or_abs.gen_negatives = gen_sign_or_abs_negatives
