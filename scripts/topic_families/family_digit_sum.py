"""Phase-2 family: decimal digit sum of a non-negative integer, complexity-tiered.

Four structurally DISTINCT skeletons (not just different constants) for the topic
"decimal digit sum of a non-negative integer". Every level takes the raw int `n`,
maps it through a small floored-modular bound so the working value is in [0, mod)
with mod < 1000 (so every digit is 0..9 and every accumulation is provably tiny),
then computes an on-topic digit-sum quantity:

  complexity 0 -- baseline COMPACT routine: extract the decimal digits of the
                  bounded value into a small fixed buffer (least-significant first),
                  then a SECOND pass sums each digit weighted by a small constant.
                  One helper (digit extraction) + the entry point.

  complexity 1 -- + a FILTER pre/post stage: extract digits, then a predicate pass
                  keeps only the digits satisfying a parity predicate into a
                  compacted buffer, and a final pass sums the kept digits weighted
                  by their position. Adds a predicate helper and a two-stage
                  filter->reduce shape absent at level 0.

  complexity 2 -- a richer DATA STRUCTURE + a SECOND computed quantity: build a
                  10-bucket digit-frequency histogram, then fold TWO quantities
                  into the result -- the plain weighted digit sum AND the count of
                  distinct digits that occur -- combined modularly. Histogram array
                  + dual accumulation is a different control-flow shape.

  complexity 3 -- a malloc'd singly-linked DIGIT list + recursion + second pass:
                  push each extracted digit onto a list, traverse once to derive the
                  integer mean digit, then a RECURSIVE traversal sums only the digits
                  at most that mean. Pointer-linked structure, a node helper, a
                  recursive accumulator, and an explicit free walk on every path.

Every level: self-complete ISO C11 (bare <angle-bracket> includes only), entry fn
f_{idx}(int n), scalar int return, discriminating (>=4 asserts, >=2 distinct
expected values from a Python oracle that EXACTLY mirrors the C, so a constant-
return stub fails), F6-overflow-safe (value bounded in [0, mod) with mod < 1000,
digits 0..9, all weights/positions small compile-time constants, no two-param
multiply of unbounded values, no unbounded accumulation), and every malloc is
paired with free on every path (no ASan leak / analyzer leak).
"""


def family_digit_sum(idx, complexity=0):
    """Return a verified strict-C quadruplet for the decimal-digit-sum family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four structurally-distinct code
        skeletons, progressively more complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    # Small modulus < 1000 -> the bounded value has at most 3 decimal digits, each
    # in 0..9, so every digit sum / weighted sum / histogram count stays far below
    # INT_MAX. coeff/wt are tiny compile-time constants (1..4) applied to a single
    # digit (<=9), so each term is <= 36 -- no two unbounded operands ever multiply.
    mod = 100 + (idx % 900)          # 100..999
    coeff = (idx % 4) + 1            # 1..4
    inputs = [0, 7, 12345, 99, 100000 + (idx % 7)]

    def bound(n):
        # Floored (non-negative) modulo so the Python oracle matches C's truncated
        # `%` for ANY sign of n. For the family's non-negative inputs this equals
        # `n % mod`; it future-proofs C/Python parity if a negative input is added.
        return ((n % mod) + mod) % mod

    def digits_lsf(v):
        """Decimal digits of v (>= 0), least-significant first; [0] for v == 0."""
        if v == 0:
            return [0]
        out = []
        while v > 0:
            out.append(v % 10)
            v //= 10
        return out

    if complexity == 0:
        return _level0(idx, fn, mod, coeff, inputs, bound, digits_lsf)
    if complexity == 1:
        return _level1(idx, fn, mod, coeff, inputs, bound, digits_lsf)
    if complexity == 2:
        return _level2(idx, fn, mod, coeff, inputs, bound, digits_lsf)
    return _level3(idx, fn, mod, coeff, inputs, bound, digits_lsf)


# Digit buffer capacity: the bounded value is < 1000, so it has at most 3 decimal
# digits; the extra slot lets the analyzer prove the write/read index stays in range.
_DIGIT_CAP = 4


# Shared C snippet: digit-extraction helper writing LSF digits into a fixed buffer.
# The loop is bounded by the buffer capacity so the static analyzer can prove the
# return value (and every buf[] index in callers) is at most _DIGIT_CAP.
def _extract_helper(idx):
    return (
        "/* Extract the decimal digits of v (>= 0) into buf, least-significant\n"
        "   first; returns the digit count (1 for v == 0). Writes at most %d\n" % _DIGIT_CAP +
        "   slots: the bounded value is < 1000 so 3 suffice, and the capacity\n"
        "   bound lets the analyzer prove the index stays in range. */\n"
        "static size_t extract_digits_%d(int v, int *buf) {\n" % idx +
        "    size_t k = 0;\n"
        "    if (v == 0) {\n"
        "        buf[0] = 0;\n"
        "        return 1;\n"
        "    }\n"
        "    while (v > 0 && k < %d) {\n" % _DIGIT_CAP +
        "        buf[k++] = v % 10;\n"
        "        v /= 10;\n"
        "    }\n"
        "    return k;\n"
        "}\n\n"
    )


# --------------------------------------------------------------------------- #
# Level 0 -- baseline: extract digits to a buffer, then sum weighted digits.   #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, mod, coeff, inputs, bound, digits_lsf):
    def ref(n):
        v = bound(n)
        ds = digits_lsf(v)
        return sum(d * coeff for d in ds)

    exps = [ref(n) for n in inputs]
    code = (
        "#include <stddef.h>\n\n"
        + _extract_helper(idx) +
        "int %s(int n) {\n" % fn +
        "    /* Bound the input with floored modulo so v is in [0, %d): at most 3\n" % mod +
        "       digits, each 0..9, so every weighted term and the sum are tiny. */\n"
        "    int v = ((n %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    int digits[%d];\n" % _DIGIT_CAP +
        
        "    size_t count = extract_digits_%d(v, digits);\n" % idx +
        "    /* Second pass: sum each digit weighted by the constant %d. */\n" % coeff +
        "    int sum = 0;\n"
        "    for (size_t i = 0; i < count; ++i) {\n"
        "        sum += digits[i] * %d;\n" % coeff +
        "    }\n"
        "    return sum;\n"
        "}\n"
    )
    reasoning = (
        "f_%d first bounds the input n into [0, %d) with a floored modulo "
        "(((n %% %d) + %d) %% %d), so v has at most three decimal digits. It extracts "
        "those digits least-significant-first into a fixed 3-element buffer (ISO C11 "
        "6.5.5 multiplicative operators give the well-defined identity (v/10)*10 + v%%10 "
        "== v for non-negative v), then a second pass sums each digit weighted by the "
        "constant %d. Each digit is in 0..9 so every term is <= %d and the total is well "
        "below INT_MAX, so per SEI CERT INT32-C no signed-integer overflow can occur. "
        "Distinct inputs yield distinct digit sums, so the testbench discriminates "
        "against any constant-return stub." % (idx, mod, mod, mod, mod, coeff, 9 * coeff)
    )
    instruction = (
        "Implement int %s(int n): bound n into [0, %d) via floored modulo, extract its "
        "decimal digits into a buffer, then return the sum of the digits each weighted by "
        "the constant %d." % (fn, mod, coeff)
    )
    return _pack(fn, inputs, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 1 -- + filter (parity predicate) then position-weighted reduce.        #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, mod, coeff, inputs, bound, digits_lsf):
    keep_even = (idx % 2 == 0)

    def keep(d):
        return (d % 2 == 0) if keep_even else (d % 2 != 0)

    def ref(n):
        v = bound(n)
        ds = digits_lsf(v)
        kept = [d for d in ds if keep(d)]
        # Position-weighted reduce: kept[i] * (i + 1), positions are tiny constants.
        total = 0
        for i, d in enumerate(kept):
            total += d * (i + 1)
        return total

    exps = [ref(n) for n in inputs]
    pred_c = "d % 2 == 0" if keep_even else "d % 2 != 0"
    pred_txt = "even" if keep_even else "odd"
    code = (
        "#include <stddef.h>\n\n"
        + _extract_helper(idx) +
        "/* Keep predicate: retain a digit iff it is %s. */\n" % pred_txt +
        "static int keep_digit_%d(int d) {\n" % idx +
        "    return %s;\n" % pred_c +
        "}\n\n"
        "int %s(int n) {\n" % fn +
        "    int v = ((n %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    int digits[%d];\n" % _DIGIT_CAP +
        
        "    size_t count = extract_digits_%d(v, digits);\n" % idx +
        "    /* Stage 1: filter the digits through the keep predicate. */\n"
        "    int kept[%d];\n" % _DIGIT_CAP +
        
        "    size_t k = 0;\n"
        "    for (size_t i = 0; i < count; ++i) {\n"
        "        if (keep_digit_%d(digits[i])) {\n" % idx +
        "            kept[k++] = digits[i];\n"
        "        }\n"
        "    }\n"
        "    /* Stage 2: position-weighted reduce over the kept digits. */\n"
        "    int total = 0;\n"
        "    for (size_t i = 0; i < k; ++i) {\n"
        "        total += kept[i] * (int)(i + 1);\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d bounds n into [0, %d) by floored modulo, extracts its decimal digits "
        "least-significant-first, then runs a two-stage pipeline: stage 1 filters the "
        "digits through a keep predicate (retain a digit iff it is %s, ISO C11 6.5.5 "
        "modular arithmetic) into a compacted buffer, and stage 2 reduces the kept "
        "digits weighted by their 1-based position. There are at most three digits so "
        "the position weight is <= 3 and each term is <= 27; the total is far below "
        "INT_MAX, so per SEI CERT INT32-C no signed-integer overflow can occur. "
        "Distinct inputs yield distinct filtered sums, so the testbench discriminates "
        "against any constant-return stub." % (idx, mod, pred_txt)
    )
    instruction = (
        "Implement int %s(int n): bound n into [0, %d) via floored modulo, extract its "
        "decimal digits, keep only the %s digits, then return the sum of the kept digits "
        "each weighted by its 1-based position in the kept sequence." % (fn, mod, pred_txt)
    )
    return _pack(fn, inputs, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 2 -- 10-bucket digit histogram + two folded quantities.               #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, mod, coeff, inputs, bound, digits_lsf):
    def ref(n):
        v = bound(n)
        ds = digits_lsf(v)
        hist = [0] * 10
        for d in ds:
            hist[d] += 1
        # Quantity 1: weighted digit sum from the histogram (digit * count * coeff).
        weighted = 0
        for d in range(10):
            weighted += d * hist[d] * coeff
        # Quantity 2: number of DISTINCT digit values that occur.
        distinct = 0
        for d in range(10):
            if hist[d] > 0:
                distinct += 1
        # Fold both modularly so the result stays bounded.
        return (weighted + distinct) % mod

    exps = [ref(n) for n in inputs]
    code = (
        "#include <stddef.h>\n\n"
        + _extract_helper(idx) +
        "int %s(int n) {\n" % fn +
        "    int v = ((n %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    int digits[%d];\n" % _DIGIT_CAP +
        
        "    size_t count = extract_digits_%d(v, digits);\n" % idx +
        "    /* Richer structure: a 10-bucket digit-frequency histogram. */\n"
        "    int hist[10];\n"
        "    for (size_t d = 0; d < 10; ++d) {\n"
        "        hist[d] = 0;\n"
        "    }\n"
        "    for (size_t i = 0; i < count; ++i) {\n"
        "        hist[digits[i]] += 1;\n"
        "    }\n"
        "    /* Quantity 1: weighted digit sum (digit * count * %d). */\n" % coeff +
        "    int weighted = 0;\n"
        "    for (int d = 0; d < 10; ++d) {\n"
        "        weighted += d * hist[d] * %d;\n" % coeff +
        "    }\n"
        "    /* Quantity 2: number of distinct digit values that occur. */\n"
        "    int distinct = 0;\n"
        "    for (int d = 0; d < 10; ++d) {\n"
        "        if (hist[d] > 0) {\n"
        "            distinct += 1;\n"
        "        }\n"
        "    }\n"
        "    /* Fold both quantities modularly so the result stays in [0, %d). */\n" % mod +
        "    return (weighted + distinct) %% %d;\n" % mod +
        "}\n"
    )
    reasoning = (
        "f_%d bounds n into [0, %d) by floored modulo, extracts at most three decimal "
        "digits, and tallies them into a 10-bucket frequency histogram (array indexing "
        "by a value provably in 0..9, ISO C11 6.5.5 modular arithmetic). It then folds "
        "TWO quantities into the result: a weighted digit sum (each digit times its count "
        "times the constant %d) and the number of distinct digit values present, combined "
        "and reduced modulo %d so the final value is in [0, %d). Every count is at most "
        "three and every digit at most nine, so each product is <= %d and no accumulation "
        "approaches INT_MAX; per SEI CERT INT32-C no signed-integer overflow can occur. "
        "Distinct inputs yield distinct folds, so the testbench discriminates against any "
        "constant-return stub." % (idx, mod, coeff, mod, mod, 9 * 3 * coeff)
    )
    instruction = (
        "Implement int %s(int n): bound n into [0, %d) via floored modulo, build a "
        "10-bucket histogram of its decimal digits, then return (weighted digit sum, "
        "each digit times its frequency times %d, plus the count of distinct digits) "
        "reduced modulo %d." % (fn, mod, coeff, mod)
    )
    return _pack(fn, inputs, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 3 -- malloc'd linked digit list + recursion + free on every path.     #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, mod, coeff, inputs, bound, digits_lsf):
    def ref(n):
        v = bound(n)
        ds = digits_lsf(v)
        # Push each digit onto the front of a list (reverses extraction order).
        lst = []
        for d in ds:
            lst.insert(0, d)
        # Traversal 1: total + count -> integer mean digit.
        s = sum(lst)
        cnt = len(lst)
        thresh = s // cnt if cnt else 0
        # Traversal 2 (recursive in C): sum digits <= mean, weighted by coeff.
        total = 0
        for d in lst:
            if d <= thresh:
                total += d * coeff
        return total

    exps = [ref(n) for n in inputs]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct DigitNode_%d {\n" % idx +
        "    int digit;\n"
        "    struct DigitNode_%d *next;\n" % idx +
        "};\n\n"
        + _extract_helper(idx) +
        "/* Allocate a node holding digit, linked before old head; NULL on OOM. */\n"
        "static struct DigitNode_%d *push_digit_%d(struct DigitNode_%d *head, int digit) {\n" % (idx, idx, idx) +
        "    struct DigitNode_%d *node = malloc(sizeof *node);\n" % idx +
        "    if (node == NULL) {\n"
        "        return NULL;\n"
        "    }\n"
        "    node->digit = digit;\n"
        "    node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "/* Traversal 1: integer mean of the list digits (0 for an empty list). */\n"
        "static int mean_digit_%d(const struct DigitNode_%d *head) {\n" % (idx, idx) +
        "    int sum = 0;\n"
        "    int count = 0;\n"
        "    for (const struct DigitNode_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        sum += cur->digit;\n"
        "        ++count;\n"
        "    }\n"
        "    if (count == 0) {\n"
        "        return 0;\n"
        "    }\n"
        "    return sum / count;\n"
        "}\n\n"
        "/* Traversal 2 (recursive): sum digits <= thresh, weighted by %d. */\n" % coeff +
        "static int sum_le_%d(const struct DigitNode_%d *head, int thresh) {\n" % (idx, idx) +
        "    if (head == NULL) {\n"
        "        return 0;\n"
        "    }\n"
        "    int rest = sum_le_%d(head->next, thresh);\n" % idx +
        "    if (head->digit <= thresh) {\n"
        "        return head->digit * %d + rest;\n" % coeff +
        "    }\n"
        "    return rest;\n"
        "}\n\n"
        "static void free_list_%d(struct DigitNode_%d *head) {\n" % (idx, idx) +
        "    while (head != NULL) {\n"
        "        struct DigitNode_%d *nx = head->next;\n" % idx +
        "        free(head);\n"
        "        head = nx;\n"
        "    }\n"
        "}\n\n"
        "int %s(int n) {\n" % fn +
        "    int v = ((n %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    int digits[%d];\n" % _DIGIT_CAP +
        
        "    size_t count = extract_digits_%d(v, digits);\n" % idx +
        "    /* Push each extracted digit onto a singly-linked list. The explicit\n"
        "       i < %d clamp gives the analyzer a literal index bound across the\n" % _DIGIT_CAP +
        "       malloc, matching the capacity extract_digits never exceeds. */\n"
        "    struct DigitNode_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < count && i < %d; ++i) {\n" % _DIGIT_CAP +
        "        struct DigitNode_%d *next = push_digit_%d(head, digits[i]);\n" % (idx, idx) +
        "        if (next == NULL) {\n"
        "            free_list_%d(head);\n" % idx +
        "            return -1;\n"
        "        }\n"
        "        head = next;\n"
        "    }\n"
        "    int thresh = mean_digit_%d(head);\n" % idx +
        "    int total = sum_le_%d(head, thresh);\n" % idx +
        "    free_list_%d(head);\n" % idx +
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d bounds n into [0, %d) by floored modulo, extracts at most three decimal "
        "digits, and pushes each onto a malloc'd singly-linked list (struct DigitNode). "
        "It then makes two traversals: traversal 1 totals the digits (ISO C11 6.5.6 "
        "additive operators) to derive the integer mean digit, and a recursive traversal "
        "2 sums every digit at most that mean, weighted by the constant %d. Each digit is "
        "0..9 and there are at most three, so the mean is 0..9 and every term is <= %d -- "
        "the total stays far below INT_MAX, so per SEI CERT INT32-C no signed-integer "
        "overflow can occur. Every node is freed on the normal path and on the OOM path "
        "via free_list per SEI CERT MEM31-C (no leak, no double-free). Distinct inputs "
        "yield distinct lists, means, and sums, so the testbench discriminates against any "
        "constant-return stub." % (idx, mod, coeff, 9 * coeff)
    )
    instruction = (
        "Implement int %s(int n): bound n into [0, %d) via floored modulo, extract its "
        "decimal digits into a singly-linked list, compute the integer mean digit, then "
        "return the sum (weighted by %d) of all digits that are at most that mean." %
        (fn, mod, coeff)
    )
    return _pack(fn, inputs, exps, code, reasoning, instruction)


# --- shared quadruplet assembly --------------------------------------------- #
def _pack(fn, inputs, exps, code, reasoning, instruction):
    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, n, e) for n, e in zip(inputs, exps))
    testbench = (
        "#include <assert.h>\n"
        "int %s(int n);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": "decimal digit sum of a non-negative integer",
    }


# --------------------------------------------------------------------------- #
# Axis A multi-test adoption (same pattern as family_clamp/family_affine).     #
# --------------------------------------------------------------------------- #
def _params_for_idx(idx):
    mod = 100 + (idx % 900)
    coeff = (idx % 4) + 1
    return mod, coeff


def _bound_py(n, mod):
    return ((n % mod) + mod) % mod


def _digits_lsf_py(v):
    if v == 0:
        return [0]
    out = []
    while v > 0:
        out.append(v % 10)
        v //= 10
    return out


def _oracle_digit_sum(n, complexity, mod, coeff, idx):
    """Tier-specific oracle. MUST stay in sync with family_digit_sum's per-tier
    ref() closures (parametrized parity tests pin drift)."""
    complexity = max(0, min(int(complexity), 3))
    v = _bound_py(n, mod)
    ds = _digits_lsf_py(v)
    if complexity == 0:
        return sum(d * coeff for d in ds)
    if complexity == 1:
        # idx-dependent: even-idx keeps even digits; odd-idx keeps odd
        keep_even = (idx % 2 == 0)
        kept = [d for d in ds if ((d % 2 == 0) if keep_even else (d % 2 != 0))]
        return sum(d * (i + 1) for i, d in enumerate(kept))
    if complexity == 2:
        hist = [0] * 10
        for d in ds:
            hist[d] += 1
        weighted = sum(d * hist[d] * coeff for d in range(10))
        distinct = sum(1 for d in range(10) if hist[d] > 0)
        return (weighted + distinct) % mod
    # complexity == 3
    # Push-front reverses but sum/mean/threshold-filter are order-invariant
    cnt = len(ds)
    thresh = sum(ds) // cnt if cnt else 0
    return sum(d * coeff for d in ds if d <= thresh)


def gen_digit_sum_tests(idx, complexity=0):
    """Spec-derived testpoints for family_digit_sum's int f_idx(int n) entry.

    Inputs picked from the bounded-domain (n mapped into [0, mod)) to exercise:
      n=0 (zero is the special-case digits=[0])
      n=mod-1 (max input value before wraparound)
      n=mod (wraparound; ≡ 0 mod mod)
      a small 3-digit interior value (single-digit-vs-multi-digit distinction)
      n=-1 (floored-modulo invariant probe)
    """
    from sample_test_entry import TestEntry
    mod, coeff = _params_for_idx(idx)

    seed_specs = [
        (0,        "boundary:n=0_zero_special_case"),
        (mod - 1,  "boundary:n=mod-1_pre_wraparound"),
        (mod,      "boundary:n=mod_wraparound_equiv_to_0"),
        (123,      "interior:n=123_three_distinct_digits"),
        (-1,       "boundary:n=-1_floored_modulo_probe"),
    ]
    return [
        TestEntry(
            input=n,
            expected=_oracle_digit_sum(n, complexity, mod, coeff, idx),
            discriminates_because=why,
        )
        for n, why in seed_specs
    ]


family_digit_sum.gen_tests = gen_digit_sum_tests


def gen_digit_sum_negatives(idx, complexity=0, telemetry=None, require_admit_c_quad=False):
    """Spec-derived NEGATIVE TestEntries for family_digit_sum via shared mutation library.

    Phase 4 fan-out (Owner GREEN LIGHT on positive A/B): modular-extraction +
    digit-manipulation shape. Adds digit-extraction-based reduction to the
    diverse-few set (vs additive-fold clamp/affine, branchy arr_search,
    multi-branch sign_or_abs).
    """
    from mutation_library import FamilyContext, gen_via_mutation_lib

    mod, coeff = _params_for_idx(idx)
    sample_inputs = (0, mod - 1, mod, 123, -1)
    positive_quad = family_digit_sum(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int n)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda n: _oracle_digit_sum(n, complexity, mod, coeff, idx),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one", "wrong_arithmetic_op"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_digit_sum.gen_negatives = gen_digit_sum_negatives
