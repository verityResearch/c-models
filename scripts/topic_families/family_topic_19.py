"""Preprocessor & Metaprogramming family: variadic macros + stringification,
COMPLEXITY-TIERED into four structurally distinct skeletons (complexity 0..3,
clamped internally).

The topic is fixed: "Preprocessor & Metaprogramming: Variadic macros and
preprocessor stringification logic". Every tier leans on the two canonical
preprocessor idioms:

  * a variadic argument-COUNTING macro (ISO C11 6.10.3 __VA_ARGS__ + the
    positional count trick), and
  * a TWO-LEVEL stringification macro STR(x)=STR_(x), #x (ISO C11 6.10.3.2)
    so a macro ARGUMENT is expanded before `#` turns it into a string literal.

To DISCRIMINATE (the gate rejects a nullary constant-return function), the
entry point is f_{idx}(int seed): the macro-derived material (the count
constant and the stringified decimal text of a chosen macro) is fixed at
preprocess time, but the runtime folds it together with `seed` so the selected
bench cases produce multiple scalars. A constant-return stub fails the bench.

Tier 0 -- compact: stringify a macro VALUE into a decimal char buffer, then
  fold each digit with the variadic ARG_COUNT constant and the seed via a
  floored-modular accumulator. Single forward pass over the stringified text.
Tier 1 -- + a digit-filter pre-pass: first scan keeps only the digits whose
  (digit + seed) is even into a compacted buffer, second scan folds the kept
  digits. A second helper + an extra traversal.
Tier 2 -- richer structure: stringify TWO macros, build a small struct array of
  per-token {digit_sum, count} records (one per stringified token), then fold a
  SECOND computed quantity (a weighted blend of the two records) into the
  result. Adds a record type and a second computed quantity.
Tier 3 -- heap + linked list: push each stringified digit (across both macros)
  onto a malloc'd singly-linked list, traverse once to derive an integer mean
  threshold, then recursively sum the digits at-or-below the threshold; free the
  whole list. A pointer-linked structure, a recursive accumulator, an explicit
  free walk.

Every tier: self-complete warning-clean ISO C11 (bare <angle-bracket>
includes only), entry fn f_{idx}(int seed) returning a scalar int, F6-overflow
safe (the variadic count is a small compile-time constant 1..6, every digit is
0..9, the accumulator is reduced under a small floored modulus MOD < 1000 after
every step, and the linked list length is a fixed small bound), discriminating
(>=3 asserts, >=2 distinct expected values from a Python oracle that EXACTLY
mirrors the C, floored modulo on both sides), and frees every malloc.
"""


def family_topic_19(idx, complexity=0):
    """Return a verified strict-C quadruplet for the variadic-macro family.

    Args:
      idx: sample index; parameterizes the entry-fn name, helper names, the
        variadic arg count, the stringified macro values, and the constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons.
    """
    complexity = max(0, min(int(complexity), 3))
    params = _params(idx)

    if complexity == 0:
        return _level0(params)
    if complexity == 1:
        return _level1(params)
    if complexity == 2:
        return _level2(params)
    return _level3(params)


_SEEDS = (3, 17, 42, 8, 100)


def _params(idx):
    n_args = 1 + (idx % 6)
    return {
        "idx": idx,
        "fn": "f_%d" % idx,
        "arg_list": ", ".join(str((idx + j) % 10) for j in range(n_args)),
        "count": n_args,
        "macro_val_a": 10 + (idx % 90),
        "macro_val_b": 11 + ((idx * 7) % 89),
        "mod": 100 + (idx % 50),
        "seeds": list(_SEEDS),
    }


def _floored(x, m):
    """Floored (non-negative) modulo; mirrors the C floored-mod helper exactly."""
    return ((x % m) + m) % m


def _topic_19_records(idx):
    p = _params(idx)
    return tuple(
        (sum(int(ch) for ch in str(value)), len(str(value)))
        for value in (p["macro_val_a"], p["macro_val_b"])
    )


def _topic_19_filter(seed, idx):
    p = _params(idx)
    parity = _floored(seed, 2)
    return tuple(
        int(ch)
        for ch in str(p["macro_val_a"])
        if (int(ch) + parity) % 2 == 0
    )


def _topic_19_tier2_quantities(seed, idx):
    p = _params(idx)
    count, mod = p["count"], p["mod"]
    records = _topic_19_records(idx)
    seed_mod = _floored(seed, mod)
    primary = _floored(seed_mod + count, mod)
    for digit_sum, digit_count in records:
        primary = _floored(primary + digit_sum * count + digit_count, mod)
    secondary = _floored(
        (records[0][0] - records[1][0]) * count + seed_mod, mod,
    )
    return primary, secondary


def _topic_19_threshold_digits(idx):
    p = _params(idx)
    digits = tuple(
        int(ch)
        for value in (p["macro_val_a"], p["macro_val_b"])
        for ch in str(value)
    )
    threshold = sum(digits) // len(digits) if digits else 0
    return threshold, tuple(digit for digit in digits if digit <= threshold)


def _oracle_topic_19(seed, idx, complexity=0):
    """Mirror all four variadic-count/stringification pipelines."""
    complexity = max(0, min(int(complexity), 3))
    p = _params(idx)
    count, mod = p["count"], p["mod"]
    seed_mod = _floored(seed, mod)
    accumulator = _floored(seed_mod + count, mod)
    if complexity == 0:
        for digit in map(int, str(p["macro_val_a"])):
            accumulator = _floored(accumulator + digit * count, mod)
        return accumulator
    if complexity == 1:
        for digit in _topic_19_filter(seed, idx):
            accumulator = _floored(
                accumulator + (digit + count) * count, mod,
            )
        return accumulator
    if complexity == 2:
        primary, secondary = _topic_19_tier2_quantities(seed, idx)
        return _floored(primary + secondary, mod)
    _threshold, selected = _topic_19_threshold_digits(idx)
    for digit in selected:
        accumulator = _floored(accumulator + (digit + count) * count, mod)
    return accumulator


# Shared C preamble: the variadic counting macro + two-level stringification.
def _macros(idx):
    """The variadic ARG_COUNT macro (supports up to 6 args) and STR()."""
    return (
        "/* Variadic argument-counting macro (ISO C11 6.10.3, __VA_ARGS__ +\n"
        "   the canonical positional count trick: supports 1..6 arguments). */\n"
        "#define ARG_COUNT_%d(...) ARG_COUNT_IMPL_%d(__VA_ARGS__, 6, 5, 4, 3, 2, 1, 0)\n" % (idx, idx) +
        "#define ARG_COUNT_IMPL_%d(_1, _2, _3, _4, _5, _6, N, ...) N\n\n" % idx +
        "/* Two-level stringification: STR_OF expands its argument before STR\n"
        "   applies # to the resulting tokens (ISO C11 6.10.3.2). */\n"
        "#define STR_%d(x) #x\n" % idx +
        "#define STR_OF_%d(x) STR_%d(x)\n\n" % (idx, idx)
    )


def _floored_c(idx):
    """A small floored-modulo helper so negative seeds agree with the oracle."""
    return (
        "/* Floored (non-negative) modulo so any seed sign matches the oracle. */\n"
        "static int fmod_%d(int x, int m) {\n" % idx +
        "    return ((x % m) + m) % m;\n"
        "}\n\n"
    )


def _mul_mod_c(idx, modulus):
    """Render an overflow-total modular product of two signed ints."""
    return (
        "/* Callers pass factors already reduced into [0, MOD), so the unsigned\n"
        "   product is defined and the remainder converts to int exactly. */\n"
        "static int mul_mod_%d(int a, int b) {\n" % idx
        + "    unsigned ua = (unsigned)a;\n"
        + "    unsigned ub = (unsigned)b;\n"
        + "    return (int)((ua * ub) %% %dU);\n" % modulus
        + "}\n\n"
    )


# --------------------------------------------------------------------------- #
# Tier 0 -- compact: stringify a macro value, fold its digits with count+seed. #
# --------------------------------------------------------------------------- #
def _level0(p):
    idx, fn = p["idx"], p["fn"]
    count, mod = p["count"], p["mod"]
    val_a = p["macro_val_a"]
    seeds = p["seeds"]
    digits_a = str(val_a)

    exps = [_oracle_topic_19(seed, idx, 0) for seed in seeds]

    code = (
        "#include <string.h>\n\n"
        + _macros(idx)
        + "#define VAL_A_%d %d\n\n" % (idx, val_a)
        + "typedef int macro_guard_%d;\n\n" % idx
        + "int %s(int seed) {\n" % fn
        + "    int count = ARG_COUNT_%d(%s);\n" % (idx, p["arg_list"])
        + "    const char *s = STR_OF_%d(VAL_A_%d);\n" % (idx, idx)
        + "    int seed_rem = seed %% %d;\n" % mod
        + "    if (seed_rem < 0) seed_rem += %d;\n" % mod
        + "    unsigned acc = (unsigned)seed_rem;\n"
        + "    acc += (unsigned)count;\n"
        + "    while (acc >= %dU) acc -= %dU;\n" % (mod, mod)
        + "    for (size_t i = 0; s[i] != '\\0'; ++i) {\n"
        + "        unsigned digit = (unsigned)(s[i] - '0');\n"
        + "        unsigned term = 0U;\n"
        + "        for (int repeat = 0; repeat < count; ++repeat) term += digit;\n"
        + "        acc += term;\n"
        + "        while (acc >= %dU) acc -= %dU;\n" % (mod, mod)
        + "    }\n"
        + "    return (int)acc;\n"
        + "}\n"
    )

    reasoning = (
        "f_%d uses a variadic argument-counting macro ARG_COUNT (ISO C11 6.10.3 __VA_ARGS__ with the "
        "canonical positional count trick) applied to %d token(s), so `count` is the compile-time "
        "constant %d, and a two-level stringification macro STR_OF (ISO C11 6.10.3.2: STR_OF expands "
        "its argument before STR applies #) to turn VAL_A=%d into the decimal text \"%s\". It then folds "
        "each digit (0..9) with `count` and the seed through a floored-modulo accumulator reduced under "
        "MOD=%d after every step, so per SEI CERT INT30-C/INT32-C no intermediate can overflow (every "
        "term is <= 9*6 and the running value stays in [0, %d)). Floored modulo on both the C and Python "
        "sides keeps negative seeds in agreement. The selected seeds produce multiple accumulators, so the "
        "testbench discriminates against any constant-return stub." %
        (idx, count, count, val_a, digits_a, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): use a variadic argument-counting macro on %d token(s) to get a "
        "count, two-level-stringify the macro value %d to its decimal text, then fold each digit with "
        "the count and the seed under a floored modulo %d and return the accumulator." %
        (fn, count, val_a, mod)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Tier 1 -- + a digit-filter pre-pass (keep digits where (digit+seed) is even). #
# --------------------------------------------------------------------------- #
def _level1(p):
    idx, fn = p["idx"], p["fn"]
    count, mod = p["count"], p["mod"]
    val_a = p["macro_val_a"]
    seeds = p["seeds"]
    digits_a = str(val_a)

    exps = [_oracle_topic_19(seed, idx, 1) for seed in seeds]

    code = (
        "#include <string.h>\n\n"
        + _macros(idx)
        + "#define VAL_A_%d %d\n\n" % (idx, val_a)
        + "/* Pre-pass: copy only the digits whose (digit + seed) is even into out. */\n"
        + "static size_t keep_even_%d(const char *s, unsigned seed_parity, int *out) {\n" % idx
        + "    size_t w = 0;\n"
        + "    for (size_t i = 0; s[i] != '\\0'; ++i) {\n"
        + "        unsigned digit = (unsigned)(s[i] - '0');\n"
        + "        if ((digit & 1U) == seed_parity) { out[w++] = (int)digit; }\n"
        + "    }\n"
        + "    return w;\n"
        + "}\n\n"
        + "int %s(int seed) {\n" % fn
        + "    int count = ARG_COUNT_%d(%s);\n" % (idx, p["arg_list"])
        + "    const char *s = STR_OF_%d(VAL_A_%d);\n" % (idx, idx)
        + "    int kept[32];\n"
        + "    unsigned seed_parity = (unsigned)seed & 1U;\n"
        + "    size_t k = keep_even_%d(s, seed_parity, kept);\n" % idx
        + "    int seed_rem = seed %% %d;\n" % mod
        + "    if (seed_rem < 0) seed_rem += %d;\n" % mod
        + "    unsigned acc = (unsigned)seed_rem;\n"
        + "    acc += (unsigned)count;\n"
        + "    while (acc >= %dU) acc -= %dU;\n" % (mod, mod)
        + "    for (size_t i = 0; i < k; ++i) {\n"
        + "        unsigned base = (unsigned)kept[i] + (unsigned)count;\n"
        + "        unsigned term = 0U;\n"
        + "        for (int repeat = 0; repeat < count; ++repeat) term += base;\n"
        + "        acc += term;\n"
        + "        while (acc >= %dU) acc -= %dU;\n" % (mod, mod)
        + "    }\n"
        + "    return (int)acc;\n"
        + "}\n"
    )

    reasoning = (
        "f_%d extends the variadic-count + stringification base with a two-stage pipeline. Stage 1 "
        "(keep_even) is a filter pre-pass over the stringified decimal text \"%s\" of VAL_A=%d "
        "(STR_OF, ISO C11 6.10.3.2) keeping only the digits whose (digit + seed) is even (computed with "
        "a floored parity so the sign of seed is irrelevant). Stage 2 folds each kept digit as "
        "(digit + count)*count -- bounded by (9+6)*6 = 90 -- into a floored-modulo accumulator under "
        "MOD=%d. `count` is the compile-time constant %d from ARG_COUNT (ISO C11 6.10.3, %d args). Every "
        "intermediate stays in [0, %d) so per SEI CERT INT30-C/INT32-C nothing overflows; the kept[] "
        "buffer holds at most the (<=3) digits of a two-digit value, far under its 32 capacity. The "
        "selected seeds produce multiple accumulators, so the testbench discriminates "
        "against any constant-return stub." %
        (idx, digits_a, val_a, mod, count, count, mod)
    )
    instruction = (
        "Implement int %s(int seed): two-level-stringify the macro value %d, filter its digits keeping "
        "those where (digit + seed) is even, then fold each kept digit as (digit + count)*count (count "
        "from a variadic macro on %d tokens) under a floored modulo %d, and return the accumulator." %
        (fn, val_a, count, mod)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Tier 2 -- two macros, struct-array of per-token records, second quantity.    #
# --------------------------------------------------------------------------- #
def _level2(p):
    idx, fn = p["idx"], p["fn"]
    count, mod = p["count"], p["mod"]
    val_a, val_b = p["macro_val_a"], p["macro_val_b"]
    seeds = p["seeds"]
    digits_a, digits_b = str(val_a), str(val_b)
    sum_a = sum(int(ch) for ch in digits_a)
    sum_b = sum(int(ch) for ch in digits_b)

    exps = [_oracle_topic_19(seed, idx, 2) for seed in seeds]

    code = (
        "#include <string.h>\n\n"
        + _macros(idx)
        + "#define VAL_A_%d %d\n" % (idx, val_a)
        + "#define VAL_B_%d %d\n\n" % (idx, val_b)
        + _mul_mod_c(idx, mod)
        + "struct Token_%d {\n" % idx
        + "    int digit_sum;\n"
        + "    int digit_count;\n"
        + "};\n\n"
        + "/* Build a per-token record from a stringified decimal token. */\n"
        + "static struct Token_%d scan_token_%d(const char *s) {\n" % (idx, idx)
        + "    struct Token_%d t;\n" % idx
        + "    t.digit_sum = 0;\n"
        + "    t.digit_count = 0;\n"
        + "    for (size_t i = 0; s[i] != '\\0'; ++i) {\n"
        + "        t.digit_sum += (int)(s[i] - '0');\n"
        + "        t.digit_count += 1;\n"
        + "    }\n"
        + "    return t;\n"
        + "}\n\n"
        + "int %s(int seed) {\n" % fn
        + "    int count = ARG_COUNT_%d(%s);\n" % (idx, p["arg_list"])
        + "    int weighted[2];\n"
        + "    weighted[0] = mul_mod_%d(%d, %d);\n" % (idx, sum_a, count)
        + "    weighted[1] = mul_mod_%d(%d, %d);\n" % (idx, sum_b, count)
        + "    struct Token_%d recs[2];\n" % idx
        + "    recs[0] = scan_token_%d(STR_OF_%d(VAL_A_%d));\n" % (idx, idx, idx)
        + "    recs[1] = scan_token_%d(STR_OF_%d(VAL_B_%d));\n" % (idx, idx, idx)
        + "    int seed_rem = seed %% %d;\n" % mod
        + "    if (seed_rem < 0) seed_rem += %d;\n" % mod
        + "    unsigned seed_mod = (unsigned)seed_rem;\n"
        + "    unsigned primary = seed_mod;\n"
        + "    primary += (unsigned)count;\n"
        + "    while (primary >= %dU) primary -= %dU;\n" % (mod, mod)
        + "    for (size_t i = 0; i < 2; ++i) {\n"
        + "        unsigned primary_next = primary;\n"
        + "        primary_next += (unsigned)weighted[i];\n"
        + "        primary_next += (unsigned)recs[i].digit_count;\n"
        + "        while (primary_next >= %dU) primary_next -= %dU;\n" % (mod, mod)
        + "        primary = primary_next;\n"
        + "    }\n"
        + "    unsigned delta = (unsigned)recs[0].digit_sum + %dU;\n" % mod
        + "    delta -= (unsigned)recs[1].digit_sum;\n"
        + "    while (delta >= %dU) delta -= %dU;\n" % (mod, mod)
        + "    unsigned secondary = delta;\n"
        + "    secondary *= (unsigned)count;\n"
        + "    while (secondary >= %dU) secondary -= %dU;\n" % (mod, mod)
        + "    secondary += seed_mod;\n"
        + "    while (secondary >= %dU) secondary -= %dU;\n" % (mod, mod)
        + "    unsigned result = primary + secondary;\n"
        + "    while (result >= %dU) result -= %dU;\n" % (mod, mod)
        + "    return (int)result;\n"
        + "}\n"
    )

    reasoning = (
        "f_%d stringifies TWO macros, VAL_A=%d -> \"%s\" and VAL_B=%d -> \"%s\", with the two-level "
        "STR_OF macro (ISO C11 6.10.3.2), and scans each into a `struct Token` record holding its "
        "digit_sum (<= 9*digits) and digit_count (<= 3). A primary quantity folds the modular product "
        "of digit_sum and count plus digit_count into a floored-modulo accumulator under MOD=%d; a "
        "SECOND computed quantity modularly multiplies the reduced record difference by count, adds seed, "
        "and reduces again. The result is their floored-mod sum. `count` is the compile-time constant "
        "%d from ARG_COUNT "
        "(ISO C11 6.10.3, %d args). Each product operand is first reduced into [0, %d), multiplication "
        "uses unsigned arithmetic, and every running value is reduced after each step, so per SEI CERT "
        "INT30-C/INT32-C no signed overflow can occur; "
        "floored modulo keeps negative seeds in agreement. The selected seeds produce multiple results, so the "
        "testbench discriminates against any constant-return stub." %
        (idx, val_a, digits_a, val_b, digits_b, mod, count, count, mod)
    )
    instruction = (
        "Implement int %s(int seed): two-level-stringify the macro values %d and %d, scan each into a "
        "{digit_sum, digit_count} record, fold a primary quantity (modular digit_sum*count + digit_count "
        "of both records) and a secondary quantity (modular (sum_a - sum_b)*count + seed), and return their floored-mod "
        "(modulo %d) sum (count from a variadic macro on %d tokens)." %
        (fn, val_a, val_b, mod, count)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Tier 3 -- heap + singly-linked list + recursive threshold accumulator.       #
# --------------------------------------------------------------------------- #
def _level3(p):
    idx, fn = p["idx"], p["fn"]
    count, mod = p["count"], p["mod"]
    val_a, val_b = p["macro_val_a"], p["macro_val_b"]
    seeds = p["seeds"]
    digits_a, digits_b = str(val_a), str(val_b)
    exps = [_oracle_topic_19(seed, idx, 3) for seed in seeds]

    code = (
        "#include <string.h>\n"
        "#include <stdlib.h>\n\n"
        + _macros(idx)
        + "#define VAL_A_%d %d\n" % (idx, val_a)
        + "#define VAL_B_%d %d\n\n" % (idx, val_b)
        + "struct Digit_%d {\n" % idx
        + "    int value;\n"
        + "    struct Digit_%d *next;\n" % idx
        + "};\n\n"
        + "/* Push a digit node before the old head; NULL on OOM. */\n"
        + "static struct Digit_%d *push_%d(struct Digit_%d *head, int value) {\n" % (idx, idx, idx)
        + "    struct Digit_%d *node = malloc(sizeof *node);\n" % idx
        + "    if (node == NULL) return NULL;\n"
        + "    node->value = value;\n"
        + "    node->next = head;\n"
        + "    return node;\n"
        + "}\n\n"
        + "/* Push every digit of a stringified token onto the list (front). */\n"
        + "static struct Digit_%d *push_token_%d(struct Digit_%d *head, const char *s, int *ok) {\n" % (idx, idx, idx)
        + "    for (size_t i = 0; s[i] != '\\0'; ++i) {\n"
        + "        struct Digit_%d *next = push_%d(head, (int)(s[i] - '0'));\n" % (idx, idx)
        + "        if (next == NULL) { *ok = 0; return head; }\n"
        + "        head = next;\n"
        + "    }\n"
        + "    return head;\n"
        + "}\n\n"
        + "/* Traversal 1: integer mean of the digit values (0 for an empty list). */\n"
        + "static int mean_%d(const struct Digit_%d *head) {\n" % (idx, idx)
        + "    int sum = 0;\n"
        + "    int n = 0;\n"
        + "    for (const struct Digit_%d *c = head; c != NULL; c = c->next) {\n" % idx
        + "        sum += c->value;\n"
        + "        ++n;\n"
        + "    }\n"
        + "    if (n == 0) return 0;\n"
        + "    int mean = 0;\n"
        + "    while (sum >= n) { sum -= n; ++mean; }\n"
        + "    return mean;\n"
        + "}\n\n"
        + "/* Traversal 2 (recursive): floored-mod fold of digits <= thresh. */\n"
        + "static unsigned fold_le_%d(const struct Digit_%d *head, int thresh, unsigned count, unsigned acc) {\n" % (idx, idx)
        + "    if (head == NULL) return acc;\n"
        + "    if (head->value <= thresh) {\n"
        + "        unsigned base = (unsigned)head->value + count;\n"
        + "        unsigned term = 0U;\n"
        + "        for (unsigned repeat = 0U; repeat < count; ++repeat) term += base;\n"
        + "        acc += term;\n"
        + "        while (acc >= %dU) acc -= %dU;\n" % (mod, mod)
        + "    }\n"
        + "    return fold_le_%d(head->next, thresh, count, acc);\n" % idx
        + "}\n\n"
        + "static void free_list_%d(struct Digit_%d *head) {\n" % (idx, idx)
        + "    while (head != NULL) {\n"
        + "        struct Digit_%d *nx = head->next;\n" % idx
        + "        free(head);\n"
        + "        head = nx;\n"
        + "    }\n"
        + "}\n\n"
        + "int %s(int seed) {\n" % fn
        + "    int count = ARG_COUNT_%d(%s);\n" % (idx, p["arg_list"])
        + "    struct Digit_%d *head = NULL;\n" % idx
        + "    int ok = 1;\n"
        + "    head = push_token_%d(head, STR_OF_%d(VAL_A_%d), &ok);\n" % (idx, idx, idx)
        + "    if (ok) head = push_token_%d(head, STR_OF_%d(VAL_B_%d), &ok);\n" % (idx, idx, idx)
        + "    if (!ok) { free_list_%d(head); return -1; }\n" % idx
        + "    int thresh = mean_%d(head);\n" % idx
        + "    int seed_rem = seed %% %d;\n" % mod
        + "    if (seed_rem < 0) seed_rem += %d;\n" % mod
        + "    unsigned acc = (unsigned)seed_rem;\n"
        + "    acc += (unsigned)count;\n"
        + "    while (acc >= %dU) acc -= %dU;\n" % (mod, mod)
        + "    acc = fold_le_%d(head, thresh, (unsigned)count, acc);\n" % idx
        + "    free_list_%d(head);\n" % idx
        + "    return (int)acc;\n"
        + "}\n"
    )

    reasoning = (
        "f_%d stringifies both macros VAL_A=%d -> \"%s\" and VAL_B=%d -> \"%s\" with the two-level "
        "STR_OF macro (ISO C11 6.10.3.2) and pushes each digit (0..9) onto a malloc'd singly-linked "
        "list. Traversal 1 (mean) totals the digit values to derive an integer mean threshold; a "
        "recursive traversal 2 (fold_le) folds each digit <= threshold as (digit + count)*count -- "
        "bounded by (9+6)*6 = 90 -- into a floored-modulo accumulator under MOD=%d, reduced after every "
        "node so per SEI CERT INT30-C/INT32-C nothing overflows. `count` is the compile-time constant %d "
        "from the variadic ARG_COUNT macro (ISO C11 6.10.3, %d args). Every node (and the partial list on "
        "the OOM path) is freed before return per SEI CERT MEM31-C, so ASan sees no leak; the list length "
        "is the fixed (<=6) total digit count of two two-digit values. The selected seeds produce multiple "
        "accumulators, so the testbench discriminates against any constant-return stub." %
        (idx, val_a, digits_a, val_b, digits_b, mod, count, count)
    )
    instruction = (
        "Implement int %s(int seed): two-level-stringify the macro values %d and %d, push every digit "
        "onto a singly-linked list, compute the integer mean of the digits, then recursively fold each "
        "digit at-or-below the mean as (digit + count)*count under a floored modulo %d (count from a "
        "variadic macro on %d tokens), and return the accumulator; free the whole list." %
        (fn, val_a, val_b, mod, count)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


def _pack(fn, code, reasoning, instruction, seeds, exps):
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
        "topic": ("Preprocessor & Metaprogramming: Variadic macros and "
                  "preprocessor stringification logic"),
    }


def gen_topic_19_tests(idx, complexity=0):
    """Spec-derived seeds spanning both filter parities and negative modulo."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_19(seed, idx, complexity),
            discriminates_because=f"variadic-stringification-seed:{seed}",
        )
        for seed in _SEEDS
    ]


family_topic_19.gen_tests = gen_topic_19_tests


def gen_topic_19_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for stringification-fold outputs."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    sample_inputs = tuple(_SEEDS)
    positive_quad = family_topic_19(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_19(seed, idx, complexity),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_19.gen_negatives = gen_topic_19_negatives
