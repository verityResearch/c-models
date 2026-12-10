"""Topic family: Standard Library & Numerics -- locale-independent parsing and
formatting, COMPLEXITY-TIERED into four structurally distinct skeletons
(complexity 0..3, clamped internally).

Every level synthesizes locale-independent decimal text from a seed (the radix
is always ASCII '.', digits are the explicit range '0'..'9', never isdigit()
under the active C locale, never strtol/atof), parses it with a hand-written
scanner, and folds the parsed values into a scalar.  The four levels differ in
CODE SKELETON, not just constants:

  Level 0 -- compact baseline: format `n` seed-derived integers into a single
    space-separated decimal buffer, re-scan it with a locale-independent integer
    parser, and return the running sum reduced modulo `mod`.  One helper + entry.

  Level 1 -- + a fixed-point pre/post stage: each token now carries a fractional
    part ("I.FF", hundredths), parsed from the generated exact-two-digit form
    locale-independently into a scaled integer
    (value*100 + frac), then a SECOND filter pass keeps only tokens whose scaled
    value is odd before summing modulo `mod*100`.  Adds a fractional scanner and
    a filter traversal absent at level 0.

  Level 2 -- struct-array of parsed records + a second computed quantity: parse
    each "I.FF" token into a `struct Money {int whole; int cents;}` record array,
    then fold TWO quantities -- the whole-part sum and the cents sum -- and return
    their modular combination.  A record type and a dual accumulator that level 1
    lacks.

  Level 3 -- heap linked-list + two passes + recursion: parse tokens into
    one exact-size `struct Node` arena linked as a list, traverse once to derive the
    integer mean of the scaled values, then recursively sum the scaled values at
    or below that mean, returning the result modulo `mod*100`.  A pointer-linked
    structure, a node allocator, a recursive accumulator, and an explicit free
    walk -- the most elaborate shape.

Gate invariants (shared by all levels): self-complete warning-clean ISO C11 with
only bare <angle-bracket> includes; entry fn `f_{idx}(int seed)` returns a scalar
int; the testbench has >=3 asserts with >=2 distinct expected values computed by a
Python oracle that EXACTLY mirrors the C (floored modulo on both sides, so the
return is input-dependent and a constant stub fails); F6-overflow-safe (every
token bounded so whole in [0, mod) and cents in [0, 100), counts capped small, all
running sums reduced modulo a small constant, no two-unbounded multiply, no
unbounded accumulation); every malloc paired with free on every path.
"""

from functools import lru_cache


def family_topic_84(idx, complexity=0):
    """Return a verified strict-C quadruplet for the locale-independent
    parsing/formatting family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four progressively more
        structurally complex code skeletons.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    n, mul, add, mod = _params(idx)

    if complexity == 0:
        return _level0(idx, fn, n, mul, add, mod)
    if complexity == 1:
        return _level1(idx, fn, n, mul, add, mod)
    if complexity == 2:
        return _level2(idx, fn, n, mul, add, mod)
    return _level3(idx, fn, n, mul, add, mod)


def _params(idx):
    return (
        5 + (idx % 4),
        1 + (idx % 7),
        idx % 11,
        40 + (idx % 30),
    )


def _whole_val(seed, i, idx):
    _n, mul, add, mod = _params(idx)
    s = ((seed % mod) + mod) % mod
    return (s + i * mul + add) % mod


def _cents_val(seed, i, idx):
    _n, mul, add, _mod = _params(idx)
    s = ((seed % 100) + 100) % 100
    return (s + i * mul + add) % 100


def _oracle_topic_84(seed, idx, complexity):
    """Canonical scalar oracle shared by positives, tests, and mutations."""
    complexity = max(0, min(int(complexity), 3))
    n, _mul, _add, mod = _params(idx)
    whole = [_whole_val(seed, i, idx) for i in range(n)]
    cents = [_cents_val(seed, i, idx) for i in range(n)]
    if complexity == 0:
        return sum(whole) % mod
    scaled = [w * 100 + c for w, c in zip(whole, cents)]
    if complexity == 1:
        return sum(value for value in scaled if value % 2 == 1) % (mod * 100)
    if complexity == 2:
        return (sum(whole) % mod) * 100 + sum(cents) % 100
    mean = sum(scaled) // len(scaled)
    return sum(value for value in scaled if value <= mean) % (mod * 100)


def _topic_84_branch_states(seed, idx):
    """Observable formatting, filtering, reduction, and mean states."""
    n, _mul, _add, mod = _params(idx)
    whole = [_whole_val(seed, i, idx) for i in range(n)]
    cents = [_cents_val(seed, i, idx) for i in range(n)]
    scaled = [w * 100 + c for w, c in zip(whole, cents)]
    mean = sum(scaled) // len(scaled)
    whole_running = 0
    cents_running = 0
    wraps = set()
    for w, c in zip(whole, cents):
        wraps.add("whole_wrap" if whole_running + w >= mod else "whole_no_wrap")
        wraps.add("cents_wrap" if cents_running + c >= 100 else "cents_no_wrap")
        whole_running = (whole_running + w) % mod
        cents_running = (cents_running + c) % 100
    return (
        {"one_digit" if value < 10 else "two_digit" for value in whole},
        {"odd" if value % 2 else "even" for value in scaled},
        wraps,
        {"at_or_below_mean" if value <= mean else "above_mean" for value in scaled},
    )


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Eight signed witnesses covering every reachable branch state."""
    candidates = (-2147483648, 2147483647, *range(200))
    reachable = [set() for _ in range(4)]
    for seed in candidates:
        for level, states in enumerate(_topic_84_branch_states(seed, idx)):
            reachable[level].update(states)
    selected = [-2147483648, 2147483647]
    covered = [set() for _ in range(4)]
    for seed in selected:
        for level, states in enumerate(_topic_84_branch_states(seed, idx)):
            covered[level].update(states)
    while covered != reachable and len(selected) < 8:
        best = max(
            (seed for seed in candidates if seed not in selected),
            key=lambda seed: sum(
                len(states - covered[level])
                for level, states in enumerate(_topic_84_branch_states(seed, idx))
            ),
        )
        selected.append(best)
        for level, states in enumerate(_topic_84_branch_states(best, idx)):
            covered[level].update(states)
    for seed in candidates:
        if len(selected) == 8:
            break
        if seed not in selected:
            selected.append(seed)
    assert covered == reachable
    return tuple(selected)


# --------------------------------------------------------------------------- #
# Shared C snippets (locale-independent formatting helpers).                   #
# --------------------------------------------------------------------------- #
def _whole_cursor_setup(mod, add):
    """C: initialize the bounded whole-part cursor once per entry call."""
    return (
        "    int whole_seed = ((seed %% %d) + %d) %% %d;\n" %
        (mod, mod, mod) +
        "    unsigned whole_cursor = (unsigned)whole_seed + %dU;\n" % add +
        "    while (whole_cursor >= %dU) whole_cursor -= %dU;\n" %
        (mod, mod)
    )


def _money_cursor_setup(mod, add):
    """C: initialize bounded whole/cents cursors once per entry call."""
    return (
        _whole_cursor_setup(mod, add) +
        "    int cents_seed = ((seed %% 100) + 100) %% 100;\n"
        "    unsigned cents_cursor = (unsigned)cents_seed + %dU;\n" % add +
        "    while (cents_cursor >= 100U) cents_cursor -= 100U;\n"
    )


def _emit_whole_to_buf(mod, mul):
    """C: format token i (the whole part, mod < 100 -> 1 or 2 digits) into buf,
    space-separated, locale-independently (ASCII '0'..'9' only)."""
    return (
        "        unsigned whole = whole_cursor;\n"
        "        if (i != 0) buf[pos++] = ' ';\n"
        "        unsigned whole_digit = whole;\n"
        "        unsigned whole_tens = 0U;\n"
        "        while (whole_digit >= 10U) {\n"
        "            whole_digit -= 10U;\n"
        "            ++whole_tens;\n"
        "        }\n"
        "        if (whole >= 10U) {\n"
        "            buf[pos++] = (char)('0' + (int)whole_tens);\n"
        "        }\n"
        "        buf[pos++] = (char)('0' + (int)whole_digit);\n"
        "        whole_cursor += %dU;\n" % mul +
        "        while (whole_cursor >= %dU) whole_cursor -= %dU;\n" %
        (mod, mod)
    )


def _emit_money_to_buf(mod, mul):
    """C: format token i as locale-independent fixed-point "I.FF" into buf,
    space-separated.  Whole in [0, mod) (<= 2 digits), cents always 2 digits,
    radix is the hard-coded ASCII '.' (0x2E)."""
    return (
        "        unsigned whole = whole_cursor;\n"
        "        unsigned cents = cents_cursor;\n"
        "        if (i != 0) buf[pos++] = ' ';\n"
        "        unsigned whole_digit = whole;\n"
        "        unsigned whole_tens = 0U;\n"
        "        while (whole_digit >= 10U) {\n"
        "            whole_digit -= 10U;\n"
        "            ++whole_tens;\n"
        "        }\n"
        "        if (whole >= 10U) {\n"
        "            buf[pos++] = (char)('0' + (int)whole_tens);\n"
        "        }\n"
        "        buf[pos++] = (char)('0' + (int)whole_digit);\n"
        "        buf[pos++] = '.';\n"
        "        unsigned cents_digit = cents;\n"
        "        unsigned cents_tens = 0U;\n"
        "        while (cents_digit >= 10U) {\n"
        "            cents_digit -= 10U;\n"
        "            ++cents_tens;\n"
        "        }\n"
        "        buf[pos++] = (char)('0' + (int)cents_tens);\n"
        "        buf[pos++] = (char)('0' + (int)cents_digit);\n"
        "        whole_cursor += %dU;\n" % mul +
        "        while (whole_cursor >= %dU) whole_cursor -= %dU;\n" %
        (mod, mod) +
        "        cents_cursor += %dU;\n" % mul +
        "        while (cents_cursor >= 100U) cents_cursor -= 100U;\n"
    )


def _decimal_tables(idx, mod, include_hundreds=False):
    """C lookup tables for bounded decimal parsing and fixed-point scaling."""
    tens = ", ".join(str(value * 10) + "U" for value in range(10))
    tables = (
        "static const unsigned decimal_tens_%d[10] = {%s};\n" %
        (idx, tens)
    )
    if include_hundreds:
        hundreds = ", ".join(
            str(value * 100) + "U" for value in range(mod))
        tables += (
            "static const unsigned decimal_hundreds_%d[%d] = {%s};\n" %
            (idx, mod, hundreds)
        )
    return tables + "\n"


# --------------------------------------------------------------------------- #
# Level 0 -- compact baseline: format ints, parse, sum mod `mod`.             #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mul, add, mod):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_84(seed, idx, 0) for seed in seeds]

    code = (
        "#include <stddef.h>\n\n"
        + _decimal_tables(idx, mod) +
        "/* Locale-independent decimal integer scan: digits are the explicit\n"
        "   range '0'..'9' (never isdigit() under the active locale).  Advances\n"
        "   *p past the consumed digits. */\n"
        "static unsigned parse_uint_%d(const char **p) {\n" % idx +
        "    unsigned v = 0U;\n"
        "    while (**p >= '0' && **p <= '9') {\n"
        "        unsigned digit = (unsigned)(**p - '0');\n"
        "        if (v >= 10U) return v;\n"
        "        v = decimal_tens_%d[v] + digit;\n" % idx +
        "        ++(*p);\n"
        "    }\n"
        "    return v;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    /* Each token <= 2 digits (mod < 100); +1 space +1 NUL per token. */\n"
        "    char buf[%d];\n" % (n * 4 + 1) +
        "    size_t pos = 0;\n"
        + _whole_cursor_setup(mod, add) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_whole_to_buf(mod, mul) +
        "    }\n"
        "    buf[pos] = '\\0';\n"
        "    const char *cur = buf;\n"
        "    unsigned total = 0U;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        unsigned v = parse_uint_%d(&cur);\n" % idx +
        "        if (*cur == ' ') ++cur;\n"
        "        total += v;\n"
        "        while (total >= %dU) total -= %dU;\n" % (mod, mod) +
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d formats %d seed-derived integers, each bounded in [0, %d) by a modular map, into a single "
        "space-separated decimal buffer using only ASCII '0'..'9' (locale-independent formatting -- the "
        "radix and digit set are fixed, never drawn from <locale.h>).  It then re-scans the buffer with a "
        "hand-written integer parser that classifies digits by the explicit range '0'..'9' (not isdigit() "
        "under the active locale, ISO C11 7.11 locale-sensitivity avoided) and accumulates the running sum "
        "reduced modulo %d after every add, so the accumulator stays in [0, %d) and per SEI CERT INT30-C/"
        "INT32-C no signed overflow can occur (no value, no partial sum ever leaves the small range).  The "
        "fixed buffer is sized for the complete worst-case rendering, and distinct seeds yield distinct "
        "modular sums, so the testbench discriminates against any constant-return stub." % (idx, n, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): format %d integers ((seed%%%d)+i*%d+%d)%%%d as a space-separated "
        "decimal string using only ASCII digits (no locale facilities, no strtol/atof), parse it back with "
        "a hand-written scanner, and return the running sum reduced modulo %d." % (fn, n, mod, mul, add, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- fixed-point "I.FF" + filter pass (keep odd scaled, sum mod*100). #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mul, add, mod):
    cap = mod * 100
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_84(seed, idx, 1) for seed in seeds]

    code = (
        "#include <stddef.h>\n\n"
        + _decimal_tables(idx, mod, include_hundreds=True) +
        "/* Locale-independent fixed-point scan of \"I.FF\": parse the integer\n"
        "   part, the hard-coded ASCII '.' radix, then up to two fractional\n"
        "   digits; generated input always supplies exactly two.\n"
        "   Digits are classified by the explicit '0'..'9' range. */\n"
        "static unsigned parse_money_%d(const char **p) {\n" % idx +
        "    unsigned whole = 0U;\n"
        "    while (**p >= '0' && **p <= '9') {\n"
        "        unsigned digit = (unsigned)(**p - '0');\n"
        "        if (whole >= 10U) return whole;\n"
        "        whole = decimal_tens_%d[whole] + digit;\n" % idx +
        "        ++(*p);\n"
        "    }\n"
        "    unsigned cents = 0U;\n"
        "    if (**p == '.') {\n"
        "        ++(*p);\n"
        "        for (unsigned k = 0U; k < 2U && **p >= '0' && **p <= '9'; ++k) {\n"
        "            unsigned digit = (unsigned)(**p - '0');\n"
        "            cents = decimal_tens_%d[cents] + digit;\n" % idx +
        "            ++(*p);\n"
        "        }\n"
        "    }\n"
        "    if (whole >= %dU) return cents;\n" % mod +
        "    return decimal_hundreds_%d[whole] + cents;\n" % idx +
        "}\n\n"
        "/* Filter predicate: keep a scaled value iff it is odd. */\n"
        "static int keep_%d(unsigned scaled) {\n" % idx +
        "    return (scaled & 1U) != 0U;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    /* Each token \"I.FF\" <= 5 chars; +1 space +1 NUL per token. */\n"
        "    char buf[%d];\n" % (n * 7 + 1) +
        "    unsigned scaled[%d];\n" % n +
        "    size_t pos = 0;\n"
        + _money_cursor_setup(mod, add) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_money_to_buf(mod, mul) +
        "    }\n"
        "    buf[pos] = '\\0';\n"
        "    /* Stage 1: parse each fixed-point token into a scaled integer. */\n"
        "    const char *cur = buf;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        scaled[i] = parse_money_%d(&cur);\n" % idx +
        "        if (*cur == ' ') ++cur;\n"
        "    }\n"
        "    /* Stage 2: filter pass -- sum only the odd scaled values, mod %d. */\n" % cap +
        "    unsigned total = 0U;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (keep_%d(scaled[i])) {\n" % idx +
        "            total += scaled[i];\n"
        "            while (total >= %dU) total -= %dU;\n" % (cap, cap) +
        "        }\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d formats %d locale-independent fixed-point tokens \"I.FF\" (whole part in [0, %d), cents in "
        "[0, 100), radix the hard-coded ASCII '.' 0x2E, digits the explicit '0'..'9' range -- no <locale.h>, "
        "no strtol/atof) into a space-separated buffer, then runs a two-stage pipeline.  Stage 1 scans each "
        "token into a scaled integer (whole*100 + cents); since whole < %d and cents < 100, the scaled value "
        "is bounded below %d, so per SEI CERT INT30-C/INT32-C the multiply-by-100 and add cannot overflow.  "
        "Stage 2 is a filter traversal that sums only the odd scaled values, reducing modulo %d after each "
        "add so the accumulator stays in [0, %d).  Both fixed arrays are sized for their complete bounded "
        "domains, and distinct seeds yield distinct filtered sums, so the testbench discriminates against any "
        "constant-return stub.  Fixed-point arithmetic per ISO C11 6.5.5 multiplicative operators." %
        (idx, n, mod, mod, cap, cap, cap)
    )
    instruction = (
        "Implement int %s(int seed): format %d locale-independent fixed-point tokens \"I.FF\" (whole "
        "((seed%%%d)+i*%d+%d)%%%d, cents ((seed%%100)+i*%d+%d)%%100) as a space-separated string with the "
        "ASCII '.' radix, parse each back into a scaled integer (whole*100+cents), keep only the odd scaled "
        "values, and return their sum modulo %d." % (fn, n, mod, mul, add, mod, mul, add, cap)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- struct-array of parsed records + dual accumulator.               #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mul, add, mod):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_84(seed, idx, 2) for seed in seeds]

    code = (
        "#include <stddef.h>\n\n"
        + _decimal_tables(idx, mod, include_hundreds=True) +
        "struct Money_%d {\n" % idx +
        "    unsigned whole;\n"
        "    unsigned cents;\n"
        "};\n\n"
        "/* Locale-independent fixed-point scan of \"I.FF\" into a record: digits\n"
        "   classified by the explicit '0'..'9' range, radix the hard-coded ASCII\n"
        "   '.', consuming up to two fractional digits; generated input always\n"
        "   supplies exactly two. Advances *p past the token. */\n"
        "static struct Money_%d parse_rec_%d(const char **p) {\n" % (idx, idx) +
        "    struct Money_%d m;\n" % idx +
        "    m.whole = 0U;\n"
        "    m.cents = 0U;\n"
        "    while (**p >= '0' && **p <= '9') {\n"
        "        unsigned digit = (unsigned)(**p - '0');\n"
        "        if (m.whole >= 10U) return m;\n"
        "        m.whole = decimal_tens_%d[m.whole] + digit;\n" % idx +
        "        ++(*p);\n"
        "    }\n"
        "    if (**p == '.') {\n"
        "        ++(*p);\n"
        "        for (unsigned k = 0U; k < 2U && **p >= '0' && **p <= '9'; ++k) {\n"
        "            unsigned digit = (unsigned)(**p - '0');\n"
        "            m.cents = decimal_tens_%d[m.cents] + digit;\n" % idx +
        "            ++(*p);\n"
        "        }\n"
        "    }\n"
        "    return m;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    char buf[%d];\n" % (n * 7 + 1) +
        "    struct Money_%d recs[%d];\n" % (idx, n) +
        "    size_t pos = 0;\n"
        + _money_cursor_setup(mod, add) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_money_to_buf(mod, mul) +
        "    }\n"
        "    buf[pos] = '\\0';\n"
        "    /* Parse each token into a Money record. */\n"
        "    const char *cur = buf;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        recs[i] = parse_rec_%d(&cur);\n" % idx +
        "        if (*cur == ' ') ++cur;\n"
        "    }\n"
        "    /* Fold TWO quantities: the whole-part sum (mod %d) and the cents\n" % mod +
        "       sum (mod 100), then combine into a single scaled scalar. */\n"
        "    unsigned whole_sum = 0U;\n"
        "    unsigned cents_sum = 0U;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        whole_sum += recs[i].whole;\n"
        "        while (whole_sum >= %dU) whole_sum -= %dU;\n" %
        (mod, mod) +
        "        cents_sum += recs[i].cents;\n"
        "        while (cents_sum >= 100U) cents_sum -= 100U;\n"
        "    }\n"
        "    unsigned result = decimal_hundreds_%d[whole_sum] + cents_sum;\n" % idx +
        "    return result;\n"
        "}\n"
    )
    reasoning = (
        "f_%d formats %d locale-independent fixed-point tokens \"I.FF\" (whole in [0, %d), cents in [0, 100), "
        "ASCII '.' radix, explicit '0'..'9' digit classification -- no <locale.h>, no strtol/atof) into a "
        "buffer, then parses each into a `struct Money` record holding the whole and cents parts.  It folds "
        "TWO computed quantities in one pass: the whole-part sum reduced modulo %d (stays in [0, %d)) and the "
        "cents sum reduced modulo 100 (stays in [0, 100)), then combines them as whole_sum*100 + cents_sum.  "
        "Because whole_sum < %d and cents_sum < 100 the combination is bounded below %d, so per SEI CERT "
        "INT30-C/INT32-C the multiply and add cannot overflow. Both fixed arrays cover their complete bounded "
        "domains; ISO C11 6.5.5/6.5.6 arithmetic. Distinct seeds yield distinct combined "
        "scalars, so the testbench discriminates against any constant-return stub." %
        (idx, n, mod, mod, mod, mod, mod * 100)
    )
    instruction = (
        "Implement int %s(int seed): format %d locale-independent fixed-point tokens \"I.FF\" into a "
        "space-separated string, parse each into a struct {whole, cents} record, compute the whole-part sum "
        "modulo %d and the cents sum modulo 100, and return whole_sum*100 + cents_sum." % (fn, n, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- heap linked-list + two passes + recursive accumulator.           #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mul, add, mod):
    cap = mod * 100
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_84(seed, idx, 3) for seed in seeds]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        + _decimal_tables(idx, mod, include_hundreds=True) +
        "struct Node_%d {\n" % idx +
        "    unsigned scaled;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "/* Locale-independent fixed-point scan of \"I.FF\" into a scaled integer\n"
        "   (whole*100 + cents); digits classified by the explicit '0'..'9'\n"
        "   range, radix the hard-coded ASCII '.'. */\n"
        "static unsigned parse_money_%d(const char **p) {\n" % idx +
        "    unsigned whole = 0U;\n"
        "    while (**p >= '0' && **p <= '9') {\n"
        "        unsigned digit = (unsigned)(**p - '0');\n"
        "        if (whole >= 10U) return whole;\n"
        "        whole = decimal_tens_%d[whole] + digit;\n" % idx +
        "        ++(*p);\n"
        "    }\n"
        "    unsigned cents = 0U;\n"
        "    if (**p == '.') {\n"
        "        ++(*p);\n"
        "        for (unsigned k = 0U; k < 2U && **p >= '0' && **p <= '9'; ++k) {\n"
        "            unsigned digit = (unsigned)(**p - '0');\n"
        "            cents = decimal_tens_%d[cents] + digit;\n" % idx +
        "            ++(*p);\n"
        "        }\n"
        "    }\n"
        "    if (whole >= %dU) return cents;\n" % mod +
        "    return decimal_hundreds_%d[whole] + cents;\n" % idx +
        "}\n\n"
        "/* Pass 1: integer mean of the scaled values (0 for an empty list). */\n"
        "static unsigned list_mean_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    unsigned sum = 0U;\n"
        "    unsigned count = 0U;\n"
        "    for (const struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        sum += cur->scaled;\n"
        "        ++count;\n"
        "    }\n"
        "    if (count == 0U) return 0U;\n"
        "    return sum / count;\n"
        "}\n\n"
        "/* Pass 2 (recursive): sum scaled values <= thresh, reduced mod %d. */\n" % cap +
        "static unsigned sum_le_%d(const struct Node_%d *head, unsigned thresh) {\n" % (idx, idx) +
        "    if (head == NULL) return 0U;\n"
        "    unsigned rest = sum_le_%d(head->next, thresh);\n" % idx +
        "    if (head->scaled <= thresh) {\n"
        "        unsigned result = head->scaled + rest;\n"
        "        while (result >= %dU) result -= %dU;\n" % (cap, cap) +
        "        return result;\n"
        "    }\n"
        "    return rest;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    char buf[%d];\n" % (n * 7 + 1) +
        "    size_t pos = 0;\n"
        + _money_cursor_setup(mod, add) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_money_to_buf(mod, mul) +
        "    }\n"
        "    buf[pos] = '\\0';\n"
        "    /* Parse each token and push its scaled value onto a linked list. */\n"
        "    struct Node_%d *nodes = malloc(sizeof(struct Node_%d[%d]));\n" %
        (idx, idx, n) +
        "    if (nodes == NULL) return -1;\n"
        "    struct Node_%d *head = NULL;\n" % idx +
        "    const char *cur = buf;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        unsigned v = parse_money_%d(&cur);\n" % idx +
        "        if (*cur == ' ') ++cur;\n"
        "        nodes[i].scaled = v;\n"
        "        nodes[i].next = head;\n"
        "        head = &nodes[i];\n"
        "    }\n"
        "    unsigned thresh = list_mean_%d(head);\n" % idx +
        "    unsigned total = sum_le_%d(head, thresh);\n" % idx +
        "    free(nodes);\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d formats %d locale-independent fixed-point tokens \"I.FF\" (whole in [0, %d), cents in [0, 100), "
        "ASCII '.' radix, explicit '0'..'9' digit classification -- no <locale.h>, no strtol/atof) into a "
        "buffer, parses each into a scaled integer (whole*100 + cents, bounded below %d so per SEI CERT "
        "INT30-C/INT32-C the multiply-by-100 cannot overflow), and links it in one exact-size node arena. "
        "Two passes follow: pass 1 totals the scaled values (each < %d and at most %d of them, so the "
        "running sum stays well within int range, ISO C11 6.5.6) to derive the integer mean threshold, and a "
        "recursive pass 2 sums every node whose scaled value is at most that threshold, reducing modulo %d "
        "after each add so the accumulator stays in [0, %d). The node arena is freed on the normal path and "
        "the OOM path owns nothing per SEI CERT MEM31-C. Distinct seeds yield distinct lists and "
        "thresholds and thus distinct sums, so the testbench discriminates against any constant-return stub." %
        (idx, n, mod, cap, cap, n, cap, cap)
    )
    instruction = (
        "Implement int %s(int seed): format %d locale-independent fixed-point tokens \"I.FF\" into a "
        "space-separated string, parse each into a scaled integer (whole*100+cents) linked in one exact-size "
        "node arena, compute the integer mean, then return the sum modulo %d of all scaled values that are "
        "at most that mean, freeing the arena." % (fn, n, cap)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                  #
# --------------------------------------------------------------------------- #
def _pack(idx, fn, code, reasoning, instruction, seeds, exps):
    assert len(seeds) == 8
    assert len(set(exps)) >= 2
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
        "topic": "Standard Library & Numerics: Locale-independent parsing and formatting",
    }


def gen_topic_84_tests(idx, complexity=0):
    """Signed witnesses spanning digit, parity, wrap, and mean branches."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_84(seed, idx, complexity),
            discriminates_because="locale-independent-seed:%d" % seed,
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_84.gen_tests = gen_topic_84_tests


def _boolean_topic_84_result(seed, idx, complexity):
    """Mirror C ``_Bool`` conversion of the final parsed aggregate."""
    return int(_oracle_topic_84(seed, idx, complexity) != 0)


def _narrow_topic_84_result_to_bool(source, complexity):
    """Narrow only the selected tier's entry-function result."""
    tier = max(0, min(int(complexity), 3))
    expression = "result" if tier == 2 else "total"
    needle = "    return %s;\n" % expression
    if source.count(needle) != 1:
        raise ValueError("topic-84 final aggregate return is not unique")
    return source.replace(
        needle,
        "    return (int)(_Bool)(%s);\n" % expression,
        1,
    )


def gen_topic_84_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for locale-independent decimal folds."""
    from mutation_library import (
        FamilyContext, gen_via_mutation_lib, scale_entry_return_expressions,
    )

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_84(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_84(seed, idx, complexity),
            sample_inputs=seeds,
            code_mutation_hooks={
                "wrong_arithmetic_op": lambda code: scale_entry_return_expressions(
                    code, "f_%d" % idx),
                "type_unsafe_cast": lambda code: (
                    _narrow_topic_84_result_to_bool(code, complexity)),
            },
            oracle_mutation_hooks={
                "type_unsafe_cast": lambda seed: (
                    _boolean_topic_84_result(seed, idx, complexity)),
            },
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=[
            "off_by_one", "wrong_arithmetic_op", "type_unsafe_cast",
        ],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_84.gen_negatives = gen_topic_84_negatives
