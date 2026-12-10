"""Candidate-template family: COMPLEXITY-TIERED safe-parsing-of-untrusted-input.

Topic: String & I/O Safety: Safe parsing of untrusted input (strtol vs atoi).

Four structurally DISTINCT skeletons (not just different constants), selected by
``complexity`` (0..3, clamped). Every tier builds a space-separated decimal
token buffer from the seed (the "untrusted input") and then re-parses it with a
HAND-WRITTEN, strtol-style SAFE parser that -- unlike atoi (ISO C11 7.22.1.2,
which has UB on overflow and cannot signal errors) -- guards every
``v = v*10 + d`` step against signed overflow BEFORE it happens and reports a
sentinel instead of invoking UB. The entry point f_{idx}(int seed) returns a
scalar int.

  complexity 0 -- baseline: build the token buffer, scan it once with the safe
                  parser, return the sum of the successfully-parsed token values.
                  One static helper (safe_parse) + the entry point.

  complexity 1 -- + a pre-processing NORMALIZE pass and a post-parse FILTER pass:
                  first squeeze runs of blanks in the raw buffer (a second
                  helper), then parse, then keep only tokens whose value is not a
                  multiple of 3 and sum (value + index) of the kept ones.

  complexity 2 -- a record array + a SECOND computed quantity: parse each token
                  into a `struct Tok {int val; int ok;}` array, then fold two
                  quantities (running sum of ok values, and a count of tokens
                  that exceed the running mean) into one combined scalar result.

  complexity 3 -- heap linked-list + two passes: parse tokens into malloc'd
                  `struct Node` nodes pushed onto a list, traverse once to derive
                  the integer mean, then a recursive traversal sums nodes whose
                  value is <= the mean. Every node and buffer is freed on all
                  paths.

Every tier is self-complete warning-clean ISO C11 under
``-Wall -Wextra -Werror -pedantic -fanalyzer`` + ASan/UBSan, returns a scalar
int from f_{idx}(int seed), discriminates on seed (>=2 distinct expected values
from a Python oracle that EXACTLY mirrors the C), is F6-overflow-safe (token
values bounded in [0, mod) with mod < ~100, fixed token count, the safe parser
guards each multiply/add against LONG_MAX before it happens), and frees every
malloc. Verified against admit_c_quad for idx 0,1,2,777 at every tier.
"""

# Status sentinels used by the safe parser (kept negative so they never collide
# with the non-negative bounded token values the family actually produces).
_PARSE_EMPTY = -1     # NULL / empty token
_PARSE_JUNK = -2      # no conversion or trailing junk in the token
_PARSE_RANGE = -3     # would overflow long -> reported, never triggered


def family_topic_24(idx, complexity=0):
    """Return a verified strict-C quadruplet for the safe-parsing family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    n, mul, add, mod = _topic_24_params(idx)
    seeds = _SEEDS

    if complexity == 0:
        return _level0(idx, fn, n, mul, add, mod, seeds)
    if complexity == 1:
        return _level1(idx, fn, n, mul, add, mod, seeds)
    if complexity == 2:
        return _level2(idx, fn, n, mul, add, mod, seeds)
    return _level3(idx, fn, n, mul, add, mod, seeds)


_SEEDS = (3, 17, 42, 8)


def _topic_24_params(idx):
    return 5 + (idx % 4), 1 + (idx % 7), idx % 11, 40 + (idx % 30)


def _topic_24_token(seed, position, idx):
    _n, mul, add, mod = _topic_24_params(idx)
    normalized = ((seed % mod) + mod) % mod
    return (normalized + position * mul + add) % mod


def _topic_24_values(seed, idx, double_spaced=False):
    n, _mul, _add, _mod = _topic_24_params(idx)
    separator = "  " if double_spaced else " "
    buffer = separator.join(
        str(_topic_24_token(seed, position, idx)) for position in range(n)
    )
    if double_spaced:
        buffer = _squeeze_blanks(buffer)
    values = []
    cursor = buffer
    for _ in range(n):
        value, cursor = _safe_parse_advance(cursor)
        values.append(value)
    return values


def _oracle_topic_24(seed, idx, complexity=0):
    """Mirror all four parser pipelines from one exact token stream."""
    complexity = max(0, min(int(complexity), 3))
    values = _topic_24_values(seed, idx, double_spaced=(complexity == 1))
    if complexity == 0:
        return sum(value for value in values if value >= 0)
    if complexity == 1:
        return sum(
            value + position
            for position, value in enumerate(values)
            if value >= 0 and value % 3 != 0
        )
    valid = [value for value in values if value >= 0]
    if complexity == 2:
        total = sum(valid)
        mean = total // len(valid) if valid else 0
        above = sum(value > mean for value in valid)
        return total + mean * above
    if not valid:
        return 0
    mean = sum(valid) // len(valid)
    return sum(value for value in valid if value <= mean)


# --------------------------------------------------------------------------- #
# Shared oracle: the EXACT Python mirror of the C safe_parse helper.          #
# --------------------------------------------------------------------------- #
def _safe_parse(s):
    """Mirror of the C safe_parse_{idx}: a strtol-style decimal parser that
    guards each step against signed-long overflow BEFORE performing it.

    Returns the non-negative parsed value, or a negative sentinel
    (_PARSE_EMPTY / _PARSE_JUNK / _PARSE_RANGE). The family only ever feeds it
    well-formed non-negative decimal tokens, but the parser is fully defensive.
    """
    LONG_MAX = 2 ** 63 - 1
    if s is None or s == "":
        return _PARSE_EMPTY
    i = 0
    ln = len(s)
    # Skip leading blanks (space/tab), like strtol's isspace prefix.
    while i < ln and (s[i] == " " or s[i] == "\t"):
        i += 1
    if i >= ln:
        return _PARSE_EMPTY
    # Optional single leading '+' (this family never emits negatives).
    if s[i] == "+":
        i += 1
    start = i
    val = 0
    while i < ln and "0" <= s[i] <= "9":
        d = ord(s[i]) - ord("0")
        # Guard val = val*10 + d against LONG_MAX BEFORE doing it (INT32-C).
        if val > (LONG_MAX - d) // 10:
            return _PARSE_RANGE
        val = val * 10 + d
        i += 1
    if i == start:
        return _PARSE_JUNK  # no digits converted
    if i != ln:
        return _PARSE_JUNK  # trailing junk
    return val


# --------------------------------------------------------------------------- #
# Shared C emitters.                                                          #
# --------------------------------------------------------------------------- #
def _emit_token_to_buf(mod, mul, add):
    """Shared C snippet: write token i (1 or 2 decimal digits, mod < 100) into
    buf, space-separated. Mirrors token_val()."""
    return (
        "        int tok = ((((seed %% %d) + %d) %% %d + (int)i * %d + %d) %% %d);\n" % (mod, mod, mod, mul, add, mod) +
        "        if (i != 0) buf[pos++] = ' ';\n"
        "        if (tok >= 10) buf[pos++] = (char)('0' + tok / 10);\n"
        "        buf[pos++] = (char)('0' + tok % 10);\n"
    )


def _emit_safe_parse(idx):
    """Shared C snippet: the strtol-style overflow-guarded safe parser.

    Parses the maximal decimal token starting at *p, advancing *p past it (and
    past one trailing space). Returns the value or a negative sentinel. Guards
    val = val*10 + d against LONG_MAX BEFORE the operation (no UB ever)."""
    return (
        "/* strtol-style SAFE parser: guards val*10+d against LONG_MAX BEFORE the\n"
        "   op, so unlike atoi (which has UB on overflow) it never invokes UB. */\n"
        "static long safe_parse_%d(const char **p) {\n" % idx +
        "    const char *s = *p;\n"
        "    while (*s == ' ' || *s == '\\t') ++s;\n"
        "    if (*s == '\\0') { *p = s; return %d; }\n" % _PARSE_EMPTY +
        "    if (*s == '+') ++s;\n"
        "    const char *start = s;\n"
        "    long val = 0;\n"
        "    while (*s >= '0' && *s <= '9') {\n"
        "        int d = *s - '0';\n"
        "        if (val > (LONG_MAX - d) / 10) {\n"
        "            while (*s != '\\0' && *s != ' ' && *s != '\\t') ++s;\n"
        "            while (*s == ' ' || *s == '\\t') ++s;\n"
        "            *p = s;\n"
        "            return %d;\n" % _PARSE_RANGE +
        "        }\n"
        "        val = val * 10 + d;\n"
        "        ++s;\n"
        "    }\n"
        "    if (s == start || (*s != '\\0' && *s != ' ' && *s != '\\t')) {\n"
        "        while (*s != '\\0' && *s != ' ' && *s != '\\t') ++s;\n"
        "        while (*s == ' ' || *s == '\\t') ++s;\n"
        "        *p = s;\n"
        "        return %d;\n" % _PARSE_JUNK +
        "    }\n"
        "    if (*s == ' ') ++s;\n"
        "    *p = s;\n"
        "    return val;\n"
        "}\n\n"
    )


# --------------------------------------------------------------------------- #
# Level 0 -- baseline: build buffer, parse once, sum parsed token values.     #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mul, add, mod, seeds):
    exps = [_oracle_topic_24(seed, idx, 0) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n"
        "#include <limits.h>\n\n"
        + _emit_safe_parse(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    /* Each token <= 2 digits (mod < 100); +1 space +1 NUL per token. */\n"
        "    char *buf = malloc(n * 4 + 1);\n"
        "    if (buf == NULL) return -1;\n"
        "    size_t pos = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_token_to_buf(mod, mul, add) +
        "    }\n"
        "    buf[pos] = '\\0';\n"
        "    const char *cur = buf;\n"
        "    int total = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        long v = safe_parse_%d(&cur);\n" % idx +
        "        if (v >= 0) total += (int)v;\n"
        "    }\n"
        "    free(buf);\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a space-separated decimal token buffer of %d tokens, each bounded in [0, %d) by a "
        "modular map (so per SEI CERT INT30-C/INT32-C the values and their capped sum cannot overflow), "
        "then re-scans it with a hand-written strtol-style SAFE parser. Unlike atoi (ISO C11 7.22.1.2), "
        "which has undefined behaviour on overflow and cannot signal errors, the parser guards every "
        "val = val*10 + d against LONG_MAX BEFORE the operation per SEI CERT INT32-C and returns a "
        "negative sentinel rather than ever invoking the overflow; valid tokens are summed. The malloc'd "
        "buffer is freed before return and distinct seeds yield distinct sums, so the testbench "
        "discriminates against any constant-return stub." % (idx, n, mod)
    )
    instruction = (
        "Implement int %s(int seed): build a space-separated decimal token buffer of %d tokens "
        "((seed%%%d)+i*%d+%d)%%%d, then parse each token with a SAFE strtol-style parser (never atoi) "
        "and return the sum of the successfully-parsed token values." % (fn, n, mod, mul, add, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- + NORMALIZE pre-pass and FILTER post-pass.                        #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mul, add, mod, seeds):
    exps = [_oracle_topic_24(seed, idx, 1) for seed in seeds]
    emit_double = (
        "        int tok = ((((seed %% %d) + %d) %% %d + (int)i * %d + %d) %% %d);\n" % (mod, mod, mod, mul, add, mod) +
        "        if (i != 0) { buf[pos++] = ' '; buf[pos++] = ' '; }\n"
        "        if (tok >= 10) buf[pos++] = (char)('0' + tok / 10);\n"
        "        buf[pos++] = (char)('0' + tok % 10);\n"
    )
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n"
        "#include <limits.h>\n\n"
        + _emit_safe_parse(idx) +
        "/* NORMALIZE pre-pass: collapse runs of blanks to a single space in place. */\n"
        "static void squeeze_blanks_%d(char *s) {\n" % idx +
        "    size_t w = 0;\n"
        "    int prev_blank = 0;\n"
        "    for (size_t r = 0; s[r] != '\\0'; ++r) {\n"
        "        int blank = (s[r] == ' ' || s[r] == '\\t');\n"
        "        if (blank) {\n"
        "            if (!prev_blank) { s[w++] = ' '; }\n"
        "            prev_blank = 1;\n"
        "        } else {\n"
        "            s[w++] = s[r];\n"
        "            prev_blank = 0;\n"
        "        }\n"
        "    }\n"
        "    s[w] = '\\0';\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    /* Double-spaced: <=2 digits + 2 spaces + NUL per token. */\n"
        "    char *buf = malloc(n * 5 + 1);\n"
        "    if (buf == NULL) return -1;\n"
        "    size_t pos = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + emit_double +
        "    }\n"
        "    buf[pos] = '\\0';\n"
        "    /* Pre-pass: normalize the untrusted whitespace. */\n"
        "    squeeze_blanks_%d(buf);\n" % idx +
        "    /* Parse each token, then a post-pass filter + transform. */\n"
        "    const char *cur = buf;\n"
        "    int total = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        long v = safe_parse_%d(&cur);\n" % idx +
        "        if (v >= 0 && (v % 3 != 0)) { total += (int)v + (int)i; }\n"
        "    }\n"
        "    free(buf);\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a DOUBLE-spaced decimal token buffer of %d tokens, each bounded in [0, %d) by a "
        "modular map (so per SEI CERT INT30-C/INT32-C no value and no capped sum can overflow), then runs "
        "a two-stage pipeline around a strtol-style SAFE parser. A NORMALIZE pre-pass (squeeze_blanks) "
        "collapses runs of blanks to a single space in place, modelling sanitisation of untrusted "
        "whitespace; the parser then guards every val = val*10 + d against LONG_MAX BEFORE the operation "
        "per SEI CERT INT32-C (unlike atoi, ISO C11 7.22.1.2, whose overflow is UB), and a post-pass "
        "FILTER keeps only tokens whose value is not a multiple of 3, summing (value + index). The "
        "malloc'd buffer is freed before return and distinct seeds yield distinct sums, so the testbench "
        "discriminates against any constant-return stub." % (idx, n, mod)
    )
    instruction = (
        "Implement int %s(int seed): build a double-spaced token buffer of %d tokens "
        "((seed%%%d)+i*%d+%d)%%%d, squeeze its blanks to single spaces, parse with a SAFE strtol-style "
        "parser, then keep tokens whose value is not a multiple of 3 and return the sum of (value + "
        "index) over the kept tokens." % (fn, n, mod, mul, add, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- record array + SECOND computed quantity folded into result.       #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mul, add, mod, seeds):
    exps = [_oracle_topic_24(seed, idx, 2) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n"
        "#include <limits.h>\n\n"
        + _emit_safe_parse(idx) +
        "struct Tok_%d {\n" % idx +
        "    int val;\n"
        "    int ok;\n"
        "};\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    char *buf = malloc(n * 4 + 1);\n"
        "    if (buf == NULL) return -1;\n"
        "    struct Tok_%d *recs = malloc(n * sizeof *recs);\n" % idx +
        "    if (recs == NULL) { free(buf); return -1; }\n"
        "    size_t pos = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_token_to_buf(mod, mul, add) +
        "    }\n"
        "    buf[pos] = '\\0';\n"
        "    /* Parse each token into a record. */\n"
        "    const char *cur = buf;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        long v = safe_parse_%d(&cur);\n" % idx +
        "        recs[i].val = (v >= 0) ? (int)v : 0;\n"
        "        recs[i].ok = (v >= 0) ? 1 : 0;\n"
        "    }\n"
        "    /* Quantity 1: sum and count of the OK tokens. */\n"
        "    int s = 0;\n"
        "    int ok_count = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (recs[i].ok) { s += recs[i].val; ++ok_count; }\n"
        "    }\n"
        "    int mean = (ok_count != 0) ? (s / ok_count) : 0;\n"
        "    /* Quantity 2: how many OK tokens strictly exceed the mean. */\n"
        "    int above = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (recs[i].ok && recs[i].val > mean) ++above;\n"
        "    }\n"
        "    free(recs);\n"
        "    free(buf);\n"
        "    /* Combined scalar: mean (< %d) times above (<= %d) plus the capped sum. */\n" % (mod, n) +
        "    return s + mean * above;\n"
        "}\n"
    )
    reasoning = (
        "f_%d parses %d space-separated decimal tokens (each bounded in [0, %d) by a modular map, so per "
        "SEI CERT INT30-C/INT32-C no value overflows) with a strtol-style SAFE parser -- which, unlike "
        "atoi (ISO C11 7.22.1.2, UB on overflow), guards every val = val*10 + d against LONG_MAX BEFORE "
        "the operation per SEI CERT INT32-C -- into a `struct Tok` record array, then folds TWO computed "
        "quantities into one scalar: quantity 1 is the running sum and count of the OK tokens (sum <= %d "
        "* %d), and quantity 2 counts how many OK tokens strictly exceed the integer mean (at most %d). "
        "The combined result s + mean*above is bounded (mean < %d, above <= %d, so mean*above < %d) and "
        "cannot overflow int. Both malloc'd arrays are freed before return; distinct seeds yield distinct "
        "results so the testbench discriminates against any constant-return stub."
        % (idx, n, mod, n, mod, n, mod, n, mod * n)
    )
    instruction = (
        "Implement int %s(int seed): parse %d space-separated tokens ((seed%%%d)+i*%d+%d)%%%d with a "
        "SAFE strtol-style parser into a struct array, compute the sum of the OK values and the count of "
        "OK values that strictly exceed their integer mean, and return sum + mean*count." %
        (fn, n, mod, mul, add, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- heap linked-list + two passes (mean, then recursive sum<=mean).   #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mul, add, mod, seeds):
    exps = [_oracle_topic_24(seed, idx, 3) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n"
        "#include <limits.h>\n\n"
        + _emit_safe_parse(idx) +
        "struct Node_%d {\n" % idx +
        "    int value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "/* Allocate a node holding value, linked before old head; NULL on OOM. */\n"
        "static struct Node_%d *push_%d(struct Node_%d *head, int value) {\n" % (idx, idx, idx) +
        "    struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "    if (node == NULL) return NULL;\n"
        "    node->value = value;\n"
        "    node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "/* Pass 1: integer mean of the list values (0 for an empty list). */\n"
        "static int list_mean_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    int sum = 0;\n"
        "    int count = 0;\n"
        "    for (const struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        sum += cur->value;\n"
        "        ++count;\n"
        "    }\n"
        "    if (count == 0) return 0;\n"
        "    return sum / count;\n"
        "}\n\n"
        "/* Pass 2 (recursive): sum nodes whose value is <= thresh. */\n"
        "static int sum_le_%d(const struct Node_%d *head, int thresh) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    int rest = sum_le_%d(head->next, thresh);\n" % idx +
        "    if (head->value <= thresh) return head->value + rest;\n"
        "    return rest;\n"
        "}\n\n"
        "static void free_list_%d(struct Node_%d *head) {\n" % (idx, idx) +
        "    while (head != NULL) {\n"
        "        struct Node_%d *tmp = head->next;\n" % idx +
        "        free(head);\n"
        "        head = tmp;\n"
        "    }\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    char *buf = malloc(n * 4 + 1);\n"
        "    if (buf == NULL) return -1;\n"
        "    size_t pos = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_token_to_buf(mod, mul, add) +
        "    }\n"
        "    buf[pos] = '\\0';\n"
        "    /* Parse each token with the SAFE parser and push onto a heap list. */\n"
        "    struct Node_%d *head = NULL;\n" % idx +
        "    const char *cur = buf;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        long v = safe_parse_%d(&cur);\n" % idx +
        "        if (v < 0) continue;\n"
        "        struct Node_%d *next = push_%d(head, (int)v);\n" % (idx, idx) +
        "        if (next == NULL) {\n"
        "            free_list_%d(head);\n" % idx +
        "            free(buf);\n"
        "            return -1;\n"
        "        }\n"
        "        head = next;\n"
        "    }\n"
        "    free(buf);\n"
        "    int thresh = list_mean_%d(head);\n" % idx +
        "    int total = sum_le_%d(head, thresh);\n" % idx +
        "    free_list_%d(head);\n" % idx +
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a space-separated decimal token buffer of %d tokens (each bounded in [0, %d) by a "
        "modular map, so per SEI CERT INT30-C/INT32-C no value, threshold, or capped sum overflows), "
        "parses each with a strtol-style SAFE parser -- which guards every val = val*10 + d against "
        "LONG_MAX BEFORE the operation per SEI CERT INT32-C, unlike atoi (ISO C11 7.22.1.2, UB on "
        "overflow) -- and pushes valid values onto a malloc'd `struct Node` singly-linked list. Two "
        "passes follow: pass 1 totals the values (ISO C11 6.5.6 additive ops) to derive the integer mean "
        "threshold, and a recursive pass 2 sums every node whose value is at most that threshold. Every "
        "node and the buffer are freed on all paths (including OOM) per SEI CERT MEM31-C; distinct seeds "
        "yield distinct lists, thresholds, and sums, so the testbench discriminates against any "
        "constant-return stub." % (idx, n, mod)
    )
    instruction = (
        "Implement int %s(int seed): parse %d space-separated tokens ((seed%%%d)+i*%d+%d)%%%d with a "
        "SAFE strtol-style parser into a singly-linked list, compute the integer mean of the values, then "
        "return the sum of all node values that are at most that mean." % (fn, n, mod, mul, add, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Oracle helpers that mirror the C cursor-advancing safe parser exactly.       #
# --------------------------------------------------------------------------- #
def _safe_parse_advance(p):
    """Mirror of safe_parse_{idx}(&cur): parse the leading token of `p`,
    returning (value_or_sentinel, remaining_string_after_the_token).

    Mirrors the C: skip leading blanks, optional '+', read digits with the
    overflow guard, then consume ONE trailing space. The family only emits
    well-formed non-negative tokens, so this returns the value and advances past
    the token + one space.
    """
    LONG_MAX = 2 ** 63 - 1
    s = p
    i = 0
    ln = len(s)
    while i < ln and (s[i] == " " or s[i] == "\t"):
        i += 1
    if i >= ln:
        return (_PARSE_EMPTY, s[i:])
    if s[i] == "+":
        i += 1
    start = i
    val = 0
    while i < ln and "0" <= s[i] <= "9":
        d = ord(s[i]) - ord("0")
        if val > (LONG_MAX - d) // 10:
            while i < ln and s[i] not in (" ", "\t"):
                i += 1
            while i < ln and s[i] in (" ", "\t"):
                i += 1
            return (_PARSE_RANGE, s[i:])
        val = val * 10 + d
        i += 1
    if i == start or (i < ln and s[i] not in (" ", "\t")):
        while i < ln and s[i] not in (" ", "\t"):
            i += 1
        while i < ln and s[i] in (" ", "\t"):
            i += 1
        return (_PARSE_JUNK, s[i:])
    if i < ln and s[i] == " ":
        i += 1
    return (val, s[i:])


def _squeeze_blanks(s):
    """Mirror of squeeze_blanks_{idx}: collapse runs of blanks to one space."""
    out = []
    prev_blank = False
    for ch in s:
        blank = ch == " " or ch == "\t"
        if blank:
            if not prev_blank:
                out.append(" ")
            prev_blank = True
        else:
            out.append(ch)
            prev_blank = False
    return "".join(out)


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
        "topic": "String & I/O Safety: Safe parsing of untrusted input (strtol vs atoi)",
    }


def gen_topic_24_tests(idx, complexity=0):
    """Spec-derived seeds spanning all safe-parser pipelines."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_24(seed, idx, complexity),
            discriminates_because=f"safe-parser-seed:{seed}",
        )
        for seed in _SEEDS
    ]


family_topic_24.gen_tests = gen_topic_24_tests


def gen_topic_24_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for safe-parser outputs."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    sample_inputs = tuple(_SEEDS)
    positive_quad = family_topic_24(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_24(seed, idx, complexity),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_24.gen_negatives = gen_topic_24_negatives
