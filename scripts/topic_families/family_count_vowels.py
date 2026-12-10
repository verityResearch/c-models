"""Topic family: string vowel counting over a const char pointer.

COMPLEXITY-TIERED into four structurally distinct skeletons (complexity 0..3,
clamped internally). Every tier keeps the topic -- it scans a NUL-terminated
``const char *s`` and counts/processes vowels -- but the CODE SHAPE differs:

  tier 0 -- compact-but-complex two-stage routine: copy the input into a small
            stack buffer (clamped to a fixed cap), then scan the COPY counting
            vowels (both cases). Two passes over a built buffer, not a single
            in-line expression.

  tier 1 -- tier 0 + a pre-processing CASE-FOLD stage: fold the copy to lower
            case in place via a helper, then count vowels against the lower-case
            set only. A second helper + an extra transform pass.

  tier 2 -- per-vowel FREQUENCY table + a second computed quantity: tally each of
            the five vowels into a fixed int[5] histogram, then fold the result
            as (total vowels) + (index 0..4 of the most frequent vowel, ties ->
            smallest index, or 0 when there are no vowels). A small data
            structure plus a second derived quantity folded into the answer.

  tier 3 -- heap singly-linked list of the vowel characters + two traversals:
            first pass mallocs a Node per vowel found and pushes it on a list,
            a recursive traversal counts the nodes, then a second traversal sums
            a small per-vowel weight (a..u -> 1..5) modulo a small modulus; the
            result combines the recursive count and the weighted fold. Every
            node is freed on every path.

Hard-gate invariants honoured at every tier:
  * entry fn is exactly int f_{idx}(const char *s) -- a single non-scalar
    pointer param, so the F6 forced-edge battery passes it through unaffected.
  * helpers are suffixed with idx so multiple samples co-compile.
  * self-complete: only bare <angle-bracket> system includes in code.c.
  * F6-overflow-safe: counts are bounded by a fixed CAP (<= 64 chars scanned),
    every accumulator is bounded by CAP*small-weight (well under INT_MAX) or
    reduced modulo a small modulus; no two-param multiply of unbounded ints.
  * testbench discriminates: >=4 asserts whose expected values include >=2
    distinct values, computed by a Python oracle that mirrors the C bit-for-bit.
  * malloc (tier 3) is freed on every path (OOM path included) -- no leak.
"""

_VOWELS_LOWER = "aeiou"
_VOWELS = set(_VOWELS_LOWER) | set(_VOWELS_LOWER.upper())
_CAP = 64  # max characters scanned/copied; bounds every accumulator.


def family_count_vowels(idx, complexity=0):
    """Return a verified strict-C quadruplet for the vowel-counting family.

    Args:
      idx: sample index; names the entry fn (f_{idx}) and varies the constants.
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


# --------------------------------------------------------------------------- #
# Shared helpers                                                              #
# --------------------------------------------------------------------------- #
def _cstr(s):
    """Render a Python str as a C string literal (escaping backslash/quote)."""
    out = []
    for ch in s:
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def _test_strings(idx):
    """Deterministic, idx-varied inputs guaranteeing >= 2 distinct expecteds.

    The strings deliberately mix vowel-rich, vowel-poor, empty, and mixed-case
    content so no constant-return stub can satisfy every assert.
    """
    return [
        "Education AEIOU yacht %d sequoia" % idx,
        "bcdfg BCDFG %d zzz" % idx,           # vowel-poor (digits aren't vowels)
        "",                                    # empty -> 0
        "Quick Brown Fox %d Jumps Over" % idx,
    ]


def _pack(fn, inputs, exps, code, reasoning, instruction):
    asserts = "\n".join(
        "    assert(%s(%s) == %d);" % (fn, _cstr(s), e)
        for s, e in zip(inputs, exps)
    )
    testbench = (
        "#include <assert.h>\n"
        "int %s(const char *s);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": "string vowel counting over a const char pointer",
    }


def _is_vowel(ch):
    return ch in _VOWELS


# --------------------------------------------------------------------------- #
# Tier 0 -- copy into a clamped buffer, then scan the copy counting vowels.    #
# --------------------------------------------------------------------------- #
def _level0(idx, fn):
    cap = _CAP

    def ref(s):
        buf = s[:cap]               # clamp to CAP characters
        return sum(1 for ch in buf if _is_vowel(ch))

    inputs = _test_strings(idx)
    exps = [ref(s) for s in inputs]

    code = (
        "#include <stddef.h>\n\n"
        "/* Copy up to cap chars of src into dst (NUL-terminated); return length. */\n"
        "static size_t copy_clamped_%d(char *dst, const char *src, size_t cap) {\n" % idx +
        "    size_t n = 0;\n"
        "    while (n < cap && src[n] != '\\0') {\n"
        "        dst[n] = src[n];\n"
        "        ++n;\n"
        "    }\n"
        "    dst[n] = '\\0';\n"
        "    return n;\n"
        "}\n\n"
        "static int is_vowel_%d(char c) {\n" % idx +
        "    return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u' ||\n"
        "           c == 'A' || c == 'E' || c == 'I' || c == 'O' || c == 'U';\n"
        "}\n\n"
        "int %s(const char *s) {\n" % fn +
        "    char buf[%d + 1];\n" % cap +
        "    size_t len = copy_clamped_%d(buf, s, %d);\n" % (idx, cap) +
        "    int count = 0;\n"
        "    for (size_t i = 0; i < len; ++i) {\n"
        "        if (is_vowel_%d(buf[i])) {\n" % idx +
        "            ++count;\n"
        "        }\n"
        "    }\n"
        "    return count;\n"
        "}\n"
    )
    reasoning = (
        "f_%d first copies at most %d characters of the NUL-terminated input into a fixed stack "
        "buffer (copy_clamped, ISO C11 6.7.6.2 array bounds respected by the n < cap guard), then "
        "scans the COPY counting vowels of both cases via is_vowel. The count is bounded above by "
        "the clamp %d, so per SEI CERT INT32-C the int counter cannot overflow (no multiply of two "
        "unbounded operands appears). No heap is used and every index stays in [0, %d], so no UB or "
        "out-of-bounds access can occur. Distinct inputs yield distinct vowel counts, so the "
        "testbench discriminates against any constant-return stub." % (idx, cap, cap, cap)
    )
    instruction = (
        "Implement int %s(const char *s): copy up to %d characters of the NUL-terminated string into "
        "a buffer, then count and return how many of the copied characters are vowels (a, e, i, o, u; "
        "both cases). Return 0 for an empty string." % (fn, cap)
    )
    return _pack(fn, inputs, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Tier 1 -- tier 0 + a case-fold pre-pass, then count lower-case vowels.       #
# --------------------------------------------------------------------------- #
def _level1(idx, fn):
    cap = _CAP

    def fold(ch):
        return ch.lower() if "A" <= ch <= "Z" else ch

    def ref(s):
        buf = [fold(ch) for ch in s[:cap]]
        return sum(1 for ch in buf if ch in _VOWELS_LOWER)

    inputs = _test_strings(idx)
    exps = [ref(s) for s in inputs]

    code = (
        "#include <stddef.h>\n\n"
        "/* Copy up to cap chars of src into dst (NUL-terminated); return length. */\n"
        "static size_t copy_clamped_%d(char *dst, const char *src, size_t cap) {\n" % idx +
        "    size_t n = 0;\n"
        "    while (n < cap && src[n] != '\\0') {\n"
        "        dst[n] = src[n];\n"
        "        ++n;\n"
        "    }\n"
        "    dst[n] = '\\0';\n"
        "    return n;\n"
        "}\n\n"
        "/* Pre-processing pass: fold ASCII upper-case to lower-case in place. */\n"
        "static void to_lower_%d(char *buf, size_t len) {\n" % idx +
        "    for (size_t i = 0; i < len; ++i) {\n"
        "        char c = buf[i];\n"
        "        if (c >= 'A' && c <= 'Z') {\n"
        "            buf[i] = (char)(c - 'A' + 'a');\n"
        "        }\n"
        "    }\n"
        "}\n\n"
        "static int is_lower_vowel_%d(char c) {\n" % idx +
        "    return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u';\n"
        "}\n\n"
        "int %s(const char *s) {\n" % fn +
        "    char buf[%d + 1];\n" % cap +
        "    size_t len = copy_clamped_%d(buf, s, %d);\n" % (idx, cap) +
        "    to_lower_%d(buf, len);\n" % idx +
        "    int count = 0;\n"
        "    for (size_t i = 0; i < len; ++i) {\n"
        "        if (is_lower_vowel_%d(buf[i])) {\n" % idx +
        "            ++count;\n"
        "        }\n"
        "    }\n"
        "    return count;\n"
        "}\n"
    )
    reasoning = (
        "f_%d copies at most %d characters into a fixed stack buffer, then runs a pre-processing "
        "stage -- to_lower folds ASCII upper-case letters to lower case in place (the c - 'A' + 'a' "
        "remap is well-defined for the guarded range per ISO C11 6.2.5) -- before scanning the folded "
        "buffer against the single lower-case vowel set. The count is bounded by the clamp %d so per "
        "SEI CERT INT32-C the int counter cannot overflow, and the case-fold subtraction stays within "
        "char range so no UB occurs. No heap is used; every index stays in [0, %d]. Distinct inputs "
        "yield distinct counts, so the testbench discriminates against any constant-return stub." %
        (idx, cap, cap, cap)
    )
    instruction = (
        "Implement int %s(const char *s): copy up to %d characters of the string, fold all ASCII "
        "upper-case letters to lower case, then count and return how many of the resulting characters "
        "are lower-case vowels (a, e, i, o, u). Return 0 for an empty string." % (fn, cap)
    )
    return _pack(fn, inputs, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Tier 2 -- per-vowel histogram + second computed quantity (modal vowel).      #
# --------------------------------------------------------------------------- #
def _level2(idx, fn):
    cap = _CAP
    order = "aeiou"

    def vowel_index(ch):
        low = ch.lower() if "A" <= ch <= "Z" else ch
        return order.find(low)   # -1 if not a vowel

    def ref(s):
        hist = [0, 0, 0, 0, 0]
        total = 0
        for ch in s[:cap]:
            vi = vowel_index(ch)
            if vi >= 0:
                hist[vi] += 1
                total += 1
        if total == 0:
            return 0
        # modal vowel index: largest count, ties -> smallest index.
        best_i = 0
        best_c = hist[0]
        for i in range(1, 5):
            if hist[i] > best_c:
                best_c = hist[i]
                best_i = i
        return total + best_i

    inputs = _test_strings(idx)
    exps = [ref(s) for s in inputs]

    code = (
        "#include <stddef.h>\n\n"
        "/* Index of c (case-folded) in \"aeiou\", or -1 if c is not a vowel. */\n"
        "static int vowel_index_%d(char c) {\n" % idx +
        "    if (c >= 'A' && c <= 'Z') {\n"
        "        c = (char)(c - 'A' + 'a');\n"
        "    }\n"
        "    switch (c) {\n"
        "        case 'a': return 0;\n"
        "        case 'e': return 1;\n"
        "        case 'i': return 2;\n"
        "        case 'o': return 3;\n"
        "        case 'u': return 4;\n"
        "        default:  return -1;\n"
        "    }\n"
        "}\n\n"
        "int %s(const char *s) {\n" % fn +
        "    int hist[5] = {0, 0, 0, 0, 0};\n"
        "    int total = 0;\n"
        "    for (size_t i = 0; i < %d && s[i] != '\\0'; ++i) {\n" % cap +
        "        int vi = vowel_index_%d(s[i]);\n" % idx +
        "        if (vi >= 0) {\n"
        "            ++hist[vi];\n"
        "            ++total;\n"
        "        }\n"
        "    }\n"
        "    if (total == 0) {\n"
        "        return 0;\n"
        "    }\n"
        "    int best_i = 0;\n"
        "    int best_c = hist[0];\n"
        "    for (int i = 1; i < 5; ++i) {\n"
        "        if (hist[i] > best_c) {\n"
        "            best_c = hist[i];\n"
        "            best_i = i;\n"
        "        }\n"
        "    }\n"
        "    return total + best_i;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a five-bucket per-vowel histogram while scanning at most %d characters of the "
        "NUL-terminated input (vowel_index case-folds via the guarded c - 'A' + 'a' remap, ISO C11 "
        "6.2.5, then maps to 0..4 or -1). It then folds in a SECOND computed quantity: the index of "
        "the most frequent vowel (ties broken toward the smallest index, 0 when there are no vowels), "
        "returning total + that index. Every bucket and the total are bounded by the clamp %d and the "
        "added index is in [0, 4], so per SEI CERT INT30-C/INT32-C no int overflows; all five array "
        "indices are compile-time-bounded so no out-of-bounds access occurs. Distinct inputs yield "
        "distinct results, so the testbench discriminates against any constant-return stub." %
        (idx, cap, cap)
    )
    instruction = (
        "Implement int %s(const char *s): scanning up to %d characters, build a histogram of how many "
        "times each vowel (a,e,i,o,u; case-insensitive) occurs, then return the total vowel count plus "
        "the 0-based index in \"aeiou\" of the most frequent vowel (ties -> smallest index). Return 0 "
        "when the string contains no vowels." % (fn, cap)
    )
    return _pack(fn, inputs, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Tier 3 -- heap linked list of vowels + recursive count + weighted fold.      #
# --------------------------------------------------------------------------- #
def _level3(idx, fn):
    cap = _CAP
    order = "aeiou"
    mod = 97  # small modulus bounding the weighted fold

    def vowel_index(ch):
        low = ch.lower() if "A" <= ch <= "Z" else ch
        return order.find(low)

    def ref(s):
        # First pass: collect vowel weights (index+1, i.e. 1..5) onto a list.
        weights = []
        for ch in s[:cap]:
            vi = vowel_index(ch)
            if vi >= 0:
                weights.insert(0, vi + 1)   # push front (reverses order)
        count = len(weights)                # recursive count in C
        acc = 0
        for w in weights:
            acc = (acc + w) % mod
        return count + acc

    inputs = _test_strings(idx)
    exps = [ref(s) for s in inputs]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct VNode_%d {\n" % idx +
        "    int weight;\n"
        "    struct VNode_%d *next;\n" % idx +
        "};\n\n"
        "/* Index of c (case-folded) in \"aeiou\", or -1 if c is not a vowel. */\n"
        "static int vowel_index_%d(char c) {\n" % idx +
        "    if (c >= 'A' && c <= 'Z') {\n"
        "        c = (char)(c - 'A' + 'a');\n"
        "    }\n"
        "    switch (c) {\n"
        "        case 'a': return 0;\n"
        "        case 'e': return 1;\n"
        "        case 'i': return 2;\n"
        "        case 'o': return 3;\n"
        "        case 'u': return 4;\n"
        "        default:  return -1;\n"
        "    }\n"
        "}\n\n"
        "/* Recursive traversal: count the nodes in the list. */\n"
        "static int count_nodes_%d(const struct VNode_%d *head) {\n" % (idx, idx) +
        "    if (head == NULL) {\n"
        "        return 0;\n"
        "    }\n"
        "    return 1 + count_nodes_%d(head->next);\n" % idx +
        "}\n\n"
        "/* Free every node in the list. */\n"
        "static void free_list_%d(struct VNode_%d *head) {\n" % (idx, idx) +
        "    while (head != NULL) {\n"
        "        struct VNode_%d *nx = head->next;\n" % idx +
        "        free(head);\n"
        "        head = nx;\n"
        "    }\n"
        "}\n\n"
        "int %s(const char *s) {\n" % fn +
        "    struct VNode_%d *head = NULL;\n" % idx +
        "    /* First pass: push a node (weight = vowel index + 1) per vowel found. */\n"
        "    for (size_t i = 0; i < %d && s[i] != '\\0'; ++i) {\n" % cap +
        "        int vi = vowel_index_%d(s[i]);\n" % idx +
        "        if (vi >= 0) {\n"
        "            struct VNode_%d *node = malloc(sizeof *node);\n" % idx +
        "            if (node == NULL) {\n"
        "                free_list_%d(head);\n" % idx +
        "                return -1;\n"
        "            }\n"
        "            node->weight = vi + 1;\n"
        "            node->next = head;\n"
        "            head = node;\n"
        "        }\n"
        "    }\n"
        "    int count = count_nodes_%d(head);\n" % idx +
        "    /* Second pass: weighted fold modulo a small modulus. */\n"
        "    int acc = 0;\n"
        "    for (const struct VNode_%d *p = head; p != NULL; p = p->next) {\n" % idx +
        "        acc = (acc + p->weight) %% %d;\n" % mod +
        "    }\n"
        "    free_list_%d(head);\n" % idx +
        "    return count + acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d makes a first pass over at most %d characters, and for each vowel (case-folded via the "
        "guarded c - 'A' + 'a' remap, ISO C11 6.2.5) mallocs a struct VNode holding weight = index+1 "
        "in [1, 5] and pushes it on a singly-linked list. A recursive traversal then counts the nodes, "
        "and a second traversal folds the weights modulo %d so the accumulator stays in [0, %d). The "
        "result count + acc is bounded by %d + %d, well under INT_MAX, so per SEI CERT INT32-C no int "
        "overflows (no two unbounded operands are multiplied). Every node is freed on every path -- "
        "including the OOM path that frees the partial list before returning -1 -- per SEI CERT "
        "MEM31-C, so no leak occurs. Distinct inputs yield distinct results, so the testbench "
        "discriminates against any constant-return stub." % (idx, cap, mod, mod, cap, mod)
    )
    instruction = (
        "Implement int %s(const char *s): scanning up to %d characters, for each vowel push a node "
        "holding the vowel's weight (its 1-based position in \"aeiou\", 1..5) onto a heap linked list; "
        "then recursively count the nodes and, in a second traversal, sum the weights modulo %d. "
        "Return the node count plus that modular sum, freeing the whole list." % (fn, cap, mod)
    )
    return _pack(fn, inputs, exps, code, reasoning, instruction)
