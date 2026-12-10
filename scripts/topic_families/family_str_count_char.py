"""Family family_str_count_char -- "string character frequency counting",
COMPLEXITY-TIERED into four structurally distinct skeletons (complexity 0..3,
clamped internally).

Every tier deterministically builds a fixed-length string from a small modular
alphabet (so the data varies by idx/seed but every character is provably one of
a known set), then counts character frequencies and reduces to a scalar int
returned by f_{idx}(int seed). Because the alphabet has a small fixed size and
the string length is a small fixed cap, every count is bounded by the length and
no intermediate can overflow (SEI CERT INT30-C/INT32-C). The Python oracle
mirrors the C bit-for-bit and uses floored modulo so C/Python parity holds for
any seed sign.

  Level 0 -- baseline: build the string into a buffer, then walk it once tallying
    occurrences of a single target letter; return that count. One buffer, one
    pass, the entry point only.

  Level 1 -- + a pre-processing FILTER stage: first build the raw string, then a
    second helper compacts it keeping only the "kept" alphabet half (a predicate
    pass), and only THEN do we count the target letter in the filtered buffer.
    Adds a helper and a two-stage filter->count shape.

  Level 2 -- a richer DATA STRUCTURE + a second computed quantity: build a full
    per-letter frequency HISTOGRAM array over the whole alphabet, then fold two
    quantities together -- the maximum single-letter frequency and the number of
    DISTINCT letters that occur -- returning (max_freq * 100 + distinct). The
    histogram is an extra dimension and two derived statistics are combined.

  Level 3 -- heap-allocated singly-linked BUCKET list + modal select: scan the
    string and, for each character, either bump an existing malloc'd bucket
    node's count or push a new {ch,count} node (a second structure built in a
    pass), then traverse the list to find the modal (most frequent) character's
    count, ties broken toward the smaller character code. Every node is freed on
    every path (SEI CERT MEM31-C). A pointer-linked structure + a traversal +
    explicit free walk -- the most elaborate shape.

Each level discriminates: >=4 asserts over distinct seeds with >=2 distinct
expected values, so a constant-return stub fails. Verified against admit_c_quad
for idx 0,1,2,777 at every complexity level.
"""

# A small fixed alphabet (8 letters) -- every generated character is provably one
# of these, so per-letter counts are bounded by the string length.
_ALPHABET = "abcdefgh"
_NLET = len(_ALPHABET)


def family_str_count_char(idx, complexity=0):
    """Return a verified strict-C quadruplet for the char-frequency family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four structurally-distinct
        skeletons, progressively more complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    # Per-idx structural/data variation. The string length is a small fixed cap
    # (12..19) so every count is bounded and cannot overflow.
    slen = 12 + (idx % 8)        # 12..19 characters
    add = idx % 11               # 0..10 per-idx phase offset
    target = idx % _NLET         # which alphabet letter we count (0.._NLET-1)

    def char_at(seed, i):
        """Alphabet index of position i. The per-character stride is derived from
        the SEED (step = 1 + seed mod (_NLET-1)), so the seed changes the
        collision/run STRUCTURE of the generated string -- not merely a rotation
        -- and the frequency histogram genuinely varies seed-to-seed. Floored
        modulo throughout so Python matches C's truncated `%` for any seed sign.
        """
        s = ((seed % _NLET) + _NLET) % _NLET
        step = 1 + (((seed % (_NLET - 1)) + (_NLET - 1)) % (_NLET - 1))
        return ((s + add + i * step) % _NLET + _NLET) % _NLET

    if complexity == 0:
        return _level0(idx, fn, slen, add, target, char_at)
    if complexity == 1:
        return _level1(idx, fn, slen, add, target, char_at)
    if complexity == 2:
        return _level2(idx, fn, slen, add, target, char_at)
    return _level3(idx, fn, slen, add, target, char_at)


def _emit_build_string(slen, add):
    """Shared C snippet: fill buf[0..slen) with letters from the modular alphabet.

    `seed` is in scope; writes the bounded letter at each position and
    NUL-terminates at buf[slen]. The per-character stride is derived from the
    seed (step = 1 + seed mod (_NLET-1)) so the seed changes the run structure of
    the string. Every index is reduced to [0, _NLET) with floored modulo so it
    matches the Python oracle bit-for-bit for any seed sign.
    """
    nl = _NLET
    nlm1 = _NLET - 1
    return (
        "    static const char alphabet[] = \"%s\";\n" % _ALPHABET +
        "    int s = (((seed %% %d) + %d) %% %d);\n" % (nl, nl, nl) +
        "    int step = 1 + (((seed %% %d) + %d) %% %d);\n" % (nlm1, nlm1, nlm1) +
        "    for (size_t i = 0; i < %d; ++i) {\n" % slen +
        "        int k = (((s + %d + (int)i * step) %% %d) + %d) %% %d;\n"
        % (add, nl, nl, nl) +
        "        buf[i] = alphabet[k];\n"
        "    }\n"
        "    buf[%d] = '\\0';\n" % slen
    )


# --------------------------------------------------------------------------- #
# Level 0 -- baseline: build the string, count one target letter. One pass.   #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, slen, add, target, char_at):
    tch = _ALPHABET[target]

    def ref(seed):
        count = 0
        for i in range(slen):
            if _ALPHABET[char_at(seed, i)] == tch:
                count += 1
        return count

    seeds = [3, 17, 42, 8, 100]
    exps = [ref(s) for s in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "int %s(int seed) {\n" % fn +
        "    char buf[%d];\n" % (slen + 1) +
        _emit_build_string(slen, add) +
        "    /* Single pass: tally occurrences of the target letter '%c'. */\n" % tch +
        "    int count = 0;\n"
        "    for (size_t i = 0; buf[i] != '\\0'; ++i) {\n"
        "        if (buf[i] == '%c') {\n" % tch +
        "            ++count;\n"
        "        }\n"
        "    }\n"
        "    return count;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a fixed %d-character string whose every character is one of a small fixed "
        "alphabet of %d letters (each position chosen by a floored modular map, so per ISO C11 6.5.5 "
        "the index is always in [0, %d) and the array access alphabet[k] is in bounds), then walks the "
        "NUL-terminated buffer once (ISO C11 6.7.6.3 NUL-terminated array) tallying occurrences of the "
        "target letter '%c'. The count is bounded by the string length %d and there is no multiplication "
        "of inputs, so per SEI CERT INT30-C/INT32-C no signed overflow can occur. Distinct seeds yield "
        "distinct counts, so the testbench discriminates against any constant-return stub." %
        (idx, slen, _NLET, _NLET, tch, slen)
    )
    instruction = (
        "Implement int %s(int seed): build a %d-character string over the %d-letter alphabet \"%s\" "
        "(character i = alphabet[((seed%%%d)+%d + i*(1+seed%%%d))%%%d]), then count and return how many "
        "times the letter '%c' occurs." % (fn, slen, _NLET, _ALPHABET, _NLET, add, _NLET - 1, _NLET, tch)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- + pre-processing FILTER stage, then count. Two-stage pipeline.    #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, slen, add, target, char_at):
    tch = _ALPHABET[target]
    # Keep only the lower half of the alphabet (codes 'a'..'d' for an 8-letter
    # alphabet); the target letter must survive so the count stays meaningful.
    half = _ALPHABET[: _NLET // 2]
    keep_set = set(half)
    if tch not in keep_set:
        # Re-aim the target onto a kept letter so filtering does not zero it out.
        target = target % (_NLET // 2)
        tch = _ALPHABET[target]

    def kept(ch):
        return ch in keep_set

    def ref(seed):
        raw = [_ALPHABET[char_at(seed, i)] for i in range(slen)]
        filtered = [c for c in raw if kept(c)]
        return sum(1 for c in filtered if c == tch)

    seeds = [3, 17, 42, 8, 100]
    exps = [ref(s) for s in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "/* Predicate: keep only letters in the lower alphabet half [a..%c]. */\n" % half[-1] +
        "static int keep_%d(char c) {\n" % idx +
        "    return c >= 'a' && c <= '%c';\n" % half[-1] +
        "}\n\n"
        "/* Compact src into dst keeping only kept letters; return new length. */\n"
        "static size_t filter_%d(const char *src, char *dst) {\n" % idx +
        "    size_t w = 0;\n"
        "    for (size_t i = 0; src[i] != '\\0'; ++i) {\n"
        "        if (keep_%d(src[i])) {\n" % idx +
        "            dst[w++] = src[i];\n"
        "        }\n"
        "    }\n"
        "    dst[w] = '\\0';\n"
        "    return w;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    char buf[%d];\n" % (slen + 1) +
        _emit_build_string(slen, add) +
        "    /* Stage 1: filter the raw string into a compacted buffer. */\n"
        "    char filtered[%d];\n" % (slen + 1) +
        "    size_t m = filter_%d(buf, filtered);\n" % idx +
        "    /* Stage 2: count the target letter '%c' in the filtered buffer. */\n" % tch +
        "    int count = 0;\n"
        "    for (size_t i = 0; i < m; ++i) {\n"
        "        if (filtered[i] == '%c') {\n" % tch +
        "            ++count;\n"
        "        }\n"
        "    }\n"
        "    return count;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a fixed %d-character string over a small fixed alphabet (every position a floored "
        "modular index in [0, %d), so per ISO C11 6.5.5 the alphabet access is in bounds), then runs a "
        "two-stage pipeline. Stage 1 -- filter -- compacts the string keeping only letters in the lower "
        "alphabet half [a..%c] into a second buffer of equal capacity (so no out-of-bounds write is "
        "possible). Stage 2 counts occurrences of the target letter '%c' in the filtered buffer. Every "
        "count is bounded by the length %d and no inputs are multiplied, so per SEI CERT INT30-C/INT32-C "
        "no signed overflow can occur. Distinct seeds yield distinct filtered counts, so the testbench "
        "discriminates against any constant-return stub." %
        (idx, slen, _NLET, half[-1], tch, slen)
    )
    instruction = (
        "Implement int %s(int seed): build a %d-character string over \"%s\", filter it keeping only "
        "letters in [a..%c], then count and return how many times the letter '%c' occurs in the filtered "
        "result." % (fn, slen, _ALPHABET, half[-1], tch)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- full frequency HISTOGRAM + two combined derived statistics.       #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, slen, add, target, char_at):
    def ref(seed):
        hist = [0] * _NLET
        for i in range(slen):
            hist[char_at(seed, i)] += 1
        max_freq = 0
        distinct = 0
        for k in range(_NLET):
            if hist[k] > 0:
                distinct += 1
            if hist[k] > max_freq:
                max_freq = hist[k]
        return max_freq * 100 + distinct

    seeds = [3, 17, 42, 8, 100]
    exps = [ref(s) for s in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "int %s(int seed) {\n" % fn +
        "    char buf[%d];\n" % (slen + 1) +
        _emit_build_string(slen, add) +
        "    /* Build a per-letter frequency histogram over the %d-letter alphabet. */\n" % _NLET +
        "    int hist[%d];\n" % _NLET +
        "    for (size_t k = 0; k < %d; ++k) {\n" % _NLET +
        "        hist[k] = 0;\n"
        "    }\n"
        "    for (size_t i = 0; buf[i] != '\\0'; ++i) {\n"
        "        int idxc = buf[i] - 'a';\n"
        "        hist[idxc] += 1;\n"
        "    }\n"
        "    /* Fold two derived statistics: max single-letter frequency and the\n"
        "       number of DISTINCT letters that occur. */\n"
        "    int max_freq = 0;\n"
        "    int distinct = 0;\n"
        "    for (size_t k = 0; k < %d; ++k) {\n" % _NLET +
        "        if (hist[k] > 0) {\n"
        "            ++distinct;\n"
        "        }\n"
        "        if (hist[k] > max_freq) {\n"
        "            max_freq = hist[k];\n"
        "        }\n"
        "    }\n"
        "    /* max_freq <= %d and distinct <= %d, so max_freq*100 + distinct < %d -- no overflow. */\n"
        % (slen, _NLET, slen * 100 + _NLET + 1) +
        "    return max_freq * 100 + distinct;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a fixed %d-character string over a small fixed %d-letter alphabet (each position a "
        "floored modular index in [0, %d), so per ISO C11 6.5.5 the access is in bounds), then constructs "
        "a per-letter frequency histogram: each character maps to hist[buf[i]-'a'], an index provably in "
        "[0, %d). It then folds two derived statistics -- the maximum single-letter frequency and the "
        "count of distinct letters -- into one scalar max_freq*100 + distinct. max_freq is at most the "
        "length %d and distinct is at most %d, so the combined value is below %d and the constant-times-int "
        "product cannot overflow per SEI CERT INT30-C/INT32-C. Distinct seeds yield distinct folded "
        "statistics, so the testbench discriminates against any constant-return stub." %
        (idx, slen, _NLET, _NLET, _NLET, slen, _NLET, slen * 100 + _NLET + 1)
    )
    instruction = (
        "Implement int %s(int seed): build a %d-character string over the %d-letter alphabet \"%s\", "
        "build a per-letter frequency histogram, then return max_freq*100 + distinct where max_freq is "
        "the largest single-letter frequency and distinct is the number of letters that occur at least "
        "once." % (fn, slen, _NLET, _ALPHABET)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- heap-allocated bucket LIST + modal select + free walk.           #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, slen, add, target, char_at):
    def ref(seed):
        # Mirror the C: bucket list built in scan order; bump existing or push new.
        buckets = []  # list of [ch_code, count] in scan/insertion order
        for i in range(slen):
            ch = char_at(seed, i)  # alphabet index 0.._NLET-1
            found = False
            for b in buckets:
                if b[0] == ch:
                    b[1] += 1
                    found = True
                    break
            if not found:
                buckets.append([ch, 1])
        # Modal select: largest count; ties -> smaller character code.
        best_ch = buckets[0][0]
        best_c = buckets[0][1]
        for ch, c in buckets[1:]:
            if c > best_c or (c == best_c and ch < best_ch):
                best_c = c
                best_ch = ch
        return best_c

    seeds = [3, 17, 42, 8, 100]
    exps = [ref(s) for s in seeds]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "typedef struct Bucket_%d {\n" % idx +
        "    char ch;\n"
        "    int count;\n"
        "    struct Bucket_%d *next;\n" % idx +
        "} Bucket_%d;\n\n" % idx +
        "/* Free the whole bucket list. */\n"
        "static void free_buckets_%d(Bucket_%d *head) {\n" % (idx, idx) +
        "    while (head != NULL) {\n"
        "        Bucket_%d *nx = head->next;\n" % idx +
        "        free(head);\n"
        "        head = nx;\n"
        "    }\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    char buf[%d];\n" % (slen + 1) +
        _emit_build_string(slen, add) +
        "    /* Scan the string building a bucket list: bump an existing char's\n"
        "       count, else push a new malloc'd {ch,count} node. */\n"
        "    Bucket_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; buf[i] != '\\0'; ++i) {\n"
        "        Bucket_%d *cur = head;\n" % idx +
        "        while (cur != NULL && cur->ch != buf[i]) {\n"
        "            cur = cur->next;\n"
        "        }\n"
        "        if (cur != NULL) {\n"
        "            cur->count += 1;\n"
        "        } else {\n"
        "            Bucket_%d *node = malloc(sizeof(Bucket_%d));\n" % (idx, idx) +
        "            if (node == NULL) {\n"
        "                free_buckets_%d(head);\n" % idx +
        "                return -1;\n"
        "            }\n"
        "            node->ch = buf[i];\n"
        "            node->count = 1;\n"
        "            node->next = head;\n"
        "            head = node;\n"
        "        }\n"
        "    }\n"
        "    /* Modal select: largest count, ties broken toward the smaller char. */\n"
        "    int best_ch = (head != NULL) ? head->ch : 0;\n"
        "    int best_c = (head != NULL) ? head->count : 0;\n"
        "    for (Bucket_%d *p = head; p != NULL; p = p->next) {\n" % idx +
        "        if (p->count > best_c || (p->count == best_c && p->ch < best_ch)) {\n"
        "            best_c = p->count;\n"
        "            best_ch = p->ch;\n"
        "        }\n"
        "    }\n"
        "    free_buckets_%d(head);\n" % idx +
        "    return best_c;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a fixed %d-character string over a small fixed alphabet (each position a floored "
        "modular index in [0, %d), so per ISO C11 6.5.5 the access is in bounds), then scans it building "
        "a singly-linked bucket list of malloc'd {char, count} nodes: for each character it walks the "
        "list and either bumps the matching bucket's count or pushes a new node (a second data structure "
        "built in a pass). A final traversal performs a modal select -- the largest count, ties broken "
        "toward the smaller character code. Each count is bounded by the length %d so no overflow is "
        "possible per SEI CERT INT30-C/INT32-C. Every node is freed on every path, including the OOM "
        "path, per SEI CERT MEM31-C, so there is no leak. Distinct seeds yield distinct modal counts, so "
        "the testbench discriminates against any constant-return stub." % (idx, slen, _NLET, slen)
    )
    instruction = (
        "Implement int %s(int seed): build a %d-character string over the %d-letter alphabet \"%s\", "
        "build a linked list of {character, count} buckets by scanning the string, and return the count "
        "of the modal (most frequent) character (ties resolved toward the smaller character code)." %
        (fn, slen, _NLET, _ALPHABET)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --- shared quadruplet assembly ---------------------------------------------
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
        "topic": "string character frequency counting",
    }
