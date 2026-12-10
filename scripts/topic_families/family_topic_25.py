"""Candidate-template family for the strict-C generator.

Topic: "String & I/O Safety: Null-termination guarantees and off-by-one analysis"

COMPLEXITY-TIERED into four structurally distinct skeletons (complexity 0..3,
clamped internally). Every tier is a real exercise of the same safety topic --
bounded, truncating copies into fixed-capacity buffers that ALWAYS write a
terminating '\\0' (the null-termination guarantee) with a loop bound of cap-1
(the off-by-one analysis) -- but the surrounding structure grows tier by tier:

  tier 0 -- baseline: a strlcpy-style bounded copy of a generated source string
    into a fixed cap-byte buffer, copying at most cap-1 bytes, always writing the
    terminator, then return the stored length (min(len(src), cap-1)). One helper
    + the entry point; single forward pass.

  tier 1 -- + a pre-processing FILTER stage: first squeeze the source through a
    bounded sanitizer that drops a class of bytes (vowel-class chars) into a
    second fixed buffer (still off-by-one-bounded + NUL-terminated), THEN do the
    strlcpy-style copy on the sanitized string. Two composed bounded-copy stages.

  tier 2 -- richer data structure + a second computed quantity: split the source
    on a delimiter into a small fixed array of bounded, NUL-terminated token
    buffers (each copy itself off-by-one-safe), then fold a scalar that combines
    the token count and the summed (capped) token lengths. A token record array
    and a two-quantity result absent at the lower tiers.

  tier 3 -- heap / singly-linked-list variant: for each delimited token, malloc a
    node holding a heap-allocated, bounded, NUL-terminated copy of the token,
    push it onto a list, then traverse the list summing a positional fold of the
    stored lengths; every malloc is freed on every path. The most elaborate
    skeleton (pointer-linked structure, heap copies, explicit free walk).

Every tier is self-complete warning-clean ISO C11 using only bare-angle-bracket
system includes, returns a SCALAR int from f_{idx}(int seed), discriminates on
seed (>=3 asserts, >=2 distinct expected values from a Python oracle that EXACTLY
mirrors the C byte-for-byte), and is F6-overflow-safe: the source bytes come from
a bounded modular map (printable ASCII), all lengths are capped by small fixed
buffer sizes, and the only accumulations are bounded sums of those small capped
lengths, so no intermediate can overflow. No malloc is ever leaked.
"""


def family_topic_25(idx, complexity=0):
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    cap, src_len, step, base, span, lo = _topic_25_params(idx)
    seeds = _SEEDS

    if complexity == 0:
        return _level0(idx, fn, cap, src_len, step, base, span, lo, seeds)
    if complexity == 1:
        return _level1(idx, fn, cap, src_len, step, base, span, lo, seeds)
    if complexity == 2:
        return _level2(idx, fn, cap, src_len, step, base, span, lo, seeds)
    return _level3(idx, fn, cap, src_len, step, base, span, lo, seeds)


_SEEDS = (3, 17, 42, 8, 100)
_VOWELS = frozenset(b"aeiouAEIOU")


def _topic_25_params(idx):
    """Return constants shared by source rendering and the exact oracle."""
    cap = 6 + (idx % 10)
    src_len = 10 + (idx % 8)
    step = 1 + (idx % 5)
    base = idx % 7
    # Printable ASCII A..z includes both vowel classes used by tier 1.
    span = 58
    lo = 65
    return cap, src_len, step, base, span, lo


def _topic_25_source(seed, idx):
    """Return bytes visible before the seed-selected early NUL."""
    _cap, src_len, step, base, span, lo = _topic_25_params(idx)
    normalized = ((seed % span) + span) % span
    effective_len = ((seed % src_len) + src_len) % src_len
    return [
        lo + ((normalized + i * step + base) % span)
        for i in range(effective_len)
    ]


def _topic_25_token_lengths(seed, idx):
    cap, _src_len, _step, _base, span, lo = _topic_25_params(idx)
    source = _topic_25_source(seed, idx)
    delimiter = lo + (idx % span)
    lengths = []
    start = 0
    for position in range(len(source) + 1):
        is_nul = position == len(source)
        is_delimiter = not is_nul and source[position] == delimiter
        if is_delimiter or is_nul:
            if len(lengths) < 6:
                lengths.append(min(position - start, cap - 1))
            start = position + 1
            if is_nul:
                break
    return lengths


def _oracle_topic_25(seed, idx, complexity=0):
    """Mirror all four bounded-string transforms exactly."""
    complexity = max(0, min(int(complexity), 3))
    cap, _src_len, _step, _base, _span, _lo = _topic_25_params(idx)
    source = _topic_25_source(seed, idx)
    if complexity == 0:
        return min(len(source), cap - 1)
    if complexity == 1:
        survivors = [byte for byte in source if byte not in _VOWELS]
        return min(len(survivors), cap - 1)
    lengths = _topic_25_token_lengths(seed, idx)
    if complexity == 2:
        return len(lengths) * 100 + sum(lengths)
    return sum(
        length * position
        for position, length in enumerate(reversed(lengths), start=1)
    )


# Shared C snippet: fill src with the generated bytes, then place the same
# seed-dependent early NUL modeled by _topic_25_source.
def _emit_gen_src(span, lo, step, base, src_len):
    return (
        "    for (size_t i = 0; i < %d; ++i) {\n" % src_len +
        "        int s = ((seed %% %d) + %d) %% %d;\n" % (span, span, span) +
        "        int b = (s + (int)i * %d + %d) %% %d;\n" % (step, base, span) +
        "        src[i] = (char)(%d + b);\n" % lo +
        "    }\n"
        "    src[%d] = '\\0';\n" % src_len +
        "    size_t eff = (size_t)(((seed %% %d) + %d) %% %d);\n" % (src_len, src_len, src_len) +
        "    src[eff] = '\\0';\n"
    )


# --------------------------------------------------------------------------- #
# tier 0 -- baseline strlcpy-style bounded copy; return stored length.        #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, cap, src_len, step, base, span, lo, seeds):
    max_store = cap - 1
    exps = [_oracle_topic_25(seed, idx, 0) for seed in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "/* strlcpy-style bounded copy: at most cap-1 bytes, always NUL-terminate.\n"
        "   Returns the stored length (== strlen of the destination). */\n"
        "static size_t bcopy_%d(char *dst, size_t cap, const char *src) {\n" % idx +
        "    size_t i = 0;\n"
        "    while (i + 1 < cap && src[i] != '\\0') {\n"
        "        dst[i] = src[i];\n"
        "        ++i;\n"
        "    }\n"
        "    dst[i] = '\\0';\n"
        "    return i;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    char src[%d];\n" % (src_len + 1) +
        _emit_gen_src(span, lo, step, base, src_len) +
        "    char dst[%d];\n" % cap +
        "    size_t stored = bcopy_%d(dst, sizeof dst, src);\n" % idx +
        "    return (int)stored;\n"
        "}\n"
    )

    reasoning = (
        "f_%d generates a %d-byte printable source string from the seed via a bounded modular map "
        "(each byte in [%d, %d), so per SEI CERT INT30-C/INT32-C no value overflows) and copies it "
        "into a fixed %d-byte buffer with a strlcpy-style routine. The copy loop is bounded by "
        "i + 1 < cap so it writes at most cap-1 = %d payload bytes, reserving the final slot for the "
        "terminating null character written unconditionally after the loop -- this is the off-by-one "
        "analysis (loop bound cap-1, not cap) that guarantees null-termination even on truncation, "
        "per ISO C11 7.24.2.1 (NUL-terminated byte strings) and SEI CERT STR31-C (sufficient storage "
        "for the data plus the terminator). The returned stored length is min(strlen(src), cap-1), a "
        "small bounded scalar; distinct seeds change where truncation lands so the testbench "
        "discriminates against any constant-return stub." % (idx, src_len, lo, lo + span, cap, max_store)
    )
    instruction = (
        "Implement int %s(int seed): generate a %d-byte printable source string from the seed, then "
        "perform a strlcpy-style bounded copy into a fixed %d-byte buffer (copy at most cap-1 bytes, "
        "always write the terminating '\\0'), and return the number of bytes actually stored "
        "(min(strlen(src), %d))." % (fn, src_len, cap, max_store)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# tier 1 -- pre-processing FILTER (sanitize) stage + bounded copy.            #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, cap, src_len, step, base, span, lo, seeds):
    max_store = cap - 1
    san_cap = src_len + 1  # sanitizer buffer holds at most the whole source + NUL

    exps = [_oracle_topic_25(seed, idx, 1) for seed in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "/* Is c a vowel-class byte (the bytes the sanitizer drops)? */\n"
        "static int is_vowel_%d(char c) {\n" % idx +
        "    switch (c) {\n"
        "        case 'a': case 'e': case 'i': case 'o': case 'u':\n"
        "        case 'A': case 'E': case 'I': case 'O': case 'U':\n"
        "            return 1;\n"
        "        default:\n"
        "            return 0;\n"
        "    }\n"
        "}\n\n"
        "/* Stage 1: copy src into dst dropping vowel-class bytes; at most cap-1\n"
        "   survivors, always NUL-terminated. Returns the survivor count. */\n"
        "static size_t sanitize_%d(char *dst, size_t cap, const char *src) {\n" % idx +
        "    size_t w = 0;\n"
        "    for (size_t i = 0; src[i] != '\\0'; ++i) {\n"
        "        if (w + 1 >= cap) break;\n"
        "        if (!is_vowel_%d(src[i])) {\n" % idx +
        "            dst[w] = src[i];\n"
        "            ++w;\n"
        "        }\n"
        "    }\n"
        "    dst[w] = '\\0';\n"
        "    return w;\n"
        "}\n\n"
        "/* Stage 2: strlcpy-style bounded copy; at most cap-1 bytes, NUL-terminate. */\n"
        "static size_t bcopy_%d(char *dst, size_t cap, const char *src) {\n" % idx +
        "    size_t i = 0;\n"
        "    while (i + 1 < cap && src[i] != '\\0') {\n"
        "        dst[i] = src[i];\n"
        "        ++i;\n"
        "    }\n"
        "    dst[i] = '\\0';\n"
        "    return i;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    char src[%d];\n" % (src_len + 1) +
        _emit_gen_src(span, lo, step, base, src_len) +
        "    char san[%d];\n" % san_cap +
        "    sanitize_%d(san, sizeof san, src);\n" % idx +
        "    char dst[%d];\n" % cap +
        "    size_t stored = bcopy_%d(dst, sizeof dst, san);\n" % idx +
        "    return (int)stored;\n"
        "}\n"
    )

    reasoning = (
        "f_%d generates a %d-byte printable source string from the seed via a bounded modular map "
        "(each byte in [%d, %d), so per SEI CERT INT30-C/INT32-C no value overflows), then runs a "
        "two-stage bounded pipeline. Stage 1 -- sanitize -- copies the source into a fixed buffer "
        "while dropping vowel-class bytes, bounded by w + 1 < cap so it can never overrun and always "
        "writes the terminator (off-by-one analysis, null-termination guarantee). Stage 2 is a "
        "strlcpy-style copy of the sanitized string into a fixed %d-byte buffer with the same cap-1 "
        "loop bound and unconditional terminator, per ISO C11 7.24.2.1 and SEI CERT STR31-C. The "
        "result is the stored length min(survivors, cap-1) = min(., %d), a small bounded scalar; "
        "distinct seeds yield distinct survivor strings so the testbench discriminates against any "
        "constant-return stub." % (idx, src_len, lo, lo + span, cap, max_store)
    )
    instruction = (
        "Implement int %s(int seed): generate a %d-byte printable source string from the seed, "
        "sanitize it by dropping vowel-class bytes into a fixed buffer (off-by-one-bounded, "
        "NUL-terminated), then strlcpy-style copy the sanitized string into a fixed %d-byte buffer "
        "and return the number of bytes stored (min(survivors, %d))." % (fn, src_len, cap, max_store)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# tier 2 -- split into a token array + fold count & summed capped lengths.    #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, cap, src_len, step, base, span, lo, seeds):
    # A delimiter byte that appears in [lo, lo+span): pick one deterministically.
    delim = lo + (idx % span)
    max_tokens = 6
    tok_cap = cap            # each token buffer holds at most tok_cap-1 bytes + NUL

    exps = [_oracle_topic_25(seed, idx, 2) for seed in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "/* strlcpy-style bounded copy of a [start,end) slice of src into dst:\n"
        "   at most cap-1 bytes, always NUL-terminate. Returns the stored length. */\n"
        "static size_t bcopy_slice_%d(char *dst, size_t cap, const char *src,\n" % idx +
        "                              size_t start, size_t end) {\n"
        "    size_t w = 0;\n"
        "    for (size_t i = start; i < end; ++i) {\n"
        "        if (w + 1 >= cap) break;\n"
        "        dst[w] = src[i];\n"
        "        ++w;\n"
        "    }\n"
        "    dst[w] = '\\0';\n"
        "    return w;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    char src[%d];\n" % (src_len + 1) +
        _emit_gen_src(span, lo, step, base, src_len) +
        "    char tokens[%d][%d];\n" % (max_tokens, tok_cap) +
        "    size_t lens[%d];\n" % max_tokens +
        "    size_t count = 0;\n"
        "    size_t start = 0;\n"
        "    /* Split on the delimiter into at most %d bounded, NUL-terminated tokens. */\n" % max_tokens +
        "    for (size_t i = 0; i <= %d; ++i) {\n" % src_len +
        "        if (src[i] == (char)%d || src[i] == '\\0') {\n" % delim +
        "            if (count < %d) {\n" % max_tokens +
        "                lens[count] = bcopy_slice_%d(tokens[count], %d, src, start, i);\n" % (idx, tok_cap) +
        "                ++count;\n"
        "            }\n"
        "            start = i + 1;\n"
        "            if (src[i] == '\\0') break;\n"
        "        }\n"
        "    }\n"
        "    /* Fold two computed quantities: the token count and the summed stored lengths. */\n"
        "    size_t total = 0;\n"
        "    for (size_t t = 0; t < count; ++t) {\n"
        "        total += lens[t];\n"
        "    }\n"
        "    return (int)(count * 100 + total);\n"
        "}\n"
    )

    reasoning = (
        "f_%d generates a %d-byte printable source string from the seed via a bounded modular map "
        "(each byte in [%d, %d), so per SEI CERT INT30-C/INT32-C no byte overflows), then splits it "
        "on a delimiter byte into at most %d tokens. Each token is materialised by a strlcpy-style "
        "slice copy into its own fixed %d-byte buffer, bounded by w + 1 < cap so at most cap-1 bytes "
        "are written and the terminator is always present (off-by-one analysis + null-termination "
        "guarantee, ISO C11 7.24.2.1 / SEI CERT STR31-C). The split scans indices 0..%d and treats "
        "both the delimiter and the trailing '\\0' as token boundaries. The result folds two computed "
        "quantities -- the token count and the sum of the (capped, hence bounded) stored lengths -- "
        "as count*100 + total; with count <= %d and each length < %d the value is a small bounded "
        "scalar that cannot overflow. Distinct seeds yield distinct token shapes so the testbench "
        "discriminates against any constant-return stub." % (
            idx, src_len, lo, lo + span, max_tokens, tok_cap, src_len, max_tokens, tok_cap)
    )
    instruction = (
        "Implement int %s(int seed): generate a %d-byte printable source string from the seed, split "
        "it on a delimiter byte into at most %d bounded, NUL-terminated token buffers (each copy "
        "off-by-one-safe), and return count*100 + (sum of the stored token lengths)." %
        (fn, src_len, max_tokens)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# tier 3 -- heap singly-linked list of bounded NUL-terminated token copies.   #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, cap, src_len, step, base, span, lo, seeds):
    delim = lo + (idx % span)
    max_tokens = 6
    tok_cap = cap            # heap copy holds at most tok_cap-1 bytes + NUL

    exps = [_oracle_topic_25(seed, idx, 3) for seed in seeds]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct SNode_%d {\n" % idx +
        "    char *text;\n"
        "    size_t len;\n"
        "    struct SNode_%d *next;\n" % idx +
        "};\n\n"
        "/* Heap-allocate a NUL-terminated bounded copy of src[start,end) (<= cap-1\n"
        "   bytes). Returns a malloc'd buffer (caller frees) or NULL on OOM. */\n"
        "static char *dup_slice_%d(const char *src, size_t start, size_t end,\n" % idx +
        "                          size_t cap, size_t *out_len) {\n"
        "    char *buf = malloc(cap);\n"
        "    if (buf == NULL) return NULL;\n"
        "    size_t w = 0;\n"
        "    for (size_t i = start; i < end; ++i) {\n"
        "        if (w + 1 >= cap) break;\n"
        "        buf[w] = src[i];\n"
        "        ++w;\n"
        "    }\n"
        "    buf[w] = '\\0';\n"
        "    *out_len = w;\n"
        "    return buf;\n"
        "}\n\n"
        "/* Free the whole list (text buffer then node). */\n"
        "static void free_list_%d(struct SNode_%d *head) {\n" % (idx, idx) +
        "    while (head != NULL) {\n"
        "        struct SNode_%d *nx = head->next;\n" % idx +
        "        free(head->text);\n"
        "        free(head);\n"
        "        head = nx;\n"
        "    }\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    char src[%d];\n" % (src_len + 1) +
        _emit_gen_src(span, lo, step, base, src_len) +
        "    struct SNode_%d *head = NULL;\n" % idx +
        "    size_t count = 0;\n"
        "    size_t start = 0;\n"
        "    /* Split on the delimiter; for each token push a heap copy onto the list. */\n"
        "    for (size_t i = 0; i <= %d; ++i) {\n" % src_len +
        "        if (src[i] == (char)%d || src[i] == '\\0') {\n" % delim +
        "            if (count < %d) {\n" % max_tokens +
        "                size_t tlen = 0;\n"
        "                char *txt = dup_slice_%d(src, start, i, %d, &tlen);\n" % (idx, tok_cap) +
        "                if (txt == NULL) { free_list_%d(head); return -1; }\n" % idx +
        "                struct SNode_%d *node = malloc(sizeof *node);\n" % idx +
        "                if (node == NULL) { free(txt); free_list_%d(head); return -1; }\n" % idx +
        "                node->text = txt;\n"
        "                node->len = tlen;\n"
        "                node->next = head;\n"
        "                head = node;\n"
        "                ++count;\n"
        "            }\n"
        "            start = i + 1;\n"
        "            if (src[i] == '\\0') break;\n"
        "        }\n"
        "    }\n"
        "    /* Positional fold: sum len * (1-based position) over the list from head. */\n"
        "    long total = 0;\n"
        "    size_t pos = 0;\n"
        "    for (struct SNode_%d *p = head; p != NULL; p = p->next) {\n" % idx +
        "        total += (long)p->len * (long)(pos + 1);\n"
        "        ++pos;\n"
        "    }\n"
        "    free_list_%d(head);\n" % idx +
        "    return (int)total;\n"
        "}\n"
    )

    reasoning = (
        "f_%d generates a %d-byte printable source string from the seed via a bounded modular map "
        "(each byte in [%d, %d), so per SEI CERT INT30-C/INT32-C no byte overflows), splits it on a "
        "delimiter into at most %d tokens, and for each token heap-allocates a NUL-terminated bounded "
        "copy via dup_slice: the copy loop is bounded by w + 1 < cap (off-by-one analysis) so at most "
        "cap-1 = %d bytes are written into the malloc'd cap-byte buffer and the terminator is always "
        "written (null-termination guarantee, ISO C11 7.24.2.1 / SEI CERT STR31-C). Each copy plus a "
        "list node is pushed onto a singly-linked list; a final traversal computes a positional fold "
        "sum(len * (position+1)). Every stored length is < %d, the position is < %d, and the token "
        "count <= %d, so the fold stays a small bounded scalar (computed in long, far below LONG_MAX) "
        "and cannot overflow per SEI CERT INT32-C. Every malloc -- the text buffer and the node -- is "
        "freed on every path including the two OOM paths, per SEI CERT MEM31-C, so there is no leak. "
        "Distinct seeds yield distinct token lists so the testbench discriminates against any "
        "constant-return stub." % (
            idx, src_len, lo, lo + span, max_tokens, tok_cap - 1, tok_cap, max_tokens + 1, max_tokens)
    )
    instruction = (
        "Implement int %s(int seed): generate a %d-byte printable source string from the seed, split "
        "it on a delimiter into at most %d tokens, and for each token push a node holding a "
        "heap-allocated NUL-terminated bounded copy (off-by-one-safe) onto a singly-linked list. "
        "Traverse the list and return the positional fold sum(stored_len * (1-based position)); free "
        "every allocation." % (fn, src_len, max_tokens)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# shared quadruplet assembly                                                   #
# --------------------------------------------------------------------------- #
def _pack(fn, code, reasoning, instruction, seeds, exps):
    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps))
    testbench = (
        "#include <assert.h>\n"
        "int %s(int seed);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    topic = "String & I/O Safety: Null-termination guarantees and off-by-one analysis"
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": topic,
    }


def gen_topic_25_tests(idx, complexity=0):
    """Spec-derived seeds spanning bounded-string transforms."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_25(seed, idx, complexity),
            discriminates_because=f"bounded-string-seed:{seed}",
        )
        for seed in _SEEDS
    ]


family_topic_25.gen_tests = gen_topic_25_tests


def gen_topic_25_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for bounded-string outputs."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    sample_inputs = tuple(_SEEDS)
    positive_quad = family_topic_25(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_25(seed, idx, complexity),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_25.gen_negatives = gen_topic_25_negatives
