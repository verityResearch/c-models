"""Topic family 23 -- String & I/O Safety: bounded string handling per STR31-C,
COMPLEXITY-TIERED into four structurally distinct skeletons (complexity 0..3,
clamped internally).

The shared topic is STR31-C: guarantee that storage for a string has sufficient
space for the data AND the NUL terminator, using snprintf (which always
NUL-terminates and never writes past the buffer) and EXPLICIT length checks that
compare snprintf's return value against the remaining buffer capacity to detect
and refuse truncation. Every tier composes that bounded-write primitive into a
larger, multi-step routine and returns a probeable scalar `long`.

  Level 0 -- bounded token builder: build a fixed-size stack buffer by appending
    `count` small decimal tokens with snprintf, checking each return value
    against the remaining capacity and STOPPING at the first would-truncate
    write. Return the number of bytes actually stored (the bounded length).

  Level 1 -- level 0 + a second SCAN pass: after building the bounded buffer,
    re-scan it once with a hand-written decimal parser and SUM the token values
    that were actually stored. The result folds the stored length and the
    re-parsed sum, so a second post-processing stage is added.

  Level 2 -- struct-array record + dual quantity: format each token into its own
    bounded slot of a `struct Slot {char text[W]; int stored; int truncated;}`
    array (snprintf per slot, per-slot truncation flag), then fold TWO computed
    quantities -- the count of slots that fit and the total stored text length --
    into the result. A record type plus a second computed quantity.

  Level 3 -- heap buffer + linked token list + two passes: push each formatted
    token onto a malloc'd singly-linked list, then in a second pass copy the
    tokens into a heap-allocated output buffer with snprintf bounds checks,
    stopping at the first would-truncate append. Return the folded
    stored-length / appended-count. Every malloc is freed on every path.

Every level: self-complete warning-clean ISO C11 (bare <angle-bracket> includes
only), entry fn f_{idx} returning a scalar long, discriminating (>=3 asserts,
>=2 distinct expected values from a Python oracle that mirrors the C bit-for-bit),
F6-overflow-safe (token values bounded in [0, mod) with mod < 1000, fixed small
counts, no unguarded two-operand multiply of unbounded values, no unbounded
accumulation -- folds use floored modulo on both sides), and frees every malloc.
"""


def family_topic_23(idx, complexity=0):
    """Return a verified strict-C quadruplet for the STR31-C bounded-string family.

    Args:
      idx: sample index; parameterizes the entry-fn name and all constants.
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


_TOPIC = "String & I/O Safety: Bounded string handling per STR31-C (snprintf, length checks)"


def _params(idx):
    """Deterministic per-idx constants shared by the oracle and the C body."""
    count = 5 + (idx % 4)        # 5..8 tokens
    mul = 1 + (idx % 7)          # 1..7
    add = idx % 11               # 0..10
    mod = 140 + (idx % 60)       # 140..199 (tokens span 1..3 decimal digits)
    cap = 10 + (idx % 6) * 3     # 10,13,16,19,22,25 -> forces truncation sometimes
    return count, mul, add, mod, cap


def _token_val(seed, i, mul, add, mod):
    """Floored (non-negative) modulo so the Python oracle matches C's truncated
    `%` for any seed sign; identical to the positive-seed case the family uses."""
    s = ((seed % mod) + mod) % mod
    return (s + i * mul + add) % mod


def _seeds():
    return list(_SEEDS)


_SEEDS = (3, 17, 42, 8, 100)


def _topic_23_values(seed, idx):
    count, mul, add, mod, _cap = _params(idx)
    return [_token_val(seed, i, mul, add, mod) for i in range(count)]


def _topic_23_build(seed, idx, *, reverse=False, capacity=None):
    """Mirror bounded comma-separated appends and return text plus values."""
    _count, _mul, _add, _mod, cap = _params(idx)
    if capacity is None:
        capacity = cap
    values = _topic_23_values(seed, idx)
    if reverse:
        values = list(reversed(values))
    stored_text = ""
    stored_values = []
    for value in values:
        piece = ("," if stored_values else "") + str(value)
        if len(piece) >= capacity - len(stored_text):
            break
        stored_text += piece
        stored_values.append(value)
    return stored_text, stored_values


def _topic_23_checksum(text):
    return sum(ord(character) for character in text) % 1000


def _topic_23_slot_counts(seed, idx):
    values = _topic_23_values(seed, idx)
    fit = sum(len(str(value)) < 3 for value in values)
    return fit, len(values) - fit


def _oracle_topic_23(seed, idx, complexity=0):
    """Mirror all four bounded-format pipelines exactly."""
    complexity = max(0, min(int(complexity), 3))
    if complexity == 2:
        values = _topic_23_values(seed, idx)
        fitting = [value for value in values if len(str(value)) < 3]
        return len(fitting) * 1000 + sum(fitting)
    _count, _mul, _add, _mod, cap = _params(idx)
    if complexity == 3:
        text, _stored = _topic_23_build(
            seed, idx, reverse=True, capacity=cap + 4,
        )
        return len(text) * 1000 + _topic_23_checksum(text)
    text, stored = _topic_23_build(seed, idx)
    if complexity == 1:
        return (len(text) * 1000 + sum(stored)) % 1000000
    return len(text) * 1000 + _topic_23_checksum(text)


# --------------------------------------------------------------------------- #
# Level 0 -- bounded token builder: append until the next write would truncate. #
# --------------------------------------------------------------------------- #
def _level0(idx, fn):
    count, mul, add, mod, cap = _params(idx)

    seeds = _seeds()
    exps = [_oracle_topic_23(seed, idx, 0) for seed in seeds]

    code = (
        "#include <stddef.h>\n"
        "#include <stdio.h>\n"
        "#include <string.h>\n\n"
        "/* STR31-C: append small decimal tokens into a fixed buffer with snprintf,\n"
        "   refusing any write that would not fit (data + NUL). */\n"
        "long %s(int seed) {\n" % fn +
        "    char buf[%d];\n" % cap +
        "    size_t pos = 0;\n"
        "    buf[0] = '\\0';\n"
        "    for (int i = 0; i < %d; ++i) {\n" % count +
        "        int v = ((((seed %% %d) + %d) %% %d + i * %d + %d) %% %d);\n" % (mod, mod, mod, mul, add, mod) +
        "        size_t remaining = sizeof buf - pos;\n"
        "        /* snprintf returns the length that WOULD be written (excl. NUL);\n"
        "           compare against remaining to detect truncation per ISO C11 7.21.6.5. */\n"
        "        int n = snprintf(buf + pos, remaining, \"%s%d\", (i != 0) ? \",\" : \"\", v);\n" +
        "        if (n < 0) { return -1; }\n"
        "        if ((size_t)n >= remaining) {\n"
        "            buf[pos] = '\\0';   /* refuse the truncating write; keep prior content */\n"
        "            break;\n"
        "        }\n"
        "        pos += (size_t)n;\n"
        "    }\n"
        "    /* Content-sensitive fold: bounded length and a byte checksum of the buffer. */\n"
        "    int csum = 0;\n"
        "    for (size_t i = 0; i < pos; ++i) {\n"
        "        csum = (csum + (unsigned char)buf[i]) % 1000;\n"
        "    }\n"
        "    return (long)strlen(buf) * 1000 + (long)csum;\n"
        "}\n"
    )

    reasoning = (
        "f_%d builds a fixed %d-byte stack buffer by appending up to %d small decimal tokens "
        "(each value bounded in [0, %d) by a modular map, so per SEI CERT INT30-C/INT32-C no "
        "value or index arithmetic can overflow) with snprintf. snprintf writes at most "
        "remaining-1 characters plus the NUL and returns the length that WOULD have been written "
        "per ISO C11 7.21.6.5; comparing that return value against the remaining capacity gives an "
        "explicit truncation check, so the function refuses any write that would not fit the data "
        "AND the terminator -- exactly SEI CERT STR31-C. The result folds the bounded strlen (at "
        "most %d) with a byte checksum of the stored bytes taken modulo 1000, so it stays in a "
        "small bounded range and varies with the buffer contents. All index/size arithmetic uses "
        "size_t with small constant bounds, and distinct seeds yield distinct folds, so the "
        "testbench discriminates against any constant-return stub." % (idx, cap, count, mod, cap - 1)
    )
    instruction = (
        "Implement long %s(int seed): into a fixed %d-byte buffer, append up to %d comma-separated "
        "decimal tokens (token i = ((seed%%%d)+i*%d+%d)%%%d) using snprintf with an explicit "
        "truncation check, stopping before any write that would not fit, then return "
        "stored_length*1000 + (byte_checksum mod 1000)." % (fn, cap, count, mod, mul, add, mod)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 1 -- level 0 + a second SCAN pass that re-parses and sums the stored.  #
# --------------------------------------------------------------------------- #
def _level1(idx, fn):
    count, mul, add, mod, cap = _params(idx)

    seeds = _seeds()
    exps = [_oracle_topic_23(seed, idx, 1) for seed in seeds]

    code = (
        "#include <stddef.h>\n"
        "#include <stdio.h>\n"
        "#include <string.h>\n\n"
        "/* Parse one decimal field starting at *p (digits only); advance *p past it. */\n"
        "static int parse_field_%d(const char **p) {\n" % idx +
        "    int v = 0;\n"
        "    while (**p >= '0' && **p <= '9') {\n"
        "        v = v * 10 + (**p - '0');\n"
        "        ++(*p);\n"
        "    }\n"
        "    return v;\n"
        "}\n\n"
        "long %s(int seed) {\n" % fn +
        "    char buf[%d];\n" % cap +
        "    size_t pos = 0;\n"
        "    buf[0] = '\\0';\n"
        "    /* Pass 1: STR31-C bounded build -- snprintf with explicit truncation check. */\n"
        "    for (int i = 0; i < %d; ++i) {\n" % count +
        "        int v = ((((seed %% %d) + %d) %% %d + i * %d + %d) %% %d);\n" % (mod, mod, mod, mul, add, mod) +
        "        size_t remaining = sizeof buf - pos;\n"
        "        int n = snprintf(buf + pos, remaining, \"%s%d\", (i != 0) ? \",\" : \"\", v);\n" +
        "        if (n < 0) { return -1; }\n"
        "        if ((size_t)n >= remaining) { buf[pos] = '\\0'; break; }\n"
        "        pos += (size_t)n;\n"
        "    }\n"
        "    /* Pass 2: re-scan the bounded buffer and sum the stored token values. */\n"
        "    int total = 0;\n"
        "    const char *cur = buf;\n"
        "    while (*cur != '\\0') {\n"
        "        if (*cur == ',') { ++cur; continue; }\n"
        "        total += parse_field_%d(&cur);\n" % idx +
        "    }\n"
        "    /* Fold the stored length and the re-parsed sum (floored modulo keeps it bounded). */\n"
        "    long fold = ((long)pos * 1000 + (long)total) % 1000000;\n"
        "    return ((fold % 1000000) + 1000000) % 1000000;\n"
        "}\n"
    )

    reasoning = (
        "f_%d performs a two-stage pipeline over a fixed %d-byte buffer. Stage 1 is the STR31-C "
        "bounded build: it appends up to %d decimal tokens (each value bounded in [0, %d), so per "
        "SEI CERT INT30-C/INT32-C no value overflows) with snprintf, comparing snprintf's "
        "would-write return value (ISO C11 7.21.6.5) against the remaining capacity to refuse any "
        "truncating write so the data and NUL always fit. Stage 2 re-scans the bounded buffer with a "
        "hand-written decimal parser (ISO C11 6.5.7 char-to-int conversion) and sums the stored "
        "token values; the per-token bound and small token count keep the sum well within int range. "
        "The result folds the stored length and the sum under a floored modulo, so it stays in "
        "[0, 1000000) and cannot overflow. Distinct seeds yield distinct folds, so the testbench "
        "discriminates against any constant-return stub." % (idx, cap, count, mod)
    )
    instruction = (
        "Implement long %s(int seed): bounded-build up to %d comma-separated decimal tokens "
        "(token i = ((seed%%%d)+i*%d+%d)%%%d) into a fixed %d-byte buffer with snprintf truncation "
        "checks, then re-scan the buffer to sum the stored token values, and return "
        "(stored_length*1000 + sum) mod 1000000." % (fn, count, mod, mul, add, mod, cap)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 2 -- struct-array of bounded slots + two folded computed quantities.   #
# --------------------------------------------------------------------------- #
def _level2(idx, fn):
    count, mul, add, mod, _cap = _params(idx)
    slot_w = 3                   # two digits + NUL; three-digit tokens truncate

    seeds = _seeds()
    exps = [_oracle_topic_23(seed, idx, 2) for seed in seeds]

    code = (
        "#include <stddef.h>\n"
        "#include <stdio.h>\n"
        "#include <string.h>\n\n"
        "struct Slot_%d {\n" % idx +
        "    char text[%d];\n" % slot_w +
        "    int value;\n"
        "    int stored;\n"
        "    int truncated;\n"
        "};\n\n"
        "long %s(int seed) {\n" % fn +
        "    struct Slot_%d slots[%d];\n" % (idx, count) +
        "    for (int i = 0; i < %d; ++i) {\n" % count +
        "        int v = ((((seed %% %d) + %d) %% %d + i * %d + %d) %% %d);\n" % (mod, mod, mod, mul, add, mod) +
        "        slots[i].value = v;\n"
        "        /* STR31-C: snprintf bounds the write to sizeof text and always NUL-terminates;\n"
        "           its return value detects whether the token fit (ISO C11 7.21.6.5). */\n"
        "        int n = snprintf(slots[i].text, sizeof slots[i].text, \"%d\", v);\n" +
        "        if (n < 0) { return -1; }\n"
        "        if ((size_t)n >= sizeof slots[i].text) {\n"
        "            slots[i].truncated = 1;\n"
        "            slots[i].stored = (int)(sizeof slots[i].text - 1);\n"
        "        } else {\n"
        "            slots[i].truncated = 0;\n"
        "            slots[i].stored = n;\n"
        "        }\n"
        "    }\n"
        "    /* Fold TWO computed quantities: number of slots that fit, and the bounded\n"
        "       sum of the token values over the fitting slots. */\n"
        "    int fit = 0;\n"
        "    int val_sum = 0;\n"
        "    for (int i = 0; i < %d; ++i) {\n" % count +
        "        if (slots[i].truncated == 0) {\n"
        "            ++fit;\n"
        "            val_sum += slots[i].value;\n"
        "        }\n"
        "    }\n"
        "    return (long)fit * 1000 + (long)val_sum;\n"
        "}\n"
    )

    reasoning = (
        "f_%d formats %d decimal tokens (each value bounded in [0, %d), so per SEI CERT "
        "INT30-C/INT32-C no value overflows) into a `struct Slot` array, one bounded text slot of "
        "capacity %d per token. Each format is a STR31-C bounded write: snprintf truncates to the "
        "slot size and always NUL-terminates, and its would-write return value (ISO C11 7.21.6.5) is "
        "compared against the slot capacity to set a per-slot truncated flag -- the data plus NUL is "
        "never written past the slot. A second pass folds TWO computed quantities: the count of "
        "slots whose token fit and the bounded sum of those tokens' values. Both quantities are "
        "bounded by the fixed token count and the value bound (fit <= %d, val_sum < %d), so the fold "
        "fit*1000 + val_sum cannot overflow long. Distinct seeds yield distinct folds, so the "
        "testbench discriminates against any constant-return stub." % (idx, count, mod, slot_w, count, count * mod)
    )
    instruction = (
        "Implement long %s(int seed): format %d decimal tokens (token i = ((seed%%%d)+i*%d+%d)%%%d) "
        "each into its own bounded text slot of capacity %d in a struct array using snprintf with a "
        "per-slot truncation check, then return fit_count*1000 + value_sum where fit_count counts "
        "the slots whose token fit and value_sum sums their values." % (fn, count, mod, mul, add, mod, slot_w)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 3 -- heap buffer + linked token list + two passes; free on every path. #
# --------------------------------------------------------------------------- #
def _level3(idx, fn):
    count, mul, add, mod, cap = _params(idx)
    out_cap = cap + 4           # heap output buffer capacity

    seeds = _seeds()
    exps = [_oracle_topic_23(seed, idx, 3) for seed in seeds]

    code = (
        "#include <stddef.h>\n"
        "#include <stdio.h>\n"
        "#include <stdlib.h>\n"
        "#include <string.h>\n\n"
        "struct Tok_%d {\n" % idx +
        "    char text[8];\n"
        "    struct Tok_%d *next;\n" % idx +
        "};\n\n"
        "/* Free the whole token list. */\n"
        "static void free_toks_%d(struct Tok_%d *head) {\n" % (idx, idx) +
        "    while (head != NULL) {\n"
        "        struct Tok_%d *nx = head->next;\n" % idx +
        "        free(head);\n"
        "        head = nx;\n"
        "    }\n"
        "}\n\n"
        "long %s(int seed) {\n" % fn +
        "    /* Pass 1: format each token (STR31-C bounded snprintf into a fixed node field)\n"
        "       and push it onto a singly-linked list (head insertion). */\n"
        "    struct Tok_%d *head = NULL;\n" % idx +
        "    for (int i = 0; i < %d; ++i) {\n" % count +
        "        int v = ((((seed %% %d) + %d) %% %d + i * %d + %d) %% %d);\n" % (mod, mod, mod, mul, add, mod) +
        "        struct Tok_%d *node = malloc(sizeof *node);\n" % idx +
        "        if (node == NULL) { free_toks_%d(head); return -1; }\n" % idx +
        "        int n = snprintf(node->text, sizeof node->text, \"%d\", v);\n" +
        "        if (n < 0) { free(node); free_toks_%d(head); return -1; }\n" % idx +
        "        node->next = head;\n"
        "        head = node;\n"
        "    }\n"
        "    /* Pass 2: append tokens into a heap output buffer with STR31-C bounds checks,\n"
        "       refusing any append that would not fit (data + NUL). */\n"
        "    char *out = malloc(%d);\n" % out_cap +
        "    if (out == NULL) { free_toks_%d(head); return -1; }\n" % idx +
        "    out[0] = '\\0';\n"
        "    size_t pos = 0;\n"
        "    int first = 1;\n"
        "    for (struct Tok_%d *p = head; p != NULL; p = p->next) {\n" % idx +
        "        size_t remaining = (size_t)%d - pos;\n" % out_cap +
        "        int n = snprintf(out + pos, remaining, \"%s%s\", first ? \"\" : \",\", p->text);\n" +
        "        if (n < 0) { free(out); free_toks_%d(head); return -1; }\n" % idx +
        "        if ((size_t)n >= remaining) { out[pos] = '\\0'; break; }\n"
        "        pos += (size_t)n;\n"
        "        first = 0;\n"
        "    }\n"
        "    /* Content-sensitive fold: bounded length and a byte checksum of the output. */\n"
        "    int csum = 0;\n"
        "    for (size_t i = 0; i < pos; ++i) {\n"
        "        csum = (csum + (unsigned char)out[i]) % 1000;\n"
        "    }\n"
        "    long result = (long)pos * 1000 + (long)csum;\n"
        "    free(out);\n" +
        "    free_toks_%d(head);\n" % idx +
        "    return result;\n"
        "}\n"
    )

    reasoning = (
        "f_%d composes a two-pass, heap-backed pipeline. Pass 1 formats %d decimal tokens (each "
        "value bounded in [0, %d), so per SEI CERT INT30-C/INT32-C no value overflows) with snprintf "
        "into a fixed field of each malloc'd `struct Tok` node and pushes the node onto a "
        "singly-linked list. Pass 2 appends the tokens into a malloc'd %d-byte output buffer, each "
        "append a STR31-C bounded write: snprintf truncates to the remaining capacity and always "
        "NUL-terminates, and its would-write return value (ISO C11 7.21.6.5) is compared against the "
        "remaining capacity so any append that would not fit the data and NUL is refused before it "
        "happens. The result folds the stored length with a byte checksum of the output (taken "
        "modulo 1000), both bounded by the buffer size so the fold cannot overflow long. Every malloc -- each node "
        "and the output buffer -- is freed on every return path, including the OOM and snprintf-error "
        "paths, per SEI CERT MEM31-C (no leak, no double-free). Distinct seeds yield distinct folds, "
        "so the testbench discriminates against any constant-return stub." % (idx, count, mod, out_cap)
    )
    instruction = (
        "Implement long %s(int seed): format %d decimal tokens (token i = ((seed%%%d)+i*%d+%d)%%%d) "
        "into malloc'd nodes of a singly-linked list, then in a second pass append the tokens "
        "(comma-separated) into a malloc'd %d-byte buffer with snprintf truncation checks, stopping "
        "before any append that would not fit, and return stored_length*1000 + (byte_checksum mod "
        "1000). Free all allocations." % (fn, count, mod, mul, add, mod, out_cap)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                  #
# --------------------------------------------------------------------------- #
def _pack(fn, seeds, exps, code, reasoning, instruction):
    asserts = "\n".join("    assert(%s(%d) == %dL);" % (fn, s, e) for s, e in zip(seeds, exps))
    testbench = (
        "#include <assert.h>\n"
        "long %s(int seed);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": _TOPIC,
    }


def gen_topic_23_tests(idx, complexity=0):
    """Spec-derived seeds spanning bounded-build and slot-truncation paths."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_23(seed, idx, complexity),
            discriminates_because=f"bounded-format-seed:{seed}",
        )
        for seed in _SEEDS
    ]


family_topic_23.gen_tests = gen_topic_23_tests


def gen_topic_23_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for bounded-format outputs."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    sample_inputs = tuple(_SEEDS)
    positive_quad = family_topic_23(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="long f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_23(seed, idx, complexity),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_23.gen_negatives = gen_topic_23_negatives
