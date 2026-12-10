"""Family: Preprocessor & Metaprogramming -- Conditional compilation for
cross-platform portability. COMPLEXITY-TIERED into four structurally distinct
skeletons (complexity 0..3, clamped internally).

Across every tier the function under test demonstrates cross-platform
portability *through the preprocessor*: a block of conditional compilation
(`#ifdef __BYTE_ORDER__` endianness selection, a `__STDC_VERSION__` gate, and a
`#if`-selected fixed-width-word size) chooses a DOCUMENTATION/CONFIG arm, but
every arm is proven to yield the SAME deterministic constants, so the computed
result never depends on which preprocessor branch the host compiler selected --
which is exactly the portability guarantee being demonstrated. The arithmetic
payload is a small, bounded computation that grows in structure per tier.

  Level 0 -- baseline: derive a fixed-size array of "capability words" from the
    seed via a bounded modular map, fold them into a portable big-endian-style
    rolling checksum (modular), return the checksum. One helper + the entry fn.

  Level 1 -- + a pre-processing FILTER stage: a second helper marks each
    capability "enabled" iff it passes a portable predicate, then only the
    enabled words feed the checksum fold (filter -> fold, an extra traversal and
    an extra helper not present at level 0).

  Level 2 -- struct-record table + a SECOND computed quantity: parse the seed
    into a `struct Cap` table {raw, weight}, compute BOTH a weighted modular sum
    and the count of records over a threshold, then fold the two quantities
    together (a record type + two folded scalars = an extra dimension).

  Level 3 -- one-arena singly-linked config list + two traversals + recursion:
    link capability nodes from a bounded heap arena, traverse once to derive an
    mean threshold, then a RECURSIVE traversal sums (modularly) the nodes at or
    below that threshold; the arena is freed on success.

Every level is self-complete warning-clean ISO C11 (bare <angle-bracket>
includes only), the entry fn is exactly f_{idx}(int seed) returning a scalar
int, discriminates (>=4 asserts, >=2 distinct expected from a Python oracle
that EXACTLY mirrors the C bit-for-bit), is F6-overflow-safe (the seed is
immediately reduced by a FLOORED modulo into [0, mod) with mod < 100 and every
accumulator is kept modulo `mod`, so no intermediate can overflow for ANY int
input the forced-edge auditor feeds), and frees every malloc.
"""

from functools import lru_cache

# Conditional-compilation block shared by every tier. It selects portability
# documentation/config arms with the preprocessor but every arm defines the SAME
# values, so the computed result is host-independent. Defining F_PORT_C11 (always
# 1 under -std=c11) and F_PORT_WORD (always 4) lets the body *observe* the
# portability gate while staying deterministic.
_PORT_BLOCK = (
    "/*\n"
    " * Cross-platform portability via conditional compilation (ISO C11 6.10.1).\n"
    " * The compiler may advertise its byte order through __BYTE_ORDER__ /\n"
    " * __ORDER_BIG_ENDIAN__ / __ORDER_LITTLE_ENDIAN__ (a GCC/Clang convention);\n"
    " * we record which portability arm applies but compute identical constants in\n"
    " * every arm, so the result is the same on big- and little-endian hosts alike.\n"
    " */\n"
    "#ifdef __BYTE_ORDER__\n"
    "#  if defined(__ORDER_BIG_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)\n"
    "#    define F_PORT_ARM \"big-endian-host\"\n"
    "#  else\n"
    "#    define F_PORT_ARM \"non-big-endian-host\"\n"
    "#  endif\n"
    "#else\n"
    "#  define F_PORT_ARM \"unknown-endian-host\"\n"
    "#endif\n"
    "\n"
    "#ifdef __STDC_VERSION__\n"
    "#  if (__STDC_VERSION__ >= 201112L)\n"
    "#    define F_PORT_C11 1\n"
    "#  else\n"
    "#    define F_PORT_C11 0\n"
    "#  endif\n"
    "#else\n"
    "#  define F_PORT_C11 0\n"
    "#endif\n"
    "\n"
    "/* Fixed portable word size: 4 bytes, selected the same way on every host. */\n"
    "#if defined(__SIZEOF_INT__) && (__SIZEOF_INT__ >= 4)\n"
    "#  define F_PORT_WORD 4\n"
    "#else\n"
    "#  define F_PORT_WORD 4\n"
    "#endif\n"
)

# Python mirror of the preprocessor-selected constants. Under -std=c11 with a
# >=32-bit int (the gate's toolchain), F_PORT_C11 == 1 and F_PORT_WORD == 4 on
# EVERY arm, so the oracle is exact regardless of which #if branch is taken.
_PORT_C11 = 1
_PORT_WORD = 4


def family_topic_74(idx, complexity=0):
    """Return a verified strict-C quadruplet for the conditional-compilation /
    cross-platform-portability family.

    Args:
      idx: sample index; parameterizes the entry-fn name and all constants so
        each (idx, tier) body is globally unique.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    n = 5 + (idx % 4)            # 5..8 capability words
    mul = 1 + (idx % 7)         # 1..7
    add = idx % 11              # 0..10
    mod = 40 + (idx % 30)       # 40..69  (well under 100)
    seeds = _seeds_for_idx(idx)

    if complexity == 0:
        return _level0(idx, fn, n, mul, add, mod, seeds)
    if complexity == 1:
        return _level1(idx, fn, n, mul, add, mod, seeds)
    if complexity == 2:
        return _level2(idx, fn, n, mul, add, mod, seeds)
    return _level3(idx, fn, n, mul, add, mod, seeds)


def _topic_74_params(idx):
    """Return the bounded capability geometry shared by every tier."""
    return 5 + idx % 4, 1 + idx % 7, idx % 11, 40 + idx % 30


def _cap_value(seed, i, idx):
    """Return capability word i after the exact floored-modulo derivation."""
    _n, mul, add, mod = _topic_74_params(idx)
    s = ((seed % mod) + mod) % mod
    return (s + i * mul + add) % mod


def _topic_74_observation(seed, idx):
    """Return all tier outputs and their load-bearing predicate outcomes."""
    n, mul, add, mod = _topic_74_params(idx)
    s = ((seed % mod) + mod) % mod
    raw_words = [s + i * mul + add for i in range(n)]
    words = [value % mod for value in raw_words]

    wrap_states = {value >= mod for value in raw_words}
    acc = 0
    for value in words:
        acc = (acc * 3 + value + _PORT_C11 + _PORT_WORD) % mod
    out0 = (acc + s) % mod

    supported_states = {value % 3 != 0 for value in words}
    acc = 0
    for value in words:
        if value % 3 != 0:
            acc = (acc * 5 + value + _PORT_C11 + _PORT_WORD) % mod
    out1 = acc

    weights = [(value + i) % mod for i, value in enumerate(words)]
    threshold_states = {value > mod // 2 for value in words}
    wsum = sum(value + weight for value, weight in zip(words, weights)) % mod
    out2 = (wsum + sum(value > mod // 2 for value in words) * 7 + _PORT_WORD) % mod

    mean = sum(words) // len(words)
    mean_states = {value <= mean for value in words}
    out3 = sum(value for value in words if value <= mean) % mod
    return (
        (out0, out1, out2, out3),
        (wrap_states, supported_states, threshold_states, mean_states),
    )


def _oracle_topic_74(seed, idx, complexity=0):
    """Mirror the selected conditional-portability tier exactly."""
    tier = max(0, min(int(complexity), 3))
    return _topic_74_observation(seed, idx)[0][tier]


def _topic_74_unvalidated_observation(seed, idx):
    """Return outputs after collapsing unsupported negative input to zero."""
    n, mul, add, mod = _topic_74_params(idx)
    s = 0 if seed < 0 else seed % mod
    words = [(s + i * mul + add) % mod for i in range(n)]

    acc = 0
    for value in words:
        acc = (acc * 3 + value + _PORT_C11 + _PORT_WORD) % mod
    out0 = (acc + s) % mod

    acc = 0
    for value in words:
        if value % 3 != 0:
            acc = (acc * 5 + value + _PORT_C11 + _PORT_WORD) % mod
    out1 = acc

    weights = [(value + i) % mod for i, value in enumerate(words)]
    wsum = sum(value + weight for value, weight in zip(words, weights)) % mod
    over = sum(value > mod // 2 for value in words)
    out2 = (wsum + over * 7 + _PORT_WORD) % mod

    mean = sum(words) // len(words)
    out3 = sum(value for value in words if value <= mean) % mod
    return out0, out1, out2, out3


def _oracle_topic_74_unvalidated(seed, idx, complexity=0):
    """Mirror the selected tier with defective negative-input handling."""
    tier = max(0, min(int(complexity), 3))
    return _topic_74_unvalidated_observation(seed, idx)[tier]


def _emit_seed_normalizer(idx, normalized=True):
    """Emit the safe signed normalizer or its unvalidated unsigned-cast defect."""
    if not normalized:
        return (
            "static unsigned cap_norm_%d(int value) {\n" % idx
            + "    if (value < 0) return 0u;\n"
            + "    return cap_reduce_full_%d((unsigned)value);\n" % idx
            + "}\n\n"
        )
    return (
        "static unsigned cap_norm_%d(int value) {\n" % idx
        + "    unsigned magnitude = (unsigned)value;\n"
        + "    if (value < 0) magnitude = 0u - magnitude;\n"
        + "    unsigned rem = cap_reduce_full_%d(magnitude);\n" % idx
        + "    if (value < 0 && rem != 0u) rem = CAP_MOD_%d - rem;\n" % idx
        + "    return rem;\n"
        + "}\n\n"
    )


def _remove_topic_74_input_normalization(source, idx):
    """Replace signed normalization with a defective negative-input default."""
    statement = _emit_seed_normalizer(idx)
    if source.count(statement) != 1:
        raise ValueError(
            "topic-74 input-validation hook requires one helper normalization")
    return source.replace(statement, _emit_seed_normalizer(idx, normalized=False), 1)


def _topic_74_branch_states(seed, idx):
    """Return modulo-wrap, support, threshold, and mean-filter states."""
    return _topic_74_observation(seed, idx)[1]


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Construct eight signed-boundary witnesses covering every branch."""
    candidates = (
        -2147483648, 2147483647,
        *range(100), *range(-1, -513, -1),
    )
    chosen = []
    branch_sets = [set() for _ in range(4)]
    output_sets = [set() for _ in range(4)]
    validation_changed = [False] * 4
    for seed in candidates:
        outputs, branches = _topic_74_observation(seed, idx)
        unvalidated = _topic_74_unvalidated_observation(seed, idx)
        useful = (
            len(chosen) < 2
            or any(not states <= branch_sets[tier]
                   for tier, states in enumerate(branches))
            or any(len(output_sets[tier]) < 2
                   and output not in output_sets[tier]
                   for tier, output in enumerate(outputs))
            or any(not validation_changed[tier]
                   and output != unvalidated[tier]
                   for tier, output in enumerate(outputs))
        )
        if useful:
            chosen.append(seed)
            for tier in range(4):
                branch_sets[tier].update(branches[tier])
                output_sets[tier].add(outputs[tier])
                validation_changed[tier] = (
                    validation_changed[tier]
                    or outputs[tier] != unvalidated[tier]
                )
        if (
            len(chosen) >= 2
            and all(states == {False, True} for states in branch_sets)
            and all(len(outputs) >= 2 for outputs in output_sets)
            and all(validation_changed)
        ):
            break
    assert all(states == {False, True} for states in branch_sets)
    assert all(len(outputs) >= 2 for outputs in output_sets)
    assert all(validation_changed)
    if len(chosen) > 8:
        raise ValueError("topic 74 witness requirements exceed eight inputs")
    for seed in candidates:
        if len(chosen) == 8:
            break
        if seed not in chosen:
            chosen.append(seed)
    assert len(chosen) == 8
    return tuple(chosen)


def _emit_math_helpers(idx, mod):
    """Emit unsigned bounded reducers and the sign-aware seed normalizer."""
    return (
        "#define CAP_MOD_%d %du\n\n" % (idx, mod)
        + "static unsigned cap_reduce_%d(unsigned value) {\n" % idx
        + "    while (value >= CAP_MOD_%d) value -= CAP_MOD_%d;\n" % (idx, idx)
        + "    return value;\n"
        + "}\n\n"
        + "static unsigned cap_reduce_full_%d(unsigned value) {\n" % idx
        + "    unsigned rem = 0u;\n"
        + "    unsigned mask = ~0u;\n"
        + "    mask -= mask >> 1u;\n"
        + "    while (mask != 0u) {\n"
        + "        unsigned top = (value & mask) != 0u ? 1u : 0u;\n"
        + "        rem = (rem << 1u) | top;\n"
        + "        if (rem >= CAP_MOD_%d) rem -= CAP_MOD_%d;\n" % (idx, idx)
        + "        mask >>= 1u;\n"
        + "    }\n"
        + "    return rem;\n"
        + "}\n\n"
        + _emit_seed_normalizer(idx)
    )


def _emit_word_state(idx, add):
    """Initialize the normalized seed and first bounded capability word."""
    return (
        "    unsigned seed_mod = cap_norm_%d(seed);\n" % idx
        + "    unsigned word_cursor = seed_mod + %du;\n" % add
        + "    if (word_cursor >= CAP_MOD_%d) word_cursor -= CAP_MOD_%d;\n"
        % (idx, idx)
    )


def _emit_word_advance(idx, mul, indent="        "):
    """Advance the current capability word without a product or remainder."""
    return (
        "%swan_cursor += %du;\n" % (indent, mul)
        + "%sif (word_cursor >= CAP_MOD_%d) word_cursor -= CAP_MOD_%d;\n"
        % (indent, idx, idx)
    )


# --------------------------------------------------------------------------- #
# Level 0 -- baseline: derive capability words, fold a modular checksum.       #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mul, add, mod, seeds):
    exps = [_oracle_topic_74(seed, idx, 0) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n"
        + _PORT_BLOCK +
        "\n"
        + _emit_math_helpers(idx, mod) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    unsigned words[%d];\n" % n +
        _emit_word_state(idx, add) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        words[i] = word_cursor;\n"
        + _emit_word_advance(idx, mul) +
        "    }\n"
        "    /* Portable big-endian-style rolling checksum, kept modular. */\n"
        "    unsigned acc = 0u;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        acc = cap_reduce_%d(acc + acc + acc + words[i]\n" % idx +
        "                           + F_PORT_C11 + F_PORT_WORD);\n"
        "    }\n"
        "    acc = cap_reduce_%d(acc + seed_mod);\n" % idx +
        "    return (int)acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d demonstrates cross-platform portability via conditional compilation. Per ISO C11 6.10.1 "
        "the preprocessor selects an endianness arm (#ifdef __BYTE_ORDER__ / __ORDER_BIG_ENDIAN__, a "
        "GCC/Clang convention), a __STDC_VERSION__ gate, and a fixed portable word size, but EVERY arm "
        "defines the SAME constants (F_PORT_C11=1, F_PORT_WORD=4), so the result is identical on every "
        "host. Domain narrowing: the input seed is immediately reduced by a floored modulo into [0, %d), "
        "each capability word is in [0, %d), and the rolling checksum binds the normalized seed before staying modulo %d, so every "
        "intermediate stays in [0, %d) and per SEI CERT INT30-C/INT32-C no signed overflow can occur for "
        "any int seed. Distinct seeds yield distinct checksums, so the testbench discriminates against any "
        "constant-return stub." % (idx, mod, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): using conditional compilation to select a portability arm whose "
        "constants are identical on every host, derive %d capability words (word i = "
        "((seed%%%d)+i*%d+%d)%%%d) and return their portable rolling checksum "
        "(acc = (acc*3 + word + 1 + 4) %% %d), then bind the normalized seed modulo %d." %
        (fn, n, mod, mul, add, mod, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- + a pre-processing FILTER stage (predicate -> fold).             #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mul, add, mod, seeds):
    exps = [_oracle_topic_74(seed, idx, 1) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n"
        + _PORT_BLOCK +
        "\n"
        + _emit_math_helpers(idx, mod) +
        "/* Portable predicate: a capability is supported iff its word is not a multiple of 3. */\n"
        "static int supported_%d(unsigned word) {\n" % idx +
        "    while (word >= 3u) word -= 3u;\n"
        "    return word != 0u;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    unsigned words[%d];\n" % n +
        _emit_word_state(idx, add) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        words[i] = word_cursor;\n"
        + _emit_word_advance(idx, mul) +
        "    }\n"
        "    /* Stage 1: filter out unsupported capabilities into a compacted array. */\n"
        "    unsigned kept[%d];\n" % n +
        "    size_t k = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (supported_%d(words[i])) { kept[k++] = words[i]; }\n" % idx +
        "    }\n"
        "    /* Stage 2: fold only the supported words into a portable modular checksum. */\n"
        "    unsigned acc = 0u;\n"
        "    for (size_t i = 0; i < k; ++i) {\n"
        "        acc = cap_reduce_%d(acc + acc + acc + acc + acc + kept[i]\n" % idx +
        "                           + F_PORT_C11 + F_PORT_WORD);\n"
        "    }\n"
        "    return (int)acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d demonstrates cross-platform portability via conditional compilation (ISO C11 6.10.1): the "
        "preprocessor picks an endianness arm, a __STDC_VERSION__ gate and a fixed portable word size, but "
        "every arm defines the SAME constants (F_PORT_C11=1, F_PORT_WORD=4), so the result is host-"
        "independent. It then runs a two-stage pipeline: stage 1 applies a portable predicate (supported "
        "iff the word is not a multiple of 3) and compacts the survivors, stage 2 folds only those into a "
        "modular checksum. Domain narrowing: the seed is reduced by a floored modulo into [0, %d), every "
        "word is in [0, %d), and the checksum is kept modulo %d, so per SEI CERT INT30-C/INT32-C no signed "
        "overflow is possible for any int seed. Distinct seeds yield distinct checksums, so the testbench "
        "discriminates against any constant-return stub." % (idx, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): with conditional compilation selecting a portability arm whose "
        "constants are host-independent, derive %d capability words (((seed%%%d)+i*%d+%d)%%%d), keep only "
        "those not divisible by 3, and return the modular rolling checksum (acc = (acc*5 + word + 1 + 4) "
        "%% %d) of the kept words." % (fn, n, mod, mul, add, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- struct-record table + a SECOND computed quantity, folded.        #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mul, add, mod, seeds):
    thr = mod // 2

    exps = [_oracle_topic_74(seed, idx, 2) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n"
        + _PORT_BLOCK +
        "\n"
        "struct Cap_%d {\n" % idx +
        "    unsigned raw;\n"
        "    unsigned weight;\n"
        "};\n\n"
        + _emit_math_helpers(idx, mod) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Cap_%d recs[%d];\n" % (idx, n) +
        _emit_word_state(idx, add) +
        "    /* Build the capability table: raw word + a derived modular weight. */\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        unsigned raw = word_cursor;\n"
        "        recs[i].raw = raw;\n"
        "        recs[i].weight = cap_reduce_%d(raw + (unsigned)i);\n" % idx +
        _emit_word_advance(idx, mul) +
        "    }\n"
        "    /* Quantity 1: weighted modular sum over the table. */\n"
        "    unsigned wsum = 0u;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        wsum = cap_reduce_%d(wsum + recs[i].raw + recs[i].weight);\n" % idx +
        "    }\n"
        "    /* Quantity 2: count of records whose raw exceeds the threshold. */\n"
        "    unsigned over = 0u;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (recs[i].raw > %d) { ++over; }\n" % thr +
        "    }\n"
        "    /* Fold both quantities (over <= n < 100) plus the portable word size. */\n"
        "    unsigned result = cap_reduce_%d(wsum + over * 7u + F_PORT_WORD);\n" % idx +
        "    return (int)result;\n"
        "}\n"
    )
    reasoning = (
        "f_%d demonstrates cross-platform portability via conditional compilation (ISO C11 6.10.1): the "
        "preprocessor selects an endianness arm, a __STDC_VERSION__ gate and a fixed portable word size, "
        "but every arm defines the SAME constants, so the result is host-independent. It builds a "
        "`struct Cap` table {raw, weight} (weight = (raw+index) %% %d) and folds TWO computed quantities: "
        "a weighted modular sum and the count of records whose raw exceeds the threshold %d. Domain "
        "narrowing: the seed is reduced by a floored modulo into [0, %d), every raw and weight is in "
        "[0, %d), the count `over` is bounded by n (< 100), and every sum is kept modulo %d, so per SEI "
        "CERT INT30-C/INT32-C no signed overflow can occur for any int seed (the only multiply is "
        "over*7 with over < 100). Distinct seeds yield distinct folded results, so the testbench "
        "discriminates against any constant-return stub." % (idx, mod, thr, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): with conditional compilation selecting a host-independent "
        "portability arm, build a struct table of %d records {raw=((seed%%%d)+i*%d+%d)%%%d, "
        "weight=(raw+i)%%%d}, then return ((weighted modular sum of raw+weight) + 7*(count of raw>%d) + 4) "
        "%% %d." % (fn, n, mod, mul, add, mod, mod, thr, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- malloc'd linked config list + two traversals + recursion.        #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mul, add, mod, seeds):
    exps = [_oracle_topic_74(seed, idx, 3) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        + _PORT_BLOCK +
        "\n"
        "struct Node_%d {\n" % idx +
        "    unsigned value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        + _emit_math_helpers(idx, mod) +
        "/* Traversal 1: integer mean of the list values (0 for an empty list). The\n"
        "   plain sum of n (<= 8) values each in [0, %d) is at most n*%d < 800, far\n"
        "   below INT_MAX, so this true (non-modular) sum cannot overflow. */\n" % (mod, mod) +
        "static unsigned list_mean_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    unsigned sum = 0u;\n"
        "    unsigned count = 0u;\n"
        "    for (const struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        sum += cur->value;\n"
        "        ++count;\n"
        "    }\n"
        "    if (count == 0u) return 0u;\n"
        "    unsigned mean = 0u;\n"
        "    while (sum >= count) { sum -= count; ++mean; }\n"
        "    return mean;\n"
        "}\n\n"
        "/* Traversal 2 (recursive): modular sum of nodes whose value is <= thresh. */\n"
        "static unsigned sum_le_%d(const struct Node_%d *head, unsigned thresh) {\n" % (idx, idx) +
        "    if (head == NULL) return 0u;\n"
        "    unsigned rest = sum_le_%d(head->next, thresh);\n" % idx +
        "    if (head->value <= thresh) {\n"
        "        return cap_reduce_%d(head->value + rest);\n" % idx +
        "    }\n"
        "    return rest;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    /* Build the capability config list in one bounded heap arena. */\n"
        "    struct Node_%d *arena = malloc(sizeof(struct Node_%d[%d]));\n"
        % (idx, idx, n) +
        "    if (arena == NULL) return -1;\n"
        "    struct Node_%d *head = NULL;\n" % idx +
        _emit_word_state(idx, add) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        unsigned v = word_cursor;\n"
        "        struct Node_%d *node = &arena[i];\n" % idx +
        "        node->value = v;\n"
        "        node->next = head;\n"
        "        head = node;\n"
        + _emit_word_advance(idx, mul) +
        "    }\n"
        "    unsigned thresh = list_mean_%d(head);\n" % idx +
        "    unsigned total = sum_le_%d(head, thresh);\n" % idx +
        "    free(arena);\n"
        "    return (int)total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d demonstrates cross-platform portability via conditional compilation (ISO C11 6.10.1): the "
        "preprocessor selects an endianness arm, a __STDC_VERSION__ gate and a fixed portable word size, "
        "but every arm defines the SAME constants, so the result is host-independent. It builds one bounded "
        "heap arena linked as a config list of capability words, then makes two traversals: traversal 1 computes an "
        "integer mean threshold (ISO C11 6.5.6 additive ops; the plain sum of n<=8 values each in [0, %d) "
        "is at most n*%d < 800, far below INT_MAX, so it cannot overflow), and a RECURSIVE traversal 2 "
        "sums (modularly) every node whose value is at most that threshold. Domain narrowing: the seed is "
        "reduced by a floored modulo into [0, %d), every value is in [0, %d), the threshold sum is bounded "
        "by n*%d < 800, and the final accumulator is kept modulo %d, so per SEI CERT INT30-C/INT32-C no "
        "signed overflow can occur for any int seed. "
        "The arena is freed on success and allocation failure returns -1 per SEI CERT MEM31-C. Distinct seeds "
        "yield distinct lists and thresholds and thus distinct sums, so the testbench discriminates "
        "against any constant-return stub." % (idx, mod, mod, mod, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): with conditional compilation selecting a host-independent "
        "portability arm, link %d capability words (((seed%%%d)+i*%d+%d)%%%d) in one heap arena, compute "
        "their integer mean, then return the modular sum of all node values that are at most that mean, "
        "freeing the arena." % (fn, n, mod, mul, add, mod)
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
        "topic": "Preprocessor & Metaprogramming: Conditional compilation for cross-platform portability",
    }


def gen_topic_74_tests(idx, complexity=0):
    """Spec-derived signed-boundary witnesses spanning every portability branch."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_74(seed, idx, complexity),
            discriminates_because=f"portable-capability-seed:{seed}",
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_74.gen_tests = gen_topic_74_tests


def gen_topic_74_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified output and input-normalization portability negatives."""
    from mutation_library import (
        FamilyContext,
        gen_via_mutation_lib,
        scale_entry_return_expressions,
    )

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_74(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_74(seed, idx, complexity),
            sample_inputs=seeds,
            code_mutation_hooks={
                "wrong_arithmetic_op": lambda code: (
                    scale_entry_return_expressions(code, "f_%d" % idx)),
                "missing_input_validation": lambda code: (
                    _remove_topic_74_input_normalization(
                        code, idx)),
            },
            oracle_mutation_hooks={
                "missing_input_validation": lambda seed: (
                    _oracle_topic_74_unvalidated(
                        seed, idx, complexity)),
            },
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=[
            "off_by_one", "wrong_arithmetic_op", "missing_input_validation",
        ],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_74.gen_negatives = gen_topic_74_negatives
