"""Topic family: Systems & POSIX -- Socket Programming (TCP/UDP).

Complexity-tiered into FOUR structurally distinct skeletons (complexity 0..3,
clamped internally). Every tier stays on-topic for socket programming by
modelling the PURE-COMPUTATION kernels of TCP/UDP datagram handling -- the parts
that do byte-order packing, header field assembly, and one's-complement
checksumming WITHOUT any syscall -- exactly the deterministic arithmetic that
inet/htonl/the IP+UDP checksum perform internally.

  Level 0 -- baseline: derive four IPv4 octets from the seed (each in [0,256)),
    pack them into a 32-bit host-order address with left shifts, then fold the
    packed address and four octets together into a small scalar digest.
    One helper (octet derivation) + the entry point; single forward pass.

  Level 1 -- + a VALIDATION pre-pass: derive the octets, then a second helper
    classifies each octet as "reserved" (a multicast-style predicate: octet in
    the [224,255] high range OR octet == 0) and the main routine accumulates a
    digest only over the NON-reserved octets, plus a count of reserved ones.
    Adds a predicate helper and a filtered two-stage shape.

  Level 2 -- a header STRUCT array + a one's-complement checksum (the UDP/IP
    16-bit checksum kernel): build an array of `struct Word16` header words from
    the seed, sum them with end-around carry folding into 16 bits, take the
    one's complement, and combine that checksum with a second computed quantity
    (the number of words whose value exceeds the running half-sum). A record
    type + a folded carry loop + a second statistic = a richer composition.

  Level 3 -- a heap singly-linked list of datagram records + two traversals +
    recursion: allocate one exact `struct Seg` arena (values derived from the
    seed), link it as a list, traverse once to total the payload sizes (deriving
    an integer mean window), then RECURSIVELY walk the list summing only the
    segments whose size is <= that mean (a flow-control-window style select),
    returning that sum mod a bound. Pointer-linked structure + recursive
    accumulator + explicit free walk.

Every level: self-complete warning-clean ISO C11 (bare <angle-bracket> includes,
own helpers), entry fn f_{idx}(int seed) returning a scalar int, discriminating
(>=4 asserts, >=2 distinct expected values from a Python oracle that EXACTLY
mirrors the C bit-for-bit), F6-overflow-safe (every octet/word bounded in a
small range by a floored-modulo map, all accumulators reduced mod a small bound,
no two-param multiply of unbounded values, no unbounded summation), and frees
every allocation on every path (no ASan leak). Cites ISO C11 6.5.7 (shifts) /
6.2.6.2 (one's complement) and SEI CERT INT30-C/INT31-C/INT32-C/MEM31-C.
"""

from functools import lru_cache


def family_topic_55(idx, complexity=0):
    """Return a verified strict-C quadruplet for the socket-programming family.

    Args:
      idx: sample index; parameterizes the entry-fn name and all constants.
      complexity: 0..3 (clamped); selects one of four structurally distinct
        code skeletons, progressively more complex.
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


_TOPIC = "Systems & POSIX: Socket Programming (TCP/UDP)"


def _floor_mod(x, m):
    """Floored (non-negative) modulo, matching the C ((x % m) + m) % m idiom."""
    return ((x % m) + m) % m


def _oracle_topic_55(seed, idx, complexity=0):
    """Mirror every socket-kernel tier exactly."""
    tier = max(0, min(int(complexity), 3))
    if tier < 2:
        mul = 1 + (idx % 7)
        add = idx % 13
        digest_mod = 251 + (idx % 5)
        s = _floor_mod(seed, 256)
        octets = [_floor_mod(s + i * mul + add, 256) for i in range(4)]
        if tier == 0:
            addr = 0
            for octet in octets:
                addr = ((addr << 8) | octet) & 0xFFFFFFFF
            xor_fold = 0
            positional = 0
            for i, octet in enumerate(octets):
                xor_fold ^= octet
                positional = (positional + octet * (i + 1)) % digest_mod
            address_fold = (addr ^ (addr >> 16)) & 0xFFFF
            return (xor_fold + positional + address_fold) % digest_mod
        digest = 0
        reserved = 0
        for i, octet in enumerate(octets):
            if octet >= 224 or octet == 0:
                reserved += 1
            else:
                digest = (digest + octet * (i + 1)) % digest_mod
        return (digest + reserved * 7) % digest_mod

    if tier == 2:
        nwords = 6 + (idx % 4)
        mul = 1 + (idx % 11)
        add = idx % 17
        s = _floor_mod(seed, 65536)
        words = [_floor_mod(s + i * mul + add, 65536) for i in range(nwords)]
        acc = 0
        for word in words:
            acc += word
            acc = (acc & 0xFFFF) + (acc >> 16)
        acc = (acc & 0xFFFF) + (acc >> 16)
        checksum = (~acc) & 0xFFFF
        half = 0
        exceed = 0
        for word in words:
            if word > half:
                exceed += 1
            half = (half + (word >> 1)) & 0xFFFF
        return (checksum + exceed * 131) % 65521

    nseg = 5 + (idx % 5)
    mul = 1 + (idx % 9)
    add = idx % 19
    size_mod = 200 + (idx % 50)
    out_mod = 251 + (idx % 5)
    s = _floor_mod(seed, size_mod)
    sizes = [_floor_mod(s + i * mul + add, size_mod) for i in range(nseg)]
    window = sum(sizes) // len(sizes)
    return sum(size for size in sizes if size <= window) % out_mod


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Return eight signed seeds covering reserved and ordinary octets."""
    add = idx % 13
    selected = [-2147483648, 2147483647, (-add) % 256, (224 - add) % 256]
    candidates = (-2147483647, 2147483646, -65536, -257, -100, -42, -17,
                  -8, -3, -1, 1, 3, 8, 17, 42, 100, 223, 255, 256, 65535)
    for seed in candidates:
        if len(selected) == 8:
            break
        if seed not in selected:
            selected.append(seed)
    seeds = tuple(selected)
    if len(seeds) != 8:
        raise ValueError("topic 55 cannot find eight distinct signed seeds")
    for tier in range(4):
        if len({_oracle_topic_55(seed, idx, tier) for seed in seeds}) < 2:
            raise ValueError("topic 55 seeds do not discriminate tier %d" % tier)
    first_octets = [(_floor_mod(seed, 256) + add) % 256 for seed in seeds]
    if not any(octet == 0 or octet >= 224 for octet in first_octets):
        raise ValueError("topic 55 seeds do not cover reserved octets")
    if not any(0 < octet < 224 for octet in first_octets):
        raise ValueError("topic 55 seeds do not cover ordinary octets")
    return seeds


# --------------------------------------------------------------------------- #
# Level 0 -- derive 4 octets, pack host-order address, fold into a digest.     #
# --------------------------------------------------------------------------- #
def _level0(idx, fn):
    # Per-octet derivation constants (vary by idx; bounded so octet in [0,256)).
    mul = 1 + (idx % 7)        # 1..7
    add = idx % 13             # 0..12
    digest_mod = 251 + (idx % 5)   # 251..255 (a small prime-ish bound)

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_55(seed, idx, 0) for seed in seeds]

    code = (
        "#include <stdint.h>\n"
        "#include <stddef.h>\n\n"
        "/* Derive octet i (0..3) of the seed-driven IPv4 address; always in [0,256). */\n"
        "static int octet_%d(int seed, int i) {\n" % idx +
        "    int s = ((seed %% 256) + 256) %% 256;\n"
        "    return (((s + i * %d + %d) %% 256) + 256) %% 256;\n" % (mul, add) +
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    /* Pack A.B.C.D into a host-order 32-bit address (ISO C11 6.5.7 shifts,\n"
        "       shift counts < 32, operand is uint32_t so no UB). */\n"
        "    uint32_t addr = 0u;\n"
        "    int octets[4];\n"
        "    for (int i = 0; i < 4; ++i) {\n"
        "        octets[i] = octet_%d(seed, i);\n" % idx +
        "        addr = (addr << 8) | (uint32_t)octets[i];\n"
        "    }\n"
        "    /* Fold both the octets and the packed address into the result. */\n"
        "    int x = 0;\n"
        "    int acc = 0;\n"
        "    for (int i = 0; i < 4; ++i) {\n"
        "        int o = octets[i];\n"
        "        x ^= o;\n"
        "        /* o < 256, (i+1) <= 4, so o*(i+1) < 1024: no overflow (INT32-C). */\n"
        "        acc = (acc + o * (i + 1)) %% %d;\n" % digest_mod +
        "    }\n"
        "    uint32_t address_fold = (addr ^ (addr >> 16)) & 0xFFFFu;\n"
        "    return (int)(((uint32_t)x + (uint32_t)acc + address_fold) %% %du);\n" % digest_mod +
        "}\n"
    )
    reasoning = (
        "f_%d models the pure-computation kernel of socket address handling: it derives "
        "four IPv4 octets from the seed via a floored modular map (octet_%d returns a value in "
        "[0,256) for ANY seed sign, mirroring the C ((s%%256)+256)%%256), packs them into a "
        "host-order 32-bit address with left shifts (ISO C11 6.5.7: the operand is uint32_t and "
        "every shift count is < 32, so no undefined behaviour), then folds the octets into a small "
        "digest; the packed address is load-bearing through a 16-bit fold. Each octet is < 256 "
        "and the positional weight (i+1) <= 4, so every product "
        "o*(i+1) < 1024 and every accumulator is reduced modulo %d, so per SEI CERT INT30-C/INT32-C "
        "no signed overflow can occur. There is no allocation and no syscall. Distinct seeds yield "
        "distinct digests, so the testbench discriminates against any constant-return stub."
        % (idx, idx, digest_mod)
    )
    instruction = (
        "Implement int %s(int seed): derive four IPv4 octets from the seed "
        "(octet i = ((seed%%256)+i*%d+%d)%%256), pack them into a host-order 32-bit address, then "
        "return a small digest folding the packed address, XOR of all octets, and a positional "
        "additive mix, reduced mod %d)." % (fn, mul, add, digest_mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- + a reserved-octet validation pre-pass (predicate + filter).      #
# --------------------------------------------------------------------------- #
def _level1(idx, fn):
    mul = 1 + (idx % 7)
    add = idx % 13
    digest_mod = 251 + (idx % 5)

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_55(seed, idx, 1) for seed in seeds]

    code = (
        "#include <stdint.h>\n"
        "#include <stddef.h>\n\n"
        "/* Derive octet i (0..3) of the seed-driven IPv4 address; always in [0,256). */\n"
        "static int octet_%d(int seed, int i) {\n" % idx +
        "    int s = ((seed %% 256) + 256) %% 256;\n"
        "    return (((s + i * %d + %d) %% 256) + 256) %% 256;\n" % (mul, add) +
        "}\n\n"
        "/* Reserved-octet predicate: multicast-style high range [224,255] or zero. */\n"
        "static int is_reserved_%d(int o) {\n" % idx +
        "    return (o >= 224 || o == 0) ? 1 : 0;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    int octets[4];\n"
        "    int reserved_flags[4];\n"
        "    /* Validation pre-pass: derive and classify every octet. */\n"
        "    for (int i = 0; i < 4; ++i) {\n"
        "        octets[i] = octet_%d(seed, i);\n" % idx +
        "        reserved_flags[i] = is_reserved_%d(octets[i]);\n" % idx +
        "    }\n"
        "    /* Filter pass: digest ordinary octets and count reserved octets. */\n"
        "    int digest = 0;\n"
        "    int reserved = 0;\n"
        "    for (int i = 0; i < 4; ++i) {\n"
        "        int o = octets[i];\n"
        "        if (reserved_flags[i]) {\n"
        "            ++reserved;\n"
        "        } else {\n"
        "            /* o < 256, (i+1) <= 4, so o*(i+1) < 1024: no overflow (INT32-C). */\n"
        "            digest = (digest + o * (i + 1)) %% %d;\n" % digest_mod +
        "        }\n"
        "    }\n"
        "    /* reserved <= 4, so reserved*7 <= 28: no overflow. */\n"
        "    return (digest + reserved * 7) %% %d;\n" % digest_mod +
        "}\n"
    )
    reasoning = (
        "f_%d extends the socket-address kernel with a validation pre-pass. It derives four "
        "IPv4 octets via a floored modular map (octet_%d returns a value in [0,256) for any seed sign, "
        "mirroring ((s%%256)+256)%%256), then a validation pre-pass uses is_reserved to classify "
        "every octet before a separate filter pass. The predicate classifies each octet as "
        "reserved iff it is in the multicast-style high range [224,255] or is zero -- per ISO C11 6.5.8 "
        "relational comparisons. The main loop is a two-stage filter: it accumulates a positional digest "
        "ONLY over the non-reserved octets and separately counts the reserved ones. Each octet is < 256 "
        "and (i+1) <= 4, so o*(i+1) < 1024; the reserved count is <= 4 so reserved*7 <= 28; every "
        "accumulator is reduced modulo %d, so per SEI CERT INT30-C/INT32-C no signed overflow occurs. No "
        "allocation, no syscall. Distinct seeds yield distinct results, so the testbench discriminates "
        "against any constant-return stub; the signed witness set exercises both reserved and "
        "ordinary predicate outcomes." % (idx, idx, digest_mod)
    )
    instruction = (
        "Implement int %s(int seed): derive four IPv4 octets (octet i = "
        "((seed%%256)+i*%d+%d)%%256), classify each as reserved iff it is in [224,255] or is zero, "
        "accumulate a positional digest over the non-reserved octets, and return that digest plus "
        "(reserved_count * 7), reduced mod %d." % (fn, mul, add, digest_mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- header struct array + one's-complement (UDP/IP) checksum kernel.  #
# --------------------------------------------------------------------------- #
def _level2(idx, fn):
    nwords = 6 + (idx % 4)     # 6..9 header words
    mul = 1 + (idx % 11)       # 1..11
    add = idx % 17             # 0..16

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_55(seed, idx, 2) for seed in seeds]

    code = (
        "#include <stdint.h>\n"
        "#include <stddef.h>\n\n"
        "struct Word16_%d {\n" % idx +
        "    uint32_t value;\n"
        "};\n\n"
        "/* Derive header word i; a 16-bit quantity in [0, 65536). */\n"
        "static uint32_t word_%d(int seed, int i) {\n" % idx +
        "    int s = ((seed %% 65536) + 65536) %% 65536;\n"
        "    int v = (((s + i * %d + %d) %% 65536) + 65536) %% 65536;\n" % (mul, add) +
        "    return (uint32_t)v;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % nwords +
        "    /* Build the header-word array (the words to be checksummed). */\n"
        "    struct Word16_%d words[%d];\n" % (idx, nwords) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        words[i].value = word_%d(seed, (int)i);\n" % idx +
        "    }\n"
        "    /* RFC 1071 one's-complement 16-bit checksum with end-around carry.\n"
        "       Each word < 2^16 and the carry is folded back every iteration, so\n"
        "       acc stays < 2^17 and never overflows uint32_t (SEI CERT INT30-C). */\n"
        "    uint32_t acc = 0u;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        acc += words[i].value;\n"
        "        acc = (acc & 0xFFFFu) + (acc >> 16);\n"
        "    }\n"
        "    acc = (acc & 0xFFFFu) + (acc >> 16);\n"
        "    uint32_t cs = (~acc) & 0xFFFFu; /* one's complement (ISO C11 6.2.6.2) */\n"
        "    /* Second statistic: words exceeding the running half-sum. */\n"
        "    uint32_t half = 0u;\n"
        "    int exceed = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (words[i].value > half) ++exceed;\n"
        "        half = (half + (words[i].value >> 1)) & 0xFFFFu;\n"
        "    }\n"
        "    /* cs < 2^16, exceed <= %d so exceed*131 <= %d: combination fits. */\n" % (nwords, nwords * 131) +
        "    return (int)((cs + (uint32_t)(exceed * 131)) % 65521u);\n"
        "}\n"
    )
    reasoning = (
        "f_%d implements the UDP/IP one's-complement checksum kernel (RFC 1071), the central "
        "pure-computation step of datagram integrity. It builds an array of %d `struct Word16` header "
        "words, each derived from the seed by a floored modular map into [0, 65536) (mirroring the C "
        "((s%%65536)+65536)%%65536). The checksum sums the words into a uint32 accumulator and folds "
        "the end-around carry back into 16 bits every iteration, so acc stays below 2^17 and can never "
        "overflow (SEI CERT INT30-C), then takes the one's complement masked to 16 bits (ISO C11 "
        "6.2.6.2). A second pass counts the words exceeding a running half-sum (ISO C11 6.5.8 relational "
        "comparison). The checksum is < 2^16 and the exceed count is <= %d so exceed*131 is bounded; the "
        "final combination is reduced mod 65521 (the largest prime < 2^16), so nothing overflows. No "
        "allocation, no syscall. Distinct seeds yield distinct checksums and thus distinct results, so "
        "the testbench discriminates against any constant-return stub."
        % (idx, nwords, nwords)
    )
    instruction = (
        "Implement int %s(int seed): build an array of %d 16-bit header words "
        "(word i = ((seed%%65536)+i*%d+%d)%%65536), compute their RFC 1071 one's-complement 16-bit "
        "checksum (sum with end-around carry, then complement), count the words exceeding the running "
        "half-sum, and return (checksum + count*131) mod 65521." % (fn, nwords, mul, add)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- heap linked list of datagram segments + two passes + recursion.  #
# --------------------------------------------------------------------------- #
def _level3(idx, fn):
    nseg = 5 + (idx % 5)      # 5..9 segments
    mul = 1 + (idx % 9)       # 1..9
    add = idx % 19            # 0..18
    size_mod = 200 + (idx % 50)   # payload sizes in [0, size_mod), size_mod < 250
    out_mod = 251 + (idx % 5)     # final reduction bound

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_55(seed, idx, 3) for seed in seeds]

    code = (
        "#include <stdint.h>\n"
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Seg_%d {\n" % idx +
        "    int size;\n"
        "    struct Seg_%d *next;\n" % idx +
        "};\n\n"
        "/* Derive segment i's payload size; always in [0, %d). */\n" % size_mod +
        "static int seg_size_%d(int seed, int i) {\n" % idx +
        "    int s = ((seed %% %d) + %d) %% %d;\n" % (size_mod, size_mod, size_mod) +
        "    return (((s + i * %d + %d) %% %d) + %d) %% %d;\n" % (mul, add, size_mod, size_mod, size_mod) +
        "}\n\n"
        "/* Pass 1: integer mean of the segment sizes (0 for an empty list).\n"
        "   Each size < %d and the count <= %d, so the total < %d: no overflow. */\n"
        % (size_mod, nseg, size_mod * nseg) +
        "static int mean_window_%d(const struct Seg_%d *head) {\n" % (idx, idx) +
        "    int total = 0;\n"
        "    int count = 0;\n"
        "    for (const struct Seg_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        total += cur->size;\n"
        "        ++count;\n"
        "    }\n"
        "    if (count == 0) return 0;\n"
        "    return total / count;\n"
        "}\n\n"
        "/* Pass 2 (recursive): sum segment sizes that fit within the window. */\n"
        "static int sum_within_%d(const struct Seg_%d *head, int window) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    int rest = sum_within_%d(head->next, window);\n" % idx +
        "    if (head->size <= window) return head->size + rest;\n"
        "    return rest;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % nseg +
        "    struct Seg_%d *nodes = malloc(n * sizeof *nodes);\n" % idx +
        "    if (nodes == NULL) return -1;\n"
        "    struct Seg_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        nodes[i].size = seg_size_%d(seed, (int)i);\n" % idx +
        "        nodes[i].next = head;\n"
        "        head = &nodes[i];\n"
        "    }\n"
        "    int window = mean_window_%d(head);\n" % idx +
        "    /* Total summed across <= %d segments each < %d, so < %d: no overflow. */\n"
        % (nseg, size_mod, size_mod * nseg) +
        "    int acc = sum_within_%d(head, window);\n" % idx +
        "    free(nodes);\n"
        "    return acc %% %d;\n" % out_mod +
        "}\n"
    )
    reasoning = (
        "f_%d models a TCP-style flow-control selection over a heap-linked list of datagram "
        "segments. It allocates one exact `struct Seg` arena, then links one node per segment whose "
        "payload size is derived from the "
        "seed by a floored modular map into [0, %d) (mirroring the C ((s%%%d)+%d)%%%d) and pushes each "
        "onto the list. Pass 1 (mean_window) traverses once to total the sizes and derive the integer "
        "mean window; because each size < %d and there are <= %d segments, the total is < %d so per SEI "
        "CERT INT30-C/INT32-C no signed overflow can occur (ISO C11 6.5.6 additive ops). Pass 2 "
        "(sum_within) RECURSIVELY walks the list summing only the segments whose size is at most the "
        "window -- a congestion-window-style select using ISO C11 6.5.8 relational comparison -- and the "
        "result is reduced mod %d. The arena is freed before return; OOM returns before ownership, per "
        "SEI CERT MEM31-C (no leak, no double free). Distinct seeds yield distinct lists, windows, and sums, "
        "so the testbench discriminates against any constant-return stub."
        % (idx, size_mod, size_mod, size_mod, size_mod, size_mod, nseg, size_mod * nseg, out_mod)
    )
    instruction = (
        "Implement int %s(int seed): build a heap singly-linked list of %d datagram segments "
        "(segment i size = ((seed%%%d)+i*%d+%d)%%%d), compute the integer mean of the sizes, then "
        "return (sum of all segment sizes that are at most that mean) mod %d." %
        (fn, nseg, size_mod, mul, add, size_mod, out_mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                  #
# --------------------------------------------------------------------------- #
def _pack(idx, fn, code, reasoning, instruction, seeds, exps):
    if len(seeds) != 8 or len(set(exps)) < 2:
        raise ValueError("topic 55 oracle seeds do not discriminate")
    asserts = "\n".join(
        "    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps)
    )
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
        "topic": _TOPIC,
    }


def gen_topic_55_tests(idx, complexity=0):
    """Spec-derived signed seeds spanning every socket-kernel tier."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_55(seed, idx, complexity),
            discriminates_because=f"socket-kernel-seed:{seed}",
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_55.gen_tests = gen_topic_55_tests


def gen_topic_55_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for socket-kernel computations."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_55(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_55(seed, idx, complexity),
            sample_inputs=seeds,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_55.gen_negatives = gen_topic_55_negatives
