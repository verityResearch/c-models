"""Topic family: Low-Level Kernel/Embedded Logic: MMU page table mapping logic.

Four structurally DISTINCT skeletons (not just different constants), selected by
`complexity` (0..3, clamped internally). Every level models a small MMU
page-table: virtual-page numbers (VPNs) are mapped to physical-frame numbers
(PFNs) and the levels translate / fold / analyze those mappings.

  Level 0 -- baseline: build a small fixed-size page table (array of PFN entries
    indexed by VPN) from the seed, then translate a deterministic stream of VPN
    accesses through it, returning the sum of the resulting physical frame
    numbers. One static helper (the per-entry PFN map) + a single forward
    translation pass.

  Level 1 -- + a validity/permission FILTER stage: each page-table entry now also
    carries a "present" flag; build the table, then a SECOND pass translates the
    access stream but only accumulates frames whose entry is present (a page
    fault on an absent entry contributes nothing). Adds a record type
    (struct Pte) and a two-stage build->filter shape absent at level 0.

  Level 2 -- richer structure + a second computed quantity: a two-level page
    table (a directory of small leaf tables). Walk the directory, translate the
    access stream, and fold TWO quantities -- the sum of mapped frames AND a
    count of directory hits -- combining them into one returned scalar. A
    different control-flow shape (two-level walk) and a second accumulator.

  Level 3 -- heap / linked-list variant: model the page table as a genuinely
    sparse hashed set of `struct PteNode` buckets backed by one bounded arena,
    leave one seed-derived VPN residue class unmapped, then translate the access
    stream by hash-lookup, summing resolved frames over the chains before freeing
    the arena. A pointer-linked structure, lookup walk, and explicit free path.

Every level is self-complete warning-clean ISO C11, returns a scalar int from
f_{idx}(int seed), discriminates on seed (>=4 asserts, >=2 distinct expected
values from a Python oracle that EXACTLY mirrors the C bit-for-bit), is
F6-overflow-safe (all VPNs/PFNs bounded in [0, mod) with mod < ~64 via FLOORED
modulo applied to the seed first, fixed small counts, no two-param multiply of
unbounded values, no unbounded accumulation), and frees every malloc.
"""

from functools import lru_cache


def family_topic_68(idx, complexity=0):
    """Return a verified strict-C quadruplet for the MMU-page-table family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    # Page-table geometry (deterministic in idx). All small so every derived
    # quantity provably stays well inside int range.
    n_entries = 6 + (idx % 4)        # 6..9 page-table entries (VPN range)
    n_access = 5 + (idx % 5)         # 5..9 translation accesses
    pfn_mul = 1 + (idx % 7)          # 1..7   PFN derivation multiplier
    pfn_add = idx % 11               # 0..10  PFN derivation offset
    mod = 32 + (idx % 24)            # 32..55 frame-number modulus (PFN < mod)

    if complexity == 0:
        return _level0(idx, fn, n_entries, n_access, pfn_mul, pfn_add, mod)
    if complexity == 1:
        return _level1(idx, fn, n_entries, n_access, pfn_mul, pfn_add, mod)
    if complexity == 2:
        return _level2(idx, fn, n_entries, n_access, pfn_mul, pfn_add, mod)
    return _level3(idx, fn, n_entries, n_access, pfn_mul, pfn_add, mod)


# --------------------------------------------------------------------------- #
# Shared oracle helpers (mirror the C bit-for-bit).                           #
# --------------------------------------------------------------------------- #
def _floor_seed(seed, mod):
    """Floored (non-negative) seed reduction; matches C's truncated `%` for any
    seed sign. Identical to `seed % mod` for non-negative seeds, and keeps the
    C/Python oracle in agreement when the F6 audit forces a negative or
    near-INT_MAX seed."""
    return ((seed % mod) + mod) % mod


def _c_seed_init(modulus):
    """Emit an entry-local INT_MIN-safe floor-mod map."""
    return (
        "    int s;\n"
        + "    if (seed >= 0) {\n"
        + "        s = (int)((unsigned int)seed %% %du);\n" % modulus
        + "    } else {\n"
        + "        unsigned int magnitude = 0u - (unsigned int)seed;\n"
        + "        unsigned int rem = magnitude %% %du;\n" % modulus
        + "        s = rem == 0u ? 0 : (int)(%du - rem);\n" % modulus
        + "    }\n"
    )


def _c_reduce(idx, modulus):
    """Emit a bounded reduction whose argument can stay a plain local."""
    return (
        "static int reduce_%d(int value) {\n" % idx
        + "    while (value >= %d) value -= %d;\n" % (modulus, modulus)
        + "    return value;\n"
        + "}\n"
    )


def _c_access_vpn(bound):
    """Emit a proof-friendly reduction of s + 3*j into one VPN."""
    return (
        "        int vpn = s;\n"
        "        vpn += j;\n"
        "        vpn += j;\n"
        "        vpn += j;\n"
        "        while (vpn >= %d) vpn -= %d;\n" % (bound, bound)
    )


def _pfn_of(vpn, s, pfn_mul, pfn_add, mod):
    """Physical frame number mapped to virtual page `vpn` (in [0, mod))."""
    return (s + vpn * pfn_mul + pfn_add) % mod


def _vpn_of_access(s, j, n_entries):
    """Virtual page number of the j-th access in the deterministic stream
    (in [0, n_entries))."""
    return (s + j * 3) % n_entries


def _topic_68_params(idx):
    """Return the bounded geometry shared by every topic-68 tier."""
    return (
        6 + (idx % 4), 5 + (idx % 5), 1 + (idx % 7),
        idx % 11, 32 + (idx % 24),
    )


def _topic_68_observation(seed, idx):
    """Return all tier outputs and their load-bearing predicate outcomes."""
    n_entries, n_access, pfn_mul, pfn_add, mod = _topic_68_params(idx)
    s = _floor_seed(seed, mod)
    table = [_pfn_of(vpn, s, pfn_mul, pfn_add, mod)
             for vpn in range(n_entries)]
    accesses = [_vpn_of_access(s, j, n_entries) for j in range(n_access)]
    wrap_states = {
        s + vpn * pfn_mul + pfn_add >= mod for vpn in range(n_entries)
    }
    out0 = sum(table[vpn] for vpn in accesses)

    present = [((vpn + s) % 2 == 0) for vpn in range(n_entries)]
    present_states = {present[vpn] for vpn in accesses}
    out1 = sum(table[vpn] for vpn in accesses if present[vpn])

    n_leaf = 3 + (idx % 3)
    n_dir = 3 + (idx % 2)
    total_pages = n_dir * n_leaf
    directory = [_pfn_of(vpn, s, pfn_mul, pfn_add, mod)
                 for vpn in range(total_pages)]
    directory_accesses = [
        _vpn_of_access(s, j, total_pages) for j in range(n_access)
    ]
    dir_states = {
        vpn // n_leaf < n_dir // 2 for vpn in directory_accesses
    }
    out2 = (
        sum(directory[vpn] for vpn in directory_accesses)
        + 2 * sum(vpn // n_leaf < n_dir // 2 for vpn in directory_accesses)
    )

    mapped = [((vpn + s + idx) % 3 != 0) for vpn in range(n_entries)]
    lookup_states = {mapped[vpn] for vpn in accesses}
    out3 = sum(table[vpn] for vpn in accesses if mapped[vpn])
    return (
        (out0, out1, out2, out3),
        (wrap_states, present_states, dir_states, lookup_states),
    )


def _oracle_topic_68(seed, idx, complexity=0):
    """Mirror the selected MMU tier exactly."""
    tier = max(0, min(int(complexity), 3))
    return _topic_68_observation(seed, idx)[0][tier]


_MISSING_BOUNDS_EXPECTATION = {"failure_kind": "missing_bounds_check"}


def _missing_bounds_witness_oracle(seed, idx, complexity):
    """Mark witnesses whose tier-local omitted reduction indexes out of range."""
    tier = max(0, min(int(complexity), 3))
    if tier < 3:
        return dict(_MISSING_BOUNDS_EXPECTATION)
    n_entries, n_access, _mul, _add, mod = _topic_68_params(idx)
    n_buckets = 4 + idx % 3
    s = _floor_seed(seed, mod)
    if any(_vpn_of_access(s, j, n_entries) >= n_buckets
           for j in range(n_access)):
        return dict(_MISSING_BOUNDS_EXPECTATION)
    return _oracle_topic_68(seed, idx, tier)


def _remove_topic_68_vpn_bound(source, idx, complexity):
    """Remove the access or bucket reduction used by the selected tier."""
    tier = max(0, min(int(complexity), 3))
    n_entries, _n_access, _mul, _add, _mod = _topic_68_params(idx)
    if tier == 2:
        n_leaf = 3 + idx % 3
        n_dir = 3 + idx % 2
        bound = n_dir * n_leaf
    else:
        bound = n_entries
    if tier == 0:
        source = source.replace(
            "#include <stddef.h>\n", "#include <stddef.h>\n#include <stdlib.h>\n", 1)
        source = source.replace(
            "    int table[%d];\n" % n_entries,
            "    int *table = malloc(sizeof(int[%d]));\n"
            "    if (table == NULL) return -1;\n" % n_entries,
            1,
        )
        source = source.replace(
            "    return total;\n", "    free(table);\n    return total;\n", 1)
    elif tier == 1:
        source = source.replace(
            "#include <stddef.h>\n", "#include <stddef.h>\n#include <stdlib.h>\n", 1)
        source = source.replace(
            "    struct Pte_%d table[%d];\n" % (idx, n_entries),
            "    struct Pte_%d *table = malloc(sizeof(struct Pte_%d[%d]));\n"
            "    if (table == NULL) return -1;\n" % (idx, idx, n_entries),
            1,
        )
        source = source.replace(
            "    return total;\n", "    free(table);\n    return total;\n", 1)
    elif tier == 2:
        source = source.replace(
            "#include <stddef.h>\n", "#include <stddef.h>\n#include <stdlib.h>\n", 1)
        source = source.replace(
            "    int directory[%d][%d];\n" % (n_dir, n_leaf),
            "    int (*directory)[%d] = malloc(sizeof(int[%d][%d]));\n"
            "    if (directory == NULL) return -1;\n" % (n_leaf, n_dir, n_leaf),
            1,
        )
        source = source.replace(
            "    return frame_sum + dir_hits + dir_hits;\n",
            "    int result = frame_sum + dir_hits + dir_hits;\n"
            "    free(directory);\n    return result;\n",
            1,
        )
    else:
        n_buckets = 4 + idx % 3
        source = source.replace(
            "    struct PteNode_%d *buckets[%d];\n" % (idx, n_buckets),
            "    struct PteNode_%d **buckets = malloc(sizeof(*buckets) * %dU);\n"
            "    if (buckets == NULL) return -1;\n" % (idx, n_buckets),
            1,
        )
        source = source.replace(
            "    if (arena == NULL) return -1;\n",
            "    if (arena == NULL) { free(buckets); return -1; }\n",
            1,
        )
        source = source.replace(
            "    free(arena);\n    return total;\n",
            "    free(arena);\n    free(buckets);\n    return total;\n",
            1,
        )
    if tier < 3:
        safe = _c_access_vpn(bound)
        if source.count(safe) != 1:
            raise ValueError("topic-68 access reduction is not unique")
        return source.replace(safe, "        int vpn = s + j * 3;\n", 1)
    n_buckets = 4 + idx % 3
    safe = (
        "        int bucket = vpn;\n"
        "        while (bucket >= %d) bucket -= %d;\n" % (n_buckets, n_buckets)
        + "        struct PteNode_%d *cur = buckets[bucket];\n" % idx
    )
    unsafe = (
        "        struct PteNode_%d *cur = buckets[vpn];\n" % idx
    )
    if source.count(safe) != 1:
        raise ValueError("topic-68 bucket reduction is not unique")
    return source.replace(safe, unsafe, 1)


def _topic_68_branch_states(seed, idx):
    """Return PFN-wrap, present, directory, and lookup predicate states."""
    return _topic_68_observation(seed, idx)[1]


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Construct eight signed-boundary witnesses covering every MMU branch."""
    mod = _topic_68_params(idx)[4]
    candidates = (-2147483648, 2147483647, *range(mod))
    chosen = []
    branch_sets = [set() for _ in range(4)]
    output_sets = [set() for _ in range(4)]
    for seed in candidates:
        outputs, branches = _topic_68_observation(seed, idx)
        useful = (
            len(chosen) < 2
            or any(not states <= branch_sets[tier]
                   for tier, states in enumerate(branches))
            or any(len(output_sets[tier]) < 2
                   and output not in output_sets[tier]
                   for tier, output in enumerate(outputs))
        )
        if useful:
            chosen.append(seed)
            for tier in range(4):
                branch_sets[tier].update(branches[tier])
                output_sets[tier].add(outputs[tier])
        if (all(states == {False, True} for states in branch_sets)
                and all(len(outputs_for_tier) >= 2
                        for outputs_for_tier in output_sets)):
            break
    else:
        raise ValueError("topic 68 could not construct complete witnesses")

    for seed in candidates:
        if len(chosen) == 8:
            break
        if seed not in chosen:
            chosen.append(seed)
    if len(chosen) != 8:
        raise ValueError("topic 68 requires exactly eight witnesses")
    return tuple(chosen)


# --------------------------------------------------------------------------- #
# Level 0 -- baseline: flat page table + single translation pass.            #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n_entries, n_access, pfn_mul, pfn_add, mod):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_68(seed, idx, 0) for seed in seeds]

    code = (
        "#include <stddef.h>\n\n"
        + _c_reduce(idx, mod) + "\n"
        "int %s(int seed) {\n" % fn +
        _c_seed_init(mod) +
        "    int table[%d];\n" % n_entries +
        "    int pfn = s + %d;\n" % pfn_add +
        "    pfn = reduce_%d(pfn);\n" % idx +
        "    for (int vpn = 0; vpn < %d; ++vpn) {\n" % n_entries +
        "        table[vpn] = pfn;\n"
        "        pfn += %d;\n" % pfn_mul +
        "        pfn = reduce_%d(pfn);\n" % idx +
        "    }\n"
        "    /* Translate a deterministic access stream and sum the mapped frames. */\n"
        "    int total = 0;\n"
        "    for (int j = 0; j < %d; ++j) {\n" % n_access +
        _c_access_vpn(n_entries) +
        "        total += table[vpn];\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d models a flat single-level MMU page table for %d virtual pages. The seed is reduced "
        "with floored modulo into s in [0, %d); each page-table entry maps a virtual page number to "
        "a physical frame number ((s + vpn*%d + %d) %% %d), which is bounded in [0, %d). A "
        "deterministic stream of %d accesses, each a VPN in [0, %d), is translated through the table "
        "and the resolved frame numbers are summed. Per SEI CERT INT30-C/INT32-C every frame is "
        "bounded below %d and the running total over a fixed %d accesses cannot exceed %d, far inside "
        "int range, so no signed overflow occurs (ISO C11 6.5.5 multiplicative and 6.5.6 additive "
        "operators on in-range operands). The VPN index is taken modulo %d so every table[] access "
        "is in bounds per ARR30-C. Distinct seeds yield distinct frame-sums, so the testbench "
        "discriminates against any constant-return stub." %
        (idx, n_entries, mod, pfn_mul, pfn_add, mod, mod, n_access, n_entries, mod, n_access,
         mod * n_access, n_entries)
    )
    instruction = (
        "Implement int %s(int seed): build a flat MMU page table of %d entries where entry[vpn] = "
        "((seed%%%d)+vpn*%d+%d)%%%d, then translate %d deterministic accesses (access j -> VPN "
        "(s+j*3)%%%d) and return the sum of the mapped physical frame numbers." %
        (fn, n_entries, mod, pfn_mul, pfn_add, mod, n_access, n_entries)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- + present-bit FILTER stage (struct Pte, two passes).            #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n_entries, n_access, pfn_mul, pfn_add, mod):
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_68(seed, idx, 1) for seed in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "struct Pte_%d {\n" % idx +
        "    int pfn;\n"
        "    int present;\n"
        "};\n\n"
        + _c_reduce(idx, mod) + "\n"
        "int %s(int seed) {\n" % fn +
        _c_seed_init(mod) +
        "    struct Pte_%d table[%d];\n" % (idx, n_entries) +
        "    /* Stage 1: build each page-table entry with its frame and present bit. */\n"
        "    int pfn = s + %d;\n" % pfn_add +
        "    pfn = reduce_%d(pfn);\n" % idx +
        "    for (int vpn = 0; vpn < %d; ++vpn) {\n" % n_entries +
        "        table[vpn].pfn = pfn;\n"
        "        table[vpn].present = (((unsigned int)(vpn + s) & 1u) == 0u);\n"
        "        pfn += %d;\n" % pfn_mul +
        "        pfn = reduce_%d(pfn);\n" % idx +
        "    }\n"
        "    /* Stage 2: translate accesses, accumulating only present (mapped) pages. */\n"
        "    int total = 0;\n"
        "    for (int j = 0; j < %d; ++j) {\n" % n_access +
        _c_access_vpn(n_entries) +
        "        if (table[vpn].present) {\n"
        "            total += table[vpn].pfn;\n"
        "        }\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d models a single-level page table of struct Pte entries, each carrying a physical frame "
        "number and a present bit. The seed is reduced with floored modulo into s in [0, %d). Stage 1 "
        "fills %d entries: pfn = (s + vpn*%d + %d) %% %d (bounded in [0, %d)) and present = ((vpn+s) "
        "even). Stage 2 translates a deterministic stream of %d accesses and, mirroring an MMU that "
        "page-faults on an absent mapping, accumulates a frame only when its entry is present. Per SEI "
        "CERT INT30-C/INT32-C each frame is below %d and the bounded sum over %d accesses cannot "
        "overflow (ISO C11 6.5.5/6.5.6 on in-range operands); the VPN index is taken modulo %d so "
        "every array access is in bounds per ARR30-C. Distinct seeds yield distinct filtered sums, so "
        "the testbench discriminates against any constant-return stub." %
        (idx, mod, n_entries, pfn_mul, pfn_add, mod, mod, n_access, mod, n_access, n_entries)
    )
    instruction = (
        "Implement int %s(int seed): build a page table of %d struct entries each with pfn = "
        "((seed%%%d)+vpn*%d+%d)%%%d and a present bit ((vpn+s) even), then translate %d accesses "
        "(access j -> VPN (s+j*3)%%%d) and return the sum of the frames of only the present "
        "pages." % (fn, n_entries, mod, pfn_mul, pfn_add, mod, n_access, n_entries)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- two-level page table + a second computed quantity.              #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n_entries, n_access, pfn_mul, pfn_add, mod):
    # Two-level geometry: a directory of `n_dir` leaf tables, each `n_leaf` wide.
    n_leaf = 3 + (idx % 3)           # 3..5 entries per leaf table
    n_dir = 3 + (idx % 2)            # 3..4 directory entries
    total_pages = n_dir * n_leaf     # bounded, small

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_68(seed, idx, 2) for seed in seeds]

    code = (
        "#include <stddef.h>\n\n"
        + _c_reduce(idx, mod) + "\n"
        "int %s(int seed) {\n" % fn +
        _c_seed_init(mod) +
        "    /* Two-level page table: a directory of %d leaf tables, each %d wide. */\n" % (n_dir, n_leaf) +
        "    int directory[%d][%d];\n" % (n_dir, n_leaf) +
        "    int pfn = s + %d;\n" % pfn_add +
        "    pfn = reduce_%d(pfn);\n" % idx +
        "    for (int d = 0; d < %d; ++d) {\n" % n_dir +
        "        for (int l = 0; l < %d; ++l) {\n" % n_leaf +
        "            directory[d][l] = pfn;\n"
        "            pfn += %d;\n" % pfn_mul +
        "            pfn = reduce_%d(pfn);\n" % idx +
        "        }\n"
        "    }\n"
        "    /* Walk the two-level table per access; fold TWO quantities. */\n"
        "    int frame_sum = 0;\n"
        "    int dir_hits = 0;\n"
        "    for (int j = 0; j < %d; ++j) {\n" % n_access +
        _c_access_vpn(total_pages) +
        "        int d = 0;\n"
        "        int l = vpn;\n"
        "        while (l >= %d) {\n" % n_leaf +
        "            l -= %d;\n" % n_leaf +
        "            ++d;\n"
        "        }\n"
        "        frame_sum += directory[d][l];\n"
        "        if (d < %d) {\n" % (n_dir // 2) +
        "            dir_hits += 1;\n"
        "        }\n"
        "    }\n"
        "    return frame_sum + dir_hits + dir_hits;\n"
        "}\n"
    )
    reasoning = (
        "f_%d models a TWO-LEVEL MMU page table: a directory of %d leaf tables each %d entries wide "
        "(%d total pages). The seed is reduced with floored modulo into s in [0, %d) and each page's "
        "frame is map_pfn(vpn) = (s + vpn*%d + %d) %% %d, bounded in [0, %d). The walk translates a "
        "deterministic stream of %d accesses by splitting each VPN into a directory index (vpn / %d) "
        "and a leaf index (vpn %% %d), and folds TWO quantities: the sum of resolved frames and a "
        "count of accesses landing in the lower directory half, combined as frame_sum + dir_hits*2. "
        "Per SEI CERT INT30-C/INT32-C every frame is below %d, dir_hits is at most %d, and the "
        "combined result is bounded by %d, well inside int range, so no overflow occurs (ISO C11 "
        "6.5.5/6.5.6). Each VPN is reduced modulo %d so the directory[d][l] index is always in bounds "
        "per ARR30-C. Distinct seeds yield distinct folded results, so the testbench discriminates "
        "against any constant-return stub." %
        (idx, n_dir, n_leaf, total_pages, mod, pfn_mul, pfn_add, mod, mod, n_access, n_leaf, n_leaf,
         mod, n_access, mod * n_access + n_access * 2, total_pages)
    )
    instruction = (
        "Implement int %s(int seed): build a two-level MMU page table (a directory of %d leaf tables "
        "of %d entries, frame of page vpn = ((seed%%%d)+vpn*%d+%d)%%%d), translate %d accesses (VPN "
        "(s+j*3)%%%d split into directory and leaf indices), and return frame_sum + 2*dir_hits "
        "where dir_hits counts accesses in the lower directory half." %
        (fn, n_dir, n_leaf, mod, pfn_mul, pfn_add, mod, n_access, total_pages)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- chained-hash sparse page table (malloc'd nodes + free pass).    #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n_entries, n_access, pfn_mul, pfn_add, mod):
    n_buckets = 4 + (idx % 3)        # 4..6 hash buckets

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_68(seed, idx, 3) for seed in seeds]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct PteNode_%d {\n" % idx +
        "    int vpn;\n"
        "    int pfn;\n"
        "    struct PteNode_%d *next;\n" % idx +
        "};\n\n"
        + _c_reduce(idx, mod) + "\n"
        "int %s(int seed) {\n" % fn +
        _c_seed_init(mod) +
        "    struct PteNode_%d *buckets[%d];\n" % (idx, n_buckets) +
        "    for (int b = 0; b < %d; ++b) {\n" % n_buckets +
        "        buckets[b] = NULL;\n"
        "    }\n"
        "    struct PteNode_%d *arena = malloc(sizeof(struct PteNode_%d[%d]));\n" %
        (idx, idx, n_entries) +
        "    if (arena == NULL) return -1;\n"
        "    size_t used = 0U;\n"
        "    /* Build a genuinely sparse table: one residue class stays unmapped. */\n"
        "    int pfn = s + %d;\n" % pfn_add +
        "    pfn = reduce_%d(pfn);\n" % idx +
        "    for (int vpn = 0; vpn < %d; ++vpn) {\n" % n_entries +
        "        int selector = vpn + s + %d;\n" % idx +
        "        while (selector >= 3) selector -= 3;\n"
        "        if (selector != 0) {\n"
        "            int b = vpn;\n"
        "            while (b >= %d) b -= %d;\n" % (n_buckets, n_buckets) +
        "            struct PteNode_%d *node = &arena[used++];\n" % idx +
        "            node->vpn = vpn;\n"
        "            node->pfn = pfn;\n"
        "            node->next = buckets[b];\n"
        "            buckets[b] = node;\n"
        "        }\n"
        "        pfn += %d;\n" % pfn_mul +
        "        pfn = reduce_%d(pfn);\n" % idx +
        "    }\n"
        "    /* Translate the access stream by hash-lookup, summing resolved frames. */\n"
        "    int total = 0;\n"
        "    for (int j = 0; j < %d; ++j) {\n" % n_access +
        _c_access_vpn(n_entries) +
        "        int bucket = vpn;\n"
        "        while (bucket >= %d) bucket -= %d;\n" % (n_buckets, n_buckets) +
        "        struct PteNode_%d *cur = buckets[bucket];\n" % idx +
        "        int resolved = 0;\n"
        "        while (cur != NULL) {\n"
        "            if (cur->vpn == vpn) {\n"
        "                resolved = cur->pfn;\n"
        "                break;\n"
        "            }\n"
        "            cur = cur->next;\n"
        "        }\n"
        "        total += resolved;\n"
        "    }\n"
        "    free(arena);\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d models a SPARSE MMU page table as a chained hash set of malloc'd struct PteNode buckets "
        "(the classic chained representation for a large, sparsely-populated virtual address space). "
        "The seed is reduced with floored modulo into s in [0, %d); for each of %d virtual pages outside "
        "the unmapped residue class (vpn+s+idx)%%3==0, the mapping (vpn -> pfn = "
        "(s + vpn*%d + %d) %% %d, bounded in [0, %d)) is inserted at the head of "
        "the chain for bucket vpn %% %d. A deterministic stream of %d accesses is then translated by "
        "hashing the VPN to its bucket and walking the chain for a match (unmapped pages resolve to "
        "0), summing the resolved frames. Per SEI CERT INT30-C/INT32-C each frame is below %d and the "
        "bounded sum over %d accesses cannot overflow (ISO C11 6.5.5/6.5.6). All nodes occupy one "
        "bounded arena, freed on success; allocation failure returns before ownership, per SEI CERT "
        "MEM31-C. Distinct seeds yield distinct frame-sums, so the testbench discriminates "
        "against any constant-return stub." %
        (idx, mod, n_entries, pfn_mul, pfn_add, mod, mod, n_buckets, n_access, mod, n_access)
    )
    instruction = (
        "Implement int %s(int seed): model a sparse MMU page table as a chained hash table of %d "
        "buckets, leave (vpn+s+idx)%%3==0 unmapped, and insert all other mappings "
        "(vpn -> ((seed%%%d)+vpn*%d+%d)%%%d) for %d virtual pages into one arena (bucket = "
        "vpn%%%d, head insert), then translate %d accesses (VPN (s+j*3)%%%d) by hash-lookup and "
        "return the sum of the resolved physical frames; free the arena." %
        (fn, n_buckets, mod, pfn_mul, pfn_add, mod, n_entries, n_buckets, n_access, n_entries)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                 #
# --------------------------------------------------------------------------- #
def _pack(idx, fn, code, reasoning, instruction, seeds, exps):
    if len(seeds) != 8 or len(set(exps)) < 2:
        raise ValueError("topic 68 witnesses do not discriminate")
    asserts = "\n".join(
        "    assert(%s(%s) == %d);" % (
            fn, "(-2147483647 - 1)" if s == -2147483648 else str(s), e,
        ) for s, e in zip(seeds, exps)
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
        "topic": "Low-Level Kernel/Embedded Logic: MMU page table mapping logic",
    }


def gen_topic_68_tests(idx, complexity=0):
    """Spec-derived int-boundary witnesses spanning every MMU branch."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_68(seed, idx, complexity),
            discriminates_because=f"mmu-seed:{seed}",
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_68.gen_tests = gen_topic_68_tests


def gen_topic_68_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one and representation-bound negatives."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_68(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_68(seed, idx, complexity),
            sample_inputs=seeds,
            code_mutation_hooks={
                "missing_bounds_check": lambda code: (
                    _remove_topic_68_vpn_bound(code, idx, complexity)),
            },
            oracle_mutation_hooks={
                "missing_bounds_check": lambda seed: (
                    _missing_bounds_witness_oracle(
                        seed, idx, complexity)),
            },
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one", "missing_bounds_check"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_68.gen_negatives = gen_topic_68_negatives
