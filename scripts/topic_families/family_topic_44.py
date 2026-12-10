"""Candidate-template family for the strict-C generator.

ASSIGNED TOPIC:
    "Security-Critical C (MISRA/CERT): Deterministic memory allocation
     (No malloc after init)"

The MISRA/CERT principle exercised here is *deterministic memory allocation*:
all storage is reserved up front and the data structure is operated entirely
inside that pre-sized arena. There is NO `malloc`/`calloc`/`realloc`/`free`
called after initialization. This mirrors CERT MEM05-C / MISRA C:2012 Rule 21.3
("the allocation and deallocation functions of <stdlib.h> shall not be used"):
the allocator is a bounded pool, capacity is checked before every reservation
(CERT API00-C / MEM35-C style), and overflow of the fixed arena is rejected
rather than growing the buffer.

COMPLEXITY-TIERED into four structurally distinct skeletons (complexity 0..3,
clamped internally):

  tier 0 -- baseline: a fixed-capacity bounded stack backed by an automatic-
            storage array; replay a deterministic 1=push/0=pop command stream
            (capacity-checked pushes, never grows) and return the final element
            count plus the sum of the values still resident in the buffer.

  tier 1 -- + fused NORMALIZE stage and a post-processing peak-watch: a helper
            canonicalises each raw command (mapping it to push/pop/no-op) as the
            bounded-stack replay consumes it, avoiding unbounded scratch storage;
            replay tracks and folds in peak occupancy.

  tier 2 -- a richer data structure: a fixed-capacity SLAB pool of fixed-size
            blocks carved out of one pre-sized arena. Reserve/release blocks by
            index from a free-stack (no heap), write a sequence stamp into each
            reserved block, and fold TWO computed quantities into the result --
            the live-block count and the checksum of the resident stamps.

  tier 3 -- a one-time-at-init HEAP arena: ONE malloc reserves the whole pool at
            initialization; an intrusive free-list is laid out *inside* that pool
            and every later reserve/release is satisfied from the arena with NO
            further allocation (the deterministic-allocation contract). The pool
            is freed exactly once at teardown. Returns the live count plus the
            resident-stamp checksum.

Every tier: self-complete warning-clean ISO C11; entry fn f_{idx} returns a
scalar int; the testbench discriminates (>=3 asserts, >=2 distinct expected
values from a Python oracle that EXACTLY mirrors the C); F6-overflow-safe (all
stamps bounded by a small modulus, capacities tiny fixed constants, no unbounded
multiply, no array-sum that can overflow); and the single tier-3 malloc is freed
on every path (no ASan/analyzer leak).
"""

from functools import lru_cache


def family_topic_44(idx, complexity=0):
    """Return a verified strict-C quadruplet for the deterministic-allocation family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four structurally-distinct
        skeletons, progressively more elaborate.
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


_TOPIC = ("Security-Critical C (MISRA/CERT): Deterministic memory allocation "
          "(No malloc after init)")


def _floor_mod(x, m):
    """Floored (non-negative) modulo -- mirrors the guarded C `((x % m) + m) % m`."""
    return ((x % m) + m) % m


def _params(idx, complexity):
    if complexity < 2:
        return idx % 5 + 4, 0, 50 + idx % 30
    return idx % 4 + 4, (idx % 3 + 2 if complexity == 2 else 0), 40 + idx % 25


def _oracle_topic_44(commands, idx, complexity=0):
    """Mirror all deterministic-arena tiers for one immutable command tuple."""
    complexity = max(0, min(int(complexity), 3))
    capacity, block_size, stamp_mod = _params(idx, complexity)
    if complexity < 2:
        slots = [0] * capacity
        size = 0
        peak = 0
        next_value = 0
        for raw in commands:
            op = raw
            if complexity == 1:
                reduced = _floor_mod(raw, 4)
                op = 0 if reduced == 0 else (1 if reduced < 3 else -1)
            if op == 1 and size < capacity:
                slots[size] = next_value
                size += 1
                peak = max(peak, size)
                next_value = (next_value + 1) % stamp_mod
            elif op != 1 and (complexity == 0 or op == -1) and size > 0:
                size -= 1
        return size + sum(slots[:size]) + (peak if complexity == 1 else 0)

    in_use = [False] * capacity
    stamps = [0] * capacity
    free_stack = list(range(capacity - 1, -1, -1))
    free_head = 0
    next_free = list(range(1, capacity)) + [-1]
    stamp = 0
    for command in commands:
        if command == 1:
            if complexity == 2 and free_stack:
                block = free_stack.pop()
            elif complexity == 3 and free_head != -1:
                block = free_head
                free_head = next_free[block]
            else:
                continue
            in_use[block] = True
            stamps[block] = stamp
            stamp = (stamp + 1) % stamp_mod
        else:
            search = range(capacity - 1, -1, -1) if complexity == 2 else range(capacity)
            block = next((i for i in search if in_use[i]), -1)
            if block < 0:
                continue
            in_use[block] = False
            if complexity == 2:
                free_stack.append(block)
            else:
                next_free[block] = free_head
                free_head = block
    live = sum(in_use)
    checksum = 0
    for block in range(capacity):
        if not in_use[block]:
            continue
        if complexity == 2:
            checksum = (
                checksum
                + sum((stamps[block] + j) % stamp_mod for j in range(block_size))
            ) % stamp_mod
        else:
            checksum = (checksum + stamps[block]) % stamp_mod
    return live * 1000 + checksum


@lru_cache(maxsize=None)
def _cases_for_idx(idx):
    """Return eight signed command streams discriminating every tier."""
    selected = [
        (-2147483648, 1, 2147483647, 1, 0),
        (2147483647, 1, -2147483648, 1, 1),
    ]
    candidates = (
        (1,), (0,), (1, 1), (1, 0), (1,) * 12,
        (1, 1, 1, 0, 1, 0, 0),
        (2, 2, 3, 4, -1),
        (-1, -2, 3, 1, 2, 0),
        (1, 1, 1, 1, 0, 0, 1, 0, 0, 0),
    )
    unresolved = {
        tier for tier in range(4)
        if len({_oracle_topic_44(case, idx, tier) for case in selected}) < 2
    }
    while unresolved:
        best = max(
            (case for case in candidates if case not in selected),
            key=lambda case: sum(
                _oracle_topic_44(case, idx, tier)
                != _oracle_topic_44(selected[0], idx, tier)
                for tier in unresolved
            ),
        )
        selected.append(best)
        unresolved = {
            tier for tier in unresolved
            if len({_oracle_topic_44(case, idx, tier) for case in selected}) < 2
        }
    for case in candidates:
        if len(selected) == 8:
            return tuple(selected)
        if case not in selected:
            selected.append(case)
    raise ValueError("topic 44 cannot find eight signed command streams")


def _c_arr(vals):
    return "{" + ", ".join(str(v) for v in vals) + "}"


def _pack(idx, fn, code, reasoning, instruction, cases):
    """cases: list of (c_array_literal, length, expected_int)."""
    if len(cases) != 8 or len({case[2] for case in cases}) < 2:
        raise ValueError("topic 44 command streams do not discriminate")
    decls = []
    asserts = []
    for k, (lit, ln, exp) in enumerate(cases):
        decls.append("    int arr%d[] = %s;" % (k, lit))
        asserts.append("    assert(%s(arr%d, %d) == %d);" % (fn, k, ln, exp))
    testbench = (
        "#include <assert.h>\n"
        "#include <stddef.h>\n\n"
        "int %s(const int *cmds, size_t n_cmds);\n\n" % fn +
        "int main(void) {\n" +
        "\n".join(decls) + "\n" +
        "\n".join(asserts) + "\n"
        "    return 0;\n"
        "}\n"
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": _TOPIC,
    }


# --------------------------------------------------------------------------- #
# tier 0 -- baseline bounded-stack arena, single replay pass.                 #
# --------------------------------------------------------------------------- #
def _level0(idx, fn):
    cap = (idx % 5) + 4              # 4..8 slots reserved up front
    stamp_mod = 50 + (idx % 30)     # 50..79: bounds every stored stamp value
    commands = _cases_for_idx(idx)
    cases = [
        (_c_arr(case), len(case), _oracle_topic_44(case, idx, 0))
        for case in commands
    ]

    code = (
        "#include <stddef.h>\n\n"
        "int %s(const int *cmds, size_t n_cmds) {\n" % fn +
        "    /* Deterministic allocation: the whole arena is reserved here, once.\n"
        "       No malloc/calloc/realloc/free is ever used. */\n"
        "    int slots[%d];\n" % cap +
        "    size_t size = 0;\n"
        "    int next_value = 0;\n"
        "    for (size_t i = 0; i < n_cmds; ++i) {\n"
        "        if (cmds[i] == 1) {\n"
        "            if (size < (size_t)%d) {        /* capacity-checked push */\n" % cap +
        "                slots[size] = next_value;\n"
        "                ++size;\n"
        "                next_value = (next_value + 1) %% %d;\n" % stamp_mod +
        "            }\n"
        "        } else {\n"
        "            if (size > 0) { --size; }       /* pop floored at empty */\n"
        "        }\n"
        "    }\n"
        "    int resident = 0;\n"
        "    for (size_t j = 0; j < size; ++j) { resident += slots[j]; }\n"
        "    return (int)size + resident;\n"
        "}\n"
    )
    reasoning = (
        "f_%d operates a fixed-capacity bounded stack whose entire arena -- the array "
        "slots[%d] of automatic storage duration (ISO C11 6.2.4p5) -- is reserved once at "
        "entry; no <stdlib.h> allocation function is ever called, satisfying CERT MEM05-C and "
        "the MISRA-style ban on dynamic memory after init. Each push is guarded by a capacity "
        "check (size < %d) before writing slots[size], so per ISO C11 6.5.6 the index stays in "
        "bounds (CERT ARR30-C) and the arena never grows. Every stored stamp is taken modulo %d "
        "and the resident set has at most %d elements, so the final int sum is bounded by a tiny "
        "constant and no signed overflow can occur (CERT INT30-C/INT32-C); the size_t loop index "
        "is compared against the size_t length so no signed/unsigned mismatch arises." %
        (idx, cap, cap, stamp_mod, cap)
    )
    instruction = (
        "Implement int %s(const int *cmds, size_t n_cmds): operate a fixed-capacity bounded "
        "stack of capacity %d backed by an automatic-storage array (NO dynamic allocation). Each "
        "command is 1 (push) or 0 (pop); a push onto a full stack is rejected and a pop from an "
        "empty stack is ignored. Each successful push stores a sequence value that increments "
        "modulo %d (from 0). Return the final element count plus the sum of the values still "
        "resident in the buffer." % (fn, cap, stamp_mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, cases)


# --------------------------------------------------------------------------- #
# tier 1 -- normalize pre-pass + bounded-stack replay + peak-occupancy fold.  #
# --------------------------------------------------------------------------- #
def _level1(idx, fn):
    cap = (idx % 5) + 4
    stamp_mod = 50 + (idx % 30)

    commands = _cases_for_idx(idx)
    cases = [
        (_c_arr(case), len(case), _oracle_topic_44(case, idx, 1))
        for case in commands
    ]

    code = (
        "#include <stddef.h>\n\n"
        "/* Fused stage: canonicalise one raw command into push/pop/no-op. */\n"
        "static int normalize_op_%d(int raw) {\n" % idx +
        "    int r = ((raw %% 4) + 4) %% 4;          /* floored modulo */\n"
        "    if (r == 0) { return 0; }\n"
        "    if (r == 1 || r == 2) { return 1; }\n"
        "    return -1;\n"
        "}\n\n"
        "int %s(const int *cmds, size_t n_cmds) {\n" % fn +
        "    /* Deterministic allocation: arena reserved once; no malloc/free. */\n"
        "    int slots[%d];\n" % cap +
        "    size_t size = 0;\n"
        "    size_t peak = 0;\n"
        "    int next_value = 0;\n"
        "    for (size_t i = 0; i < n_cmds; ++i) {\n"
        "        int op = normalize_op_%d(cmds[i]);\n" % idx +
        "        if (op == 1) {\n"
        "            if (size < (size_t)%d) {\n" % cap +
        "                slots[size] = next_value;\n"
        "                ++size;\n"
        "                if (size > peak) { peak = size; }\n"
        "                next_value = (next_value + 1) %% %d;\n" % stamp_mod +
        "            }\n"
        "        } else if (op == -1) {\n"
        "            if (size > 0) { --size; }\n"
        "        }\n"
        "    }\n"
        "    int resident = 0;\n"
        "    for (size_t j = 0; j < size; ++j) { resident += slots[j]; }\n"
        "    return (int)size + resident + (int)peak;\n"
        "}\n"
    )
    reasoning = (
        "f_%d runs a fused normalization/replay pipeline over a fixed-capacity bounded stack whose arena "
        "slots[%d] (automatic storage, ISO C11 6.2.4p5) is reserved once at entry -- no "
        "<stdlib.h> allocation is ever used (CERT MEM05-C, MISRA ban on dynamic memory after "
        "init). normalize_op canonicalises each raw command on consumption with a floored modulo "
        "(((raw%%4)+4)%%4, so negative inputs agree with the Python oracle) into push/pop/no-op. "
        "Replay capacity-checks every push (size < %d) before "
        "writing slots[size] per ISO C11 6.5.6 / CERT ARR30-C, and tracks the high-water mark "
        "peak. Each stamp is taken modulo %d and at most %d elements are resident, so the int "
        "result (count + resident sum + peak, peak <= %d) is bounded by a tiny constant and "
        "cannot overflow (CERT INT30-C/INT32-C)." %
        (idx, cap, cap, stamp_mod, cap, cap)
    )
    instruction = (
        "Implement int %s(const int *cmds, size_t n_cmds): canonicalise each raw command as consumed "
        "via floored ((raw%%4)+4)%%4 into push (1 or 2), no-op (0), or pop (3), then replay it "
        "canonical ops on a fixed-capacity bounded stack of capacity %d backed by an automatic "
        "array (NO dynamic allocation), capacity-checking pushes and flooring pops at empty, "
        "storing a sequence value that increments modulo %d, and tracking the peak occupancy. "
        "Return the final count plus the resident value sum plus the peak occupancy." %
        (fn, cap, stamp_mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, cases)


# --------------------------------------------------------------------------- #
# tier 2 -- fixed SLAB pool of blocks (index free-stack) + two folded sums.   #
# --------------------------------------------------------------------------- #
def _level2(idx, fn):
    nblk = (idx % 4) + 4            # 4..7 blocks reserved up front
    bsz = (idx % 3) + 2            # 2..4 ints per block
    stamp_mod = 40 + (idx % 25)     # 40..64

    commands = _cases_for_idx(idx)
    cases = [
        (_c_arr(case), len(case), _oracle_topic_44(case, idx, 2))
        for case in commands
    ]

    code = (
        "#include <stddef.h>\n\n"
        "int %s(const int *cmds, size_t n_cmds) {\n" % fn +
        "    /* Deterministic allocation: a fixed SLAB of %d blocks x %d ints is\n" % (nblk, bsz) +
        "       reserved once in automatic storage. Blocks are handed out from a\n"
        "       free-stack of indices -- no malloc/free, the arena never grows. */\n"
        "    int pool[%d][%d];\n" % (nblk, bsz) +
        "    int in_use[%d];\n" % nblk +
        "    int free_stack[%d];\n" % nblk +
        "    size_t free_top = 0;\n"
        "    for (size_t b = 0; b < (size_t)%d; ++b) {\n" % nblk +
        "        in_use[b] = 0;\n"
        "        free_stack[free_top++] = (int)((size_t)%d - 1 - b);\n" % nblk +
        "    }\n"
        "    int stamp = 0;\n"
        "    for (size_t i = 0; i < n_cmds; ++i) {\n"
        "        if (cmds[i] == 1) {\n"
        "            if (free_top > 0) {             /* reserve from the slab */\n"
        "                int blk = free_stack[--free_top];\n"
        "                in_use[blk] = 1;\n"
        "                for (size_t j = 0; j < (size_t)%d; ++j) {\n" % bsz +
        "                    pool[blk][j] = (stamp + (int)j) %% %d;\n" % stamp_mod +
        "                }\n"
        "                stamp = (stamp + 1) %% %d;\n" % stamp_mod +
        "            }\n"
        "        } else {                            /* release highest live block */\n"
        "            int rel = -1;\n"
        "            for (size_t b = (size_t)%d; b > 0; --b) {\n" % nblk +
        "                if (in_use[b - 1]) { rel = (int)(b - 1); break; }\n"
        "            }\n"
        "            if (rel >= 0) {\n"
        "                in_use[rel] = 0;\n"
        "                free_stack[free_top++] = rel;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    int live = 0;\n"
        "    int checksum = 0;\n"
        "    for (size_t b = 0; b < (size_t)%d; ++b) {\n" % nblk +
        "        if (in_use[b]) {\n"
        "            ++live;\n"
        "            for (size_t j = 0; j < (size_t)%d; ++j) {\n" % bsz +
        "                checksum = (checksum + pool[b][j]) %% %d;\n" % stamp_mod +
        "            }\n"
        "        }\n"
        "    }\n"
        "    return live * 1000 + checksum;\n"
        "}\n"
    )
    reasoning = (
        "f_%d implements a fixed SLAB pool: %d blocks of %d ints carved out of one pre-sized "
        "arena pool[%d][%d] in automatic storage (ISO C11 6.2.4p5), reserved once at init with "
        "NO <stdlib.h> allocation ever (CERT MEM05-C, MISRA ban on dynamic memory after init). "
        "Blocks are reserved/released through a free-stack of indices; a reserve is guarded by "
        "free_top > 0 so the slab never overflows (CERT API00-C/MEM35-C) and every pool/in_use/"
        "free_stack index stays within its array per ISO C11 6.5.6 (CERT ARR30-C). Two quantities "
        "are folded into the result: the live-block count (0..%d) and the resident-stamp checksum, "
        "the latter taken modulo %d so it stays in [0,%d). Every stamp is reduced modulo %d, so all "
        "intermediates are bounded; live*1000+checksum is at most %d*1000+%d, well within int, so "
        "no signed overflow occurs (CERT INT30-C/INT32-C)." %
        (idx, nblk, bsz, nblk, bsz, nblk, stamp_mod, stamp_mod, stamp_mod,
         nblk, stamp_mod)
    )
    instruction = (
        "Implement int %s(const int *cmds, size_t n_cmds): manage a fixed SLAB pool of %d blocks "
        "of %d ints each, all reserved up front in automatic storage (NO dynamic allocation), with "
        "free blocks tracked on an index free-stack. On command 1, reserve a block (rejected when "
        "the slab is full) and stamp its ints with (stamp+j)%%%d incrementing the stamp modulo %d; "
        "on command 0, release the highest-indexed live block. Return live_block_count*1000 plus "
        "the checksum (modulo %d) of the ints in the still-live blocks." %
        (fn, nblk, bsz, stamp_mod, stamp_mod, stamp_mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, cases)


# --------------------------------------------------------------------------- #
# tier 3 -- ONE init-time heap arena + intrusive free-list (no realloc).      #
# --------------------------------------------------------------------------- #
def _level3(idx, fn):
    nblk = (idx % 4) + 4            # 4..7 blocks in the arena
    stamp_mod = 40 + (idx % 25)     # 40..64

    commands = _cases_for_idx(idx)
    cases = [
        (_c_arr(case), len(case), _oracle_topic_44(case, idx, 3))
        for case in commands
    ]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Block_%d {\n" % idx +
        "    int stamp;\n"
        "    int in_use;\n"
        "    int next;      /* intrusive free-list link (block index, -1 = end) */\n"
        "};\n\n"
        "int %s(const int *cmds, size_t n_cmds) {\n" % fn +
        "    /* Deterministic allocation: ONE malloc at init reserves the whole\n"
        "       arena. Every later reserve/release is satisfied from the intrusive\n"
        "       free-list INSIDE the arena -- no malloc/realloc after init. The\n"
        "       pool is freed exactly once at teardown. */\n"
        "    size_t nblk = (size_t)%d;\n" % nblk +
        "    struct Block_%d *arena = malloc(nblk * sizeof *arena);\n" % idx +
        "    if (arena == NULL) { return -1; }\n"
        "    for (size_t i = 0; i < nblk; ++i) {\n"
        "        arena[i].stamp = 0;\n"
        "        arena[i].in_use = 0;\n"
        "        arena[i].next = (i + 1 < nblk) ? (int)(i + 1) : -1;\n"
        "    }\n"
        "    int head = 0;          /* free-list head block index */\n"
        "    int seq = 0;\n"
        "    int live = 0;\n"
        "    for (size_t i = 0; i < n_cmds; ++i) {\n"
        "        if (cmds[i] == 1) {\n"
        "            if (head != -1) {              /* reserve from the arena */\n"
        "                int blk = head;\n"
        "                head = arena[blk].next;\n"
        "                arena[blk].in_use = 1;\n"
        "                arena[blk].stamp = seq %% %d;\n" % stamp_mod +
        "                seq = (seq + 1) %% %d;\n" % stamp_mod +
        "                ++live;\n"
        "            }\n"
        "        } else {                           /* release lowest live block */\n"
        "            int rel = -1;\n"
        "            for (size_t b = 0; b < nblk; ++b) {\n"
        "                if (arena[b].in_use) { rel = (int)b; break; }\n"
        "            }\n"
        "            if (rel >= 0) {\n"
        "                arena[rel].in_use = 0;\n"
        "                arena[rel].next = head;\n"
        "                head = rel;\n"
        "                --live;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    int checksum = 0;\n"
        "    for (size_t b = 0; b < nblk; ++b) {\n"
        "        if (arena[b].in_use) {\n"
        "            checksum = (checksum + arena[b].stamp) %% %d;\n" % stamp_mod +
        "        }\n"
        "    }\n"
        "    free(arena);           /* the single arena freed exactly once */\n"
        "    return live * 1000 + checksum;\n"
        "}\n"
    )
    reasoning = (
        "f_%d demonstrates the deterministic-allocation contract literally: ONE malloc at init "
        "reserves the entire arena of %d struct Block_%d records, and EVERY later reserve/release "
        "is served from an intrusive free-list laid out inside that arena -- no malloc/realloc is "
        "called after initialization (CERT MEM05-C, MISRA C:2012 Rule 21.3 spirit). The malloc is "
        "NULL-checked (CERT MEM12-C/ERR33-C style) and the single arena is freed exactly once on "
        "the normal path per CERT MEM31-C, so there is no leak and no double-free. A reserve is "
        "guarded by head != -1 so the arena never grows; the free-list head and every block index "
        "stay within [0,%d) per ISO C11 6.5.6 (CERT ARR30-C). The stamp is reduced modulo %d and "
        "checksum is kept modulo %d, so all intermediates are bounded; live*1000+checksum is at "
        "most %d*1000+%d, well within int, so no signed overflow occurs (CERT INT30-C/INT32-C)." %
        (idx, nblk, idx, nblk, stamp_mod, stamp_mod, nblk, stamp_mod)
    )
    instruction = (
        "Implement int %s(const int *cmds, size_t n_cmds): at init, reserve ONE arena of %d blocks "
        "with a single malloc and lay out an intrusive free-list inside it; thereafter NO further "
        "allocation occurs. On command 1, reserve a block from the free-list (rejected when the "
        "arena is exhausted), stamping it with seq%%%d and incrementing seq modulo %d; on command "
        "0, release the lowest-indexed live block back onto the free-list. After processing, return "
        "live_count*1000 plus the checksum (modulo %d) of the live blocks' stamps, freeing the "
        "arena exactly once." % (fn, nblk, stamp_mod, stamp_mod, stamp_mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, cases)


def _render_topic_44_parity_case(commands, entry_fn):
    """Render one trusted command-array fixture for mutation check-(2)."""
    name = "topic_44_commands"
    literal = ", ".join(str(int(command)) for command in commands)
    setup = "        int %s[] = {%s};\n" % (name, literal)
    call = "%s(%s, sizeof %s / sizeof %s[0])" % (
        entry_fn, name, name, name,
    )
    return setup, call


def gen_topic_44_tests(idx, complexity=0):
    """Spec-derived command streams including signed-int values."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=commands,
            expected=_oracle_topic_44(commands, idx, complexity),
            discriminates_because=f"deterministic-arena-stream:{case_index}",
        )
        for case_index, commands in enumerate(_cases_for_idx(idx))
    ]


family_topic_44.gen_tests = gen_topic_44_tests


def gen_topic_44_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for deterministic-arena summaries."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    commands = _cases_for_idx(idx)
    positive_quad = family_topic_44(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(const int *cmds, size_t n_cmds)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda stream: _oracle_topic_44(stream, idx, complexity),
            sample_inputs=commands,
            parity_case_renderer=_render_topic_44_parity_case,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=commands,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_44.gen_negatives = gen_topic_44_negatives
