"""Custom pool-allocator family, COMPLEXITY-TIERED into four structurally
distinct skeletons (complexity 0..3, clamped internally).

Topic: "Memory Management: Custom Pool Allocators".

Level 0 -- baseline fixed-block pool: one malloc'd arena carved into `cap`
  fixed-size slots threaded by an embedded free-list. f_{idx} drives a
  deterministic allocate/recycle workload (free every fe-th alloc) whose request
  count is derived from the `seed`, and returns the satisfied count plus a
  modular payload checksum. One arena, O(1) alloc/free, single forward pass.

Level 1 -- baseline + a post-processing SCAN stage: same workload, but each
  satisfied block records a bounded payload (seed-dependent) and a SECOND pass
  walks the still-live slots via a liveness array and folds their payloads into
  a modular accumulator added to the satisfied count. Adds a second stage and a
  liveness-tracking array absent at level 0.

Level 2 -- TWO size-class pools + a second computed quantity: requests are
  routed to a "small" or "large" fixed-block pool by parity; the routine tracks
  both the satisfied count AND the peak simultaneous live blocks (high-water
  mark) across both pools, and folds the high-water mark into the result. A
  richer two-arena structure plus a second statistic.

Level 3 -- CHUNK-LIST growing pool + two passes: instead of one fixed arena the
  pool grows on demand by mallocing additional fixed-capacity arena chunks
  linked into a chunk list. The workload allocates with recycling, a first pass
  records payloads, and a second pass sums the live payloads modularly; the
  chunk list is then walked and freed. The most elaborate variant: heap-grown
  multi-chunk arena + chunk-list teardown.

Every level is self-complete warning-clean ISO C11 under
-Wall -Wextra -Werror -pedantic -fanalyzer + ASan/UBSan, returns a scalar long
from f_{idx}(int seed), discriminates (the testbench asserts on several seeds
whose expected values include >=2 distinct values, computed by a Python oracle
that EXACTLY mirrors the C, so a constant-return stub FAILS), is F6-overflow-safe
(payloads bounded in [0, mod) with mod < 1000, counts bounded by small fixed
capacities/request totals, modular accumulation only -- no unbounded product or
sum), cites ISO C11 7.22.3 / SEI CERT MEM31-C and INT30-C, and frees every
malloc on every path (no ASan leak). Deterministic in idx with idx-varied
structure/constants so bodies are globally unique.
"""


def family_topic_02(idx, complexity=0):
    """Return a verified strict-C quadruplet for the pool-allocator family.

    Args:
      idx: sample index; parameterizes the entry-fn name and all constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_{}".format(idx)

    if complexity == 0:
        return _level0(idx, fn)
    if complexity == 1:
        return _level1(idx, fn)
    if complexity == 2:
        return _level2(idx, fn)
    return _level3(idx, fn)


_TOPIC = "Memory Management: Custom Pool Allocators"
SEEDS = (-2147483648, -1, 0, 1, 3, 17, 42, 2147483647)


def _floor_mod(x, m):
    """Floored modulo so the Python oracle matches C's truncated `%` for any sign
    of x once written as ((x % m) + m) % m on BOTH sides."""
    return ((x % m) + m) % m


def _params(idx, complexity):
    """Return exact constants used by one allocator tier."""
    complexity = max(0, min(int(complexity), 3))
    if complexity < 2:
        free_every = 2 + idx % 3
        cap = max(3 + idx % 5, free_every)
        extra = (2 if complexity == 0 else 3) + idx % 4
        return cap, extra, free_every, 6, 100 + idx % 50
    if complexity == 2:
        return 2 + idx % 4, 2 + idx % 3, 3 + idx % 5, 2 + idx % 3, 7, 100 + idx % 40
    return 2 + idx % 3, 6 + idx % 7, 3 + idx % 3, 5, 100 + idx % 40


def _oracle_topic_02(seed, idx, complexity=0):
    """Mirror every allocator workload over the full signed-int domain."""
    complexity = max(0, min(int(complexity), 3))
    if complexity < 2:
        cap, extra, free_every, span, mod = _params(idx, complexity)
        req = cap + extra + _floor_mod(seed, span)
        base = _floor_mod(seed, mod)
        free_stack = list(range(cap))
        live = [None] * cap
        satisfied = 0
        checksum = 0
        for request in range(req):
            if not free_stack:
                continue
            slot = free_stack.pop()
            payload = (base + request * (7 if complexity == 0 else 3)) % mod
            live[slot] = payload
            checksum = (checksum + payload) % mod
            satisfied += 1
            if satisfied % free_every == 0:
                live[slot] = None
                free_stack.append(slot)
        if complexity == 0:
            return satisfied + checksum
        live_fold = sum(value for value in live if value is not None) % mod
        return satisfied + live_fold
    if complexity == 2:
        cap_s, cap_l, extra, free_every, span, mod = _params(idx, complexity)
        req = cap_s + cap_l + extra + _floor_mod(seed, span)
        base = _floor_mod(seed, mod)
        free_s, free_l = cap_s, cap_l
        live_s = live_l = satisfied = peak = checksum = 0
        for request in range(req):
            allocated = 0
            if request % 2 == 0 and free_s:
                free_s -= 1
                live_s += 1
                allocated = 1
            elif request % 2 and free_l:
                free_l -= 1
                live_l += 1
                allocated = 2
            if allocated:
                satisfied += 1
                checksum = (checksum + base + request + allocated * 11) % mod
            peak = max(peak, live_s + live_l)
            if satisfied and satisfied % free_every == 0:
                if live_s >= live_l and live_s:
                    live_s -= 1
                    free_s += 1
                elif live_l:
                    live_l -= 1
                    free_l += 1
        return satisfied + peak + checksum
    chunk_cap, extra, free_every, span, mod = _params(idx, complexity)
    req = extra + _floor_mod(seed, span)
    base = _floor_mod(seed, mod)
    free_count = chunks = satisfied = 0
    live = []
    for request in range(req):
        if free_count == 0:
            chunks += 1
            free_count += chunk_cap
        free_count -= 1
        live.append((base + request * 5) % mod)
        satisfied += 1
        if satisfied % free_every == 0:
            live.pop()
            free_count += 1
    return satisfied + sum(live) % mod + chunks


def _pack(idx, fn, code, reasoning, instruction, oracle):
    """Assemble the quadruplet; `oracle` maps a seed -> expected long value."""
    exps = [oracle(s) for s in SEEDS]
    if len(set(exps)) < 2:
        raise ValueError("topic 02 oracle inputs do not discriminate")
    asserts = "\n".join(
        "    assert({fn}({s}) == {e}L);".format(fn=fn, s=s, e=e)
        for s, e in zip(SEEDS, exps)
    )
    testbench = (
        "#include <assert.h>\n"
        "long {fn}(int seed);\n".format(fn=fn) +
        "int main(void) {{\n{a}\n    return 0;\n}}\n".format(a=asserts)
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": _TOPIC,
    }


# --------------------------------------------------------------------------- #
# Level 0 -- baseline fixed-block pool: alloc/recycle workload, count.         #
# --------------------------------------------------------------------------- #
def _level0(idx, fn):
    free_every = 2 + (idx % 3)   # recycle most-recent block every 2..4 allocs
    cap = max(3 + (idx % 5), free_every)  # 3..7; enough slots to reach recycle
    extra = 2 + (idx % 4)        # base request padding 2..5
    span = 6                     # seed-derived request span 0..5
    mod = 100 + (idx % 50)       # payload checksum modulus 100..149 (<1000)

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "typedef struct Slot_{i} {{\n"
        "    struct Slot_{i} *next;\n"
        "    long payload;\n"
        "}} Slot_{i};\n\n"
        "typedef struct Pool_{i} {{\n"
        "    Slot_{i} *arena;\n"
        "    Slot_{i} *free_list;\n"
        "    size_t cap;\n"
        "}} Pool_{i};\n\n"
        "static int pool_init_{i}(Pool_{i} *p, size_t cap) {{\n"
        "    p->arena = malloc(cap * sizeof(Slot_{i}));\n"
        "    if (p->arena == NULL) {{ p->free_list = NULL; p->cap = 0; return -1; }}\n"
        "    p->cap = cap;\n"
        "    p->free_list = NULL;\n"
        "    for (size_t i = 0; i < cap; ++i) {{\n"
        "        p->arena[i].payload = 0;\n"
        "        p->arena[i].next = p->free_list;\n"
        "        p->free_list = &p->arena[i];\n"
        "    }}\n"
        "    return 0;\n"
        "}}\n\n"
        "static Slot_{i} *pool_alloc_{i}(Pool_{i} *p) {{\n"
        "    Slot_{i} *s = p->free_list;\n"
        "    if (s == NULL) return NULL;\n"
        "    p->free_list = s->next;\n"
        "    s->next = NULL;\n"
        "    return s;\n"
        "}}\n\n"
        "static void pool_recycle_{i}(Pool_{i} *p, Slot_{i} *s) {{\n"
        "    if (s == NULL) return;\n"
        "    s->next = p->free_list;\n"
        "    p->free_list = s;\n"
        "}}\n\n"
        "static void pool_destroy_{i}(Pool_{i} *p) {{\n"
        "    free(p->arena);\n"
        "    p->arena = NULL;\n"
        "    p->free_list = NULL;\n"
        "    p->cap = 0;\n"
        "}}\n\n"
        "long {fn}(int seed) {{\n"
        "    long req = (long){cap} + (long){extra} + (long)(((seed % {span}) + {span}) % {span});\n"
        "    long base = (long)(((seed % {mod}) + {mod}) % {mod});\n"
        "    Pool_{i} pool;\n"
        "    if (pool_init_{i}(&pool, (size_t){cap}) != 0) return -1;\n"
        "    long satisfied = 0;\n"
        "    long chk = 0;\n"
        "    Slot_{i} *last = NULL;\n"
        "    for (long r = 0; r < req; ++r) {{\n"
        "        Slot_{i} *blk = pool_alloc_{i}(&pool);\n"
        "        if (blk != NULL) {{\n"
        "            blk->payload = (base + r * 7L) % {mod}L;\n"
        "            chk = (chk + blk->payload) % {mod}L;\n"
        "            satisfied += 1;\n"
        "            last = blk;\n"
        "            if (satisfied % {fe}L == 0) {{ pool_recycle_{i}(&pool, last); last = NULL; }}\n"
        "        }}\n"
        "    }}\n"
        "    pool_destroy_{i}(&pool);\n"
        "    return satisfied + chk;\n"
        "}}\n"
    ).format(i=idx, fn=fn, cap=cap, extra=extra, fe=free_every, span=span, mod=mod)

    reasoning = (
        "f_{i} implements a fixed-block pool allocator: one malloc'd arena of {cap} slots "
        "(per ISO C11 7.22.3 malloc returns suitably-aligned storage or NULL, so the single "
        "arena acquisition is the only allocation that must be null-checked) threaded by an "
        "embedded free-list, giving O(1) alloc/recycle. The request count req = {cap} + {extra} + "
        "(seed mod {span}) uses floored modulo ((seed % {span}) + {span}) % {span} so it is always "
        "in [{cap}+{extra}, {cap}+{extra}+{span}) regardless of seed sign -- a small bound, so "
        "`satisfied` is a count that never overflows (SEI CERT INT30-C). Each satisfied alloc stores "
        "a payload = (base + r*7) % {mod} with base = (seed mod {mod}) and folds it into a running "
        "modular checksum that stays in [0, {mod}), so the checksum cannot overflow either. The "
        "most-recent block is recycled every {fe}-th success. The arena is freed exactly once at "
        "teardown and recycled blocks return to the intrusive free-list rather than to free(), so "
        "there is no double-free and no leak (SEI CERT MEM31-C). Distinct seeds give distinct request "
        "counts and payload checksums, so the returned satisfied+checksum discriminates against a "
        "constant stub."
    ).format(i=idx, cap=cap, extra=extra, fe=free_every, span=span, mod=mod)

    instruction = (
        "Implement long {fn}(int seed): build a fixed-block pool allocator over a single arena of "
        "{cap} slots managed by an embedded free-list, issue ({cap}+{extra}+(seed mod {span})) "
        "allocation requests recycling the most-recent block every {fe}-th success, and return the "
        "satisfied count plus the running payload checksum modulo {mod}."
    ).format(fn=fn, cap=cap, extra=extra, fe=free_every, span=span, mod=mod)

    return _pack(idx, fn, code, reasoning, instruction,
                 lambda seed: _oracle_topic_02(seed, idx, 0))


# --------------------------------------------------------------------------- #
# Level 1 -- baseline + post-processing SCAN of live blocks (second pass).     #
# --------------------------------------------------------------------------- #
def _level1(idx, fn):
    free_every = 2 + (idx % 3)       # recycle every 2..4 allocs
    cap = max(3 + (idx % 5), free_every)  # enough slots to reach recycle
    extra = 3 + (idx % 4)           # base request padding 3..6
    mod = 100 + (idx % 50)           # payload modulus 100..149 (<1000)
    span = 6                         # seed-derived request span

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "typedef struct Slot_{i} {{\n"
        "    long payload;\n"
        "    size_t free_index;\n"
        "    int live;\n"
        "}} Slot_{i};\n\n"
        "typedef struct Pool_{i} {{\n"
        "    Slot_{i} *slots;   /* payload, liveness, and free stack in one arena */\n"
        "    size_t top;        /* number of free indices on the stack */\n"
        "    size_t cap;\n"
        "}} Pool_{i};\n\n"
        "static int pool_init_{i}(Pool_{i} *p, size_t cap) {{\n"
        "    p->slots = malloc(sizeof(Slot_{i}[{cap}]));\n"
        "    if (p->slots == NULL) {{\n"
        "        p->slots = NULL;\n"
        "        p->cap = 0; p->top = 0;\n"
        "        return -1;\n"
        "    }}\n"
        "    p->cap = cap;\n"
        "    p->top = 0;\n"
        "    for (size_t i = 0; i < cap; ++i) {{\n"
        "        p->slots[i].payload = 0;\n"
        "        p->slots[i].live = 0;\n"
        "        p->slots[p->top++].free_index = i;\n"
        "    }}\n"
        "    return 0;\n"
        "}}\n\n"
        "/* Pop a free slot index into *out; return 1 on success, 0 if exhausted. */\n"
        "static int pool_alloc_{i}(Pool_{i} *p, size_t *out) {{\n"
        "    if (p->top == 0) return 0;\n"
        "    size_t si = p->slots[--p->top].free_index;\n"
        "    p->slots[si].live = 1;\n"
        "    *out = si;\n"
        "    return 1;\n"
        "}}\n\n"
        "static void pool_recycle_{i}(Pool_{i} *p, size_t si) {{\n"
        "    p->slots[si].live = 0;\n"
        "    p->slots[p->top++].free_index = si;\n"
        "}}\n\n"
        "static void pool_destroy_{i}(Pool_{i} *p) {{\n"
        "    free(p->slots);\n"
        "    p->slots = NULL;\n"
        "    p->cap = 0; p->top = 0;\n"
        "}}\n\n"
        "long {fn}(int seed) {{\n"
        "    long req = (long){cap} + (long){extra} + (long)(((seed % {span}) + {span}) % {span});\n"
        "    long base = (long)(((seed % {mod}) + {mod}) % {mod});\n"
        "    Pool_{i} pool;\n"
        "    if (pool_init_{i}(&pool, (size_t){cap}) != 0) return -1;\n"
        "    long satisfied = 0;\n"
        "    size_t last = 0;\n"
        "    for (long r = 0; r < req; ++r) {{\n"
        "        size_t si;\n"
        "        if (pool_alloc_{i}(&pool, &si)) {{\n"
        "            pool.slots[si].payload = (base + r * 3L) % {mod}L;\n"
        "            satisfied += 1;\n"
        "            last = si;\n"
        "            if (satisfied % {fe}L == 0) {{\n"
        "                pool_recycle_{i}(&pool, last);\n"
        "            }}\n"
        "        }}\n"
        "    }}\n"
        "    /* Second pass: fold the payloads of still-live slots modularly. */\n"
        "    long acc = 0;\n"
        "    for (size_t k = 0; k < pool.cap; ++k) {{\n"
        "        if (pool.slots[k].live) acc = (acc + pool.slots[k].payload) % {mod}L;\n"
        "    }}\n"
        "    pool_destroy_{i}(&pool);\n"
        "    return satisfied + acc;\n"
        "}}\n"
    ).format(i=idx, fn=fn, cap=cap, extra=extra, fe=free_every, mod=mod, span=span)

    reasoning = (
        "f_{i} extends the fixed-block pool with a post-processing scan. The pool tracks per-slot "
        "payload, a liveness flag, and a free-list stack of slot indices in one slot arena; init "
        "mallocs that exact-size arena (ISO C11 7.22.3), null-checks it, and frees it once at "
        "teardown per SEI CERT MEM31-C. The request count req = {cap} + {extra} "
        "+ (seed mod {span}) and the payload base (seed mod {mod}) both use floored modulo so they "
        "are seed-sign-independent and bounded. Stage 1 issues req requests, recording each block's "
        "payload = (base + r*3) % {mod} (bounded in [0, {mod}) so no signed overflow, SEI CERT "
        "INT30-C) and recycling the most-recent block every {fe}-th success. Stage 2 walks the "
        "still-live slots and folds their payloads into a modular accumulator that stays in "
        "[0, {mod}). The result adds the bounded satisfied count to that bounded fold, so nothing "
        "overflows. Distinct seeds vary the request "
        "count and payloads, so the result discriminates against a constant stub."
    ).format(i=idx, cap=cap, extra=extra, fe=free_every, mod=mod, span=span)

    instruction = (
        "Implement long {fn}(int seed): build a fixed-block pool of {cap} slots with a free-list "
        "stack, issue ({cap}+{extra}+(seed mod {span})) requests recording payload "
        "((seed mod {mod})+r*3)%{mod} and recycling the most-recent block every {fe}-th success, then "
        "in a second pass fold the payloads of the still-live slots modulo {mod} and return the "
        "satisfied count plus that fold."
    ).format(fn=fn, cap=cap, extra=extra, fe=free_every, mod=mod, span=span)

    return _pack(idx, fn, code, reasoning, instruction,
                 lambda seed: _oracle_topic_02(seed, idx, 1))


# --------------------------------------------------------------------------- #
# Level 2 -- TWO size-class pools + high-water-mark statistic.                 #
# --------------------------------------------------------------------------- #
def _level2(idx, fn):
    cap_s = 2 + (idx % 4)            # small-class capacity 2..5
    cap_l = 2 + (idx % 3)            # large-class capacity 2..4
    extra = 3 + (idx % 5)           # base request padding
    free_every = 2 + (idx % 3)       # recycle every 2..4 allocs (per class)
    span = 7                         # seed-derived request span
    mod = 100 + (idx % 40)           # payload checksum modulus 100..139 (<1000)

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "typedef struct Blk_{i} {{\n"
        "    struct Blk_{i} *next;\n"
        "}} Blk_{i};\n\n"
        "typedef struct Pool_{i} {{\n"
        "    Blk_{i} *arena;\n"
        "    Blk_{i} *free_list;\n"
        "    Blk_{i} *live_list;  /* allocated blocks, newest first */\n"
        "    long live;\n"
        "}} Pool_{i};\n\n"
        "static int pool_init_{i}(Pool_{i} *p, size_t cap) {{\n"
        "    p->arena = malloc(cap * sizeof(Blk_{i}));\n"
        "    if (p->arena == NULL) {{ p->free_list = NULL; p->live_list = NULL; p->live = 0; return -1; }}\n"
        "    p->free_list = NULL;\n"
        "    p->live_list = NULL;\n"
        "    p->live = 0;\n"
        "    for (size_t i = 0; i < cap; ++i) {{\n"
        "        p->arena[i].next = p->free_list;\n"
        "        p->free_list = &p->arena[i];\n"
        "    }}\n"
        "    return 0;\n"
        "}}\n\n"
        "static int pool_alloc_{i}(Pool_{i} *p) {{\n"
        "    if (p->free_list == NULL) return 0;\n"
        "    Blk_{i} *s = p->free_list;\n"
        "    p->free_list = s->next;\n"
        "    s->next = p->live_list;\n"
        "    p->live_list = s;\n"
        "    p->live += 1;\n"
        "    return 1;\n"
        "}}\n\n"
        "static void pool_recycle_{i}(Pool_{i} *p) {{\n"
        "    if (p->live <= 0 || p->live_list == NULL) return;\n"
        "    /* return the most-recently allocated block to the free-list (LIFO). */\n"
        "    Blk_{i} *s = p->live_list;\n"
        "    p->live_list = s->next;\n"
        "    s->next = p->free_list;\n"
        "    p->free_list = s;\n"
        "    p->live -= 1;\n"
        "}}\n\n"
        "static void pool_destroy_{i}(Pool_{i} *p) {{\n"
        "    free(p->arena);\n"
        "    p->arena = NULL;\n"
        "    p->free_list = NULL;\n"
        "    p->live_list = NULL;\n"
        "    p->live = 0;\n"
        "}}\n\n"
        "long {fn}(int seed) {{\n"
        "    long req = (long){cs} + (long){cl} + (long){extra} + "
        "(long)(((seed % {span}) + {span}) % {span});\n"
        "    long base = (long)(((seed % {mod}) + {mod}) % {mod});\n"
        "    Pool_{i} small, large;\n"
        "    if (pool_init_{i}(&small, (size_t){cs}) != 0) return -1;\n"
        "    if (pool_init_{i}(&large, (size_t){cl}) != 0) {{ pool_destroy_{i}(&small); return -1; }}\n"
        "    long satisfied = 0;\n"
        "    long peak = 0;\n"
        "    long chk = 0;\n"
        "    for (long r = 0; r < req; ++r) {{\n"
        "        long allocated = 0;   /* 0 none, 1 small, 2 large */\n"
        "        if (r % 2 == 0) {{\n"
        "            if (pool_alloc_{i}(&small)) {{ satisfied += 1; allocated = 1; }}\n"
        "        }} else {{\n"
        "            if (pool_alloc_{i}(&large)) {{ satisfied += 1; allocated = 2; }}\n"
        "        }}\n"
        "        if (allocated != 0) {{\n"
        "            chk = (chk + base + r + allocated * 11L) % {mod}L;\n"
        "        }}\n"
        "        long cur = small.live + large.live;\n"
        "        if (cur > peak) peak = cur;\n"
        "        if (satisfied > 0 && satisfied % {fe}L == 0) {{\n"
        "            if (small.live >= large.live && small.live > 0) pool_recycle_{i}(&small);\n"
        "            else if (large.live > 0) pool_recycle_{i}(&large);\n"
        "        }}\n"
        "    }}\n"
        "    pool_destroy_{i}(&small);\n"
        "    pool_destroy_{i}(&large);\n"
        "    return satisfied + peak + chk;\n"
        "}}\n"
    ).format(i=idx, fn=fn, cs=cap_s, cl=cap_l, extra=extra, fe=free_every, span=span, mod=mod)

    reasoning = (
        "f_{i} runs TWO size-class pools (small cap {cs}, large cap {cl}), each a fixed-block arena "
        "with an embedded free-list (ISO C11 7.22.3; each arena malloc is null-checked and the small "
        "arena is freed if the large init fails, so no partial-init leak per SEI CERT MEM31-C). The "
        "request count req = {cs} + {cl} + {extra} + (seed mod {span}) uses floored modulo so it is "
        "seed-sign-independent and bounded. Requests are routed by parity; the routine tracks the "
        "satisfied count, a second statistic -- the high-water mark of simultaneously-live blocks "
        "across both pools -- and a class-tagged, seed-dependent modular checksum folded over the "
        "satisfied allocations (each fold (base + r + class*11) % {mod} keeps the checksum in "
        "[0, {mod}), so it cannot overflow). Every free_every-th success it recycles one block from "
        "the more-populated class. Live counts are bounded by the fixed capacities and the satisfied "
        "count by req, so the returned satisfied+peak+checksum cannot overflow (SEI CERT INT30-C). "
        "Both arenas are freed exactly once. Distinct seeds vary the workload and checksum, so the "
        "result discriminates against a constant stub."
    ).format(i=idx, cs=cap_s, cl=cap_l, extra=extra, span=span, mod=mod)

    instruction = (
        "Implement long {fn}(int seed): run two fixed-block pools (small capacity {cs}, large "
        "capacity {cl}), route ({cs}+{cl}+{extra}+(seed mod {span})) requests by parity, track the "
        "peak number of simultaneously-live blocks across both pools and a class-tagged modular "
        "checksum ((seed mod {mod})+r+class*11)%{mod} over satisfied allocations while recycling one "
        "block from the busier class every {fe}-th success, and return the satisfied count plus the "
        "peak plus the checksum."
    ).format(fn=fn, cs=cap_s, cl=cap_l, extra=extra, fe=free_every, span=span, mod=mod)

    return _pack(idx, fn, code, reasoning, instruction,
                 lambda seed: _oracle_topic_02(seed, idx, 2))


# --------------------------------------------------------------------------- #
# Level 3 -- CHUNK-LIST growing pool + two passes over live payloads.          #
# --------------------------------------------------------------------------- #
def _level3(idx, fn):
    chunk_cap = 2 + (idx % 3)       # slots per arena chunk 2..4
    extra = 6 + (idx % 7)           # base request count 6..12 (forces growth)
    free_every = 3 + (idx % 3)      # recycle every 3..5 allocs
    mod = 100 + (idx % 40)          # payload modulus 100..139
    span = 5                        # seed-derived request span
    max_req = extra + span          # static upper bound on requests (for live[])

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "typedef struct Chunk_{i} {{\n"
        "    struct Chunk_{i} *next;     /* next chunk in the chunk list */\n"
        "    size_t cap;\n"
        "    long slots[];               /* flexible array of slot payloads */\n"
        "}} Chunk_{i};\n\n"
        "typedef struct Pool_{i} {{\n"
        "    Chunk_{i} *chunks;          /* head of the chunk list */\n"
        "    long free_count;            /* free slots across all chunks */\n"
        "    long chunk_count;\n"
        "    size_t chunk_cap;\n"
        "}} Pool_{i};\n\n"
        "static void pool_init_{i}(Pool_{i} *p, size_t chunk_cap) {{\n"
        "    p->chunks = NULL;\n"
        "    p->free_count = 0;\n"
        "    p->chunk_count = 0;\n"
        "    p->chunk_cap = chunk_cap;\n"
        "}}\n\n"
        "/* Grow the pool by one fresh arena chunk; 0 on success, -1 on OOM. */\n"
        "static int pool_grow_{i}(Pool_{i} *p) {{\n"
        "    Chunk_{i} *c = malloc(sizeof(Chunk_{i}) + p->chunk_cap * sizeof(long));\n"
        "    if (c == NULL) return -1;\n"
        "    c->cap = p->chunk_cap;\n"
        "    for (size_t k = 0; k < p->chunk_cap; ++k) c->slots[k] = 0;\n"
        "    c->next = p->chunks;\n"
        "    p->chunks = c;\n"
        "    p->free_count += (long)p->chunk_cap;\n"
        "    p->chunk_count += 1;\n"
        "    return 0;\n"
        "}}\n\n"
        "static void pool_destroy_{i}(Pool_{i} *p) {{\n"
        "    Chunk_{i} *c = p->chunks;\n"
        "    while (c != NULL) {{\n"
        "        Chunk_{i} *nx = c->next;\n"
        "        free(c);\n"
        "        c = nx;\n"
        "    }}\n"
        "    p->chunks = NULL;\n"
        "    p->free_count = 0;\n"
        "    p->chunk_count = 0;\n"
        "}}\n\n"
        "long {fn}(int seed) {{\n"
        "    long req = (long){extra} + (long)(((seed % {span}) + {span}) % {span});\n"
        "    long base = (long)(((seed % {mod}) + {mod}) % {mod});\n"
        "    Pool_{i} pool;\n"
        "    pool_init_{i}(&pool, (size_t){cc});\n"
        "    /* live[] records the payloads of currently-allocated blocks. */\n"
        "    long live[{maxreq}];\n"
        "    long nlive = 0;\n"
        "    long satisfied = 0;\n"
        "    for (long r = 0; r < req; ++r) {{\n"
        "        if (pool.free_count == 0) {{\n"
        "            if (pool_grow_{i}(&pool) != 0) {{ pool_destroy_{i}(&pool); return -1; }}\n"
        "        }}\n"
        "        pool.free_count -= 1;\n"
        "        live[nlive++] = (base + r * 5L) % {mod}L;\n"
        "        satisfied += 1;\n"
        "        if (satisfied % {fe}L == 0) {{\n"
        "            nlive -= 1;            /* recycle most-recent live block */\n"
        "            pool.free_count += 1;\n"
        "        }}\n"
        "    }}\n"
        "    /* Second pass: sum the live payloads modularly. */\n"
        "    long acc = 0;\n"
        "    for (long k = 0; k < nlive; ++k) acc = (acc + live[k]) % {mod}L;\n"
        "    long chunks = pool.chunk_count;\n"
        "    pool_destroy_{i}(&pool);\n"
        "    return satisfied + acc + chunks;\n"
        "}}\n"
    ).format(i=idx, fn=fn, cc=chunk_cap, extra=extra, fe=free_every, mod=mod,
             span=span, maxreq=max_req)

    reasoning = (
        "f_{i} implements a GROWING pool allocator. Rather than one fixed arena, the pool grows on "
        "demand: whenever free slots are exhausted it mallocs a fresh arena chunk of {cc} slots "
        "(ISO C11 7.22.3; uses a flexible array member per 6.7.2.1) and links it into a chunk list, "
        "adding {cc} to the free count. The request count req = {extra} + (seed mod {span}) uses "
        "floored modulo so it is seed-sign-independent and bounded by {maxreq}, which is also the "
        "static size of the live[] array, so no out-of-bounds write can occur (SEI CERT ARR30-C). "
        "Each request records a payload = (base + r*5) % {mod} with base = (seed mod {mod}) into "
        "live[] (bounded in [0, {mod}) so no signed overflow per SEI CERT INT30-C) and recycles the "
        "most-recent live block every {fe}-th success. A second pass sums the live payloads into a "
        "modular accumulator that stays in [0, {mod}). The result adds the satisfied count (bounded "
        "by {maxreq}), that bounded fold, and the chunk count (bounded by {maxreq}), so nothing "
        "overflows. The entire chunk list is walked and freed exactly once at teardown -- every "
        "malloc'd chunk is freed on both the normal and the OOM-during-grow path, so no leak (SEI "
        "CERT MEM31-C). Distinct seeds vary the request count and payloads, so the result "
        "discriminates against a constant stub."
    ).format(i=idx, cc=chunk_cap, extra=extra, fe=free_every, mod=mod, span=span, maxreq=max_req)

    instruction = (
        "Implement long {fn}(int seed): build a growing pool allocator that adds a fresh arena chunk "
        "of {cc} slots (linked into a chunk list) whenever free slots run out, issue "
        "({extra}+(seed mod {span})) requests recording payload ((seed mod {mod})+r*5)%{mod} and "
        "recycling the most-recent block every {fe}-th success, then in a second pass sum the live "
        "payloads modulo {mod} and return the satisfied count plus that sum plus the number of "
        "chunks allocated."
    ).format(fn=fn, cc=chunk_cap, extra=extra, fe=free_every, mod=mod, span=span)

    return _pack(idx, fn, code, reasoning, instruction,
                 lambda seed: _oracle_topic_02(seed, idx, 3))


def gen_topic_02_tests(idx, complexity=0):
    """Spec-derived allocator seeds including signed-int boundaries."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_02(seed, idx, complexity),
            discriminates_because=f"pool-seed:{seed}",
        )
        for seed in SEEDS
    ]


family_topic_02.gen_tests = gen_topic_02_tests


def gen_topic_02_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for allocator summaries."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    positive_quad = family_topic_02(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="long f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_02(seed, idx, complexity),
            sample_inputs=SEEDS,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=SEEDS,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_02.gen_negatives = gen_topic_02_negatives
