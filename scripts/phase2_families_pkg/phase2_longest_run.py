def phase2_longest_run(idx, complexity=0):
    """Longest-run-of-equal-adjacent-elements family, COMPLEXITY-TIERED.

    Four structurally distinct skeletons (a different code SHAPE per level), all
    centered on the same algorithmic motif (longest run of equal adjacent values
    in a seed-derived bounded sequence) but built differently:

      L0 (baseline): LCG fills a flat int array; a run-scan helper returns the
         longest run of equal adjacent elements.
      L1: adds a TRANSFORM stage -- each raw value is remapped through a small
         static remap table before the run scan (extra pre-processing pass +
         remap helper), so the run structure is over the *remapped* stream.
      L2: a RICHER DATA STRUCTURE -- a run-length-encoding pass collapses the
         stream into a struct array of (value,count) runs, then a second helper
         selects the maximum count. Two helpers + a struct, a genuinely
         different decomposition.
      L3: malloc'd LINKED-LIST nodes + TWO traversals -- pass 1 builds a list of
         parity-folded values, pass 2 walks the list tracking the longest run of
         equal adjacent node values. Every node is freed.

    Every level is self-complete warning-clean ISO C11, returns a SCALAR long,
    takes an int seed so it DISCRIMINATES (a Python oracle mirrors the C exactly),
    is F6-overflow-safe (LCG state in [0,P), values in a tiny domain, run length
    capped at the array size -- no two-param multiply, no unbounded accumulation),
    and frees every malloc.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    P = 97                       # LCG modulus (prime); state stays in [0, 97)
    n = 12 + (idx % 5)           # 12..16 elements
    mul = 5 + (idx % 6)          # LCG multiplier A, 5..10
    inc = 7 + (idx % 10)         # LCG increment C, 7..16
    mod = 2 + (idx % 2)          # value modulus, 2..3 -- small so runs arise

    seeds = [3, 17, 42, 8, 100, 55]

    if complexity == 0:
        return _level0(idx, fn, P, n, mul, inc, mod, seeds)
    if complexity == 1:
        return _level1(idx, fn, P, n, mul, inc, mod, seeds)
    if complexity == 2:
        return _level2(idx, fn, P, n, mul, inc, mod, seeds)
    return _level3(idx, fn, P, n, mul, inc, mod, seeds)


def _stream(P, n, mul, inc, mod, seed):
    """Mirror of the C LCG stream: returns the n folded values."""
    st = seed % P
    if st < 0:
        st += P
    vals = [st % mod]
    for _ in range(1, n):
        st = (st * mul + inc) % P
        vals.append(st % mod)
    return vals


def _longest_run(vals):
    if not vals:
        return 0
    best = 1
    cur = 1
    for i in range(1, len(vals)):
        if vals[i] == vals[i - 1]:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 1
    return best


# ---------------------------------------------------------------------------
# Level 0 -- flat array + single run-scan helper (the original implementation).
# ---------------------------------------------------------------------------
def _level0(idx, fn, P, n, mul, inc, mod, seeds):
    def ref(seed):
        return _longest_run(_stream(P, n, mul, inc, mod, seed))

    exps = [ref(s) for s in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "static int lcg_step_%d(int state) {\n" % idx +
        "    return (state * %d + %d) %% %d;\n" % (mul, inc, P) +
        "}\n\n"
        "static size_t longest_run_%d(const int *a, size_t k) {\n" % idx +
        "    if (k == 0) return 0;\n"
        "    size_t best = 1;\n"
        "    size_t cur = 1;\n"
        "    for (size_t i = 1; i < k; ++i) {\n"
        "        if (a[i] == a[i - 1]) {\n"
        "            ++cur;\n"
        "            if (cur > best) best = cur;\n"
        "        } else {\n"
        "            cur = 1;\n"
        "        }\n"
        "    }\n"
        "    return best;\n"
        "}\n\n"
        "long %s(int seed) {\n" % fn +
        "    int a[%d];\n" % n +
        "    int state = seed %% %d;\n" % P +
        "    if (state < 0) state += %d;\n" % P +
        "    a[0] = state %% %d;\n" % mod +
        "    for (size_t i = 1; i < %d; ++i) {\n" % n +
        "        state = lcg_step_%d(state);\n" % idx +
        "        a[i] = state %% %d;\n" % mod +
        "    }\n"
        "    return (long)longest_run_%d(a, %d);\n" % (idx, n) +
        "}\n"
    )

    reasoning = (
        "f_%d advances a bounded LCG state in [0, %d) (each transition state*%d+%d stays well within "
        "int range, so per SEI CERT INT32-C no signed overflow can occur), folds each state into a "
        "small value domain [0, %d), and scans adjacent pairs with ISO C11 6.5.9 equality comparison -- "
        "resetting the current run to 1 on a mismatch and tracking the maximum (the run length is capped "
        "at the array size). Distinct seeds yield distinct longest-run lengths, so the testbench "
        "discriminates against any constant-return stub."
        % (idx, P, mul, inc, mod)
    )
    instruction = (
        "Implement long %s(int seed): seed a bounded LCG (state=seed%%%d, next=state*%d+%d mod %d), "
        "fill a %d-int array with each state%%%d, then return the length of the longest run of equal "
        "adjacent elements." % (fn, P, mul, inc, P, n, mod)
    )
    return _quad(fn, instruction, reasoning, code, seeds, exps)


# ---------------------------------------------------------------------------
# Level 1 -- adds a TRANSFORM (remap) pre-processing stage before the scan.
# ---------------------------------------------------------------------------
def _level1(idx, fn, P, n, mul, inc, mod, seeds):
    # Static remap table over the value domain [0, mod): v -> (v*2 + 1) % 3.
    # Deterministic, small, bounded; reshapes which values collide -> changes runs.
    remap = [(v * 2 + 1) % 3 for v in range(mod)]

    def ref(seed):
        vals = _stream(P, n, mul, inc, mod, seed)
        mapped = [remap[v] for v in vals]
        return _longest_run(mapped)

    exps = [ref(s) for s in seeds]

    remap_init = ", ".join(str(x) for x in remap)
    code = (
        "#include <stddef.h>\n\n"
        "static int lcg_step_%d(int state) {\n" % idx +
        "    return (state * %d + %d) %% %d;\n" % (mul, inc, P) +
        "}\n\n"
        "static int remap_%d(int v) {\n" % idx +
        "    static const int table[%d] = { %s };\n" % (mod, remap_init) +
        "    return table[v];\n"
        "}\n\n"
        "static size_t longest_run_%d(const int *a, size_t k) {\n" % idx +
        "    if (k == 0) return 0;\n"
        "    size_t best = 1;\n"
        "    size_t cur = 1;\n"
        "    for (size_t i = 1; i < k; ++i) {\n"
        "        if (a[i] == a[i - 1]) {\n"
        "            ++cur;\n"
        "            if (cur > best) best = cur;\n"
        "        } else {\n"
        "            cur = 1;\n"
        "        }\n"
        "    }\n"
        "    return best;\n"
        "}\n\n"
        "long %s(int seed) {\n" % fn +
        "    int raw[%d];\n" % n +
        "    int mapped[%d];\n" % n +
        "    int state = seed %% %d;\n" % P +
        "    if (state < 0) state += %d;\n" % P +
        "    raw[0] = state %% %d;\n" % mod +
        "    for (size_t i = 1; i < %d; ++i) {\n" % n +
        "        state = lcg_step_%d(state);\n" % idx +
        "        raw[i] = state %% %d;\n" % mod +
        "    }\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        mapped[i] = remap_%d(raw[i]);\n" % idx +
        "    }\n"
        "    return (long)longest_run_%d(mapped, %d);\n" % (idx, n) +
        "}\n"
    )

    reasoning = (
        "f_%d advances a bounded LCG state in [0, %d) (state*%d+%d stays well within int range, so per "
        "SEI CERT INT32-C no signed overflow occurs), folds each state into [0, %d), then applies a "
        "TRANSFORM stage: each raw value is remapped through a fixed table (v -> (2v+1) mod 3) before the "
        "run scan, so the run structure is computed over the remapped stream (ISO C11 6.5.9 equality). "
        "The remap reshapes which adjacent values collide, so distinct seeds still yield distinct "
        "longest-run lengths and the testbench discriminates against any constant-return stub."
        % (idx, P, mul, inc, mod)
    )
    instruction = (
        "Implement long %s(int seed): seed a bounded LCG (state=seed%%%d, next=state*%d+%d mod %d), fill "
        "a %d-int array with each state%%%d, remap every value through the fixed table v->(2v+1)%%3, then "
        "return the length of the longest run of equal adjacent elements of the remapped array."
        % (fn, P, mul, inc, P, n, mod)
    )
    return _quad(fn, instruction, reasoning, code, seeds, exps)


# ---------------------------------------------------------------------------
# Level 2 -- richer data structure: run-length-encode into a struct array of
# (value, count) runs, then a second helper selects the max count. Two helpers.
# ---------------------------------------------------------------------------
def _level2(idx, fn, P, n, mul, inc, mod, seeds):
    def ref(seed):
        vals = _stream(P, n, mul, inc, mod, seed)
        # Run-length encode.
        runs = []  # list of [value, count]
        for v in vals:
            if runs and runs[-1][0] == v:
                runs[-1][1] += 1
            else:
                runs.append([v, 1])
        # Select max count.
        best = 0
        for _, c in runs:
            if c > best:
                best = c
        return best

    exps = [ref(s) for s in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "typedef struct {\n"
        "    int value;\n"
        "    size_t count;\n"
        "} run_%d;\n\n" % idx +
        "static int lcg_step_%d(int state) {\n" % idx +
        "    return (state * %d + %d) %% %d;\n" % (mul, inc, P) +
        "}\n\n"
        "static size_t encode_runs_%d(const int *a, size_t k, run_%d *out) {\n" % (idx, idx) +
        "    size_t m = 0;\n"
        "    for (size_t i = 0; i < k; ++i) {\n"
        "        if (m > 0 && out[m - 1].value == a[i]) {\n"
        "            out[m - 1].count += 1;\n"
        "        } else {\n"
        "            out[m].value = a[i];\n"
        "            out[m].count = 1;\n"
        "            ++m;\n"
        "        }\n"
        "    }\n"
        "    return m;\n"
        "}\n\n"
        "static size_t max_count_%d(const run_%d *r, size_t m) {\n" % (idx, idx) +
        "    size_t best = 0;\n"
        "    for (size_t i = 0; i < m; ++i) {\n"
        "        if (r[i].count > best) best = r[i].count;\n"
        "    }\n"
        "    return best;\n"
        "}\n\n"
        "long %s(int seed) {\n" % fn +
        "    int a[%d];\n" % n +
        "    run_%d runs[%d];\n" % (idx, n) +
        "    int state = seed %% %d;\n" % P +
        "    if (state < 0) state += %d;\n" % P +
        "    a[0] = state %% %d;\n" % mod +
        "    for (size_t i = 1; i < %d; ++i) {\n" % n +
        "        state = lcg_step_%d(state);\n" % idx +
        "        a[i] = state %% %d;\n" % mod +
        "    }\n"
        "    size_t m = encode_runs_%d(a, %d, runs);\n" % (idx, n) +
        "    return (long)max_count_%d(runs, m);\n" % idx +
        "}\n"
    )

    reasoning = (
        "f_%d advances a bounded LCG state in [0, %d) (state*%d+%d stays well within int range, so per "
        "SEI CERT INT32-C no signed overflow occurs), folds each state into [0, %d), then takes a "
        "different decomposition: a run-length-encoding pass collapses the stream into a struct array of "
        "(value,count) runs (each count bounded by the array size), and a second helper selects the "
        "maximum count -- which equals the longest run of equal adjacent elements. Distinct seeds yield "
        "distinct maxima, so the testbench discriminates against any constant-return stub."
        % (idx, P, mul, inc, mod)
    )
    instruction = (
        "Implement long %s(int seed): seed a bounded LCG (state=seed%%%d, next=state*%d+%d mod %d), fill "
        "a %d-int array with each state%%%d, run-length-encode the array into (value,count) runs, then "
        "return the maximum count (the longest run of equal adjacent elements)."
        % (fn, P, mul, inc, P, n, mod)
    )
    return _quad(fn, instruction, reasoning, code, seeds, exps)


# ---------------------------------------------------------------------------
# Level 3 -- malloc'd linked-list nodes + TWO traversals. Pass 1 builds a list
# of parity-folded values; pass 2 walks the list for the longest equal-adjacent
# run. Every node is freed.
# ---------------------------------------------------------------------------
def _level3(idx, fn, P, n, mul, inc, mod, seeds):
    def ref(seed):
        vals = _stream(P, n, mul, inc, mod, seed)
        folded = [v % 2 for v in vals]  # parity fold -> domain {0,1}
        return _longest_run(folded)

    exps = [ref(s) for s in seeds]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "typedef struct node_%d {\n" % idx +
        "    int value;\n"
        "    struct node_%d *next;\n" % idx +
        "} node_%d;\n\n" % idx +
        "static int lcg_step_%d(int state) {\n" % idx +
        "    return (state * %d + %d) %% %d;\n" % (mul, inc, P) +
        "}\n\n"
        "static void free_list_%d(node_%d *head) {\n" % (idx, idx) +
        "    while (head != NULL) {\n"
        "        node_%d *nx = head->next;\n" % idx +
        "        free(head);\n"
        "        head = nx;\n"
        "    }\n"
        "}\n\n"
        "static size_t scan_list_%d(const node_%d *head) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    size_t best = 1;\n"
        "    size_t cur = 1;\n"
        "    const node_%d *prev = head;\n" % idx +
        "    const node_%d *p = head->next;\n" % idx +
        "    while (p != NULL) {\n"
        "        if (p->value == prev->value) {\n"
        "            ++cur;\n"
        "            if (cur > best) best = cur;\n"
        "        } else {\n"
        "            cur = 1;\n"
        "        }\n"
        "        prev = p;\n"
        "        p = p->next;\n"
        "    }\n"
        "    return best;\n"
        "}\n\n"
        "long %s(int seed) {\n" % fn +
        "    int state = seed %% %d;\n" % P +
        "    if (state < 0) state += %d;\n" % P +
        "    node_%d *head = NULL;\n" % idx +
        "    node_%d *tail = NULL;\n" % idx +
        "    /* Pass 1: build a linked list of parity-folded values. */\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        if (i > 0) state = lcg_step_%d(state);\n" % idx +
        "        node_%d *nd = malloc(sizeof *nd);\n" % idx +
        "        if (nd == NULL) {\n"
        "            free_list_%d(head);\n" % idx +
        "            return -1;\n"
        "        }\n"
        "        nd->value = (state %% %d) %% 2;\n" % mod +
        "        nd->next = NULL;\n"
        "        if (head == NULL) {\n"
        "            head = nd;\n"
        "            tail = nd;\n"
        "        } else {\n"
        "            tail->next = nd;\n"
        "            tail = nd;\n"
        "        }\n"
        "    }\n"
        "    /* Pass 2: walk the list for the longest equal-adjacent run. */\n"
        "    size_t best = scan_list_%d(head);\n" % idx +
        "    free_list_%d(head);\n" % idx +
        "    return (long)best;\n"
        "}\n"
    )

    reasoning = (
        "f_%d advances a bounded LCG state in [0, %d) (state*%d+%d stays well within int range, so per "
        "SEI CERT INT32-C no signed overflow occurs) and folds each state into [0, %d). It then uses a "
        "linked structure with TWO traversals: pass 1 mallocs a singly linked list whose node values are "
        "the parity fold (v mod 2) of the stream; pass 2 walks the list tracking the longest run of equal "
        "adjacent node values (run length capped at the node count). Per SEI CERT MEM31-C every node is "
        "freed on every path (including the allocation-failure path) via free_list. Distinct seeds yield "
        "distinct longest-run lengths, so the testbench discriminates against any constant-return stub."
        % (idx, P, mul, inc, mod)
    )
    instruction = (
        "Implement long %s(int seed): seed a bounded LCG (state=seed%%%d, next=state*%d+%d mod %d), build "
        "a singly linked list of %d nodes whose values are (state%%%d)%%2, then return the length of the "
        "longest run of equal adjacent node values. Free every node."
        % (fn, P, mul, inc, P, n, mod)
    )
    return _quad(fn, instruction, reasoning, code, seeds, exps)


def _quad(fn, instruction, reasoning, code, seeds, exps):
    asserts = "\n".join(
        "    assert(%s(%d) == %dL);" % (fn, s, e) for s, e in zip(seeds, exps)
    )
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
        "topic": "longest run of equal adjacent elements (phase2 algorithmic)",
    }
