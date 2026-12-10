"""Family family_arr_search -- linear search for the first matching index in an
integer array, COMPLEXITY-TIERED into four structurally distinct skeletons.

Topic stays EXACTLY "linear search for first matching index in an integer
array" at every tier; only the surrounding structure grows in complexity.

  tier 0 -- baseline COMPLEX routine: build a seed-derived int buffer via a
    bounded modular map, then a single forward linear-search pass returns the
    index of the first element equal to a fixed target (or -1). One helper
    (the builder) + the entry point.

  tier 1 -- tier 0 + a pre-processing TRANSFORM stage: a first pass maps each
    raw element through a small reversible transform into a second buffer, then
    a second pass linear-searches that transformed buffer for the first index
    whose value equals the (likewise-transformed) target. Adds a helper and a
    distinct two-stage transform->search shape.

  tier 2 -- richer: alongside the array, a SECOND computed quantity is folded
    into the result. A first scan derives a dynamic target (the value at the
    array's modular midpoint), a linear search finds the first index equal to
    that derived target, and the result combines that index with a second
    computed quantity (the count of elements strictly less than the target),
    floored-modulo-reduced. Two computed quantities, two scans.

  tier 3 -- singly-linked-list variant + second traversal: the seed-derived
    values are pushed onto a malloc'd linked list, one traversal linear-searches
    for the first node equal to the target recording its position, and a second
    recursive traversal counts matches; the result encodes position and count.
    A pointer-linked structure, a node helper, a recursive accumulator, and an
    explicit free walk.

Every tier is self-complete warning-clean ISO C11, returns a scalar int from
f_{idx}(int seed), discriminates on seed (>=4 asserts, >=2 distinct expected
values from a Python oracle that EXACTLY mirrors the C), is F6-overflow-safe
(all element values bounded in [0, mod) with mod < 1000, fixed small counts,
floored modulo on both sides, no two-param multiply of unbounded ints, no
unbounded accumulation), and frees every malloc.
"""


def family_arr_search(idx, complexity=0):
    """Return a verified strict-C quadruplet for the linear-search family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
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


# --- shared parameterization + oracle helpers (mirror the C exactly) --------

def _params(idx):
    n = 6 + (idx % 4)          # 6..9 elements
    mul = 1 + (idx % 5)        # 1..5
    add = idx % 7              # 0..6
    mod = 17 + (idx % 23)      # 17..39  (small, < 1000)
    target = (idx % (mod // 2)) + 1   # in [1, mod/2], so often present
    return n, mul, add, mod, target


def _elem(seed, i, mul, add, mod):
    """Floored (non-negative) modulo so the Python oracle matches C's truncated
    `%` for any seed sign; identical to plain `%` for the family's positive
    seeds, but future-proofs C/Python parity if a negative seed is ever used."""
    s = ((seed % mod) + mod) % mod
    return ((s + i * mul + add) % mod)


def _discriminating_seed_specs(idx, oracle):
    """Return five deterministic seeds with at least two oracle outputs.

    The usual modular boundaries are useful probes, but some parameterizations
    place every one of them on the same output plateau.  The input domain is
    tiny (``mod <= 39``), so replace the interior point with the first exact
    oracle witness when that happens.  A genuinely constant family is a
    producer bug and must fail loudly instead of publishing a weak bench.
    """
    _n, _mul, _add, mod, _target = _params(idx)
    seed_specs = [
        (0, "boundary:seed=0_min_modular"),
        (mod - 1, "boundary:seed=mod-1_boundary_residue"),
        (mod, "boundary:seed=mod_wraparound_equiv_to_0"),
        (mod // 2, "interior:seed=mod/2_midpoint"),
        (-1, "boundary:seed=-1_floored_modulo_probe"),
    ]
    if len({oracle(seed) for seed, _why in seed_specs}) >= 2:
        return seed_specs

    baseline = oracle(0)
    for seed in range(1, mod):
        if oracle(seed) != baseline:
            seed_specs[3] = (
                seed,
                "interior:seed=oracle_discrimination_witness",
            )
            return seed_specs
    raise RuntimeError(
        f"family_arr_search idx={idx} is constant over its full modular domain"
    )


# --- shared C snippet: fill a[] with the seed-derived bounded values --------

def _emit_fill(mul, add, mod):
    """C loop body filling a[i]; values bounded in [0, mod) (mod < 1000)."""
    return (
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        a[i] = ((((seed %% %d) + %d) %% %d + (int)i * %d + %d) %% %d);\n" % (mod, mod, mod, mul, add, mod) +
        "    }\n"
    )


def _pack(idx, fn, code, reasoning, instruction, ref):
    seed_specs = _discriminating_seed_specs(idx, ref)
    asserts = "\n".join(
        "    assert(%s(%d) == %d);" % (fn, seed, ref(seed))
        for seed, _why in seed_specs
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
        "topic": "linear search for first matching index in an integer array",
    }


# --------------------------------------------------------------------------- #
# tier 0 -- build buffer, single linear-search pass for first match.          #
# --------------------------------------------------------------------------- #
def _level0(idx, fn):
    n, mul, add, mod, target = _params(idx)

    def ref(seed):
        a = [_elem(seed, i, mul, add, mod) for i in range(n)]
        for i, v in enumerate(a):
            if v == target:
                return i
        return -1

    code = (
        "#include <stddef.h>\n\n"
        "/* Linear search: index of the first element equal to key, else -1. */\n"
        "static int find_first_%d(const int *a, size_t n, int key) {\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (a[i] == key) {\n"
        "            return (int)i;\n"
        "        }\n"
        "    }\n"
        "    return -1;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int a[%d];\n" % n +
        _emit_fill(mul, add, mod) +
        "    return find_first_%d(a, n, %d);\n" % (idx, target) +
        "}\n"
    )
    reasoning = (
        "f_%d fills a fixed array of %d ints from the seed via a modular map, so every element is "
        "bounded in [0, %d) and per SEI CERT INT30-C/INT32-C no arithmetic overflow can occur (the "
        "only operations are the bounded modular fill and comparisons, no accumulation). It then runs "
        "a single forward linear-search pass that compares each a[i] against the target %d using the "
        "ISO C11 6.5.9 equality operator and returns the index of the first match, or -1 when absent. "
        "The size_t loop counter matches n so the i < n comparison has no signed/unsigned mismatch "
        "(CERT INT02-C); the returned index is bounded by n and fits in int. Distinct seeds yield "
        "distinct first-match indices, so the testbench discriminates against any constant-return "
        "stub." % (idx, n, mod, target)
    )
    instruction = (
        "Implement int %s(int seed): build an array of %d ints where a[i]=((seed%%%d)+i*%d+%d)%%%d, "
        "then return the index of the first element equal to %d, or -1 if none." %
        (fn, n, mod, mul, add, mod, target)
    )
    return _pack(idx, fn, code, reasoning, instruction, ref)


# --------------------------------------------------------------------------- #
# tier 1 -- pre-process TRANSFORM pass, then linear-search transformed array. #
# --------------------------------------------------------------------------- #
def _level1(idx, fn):
    n, mul, add, mod, target = _params(idx)
    shift = 1 + (idx % 5)   # transform: x -> (x + shift) % mod

    def transform(x):
        return (x + shift) % mod

    def ref(seed):
        a = [_elem(seed, i, mul, add, mod) for i in range(n)]
        b = [transform(x) for x in a]
        key = transform(target)
        for i, v in enumerate(b):
            if v == key:
                return i
        return -1

    code = (
        "#include <stddef.h>\n\n"
        "/* Reversible transform: shift modulo the domain, stays in [0, %d). */\n" % mod +
        "static int transform_%d(int x) {\n" % idx +
        "    return (x + %d) %% %d;\n" % (shift, mod) +
        "}\n\n"
        "/* Linear search: index of the first element equal to key, else -1. */\n"
        "static int find_first_%d(const int *a, size_t n, int key) {\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (a[i] == key) {\n"
        "            return (int)i;\n"
        "        }\n"
        "    }\n"
        "    return -1;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int a[%d];\n" % n +
        _emit_fill(mul, add, mod) +
        "    /* Stage 1: pre-process every element through the transform. */\n"
        "    int b[%d];\n" % n +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        b[i] = transform_%d(a[i]);\n" % idx +
        "    }\n"
        "    /* Stage 2: linear-search the transformed buffer for the transformed target. */\n"
        "    int key = transform_%d(%d);\n" % (idx, target) +
        "    return find_first_%d(b, n, key);\n" % idx +
        "}\n"
    )
    reasoning = (
        "f_%d fills a fixed array of %d ints from the seed via a modular map (every element in "
        "[0, %d)), then runs a two-stage pipeline. Stage 1 pre-processes each element through a "
        "reversible shift transform x -> (x + %d) %% %d that keeps the value in [0, %d), so per SEI "
        "CERT INT30-C/INT32-C no overflow occurs (the addend and result are both small and bounded). "
        "Stage 2 linear-searches the transformed buffer for the first index whose value equals the "
        "likewise-transformed target using the ISO C11 6.5.9 equality operator, returning that index "
        "or -1. The size_t counters match n (CERT INT02-C, no signed/unsigned mismatch). Because the "
        "transform is a bijection on [0, %d), a value matches the transformed target iff its original "
        "matched the original target, so the first-match index is well defined. Distinct seeds yield "
        "distinct first-match indices, so the testbench discriminates against any constant-return "
        "stub." % (idx, n, mod, shift, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): build an array of %d ints where a[i]=((seed%%%d)+i*%d+%d)%%%d, "
        "map every element through x->(x+%d)%%%d, then return the index of the first transformed "
        "element equal to the transformed value of %d, or -1 if none." %
        (fn, n, mod, mul, add, mod, shift, mod, target)
    )
    return _pack(idx, fn, code, reasoning, instruction, ref)


# --------------------------------------------------------------------------- #
# tier 2 -- dynamic target + a SECOND computed quantity folded into result.   #
# --------------------------------------------------------------------------- #
def _level2(idx, fn):
    n, mul, add, mod, _target = _params(idx)

    def floormod(x, m):
        return ((x % m) + m) % m

    def ref(seed):
        a = [_elem(seed, i, mul, add, mod) for i in range(n)]
        # Derive a dynamic target: the value at the modular midpoint of the array.
        mid = n // 2
        derived = a[mid]
        # Linear search for the first index equal to the derived target.
        first = -1
        for i, v in enumerate(a):
            if v == derived:
                first = i
                break
        # Second computed quantity: count of elements strictly less than target.
        less = 0
        for v in a:
            if v < derived:
                less += 1
        # Fold both into a scalar, floored-modulo reduced (both >= 0 here, but
        # floormod future-proofs parity).
        return floormod((first + 1) * 100 + less, 100003)

    code = (
        "#include <stddef.h>\n\n"
        "/* Linear search: index of the first element equal to key, else -1. */\n"
        "static int find_first_%d(const int *a, size_t n, int key) {\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (a[i] == key) {\n"
        "            return (int)i;\n"
        "        }\n"
        "    }\n"
        "    return -1;\n"
        "}\n\n"
        "/* Count elements strictly less than key. */\n"
        "static int count_less_%d(const int *a, size_t n, int key) {\n" % idx +
        "    int c = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (a[i] < key) {\n"
        "            ++c;\n"
        "        }\n"
        "    }\n"
        "    return c;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int a[%d];\n" % n +
        _emit_fill(mul, add, mod) +
        "    /* Derive a dynamic target from the array's midpoint value. */\n"
        "    int derived = a[n / 2];\n"
        "    /* Quantity 1: index of the first element equal to the derived target. */\n"
        "    int first = find_first_%d(a, n, derived);\n" % idx +
        "    /* Quantity 2: how many elements are strictly less than the target. */\n"
        "    int less = count_less_%d(a, n, derived);\n" % idx +
        "    /* Fold both into one scalar. first+1 in [1, n], less in [0, n],\n"
        "       so (first+1)*100 + less <= (n+1)*100 + n, far below INT_MAX. */\n"
        "    long folded = (long)(first + 1) * 100 + less;\n"
        "    long reduced = ((folded % 100003L) + 100003L) % 100003L;\n"
        "    return (int)reduced;\n"
        "}\n"
    )
    reasoning = (
        "f_%d fills a fixed array of %d ints from the seed via a modular map (every element in "
        "[0, %d)), then computes two quantities and folds them. First it derives a dynamic target as "
        "the value at the array midpoint a[n/2]; a linear-search pass returns the index of the first "
        "element equal to that derived target (ISO C11 6.5.9 equality), which always exists because "
        "the midpoint itself matches, so first is in [0, n). A second scan counts elements strictly "
        "less than the target (6.5.8 relational), giving less in [0, n]. The two are folded as "
        "(first+1)*100 + less; with n <= 9 this is at most about 1000, computed in long and reduced "
        "by floored modulo 100003, so per SEI CERT INT30-C/INT32-C no overflow can occur (the "
        "multiply is by the compile-time constant 100 on a value bounded by n+1). size_t counters "
        "match n (CERT INT02-C). Distinct seeds yield distinct (first, less) folds, so the testbench "
        "discriminates against any constant-return stub." % (idx, n, mod)
    )
    instruction = (
        "Implement int %s(int seed): build an array of %d ints where a[i]=((seed%%%d)+i*%d+%d)%%%d, "
        "take the midpoint value a[n/2] as the target, find the index of the first element equal to "
        "it and count how many elements are strictly less than it, then return "
        "((first+1)*100 + count) reduced modulo 100003." %
        (fn, n, mod, mul, add, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, ref)


# --------------------------------------------------------------------------- #
# tier 3 -- singly-linked list + linear-search traversal + recursive count.   #
# --------------------------------------------------------------------------- #
def _level3(idx, fn):
    n, mul, add, mod, target = _params(idx)

    def floormod(x, m):
        return ((x % m) + m) % m

    def ref(seed):
        vals = [_elem(seed, i, mul, add, mod) for i in range(n)]
        # Build list by pushing onto head -> list order is reversed vs vals.
        lst = []
        for v in vals:
            lst.insert(0, v)
        # Traversal 1: linear search for the first node equal to target.
        pos = -1
        for i, v in enumerate(lst):
            if v == target:
                pos = i
                break
        # Traversal 2 (recursive in C): count nodes equal to target.
        cnt = sum(1 for v in lst if v == target)
        return floormod((pos + 1) * 100 + cnt, 100003)

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "/* Allocate a node holding value, linked before old head; NULL on OOM. */\n"
        "static struct Node_%d *push_%d(struct Node_%d *head, int value) {\n" % (idx, idx, idx) +
        "    struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "    if (node == NULL) return NULL;\n"
        "    node->value = value;\n"
        "    node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "/* Traversal 1: position of the first node equal to key, else -1. */\n"
        "static int find_first_%d(const struct Node_%d *head, int key) {\n" % (idx, idx) +
        "    int i = 0;\n"
        "    for (const struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        if (cur->value == key) {\n"
        "            return i;\n"
        "        }\n"
        "        ++i;\n"
        "    }\n"
        "    return -1;\n"
        "}\n\n"
        "/* Traversal 2 (recursive): count nodes equal to key. */\n"
        "static int count_eq_%d(const struct Node_%d *head, int key) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    int rest = count_eq_%d(head->next, key);\n" % idx +
        "    if (head->value == key) return 1 + rest;\n"
        "    return rest;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int v = ((((seed %% %d) + %d) %% %d + (int)i * %d + %d) %% %d);\n" % (mod, mod, mod, mul, add, mod) +
        "        struct Node_%d *next = push_%d(head, v);\n" % (idx, idx) +
        "        if (next == NULL) {\n"
        "            while (head != NULL) { struct Node_%d *tmp = head->next; free(head); head = tmp; }\n" % idx +
        "            return -1;\n"
        "        }\n"
        "        head = next;\n"
        "    }\n"
        "    /* Traversal 1: linear search for the first match position. */\n"
        "    int pos = find_first_%d(head, %d);\n" % (idx, target) +
        "    /* Traversal 2: recursively count the matches. */\n"
        "    int cnt = count_eq_%d(head, %d);\n" % (idx, target) +
        "    while (head != NULL) {\n"
        "        struct Node_%d *tmp = head->next;\n" % idx +
        "        free(head);\n"
        "        head = tmp;\n"
        "    }\n"
        "    /* pos+1 in [0, n], cnt in [0, n]; (pos+1)*100 + cnt <= (n+1)*100 + n,\n"
        "       far below INT_MAX, then floored-modulo reduced. */\n"
        "    long folded = (long)(pos + 1) * 100 + cnt;\n"
        "    long reduced = ((folded % 100003L) + 100003L) % 100003L;\n"
        "    return (int)reduced;\n"
        "}\n"
    )
    reasoning = (
        "f_%d pushes %d seed-derived values (each bounded in [0, %d) by a modular map) onto a malloc'd "
        "singly-linked list, then makes two traversals. Traversal 1 is a linear search returning the "
        "position of the first node whose value equals the target %d (ISO C11 6.5.9 equality), or -1. "
        "Traversal 2 is a recursive accumulator counting nodes equal to the target. The result folds "
        "both as (pos+1)*100 + cnt with pos+1 in [0, n] and cnt in [0, n]; with n <= 9 the fold is at "
        "most about 1000, computed in long and reduced by floored modulo 100003, so per SEI CERT "
        "INT30-C/INT32-C no overflow can occur (the only multiply is by the compile-time constant 100 "
        "on a value bounded by n+1). Every node is freed before the fold, including on the OOM path, "
        "per SEI CERT MEM31-C (no leak). Distinct seeds yield distinct (pos, cnt) folds, so the "
        "testbench discriminates against any constant-return stub." % (idx, n, mod, target)
    )
    instruction = (
        "Implement int %s(int seed): push %d values v_i=((seed%%%d)+i*%d+%d)%%%d onto a singly-linked "
        "list (newest first), find the position of the first node equal to %d via linear search and "
        "recursively count how many nodes equal %d, then return ((pos+1)*100 + count) reduced modulo "
        "100003." %
        (fn, n, mod, mul, add, mod, target, target)
    )
    return _pack(idx, fn, code, reasoning, instruction, ref)


# --------------------------------------------------------------------------- #
# Axis A multi-test adoption (single-arg; reuses module helpers as oracle SSOT). #
# --------------------------------------------------------------------------- #
def _oracle_arr_search(seed, complexity, idx):
    """Tier-specific oracle reusing the family's own _params / _elem helpers
    as SSOT (same pattern as family_median3 at f509e39 — no internal-helper
    duplication; drift is structurally impossible because both oracles use
    the same module-level functions)."""
    complexity = max(0, min(int(complexity), 3))
    n, mul, add, mod, target = _params(idx)
    a = [_elem(seed, i, mul, add, mod) for i in range(n)]
    if complexity == 0:
        for i, v in enumerate(a):
            if v == target:
                return i
        return -1
    if complexity == 1:
        shift = 1 + (idx % 5)
        key = (target + shift) % mod
        b = [(x + shift) % mod for x in a]
        for i, v in enumerate(b):
            if v == key:
                return i
        return -1
    if complexity == 2:
        mid = n // 2
        derived = a[mid]
        first = -1
        for i, v in enumerate(a):
            if v == derived:
                first = i
                break
        less = sum(1 for v in a if v < derived)
        return ((first + 1) * 100 + less) % 100003
    # complexity == 3 — push-front; pos uses static target, cnt counts target
    lst = list(reversed(a))
    pos = -1
    for i, v in enumerate(lst):
        if v == target:
            pos = i
            break
    cnt = sum(1 for v in lst if v == target)
    return ((pos + 1) * 100 + cnt) % 100003


def gen_arr_search_tests(idx, complexity=0):
    """Spec-derived testpoints for family_arr_search's int f_idx(int seed)."""
    from sample_test_entry import TestEntry
    oracle = lambda seed: _oracle_arr_search(seed, complexity, idx)
    seed_specs = _discriminating_seed_specs(idx, oracle)
    return [
        TestEntry(
            input=seed,
            expected=oracle(seed),
            discriminates_because=why,
        )
        for seed, why in seed_specs
    ]


family_arr_search.gen_tests = gen_arr_search_tests


def gen_arr_search_negatives(idx, complexity=0, telemetry=None, require_admit_c_quad=False):
    """Spec-derived NEGATIVE TestEntries for family_arr_search via shared mutation library.

    Phase 4 fan-out: index-search shape (returns index OR -1 sentinel) — adds
    branchy/conditional flow to the diverse set (vs additive-fold clamp + affine).
    Per lead's T18:00Z cadence: "fan a SMALL DIVERSE set first (~3-4 families
    of DIFFERENT shapes) to prove the shared mutator GENERALIZES."

    family_arr_search's applicable modes:
      - off_by_one          — index +1 shifts to wrong position (or to sentinel
                              boundary). Per-tier behavior captured by check-(2).
      - wrong_arithmetic_op — narrow applicability (search uses comparisons, not
                              arithmetic ops in entry); LOUD-skip expected on most
                              tiers per check-(2). Including for telemetry signal.
    """
    from mutation_library import FamilyContext, gen_via_mutation_lib

    oracle = lambda seed: _oracle_arr_search(seed, complexity, idx)
    sample_inputs = tuple(
        seed for seed, _why in _discriminating_seed_specs(idx, oracle)
    )
    positive_quad = family_arr_search(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=oracle,
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one", "wrong_arithmetic_op"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_arr_search.gen_negatives = gen_arr_search_negatives
