"""Family family_affine -- "affine integer scaling and offset", COMPLEXITY-TIERED.

Four structurally DISTINCT code skeletons (not just different constants), selected
by ``complexity`` (0..3, clamped internally). Every tier stays on-topic: it applies
affine maps y = k*x + c to bounded integers and folds the results into a scalar.

  tier 0 -- array affine map + bounded reduction: build a small int buffer of
            seeded inputs reduced into [0, mod), apply a single affine map
            (k0*x + c0) % mod to each element, and return the sum of the mapped
            values (capped because every term is < mod and the count is fixed).

  tier 1 -- tier 0 + a SECOND inline affine stage and threshold filter: in the
            reduction traversal, map each element through k0 then k1, keep only
            elements above a threshold, and return the sum of the kept,
            twice-mapped values.

  tier 2 -- a struct {pre, post} record array carrying a SECOND computed quantity:
            store both the pre-image and the affine image per element, then fold
            two distinct accumulators (sum of images at even indices, sum of
            pre-images at odd indices) into one returned scalar. (richer data
            structure + a second computed quantity.)

  tier 3 -- heap-allocated singly-linked list + two passes + recursion: build a
            list of malloc'd nodes each holding an affine image, traverse once to
            derive the integer mean of the images, then recursively sum only the
            images at or below that mean. (pointer-linked structure, recursive
            accumulator, explicit free walk.)

Every tier is self-complete warning-clean ISO C11 (bare-angle-bracket includes,
support functions only where its data structure needs them), entry fn
f_{idx}(int seed) returning a scalar int, discriminating
(>=3 asserts, >=2 distinct expected values from a Python oracle that EXACTLY
mirrors the C, including FLOORED modulo so negative seeds agree bit-for-bit),
F6-overflow-safe (every value bounded in [0, mod) with mod < ~70, fixed small
counts, affine factors are compile-time constants, no unbounded accumulation),
and frees every malloc on every path.
"""

from math import gcd


def family_affine(idx, complexity=0):
    """Return a verified strict-C quadruplet for the affine-scaling family.

    Args:
      idx: sample index; parameterizes the entry-fn name and all constants so
        each (idx, tier) body is globally unique.
      complexity: 0..3 (clamped); selects one of four distinct skeletons.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    # Affine + bounding constants, deterministic in idx. mod < ~70 keeps every
    # intermediate tiny; small fixed n caps every accumulation.
    n = 5 + (idx % 4)            # 5..8 elements
    mod = 40 + (idx % 30)        # 40..69
    k0 = 1 + (idx % 7)           # 1..7  (first affine multiplier)
    while gcd(k0, mod) != 1:
        k0 = 1 + (k0 % 7)        # preserve 1..7; 1 guarantees termination
    c0 = idx % 11               # 0..10 (first affine offset)
    k1 = 1 + (idx % 5)           # 1..5  (second affine multiplier)
    c1 = idx % 9                # 0..8  (second affine offset)
    seeds = [3, 17, 42, 8]

    def floor_mod(x, m):
        return ((x % m) + m) % m

    def seed_input(seed, i):
        # Bound the per-element pre-image into [0, mod) with floored modulo so the
        # Python oracle matches C's truncated `%` for ANY seed sign.
        return floor_mod(seed + i, mod)

    def affine0(x):
        # First affine map, result bounded in [0, mod).
        return floor_mod(k0 * x + c0, mod)

    def affine1(y):
        # Second affine map, result bounded in [0, mod).
        return floor_mod(k1 * y + c1, mod)

    params = dict(idx=idx, fn=fn, n=n, mod=mod, k0=k0, c0=c0, k1=k1, c1=c1,
                  seeds=seeds, floor_mod=floor_mod, seed_input=seed_input,
                  affine0=affine0, affine1=affine1)

    if complexity == 0:
        return _level0(**params)
    if complexity == 1:
        return _level1(**params)
    if complexity == 2:
        return _level2(**params)
    return _level3(**params)


def _pick_discriminating_seeds(ref, preferred, modulus):
    """Select deterministic seeds covering two outputs over full seed domain."""
    expected = [ref(seed) for seed in preferred]
    if len(set(expected)) >= 2:
        return preferred, expected

    base = preferred[0]
    base_expected = expected[0]
    alternate = next(
        (seed for seed in range(modulus) if ref(seed) != base_expected),
        None,
    )
    if alternate is None:
        raise ValueError("affine parameters produce a constant function")

    seeds = [base, alternate]
    for seed in list(preferred[1:]) + list(range(modulus)):
        if seed not in seeds:
            seeds.append(seed)
        if len(seeds) == len(preferred):
            break
    return seeds, [ref(seed) for seed in seeds]


# --------------------------------------------------------------------------- #
# Shared C snippets: normalize the seed once, then form bounded pre-images.    #
# The staged unsigned shape is intentional: F6 can prove every intermediate   #
# without reverse-mapping a signed additive expression through remainder.      #
# --------------------------------------------------------------------------- #
def _emit_seed_base(mod):
    return (
        "    int seed_rem = seed %% %d;\n" % mod +
        "    if (seed_rem < 0) seed_rem += %d;\n" % mod +
        "    unsigned int seed_base = (unsigned int)seed_rem;\n"
    )


def _emit_indexed_raw(mod):
    return (
        "        unsigned int raw = seed_base;\n"
        "        raw += (unsigned int)i;\n"
        "        if (raw >= %dU) raw -= %dU;\n" % (mod, mod)
    )


def _emit_seed_inputs(mod):
    return (
        _emit_seed_base(mod) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_indexed_raw(mod) +
        "        vals[i] = (int)raw;\n"
        "    }\n"
    )


def _emit_affine_steps(source, name, k, c, mod):
    """Emit an F6-provable unsigned affine map into ``name``.

    ``source`` is already in ``[0, mod)``. The configured factors keep the
    staged product and sum tiny; subtractive reduction avoids an additive
    remainder numerator whose provenance F6 cannot authenticate through a
    stored aggregate or helper boundary.
    """
    return (
        "        unsigned int %s = (unsigned int)(%s);\n" % (name, source) +
        "        %s *= %dU;\n" % (name, k) +
        "        %s += %dU;\n" % (name, c) +
        "        while (%s >= %dU) %s -= %dU;\n" %
        (name, mod, name, mod)
    )


# --------------------------------------------------------------------------- #
# Level 0 -- pre-image fill + inline affine reduction traversal.               #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mod, k0, c0, k1, c1, seeds, floor_mod, seed_input,
            affine0, affine1):
    def ref(seed):
        total = 0
        for i in range(n):
            total += affine0(seed_input(seed, i))
        return total

    seeds, exps = _pick_discriminating_seeds(ref, seeds, mod)
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int *vals = malloc(n * sizeof *vals);\n"
        "    if (vals == NULL) return -1;\n"
        + _emit_seed_inputs(mod) +
        "    /* Apply the affine map (%d*x + %d) mod %d to each pre-image and sum. */\n" % (k0, c0, mod) +
        "    unsigned int total = 0U;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_affine_steps("vals[i]", "mapped", k0, c0, mod) +
        "        total += mapped;\n"
        "    }\n"
        "    free(vals);\n"
        "    return (int)total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds an array of %d seeded pre-images, each reduced into [0, %d) by a floored modulo "
        "so per SEI CERT INT30-C/INT32-C no value can be negative-out-of-range, applies the single "
        "affine map (%d*x + %d) mod %d (ISO C11 6.5.5/6.5.6 multiplicative and additive operators) "
        "whose output is also bounded in [0, %d), and returns the sum. Each of the %d terms is < %d "
        "and the count is fixed, so the sum is < %d and cannot overflow a signed int. The malloc'd "
        "buffer is freed before return per SEI CERT MEM31-C, and distinct seeds yield distinct sums "
        "so the testbench discriminates against any constant-return stub." %
        (idx, n, mod, k0, c0, mod, mod, n, mod, n * mod)
    )
    instruction = (
        "Implement int %s(int seed): build %d pre-images ((seed+i) mod %d), apply the affine map "
        "(%d*x + %d) mod %d to each, and return the sum of the mapped values." %
        (fn, n, mod, k0, c0, mod)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- two inline affine stages + filter in the reduction traversal.     #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mod, k0, c0, k1, c1, seeds, floor_mod, seed_input,
            affine0, affine1):
    thr = mod // 2

    def ref(seed):
        total = 0
        for i in range(n):
            y = affine1(affine0(seed_input(seed, i)))
            if y >= thr:
                total += y
        return total

    seeds, exps = _pick_discriminating_seeds(ref, seeds, mod)
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int *vals = malloc(n * sizeof *vals);\n"
        "    if (vals == NULL) return -1;\n"
        + _emit_seed_inputs(mod) +
        "    /* Compose two inline affine maps and filter in this reduction traversal. */\n"
        "    unsigned int total = 0U;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_affine_steps("vals[i]", "mapped", k0, c0, mod)
        + _emit_affine_steps("mapped", "mapped2", k1, c1, mod) +
        "        if (mapped2 >= %dU) total += mapped2;\n" % thr +
        "    }\n"
        "    free(vals);\n"
        "    return (int)total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds %d seeded pre-images bounded in [0, %d) by a floored modulo, then composes TWO "
        "affine maps -- stage 1 is (%d*x + %d) mod %d and stage 2 is (%d*y + %d) mod %d -- so every "
        "intermediate stays in [0, %d) and per SEI CERT INT30-C/INT32-C no signed overflow can occur "
        "(ISO C11 6.5.5/6.5.6 arithmetic). The same reduction traversal keeps twice-mapped values "
        ">= the "
        "threshold %d and sums them; each of at most %d terms is < %d so the sum is < %d and cannot "
        "overflow. The malloc'd buffer is freed before return per SEI CERT MEM31-C, and distinct seeds "
        "yield distinct sums so the testbench discriminates against any constant-return stub." %
        (idx, n, mod, k0, c0, mod, k1, c1, mod, mod, thr, n, mod, n * mod)
    )
    instruction = (
        "Implement int %s(int seed): build %d pre-images ((seed+i) mod %d), apply two affine maps "
        "(%d*x+%d) mod %d then (%d*y+%d) mod %d, keep only results >= %d, and return their sum." %
        (fn, n, mod, k0, c0, mod, k1, c1, mod, thr)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- struct {pre, post} record array + a second computed quantity.     #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mod, k0, c0, k1, c1, seeds, floor_mod, seed_input,
            affine0, affine1):
    def ref(seed):
        recs = []
        for i in range(n):
            pre = seed_input(seed, i)
            post = affine0(pre)
            recs.append((pre, post))
        # Two distinct accumulators folded into one scalar:
        #   sum of affine images at EVEN indices + sum of pre-images at ODD indices.
        acc = 0
        for i in range(n):
            pre, post = recs[i]
            if i % 2 == 0:
                acc += post
            else:
                acc += pre
        return acc

    seeds, exps = _pick_discriminating_seeds(ref, seeds, mod)
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Affine_%d {\n" % idx +
        "    int pre;\n"
        "    int post;\n"
        "};\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Affine_%d *recs = malloc(n * sizeof *recs);\n" % idx +
        "    if (recs == NULL) return -1;\n"
        + _emit_seed_base(mod) +
        "    /* Build records carrying both the pre-image and its affine image. */\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_indexed_raw(mod) +
        "        recs[i].pre = (int)raw;\n"
        + _emit_affine_steps("raw", "mapped", k0, c0, mod) +
        "        recs[i].post = (int)mapped;\n"
        "    }\n"
        "    /* Fold two distinct quantities: images at even idx + pre-images at odd idx. */\n"
        "    unsigned int acc = 0U;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if ((i & 1U) == 0U) acc += (unsigned int)recs[i].post;\n"
        "        else acc += (unsigned int)recs[i].pre;\n"
        "    }\n"
        "    free(recs);\n"
        "    return (int)acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds an array of `struct Affine` records, each carrying a seeded pre-image (bounded in "
        "[0, %d) by a floored modulo) AND its affine image (%d*x + %d) mod %d (also in [0, %d)), so per "
        "SEI CERT INT30-C/INT32-C no value can overflow (ISO C11 6.5.5/6.5.6 arithmetic). It then folds "
        "TWO distinct computed quantities into one scalar: the sum of affine images at even indices plus "
        "the sum of pre-images at odd indices. Every one of the %d terms is < %d so the result is < %d "
        "and cannot overflow. The malloc'd record array is freed before return per SEI CERT MEM31-C, and "
        "distinct seeds yield distinct folds so the testbench discriminates against any constant-return "
        "stub." % (idx, mod, k0, c0, mod, mod, n, mod, n * mod)
    )
    instruction = (
        "Implement int %s(int seed): build %d records each holding a pre-image ((seed+i) mod %d) and "
        "its affine image (%d*x + %d) mod %d, then return the sum of images at even indices plus "
        "pre-images at odd indices." % (fn, n, mod, k0, c0, mod)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- heap linked list + two passes + recursive accumulator.           #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mod, k0, c0, k1, c1, seeds, floor_mod, seed_input,
            affine0, affine1):
    def ref(seed):
        # Build list by pushing onto head (reverses order); each node holds the
        # affine image of the seeded pre-image.
        imgs = [affine0(seed_input(seed, i)) for i in range(n)]
        lst = []
        for v in imgs:
            lst.insert(0, v)  # push front
        # Pass 1: integer mean of the images.
        s = sum(lst)
        cnt = len(lst)
        thresh = s // cnt if cnt else 0
        # Pass 2 (recursive in C): sum images <= the mean threshold.
        total = 0
        for v in lst:
            if v <= thresh:
                total += v
        return total

    seeds, exps = _pick_discriminating_seeds(ref, seeds, mod)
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
        "/* Pass 1: integer mean of the affine images (0 for an empty list). */\n"
        "static int list_mean_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    unsigned int sum = 0U;\n"
        "    unsigned int count = 0U;\n"
        "    for (const struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        sum += cur->value;\n"
        "        ++count;\n"
        "    }\n"
        "    if (count == 0U) return 0;\n"
        "    return (int)(sum / count);\n"
        "}\n\n"
        "/* Pass 2 (recursive): sum images whose value is <= thresh. */\n"
        "static int sum_le_%d(const struct Node_%d *head, int thresh) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    int rest = sum_le_%d(head->next, thresh);\n" % idx +
        "    if (head->value <= thresh) {\n"
        "        return (int)((unsigned int)head->value + (unsigned int)rest);\n"
        "    }\n"
        "    return rest;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Node_%d *head = NULL;\n" % idx
        + _emit_seed_base(mod) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_indexed_raw(mod)
        + _emit_affine_steps("raw", "mapped", k0, c0, mod) +
        "        int img = (int)mapped;\n"
        "        struct Node_%d *next = push_%d(head, img);\n" % (idx, idx) +
        "        if (next == NULL) {\n"
        "            while (head != NULL) { struct Node_%d *tmp = head->next; free(head); head = tmp; }\n" % idx +
        "            return -1;\n"
        "        }\n"
        "        head = next;\n"
        "    }\n"
        "    int thresh = list_mean_%d(head);\n" % idx +
        "    int total = sum_le_%d(head, thresh);\n" % idx +
        "    while (head != NULL) {\n"
        "        struct Node_%d *tmp = head->next;\n" % idx +
        "        free(head);\n"
        "        head = tmp;\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a singly-linked list of malloc'd nodes, each holding the affine image (%d*x + %d) "
        "mod %d of a seeded pre-image bounded in [0, %d) by a floored modulo, so per SEI CERT "
        "INT30-C/INT32-C every value stays in [0, %d) and cannot overflow (ISO C11 6.5.5/6.5.6 "
        "arithmetic). It makes two passes: pass 1 totals the %d images (sum < %d, no overflow) to "
        "derive the integer mean threshold, and a recursive pass 2 sums every node whose image is at "
        "most that threshold. Every node is freed (including on the OOM path) before return per SEI "
        "CERT MEM31-C, and distinct seeds yield distinct lists, thresholds and sums so the testbench "
        "discriminates against any constant-return stub." %
        (idx, k0, c0, mod, mod, mod, n, n * mod)
    )
    instruction = (
        "Implement int %s(int seed): build a linked list of %d nodes each holding the affine image "
        "(%d*x + %d) mod %d of pre-image ((seed+i) mod %d), compute the integer mean of the images, "
        "then return the sum of all images that are at most that mean." %
        (fn, n, k0, c0, mod, mod)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                  #
# --------------------------------------------------------------------------- #
def _pack(fn, code, reasoning, instruction, seeds, exps):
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
        "topic": "affine integer scaling and offset",
    }


# --------------------------------------------------------------------------- #
# Axis A multi-test adoption (gen-PR iter-1; same shape as family_clamp        #
# at 7008fe5). Spec-derived testpoints + duplicated oracle; sp's binding       #
# parity-check (verify_testpoint_generators) gates drift at family-vet time.   #
# --------------------------------------------------------------------------- #
def _params_for_idx(idx):
    """Mirror of family_affine's parameter derivation in family_affine()."""
    n = 5 + (idx % 4)
    mod = 40 + (idx % 30)
    k0 = 1 + (idx % 7)
    while gcd(k0, mod) != 1:
        k0 = 1 + (k0 % 7)
    c0 = idx % 11
    k1 = 1 + (idx % 5)
    c1 = idx % 9
    return n, mod, k0, c0, k1, c1


def _floor_mod_py(x, m):
    return ((x % m) + m) % m


def _seed_input_py(seed, i, mod):
    return _floor_mod_py(seed + i, mod)


def _affine0_py(x, k0, c0, mod):
    return _floor_mod_py(k0 * x + c0, mod)


def _affine1_py(y, k1, c1, mod):
    return _floor_mod_py(k1 * y + c1, mod)


def _oracle_affine(seed, complexity, n, mod, k0, c0, k1, c1):
    """Tier-specific oracle. MUST stay in sync with the four _level* ref()
    closures above; the parametrized parity tests (test_family_affine_gen_tests
    in scripts/tests/) pin drift on every commit."""
    complexity = max(0, min(int(complexity), 3))
    if complexity == 0:
        return sum(_affine0_py(_seed_input_py(seed, i, mod), k0, c0, mod) for i in range(n))
    if complexity == 1:
        thr = mod // 2
        total = 0
        for i in range(n):
            y = _affine1_py(_affine0_py(_seed_input_py(seed, i, mod), k0, c0, mod),
                            k1, c1, mod)
            if y >= thr:
                total += y
        return total
    if complexity == 2:
        # Sum of post (affine images) at EVEN indices + sum of pre at ODD indices.
        acc = 0
        for i in range(n):
            pre = _seed_input_py(seed, i, mod)
            post = _affine0_py(pre, k0, c0, mod)
            acc += post if i % 2 == 0 else pre
        return acc
    # complexity == 3
    imgs = [_affine0_py(_seed_input_py(seed, i, mod), k0, c0, mod) for i in range(n)]
    # Push-front reverses order but sum / mean / threshold-filter are order-
    # invariant for non-negative inputs (our bounded case), so parity holds.
    cnt = len(imgs)
    thresh = sum(imgs) // cnt if cnt else 0
    return sum(v for v in imgs if v <= thresh)


def gen_affine_tests(idx, complexity=0):
    """Spec-derived testpoints for family_affine's int f_idx(int seed) entry.

    Per rule-9 Option (b): testpoints derived from the bounded input domain
    (seed mapped into [0, mod) via floored modulo). Spec-derived picks
    exercise modular boundaries + the interior + a negative-seed probe (the
    floored-modulo invariant is family_affine's stated parity guarantee)."""
    from sample_test_entry import TestEntry
    n, mod, k0, c0, k1, c1 = _params_for_idx(idx)

    seed_specs = [
        (0,        "boundary:seed=0_min_modular"),
        (mod - 1,  "boundary:seed=mod-1_pre_wraparound"),
        (mod,      "boundary:seed=mod_wraparound_modular_equiv"),
        (mod // 2, "interior:seed=mod/2_midpoint"),
        (-1,       "boundary:seed=-1_negative_floored_modulo_probe"),
    ]
    return [
        TestEntry(
            input=seed,
            expected=_oracle_affine(seed, complexity, n, mod, k0, c0, k1, c1),
            discriminates_because=why,
        )
        for seed, why in seed_specs
    ]


family_affine.gen_tests = gen_affine_tests


def gen_affine_negatives(idx, complexity=0, telemetry=None, require_admit_c_quad=False):
    """Spec-derived NEGATIVE TestEntries for family_affine via shared mutation library.

    Per c-models lead's Q4 redirect (2026-06-28T15:30Z) + entry-function-scope
    concession (T17:30Z): family role is DECLARE applicable failure modes +
    provide family-specific context; mutation logic lives in the shared SSOT.

    family_affine's applicable modes (iter-2 POC scope):
      - off_by_one          — sum-of-affine outputs +1 catches accumulator drift
      - wrong_arithmetic_op — first-op swap inside entry; meaningful for
                              additive-fold complexity levels. May LOUD-skip
                              on tiers where the first entry-body op isn't
                              operationally meaningful (check-(2) backstops).
    """
    from mutation_library import FamilyContext, gen_via_mutation_lib

    n, mod, k0, c0, k1, c1 = _params_for_idx(idx)
    sample_inputs = (0, mod - 1, mod, mod // 2, -1)
    positive_quad = family_affine(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_affine(seed, complexity, n, mod, k0, c0, k1, c1),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one", "wrong_arithmetic_op"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_affine.gen_negatives = gen_affine_negatives
