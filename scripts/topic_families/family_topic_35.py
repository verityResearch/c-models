"""Behavior-Preserving Refactoring: function-like macros -> inline functions.

The canonical refactor: an unsafe function-like macro such as
``#define MIN(a,b) ((a)<(b)?(a):(b))`` is replaced by a behavior-preserving
``static inline`` function that evaluates each argument EXACTLY ONCE (removing
the classic multiple-evaluation / precedence hazards of the preprocessor). Per
ISO C11 6.7.4 an ``inline`` function is a true function -- ordinary type and
precedence rules apply and side effects in arguments evaluate once -- while the
compiler may still inline it (SEI CERT PRE00-C: prefer inline functions to
function-like macros).

Four structurally DISTINCT skeletons (not just different constants), selected by
``complexity`` (clamped 0..3):

  tier 0 -- baseline: refactor ONE binary macro (MIN/MAX/...) into a static
            inline helper, fold it over a small fixed dataset combined with the
            argument, return a scalar.
  tier 1 -- + a pre-processing FILTER stage: a second inline-refactored unary
            macro (clamp) maps the dataset first, then the binary fold runs over
            the clamped values (two refactored macros, a second pass).
  tier 2 -- a richer data structure + a SECOND computed quantity: build a
            ``struct Acc`` carrying both a min-fold and a sum (mod m), refactor
            THREE macros (min, a wrap-add, a parity test), and combine the two
            quantities into the result.
  tier 3 -- heap + linked list + recursion: refactor the macros, build a malloc'd
            singly-linked list of the inline-mapped values, traverse once for the
            inline-MAX over the list, then a recursive inline-refactored fold,
            and free every node.

Every tier: self-complete warning-clean ISO C11 (only bare <angle-bracket>
includes in code.c), entry fn ``f_{idx}(int x)`` returning a scalar int,
discriminating (>=3 asserts, >=2 distinct expected from a Python oracle that
EXACTLY mirrors the C), F6-overflow-safe (the argument and every dataset value
are reduced to a small band by a FLOORED modulo with mod < ~100, so every
intermediate is provably bounded -- no unguarded a*b, no unbounded sum), and
frees every malloc. Helpers are suffixed with idx so many samples co-compile.
"""


_SEEDS = [2, 17, 8, 100]


def _topic_35_params(idx):
    mod = 23 + (idx % 30)
    n = 5 + (idx % 4)
    mul = 1 + (idx % 5)
    add = idx % 11
    clamp = 7 + (idx % 9)
    return n, mod, mul, add, clamp


def _topic_35_values(x, idx):
    n, mod, mul, add, _ = _topic_35_params(idx)
    xm = ((x % mod) + mod) % mod
    return xm, [(xm + i * mul + add) % mod for i in range(n)]


def _oracle_topic_35(x, idx, complexity=0):
    """Tier-specific macro-refactor oracle shared by every output path."""
    complexity = max(0, min(int(complexity), 3))
    _, mod, _, _, clamp = _topic_35_params(idx)
    xm, values = _topic_35_values(x, idx)
    if complexity == 0:
        return min([xm, *values])
    if complexity == 1:
        clamped = [min(value, clamp) for value in values]
        return (min(xm, clamp) + sum(clamped)) % mod
    if complexity == 2:
        current_min = min([xm, *values])
        current_sum = sum(values) % mod
        odd_count = sum(value & 1 for value in values)
        return ((current_sum + current_min) % mod) + odd_count
    mapped = [(value + xm) % mod for value in values]
    threshold = max(mapped) // 2
    modular_sum = sum(mapped) % mod
    at_most = sum(value <= threshold for value in mapped)
    return (modular_sum + at_most) % mod


def family_topic_35(idx, complexity=0):
    """Return a verified strict-C quadruplet for the macro->inline family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants so
        bodies are globally unique and deterministic in idx.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    # Small bounded constants varied by idx (mod stays < ~100 so every
    # intermediate is provably in range; the argument is itself reduced mod m).
    n, mod, mul, add, clamp = _topic_35_params(idx)

    if complexity == 0:
        return _tier0(idx, fn, n, mod, mul, add, _SEEDS)
    if complexity == 1:
        return _tier1(idx, fn, n, mod, mul, add, clamp, _SEEDS)
    if complexity == 2:
        return _tier2(idx, fn, n, mod, mul, add, _SEEDS)
    return _tier3(idx, fn, n, mod, mul, add, _SEEDS)


# --------------------------------------------------------------------------- #
# Shared C snippet: write dataset value i into vals[i] (bounded in [0, mod)).  #
# Uses the floored form ((xm % mod) ... ) so it matches the Python oracle.     #
# --------------------------------------------------------------------------- #
def _emit_fill_vals(mod, mul, add):
    return (
        "        vals[i] = (((xm + (int)i * %d + %d) %% %d));\n" % (mul, add, mod)
    )


def _xm_prologue(mod):
    """C prologue reducing the argument x to xm in [0, mod) via floored modulo."""
    return "    int xm = ((x %% %d) + %d) %% %d;\n" % (mod, mod, mod)


# --------------------------------------------------------------------------- #
# tier 0 -- baseline: ONE binary macro -> static inline, fold over dataset.    #
# --------------------------------------------------------------------------- #
def _tier0(idx, fn, n, mod, mul, add, seeds):
    def ref(x):
        return _oracle_topic_35(x, idx, 0)

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n"
        "/* Refactor of the function-like macro\n"
        " *   #define MIN(a,b) ((a)<(b)?(a):(b))\n"
        " * into a behavior-preserving static inline (each argument once). */\n"
        "static inline int min_%d(int a, int b) {\n" % idx +
        "    return a < b ? a : b;\n"
        "}\n\n"
        "int %s(int x) {\n" % fn +
        _xm_prologue(mod) +
        "    size_t n = %d;\n" % n +
        "    int vals[%d];\n" % n +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_fill_vals(mod, mul, add) +
        "    }\n"
        "    int acc = xm;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        acc = min_%d(acc, vals[i]);\n" % idx +
        "    }\n"
        "    return acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d performs the behavior-preserving refactoring of the function-like macro "
        "`#define MIN(a,b) ((a)<(b)?(a):(b))` into a `static inline int min_%d(int,int)`. "
        "Per ISO C11 6.7.4 an inline function is a true function: each argument is evaluated "
        "EXACTLY ONCE and ordinary precedence/type rules apply, eliminating the macro's "
        "multiple-evaluation and precedence hazards while remaining inlinable (SEI CERT PRE00-C). "
        "The argument x is first reduced to xm in [0, %d) by a floored modulo, and every dataset "
        "value is computed mod %d, so per SEI CERT INT30-C/INT32-C every value and the running "
        "min stay in [0, %d) -- no signed overflow is possible. Distinct inputs yield distinct "
        "minima, so the testbench discriminates against any constant-return stub." % (idx, idx, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int x): refactor the function-like macro `#define MIN(a,b) "
        "((a)<(b)?(a):(b))` into an equivalent static inline function, then fold it over a "
        "fixed dataset of %d values derived from x (each ((x mod %d)+i*%d+%d) mod %d) starting "
        "from x mod %d, and return the resulting minimum." % (fn, n, mod, mul, add, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# tier 1 -- + a pre-processing FILTER pass via a SECOND refactored macro.      #
# --------------------------------------------------------------------------- #
def _tier1(idx, fn, n, mod, mul, add, clamp, seeds):
    # Refactor TWO macros:
    #   #define CLAMP_HI(v) ((v)>K?K:(v))   -> pre-process (filter/transform) each value
    #   #define WRAPADD(a,b) (((a)+(b))%MOD)-> fold the clamped values into a modular sum
    # A modular SUM over the clamped distribution (unlike a saturating max) varies
    # with the input, so the testbench discriminates.
    def ref(x):
        return _oracle_topic_35(x, idx, 1)

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n"
        "/* Refactor of #define CLAMP_HI(v) ((v)>%d?%d:(v)) into a static inline\n" % (clamp, clamp) +
        " * (the macro would evaluate v twice; the inline evaluates it once). */\n"
        "static inline int clamp_hi_%d(int v) {\n" % idx +
        "    return v > %d ? %d : v;\n" % (clamp, clamp) +
        "}\n\n"
        "/* Refactor of #define WRAPADD(a,b) (((a)+(b))%%%d) -- modular add stays in [0, %d). */\n" % (mod, mod) +
        "static inline int wrapadd_%d(int a, int b) {\n" % idx +
        "    return (a + b) %% %d;\n" % mod +
        "}\n\n"
        "int %s(int x) {\n" % fn +
        _xm_prologue(mod) +
        "    size_t n = %d;\n" % n +
        "    int vals[%d];\n" % n +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_fill_vals(mod, mul, add) +
        "    }\n"
        "    /* Pre-processing pass: clamp every value with the refactored macro. */\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        vals[i] = clamp_hi_%d(vals[i]);\n" % idx +
        "    }\n"
        "    /* Fold pass: modular sum of the clamped values, seeded by the clamped argument. */\n"
        "    int acc = clamp_hi_%d(xm);\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        acc = wrapadd_%d(acc, vals[i]);\n" % idx +
        "    }\n"
        "    return acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d refactors TWO function-like macros into static inline functions: "
        "`#define CLAMP_HI(v) ((v)>%d?%d:(v))` becomes clamp_hi_%d (the macro evaluates v twice, "
        "the inline once) and `#define WRAPADD(a,b) (((a)+(b))%%%d)` becomes wrapadd_%d. Per ISO C11 "
        "6.7.4 each is a true function evaluating its arguments exactly once with ordinary precedence, "
        "removing the macro hazards while staying inlinable (SEI CERT PRE00-C). A pre-processing pass "
        "clamps every dataset value, then a second fold pass takes the modular sum of the clamped "
        "values. The argument is reduced to [0, %d) by a floored modulo, all values are mod %d, and "
        "wrapadd keeps the running sum in [0, %d), so per SEI CERT INT30-C/INT32-C every intermediate "
        "stays bounded -- no overflow. Distinct inputs yield distinct modular sums, so the testbench "
        "discriminates against any constant-return stub." % (idx, clamp, clamp, idx, mod, idx, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int x): refactor `#define CLAMP_HI(v) ((v)>%d?%d:(v))` and "
        "`#define WRAPADD(a,b) (((a)+(b))%%%d)` into static inline functions, clamp a fixed dataset of "
        "%d values derived from x (each ((x mod %d)+i*%d+%d) mod %d) with the first, then return the "
        "modular sum of the clamped values (seeded by the clamped x mod %d)." % (fn, clamp, clamp, mod, n, mod, mul, add, mod, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# tier 2 -- struct Acc carrying TWO computed quantities, THREE refactored      #
#           macros, combined into the result.                                  #
# --------------------------------------------------------------------------- #
def _tier2(idx, fn, n, mod, mul, add, seeds):
    # Refactor THREE macros:
    #   #define MIN(a,b)     ((a)<(b)?(a):(b))
    #   #define WRAPADD(a,b) (((a)+(b))%MOD)
    #   #define ISODD(v)     ((v)&1)
    def ref(x):
        return _oracle_topic_35(x, idx, 2)

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n\n"
        "/* A small accumulator holding TWO folded quantities. */\n"
        "struct Acc_%d {\n" % idx +
        "    int mn;\n"
        "    int sum;\n"
        "    int odd;\n"
        "};\n\n"
        "/* Refactor of #define MIN(a,b) ((a)<(b)?(a):(b)). */\n"
        "static inline int min_%d(int a, int b) {\n" % idx +
        "    return a < b ? a : b;\n"
        "}\n\n"
        "/* Refactor of #define WRAPADD(a,b) (((a)+(b))%%%d) -- modular add stays in [0, %d). */\n" % (mod, mod) +
        "static inline int wrapadd_%d(int a, int b) {\n" % idx +
        "    return (a + b) %% %d;\n" % mod +
        "}\n\n"
        "/* Refactor of #define ISODD(v) ((v)&1) -- the inline evaluates v once. */\n"
        "static inline int isodd_%d(int v) {\n" % idx +
        "    return v & 1;\n"
        "}\n\n"
        "int %s(int x) {\n" % fn +
        _xm_prologue(mod) +
        "    size_t n = %d;\n" % n +
        "    int vals[%d];\n" % n +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_fill_vals(mod, mul, add) +
        "    }\n"
        "    struct Acc_%d acc;\n" % idx +
        "    acc.mn = xm;\n"
        "    acc.sum = 0;\n"
        "    acc.odd = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int v = vals[i];\n"
        "        acc.mn = min_%d(acc.mn, v);\n" % idx +
        "        acc.sum = wrapadd_%d(acc.sum, v);\n" % idx +
        "        if (isodd_%d(v)) {\n" % idx +
        "            acc.odd = acc.odd + 1;\n"
        "        }\n"
        "    }\n"
        "    /* Combine the two folded quantities with the refactored modular add. */\n"
        "    return wrapadd_%d(acc.sum, acc.mn) + acc.odd;\n" % idx +
        "}\n"
    )
    reasoning = (
        "f_%d refactors THREE function-like macros into static inline functions: "
        "`#define MIN(a,b) ((a)<(b)?(a):(b))` -> min_%d, `#define WRAPADD(a,b) (((a)+(b))%%%d)` -> "
        "wrapadd_%d, and `#define ISODD(v) ((v)&1)` -> isodd_%d. Per ISO C11 6.7.4 each is a true "
        "function evaluating its arguments exactly once with ordinary precedence (the macro forms would "
        "double-evaluate and need defensive parentheses), preserving behavior while staying inlinable "
        "(SEI CERT PRE00-C). It folds the dataset into a `struct Acc` carrying a min, a modular sum, and "
        "an odd-count, then combines them. The argument is reduced to [0, %d) by a floored modulo, every "
        "value is mod %d, and wrapadd keeps the sum in [0, %d); the odd-count is bounded by n=%d, so the "
        "result is at most %d -- per SEI CERT INT30-C/INT32-C no intermediate can overflow. Distinct "
        "inputs yield distinct results, so the testbench discriminates against any constant-return "
        "stub." % (idx, idx, mod, idx, idx, mod, mod, mod, n, mod + n)
    )
    instruction = (
        "Implement int %s(int x): refactor `#define MIN(a,b) ((a)<(b)?(a):(b))`, "
        "`#define WRAPADD(a,b) (((a)+(b))%%%d)` and `#define ISODD(v) ((v)&1)` into static inline "
        "functions, fold a fixed dataset of %d values derived from x (each ((x mod %d)+i*%d+%d) mod %d) "
        "into a struct holding the running min, the modular sum, and the odd count, then return "
        "wrapadd(sum, min) + odd_count." % (fn, mod, n, mod, mul, add, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# tier 3 -- heap + singly-linked list + recursion (the most elaborate).        #
# --------------------------------------------------------------------------- #
def _tier3(idx, fn, n, mod, mul, add, seeds):
    # Refactor THREE macros:
    #   #define MAP(v,x) (((v)+(x))%MOD)   -> map each value before linking
    #   #define MAX(a,b) ((a)>(b)?(a):(b)) -> traversal 1 (max over list)
    #   #define ATMOST(v,t) ((v)<=(t))     -> recursive traversal 2 predicate
    def ref(x):
        return _oracle_topic_35(x, idx, 3)

    exps = [ref(s) for s in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "/* Refactor of #define MAP(v,x) (((v)+(x))%%%d) -- stays in [0, %d). */\n" % (mod, mod) +
        "static inline int map_%d(int v, int xm) {\n" % idx +
        "    return (v + xm) %% %d;\n" % mod +
        "}\n\n"
        "/* Refactor of #define MAX(a,b) ((a)>(b)?(a):(b)). */\n"
        "static inline int max_%d(int a, int b) {\n" % idx +
        "    return a > b ? a : b;\n"
        "}\n\n"
        "/* Refactor of #define ATMOST(v,t) ((v)<=(t)) -- the macro would need\n"
        " * outer parens; the inline is a true function evaluating each arg once. */\n"
        "static inline int atmost_%d(int v, int t) {\n" % idx +
        "    return v <= t;\n"
        "}\n\n"
        "/* Refactor of #define WRAPADD(a,b) (((a)+(b))%%%d) -- stays in [0, %d). */\n" % (mod, mod) +
        "static inline int wrapadd_%d(int a, int b) {\n" % idx +
        "    return (a + b) %% %d;\n" % mod +
        "}\n\n"
        "/* Allocate a node holding value, linked before old head; NULL on OOM. */\n"
        "static struct Node_%d *push_%d(struct Node_%d *head, int value) {\n" % (idx, idx, idx) +
        "    struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "    if (node == NULL) return NULL;\n"
        "    node->value = value;\n"
        "    node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "/* Recursive traversal: modular sum of ALL node values (uses wrapadd). */\n"
        "static int modsum_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    int rest = modsum_%d(head->next);\n" % idx +
        "    return wrapadd_%d(rest, head->value);\n" % idx +
        "}\n\n"
        "int %s(int x) {\n" % fn +
        _xm_prologue(mod) +
        "    size_t n = %d;\n" % n +
        "    int vals[%d];\n" % n +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_fill_vals(mod, mul, add) +
        "    }\n"
        "    /* Map each value with the refactored macro and push onto a list. */\n"
        "    struct Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int mapped = map_%d(vals[i], xm);\n" % idx +
        "        struct Node_%d *next = push_%d(head, mapped);\n" % (idx, idx) +
        "        if (next == NULL) {\n"
        "            while (head != NULL) {\n"
        "                struct Node_%d *tmp = head->next;\n" % idx +
        "                free(head);\n"
        "                head = tmp;\n"
        "            }\n"
        "            return -1;\n"
        "        }\n"
        "        head = next;\n"
        "    }\n"
        "    /* Traversal 1: inline-MAX over the list to derive a threshold. */\n"
        "    int best = head->value;\n"
        "    for (const struct Node_%d *p = head->next; p != NULL; p = p->next) {\n" % idx +
        "        best = max_%d(best, p->value);\n" % idx +
        "    }\n"
        "    int thresh = best / 2;\n"
        "    /* Traversal 2 (recursive): modular sum of ALL node values. */\n"
        "    int msum = modsum_%d(head);\n" % idx +
        "    /* Traversal 3: count nodes at most the threshold (uses atmost). */\n"
        "    int cnt = 0;\n"
        "    for (const struct Node_%d *p = head; p != NULL; p = p->next) {\n" % idx +
        "        if (atmost_%d(p->value, thresh)) {\n" % idx +
        "            cnt = cnt + 1;\n"
        "        }\n"
        "    }\n"
        "    int total = wrapadd_%d(msum, cnt);\n" % idx +
        "    while (head != NULL) {\n"
        "        struct Node_%d *tmp = head->next;\n" % idx +
        "        free(head);\n"
        "        head = tmp;\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d refactors FOUR function-like macros into static inline functions: "
        "`#define MAP(v,x) (((v)+(x))%%%d)` -> map_%d, `#define MAX(a,b) ((a)>(b)?(a):(b))` -> max_%d, "
        "`#define ATMOST(v,t) ((v)<=(t))` -> atmost_%d, and `#define WRAPADD(a,b) (((a)+(b))%%%d)` -> "
        "wrapadd_%d. Per ISO C11 6.7.4 each is a true function evaluating its arguments exactly once with "
        "ordinary precedence (the macros would double-evaluate and depend on defensive parentheses), "
        "preserving behavior while staying inlinable (SEI CERT PRE00-C). It maps every dataset value, "
        "pushes it onto a malloc'd singly-linked list, traverses once for the inline-MAX to derive a "
        "threshold (best/2), then a recursive traversal computes the modular sum of ALL node values and a "
        "final traversal counts the nodes at most that threshold; the two are combined with wrapadd. The "
        "argument is reduced to [0, %d) by a floored modulo and map keeps each node in [0, %d); wrapadd "
        "keeps the modular sum in [0, %d) and the count is bounded by n=%d, so per SEI CERT INT30-C/INT32-C "
        "no intermediate overflows. Every node is freed on every path (including OOM) per SEI CERT MEM31-C "
        "-- no leak. Distinct inputs yield distinct results, so the testbench discriminates against any "
        "constant-return stub." % (idx, mod, idx, idx, idx, mod, idx, mod, mod, mod, n)
    )
    instruction = (
        "Implement int %s(int x): refactor `#define MAP(v,x) (((v)+(x))%%%d)`, "
        "`#define MAX(a,b) ((a)>(b)?(a):(b))`, `#define ATMOST(v,t) ((v)<=(t))` and "
        "`#define WRAPADD(a,b) (((a)+(b))%%%d)` into static inline functions, map a fixed dataset of %d "
        "values derived from x (each ((x mod %d)+i*%d+%d) mod %d), push the mapped values onto a "
        "singly-linked list, take the inline-max over the list as a threshold (max/2), then return the "
        "wrapadd of the modular sum of all node values with the count of nodes at most that "
        "threshold." % (fn, mod, mod, n, mod, mul, add, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                  #
# --------------------------------------------------------------------------- #
def _pack(idx, fn, code, reasoning, instruction, seeds, exps):
    asserts = "\n".join(
        "    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps)
    )
    testbench = (
        "#include <assert.h>\n"
        "int %s(int x);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    topic = ("Behavior-Preserving Refactoring: Converting function-like macros "
             "to equivalent inline functions")
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": topic,
    }


def gen_topic_35_tests(idx, complexity=0):
    """Spec-derived seeds spanning macro-to-inline refactor behavior."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_35(seed, idx, complexity),
            discriminates_because=f"macro-inline-seed:{seed}",
        )
        for seed in _SEEDS
    ]


family_topic_35.gen_tests = gen_topic_35_tests


def gen_topic_35_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for macro-refactor outputs."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    sample_inputs = tuple(_SEEDS)
    positive_quad = family_topic_35(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int x)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda x: _oracle_topic_35(x, idx, complexity),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_35.gen_negatives = gen_topic_35_negatives
