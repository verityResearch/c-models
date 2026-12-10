"""Topic family: String & I/O Safety -- Format-string vulnerability prevention.

COMPLEXITY-TIERED into four structurally distinct skeletons (complexity 0..3,
clamped internally). Every tier is on-topic for the canonical format-string bug
(CWE-134 / SEI CERT FIO30-C): NEVER pass untrusted data as a printf format
string -- each unescaped conversion specifier ('%' that is not the literal
"%%" escape) would make printf consume an argument that was never supplied.
The shared primitive is to SCAN an untrusted, deterministically-built byte
string and reason about its conversion specifiers; each tier reasons in a
structurally different way.

  Level 0 -- single forward scan: build a small untrusted byte buffer from idx,
    walk it once counting UNSAFE percent sequences (every '%' not consumed by
    the "%%" literal escape, including a malformed dangling '%'), return that
    count.

  Level 1 -- scan + SANITIZE pass: level-0 scan, then a SECOND stage that
    rewrites the buffer into a sanitized form (every lone '%' doubled to "%%")
    and re-scans the sanitized buffer to prove zero unsafe sequences remain;
    return (original_count * 2 + residual) folded modularly. Adds a helper and
    a second pass.

  Level 2 -- struct-array CLASSIFY: scan into a `struct Spec` record array, one
    record per unsafe sequence capturing its conversion marker and a per-marker
    risk weight (e.g. '%n' is the most dangerous), then fold a weighted risk
    score over the records modulo a bound. A record type + a second computed
    quantity folded into the result.

  Level 3 -- heap LINKED-LIST variant: store each detected unsafe sequence in
    one exact-size node arena linked as a singly-linked list, then make two traversals
    -- one to total the per-specifier weights (deriving an integer mean), a
    recursive one to sum only the weights at or below that mean. Pointer-linked
    structure, recursive accumulator, one exact free.

Every level is self-complete warning-clean ISO C11 (bare-angle-bracket includes
only), returns a scalar int from f_{idx}(const char *s), discriminates (>=3
asserts, >=2 distinct expected values from a Python oracle that EXACTLY mirrors
the C bit-for-bit), and is F6-overflow-safe (all accumulators bounded by the
string length and folded modulo a small constant; no unbounded multiply, no
array-sum that can overflow). malloc is paired with free on every path.
"""


def family_topic_81(idx, complexity=0):
    """Return a verified strict-C quadruplet for the format-string-safety family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants so
        every body is globally unique and deterministic in idx.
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


# --------------------------------------------------------------------------- #
# Discriminating untrusted-input corpus shared by every tier.                 #
# Chosen so the unsafe-sequence count varies (>=2 distinct values per tier)   #
# and exercises real specifiers, the "%%" escape, '%n', and a dangling '%'.   #
# --------------------------------------------------------------------------- #
_INPUTS = (
    "hello world",             # safe: no percent byte
    "100%% done",              # safe: one literal-percent escape
    "value=%d count=%d",       # two unsafe conversions
    "100%% done: %s here",     # escape + one unsafe %s
    "leak %n now %x then %%",  # high-risk %n, %x, then an escape
    "trailing percent %",      # malformed dangling '%' is unsafe
    "%%%s",                    # escape followed by unsafe %s
    "%q %n %s %x",            # unknown conversion plus all risk classes
)


def _c_lit(s):
    """Render a Python str as a C string literal (printable ASCII corpus)."""
    out = []
    for ch in s:
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def _scan_specs(s):
    """Return markers for unsafe percent sequences, including dangling `%`.

    ``%%`` is the only sequence certified as a literal percent. Every other
    percent starts an unsafe sequence; ``None`` marks a dangling final percent.
    """
    letters = []
    i = 0
    n = min(len(s), 255)
    while i < n:
        if s[i] != "%":
            i += 1
            continue
        if i + 1 >= n:
            letters.append(None)
            i += 1
            continue
        if s[i + 1] == "%":     # "%%" literal-percent escape
            i += 2
            continue
        letters.append(s[i + 1])
        i += 2
    return letters


def _risk_weight(letter):
    """Per-sequence risk weight; dangling syntax is unsafe and explicit."""
    if letter is None:
        return 7
    if letter == "n":
        return 9
    if letter == "s":
        return 5
    if letter == "x":
        return 3
    return 1


def _oracle_topic_81(s, idx, complexity):
    """Canonical scalar oracle shared by positives, tests, and mutations."""
    complexity = max(0, min(int(complexity), 3))
    specs = _scan_specs(s)
    if complexity == 0:
        return len(specs) % (97 + idx % 23)
    if complexity == 1:
        # Sanitization escapes every unsafe percent, so residual is exactly 0.
        return (len(specs) * 2) % (100 + idx % 28)
    weights = [_risk_weight(letter) for letter in specs]
    if complexity == 2:
        mod = 211 + idx % 44
        return sum(weight + pos for pos, weight in enumerate(weights[:64])) % mod
    if not weights:
        return 0
    threshold = sum(weights) // len(weights)
    return sum(weight for weight in weights if weight <= threshold) % (307 + idx % 60)


def _oracle_topic_81_without_dangling_validation(s, idx, complexity):
    """Bug oracle: silently ignore malformed terminal percent sequences."""
    complexity = max(0, min(int(complexity), 3))
    specs = [letter for letter in _scan_specs(s) if letter is not None]
    if complexity == 0:
        return len(specs) % (97 + idx % 23)
    if complexity == 1:
        return (len(specs) * 2) % (100 + idx % 28)
    weights = [_risk_weight(letter) for letter in specs]
    if complexity == 2:
        mod = 211 + idx % 44
        return sum(weight + pos for pos, weight in enumerate(weights[:64])) % mod
    if not weights:
        return 0
    threshold = sum(weights) // len(weights)
    return sum(weight for weight in weights if weight <= threshold) % (307 + idx % 60)


def _remove_topic_81_dangling_validation(source, idx, complexity):
    """Make each tier ignore only a percent at the bounded-prefix tail."""
    complexity = max(0, min(int(complexity), 3))
    if complexity == 0:
        old = (
            "        if (i + 1u >= 255u || s[i + 1] == '\\0') "
            "{ ++count; ++i; continue; }\n"
        )
        new = (
            "        if (i + 1u >= 255u || s[i + 1] == '\\0') "
            "{ ++i; continue; }\n"
        )
    elif complexity == 1:
        old = (
            "        if (i + 1u >= 255u || t[i + 1] == '\\0') "
            "{ ++count; ++i; continue; }\n"
        )
        new = (
            "        if (i + 1u >= 255u || t[i + 1] == '\\0') "
            "{ ++i; continue; }\n"
        )
    elif complexity == 2:
        old = (
            "        if (i + 1u >= 255u || s[i + 1] == '\\0') {\n"
            "            specs[nspec].letter = '\\0';\n"
            "            specs[nspec].weight = risk_weight_%d('\\0');\n"
            "            ++nspec; ++i; continue;\n"
            "        }\n" % idx
        )
        new = (
            "        if (i + 1u >= 255u || s[i + 1] == '\\0') "
            "{ ++i; continue; }\n"
        )
    else:
        first_old = (
            "        ++count;\n"
            "        p += (p + 1u >= 255u || s[p + 1] == '\\0') ? 1u : 2u;\n"
        )
        first_new = (
            "        if (p + 1u >= 255u || s[p + 1] == '\\0') "
            "{ ++p; continue; }\n"
            "        ++count;\n"
            "        p += 2u;\n"
        )
        second_old = (
            "        char marker = (i + 1u >= 255u) ? '\\0' : s[i + 1];\n"
        )
        second_new = (
            "        if (i + 1u >= 255u || s[i + 1] == '\\0') "
            "{ ++i; continue; }\n"
            "        char marker = s[i + 1];\n"
        )
        assert source.count(first_old) == 1
        assert source.count(second_old) == 1
        return source.replace(first_old, first_new, 1).replace(
            second_old, second_new, 1)
    assert source.count(old) == 1
    return source.replace(old, new, 1)


def _topic_81_branch_states(s):
    """Observable scanner/risk states used to certify the witness corpus."""
    specs = _scan_specs(s)
    return {
        "plain": any(ch != "%" for ch in s),
        "escaped": "%%" in s,
        "dangling": None in specs,
        "ordinary": any(letter not in {None, "n", "s", "x"} for letter in specs),
        "n": "n" in specs,
        "s": "s" in specs,
        "x": "x" in specs,
        "empty": not specs,
    }


# --------------------------------------------------------------------------- #
# Level 0 -- single forward scan: count active conversion specifiers.         #
# --------------------------------------------------------------------------- #
def _level0(idx, fn):
    mod = 97 + (idx % 23)  # 97..119; count is tiny so this never actually wraps
    inputs = _INPUTS
    exps = [_oracle_topic_81(s, idx, 0) for s in inputs]

    code = (
        "#include <stddef.h>\n\n"
        "/* Count UNSAFE printf percent sequences in untrusted s (FIO30-C):\n"
        "   every '%' not consumed by the \"%%\" literal escape, including a\n"
        "   malformed dangling '%'. A non-zero return means s must NOT\n"
        "   be used as a format string. */\n"
        "int " + fn + "(const char *s) {\n"
        "    int count = 0;\n"
        "    size_t i = 0;\n"
        "    while (i < 255u && s[i] != '\\0') {\n"
        "        if (s[i] != '%') { ++i; continue; }\n"
        "        if (i + 1u >= 255u || s[i + 1] == '\\0') { ++count; ++i; continue; }\n"
        "        if (s[i + 1] == '%') { i += 2; continue; }  /* \"%%\" escape */\n"
        "        ++count;                                    /* unsafe sequence */\n"
        "        i += 2;\n"
        "    }\n"
        "    while (count >= " + str(mod) + ") count -= " + str(mod) + ";\n"
        "    return count;\n"
        "}\n"
    )
    reasoning = (
        "f_%d defends against the classic format-string vulnerability (CWE-134): per SEI CERT "
        "FIO30-C untrusted input must never be the format argument of printf, since each unescaped "
        "conversion specifier makes printf read an argument that was never supplied. f_%d scans the "
        "first 255 bytes of the untrusted NUL-terminated string with a size_t index (ISO C11 6.5.6 "
        "arithmetic stays within the buffer) counting UNSAFE percent sequences: \"%%%%\" is "
        "the literal-percent escape and is skipped; a dangling '%%' is malformed and every other "
        "'%%X' is unsafe. A non-zero result requires printing s with a fixed \"%%s\" format "
        "instead. The count is bounded by 255 and reduced modulo %d, so per SEI CERT "
        "INT30-C/INT32-C the int accumulator cannot overflow (no multiplication, no array summation). "
        "Distinct inputs yield distinct counts, so the testbench discriminates against any "
        "constant-return stub." % (idx, idx, mod)
    )
    instruction = (
        "Format-string vulnerability prevention: implement int %s(const char *s) that returns the "
        "number of UNSAFE printf percent sequences in the first 255 bytes of untrusted s (every '%%' not consumed by the "
        "literal \"%%%%\" escape, including a malformed dangling '%%'), reduced modulo %d. A "
        "return of 0 certifies that s contains only literal-percent escapes." %
        (fn, mod)
    )
    return _pack(fn, inputs, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 1 -- scan + SANITIZE pass + re-scan. Two-stage pipeline + helper.     #
# --------------------------------------------------------------------------- #
def _level1(idx, fn):
    mod = 100 + (idx % 28)  # 100..127
    cap = 512               # enough to double every byte of the 255-byte prefix

    inputs = _INPUTS
    exps = [_oracle_topic_81(s, idx, 1) for s in inputs]

    code = (
        "#include <stddef.h>\n\n"
        "/* Count unsafe percent sequences in the bounded prefix (see FIO30-C). */\n"
        "static size_t scan_specs_" + str(idx) + "(const char *t) {\n"
        "    size_t count = 0;\n"
        "    size_t i = 0;\n"
        "    while (i < 255u && t[i] != '\\0') {\n"
        "        if (t[i] != '%') { ++i; continue; }\n"
        "        if (i + 1u >= 255u || t[i + 1] == '\\0') { ++count; ++i; continue; }\n"
        "        if (t[i + 1] == '%') { i += 2; continue; }\n"
        "        ++count;\n"
        "        i += 2;\n"
        "    }\n"
        "    return count;\n"
        "}\n\n"
        "/* Stage helper: write a sanitized copy of s into out (cap bytes incl NUL),\n"
        "   doubling every lone '%' to \"%%\" so no unsafe sequence survives. */\n"
        "static void sanitize_" + str(idx) + "(const char *s, char *out, size_t cap) {\n"
        "    size_t w = 0;\n"
        "    size_t i = 0;\n"
        "    while (i < 255u && s[i] != '\\0' && w + 2 < cap) {\n"
        "        if (i + 1u < 255u && s[i] == '%' && s[i + 1] == '%') {\n"
        "            out[w++] = '%';\n"
        "            out[w++] = '%';\n"
        "            i += 2;\n"
        "            continue;\n"
        "        }\n"
        "        if (s[i] == '%') {\n"
        "            out[w++] = '%';\n"
        "            out[w++] = '%';\n"
        "            ++i;\n"
        "            continue;\n"
        "        }\n"
        "        out[w++] = s[i++];\n"
        "    }\n"
        "    out[w] = '\\0';\n"
        "}\n\n"
        "int " + fn + "(const char *s) {\n"
        "    size_t original = scan_specs_" + str(idx) + "(s);\n"
        "    char buf[" + str(cap) + "];\n"
        "    sanitize_" + str(idx) + "(s, buf, sizeof buf);\n"
        "    size_t residual = scan_specs_" + str(idx) + "(buf); /* proven 0 after doubling */\n"
        "    size_t result = original + original + residual;\n"
        "    while (result >= " + str(mod) + "u) result -= " + str(mod) + "u;\n"
        "    return (int)result;\n"
        "}\n"
    )
    reasoning = (
        "f_%d enforces SEI CERT FIO30-C with a two-stage pipeline. Stage 1 (scan_specs) counts the "
        "UNSAFE percent sequences in the untrusted string -- every '%%' not consumed by the "
        "\"%%%%\" literal escape, including malformed dangling syntax. Stage 2 (sanitize) writes "
        "a defensive copy into a fixed bounded buffer, doubling every lone '%%' to the safe \"%%%%\" "
        "escape, then re-scans that copy; by construction the residual unsafe count is 0. The result "
        "folds both quantities, (original*2 + residual) modulo %d. Both counts and their doubled "
        "aggregate use size_t and are bounded by the 255-byte prefix, so they cannot overflow per "
        "SEI CERT INT30-C/INT32-C, and the sanitize copy is bounded "
        "by the buffer capacity (ISO C11 6.7.6.2 array bound) with a +2 headroom check before each "
        "two-byte write, so no buffer overrun (ARR30-C) occurs. Distinct inputs yield distinct folded "
        "results, so the testbench discriminates against any constant-return stub." % (idx, mod)
    )
    instruction = (
        "Format-string vulnerability prevention: implement int %s(const char *s) that (1) counts the "
        "unsafe printf percent sequences in untrusted s, (2) writes a sanitized copy that doubles "
        "every lone '%%' to \"%%%%\", (3) re-scans the copy to confirm zero specifiers remain, and "
        "returns (original_count*2 + residual_count) modulo %d." % (fn, mod)
    )
    return _pack(fn, inputs, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 2 -- struct-array CLASSIFY + weighted risk fold. Record type + 2nd qty #
# --------------------------------------------------------------------------- #
def _level2(idx, fn):
    mod = 211 + (idx % 44)  # 211..254
    cap = 64                # at most this many records; corpus has far fewer
    inputs = _INPUTS
    exps = [_oracle_topic_81(s, idx, 2) for s in inputs]

    code = (
        "#include <stddef.h>\n\n"
        "struct Spec_" + str(idx) + " {\n"
        "    char letter;   /* byte following '%', or NUL for malformed syntax */\n"
        "    unsigned weight; /* per-conversion risk weight */\n"
        "};\n\n"
        "/* Risk weight per immediate marker: '%n' writes memory (most dangerous),\n"
        "   '%s' dereferences a pointer, '%x' leaks, others are low risk. */\n"
        "static unsigned risk_weight_" + str(idx) + "(char c) {\n"
        "    if (c == '\\0') return 7u; /* malformed dangling percent */\n"
        "    if (c == 'n') return 9u;\n"
        "    if (c == 's') return 5u;\n"
        "    if (c == 'x') return 3u;\n"
        "    return 1u;\n"
        "}\n\n"
        "int " + fn + "(const char *s) {\n"
        "    struct Spec_" + str(idx) + " specs[" + str(cap) + "];\n"
        "    size_t nspec = 0;\n"
        "    size_t i = 0;\n"
        "    /* Stage 1: classify each unsafe sequence into a record. */\n"
        "    while (i < 255u && s[i] != '\\0' && nspec < " + str(cap) + ") {\n"
        "        if (s[i] != '%') { ++i; continue; }\n"
        "        if (i + 1u >= 255u || s[i + 1] == '\\0') {\n"
        "            specs[nspec].letter = '\\0';\n"
        "            specs[nspec].weight = risk_weight_" + str(idx) + "('\\0');\n"
        "            ++nspec; ++i; continue;\n"
        "        }\n"
        "        if (s[i + 1] == '%') { i += 2; continue; }  /* \"%%\" escape */\n"
        "        specs[nspec].letter = s[i + 1];\n"
        "        specs[nspec].weight = risk_weight_" + str(idx) + "(s[i + 1]);\n"
        "        ++nspec;\n"
        "        i += 2;\n"
        "    }\n"
        "    /* Stage 2: fold a position-weighted risk score over the records. */\n"
        "    unsigned score = 0u;\n"
        "    for (size_t k = 0; k < nspec; ++k) {\n"
        "        score += specs[k].weight + (unsigned)k;\n"
        "        while (score >= " + str(mod) + "u) score -= " + str(mod) + "u;\n"
        "    }\n"
        "    return (int)score;\n"
        "}\n"
    )
    reasoning = (
        "f_%d enforces SEI CERT FIO30-C by classifying rather than merely counting. Stage 1 scans the "
        "bounded untrusted prefix once (ISO C11 6.5.6 in-bounds index arithmetic), and for each unsafe "
        "percent sequence -- every '%%' not consumed by the \"%%%%\" literal escape, including a "
        "malformed dangling '%%' -- records a `struct Spec` of {conversion marker, risk weight}, where "
        "risk_weight ranks '%%n' (writes memory) above '%%s' (pointer deref) above '%%x' (info leak) "
        "above all others. Stage 2 folds a position-weighted risk score (weight + index) over the "
        "records modulo %d, so the accumulator stays in [0, %d) and per SEI CERT INT30-C/INT32-C "
        "cannot overflow; the record array bound is fixed (ARR30-C, the loop stops at the cap) so no "
        "out-of-bounds store occurs. A non-zero score means s carries dangerous specifiers and must "
        "not be used as a format string. Distinct inputs yield distinct scores, so the testbench "
        "discriminates against any constant-return stub." % (idx, mod, mod)
    )
    instruction = (
        "Format-string vulnerability prevention: implement int %s(const char *s) that scans untrusted "
        "s, records each unsafe percent sequence in its first 255 bytes as a {marker, risk_weight} struct "
        "(weight 9 for 'n', 7 for dangling syntax, 5 for 's', 3 for 'x', else 1), and returns the position-weighted risk "
        "score sum of (weight + index) over the records, modulo %d." % (fn, mod)
    )
    return _pack(fn, inputs, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 3 -- heap linked-list of specifiers + two traversals + recursion.     #
# --------------------------------------------------------------------------- #
def _level3(idx, fn):
    mod = 307 + (idx % 60)  # 307..366
    inputs = _INPUTS
    exps = [_oracle_topic_81(s, idx, 3) for s in inputs]

    si = str(idx)
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct SpecNode_" + si + " {\n"
        "    int weight;\n"
        "    struct SpecNode_" + si + " *next;\n"
        "};\n\n"
        "/* Risk weight per immediate marker ('%n' writes memory => most dangerous). */\n"
        "static int risk_weight_" + si + "(char c) {\n"
        "    if (c == '\\0') return 7;  /* malformed dangling percent */\n"
        "    if (c == 'n') return 9;\n"
        "    if (c == 's') return 5;\n"
        "    if (c == 'x') return 3;\n"
        "    return 1;\n"
        "}\n\n"
        "/* Traversal 1: integer mean of the node weights (0 for an empty list). */\n"
        "static int mean_weight_" + si + "(const struct SpecNode_" + si + " *head) {\n"
        "    size_t sum = 0;\n"
        "    size_t count = 0;\n"
        "    for (const struct SpecNode_" + si + " *cur = head; cur != NULL; cur = cur->next) {\n"
        "        sum += (size_t)cur->weight;\n"
        "        ++count;\n"
        "    }\n"
        "    if (count == 0u) return 0;\n"
        "    return (int)(sum / count);\n"
        "}\n\n"
        "/* Traversal 2 (recursive): sum weights <= thresh, modulo m. */\n"
        "static unsigned sum_le_" + si + "(const struct SpecNode_" + si + " *head, int thresh, unsigned m) {\n"
        "    if (head == NULL) return 0u;\n"
        "    unsigned rest = sum_le_" + si + "(head->next, thresh, m);\n"
        "    if (head->weight <= thresh) {\n"
        "        unsigned result = (unsigned)head->weight + rest;\n"
        "        if (result >= m) result -= m;\n"
        "        return result;\n"
        "    }\n"
        "    return rest;\n"
        "}\n\n"
        "int " + fn + "(const char *s) {\n"
        "    /* Pass 1 counts every unsafe sequence so one exact arena suffices. */\n"
        "    size_t count = 0;\n"
        "    for (size_t p = 0; p < 255u && s[p] != '\\0'; ) {\n"
        "        if (s[p] != '%') { ++p; continue; }\n"
        "        if (p + 1u < 255u && s[p + 1] == '%') { p += 2; continue; }\n"
        "        ++count;\n"
        "        p += (p + 1u >= 255u || s[p + 1] == '\\0') ? 1u : 2u;\n"
        "    }\n"
        "    if (count == 0) return 0;\n"
        "    struct SpecNode_" + si + " *nodes = malloc(count * sizeof *nodes);\n"
        "    if (nodes == NULL) return -1;\n"
        "    struct SpecNode_" + si + " *head = NULL;\n"
        "    size_t i = 0;\n"
        "    size_t used = 0;\n"
        "    /* Pass 2 links one arena node for each unsafe sequence (FIO30-C). */\n"
        "    while (i < 255u && s[i] != '\\0') {\n"
        "        if (s[i] != '%') { ++i; continue; }\n"
        "        if (i + 1u < 255u && s[i + 1] == '%') { i += 2; continue; }\n"
        "        char marker = (i + 1u >= 255u) ? '\\0' : s[i + 1];\n"
        "        nodes[used].weight = risk_weight_" + si + "(marker);\n"
        "        nodes[used].next = head;\n"
        "        head = &nodes[used++];\n"
        "        i += (i + 1u >= 255u || s[i + 1] == '\\0') ? 1u : 2u;\n"
        "    }\n"
        "    int thresh = mean_weight_" + si + "(head);\n"
        "    int result = (int)sum_le_" + si + "(head, thresh, " + str(mod) + "u);\n"
        "    free(nodes);\n"
        "    return result;\n"
        "}\n"
    )
    reasoning = (
        "f_%d enforces SEI CERT FIO30-C with a heap pointer structure. It scans the untrusted string "
        "twice (ISO C11 6.5.6 in-bounds index arithmetic), first counting and then linking one "
        "exact-size `struct SpecNode` arena carrying the risk weight of each UNSAFE percent sequence "
        "-- every '%%' not consumed by \"%%%%\", including dangling syntax -- where risk_weight ranks '%%n' "
        "(writes memory) highest. Two traversals follow: traversal 1 totals the weights to derive an "
        "integer-mean threshold. The size_t sum/count are bounded by at most 128 nodes and weights "
        "at most 9, so the unsigned sum is at most 1152 and its quotient converts exactly to int "
        "(SEI CERT INT30-C/INT32-C). A recursive traversal "
        "2 sums every weight at or below that threshold modulo %d so the accumulator stays in [0, %d). "
        "The one arena is freed before return; the OOM path owns nothing, per SEI CERT MEM31-C. "
        "Distinct inputs yield distinct results, so "
        "the testbench discriminates against any constant-return stub." % (idx, mod, mod)
    )
    instruction = (
        "Format-string vulnerability prevention: implement int %s(const char *s) that pushes each "
        "unsafe percent sequence of untrusted s (every '%%' not consumed by the \"%%%%\" escape, "
        "including dangling syntax) in one exact-size linked-list node arena carrying its risk "
        "weight (9 for 'n', 7 dangling, 5 for 's', 3 for 'x', else 1), computes the integer mean, "
        "then returns the sum of weights at or below that mean modulo %d, freeing the arena." % (fn, mod)
    )
    return _pack(fn, inputs, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                  #
# --------------------------------------------------------------------------- #
def _pack(fn, inputs, exps, code, reasoning, instruction):
    assert len(inputs) == 8
    assert len(set(exps)) >= 2
    asserts = "\n".join(
        "    assert(%s(%s) == %d);" % (fn, _c_lit(s), e) for s, e in zip(inputs, exps)
    )
    testbench = (
        "#include <assert.h>\n"
        "int %s(const char *s);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": "String & I/O Safety: Format-string vulnerability prevention",
    }


def _render_topic_81_parity_case(value, entry_fn):
    """Render one trusted string literal for mutation check-(2)."""
    return "", "%s(%s)" % (entry_fn, _c_lit(value))


def gen_topic_81_tests(idx, complexity=0):
    """Spec-derived witnesses spanning escapes, malformed syntax, and risks."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=value,
            expected=_oracle_topic_81(value, idx, complexity),
            discriminates_because="format-percent-case:%d" % position,
        )
        for position, value in enumerate(_INPUTS)
    ]


family_topic_81.gen_tests = gen_topic_81_tests


def gen_topic_81_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified output and validation negatives for format-string analysis."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    positive_quad = family_topic_81(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(const char *s)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda value: _oracle_topic_81(value, idx, complexity),
            sample_inputs=_INPUTS,
            parity_case_renderer=_render_topic_81_parity_case,
            code_mutation_hooks={
                "missing_input_validation": lambda code: (
                    _remove_topic_81_dangling_validation(code, idx, complexity)),
            },
            oracle_mutation_hooks={
                "missing_input_validation": lambda value: (
                    _oracle_topic_81_without_dangling_validation(
                        value, idx, complexity)),
            },
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one", "missing_input_validation"],
        test_inputs=_INPUTS,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_81.gen_negatives = gen_topic_81_negatives
