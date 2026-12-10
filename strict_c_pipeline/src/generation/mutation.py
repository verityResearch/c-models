import hashlib
import random
import re
from typing import Dict, Any, List

from src.verification.engine import blank_noncode

# A relational `<` (a loop / index bound) that is NOT part of `<<`, `<=`, or `<<=`. The negative
# look-behind/look-ahead exclude the shift and compound-assignment operators, so an off-by-one
# mutation can never turn `a << n` into `a <<= n` (a non-lvalue compile error / a silent semantic
# change) -- it targets only a genuine `< identifier` comparison.
_RELATIONAL_LT = re.compile(r'(?<![<=])<(?![<=])\s*([A-Za-z_0-9]+)')
_MALLOC_CALL = re.compile(r'\bmalloc\s*\(')
# Only the call-head keyword + opening paren is matched by regex; the argument list and the if-body
# are then located with a BALANCED-delimiter scan (see _match_delimiter) so multi-line / nested-paren
# cases the old flat `[^)]*`/`[^}]*` regexes silently MISSED -- e.g. `free(get_ptr());` (nested parens)
# and a null-check whose `{...}` body spans multiple lines or contains nested braces -- now mutate too
# (MUTREGEX, sp Pass-14). The malloc operator already used this scanner; null-check + leak now mirror it.
_FREE_CALL = re.compile(r'\bfree\s*\(')
_IF_OPEN = re.compile(r'\bif\s*\(')
_NULL_IN_COND = re.compile(r'==\s*NULL')

# SSOT (track checkpoint_error_mutation_20260702, Phase 0): maps each MutationEngine
# operator (by __name__) to the STUDENT-ERROR CATEGORY the operator injects. This is
# the single source of truth shared by two consumers: the checkpoint-error harvester
# (which buckets the gem_pipeline student's real gate failures into these categories)
# and the weighted operator selection (Phase 1, which biases operator order toward the
# harvested category frequencies). Values are drawn from the fixed category set
# {"compile_error", "sanitizer", "wrong_output"} the harvester also buckets into; the
# current operators only inject the latter two (an off-by-one / dropped NULL guard
# changes the RESULT with no sanitizer trip; a leak / short malloc trips ASan/UBSan).
# Keep this in lockstep with MutationEngine.mutations -- a test asserts exact coverage.
OPERATOR_CATEGORY = {
    "_mutate_off_by_one": "wrong_output",
    "_mutate_missing_null_check": "wrong_output",
    "_mutate_leak_memory": "sanitizer",
    "_mutate_buffer_overflow": "sanitizer",
}


def _match_delimiter(blanked: str, open_idx: int) -> int:
    """Return the index of the delimiter matching the one at ``open_idx`` (``(``->``)`` or ``{``->``}``),
    or -1 if it is unbalanced. Operates on the comment/string-blanked view, so a paren/brace inside a
    string literal or comment is never counted (the _code_mask discipline)."""
    open_ch = blanked[open_idx]
    close_ch = {"(": ")", "{": "}"}[open_ch]
    depth = 0
    for i in range(open_idx, len(blanked)):
        ch = blanked[i]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


def _code_mask(code: str, mask_preprocessor: bool = False) -> str:
    """Length-preserving view of `code` with comment + string/char-literal characters blanked to
    spaces (engine.blank_noncode, the length-preserving sibling of _strip_comments_and_strings),
    so a regex search locates only REAL-code tokens and its match offsets index 1:1 back into the
    original. With ``mask_preprocessor`` set, `#...` directive lines are blanked too, so a
    `#include <stdio.h>` is never a target for the off-by-one `<`."""
    blanked = blank_noncode(code)
    if mask_preprocessor:
        out = []
        for orig_line, blank_line in zip(code.split("\n"), blanked.split("\n")):
            out.append(" " * len(blank_line) if orig_line.lstrip().startswith("#") else blank_line)
        blanked = "\n".join(out)
    return blanked


class MutationEngine:
    """
    Takes 100% verified C code and injects subtle bugs to create debugging tasks.
    """
    # Per-mutation fix rationale used as the debugging task's <thought> target. Keyed by the
    # operator's __name__ but emitting a defect-derived, SYMBOL-FREE explanation -- never the
    # private function name (which would both teach vacuous reasoning and leak an implementation
    # symbol like "_mutate_off_by_one" into the SFT CoT target).
    _FIX_REASONS = {
        "_mutate_off_by_one":
            "The loop bound was loosened from `<` to `<=`, so it reads one element past the end "
            "of the array (an off-by-one); restore the strict `<` comparison.",
        "_mutate_missing_null_check":
            # codex sample-gen audit (MED, high-effort rerun): the mutator removes the FIRST `== NULL`
            # guard ANYWHERE and does NOT verify the guarded pointer is later dereferenced, so the rationale
            # must NOT assert a dereference bug (a NULL-classifier / input-validator has no dereference —
            # asserting one bakes a factually-wrong <thought> into the debugging-pair target). BEHAVIOR-
            # NEUTRAL wording that is correct whether or not the pointer is dereferenced: removing the guard
            # changes behavior for the NULL case regardless.
            "A `if (... == NULL)` guard was removed, so the NULL case is no longer handled before the "
            "value is used; reinstate the NULL check so NULL input is handled as intended.",
        "_mutate_leak_memory":
            "The matching `free()` was dropped, leaking the allocation; free the buffer before it "
            "goes out of scope.",
        "_mutate_buffer_overflow":
            "The allocation size was reduced below what the code writes, causing a heap buffer "
            "overflow on the final element; restore the correct `malloc` size.",
    }

    def __init__(self, error_profile=None, seed=None):
        # Specific C mutation patterns
        self.mutations = [
            self._mutate_off_by_one,
            self._mutate_missing_null_check,
            self._mutate_leak_memory,
            self._mutate_buffer_overflow
        ]
        # Optional checkpoint-error weighting (track checkpoint_error_mutation_20260702,
        # Phase 1). error_profile maps a student-error CATEGORY (OPERATOR_CATEGORY's value
        # space) to an observed failure count; when set, operator ordering is biased toward
        # the categories the student actually fails, so the debugging pairs match the
        # student's real error distribution instead of a uniform random mix.
        # None + no seed (the default) => today's uniform random.shuffle, byte-for-byte.
        # Supplying a seed, with or without a profile, derives a local per-source RNG from
        # (seed, source code). This makes replay independent of process-global RNG state and
        # call order while allowing successive source programs to receive different draws.
        # The bias is
        # PROBABILISTIC (an Efraimidis-Spirakis weighted permutation): it reorders which
        # operator is TRIED first, never which one fires -- generate_buggy_pair still walks
        # to the first operator that can actually inject on the given solution, so an
        # inapplicable-but-weighted-first operator yields to the next and no sample is
        # dropped. `seed` makes the weighted order deterministic (committed-histogram +
        # seeded selection is the platform-divergence-safe contract; harvest is decoupled
        # from the run).
        self.error_profile = error_profile
        self.seed = seed

    def _source_rng(self, source_code):
        """Return the deterministic selection RNG for one source program.

        Python's process-randomized ``hash()`` is deliberately avoided. The explicit
        domain separator plus SHA-256 binds the draw to both the configured seed and the
        exact source bytes, so reordering calls or perturbing ``random`` cannot change it.
        """
        if not isinstance(source_code, str):
            raise TypeError(
                "source_code must be str for deterministic mutation selection, got "
                f"{type(source_code).__name__}"
            )
        digest = hashlib.sha256()
        digest.update(b"strict-c-mutation-operator-order-v1\0")
        digest.update(
            f"{type(self.seed).__module__}.{type(self.seed).__qualname__}:"
            f"{self.seed!r}".encode("utf-8")
        )
        digest.update(b"\0")
        digest.update(source_code.encode("utf-8", errors="surrogatepass"))
        return random.Random(int.from_bytes(digest.digest(), "big"))

    def _ordered_operators(self, source_code=None):
        """Return the operator try-order for one mutation.

        ``error_profile is None`` and ``seed is None`` preserves today's module-level
        ``random.shuffle`` exactly. Seeded uniform selection shuffles with a local RNG bound
        to (seed, source code). Weighted selection uses that same source-bound RNG for an
        Efraimidis-Spirakis permutation keyed by ``OPERATOR_CATEGORY`` frequency: each
        operator gets a key ``u ** (1/weight)`` (weight = 1.0 smoothing + the category's
        observed count), then operators sort by key descending. A higher-frequency category
        almost surely sorts earlier, but every operator keeps a nonzero weight so none is
        ever hard-excluded.
        """
        operators = list(self.mutations)
        if self.error_profile is None and self.seed is None:
            random.shuffle(operators)
            return operators
        rng = self._source_rng(source_code)
        if self.error_profile is None:
            rng.shuffle(operators)
            return operators
        smoothing = 1.0

        def _key(op):
            category = OPERATOR_CATEGORY.get(op.__name__)
            weight = smoothing + float(self.error_profile.get(category, 0.0))
            # weight is always >= smoothing > 0, so the exponent is finite.
            return rng.random() ** (1.0 / weight)

        # Draw a key per operator, then sort by it. Keys are drawn in list order so a fixed
        # (seed, source code) pair is fully deterministic.
        keyed = [(_key(op), idx, op) for idx, op in enumerate(operators)]
        keyed.sort(key=lambda t: (t[0], -t[1]), reverse=True)
        return [op for _, _, op in keyed]

    def _mutate_off_by_one(self, code: str) -> str:
        # Loosen the first real `< x` loop bound to `<= x` (an off-by-one). Operate on a blanked
        # view so a `<` inside a string literal (e.g. printf("a<b\n")) or a `#include <stdio.h>`
        # directive is never matched, and require a RELATIONAL `<` so a left-shift `a << n` is
        # never corrupted into the compound-assignment `a <<= n`. Match offsets index the original.
        m = _RELATIONAL_LT.search(_code_mask(code, mask_preprocessor=True))
        if not m:
            return code                                 # no relational comparison -> unchanged
        return code[:m.start()] + "<= " + m.group(1) + code[m.end():]

    @staticmethod
    def _is_in_loop_header(masked: str, pos: int) -> bool:
        """Whether the `<` at ``masked[pos]`` sits inside the controlling parentheses of a
        `for (...)` / `while (...)` header (a genuine loop-bound off-by-one), vs. an ordinary
        relational comparison like `int v = a < b;` (item 6). Scans the comment/string-blanked
        view left: finds the paren that DIRECTLY encloses ``pos``, then checks the identifier
        immediately before that paren. Only `for`/`while` count (`if`/`switch`/calls do not)."""
        depth = 0
        i = pos - 1
        while i >= 0:
            ch = masked[i]
            if ch == ')':
                depth += 1
            elif ch == '(':
                if depth == 0:
                    break                               # masked[i] is the enclosing '('
                depth -= 1
            i -= 1
        if i < 0:
            return False                                # not inside any parentheses
        j = i - 1
        while j >= 0 and masked[j].isspace():
            j -= 1
        end = j + 1
        while j >= 0 and (masked[j].isalnum() or masked[j] == '_'):
            j -= 1
        return masked[j + 1:end] in ("for", "while")

    def _off_by_one_fix_reason(self, code: str) -> str:
        """The fix-reason for an off-by-one mutation, scoped to whether the mutated `<` is a real
        loop bound (item 6). Uses the SAME masked view + regex as _mutate_off_by_one so it inspects
        the exact `<` that was loosened."""
        masked = _code_mask(code, mask_preprocessor=True)
        m = _RELATIONAL_LT.search(masked)
        if m and self._is_in_loop_header(masked, m.start()):
            return self._FIX_REASONS["_mutate_off_by_one"]  # genuine loop-bound off-by-one
        return ("A `<` comparison boundary was loosened to `<=`, changing the inclusive/exclusive "
                "boundary of the comparison; restore the strict `<` operator.")

    def _mutate_missing_null_check(self, code: str) -> str:
        # Remove the first `if (p == NULL) ...;` / `... { ... }` guard. Search the blanked view so a
        # NULL-check written inside a string literal is never mistaken for real code. The condition
        # parens AND a braced body are matched with a BALANCED scan, so a multi-line / nested-brace
        # body (which the old `[^)]*`/`[^}]*` regex missed) is removed in full (MUTREGEX).
        blanked = _code_mask(code)
        for m in _IF_OPEN.finditer(blanked):
            cond_open = m.end() - 1                      # index of the '(' after `if`
            cond_close = _match_delimiter(blanked, cond_open)
            if cond_close == -1:
                continue                                 # unbalanced condition -> skip
            if not _NULL_IN_COND.search(blanked[cond_open:cond_close + 1]):
                continue                                 # not a `== NULL` guard -> keep looking
            j = cond_close + 1
            while j < len(blanked) and blanked[j].isspace():
                j += 1                                   # skip whitespace before the body
            if j >= len(blanked):
                continue
            if blanked[j] == "{":
                body_close = _match_delimiter(blanked, j)
                if body_close == -1:
                    continue                             # unbalanced body -> skip
                end = body_close + 1
            else:
                semi = blanked.find(";", j)              # single-statement body up to its ';'
                if semi == -1:
                    continue
                end = semi + 1
            return code[:m.start()] + code[end:]
        return code

    def _mutate_leak_memory(self, code: str) -> str:
        # Drop the first real `free(...);` (a leak). The blanked view protects a literal "free(p);".
        # The argument list is captured with a BALANCED-paren scan so a function-result free such as
        # `free(get_ptr());` (nested parens, missed by the old `[^)]*` regex) is also dropped (MUTREGEX).
        blanked = _code_mask(code)
        for m in _FREE_CALL.finditer(blanked):
            open_idx = m.end() - 1                       # index of the '(' after `free`
            close_idx = _match_delimiter(blanked, open_idx)
            if close_idx == -1:
                continue                                 # unbalanced parens -> skip
            j = close_idx + 1
            while j < len(blanked) and blanked[j].isspace():
                j += 1                                   # tolerate whitespace before the ';'
            if j < len(blanked) and blanked[j] == ";":   # only a `free(...);` STATEMENT is a leak
                return code[:m.start()] + code[j + 1:]
        return code

    @staticmethod
    def _size_arg_is_tiny(arg: str) -> bool:
        """Whether a malloc size argument strips to the tiny integer literal 0 or 1 (item 5).

        `malloc(1) -> malloc((1)-1) == malloc(0)` and `malloc(0) -> malloc((0)-1)` (SIZE_MAX wrap)
        both fault as a NULL-deref, NOT the intended heap-overflow -- a mislabeled bug pair. Only a
        pure integer literal 0/1 (optionally with a u/l suffix + surrounding whitespace) qualifies;
        anything with an operator or identifier (e.g. `sizeof(int) * n`) is a real allocation."""
        s = re.sub(r"[uUlL]+$", "", arg.strip())
        try:
            return int(s, 0) in (0, 1)                  # base 0: handles 0, 1, 0x1, 01, decimal
        except (ValueError, TypeError):
            return False

    def _mutate_buffer_overflow(self, code: str):
        # Shrink the first malloc's size by one so the final write overflows the heap buffer. Capture
        # a BALANCED-paren size argument (not `[^)]*`, which stops at the first ')' and turns
        # malloc(sizeof(int) * n) into the syntax error malloc(sizeof(int - 1) * n)); rewrite it as
        # malloc((<size>) - 1), which stays valid for any nested-paren expression.
        blanked = _code_mask(code)
        m = _MALLOC_CALL.search(blanked)
        if not m:
            return code
        open_idx = m.end() - 1                          # index of the '(' after malloc
        depth, i, n = 0, open_idx, len(blanked)
        while i < n:
            ch = blanked[i]
            if ch == '(':
                depth += 1
            elif ch == ')':
                depth -= 1
                if depth == 0:                          # matching close paren found
                    arg = code[open_idx + 1:i]
                    if self._size_arg_is_tiny(arg):
                        # A 0/1-literal allocation would fault as NULL-deref, not heap-overflow.
                        # Return None so generate_buggy_pair tries another operator instead of
                        # emitting a phantom-bug pair.
                        return None
                    return code[:open_idx] + "((" + arg + ") - 1)" + code[i + 1:]
            i += 1
        return code                                     # unbalanced parens -> leave unchanged (fail safe)

    def generate_buggy_pair(self, original_quad: Dict[str, Any]) -> Dict[str, Any]:
        """
        Creates a new quadruplet where the code is buggy.
        The 'reasoning' becomes a description of the bug.
        """
        code = original_quad["code"]
        # Try the operators in random order and use the FIRST that actually injects a bug. An
        # operator "declines" either by returning None (e.g. buffer_overflow on a malloc(0)/malloc(1)
        # that would fault as a NULL-deref rather than a heap-overflow -- item 5) or by returning the
        # code unchanged (found no target). Retrying across operators keeps mutation yield up instead
        # of dropping the sample when the randomly-picked operator can't apply.
        operators = self._ordered_operators(code)
        mutation_fn = None
        buggy_code = None
        for candidate in operators:
            produced = candidate(code)
            if produced is None or produced == code:
                continue                                # operator declined / found no target
            mutation_fn = candidate
            buggy_code = produced
            break

        if mutation_fn is None:
            # No operator could inject a bug -> return the original unchanged.
            return original_quad

        if mutation_fn.__name__ == "_mutate_off_by_one":
            # Context-scoped reason: the "loop bound" rationale is only correct when the mutated
            # `<` is a for/while header bound; a plain relational `<` gets a generic reason (item 6).
            reasoning = self._off_by_one_fix_reason(code)
        else:
            reasoning = self._FIX_REASONS.get(
                mutation_fn.__name__,
                "The code contains a subtle injected memory or logic defect; identify the faulty "
                "statement and restore the correct behavior.")
        return {
            "topic": original_quad["topic"],
            "instruction": f"The following code for {original_quad['topic']} has a subtle memory or logic bug. Fix it.",
            "reasoning": reasoning,
            "code": buggy_code,
            "testbench": original_quad["testbench"],
            "is_buggy": True,
            "original_code": code,
            # Non-training provenance: the converter consumes only the task/response fields,
            # while these labels make the selected treatment observable for A/B manifests.
            "mutation_operator": mutation_fn.__name__,
            "mutation_category": OPERATOR_CATEGORY[mutation_fn.__name__],
        }
