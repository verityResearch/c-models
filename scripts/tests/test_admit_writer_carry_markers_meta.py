"""Per sp T02:18Z 13th 10-pass NEW MED (meta-test half of the fix-shape):

A meta-test that statically scans the codebase for sample-dict-WRITER sites
(places building a dict with `"verification":` key) and enforces that the
verification value is wrapped via carry_spec_markers, not direct assignment.

Sp's recommended shape: "For each admit_c_quad call site, walk forward in same
function for `carry_spec_markers`. Fail if any admit_c_quad call site doesn't
have a downstream carry_spec_markers."

Refinement applied here: sp's exact recommendation has false positives —
admit_c_quad is also called from NON-WRITER paths (verify_family/certify_families/
mutation_library audit gates + verify_my_samples spot-check + sanity_probe). The
right discipline-pin is at the WRITER LAYER: every sample-dict literal that
includes `"verification":` MUST get its value via carry_spec_markers, not from
a bare admission result.

This catches the close-by-enumeration discipline failure mode sp flagged:
a new writer-path addition that forgets carry_spec_markers would silently drop
markers + converter would emit unadorned JSONL row with no contract violation
visible. Meta-test pins the discipline at PR-review time.

Sp's "test-infrastructure-as-production-mirror" umbrella sub-pattern (b)
test-helper-shape-audit applied at the meta-source-scan level.
"""
import ast
import os
from pathlib import Path

import pytest


_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# Files that build sample dicts with "verification" key + the line of the dict.
# Enumerated at the time of sp T02:18Z 13th audit:
#   - scripts/admit_output_candidates.py
#   - strict_c_pipeline/src/generation/orchestrator.py (base + evolve)
#   - strict_c_pipeline/run_induction.py
#   - strict_c_pipeline/star_loop.py (2 sites)
#   - strict_c_pipeline/repair_bugfix.py
# All 7 MUST wrap via carry_spec_markers per H6 seam-fix discipline.

# Production paths scanned (test files + tests/ excluded — test fixtures
# legitimately construct synthetic sample dicts with hard-coded verification
# values for unit/seam test purposes).
_SCAN_PATHS = [
    os.path.join(_REPO, "scripts", "admit_output_candidates.py"),
    os.path.join(_REPO, "scripts", "audits", "affine_f6_pilot.py"),
    os.path.join(_REPO, "scripts", "materialize_axis_b_corpus.py"),
    os.path.join(_REPO, "scripts", "merge_verified_samples.py"),
    os.path.join(_REPO, "strict_c_pipeline", "src", "generation", "orchestrator.py"),
    os.path.join(_REPO, "strict_c_pipeline", "run_induction.py"),
    os.path.join(_REPO, "strict_c_pipeline", "star_loop.py"),
    os.path.join(_REPO, "strict_c_pipeline", "repair_bugfix.py"),
    os.path.join(_REPO, "strict_c_pipeline", "main.py"),
    os.path.join(_REPO, "english_meaning_pipeline", "main.py"),
]

_REQUIRED_WRITER_PATHS = {
    "scripts/admit_output_candidates.py",
    "scripts/audits/affine_f6_pilot.py",
    "scripts/materialize_axis_b_corpus.py",
    "strict_c_pipeline/src/generation/orchestrator.py",
    "strict_c_pipeline/run_induction.py",
    "strict_c_pipeline/star_loop.py",
    "strict_c_pipeline/repair_bugfix.py",
}

# These sample-like records do not consume admit_c_quad marker sidecars. Keep
# the exception explicit so moving either writer creates a newly-discovered,
# unclassified path and fails the coverage sentinel.
_DISCOVERY_EXEMPT_PATHS = {
    "scripts/masked_composition/build_corpus.py",
    "strict_c_pipeline/run_mutation.py",
}


def _find_verification_key_assignments(source: str):
    """Find every WRITER-PATH dict literal where a string key 'verification' is
    assigned + the dict represents a SAMPLE record (has 'quadruplet' sibling key).
    Returns list of (lineno, value_source) tuples.

    Discriminator: only dicts that ALSO contain a 'quadruplet' key are sample-
    record writers. Rejection-path dicts (`{"admitted": False, "verification":
    {"success": False}}`) + failure-event records + early-loop init shapes do
    NOT have 'quadruplet' + are exempt — no spec_evidence/spec_judge_verdict to
    carry on a rejection.

    Uses AST walk: visits Dict nodes; if any key is 'quadruplet', then any
    'verification' key in the same dict is a writer-path assignment.
    """
    tree = ast.parse(source)
    results = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        # Collect string-constant keys for the discriminator
        keys = set()
        for k in node.keys:
            if isinstance(k, ast.Constant) and isinstance(k.value, str):
                keys.add(k.value)
        # Only writer-path: dict contains 'quadruplet' sibling
        if "quadruplet" not in keys:
            continue
        # Find the 'verification' value
        for key, value in zip(node.keys, node.values):
            if not (isinstance(key, ast.Constant) and key.value == "verification"):
                continue
            value_src = ast.get_source_segment(source, value)
            results.append((node.lineno, value_src or ""))
    return results


def _check_value_uses_carry_spec_markers(value_src: str) -> bool:
    """Does the value source contain `carry_spec_markers(`?

    Accepts:
      - `carry_spec_markers(v_res, adm)` (direct call)
      - `carry_spec_markers(adm["verification"], adm)` (with subscript)

    Rejects:
      - Bare variable like `v_res` (where carry_spec_markers was called earlier;
        the meta-test can't trace dataflow). For those sites, the discipline
        requires the call be in the same line OR a tight prior-statement.
        Production code at orchestrator.py:284 uses the prior-statement pattern;
        excluded from this scan via the path-list (orchestrator scanned separately).

    The behavior-level e2e test (test_marker_carry_e2e.py) catches the prior-
    statement-discards-return-value class; this meta-test catches the
    write-direct-without-wrapping class at the writer-LITERAL layer.
    """
    return "carry_spec_markers(" in value_src


def _is_carry_spec_markers_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    function = node.func
    return (
        isinstance(function, ast.Name)
        and function.id == "carry_spec_markers"
    ) or (
        isinstance(function, ast.Attribute)
        and function.attr == "carry_spec_markers"
    )


def _target_assigns_name(target: ast.AST, name: str) -> bool:
    if isinstance(target, ast.Name):
        return target.id == name
    if isinstance(target, (ast.Tuple, ast.List)):
        return any(_target_assigns_name(item, name) for item in target.elts)
    return False


def _has_prior_local_carry_assignment(
    source: str,
    name: str,
    writer_lineno: int,
) -> bool:
    """Find a direct or module-qualified carry assignment in writer scope."""
    tree = ast.parse(source)
    functions = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.lineno <= writer_lineno <= (node.end_lineno or node.lineno)
    ]
    owner: ast.AST = min(
        functions,
        key=lambda node: (node.end_lineno or node.lineno) - node.lineno,
        default=tree,
    )

    def scoped_nodes(node: ast.AST):
        for child in ast.iter_child_nodes(node):
            if child is not owner and isinstance(
                child,
                (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef),
            ):
                continue
            yield child
            yield from scoped_nodes(child)

    for node in scoped_nodes(owner):
        if getattr(node, "lineno", writer_lineno) >= writer_lineno:
            continue
        if isinstance(node, ast.Assign):
            targets = node.targets
            value = node.value
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
            value = node.value
        else:
            continue
        if value is not None and _is_carry_spec_markers_call(value) and any(
            _target_assigns_name(target, name) for target in targets
        ):
            return True
    return False


def test_prior_local_carry_assignment_accepts_qualified_call():
    source = (
        "def writer():\n"
        "    persisted = admission.carry_spec_markers(verification, result)\n"
        "    sample = {'quadruplet': quad, 'verification': persisted}\n"
    )
    assert _has_prior_local_carry_assignment(source, "persisted", 3)


def test_prior_local_carry_assignment_rejects_other_scope_and_late_call():
    source = (
        "def other():\n"
        "    persisted = carry_spec_markers(verification, result)\n"
        "def writer():\n"
        "    sample = {'quadruplet': quad, 'verification': persisted}\n"
        "    persisted = carry_spec_markers(verification, result)\n"
    )
    assert not _has_prior_local_carry_assignment(source, "persisted", 4)


def _check_carry_spec_markers_arg_order(source: str):
    """Per codex T08:15Z / lead-relay on agent 97c241c marker-carry test drift:
    presence of `carry_spec_markers(` is necessary-but-NOT-sufficient — the
    call must also use the CORRECT ARGUMENT ORDER (verification_first, adm_second).
    A swapped call like `carry_spec_markers(adm, v_res)` would silently produce
    a different structure than `carry_spec_markers(v_res, adm)`.

    Checks the helper signature contract: the FIRST positional arg should
    refer to verification (`v_res`, `adm["verification"]`, `res["verification"]`),
    the SECOND should refer to the admission result (`adm`, `res`).

    This is shape-pattern-based, not full dataflow; catches the obvious
    arg-order regressions a future maintainer might introduce. Returns list
    of (call_text, reason) tuples for any suspicious-shape calls.
    """
    import re
    # Match carry_spec_markers( call sites + capture the two args. Tolerate
    # whitespace + subscripts + string concatenation; this is a heuristic.
    pattern = re.compile(r'carry_spec_markers\(\s*([^,]+?)\s*,\s*([^,)]+?)\s*\)')
    suspicious = []
    for match in pattern.finditer(source):
        first_arg, second_arg = match.group(1).strip(), match.group(2).strip()
        # Heuristic verification-shape patterns for first arg:
        # accepts: v_res, adm["verification"], res["verification"], any "verification"-ish ref
        first_looks_verification = (
            "verification" in first_arg.lower() or
            first_arg in ("v_res", "v", "verif")
        )
        # Heuristic adm-shape patterns for second arg:
        # accepts: adm, res, admission_result, *_result
        second_looks_admission = (
            second_arg in ("adm", "res", "result", "admission_result") or
            second_arg.endswith("_result") or
            second_arg.endswith(".adm")
        )
        if not (first_looks_verification or second_looks_admission):
            # Both args fail the heuristic — likely a renamed-variable site;
            # let it pass (false-positive risk is too high if we're strict here).
            continue
        if first_looks_verification and second_looks_admission:
            continue  # well-formed call
        # One arg matches but the other doesn't: could be either:
        # (a) renamed variables (false positive) — accept if both args end in
        #     similar pattern; OR
        # (b) actual arg-swap regression — flag
        # Most conservative: flag only if arg order looks DEFINITIVELY swapped
        # (first arg matches the admission-shape AND second matches verification-shape):
        if (first_arg in ("adm", "res") and "verification" in second_arg.lower()):
            suspicious.append((match.group(0), "arg-order looks swapped (first=adm-shape, second=verification-shape)"))
    return suspicious


def _discover_sample_writer_paths():
    """Discover production files with sample-shaped verification literals."""
    discovered = set()
    for root_name in (
        "scripts", "strict_c_pipeline", "english_meaning_pipeline",
    ):
        for path in (Path(_REPO) / root_name).rglob("*.py"):
            if any(part in {"tests", "__pycache__", ".venv"} for part in path.parts):
                continue
            try:
                source = path.read_text(encoding="utf-8")
                assignments = _find_verification_key_assignments(source)
            except (OSError, SyntaxError, UnicodeError):
                continue
            if assignments:
                discovered.add(str(path.relative_to(_REPO)))
    return discovered


@pytest.mark.parametrize("scan_path", _SCAN_PATHS, ids=[os.path.basename(p) for p in _SCAN_PATHS])
def test_writer_verification_value_wraps_carry_spec_markers_or_uses_prior_wrapped_var(scan_path):
    """For each writer file, every `{"verification": V}` literal must have V
    wrap carry_spec_markers(...) directly OR (allowed exception) reference a
    variable that was assigned via carry_spec_markers in the same function.

    Catches the close-by-enumeration discipline failure mode at the source layer:
    a new writer path that builds a sample dict + assigns a bare verification
    value (e.g., `"verification": adm["verification"]` without the wrapper)
    would be flagged at test-time, before silent marker-drop reaches converter.
    """
    if not os.path.exists(scan_path):
        pytest.fail(
            f"writer audit path disappeared: {os.path.relpath(scan_path, _REPO)}; "
            "update production wiring and this audit in the same change"
        )

    with open(scan_path) as f:
        source = f.read()

    verification_assignments = _find_verification_key_assignments(source)
    if not verification_assignments:
        rel = os.path.relpath(scan_path, _REPO)
        if rel in _REQUIRED_WRITER_PATHS:
            pytest.fail(
                f"required writer {rel} no longer exposes a sample-shaped "
                "verification literal; marker-carry coverage disappeared"
            )
        # File doesn't build a sample dict with verification key. Skip.
        # (merge_verified_samples + main.py may not have direct literals if
        # records flow through from elsewhere.)
        pytest.skip(f"{scan_path} has no verification-key dict literals to audit")

    violations = []
    for lineno, value_src in verification_assignments:
        if _check_value_uses_carry_spec_markers(value_src):
            continue  # direct carry_spec_markers wrap — OK

        # Failure-shape exemption: if the value source contains `"success": False`,
        # this is a rejection/failure-return shape (no markers to carry — spec_evidence
        # + spec_judge_verdict only exist on successful admits). Exempt.
        # Catches orchestrator's failure-return shapes:
        #   `last_v_res if last_v_res else {"success": False, "errors": [...]}`
        #   `{"success": False, "errors": [msg], "failure_kind": kind}`
        if '"success": False' in value_src or "'success': False" in value_src:
            continue  # failure-shape; carry_spec_markers not applicable

        # Allowed exception: value is a bare variable (e.g., `v_res`) where the
        # function-scope MUST have a prior carry_spec_markers assignment to the
        # same variable. Check by looking for the variable name being LHS of
        # a carry_spec_markers call earlier in the file.
        # (Tight check; could false-negative if assignment is in a different
        # function. The e2e test catches the behavioral correctness; this meta-
        # test pins the source-shape discipline.)
        if value_src and value_src.isidentifier():
            # Variable reference; require a prior assignment in the same
            # function from either carry_spec_markers(...) or a qualified
            # module call such as admission.carry_spec_markers(...).
            if _has_prior_local_carry_assignment(source, value_src, lineno):
                continue  # variable was wrapped earlier — OK

        violations.append((lineno, value_src))

    if violations:
        rel = os.path.relpath(scan_path, _REPO)
        report = "\n".join(f"  line {ln}: {vs!r}" for ln, vs in violations)
        pytest.fail(
            f"H6-seam REGRESSION in {rel}: verification-key assignments not "
            f"wrapped via carry_spec_markers (or pointed at a carry_spec_markers'd "
            f"variable). Sp T02:18Z 13th-pass MED catches this class.\n"
            f"Violations:\n{report}\n"
            f"Fix: wrap each `\"verification\": V` with V = carry_spec_markers(V, adm) "
            f"or inline carry_spec_markers(adm[\"verification\"], adm)."
        )


def test_scan_enumeration_covers_known_writer_sites():
    """Sentinel: the file enumeration must include the 7 known writer sites
    sp identified in the 13th-pass audit. Catches drift where a writer file
    is renamed/moved + the scan silently misses it."""
    known_sites = (
        "scripts/admit_output_candidates.py",
        "scripts/audits/affine_f6_pilot.py",
        "scripts/materialize_axis_b_corpus.py",
        "strict_c_pipeline/src/generation/orchestrator.py",
        "strict_c_pipeline/run_induction.py",
        "strict_c_pipeline/star_loop.py",
        "strict_c_pipeline/repair_bugfix.py",
    )
    scan_set = {os.path.relpath(p, _REPO) for p in _SCAN_PATHS}
    for site in known_sites:
        assert site in scan_set, (
            f"Sentinel: writer site {site!r} not in _SCAN_PATHS — discipline "
            f"meta-test no longer covers it. Sp T02:18Z 13th-pass MED regression."
        )


def test_scan_enumeration_covers_discovered_writer_sites():
    """Repository discovery, not a second hardcoded list, anchors coverage."""
    scan_set = {os.path.relpath(path, _REPO) for path in _SCAN_PATHS}
    discovered = _discover_sample_writer_paths()
    unclassified = discovered - scan_set - _DISCOVERY_EXEMPT_PATHS
    assert not unclassified, (
        "sample writer path(s) are outside marker-carry governance: "
        f"{sorted(unclassified)}"
    )
    stale_exemptions = _DISCOVERY_EXEMPT_PATHS - discovered
    assert not stale_exemptions, (
        "writer discovery exemptions disappeared or moved; re-audit them: "
        f"{sorted(stale_exemptions)}"
    )


@pytest.mark.parametrize("scan_path", _SCAN_PATHS, ids=[os.path.basename(p) for p in _SCAN_PATHS])
def test_carry_spec_markers_arg_order_not_swapped(scan_path):
    """Per codex T08:15Z (lead-relay): carry_spec_markers presence is necessary-
    but-NOT-sufficient — arg-order also matters. A swapped call
    `carry_spec_markers(adm, v_res)` would silently produce wrong structure
    (the helper signature is `carry_spec_markers(verification, adm)`).

    Catches the obvious arg-order regression class via shape-pattern heuristic
    on call sites: flags any `carry_spec_markers(X, Y)` where X looks like
    an admission-result (`adm`, `res`) AND Y looks like a verification-shape
    reference (`*verification*`).

    Doesn't replace dataflow analysis (would need full type inference); does
    catch the most common arg-swap regressions a maintainer might introduce.
    Sp's "shape-conformance ≠ issue-resolution" pattern says behavior-pin
    is needed too — see test_carry_spec_markers_handles_arg_swap_silently_
    BUG_CATCH in strict_c_pipeline/tests/test_marker_carry_e2e.py for the
    behavior-level companion.
    """
    if not os.path.exists(scan_path):
        pytest.fail(
            f"writer audit path disappeared: {os.path.relpath(scan_path, _REPO)}"
        )

    with open(scan_path) as f:
        source = f.read()

    if "carry_spec_markers(" not in source:
        pytest.skip(f"{scan_path} has no carry_spec_markers calls to audit")

    suspicious = _check_carry_spec_markers_arg_order(source)
    if suspicious:
        rel = os.path.relpath(scan_path, _REPO)
        report = "\n".join(f"  {call!r}: {reason}" for call, reason in suspicious)
        pytest.fail(
            f"Arg-order REGRESSION in {rel}: carry_spec_markers called with "
            f"args that look swapped (helper signature is `carry_spec_markers"
            f"(verification, adm)`, NOT the reverse). Codex T08:15Z catch on "
            f"agent 97c241c marker-carry test drift — arg-order matters, not "
            f"just presence.\n"
            f"Suspicious calls:\n{report}"
        )
