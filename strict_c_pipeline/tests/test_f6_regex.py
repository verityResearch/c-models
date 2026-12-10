"""F6 forced-edge audit: the UBSan "fired" decision must key on a LOCATED sanitizer
diagnostic, not a bare "runtime error:" substring the candidate's own stderr can contain.

Regression for the audit finding: a correct, defensively-written function that logs a line
containing "runtime error:" (e.g. an input-validation routine) was falsely convicted as a
spec-overclaim overflow, silently dropping good training data.
"""
from src.verification.forced_edge_audit import (
    _is_signed_division_overflow_ubsan,
    _ubsan_runtime_error,
    _ubsan_runtime_errors,
)


def test_real_ubsan_with_line_and_col_fires():
    s = "p.c:4:12: runtime error: signed integer overflow: 2147483647 + 1 cannot be represented in type 'int'"
    assert _ubsan_runtime_error(s) is not None


def test_real_ubsan_with_line_only_fires():
    # The existing F6 fixtures use a single :line: prefix; keep it matching.
    s = "p.c:1: runtime error: signed integer overflow"
    assert _ubsan_runtime_error(s) is not None


def test_bare_runtime_error_phrase_does_not_fire():
    # The candidate's OWN diagnostic, with no UBSan source-location prefix, must NOT convict it.
    assert _ubsan_runtime_error("runtime error: domain note") is None
    assert _ubsan_runtime_error("[validate] runtime error: n out of range\n") is None
    assert _ubsan_runtime_error("perror reported: runtime error: Invalid argument") is None


def test_no_diagnostic_is_none():
    assert _ubsan_runtime_error("") is None
    assert _ubsan_runtime_error(None) is None
    assert _ubsan_runtime_error("just some unrelated output\n") is None


def test_real_tail_diagnostic_survives_fake_prefix_flood():
    fake = "p.c:1:1: runtime error: division by zero\n"
    real = (
        "p.c:2:2: runtime error: division of -2147483648 by -1 "
        "cannot be represented in type 'int'\n"
    )
    stderr = fake * 80 + real

    errors = _ubsan_runtime_errors(stderr)
    assert len(errors) == 64
    assert "cannot be represented" in errors[-1]
    assert _is_signed_division_overflow_ubsan(_ubsan_runtime_error(stderr))


def test_signed_division_classifier_accepts_exact_pair_timeout():
    assert _is_signed_division_overflow_ubsan(
        "signed MIN/-1 candidate execution timed out on a valid forced input"
    )


def test_array_path_candidates_are_sourced_from_taxonomy():
    """SSOT: the (const int*, size_t) array harness must DERIVE its boundary element from the shared
    taxonomy (RESULT_OVERFLOW_BOUNDARIES), not a forked 46341 literal -- so a change to the taxonomy's
    'mul' boundary follows here and the GEN/GATE layers cannot drift (the property the module claims)."""
    from src.verification import forced_edge_audit as fea
    from src.generation.overflow_taxonomy import RESULT_OVERFLOW_BOUNDARIES

    params = [("const int *", "ptr"), ("size_t", "len")]
    mul_b = RESULT_OVERFLOW_BOUNDARIES[("int", "mul")]
    descs = " ".join(d for d, _key, _blk in fea._gen_inputs("int", params, "sum_array"))
    assert str(mul_b) in descs, "array harness no longer references the taxonomy 'mul' boundary"

    # Mutate the taxonomy in place: the generated array candidate must FOLLOW (no forked literal).
    saved = RESULT_OVERFLOW_BOUNDARIES[("int", "mul")]
    RESULT_OVERFLOW_BOUNDARIES[("int", "mul")] = 99991
    try:
        descs2 = " ".join(d for d, _key, _blk in fea._gen_inputs("int", params, "sum_array"))
        assert "99991" in descs2, "array candidate did not follow the taxonomy change -> forked literal"
        assert str(saved) not in descs2, "stale 46341 still emitted -> still a forked literal"
    finally:
        RESULT_OVERFLOW_BOUNDARIES[("int", "mul")] = saved
