"""Tests for axis F 3b: logic_oracle.nested_quantifier_eval + family.

Pins:
  - nested_quantifier_eval: 4 quantifier-order pairs over Boolean domain;
    catches the alternation distinction (∀∃ vs ∃∀)
  - free-variable handling (other_vars universal closure)
  - check_record dispatches the new 'nested_quantifier' kind
  - family_nested_quantifier: all 4 tiers re-derive via the oracle
  - thought_gate citation gate
  - glob auto-register
"""
import os, sys

_EMP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _EMP_ROOT)
sys.path.insert(0, os.path.join(_EMP_ROOT, "scripts"))

import pytest

from english_topics.family_nested_quantifier import family_nested_quantifier
from logic_oracle import check_record, nested_quantifier_eval
from src.verification.thought_gate import verify_thought


# ---- nested_quantifier_eval — the deterministic oracle ----


def test_forall_exists_biconditional_holds():
    """∀x ∃y (x ↔ y) — pick y = x always; holds."""
    assert nested_quantifier_eval(
        outer_q="forall", outer_var="x",
        inner_q="exists", inner_var="y",
        body="(x and y) or ((not x) and (not y))",
    ) is True


def test_exists_forall_biconditional_fails():
    """∃y ∀x (x ↔ y) — no single y works for both x values. Strictly stronger
    than ∀x∃y; the canonical alternation-matters distinction."""
    assert nested_quantifier_eval(
        outer_q="exists", outer_var="y",
        inner_q="forall", inner_var="x",
        body="(x and y) or ((not x) and (not y))",
    ) is False


def test_forall_exists_implication_holds_with_constant_witness():
    """∀x ∃y (x → y) — y = True works universally; even ∃y∀x is true here."""
    assert nested_quantifier_eval(
        outer_q="forall", outer_var="x",
        inner_q="exists", inner_var="y",
        body="(not x) or y",
    ) is True


def test_exists_forall_implication_also_holds_constant_witness_case():
    assert nested_quantifier_eval(
        outer_q="exists", outer_var="y",
        inner_q="forall", inner_var="x",
        body="(not x) or y",
    ) is True


def test_free_variable_universal_closure():
    """∀x ∃y ((x↔y) ∨ z) over universal closure of z: both z=True (trivially)
    and z=False (pick y=x) make ∀x∃y true."""
    assert nested_quantifier_eval(
        outer_q="forall", outer_var="x",
        inner_q="exists", inner_var="y",
        body="((x and y) or ((not x) and (not y))) or z",
        other_vars=["z"],
    ) is True


def test_other_vars_universal_closure_semantics():
    """Sp's clarity-binding (2026-06-28T13:10Z): pin the universal-closure
    semantics of other_vars EXPLICITLY. The function returns True iff EVERY
    assignment of other_vars satisfies the inner alternation — NOT the
    fixed-parameter semantics (where other_vars would be a single assignment).

    Concrete test: ∃y (y ∧ z) under universal closure of z.
      - z = True: ∃y (y ∧ True) = ∃y y → TRUE (witness y=True)
      - z = False: ∃y (y ∧ False) = ∃y False → FALSE
    Universal closure over z says: BOTH z-assignments must satisfy. They
    don't (z=False case fails), so the universal closure is FALSE.
    Under fixed-parameter semantics, the answer would depend on which z
    the caller passed — but no z is passed; universal closure is the
    documented contract."""
    # Use outer-exists / inner-trivial-forall (any inner works; the alternation
    # is incidental — what we're pinning is the universal-closure over z).
    result = nested_quantifier_eval(
        outer_q="exists", outer_var="y",
        inner_q="forall", inner_var="dummy",  # dummy is unused in body
        body="y and z",
        other_vars=["z"],
    )
    # Under universal closure: ∀z ∃y ∀dummy (y ∧ z) — requires z to be True
    # for both z-assignments; z=False breaks it. → False.
    assert result is False, (
        "other_vars must use UNIVERSAL CLOSURE semantics per the docstring. "
        f"Got {result}; expected False because z=False breaks the formula."
    )


def test_independent_body_orderings_equivalent():
    """Q(y) = y; both ∀x∃y and ∃y∀x reduce to ∃y Q(y) which is true."""
    body = "y"
    assert nested_quantifier_eval(
        outer_q="forall", outer_var="x",
        inner_q="exists", inner_var="y",
        body=body,
    ) is True
    assert nested_quantifier_eval(
        outer_q="exists", outer_var="y",
        inner_q="forall", inner_var="x",
        body=body,
    ) is True


def test_bad_quantifier_raises():
    with pytest.raises(ValueError, match="must be 'forall' or 'exists'"):
        nested_quantifier_eval(
            outer_q="maybe", outer_var="x",
            inner_q="forall", inner_var="y",
            body="y",
        )


# ---- check_record dispatch for the new kind ----


def test_check_record_dispatches_nested_quantifier_true():
    rec = {
        "kind": "nested_quantifier",
        "outer_q": "forall", "outer_var": "x",
        "inner_q": "exists", "inner_var": "y",
        "body": "(x and y) or ((not x) and (not y))",
        "claim": True,
    }
    assert check_record(rec) is True


def test_check_record_dispatches_nested_quantifier_false_claim():
    """Claim says it's false; actual eval says false too → check passes."""
    rec = {
        "kind": "nested_quantifier",
        "outer_q": "exists", "outer_var": "y",
        "inner_q": "forall", "inner_var": "x",
        "body": "(x and y) or ((not x) and (not y))",  # eval → False
        "claim": False,
    }
    assert check_record(rec) is True


def test_check_record_rejects_mismatched_claim():
    """Claim says True but eval says False → check rejects."""
    rec = {
        "kind": "nested_quantifier",
        "outer_q": "exists", "outer_var": "y",
        "inner_q": "forall", "inner_var": "x",
        "body": "(x and y) or ((not x) and (not y))",
        "claim": True,  # wrong — eval is False
    }
    assert check_record(rec) is False


# ---- family_nested_quantifier ----


@pytest.mark.parametrize("complexity", [0, 1, 2, 3])
def test_family_nested_quantifier_shape(complexity):
    sample = family_nested_quantifier(idx=0, complexity=complexity)
    assert set(sample.keys()) >= {"instruction", "thought", "response", "topic", "_check"}
    assert sample["topic"] == "Formal Logic: Quantifier Scope and Alternation"
    assert sample["_check"]["kind"] == "nested_quantifier"


@pytest.mark.parametrize("idx", [0, 1, 7, 42])
@pytest.mark.parametrize("complexity", [0, 1, 2, 3])
def test_family_check_re_derives(idx, complexity):
    sample = family_nested_quantifier(idx=idx, complexity=complexity)
    assert check_record(sample["_check"]), (
        f"complexity={complexity}: check failed re-derivation: {sample['_check']}"
    )


@pytest.mark.parametrize("complexity", [0, 1, 2, 3])
def test_family_thought_passes_citation_gate(complexity):
    sample = family_nested_quantifier(idx=0, complexity=complexity)
    result = verify_thought(sample["thought"], require_citation=True)
    assert result["passed"], result.get("errors", [])


def test_family_auto_registers_via_glob():
    from english_families import ENGLISH_FAMILIES
    names = {f.__name__ for f in ENGLISH_FAMILIES}
    assert "family_nested_quantifier" in names
