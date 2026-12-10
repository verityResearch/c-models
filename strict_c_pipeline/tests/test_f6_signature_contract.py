"""I-3 binding regression: `forced_edge_audit` signature stays free of any
producer-claim parameter (narrowing-domain, allowed-range, etc.).

The binding contract (sp + c-strict 2-way independent-anchor convergence,
2026-06-28): "F6 probes the FULL type domain via `_AMP` regardless of any
narrowing claim attached to the sample. The narrowing claim is data for the judge
IF F6 fires on a probed boundary; it is NOT a constraint on F6's probe surface."

The shape of the violation we're guarding against: a well-meaning refactor that
adds a `narrowed_domain=None` kwarg to forced_edge_audit so a generator can pass
its narrowing claim and "skip" probe points outside the narrowing. That refactor
silently turns producer-claim into a probe-surface constraint (state-2: documented
but enforced as a trust input — the `feedback_document_vs_enforce.md` class at the
F6 layer). The producer would control the probe surface; attach a false narrowing
-> evade the boundary probe -> an overflow/UB sample is admitted because it CLAIMED
to be narrowed. Fail-open class.

This test pins the I-3 contract at the signature level so the violation is caught
at PR-review time (test failure), not at production-time (silent admit bypass)."""

import inspect

from src.verification.forced_edge_audit import forced_edge_audit


# Any kwarg name that would let producer narrowing shape what F6 probes. Add to
# this list any future variants someone might propose; the test makes proposing
# them a deliberate act with visible test-update.
_FORBIDDEN_PRODUCER_CLAIM_PARAMS = frozenset({
    "narrowed_domain",
    "narrow_domain",
    "narrowing_claim",
    "narrowing",
    "domain_narrowing",
    "allowed_range",
    "allowed_domain",
    "input_bound",
    "input_bounds",
    "spec_evidence_claim",
    "producer_claim",
    "producer_narrowing",
})


def test_forced_edge_audit_signature_has_no_producer_claim_param():
    """I-3 binding: the producer's narrowing claim must NOT be an input to F6's
    probe surface. The narrowing lives ONLY in spec_evidence.producer_claim and
    is consumed POST-fact by spec_evidence_judge — never pre-probe by F6."""
    sig = inspect.signature(forced_edge_audit)
    params = set(sig.parameters.keys())
    found = params & _FORBIDDEN_PRODUCER_CLAIM_PARAMS
    assert not found, (
        f"forced_edge_audit signature gained a producer-claim parameter: {found}. "
        f"This violates I-3 binding (gen-PR iter-1, spec.md §3.2): F6's probe "
        f"surface must NEVER depend on producer narrowing. Move the narrowing "
        f"data to spec_evidence.producer_claim (additive Phase-2 schema field "
        f"the judge IGNORES for verdict and the divergence-counter READS) "
        f"and consume it POST-fact, not pre-probe."
    )


def test_forced_edge_audit_documented_parameters_only():
    """The currently-contracted signature (as of design-of-record approval):
    `forced_edge_audit(code, signature=None, verifier=None, active_code=None)`.
    ``active_code`` is the compiler-owned semantic view and cannot carry a
    producer narrowing claim. New params should
    either be reviewed against I-3 (no producer-claim-shaping) or land with an
    update to _FORBIDDEN_PRODUCER_CLAIM_PARAMS naming the new family of param
    names to forbid going forward."""
    sig = inspect.signature(forced_edge_audit)
    params = list(sig.parameters.keys())
    # The pinned contract names this exact set; a deliberate addition should
    # update the assertion to keep the contract surface visible at PR-review.
    assert params == ["code", "signature", "verifier", "active_code"], (
        f"forced_edge_audit signature changed from the I-3-design-of-record shape: "
        f"{params}. If the addition is intentional and not a producer-claim-shaping "
        f"param, update this test alongside the change so the contract surface is "
        f"reviewed deliberately (not absorbed silently)."
    )
