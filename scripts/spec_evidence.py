"""Producer-side spec_evidence builder — axis D Phase-2 (gen-PR iter-1).

Phase-1 (spec_evidence_judge.py + converter persistence at c58aced) attached
spec_evidence to samples REACTIVELY: when F6 fired on a quarantined sample, the
judge produced a `{task_justified, evidence, verdict, errors}` record that the
converter persisted via the H6 chain. Phase-2 makes this PROACTIVE — the
producer (family code) builds spec_evidence at sample-construction time so the
sample carries narrowing justification BEFORE F6 ever probes it.

Per c-strict's binding recommendation (gen-PR Phase 1b vantage, 2026-06-28
thread 7fee55f9 §2a): REUSE Phase-1's verdict shape VERBATIM (additive-only).
The converter persistence keeps working unchanged; spec_evidence_judge consumes
the same shape; zero contract churn. If Phase-2 needs producer intent (it does),
add it as an ADDITIVE OPTIONAL field (`producer_claim`) the judge IGNORES for
its verdict but the divergence-counter (forced_edge_audit) READS — never
fork/replace the verdict shape.

Per sp's binding F6 invariant (gen-PR Phase 1b vantage, 2026-06-28; spec.md §3.2):
producer_claim is data ONLY for post-fact judge consumption + divergence
detection. F6's probe surface stays INDEPENDENT of any producer narrowing —
the asymmetric-trust-slide guard. This module produces the producer_claim;
forced_edge_audit must never accept it as a probe-surface input (pinned by
test_f6_signature_contract.py at a01c787).

Per c-strict's I-2 binding (trace-from-field SSOT, spec.md §3.4): the family
should build spec_evidence FIRST, then use trace_renderer.render_thought_from_spec_evidence
to produce the <thought> derivation — never author the trace independently of
this field. This module is the SSOT source the renderer consumes."""

from dataclasses import dataclass
from typing import List, Literal, Optional, TypedDict


# Verdict literal mirrors spec_evidence_judge's verdict-value contract exactly.
# The "inconclusive" value is what the judge's _INCONCLUSIVE_SHAPE uses for
# fail-closed exits; producer-side builders should generally not emit it (let
# the judge produce it under failure), but the shape supports it for round-trip
# completeness.
Verdict = Literal["admit", "reject", "inconclusive"]


class ProducerClaim(TypedDict, total=False):
    """Producer-side narrowing claim attached to spec_evidence.

    type: kind of claim. Currently only "domain_narrowing" is meaningful; future
          claim types (e.g. "monotonicity_assertion", "bounded_loop_count") would
          extend this without breaking Phase-1 consumers (judge ignores the
          field regardless of type).
    bound: human-readable + machine-parseable bound (e.g. "n <= 46340"). The
           divergence-counter parses this when comparing producer claim against
           F6's actual probe finding.
    rationale: short text the trace_renderer cites in the <thought> derivation
               (e.g. "INT_MAX/sqrt(2) ceiling: above this, n*n overflows int32").
    """
    type: str
    bound: str
    rationale: str


class SpecEvidence(TypedDict, total=False):
    """Phase-1 verdict shape (verbatim) + Phase-2 additive producer_claim.

    The first 4 fields ARE Phase-1 — name + type stability is contract-load-bearing
    (spec_evidence_judge consumes them; converter persists them via H6). The
    optional producer_claim is the only Phase-2 addition; absence means the sample
    carries no producer narrowing (the common case for samples whose domain is
    spec-explicit or fully type-bounded)."""
    task_justified: bool
    evidence: List[str]
    verdict: Verdict
    errors: List[str]
    producer_claim: ProducerClaim


def build(
    *,
    task_justified: bool,
    evidence: List[str],
    verdict: Verdict = "admit",
    errors: Optional[List[str]] = None,
    producer_claim: Optional[ProducerClaim] = None,
) -> SpecEvidence:
    """Build a Phase-2 spec_evidence record from producer-side inputs.

    Keyword-only by design — positional callers would couple to argument order
    that's likely to evolve; named callers stay stable across field additions.

    Constraints (pinned by tests):
      * evidence MUST be a non-empty list of non-empty strings when task_justified
        is True — an admit verdict with no evidence is malformed (the judge would
        treat it as inconclusive, and the producer-side discipline catches it
        closer to the bug)
      * verdict must be one of the Phase-1-contracted values
      * producer_claim, when present, must carry all three fields (type/bound/
        rationale) — partial claims are malformed (the divergence-counter can't
        compare a claim with no bound)
    """
    if verdict not in ("admit", "reject", "inconclusive"):
        raise ValueError(
            f"spec_evidence.build: verdict must be 'admit'/'reject'/'inconclusive' "
            f"(Phase-1 contract); got {verdict!r}"
        )
    if task_justified and not evidence:
        raise ValueError(
            "spec_evidence.build: task_justified=True with empty evidence is "
            "malformed — the judge would treat it as inconclusive. Provide at "
            "least one evidence string OR set task_justified=False (which means "
            "the producer is signaling no positive justification, which is fine)."
        )
    for i, e in enumerate(evidence or []):
        if not isinstance(e, str) or not e.strip():
            raise ValueError(
                f"spec_evidence.build: evidence[{i}] must be a non-empty string; "
                f"got {e!r}"
            )
    if producer_claim is not None:
        for required in ("type", "bound", "rationale"):
            if not producer_claim.get(required):
                raise ValueError(
                    f"spec_evidence.build: producer_claim missing required "
                    f"field {required!r}: {producer_claim!r}. Partial claims "
                    f"break the divergence-counter (forced_edge_audit) which "
                    f"compares the producer's bound against F6's probe finding."
                )

    out: SpecEvidence = {
        "task_justified": bool(task_justified),
        "evidence": list(evidence),
        "verdict": verdict,
        "errors": list(errors or []),
    }
    if producer_claim is not None:
        out["producer_claim"] = dict(producer_claim)  # defensive copy
    return out


def with_producer_claim(
    spec_evidence: SpecEvidence,
    *,
    type: str,
    bound: str,
    rationale: str,
) -> SpecEvidence:
    """Return a new spec_evidence with the producer_claim attached. Used by
    families that build the Phase-1-shape record first and decide narrowing
    separately. Immutable update (dict copy) so the original is not mutated."""
    if not type or not bound or not rationale:
        raise ValueError(
            f"with_producer_claim: type/bound/rationale all required and non-empty; "
            f"got type={type!r}, bound={bound!r}, rationale={rationale!r}"
        )
    new = dict(spec_evidence)
    new["producer_claim"] = {"type": type, "bound": bound, "rationale": rationale}
    return new


def is_phase1_compatible(spec_evidence: SpecEvidence) -> bool:
    """True iff the record carries the 4 Phase-1 fields with correct types.
    The optional producer_claim is ignored — its presence/absence is not a
    compatibility concern (Phase-1 consumers just don't see the extra field)."""
    required_fields = ("task_justified", "evidence", "verdict", "errors")
    return (
        all(f in spec_evidence for f in required_fields)
        and isinstance(spec_evidence["task_justified"], bool)
        and isinstance(spec_evidence["evidence"], list)
        and spec_evidence["verdict"] in ("admit", "reject", "inconclusive")
        and isinstance(spec_evidence["errors"], list)
    )
