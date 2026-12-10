"""trace_renderer — deterministic spec_evidence + tests → <think> formatter.

This module IS the I-2 binding (gen-PR iter-1 spec.md §3.4; c-strict's
trace-from-field SSOT, binding):

  The spec_evidence FIELD is the single source of truth (judge consumes it,
  audit-trail records it). The <thought> derivation MUST be RENDERED FROM the
  field via THIS deterministic formatter — never authored independently by the
  family or the trace would drift from the verified field (trace claims X,
  field records Y), and the model would learn a derivation INCONSISTENT with
  the gate's verdict → CoT-soundness leak.

The formatter is deterministic: given the same (spec_evidence, tests) inputs,
the output bytes are byte-identical across runs. No randomness, no I/O, no
time, no host-state — pure function. Test pin (test_trace_renderer.py) asserts
the byte-identity invariant.

Per c-strict's binding §1b: ONE reasoning block per sample, internally
structured, NOT N blocks. The model learned "think-once-then-answer"; N blocks
muddy the structure and waste token budget (2 marker tokens vs 2N).

Per spec.md §3.5: testbench SOURCE stays in verification metadata, NOT in the
trace. The renderer cites the per-test discriminates_because + (input, expected)
— but NEVER the testbench's C code (which would teach the model to reproduce
testbench boilerplate, the wrong objective)."""

from typing import Any, List, Optional, Sequence


CANONICAL_OPEN_TAG = "<think>"
CANONICAL_CLOSE_TAG = "</think>"

# spec_evidence + TestEntry are dict-shaped at this point in the pipeline (the
# family has already produced them; the dataclass-class would couple downstream
# consumers unnecessarily). Renderer signature is shape-based to keep the
# rendering path dataclass-import-free.


def render_thought(
    spec_evidence: Optional[dict],
    tests: Optional[Sequence[dict]],
    *,
    open_tag: str = CANONICAL_OPEN_TAG,
    close_tag: str = CANONICAL_CLOSE_TAG,
) -> str:
    """Render a deterministic canonical reasoning block from spec_evidence
    + per-test TestEntry dicts. Returns the full marker-wrapped block.

    Both spec_evidence and tests are tolerated as None / empty — a sample with
    no spec_evidence and no tests gets a minimal "(no producer reasoning
    field)" body so the markers are still emitted (consumer sees the contract
    is intact, even when the producer had nothing to say).

    Per spec.md §3.5: the format is fixed (single block, structured-body); the
    open/close tag params let tests + future renderers override the markers
    without redefining the body discipline.
    """
    lines: List[str] = []
    lines.append(open_tag)
    if spec_evidence:
        lines.extend(_render_spec_evidence_body(spec_evidence))
    if tests:
        if spec_evidence:
            lines.append("")  # blank between sections for readability
        lines.extend(_render_tests_body(tests))
    if not spec_evidence and not tests:
        lines.append("(no producer reasoning field attached to this sample)")
    lines.append(close_tag)
    return "\n".join(lines)


def _render_spec_evidence_body(se: dict) -> List[str]:
    """Render the spec_evidence half of the <thought>. Order is stable (verdict
    → evidence list → optional producer_claim) so byte-identity holds across
    runs given the same input."""
    out: List[str] = []
    verdict = se.get("verdict", "inconclusive")
    task_justified = se.get("task_justified", False)
    out.append(f"Spec evidence verdict: {verdict} (task_justified={task_justified}).")

    evidence = se.get("evidence") or []
    if evidence:
        # Stable enumeration so the trace's evidence ordering matches the
        # field's list-order exactly; preserves the SSOT invariant.
        out.append("Evidence:")
        for i, item in enumerate(evidence, start=1):
            out.append(f"  {i}. {item}")

    claim = se.get("producer_claim")
    if claim:
        # producer_claim is a TypedDict carrying type/bound/rationale; cite all
        # three deterministically so the divergence-counter's downstream parse
        # of the bound + the model's exposure to the rationale stay aligned.
        claim_type = claim.get("type", "")
        bound = claim.get("bound", "")
        rationale = claim.get("rationale", "")
        out.append(
            f"Producer claim ({claim_type}): bound {bound}. Rationale: {rationale}"
        )
    return out


def _render_tests_body(tests: Sequence[dict]) -> List[str]:
    """Render the per-test discrimination half. Each test gets one line citing
    its (input, expected) + discriminates_because tag. Testbench SOURCE never
    appears — that's verification metadata, not training signal (spec.md §3.5)."""
    out: List[str] = []
    out.append(f"Per-test discrimination ({len(tests)} test{'s' if len(tests) != 1 else ''}):")
    for i, t in enumerate(tests, start=1):
        # Use repr() on input + expected so the trace bytes are stable across
        # Python versions (e.g. {1: 'a'} vs {'a': 1} dict ordering); repr()
        # gives a canonical form. polarity != 'positive' is rare in A samples
        # (B's negatives land in a different storage gate per sp's contract),
        # but the renderer surfaces it if present so the trace is honest.
        polarity = t.get("polarity", "positive")
        polarity_tag = "" if polarity == "positive" else f" [polarity={polarity}]"
        inp = repr(t.get("input"))
        exp = repr(t.get("expected"))
        why = t.get("discriminates_because", "(no discrimination tag)")
        out.append(f"  {i}. input={inp} → expected={exp}{polarity_tag}; {why}")
    return out


def assert_deterministic(
    spec_evidence: Optional[dict],
    tests: Optional[Sequence[dict]],
) -> None:
    """Assert the renderer is deterministic over the given inputs — render
    twice, fail if bytes differ. Used by family-vet harnesses + by I-2 binding
    regression tests; never in production sample-gen flow (per-sample double-
    rendering is wasted cost)."""
    a = render_thought(spec_evidence, tests)
    b = render_thought(spec_evidence, tests)
    if a != b:
        raise AssertionError(
            "trace_renderer.render_thought is not deterministic — two renders of "
            "the same inputs produced different bytes. This breaks the I-2 binding "
            "(trace-from-field SSOT) because the SSOT-anchored derivation must be "
            "reproducible. Investigate iteration order over dict-typed inputs or "
            "any non-determinism the renderer accidentally introduced."
        )
