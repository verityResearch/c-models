"""TestEntry — the canonical shape for a single (input, expected) test case + provenance.

Lands as the shared schema across:
  - Axis A (multi-test discriminating suites): families emit ``tests: list[TestEntry]``
    of positive entries; admit gate routes the union through the S1 floor
  - Axis B (contrastive negatives, iter-2): same dataclass with ``polarity="negative"``
    + ``spec_failure_mode`` set; by-construction parity-check (sp's contract) requires
    each negative round-trip through admit_c_quad with admitted==False before emit
  - Axis D (spec_evidence Phase-2): tests carry the per-test discrimination reason that
    the trace-from-field renderer turns into <thought> derivation

Backward compat: families that have not been upgraded to emit ``tests`` continue to
return the existing quadruplet ``{instruction, reasoning, code, testbench, topic}``;
the generator auto-derives a single positive TestEntry from the testbench at admit
time (until the family is upgraded). The S1 floor's single-test semantics are
preserved exactly — multi-test is a tightening of discrimination signal, not a new
admit path (per the lead-ratified discrimination-floor contract; spec.md §2.2).

Storage gates (enforced at converter + verify time, iter-1 implementation):
  - ``data/verified/dataset.json`` admits only ``polarity=="positive"`` rows
  - ``data/verified/preference_pairs.jsonl`` admits chosen+rejected pairs where
    chosen.verified_admitted is True and rejected.verified_admitted is False
  - converter.py refuses (raises) on ``polarity=="negative"`` rows in dataset.json

See docs/roadmap/tracks/gen_pr_iter_1_20260628/spec.md §1 for the binding contract."""

from dataclasses import dataclass, field, asdict
from typing import Any, ClassVar, Literal, Optional

# Polarity flag distinguishes Axis A's positive discriminating tests (the default)
# from Axis B's contrastive negatives (iter-2). One schema, polarity-tagged, so the
# A-side test entry shape is the B-side proto-negative shape (lead's Constraint 2 +
# c-strict's extension); B becomes a cheap follow-on instead of a re-design.
Polarity = Literal["positive", "negative"]


@dataclass(frozen=True)
class TestEntry:
    # pytest's default collection scoops classes prefixed `Test`; this is a dataclass,
    # not a unit-test class. ClassVar tells the dataclass machinery this isn't a field,
    # and the `__test__ = False` marker tells pytest to skip it at collection time.
    __test__: ClassVar[bool] = False

    """A single (input, expected_output) test case + provenance + polarity.

    Fields:
      input: the test input. Tuple/dict for multi-arg signatures; scalar otherwise.
      expected: the spec output for a positive input or the deterministic buggy
                output for an ordinary negative. Per D-20260808-04, a
                ``signed_overflow`` negative instead carries
                ``{"failure_kind":"signed_overflow"}`` because UB has no
                standards-defined numeric result.
      discriminates_because: short structured tag naming WHY this test discriminates,
                consumed by the deterministic trace renderer (Axis D §3.4) to build
                the <thought> derivation. Examples: ``"boundary:n=INT_MAX-1"``,
                ``"interior:n=42"``, ``"edge:empty_array"``, ``"adversarial:n=0_with_signed_overflow_proxy"``.
      polarity: "positive" (default; Axis A) or "negative" (Axis B iter-2; requires
                spec_failure_mode + verified_admitted=False stamp).
      spec_failure_mode: REQUIRED when polarity=="negative"; names the intended bug
                class so the B-side audit can verify the negative actually exhibits
                that failure. Examples: ``"off_by_one"`` / ``"type_unsafe_cast"`` /
                ``"missing_bounds_check"`` / ``"signed_overflow"``.
      verified_admitted: populated post admit_c_quad round-trip; positives MUST be
                True (gate accepted), negatives MUST be False (gate rejected). The
                by-construction stamp sp's contract requires before either is usable.
                Left None until the round-trip lands (raw / pre-verification state).
      code: OPTIONAL; populated only for polarity=="negative" entries. Carries the
                BUGGY C-source string the mutation_library produced (paired with the
                mutated oracle result or sanitizer failure marker). Consumer-side preference-pair
                wiring (lead's lane) reads this as the DPO `rejected` code-response.
                Positives reuse the sample's correct code at the consumer seam and
                MUST NOT carry a `code` field (validated). Phase 1b iter-2 binding
                per c-models lead's mutate_code contract approval T16:30Z.
    """
    input: Any
    expected: Any
    discriminates_because: str
    polarity: Polarity = "positive"
    spec_failure_mode: Optional[str] = None
    verified_admitted: Optional[bool] = None
    code: Optional[str] = None

    def __post_init__(self) -> None:
        # spec_failure_mode is REQUIRED for negatives; sp's by-construction contract
        # would catch a "claimed wrong" sample with no named failure mode at audit
        # time anyway, but the field-level constraint is cheaper + closer to the
        # bug. Positives must NOT carry one (no failure mode to name).
        if self.polarity == "negative" and not self.spec_failure_mode:
            raise ValueError(
                "TestEntry: polarity='negative' requires spec_failure_mode "
                "naming the intended bug class (e.g. 'off_by_one'); a negative "
                "with no named failure mode is indistinguishable from a positive "
                "and would silently corrupt the chosen/rejected partition."
            )
        if self.polarity == "positive" and self.spec_failure_mode is not None:
            raise ValueError(
                f"TestEntry: polarity='positive' must not carry spec_failure_mode "
                f"(got {self.spec_failure_mode!r}); positives are the spec-correct "
                f"behavior, not a labeled bug."
            )
        # Phase 1b binding (per c-models lead's mutate_code contract T16:30Z):
        # `code` is OPTIONAL on the dataclass but semantically restricted to
        # negatives. A positive carrying `code` would either (a) duplicate the
        # sample's correct code at the wrong layer or (b) silently corrupt the
        # rejected-side consumer wiring (which reads negative['code'] as the
        # DPO rejected payload). Reject at the field-level to keep the layer
        # boundaries honest.
        if self.polarity == "positive" and self.code is not None:
            raise ValueError(
                f"TestEntry: polarity='positive' must not carry `code` "
                f"(positives reuse the sample's correct code at the consumer "
                f"seam; carrying it on the entry would either duplicate the "
                f"sample's code at the wrong layer or silently confuse the "
                f"chosen/rejected partition)."
            )

    def to_dict(self) -> dict:
        """JSONL-serializable form. Stable field order (polarity-first after the
        load-bearing input/expected) so dataset diffs read cleanly."""
        return asdict(self)


def from_dict(d: dict) -> TestEntry:
    """Inverse of ``TestEntry.to_dict``. Tolerates legacy rows (missing polarity ->
    default 'positive'; missing code -> None); validates the polarity/spec_failure_mode
    coupling + polarity/code coupling via ``TestEntry.__post_init__``."""
    return TestEntry(
        input=d["input"],
        expected=d["expected"],
        discriminates_because=d["discriminates_because"],
        polarity=d.get("polarity", "positive"),
        spec_failure_mode=d.get("spec_failure_mode"),
        verified_admitted=d.get("verified_admitted"),
        code=d.get("code"),
    )


def stamp_verified(entry: TestEntry, admitted: bool) -> TestEntry:
    """Return a new TestEntry with ``verified_admitted`` set from an admit_c_quad
    round-trip. Used by the producer-side B contract: positives keep True; negatives
    keep False; a polarity-vs-admitted mismatch raises (a "claimed wrong" sample that
    was admitted means either the failure_mode label is wrong OR the discrimination
    floor missed the catch — either way, contract violation, not silent acceptance)."""
    if entry.polarity == "positive" and admitted is False:
        raise ValueError(
            f"TestEntry: polarity='positive' but admit_c_quad rejected; "
            f"discrimination floor failed on a spec-correct case (input={entry.input!r}, "
            f"expected={entry.expected!r}). Investigate before emitting."
        )
    if entry.polarity == "negative" and admitted is True:
        raise ValueError(
            f"TestEntry: polarity='negative' with spec_failure_mode={entry.spec_failure_mode!r} "
            f"but admit_c_quad ADMITTED; the discrimination floor missed the bug "
            f"OR the failure_mode label is wrong (input={entry.input!r}). Either "
            f"way, do not emit as a contrastive negative — the chosen/rejected "
            f"partition would silently classify a real bug as the chosen response."
        )
    return TestEntry(
        input=entry.input,
        expected=entry.expected,
        discriminates_because=entry.discriminates_because,
        polarity=entry.polarity,
        spec_failure_mode=entry.spec_failure_mode,
        verified_admitted=admitted,
        code=entry.code,
    )
