"""compute_difficulty — SSOT for axis-C (curriculum-graded difficulty) at admission time.

Per iter-3 axis-C spec (3-vantage synthesized; Owner greenlit T22:?Z):

  I-5 (c-strict): difficulty is DERIVED from sample's verified properties at
                  admission (SSOT), NOT a free producer-supplied field.
                  Curriculum-hack guard for sp's reward-hack lane.
  I-6 (sp):       multi-signal derivation with orthogonality verification at
                  family-vet (correlation matrix on cohort).
  I-4 (lead):     difficulty = training-CONTROL channel, never CONTENT channel.
                  Touches loss/sampler/scheduler only; never enters rendered text.

This module is the only path to a difficulty stamp. The 4 signals it derives
(discrimination_conclusiveness, misra_rule_count, signature_complexity,
composition_depth) are independently observable from the sample's structural
properties. Sample-fixed (not model-derived) by construction.

Signal-weight assignment defaults to EQUAL across the 4 signals pending
sp's orthogonality verification (Phase 1c). If verification flags any pair
as |corr|>0.7, signals should be re-weighted to treat the correlated pair
as one signal (effective N<4 instead of nominal 4).

Per spec.md §2.1, the DifficultyStamp shape:

  {scalar: float [0,1], signals: dict[str, float [0,1]], confidence: float [0,1]}

Where confidence = 1 - variance(normalized_signals); high when signals agree,
low when they scatter. **Confidence is RESERVED metadata, NOT yet consumed by
the trainer** (codex F5 T06:30Z catch; lead relay): the SFT/DPO wiring (gem_
pipeline load_preference_pairs + load_jsonl_data) reads ONLY `difficulty.
scalar` into PreferenceBatch.difficulty + SFTBatch.difficulty. Confidence is
computed + persisted as audit/future-weighting metadata; using it as a
per-sample discount factor (sp Q2's original framing) would be a NEW consumer
feature requiring a design decision (where in the loss? interacts with
alpha_diff?). Reserved for future use.
"""
from __future__ import annotations

import math
import re
import statistics
import warnings
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Mapping, Optional


# Per c-strict T00:14Z MED rewrite (agent queue #1; Phase 4 RUN-gate) +
# lead T13:45Z MISRA POC-DEPRECATE call: the 4 signals were equal-weighted
# pre-rewrite; the rewrite hardens 3 core signals via verifier-bounded
# derivation and POC-DEPRECATES misra_rule_count (weight=0.0).
#
# Lead's rationale for MISRA POC-deprecate (T13:45Z):
#   1. MISRA-rule-count measures SAFETY/STYLE compliance, not difficulty —
#      correlation misra→difficulty unestablished + Phase 4 is about to
#      measure whether the aggregate predicts anything. Hardening an
#      unvalidated sub-signal pre-measurement is build-before-measure
#      anti-pattern.
#   2. Most expensive (2-4h + cppcheck binary dependency + per-sample runs).
#   3. The 3 core signals (discrimination / signature / composition) suffice
#      to harden compute_difficulty for the Phase 4 RUN.
#   4. Named-residual with empirical trigger: revisit cppcheck-integration
#      IF Phase 4 A/B shows difficulty-DRO helps AND more bucket discrimination
#      is wanted. Same #18 (b)-named-residuals-with-empirical-triggers
#      pattern used for the English (b)-cycle.
#
# Weight invariant: 0.34 + 0.33 + 0.33 + 0.0 + 0.0 = 1.0 exact (sums under the
# 1e-6 validation tolerance). The two weight-0 signals (misra_rule_count, and the
# Strategy-2 discrimination_strength added 2026-06-29) leave their derivers
# registered (back-compat / explicit-opt-in for operators who weight them) but
# contribute 0 to the aggregate scalar under defaults. To run the Strategy-2
# difficulty axis, stamp with {discrimination_strength: 1.0, others: 0.0}.
DEFAULT_SIGNAL_WEIGHTS: Mapping[str, float] = {
    "discrimination_conclusiveness": 0.34,  # verifier-bounded post c-strict MED (gate-verdict-derived)
    "signature_complexity":          0.33,  # structural-property-based (code-parsed)
    "composition_depth":             0.33,  # structural-CLAIM / corpus-provenance-trusted (per spec §10.3; lead T15:15Z honest-relabel)
    "misra_rule_count":              0.0,   # POC-DEPRECATED per lead T13:45Z
    "discrimination_strength":       0.0,   # Strategy-2 axis (spec §8); 0 in defaults — set explicitly to weight it
    "mutation_kill_rate":            0.0,   # strong axis (spec §9); 0 in defaults — set explicitly to weight it
}


# --- Internal helpers: normalize sample-or-quad input ----------------------- #
# Per c-strict T00:14Z MED rewrite: derivers now accept full sample dicts so
# discrimination_conclusiveness can consume sample['verification']['discrimination']
# (propagated via carry_spec_markers extension at 2cbe646). Back-compat
# preserved by extracting quad from either shape; existing test paths that
# pass raw quads still work.


def _quad_from(sample_or_quad: Any) -> Mapping:
    """Extract quadruplet dict from either a full sample (with 'quadruplet' key)
    or a raw quad dict. Back-compat: pre-rewrite derivers took raw quad."""
    if isinstance(sample_or_quad, dict) and "quadruplet" in sample_or_quad:
        return sample_or_quad["quadruplet"]
    return sample_or_quad if isinstance(sample_or_quad, dict) else {}


def _verification_from(sample_or_quad: Any) -> Mapping:
    """Extract verification dict from a sample. Returns empty dict when sample
    is a raw quad (no verification context) — derivers fall back to POC heuristics."""
    if isinstance(sample_or_quad, dict) and "verification" in sample_or_quad:
        ver = sample_or_quad.get("verification")
        return ver if isinstance(ver, dict) else {}
    return {}


@dataclass(frozen=True)
class DifficultyStamp:
    """Per spec.md §1.1 — sample-level difficulty metadata.

    Lives at sample-level (sibling to quadruplet/verification/negatives);
    per c-strict Q2, NOT per-TestEntry. Per I-4, NEVER enters rendered text."""
    scalar: float                          # [0, 1] — primary trainer input
    signals: Mapping[str, float] = field(default_factory=dict)  # per-signal raw values
    confidence: float = 1.0                # [0, 1] — per-signal agreement

    def to_dict(self) -> dict:
        """JSONL-serializable form for sample dict."""
        return asdict(self)


# --- Signal derivers (each normalizes to [0, 1]) ---------------------------- #

# Regex to find `assert(<call>(<args>) == <expected>);` in testbench.
_ASSERT_EQ_RE = re.compile(r"assert\([^=]+==\s*(-?\d+)\s*\)")


def _signal_discrimination_conclusiveness(sample_or_quad: Any) -> float:
    """Higher = testbench more discriminating (more distinct expected values).

    Per c-strict T00:14Z MED rewrite (Phase 4 RUN-gate; agent queue #1):
    verifier-bounded derivation when verification.discrimination is available;
    fall back to POC testbench-parse heuristic otherwise.

    The hardened path consumes the verify_testbench_discriminates probe result
    produced at admission (engine.py:825) + persisted via carry_spec_markers
    extension at 2cbe646 (sp T04:27Z 26th-pass NEW HIGH closure):
      - conclusive + discriminates → 1.0 (probe PROVED discrimination)
      - conclusive + not discriminates → 0.0 (probe PROVED non-discrimination;
        wouldn't appear in admitted samples but defensive)
      - not conclusive → 0.5 (inconclusive — moderate signal; the probe
        couldn't refute or confirm; matches the inadequate=False branch
        upstream at engine.py:826)

    Back-compat fallback (POC, pre-2cbe646 / pre-MED samples without
    verification.discrimination): distinct_expected_count / assert_count
    parsed from testbench string. A testbench with 5 assertions whose
    expecteds are all distinct → 1.0; all same → 0.2.
    """
    # Hardened path: verifier-bounded result via carried discrimination
    ver = _verification_from(sample_or_quad)
    disc = ver.get("discrimination") if isinstance(ver, dict) else None
    if isinstance(disc, dict):
        # Per codex T01:00Z via lead T01:00Z relay: strict-bool discrimination
        # contract. Pre-fix `bool(disc.get(...))` coerced "false"/"0"/non-empty
        # strings to True → max discrimination score for a persisted "false"
        # discriminates flag. Codex probe: {'conclusive':'false',
        # 'discriminates':'false'} → 1.0. Same contract as reward.py 7702565
        # `disc is True` strict-bool + gem grpo_step/run_grpo strict-bool;
        # compute_difficulty is the THIRD site of the strict-bool contract.
        # Treat malformed (non-real-bool) as ABSENT → fall through to
        # back-compat heuristic per "treat malformed as absent + warn".
        raw_conclusive = disc.get("conclusive")
        raw_discriminates = disc.get("discriminates")
        if isinstance(raw_conclusive, bool) and isinstance(raw_discriminates, bool):
            if raw_conclusive:
                return 1.0 if raw_discriminates else 0.0
            return 0.5  # inconclusive → moderate signal
        # Malformed discrimination flags (non-bool) → treat as absent;
        # fall through to back-compat heuristic below.

    # Back-compat fallback: POC testbench-parse heuristic
    quad = _quad_from(sample_or_quad)
    testbench = quad.get("testbench", "") or ""
    expecteds = _ASSERT_EQ_RE.findall(testbench)
    if not expecteds:
        return 0.0
    distinct = len(set(expecteds))
    return min(1.0, distinct / len(expecteds))


def _signal_discrimination_strength(sample_or_quad: Any) -> float:
    """Higher = the testbench pins MORE distinct outputs (more discriminating).

    Strategy 2 (iter-3 axis-C; spec §8 of docs/roadmap/tracks/iter_3_c_corpus_diversity_20260629):
    the GATE-EMITTED graded discrimination axis. Reads verification.discrimination_strength — the
    count of distinct expected outputs the gate counted at admission (engine.py admit_c_quad, where
    the testbench is verified). This is the UN-COLLAPSED form of discrimination_conclusiveness's
    binary verdict: admission fail-closes on < 2 distinct (the floor); the count ABOVE the floor is
    the gradient — difficulty living in the gate's null space. Oracle-GROUNDED but producer-SHAPED
    (the producer chooses how many points to pin) → non-adversarial-sufficient MIDDLE grade per
    spec §8; NOT a strong gate-fixed-mutant score (that is the deferred adversarial upgrade).

    Normalization: min(count, 10) / 10 — count-aligned (one 0.1 band per distinct-output count), so
    sp's count-aligned P3 bucket edges (= the DRO edges, spec §4) sit between adjacent counts.
    Admitted floor 2 → 0.2.

    Back-compat (POC): when verification.discrimination_strength is absent (legacy / unstamped / raw
    quad), parse the distinct expected-output count from the testbench directly. That parse is
    PRODUCER-CLAIMABLE (no admission grounding) — the gate-emitted path is the sound one; this
    fallback keeps old samples scoring rather than dropping to 0. Strict-value contract: a non-int
    (or bool, an int subclass that is NOT a valid count) discrimination_strength is treated as
    ABSENT → fall through to the parse, same discipline as discrimination_conclusiveness.
    """
    ver = _verification_from(sample_or_quad)
    n = ver.get("discrimination_strength") if isinstance(ver, dict) else None
    if isinstance(n, bool):
        n = None
    if isinstance(n, int) and n >= 0:
        return min(n, 10) / 10.0
    # Back-compat POC fallback: parse distinct expected outputs from the testbench string.
    quad = _quad_from(sample_or_quad)
    testbench = quad.get("testbench", "") or ""
    distinct = set(_ASSERT_EQ_RE.findall(testbench))
    return min(len(distinct), 10) / 10.0


# Heuristic risky-pattern set for MISRA-rule-count proxy (POC scope).
# Each match contributes to the risk-density signal; normalized by line count.
# Future rigorous implementation would parse actual MISRA static-analysis output.
_RISKY_PATTERNS = [
    (re.compile(r"\bsizeof\s*\("),           "MISRA-12.x sizeof-of-side-effect risk"),
    (re.compile(r"\*\w+\s*="),                "MISRA-18.x pointer-deref-write risk"),
    (re.compile(r"\(int\s*\)\s*\("),          "MISRA-10.x explicit cast risk"),
    (re.compile(r"\bmalloc\s*\("),            "MISRA-21.x dynamic-allocation"),
    (re.compile(r"\bfree\s*\("),              "MISRA-21.x dynamic-allocation"),
    (re.compile(r"<<|>>"),                    "MISRA-12.x shift-operator-on-signed risk"),
    (re.compile(r"\bgoto\b"),                 "MISRA-15.x goto"),
    (re.compile(r"\bunion\b"),                "MISRA-19.x union"),
]


def _signal_misra_rule_count(sample_or_quad: Any) -> float:
    """POC-DEPRECATED per lead T13:45Z MISRA disposition routing (c-strict
    T00:14Z MED rewrite). Default weight is 0.0 — this signal contributes
    nothing to the aggregate scalar under DEFAULT_SIGNAL_WEIGHTS. Deriver
    kept registered for back-compat (operators who explicitly weight it).

    NAMED-RESIDUAL with empirical trigger (#18 pattern): revisit
    cppcheck-integration IF Phase 4 A/B shows difficulty-DRO helps AND
    more bucket discrimination is wanted. Per lead T13:45Z: MISRA-rule-
    count measures SAFETY/STYLE compliance, not difficulty — correlation
    misra→difficulty unestablished. Building unvalidated-sub-signal-
    hardening pre-measurement is build-before-measure anti-pattern.

    The POC heuristic below continues to return values for back-compat;
    its weight in defaults is 0.0 so the value doesn't propagate.

    Higher = more MISRA-rule-relevant risky patterns per line.

    POC heuristic per spec §2.1: counts specific risky patterns + normalizes
    by line count to avoid size confound. Production implementation would
    consume actual MISRA static-analysis output (e.g., from cppcheck).

    Returns: clamp(risky_pattern_count / max(line_count, 1) * scale, 0, 1)
    where scale picked so a "highly risky" code with ~3 risky patterns per
    10 lines maps to ~0.5.
    """
    quad = _quad_from(sample_or_quad)
    code = quad.get("code", "") or ""
    if not code:
        return 0.0
    line_count = max(1, code.count("\n"))
    risky_count = sum(len(p.findall(code)) for p, _ in _RISKY_PATTERNS)
    # Scale so 3 risky / 10 lines ≈ 0.5; clamp to [0, 1]
    return min(1.0, (risky_count / line_count) * (10 / 3) * 0.5)


# Entry function signature complexity heuristic.
# Single scalar int seed → 0.1 (minimal)
# Multi-int args (e.g., int a, int b, int c) → 0.4 (moderate)
# Pointer args (e.g., int *arr, size_t n) → 0.7 (higher)
# Complex return types (struct, etc.) → 0.9 (max in POC scope)
#
# Per codex T16:55Z MED (via lead relay): pre-fix regex `\bint\s+f_\d+` only
# matched composition.engine's `int f_<idx>(...)` convention. Topic families
# emit non-standard entry signatures (e.g., `int count_even_42(const int *a,
# size_t n)`) — pre-fix these silently under-scored to 0.1 fallback, mis-
# bucketing harder samples into easier buckets. Widening: match any entry-
# function signature with an integer return type + identifier, then exclude
# `static`-prefixed (those are helpers, not entry functions).
_ENTRY_FN_SIG_PRIMARY_RE = re.compile(r"\bint\s+f_\d+\s*\(([^)]*)\)")
# Broader pattern: <int-type> <identifier>(...) NOT preceded by `static `.
# Captures: arg-list. Identifier must be an alnum word boundary (excludes
# patterns where `int` is the variable type not return type — e.g.
# `int x = foo()` won't match because the regex requires `<word>\s*\(`).
_ENTRY_FN_SIG_BROAD_RE = re.compile(
    r"(?<!static\s)\b(?:unsigned\s+|signed\s+)?(?:int|long|short)\s+(\w+)\s*\(([^)]*)\)\s*\{"
)


def _signal_signature_complexity(sample_or_quad: Any) -> float:
    """Higher = more complex entry function signature.

    Per c-strict T00:14Z MED rewrite + sp T04:27Z 26th-pass Pass C verification
    + codex T16:55Z MED (lead relay): widened entry-signature detection to
    handle non-`int f_<n>` patterns from topic families (e.g.,
    `int count_even_42(const int *a, size_t n)`). Pre-fix the regex matched
    only composition.engine's `f_<idx>` convention → topic-family entry
    signatures got under-scored to the 0.1 fallback, mis-bucketing harder
    samples into easier buckets.

    Two-tier match:
      1. PRIMARY: composition.engine convention `int f_<digits>(...)` —
         strict regex; explicit + dominant case
      2. BROAD: any `<int-type> <identifier>(...) {` NOT preceded by `static`
         — catches topic-family entries while excluding helpers

    Counts + type-classifies arguments. Single int → low; multi-arg →
    moderate; pointer args → high. STRUCTURAL-CLAIM / PRODUCER-CLAIMABLE
    (honest-relabel per lead T15:15Z, applied to composition_depth — the same
    correction belongs here; agent 2026-06-29, sp + c-models endorsed): parsing
    the function decl is deterministic, but the PRODUCER CHOOSES the signature,
    so a deterministic parse of producer-controlled code is NOT verifier-bounded
    — it is a structural CLAIM the sample makes about itself. Contrast
    discrimination_conclusiveness, which IS verifier-bounded (gate-verdict-
    derived; the producer can't fake it). Acceptable as a difficulty AXIS on the
    non-adversarial gen-side corpus; NOT a soundness gate. Weight 0.0 under
    DEFAULT_SIGNAL_WEIGHTS (Strategy A).
    """
    quad = _quad_from(sample_or_quad)
    code = quad.get("code", "") or ""
    # PRIMARY: composition.engine `int f_<n>(...)` convention
    match = _ENTRY_FN_SIG_PRIMARY_RE.search(code)
    if match:
        args_str = match.group(1).strip()
    else:
        # BROAD: any non-static `<int-type> <identifier>(...) {` — topic-family
        # entries that don't follow the `f_<n>` naming convention. Use the
        # LAST match (entry functions tend to appear at the bottom of code
        # after helpers in topic-family emission patterns).
        broad_matches = list(_ENTRY_FN_SIG_BROAD_RE.finditer(code))
        if broad_matches:
            args_str = broad_matches[-1].group(2).strip()
        else:
            return 0.1  # fallback: assume simple if signature not found
    if not args_str:
        return 0.05  # no-arg signature, simplest
    args = [a.strip() for a in args_str.split(",")]
    arg_count = len(args)
    has_pointer = any("*" in a for a in args)
    has_size_t = any("size_t" in a for a in args)
    has_struct = any("struct" in a for a in args)
    # Base: 0.1 per arg
    score = 0.1 * arg_count
    if has_pointer:
        score += 0.3
    if has_size_t:
        score += 0.1
    if has_struct:
        score += 0.4
    return min(1.0, score)


# Composition depth: cross-verify topic-claim against structural `carry_N`
# markers compose() emits (engine.py:139-150 — `carry_0` through `carry_K`).
# Topic-parse alone was SPOOFABLE (codex T04:42Z MED via sp 28th-pass:
# producer could fake topic="depth-10" with simple code → I-5 violation
# "derive-from-VERIFIED-properties SSOT"). Cross-verify with structural
# carry_N count (which a non-compose producer wouldn't emit) and take MIN —
# anti-spoof by construction: a faked topic with no actual carry_N pattern
# returns LOW; a genuine compose sample with both matching returns HIGH.
_HELPER_FN_RE = re.compile(r"\bstatic\s+\w+\s+\w+\s*\(")
_COMPOSITION_DEPTH_TOPIC_RE = re.compile(r"\bdepth-(\d+)\b")
# Structural marker compose() emits at engine.py:139-150: `carry_0`, `carry_1`,
# ..., `carry_K` declarations. max(N) over `carry_N` matches IS K. Producers
# that don't compose() don't emit this pattern, so a faked depth-K topic
# without the carry_N structure stays at LOW depth.
_COMPOSE_CARRY_RE = re.compile(r"\bcarry_(\d+)\b")


def _signal_composition_depth(sample_or_quad: Any) -> float:
    """Higher = more nested composition / more helper layers.

    HONEST LABEL (per lead T15:15Z reframe + spec §10.3 final-shape;
    supersedes prior "verifier-bounded" framings at d2b6dbe / c0b1c04 / 3d83a18):

    composition_depth is a STRUCTURAL-CLAIM / CORPUS-PROVENANCE-TRUSTED signal.
    Both `topic-K` (parsed from quad["topic"]) AND structural `carry_N` count
    (parsed from quad["code"]) are PRODUCER-CLAIMABLE markers — the code/sample
    asserts these about itself. You CANNOT make a producer-claimable property
    verifier-bounded by cross-verifying more producer-claimable markers.

    Contrast: `discrimination_conclusiveness` IS verifier-bounded because it
    comes from the gate's verdict (which the producer can't fake).

    TRUST BASIS for composition_depth: CORPUS PROVENANCE, not per-sample
    verification. In the current Phase 4 corpus, composition rows come from
    `composition/engine.py:128-159` `compose(idx, k)` which builds "ONE
    VERIFIED-BY-CONSTRUCTION strict-C quadruplet of composition depth k" with
    the topic + carry_N markers both reflecting the same k it built. The
    non-adversarial provenance of this corpus carries the signal trust;
    compute_difficulty CANNOT verify provenance at stamp time + DOESN'T NEED
    to under the current threat model.

    PHASE4_DIFFICULTY_HARDENED OPERATING SEMANTIC for iter-3 axis-C
    (per spec §10.3 decision (B)):

      "trustworthy for the current Phase 4 corpus (internally-generated by
       compose() + admit-gate + family-vet pipeline; non-adversarial)"

      NOT "every signal verifier-bounded per-sample."

    Under this semantic, composition_depth is HARDENED-compliant via
    corpus-provenance trust. Under a stricter semantic (every signal
    verifier-bounded per-sample), composition_depth would need POC-deprecation
    like MISRA — but that's the (A) decision path which we did NOT choose.

    THE CROSS-VERIFY (MIN of topic_K + structural carry_N): DEFENSE-IN-DEPTH
    against TRIVIAL SPOOFS only. NOT verifier-bounded. A producer trying to
    inflate composition_depth would need to emit BOTH a matching topic AND
    the carry_N pattern — friction for accidental contamination, but not
    structurally adversarial-robust. Don't escalate further (no AST call-
    graph; no structured-metadata propagation; no whack-a-mole). The
    cross-verify operates correctly on genuine compose() output + adds
    friction for trivial spoofs — that's the contribution.

    Behavioral shape (kept for back-compat + corpus-provenance-trust paths):
      - Genuine compose sample: topic_K == structural_K → MIN=K, signal high
      - Trivial spoof (matched-claim without compose-internal): structural_K=-1
        → POC fallback (helper-count proxy)
      - Compose with different topic format: structural-only path → carry_N
      - Non-composition sample: POC helper-count fallback

    Named-residual #18 (b)-pattern, per spec §10.3 (revised trigger):
      Gap: adversarial-robust difficulty-stamping
      Trigger: IF Phase 4 corpus becomes mixed-trust (adversarial teacher-
        emitted composition rows; adversarial fine-tuning; multi-source
        aggregation), the corpus-provenance assumption breaks
      Operational bridge until then: corpus-provenance trust + c0b1c04
        defense-in-depth for trivial-spoof friction
      Detection criterion (NOW CODE-ENFORCED per lead T15:45Z + this commit):
        WARN at stamp time when a `depth-K` topic appears WITHOUT the
        structural `carry_N` provenance marker (composition.engine's
        verified-by-construction signature). Closes the policy-vs-enforced
        gap codex flagged at the §10.3 documentation layer.

    EXECUTABLE DETECTION (per lead T15:45Z; closes codex's "detection not
    executable" MED on 89defdc):

    When a sample's topic matches `depth-K` but the code lacks the structural
    `carry_N` markers compose() emits (engine.py:139-150), emit a UserWarning.
    The signal value is still computed via cross-verify / POC fallback
    (behavior unchanged); the warning makes the §10.3 detection criterion
    AUTOMATIC rather than relying on operator monitoring of the admit-chain.

    This is the CHEAP detection lead's framing distinguished from the
    EXPENSIVE structured-metadata stamping path (which remains deferred per
    spec §10.3 named-residual — the heavy path is gated on this cheap
    detection actually firing).
    """
    quad = _quad_from(sample_or_quad)
    code = quad.get("code", "") or ""
    topic = quad.get("topic", "") or ""

    # Structural depth: max N over `carry_N` matches (compose's threading marker)
    carry_matches = _COMPOSE_CARRY_RE.findall(code)
    structural_K = max((int(n) for n in carry_matches), default=-1)

    # Topic depth claim (producer-controlled; can be spoofed)
    topic_match = _COMPOSITION_DEPTH_TOPIC_RE.search(topic)
    topic_K = int(topic_match.group(1)) if topic_match else -1

    # EXECUTABLE DETECTION (lead T15:45Z; closes codex 89defdc MED on
    # documented-but-not-executable §10.3 trigger): WARN when topic claims
    # depth-K but no structural carry_N marker (composition.engine's
    # verified-by-construction signature is absent). Makes the §10.3
    # detection AUTOMATIC at stamp time. Behavior unchanged below; the
    # warn surfaces the trigger to operators.
    if topic_K >= 0 and structural_K < 0:
        warnings.warn(
            f"compute_difficulty: sample claims topic 'depth-{topic_K}' but "
            f"code lacks the structural `carry_N` markers that "
            f"composition.engine.compose() emits (engine.py:139-150) — "
            f"untrusted-composition-source candidate per spec §10.3 "
            f"detection criterion. Signal computed via POC helper-count "
            f"fallback. If this fires repeatedly, the §10.3 named-residual "
            f"adversarial-stamping path becomes operationally necessary.",
            UserWarning, stacklevel=2,
        )

    # Anti-spoof: cross-verify when both present; take MIN
    if topic_K >= 0 and structural_K >= 0:
        verified_K = min(topic_K, structural_K)
        return min(1.0, verified_K / 10.0)
    # Structural-only (no topic match): trust the carry_N count
    if structural_K >= 0:
        return min(1.0, structural_K / 10.0)
    # Back-compat fallback: POC helper-function-count for non-composition samples
    helper_count = len(_HELPER_FN_RE.findall(code))
    return min(1.0, helper_count / 10.0)


# Registry of signal derivers. Each must take a quad dict and return [0, 1].
def _signal_mutation_kill_rate(sample_or_quad: Any) -> float:
    """STRONG axis (iter-3 axis-C; spec §9). Per-sample mutation kill_rate — the fraction of gate-FIXED
    perturbations (collapse-trap targets + MUTATORS) the sample's testbench REJECTS, computed by
    verification/mutation_kill_rate.py. Producer-UNGAMEABLE: the perturbation set is gate-generated, so
    (unlike discrimination_strength's producer-shaped count) the producer cannot move the value by
    choosing testbench inputs. Already normalized to [0,1] (a ratio kills/attempts) — no rescaling.

    Strict-value / back-compat: a bool (int subclass, NOT a valid rate), None, non-numeric, or out-of-range
    value is treated as ABSENT and scores at the 0.0 floor (unstamped / inconclusive samples don't disrupt
    the bucketer), same discipline as the other gate-emitted derivers.
    """
    ver = _verification_from(sample_or_quad)
    val = ver.get("mutation_kill_rate") if isinstance(ver, dict) else None
    if isinstance(val, bool):
        val = None
    if isinstance(val, (int, float)) and 0.0 <= float(val) <= 1.0:
        return float(val)
    return 0.0


SIGNAL_DERIVERS = {
    "discrimination_conclusiveness": _signal_discrimination_conclusiveness,
    "misra_rule_count": _signal_misra_rule_count,
    "signature_complexity": _signal_signature_complexity,
    "composition_depth": _signal_composition_depth,
    "discrimination_strength": _signal_discrimination_strength,
    "mutation_kill_rate": _signal_mutation_kill_rate,
}


def _confidence_from_signal_agreement(signals: Mapping[str, float]) -> float:
    """Per sp Q2: confidence = 1 - variance(normalized_signals).

    High when signals agree (similar values across all 4); low when they
    scatter. **RESERVED audit/future-weighting metadata** (codex F5 T06:30Z
    catch; lead relay): the SFT/DPO consumer wiring reads ONLY difficulty.
    scalar, not confidence. Sp Q2's original "discount factor" framing
    would be a NEW consumer feature requiring a design decision; not
    currently used in any loss or sampler. Reserved for future use.

    Returns: clamp(1 - variance * 4, 0, 1) — scale 4x so a moderate variance
    of 0.25 (signals uniformly spread across [0,1]) gives confidence ~0.
    """
    if not signals:
        return 1.0
    values = list(signals.values())
    # Per sp T07:10Z 42nd-pass Pass E Finding #2 (boundary-validation at
    # function entry): pre-fix accepted NaN/inf signal values silently;
    # `statistics.variance([..., NaN, ...])` returns NaN; downstream
    # consumer receives NaN confidence. Under normal operation derivers
    # clamp to [0,1], but Pass E discipline says validate at boundary:
    # if any signal value is non-finite (deriver bug / future deriver
    # without clamp), defensively return 0.0 confidence rather than
    # propagating NaN. Conservative: low confidence is the right default
    # when signals are unreliable.
    if any(not math.isfinite(v) for v in values):
        return 0.0
    if len(values) < 2:
        return 1.0
    var = statistics.variance(values)
    return max(0.0, min(1.0, 1.0 - var * 4))


def compute_difficulty_from_structure(
    sample: Any,
    *,
    signal_weights: Optional[Mapping[str, float]] = None,
) -> DifficultyStamp:
    """Per I-5: DERIVED from sample's verified properties at admission (SSOT).

    `sample` may be either a full sample dict (containing 'quadruplet') OR a
    quadruplet dict directly. The 4 signals derive from the quadruplet's
    code + testbench; aggregated scalar = weighted sum; confidence derived
    from per-signal agreement.

    Args:
        sample: sample dict (with 'quadruplet' key) OR quadruplet dict directly
        signal_weights: optional override; defaults to equal-weights per spec
            §8 (pending orthogonality verification per sp I-6)

    Returns: DifficultyStamp with scalar ∈ [0,1], signals dict, confidence ∈ [0,1].

    Raises: ValueError if signal_weights don't sum to 1.0, have unknown keys,
    or are missing keys (all known signals must be present; set weight=0.0
    to exclude — per sp T05:04Z 30th-pass NEW MED missing-keys validation).
    """
    # Resolve quad from sample
    if isinstance(sample, dict) and "quadruplet" in sample:
        quad = sample["quadruplet"]
    else:
        quad = sample  # treat as direct quad

    if not isinstance(quad, dict):
        raise ValueError(
            "compute_difficulty_from_structure: sample must be a dict with "
            "'quadruplet' key OR a quadruplet dict directly; got "
            f"{type(quad).__name__}"
        )

    weights = signal_weights if signal_weights is not None else DEFAULT_SIGNAL_WEIGHTS
    # Validate weights — EXCESS + MISSING keys + sum.
    # Per sp T05:04Z 30th-pass NEW MED (Pass B Recorded-vs-Used): pre-fix
    # validation only checked excess keys + sum, NOT missing. A partial-weight
    # dict (e.g., {'discrimination_conclusiveness': 0.5, 'misra_rule_count': 0.5}
    # — sum=1.0, no excess) would bypass validation + fail at aggregation
    # with `KeyError: 'signature_complexity'` instead of an actionable
    # `ValueError` here. The missing-keys check raises at validation time
    # with the same diagnostic shape as the excess-keys check.
    unknown = set(weights) - set(SIGNAL_DERIVERS)
    if unknown:
        raise ValueError(
            f"compute_difficulty_from_structure: unknown signal weight keys: "
            f"{sorted(unknown)}. Known signals: {sorted(SIGNAL_DERIVERS)}"
        )
    missing = set(SIGNAL_DERIVERS) - set(weights)
    if missing:
        raise ValueError(
            f"compute_difficulty_from_structure: missing signal weight keys: "
            f"{sorted(missing)}. All known signals must be present (set "
            f"weight=0.0 to exclude a signal from the aggregate). "
            f"Known signals: {sorted(SIGNAL_DERIVERS)}"
        )
    # Per codex T16:55Z LOW-MED (via lead relay): pre-fix validation accepted
    # boolean + negative weights — `weight=-0.5` or `weight=True` would pass
    # sum-to-1.0 + all-keys-present checks but produce a nonsensical aggregate.
    # Reject explicitly:
    #   - boolean: True/False would pass `isinstance(True, (int, float))` since
    #     bool ⊂ int in Python; nonsensical as a weight; check bool BEFORE the
    #     numeric type-check
    #   - negative: weights are nonnegative by construction (each signal
    #     contributes non-negatively to the aggregate; negative weights would
    #     subtract signal mass, semantically nonsensical for a curriculum-
    #     difficulty score)
    for _name, _w in weights.items():
        if isinstance(_w, bool):
            raise ValueError(
                f"compute_difficulty_from_structure: signal_weights[{_name!r}] "
                f"must be a real number; got bool({_w!r}). Boolean weights are "
                f"a common Python gotcha (bool is a subtype of int); operator "
                f"likely meant 1.0 / 0.0."
            )
        if not isinstance(_w, (int, float)):
            raise ValueError(
                f"compute_difficulty_from_structure: signal_weights[{_name!r}] "
                f"must be a real number; got {type(_w).__name__}({_w!r})."
            )
        # Per sp T07:10Z 42nd-pass Pass E Finding #1 (boundary-validation at
        # function entry): pre-fix accepted NaN/inf weight values. `weight=NaN`
        # passed bool/numeric/nonnegative checks (NaN comparisons are False);
        # then `sum(weights.values())` returns NaN; `abs(NaN - 1.0) > 1e-6`
        # evaluates False; sum-check passes; downstream scalar = NaN. Same
        # boundary-validation discipline as lead's _coerce_difficulty
        # consumer-side + agent's stratifier finiteness guard at 2ce4c9a.
        # Check finite BEFORE negative — `-inf < 0` would fire negative-check
        # first and produce misleading "nonnegative" diagnostic; finite-check
        # first yields the correct Pass E diagnostic.
        if not math.isfinite(_w):
            raise ValueError(
                f"compute_difficulty_from_structure: signal_weights[{_name!r}] "
                f"must be finite; got {_w}. NaN/inf weight values bypass the "
                f"sum-to-1.0 check (NaN comparisons return False), allowing "
                f"silent corruption of the difficulty-scalar aggregate. Pass E "
                f"boundary-validation per sp 42nd-pass."
            )
        if _w < 0:
            raise ValueError(
                f"compute_difficulty_from_structure: signal_weights[{_name!r}] "
                f"must be nonnegative; got {_w}. Negative weights would subtract "
                f"signal mass from the aggregate, which is semantically "
                f"nonsensical for a curriculum-difficulty score. Use 0.0 to "
                f"exclude a signal."
            )
    weight_sum = sum(weights.values())
    if abs(weight_sum - 1.0) > 1e-6:
        raise ValueError(
            f"compute_difficulty_from_structure: signal_weights must sum to "
            f"1.0; got {weight_sum:.6f}. Provided weights: {dict(weights)}"
        )

    # Compute each signal. Per c-strict T00:14Z MED rewrite: pass FULL sample
    # (not just quad) so discrimination_conclusiveness can consume
    # sample['verification']['discrimination'] (carried via 2cbe646). Each
    # deriver normalizes sample-or-quad shape via _quad_from / _verification_from.
    signals = {name: deriver(sample) for name, deriver in SIGNAL_DERIVERS.items()}

    # Aggregate scalar = weighted sum of signals
    scalar = sum(weights[name] * signals[name] for name in SIGNAL_DERIVERS)
    scalar = max(0.0, min(1.0, scalar))

    # Confidence from per-signal agreement
    confidence = _confidence_from_signal_agreement(signals)

    return DifficultyStamp(
        scalar=scalar,
        signals=signals,
        confidence=confidence,
    )


def stamp_sample_with_difficulty(
    sample: dict,
    *,
    signal_weights: Optional[Mapping[str, float]] = None,
) -> dict:
    """Mutate sample dict to add 'difficulty' field at sample-level
    (sibling to quadruplet/verification/negatives per spec §1.1).

    Returns the same sample dict (mutated in-place) for chain-friendliness.
    Per I-5, this is the only path to a stamped difficulty in a sample.
    """
    if not isinstance(sample, dict):
        raise ValueError(
            "stamp_sample_with_difficulty: sample must be a dict; got "
            f"{type(sample).__name__}"
        )
    if "difficulty" in sample:
        raise ValueError(
            "stamp_sample_with_difficulty: sample already has 'difficulty' "
            "field. Per I-5 (derive-from-properties SSOT), re-stamping a "
            "sample is forbidden — would silently overwrite an audited stamp."
        )
    stamp = compute_difficulty_from_structure(sample, signal_weights=signal_weights)
    sample["difficulty"] = stamp.to_dict()
    return sample
