"""Producer-side token budgeting — Invariant I-1 step 1 (the real prevention).

Lead's seq_len truncation guard (bbbafc1) is the LOUD CONSUMER-SIDE safety net:
sft / rollout paths now WARN-LOUDLY-with-count when a sample's tokenized length
exceeds seq_len (256 default), so silent corruption is gone. That guard tells the
operator + producer "your sample was too big"; this module is the PRODUCER-SIDE
discipline that keeps the guard from firing in the first place.

Rule: A+D samples should be DESIGNED so estimate_sample_tokens(quad) <= budget,
where budget is tied to the trainer's seq_len. If the estimate fires the budget
check during family-vet, that's the family-author's signal to compact the trace
or split the design — NOT to silently let the consumer-side guard absorb it.

Tokenizer note: gem_pipeline ships a byte-level BPE (GPT-2-style; tokenizer.py).
For producer-side ESTIMATION we use a conservative chars-to-tokens heuristic that
overcounts (safe direction — over-designs slightly, never under-designs). The
heuristic stays within ~20% of the actual tokenizer for typical code+prose; the
consumer-side guard catches the remaining slop loudly.

For family-vet-time calibration that wants ACTUAL tokenizer counts, callers can
pass a tokenizer object exposing `.encode(text) -> list[int]` (gem_pipeline's
ReasoningTokenizer satisfies this). Without it, the heuristic is used."""

from typing import Any, Optional, Protocol


# Default budget. Tied to the active curated scale lane's seq_len=3072. NOT a hard limit for
# the SFT consumer (which loud-warns + the train-time seq_len guard truncates), but the axis-B DPO consumer
# DROPS over-budget pairs (a truncated DPO pair inverts the contrast), so per-family design SHOULD stay under
# it. The 32-token headroom below seq_len is for per-sample wrapping (delimiter/special tokens) the producer
# doesn't see.
#
# Raised 224 (256-32) -> 1120 (1152-32) by Owner's iter-2 decision (2026-06-28): the trace-enriched CoT-depth
# <thought> + code (axis A multi-test + axis D spec_evidence) runs 408-1031 tokens (agent's 16-cell scan), so
# seq_len went 256->1152 to fit it -- else every axis-B DPO pair truncates. 1120 fits the largest observed
# sample (1031 tokens, sign_or_abs complexity=3).
#
# Raised 1120 -> 3040 (3072-32) after the formula-fixed scale7000 lane moved to
# seq_len=3072; keeping the stale 1152 budget made producer diagnostics and DPO
# pair dropping disagree with the actual training lane.
DEFAULT_BUDGET_TOKENS: int = 3040  # 3072 (seq_len) - 32 (consumer wrap headroom)


class _TokenizerLike(Protocol):
    """Anything exposing .encode(str) -> Sized of ints. gem_pipeline's
    ReasoningTokenizer satisfies this; passing None falls back to the heuristic."""
    def encode(self, text: str) -> Any: ...


# Byte-level BPE on code+prose: empirically ~3.3 chars/token; we use 3 (conservative
# overcount — predicts slightly more tokens than reality, so families designed under
# the budget have margin against the actual tokenizer).
_HEURISTIC_CHARS_PER_TOKEN: float = 3.0


def estimate_text_tokens(text: str, tokenizer: Optional[_TokenizerLike] = None) -> int:
    """Estimate token count for ``text``. Uses ``tokenizer`` if provided (preferred
    at family-vet time); falls back to chars/3 conservative heuristic otherwise."""
    if tokenizer is not None:
        return len(tokenizer.encode(text))
    # `+ 1` for the typical EOS/wrap token a downstream encoding may add.
    return int(len(text) / _HEURISTIC_CHARS_PER_TOKEN) + 1


def _sft_training_text(quad: dict) -> str:
    """Render the instruction/response text shape the SFT JSONL loader encodes."""
    instruction = quad.get("instruction", "")
    if not isinstance(instruction, str):
        instruction = ""
    response = quad.get("response")
    if not isinstance(response, str):
        reasoning = quad.get("reasoning", "")
        code = quad.get("code", "")
        if not isinstance(reasoning, str):
            reasoning = ""
        if not isinstance(code, str):
            code = ""
        response = f"<think>\n{reasoning.strip()}\n</think>\n{code}"
    return f"{instruction}\n{response}" if instruction else response


def estimate_sample_tokens(quad: dict, tokenizer: Optional[_TokenizerLike] = None) -> int:
    """Estimate token count for the ``instruction`` + ``response`` text that the
    SFT path encodes. For raw quads without ``response``, render the same
    ``<think>``-wrapped reasoning plus code target shape used by conversion.
    Excludes the testbench (verification metadata, not in the train target) per
    spec.md §3.5: testbench source stays in verification metadata, not in trace.

    Per codex T01:00Z via lead T01:00Z relay: validate quad is dict + reasoning/
    code are strings. Pre-fix `len(dict)` on a non-str dict counted KEYS not
    text → undercount → approved overlarge malformed samples through budget
    gate. Strict-type contract at estimator boundary."""
    if not isinstance(quad, dict):
        raise TypeError(
            f"estimate_sample_tokens: quad must be dict (per codex T01:00Z via "
            f"lead relay), got {type(quad).__name__}")
    return estimate_text_tokens(_sft_training_text(quad), tokenizer)


def within_budget(quad: dict, budget: int = DEFAULT_BUDGET_TOKENS,
                  tokenizer: Optional[_TokenizerLike] = None) -> bool:
    """True iff the sample's estimated tokens fit under ``budget``. Use at
    family-vet time to gate emission; over-budget samples should be re-designed
    (compacted reasoning, fewer tests, etc.) rather than passed downstream."""
    return estimate_sample_tokens(quad, tokenizer) <= budget


class BudgetError(ValueError):
    """Raised when a producer-side budget check fails. Carries the over-budget
    sample's estimated token count so the family-author can see by how much."""


def assert_within_budget(quad: dict, family_name: str,
                         budget: int = DEFAULT_BUDGET_TOKENS,
                         tokenizer: Optional[_TokenizerLike] = None) -> None:
    """Raise BudgetError if ``quad`` exceeds the budget. Use at family-vet time
    or during family-upgrade testing — never in production sample-gen flow
    (production should silently never exceed because the family is designed within
    budget; if it does, the consumer-side guard at bbbafc1 catches loudly)."""
    estimated = estimate_sample_tokens(quad, tokenizer)
    if estimated > budget:
        raise BudgetError(
            f"family {family_name!r}: estimated sample tokens "
            f"{estimated} > budget {budget} (over by {estimated - budget}). "
            f"Compact <think> derivation, reduce per-test reasoning, or split "
            f"the sample. The consumer-side seq_len guard (bbbafc1) would absorb "
            f"this loudly at train time — better to catch at vet time."
        )
