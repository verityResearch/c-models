"""Novelty scoring and prewrite quality checks for exploration samples."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, Optional


_FN_RE = re.compile(r"\bf_\d+\b")
_INT_RE = re.compile(
    r"(?<![A-Za-z_0-9.])-?(?:0[xX][0-9a-fA-F]+|0[0-7]+|\d+)[uUlL]*(?![A-Za-z0-9_.])"
)
_WS_RE = re.compile(r"\s+")
_ASSERT_EXPECTED_RE = re.compile(
    r"\bassert\s*\([^;]*?==\s*(?:\(\s*\w[\w\s]*\)\s*)?"
    r"(-?\s*(?:0[xX][0-9a-fA-F]+|0[0-7]+|\d+)[uUlL]*)\s*\)"
)
_DISTINCT_CLAIM_RE = re.compile(
    r"\bdistinct\s+(?:seed|seeds|input|inputs|output|outputs|result|results|final|finals)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class QuadMetrics:
    valid_shape: bool
    reject_reason: Optional[str]
    assert_count: int
    distinct_expected_count: int
    code_skeleton: str
    instruction_template: str


@dataclass(frozen=True)
class NoveltyDecision:
    accepted: bool
    reject_reason: Optional[str]
    novelty: Dict[str, Any]
    quality: Dict[str, Any]


def _squash(text: str) -> str:
    return _WS_RE.sub(" ", text.strip())


def normalize_code_skeleton(code: str) -> str:
    text = _FN_RE.sub("f_N", code)
    text = _INT_RE.sub("N", text)
    return _squash(text)


def normalize_instruction_template(instruction: str) -> str:
    text = _FN_RE.sub("f_N", instruction)
    text = _INT_RE.sub("N", text)
    return _squash(text)


def _parse_c_int_literal(raw: str) -> Optional[int]:
    core = (raw or "").replace(" ", "").rstrip("uUlL")
    if not core:
        return None
    neg = core.startswith("-")
    body = core[1:] if neg else core
    try:
        value = int(body, 8) if re.fullmatch(r"0[0-7]+", body) else int(body, 0)
    except ValueError:
        return None
    return -value if neg else value


def expected_values(testbench: str) -> list[int]:
    values = []
    for raw in _ASSERT_EXPECTED_RE.findall(testbench):
        value = _parse_c_int_literal(raw)
        if value is not None:
            values.append(value)
    return values


def reasoning_claims_supported(reasoning: str, distinct_expected_count: int) -> bool:
    if not _DISTINCT_CLAIM_RE.search(reasoning or ""):
        return True
    return distinct_expected_count >= 2


def inspect_quad(quad: Dict[str, Any]) -> QuadMetrics:
    required = ("instruction", "reasoning", "code", "testbench", "topic")
    for key in required:
        if not isinstance(quad.get(key), str) or not quad.get(key, "").strip():
            return QuadMetrics(False, "malformed", 0, 0, "", "")

    values = expected_values(quad["testbench"])
    code_skeleton = normalize_code_skeleton(quad["code"])
    instruction_template = normalize_instruction_template(quad["instruction"])

    if len(values) < 3:
        return QuadMetrics(
            False, "weak_testbench", len(values), len(set(values)),
            code_skeleton, instruction_template,
        )
    if len(set(values)) < 2:
        return QuadMetrics(
            False, "weak_testbench", len(values), len(set(values)),
            code_skeleton, instruction_template,
        )
    if not reasoning_claims_supported(quad["reasoning"], len(set(values))):
        return QuadMetrics(
            False, "reasoning_overclaim", len(values), len(set(values)),
            code_skeleton, instruction_template,
        )
    return QuadMetrics(
        True, None, len(values), len(set(values)),
        code_skeleton, instruction_template,
    )


class NoveltyTracker:
    def __init__(
        self,
        max_code_skeleton: int = 1,
        max_instruction_template: int = 2,
        min_score: float = 0.15,
    ) -> None:
        self.max_code_skeleton = max(1, int(max_code_skeleton))
        self.max_instruction_template = max(1, int(max_instruction_template))
        self.min_score = float(min_score)
        self.code_counts: Counter[str] = Counter()
        self.instruction_counts: Counter[str] = Counter()
        self.sequence_counts: Counter[str] = Counter()
        self.source_counts: Counter[str] = Counter()

    @staticmethod
    def _safe_depth(meta: Dict[str, Any]) -> int:
        try:
            return int(meta.get("depth") or meta.get("k") or 1)
        except (TypeError, ValueError):
            return 1

    @staticmethod
    def _sequence_parts(meta: Dict[str, Any]) -> list[Any]:
        seq = meta.get("primitive_sequence") or meta.get("op_sequence") or []
        if isinstance(seq, str):
            return [seq]
        try:
            return list(seq)
        except TypeError:
            return [seq]

    def evaluate(
        self,
        quad: Dict[str, Any],
        source: str,
        source_meta: Optional[Dict[str, Any]] = None,
    ) -> NoveltyDecision:
        meta = dict(source_meta or {})
        metrics = inspect_quad(quad)
        quality = {
            "prewrite_passed": metrics.valid_shape,
            "assert_count": metrics.assert_count,
            "distinct_expected_count": metrics.distinct_expected_count,
            "structural_audit": meta.get("structural_audit", "not_applicable"),
        }
        if not metrics.valid_shape:
            return NoveltyDecision(False, metrics.reject_reason, {}, quality)

        seq = self._sequence_parts(meta)
        sequence_key = ",".join(str(part) for part in seq)
        structural = 1.0 / (1 + self.code_counts[metrics.code_skeleton])
        instruction = 1.0 / (1 + self.instruction_counts[metrics.instruction_template])
        semantic = 1.0 / (1 + self.sequence_counts[sequence_key]) if sequence_key else 0.5
        source_balance = 1.0 / (1 + self.source_counts[source])
        test_strength = min(
            1.0,
            0.12 * metrics.assert_count + 0.16 * metrics.distinct_expected_count,
        )
        depth = self._safe_depth(meta)
        complexity = min(1.0, depth / 10.0)
        score = (
            0.32 * structural
            + 0.20 * instruction
            + 0.18 * semantic
            + 0.12 * source_balance
            + 0.10 * test_strength
            + 0.08 * complexity
        )

        novelty = {
            "source": source,
            "code_skeleton": metrics.code_skeleton,
            "instruction_template": metrics.instruction_template,
            "topic": quad.get("topic"),
            "depth": depth,
            "primitive_sequence": seq,
            "assert_count": metrics.assert_count,
            "distinct_expected_count": metrics.distinct_expected_count,
            "score": round(score, 6),
        }

        if self.code_counts[metrics.code_skeleton] >= self.max_code_skeleton:
            return NoveltyDecision(False, "low_novelty", novelty, quality)
        if self.instruction_counts[metrics.instruction_template] >= self.max_instruction_template:
            return NoveltyDecision(False, "low_novelty", novelty, quality)
        if score < self.min_score:
            return NoveltyDecision(False, "low_novelty", novelty, quality)
        return NoveltyDecision(True, None, novelty, quality)

    def accept(self, decision: NoveltyDecision) -> None:
        novelty = decision.novelty
        if not decision.accepted or not novelty:
            return
        self.code_counts[str(novelty["code_skeleton"])] += 1
        self.instruction_counts[str(novelty["instruction_template"])] += 1
        seq = novelty.get("primitive_sequence") or []
        sequence_key = ",".join(str(part) for part in seq)
        if sequence_key:
            self.sequence_counts[sequence_key] += 1
        self.source_counts[str(novelty["source"])] += 1
