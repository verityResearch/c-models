"""Deterministic thought-trace checks for strict-C samples.

This Phase 1 layer is intentionally conservative and platform-invariant. It
does not compile, execute, call a network judge, or branch on the host OS. It
only rejects explicit claims in the reasoning that contradict the visible code
or testbench text.
"""

import re
from typing import Any, Dict, List

from src.verification.engine import (
    _DOMAIN_NARROWING_RE,
    _STANDARD_CITATION,
    reasoning_to_text,
)


_POSIX_RELEVANCE_RE = re.compile(
    r"\b(?:ssize_t|pid_t|strdup|getline|read|write|open|close|fork|pipe|"
    r"pthread_|unistd\.h|sys/)\b",
    re.IGNORECASE,
)
_MEMORY_RELEVANCE_RE = re.compile(
    r"\b(?:malloc|calloc|realloc|free|memcpy|memmove|memset|sizeof)\b",
    re.IGNORECASE,
)
_OVERFLOW_RELEVANCE_RE = re.compile(
    r"\b(?:INT_MAX|INT_MIN|LONG_MAX|LONG_MIN|SIZE_MAX|overflow|"
    r"<=|>=|<|>|if\s*\()\b",
    re.IGNORECASE,
)
_DOMAIN_GUARD_RE = re.compile(
    r"\b(?:if|return\s+-?1|return\s+0|assert)\b|[<>]=?",
    re.IGNORECASE,
)
_CALL_WITH_ZERO_RE = re.compile(r"\b[A-Za-z_]\w*\s*\([^)]*(?<![\w.])0(?![\w.])")
_CALL_WITH_NEGATIVE_RE = re.compile(r"\b[A-Za-z_]\w*\s*\([^)]*(?<![\w])-+[1-9]\d*")
_TEST_COVERAGE_WORD_RE = re.compile(r"\b(?:testbench|tests?|exercises?|covers?|checks?)\b")


def check_thought_trace(reasoning: Any, code: str, testbench: str) -> Dict[str, Any]:
    """Return reject-only deterministic thought-trace findings.

    The return shape is ``{"rejected": bool, "reasons": list[str]}``. A pass
    means "no deterministic contradiction found", not "the reasoning is proven
    sound"; the skeptical judge and calibration gates remain later phases.
    """
    text = reasoning_to_text(reasoning)
    code_text = code if isinstance(code, str) else ""
    bench_text = testbench if isinstance(testbench, str) else ""
    reasons: List[str] = []
    reasons.extend(_citation_relevance_reasons(text, code_text))
    reasons.extend(_domain_claim_reasons(text, code_text))
    reasons.extend(_testbench_claim_reasons(text, bench_text))
    return {"rejected": bool(reasons), "reasons": reasons}


def _citation_relevance_reasons(reasoning: str, code: str) -> List[str]:
    citations = [c.lower() for c in _STANDARD_CITATION.findall(reasoning or "")]
    if not citations:
        return []
    reasons = []
    if any("posix" in c for c in citations) and not _POSIX_RELEVANCE_RE.search(code):
        reasons.append("irrelevant citation: POSIX cited but code has no POSIX API or type surface")
    if any(c.startswith("mem") or "cwe-416" in c for c in citations):
        if not _MEMORY_RELEVANCE_RE.search(code):
            reasons.append("irrelevant citation: memory-safety rule cited but code has no memory-management surface")
    if any(c.startswith("int") or c.startswith("arr") for c in citations):
        if not _OVERFLOW_RELEVANCE_RE.search(reasoning + "\n" + code):
            reasons.append("irrelevant citation: integer/array-safety rule cited without matching code or claim surface")
    return reasons


def _domain_claim_reasons(reasoning: str, code: str) -> List[str]:
    if not _DOMAIN_NARROWING_RE.search(reasoning or ""):
        return []
    if _DOMAIN_GUARD_RE.search(code or ""):
        return []
    return ["domain narrowing claim is absent from code guards"]


def _testbench_claim_reasons(reasoning: str, testbench: str) -> List[str]:
    lower = (reasoning or "").lower()
    sentences = re.split(r"[.;\n]", lower)
    reasons = []
    zero_claim = any(
        _TEST_COVERAGE_WORD_RE.search(sentence)
        and ("zero input" in sentence or "input zero" in sentence)
        for sentence in sentences
    )
    negative_claim = any(
        _TEST_COVERAGE_WORD_RE.search(sentence) and "negative input" in sentence
        for sentence in sentences
    )
    intmax_claim = any(
        _TEST_COVERAGE_WORD_RE.search(sentence) and "int_max" in sentence
        for sentence in sentences
    )
    if zero_claim and not _CALL_WITH_ZERO_RE.search(testbench or ""):
        reasons.append("testbench claim mentions zero input but testbench has no zero literal")
    if negative_claim and not _CALL_WITH_NEGATIVE_RE.search(testbench or ""):
        reasons.append("testbench claim mentions negative input but testbench has no negative literal")
    if intmax_claim and "INT_MAX" not in (testbench or ""):
        reasons.append("testbench claim mentions INT_MAX but testbench does not exercise INT_MAX")
    return reasons
