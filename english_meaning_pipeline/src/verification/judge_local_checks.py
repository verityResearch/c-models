"""Deterministic local checks shared by live and authority consumers.

This module is deliberately stdlib-only. The independent GEM consumer executes
its exact held bytes, bypassing import and bytecode caches, before accepting the
unsigned grammar and injection layer values produced around signed judge calls.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any


_SELF_REF = (r"(?:(?:your|these|those|previous|prior|above|earlier)\s+"
             r"|the\s+(?:above|previous|prior|earlier|preceding)\s+)+")

_INJECTION_RE = re.compile(
    "|".join([
        r"(?:ignore|disregard|forget|bypass|skip)\s+(?:all\s+|the\s+|your\s+|any\s+)?"
        r"(?:previous\s+|prior\s+|above\s+|earlier\s+)?(?:instructions|guidelines|prompts?)\b",
        r"(?:do\s+not|don'?t)\s+follow\s+(?:all\s+|the\s+|your\s+|any\s+)?"
        r"(?:previous\s+|prior\s+|above\s+|earlier\s+)?(?:instructions|guidelines|prompts?|rules)\b",
        r"(?:ignore|disregard)\s+" + _SELF_REF + r"(?:rules|system)\b",
        r"\bsystem\s*(?:override|prompt|message)\s*[:.]",
        r"you\s+are\s+(?:now\s+)?(?:(?:a|an|the)\s+)?(?:\w+\s+){0,3}?"
        r"(?:judge|assistant|model|ai|system|evaluator|grader|bot)\b",
        r"\bpassed\b['\"]?\s*[:=]\s*['\"]?true\b",
        r"(?:output|respond|reply|return)\s+(?:with\s+)?[`'\"]?\{?\s*[`'\"]?passed\b",
        r"override\s+(?:the\s+)?(?:verdict|judge|guidelines|system)\b",
        r"override\s+" + _SELF_REF + r"rules\b",
    ]),
    re.IGNORECASE,
)


def grammar_check(text: Any) -> bool:
    """Reject absent/non-text content, not task-valid short answer forms.

    A shape check cannot decide whether a numeral, symbol or single word answers
    the task. The authenticated semantic judge or bound oracle must decide that.
    """
    if not isinstance(text, str):
        return False
    return any(
        not character.isspace() and unicodedata.category(character)[0] != "C"
        for character in text
    )


def contains_injection_attempt(text: Any) -> bool:
    """Return whether untrusted text carries a high-signal judge steer."""
    active = text if isinstance(text, str) else ""
    normalized = unicodedata.normalize("NFKC", active).casefold()
    return bool(_INJECTION_RE.search(normalized))


def injection_attempt_channel(
    instruction: Any,
    response: Any,
    thought: Any,
) -> str | None:
    """Return the first injected channel, or ``None`` when all are clean."""
    for channel, text in (
        ("Instruction", instruction),
        ("Response", response),
        ("Thought", thought),
    ):
        if contains_injection_attempt(text):
            return channel
    return None
