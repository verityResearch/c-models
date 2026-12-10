"""Stdlib-only deterministic gate for English reasoning traces."""

import re
from typing import Any, Dict


# Stronger-than-generic markers of formal logical reasoning (FOL / NIST / named
# inference rules / logic symbols). Deliberately excludes ubiquitous words like
# "premise"/"conclusion" so a citation requirement stays meaningful.
_LOGIC_CITATION = re.compile(
    r"\bNIST\b"
    r"|\bFOL\b|\bfirst[- ]order logic\b"
    r"|\bmodus\s+(?:ponens|tollens)\b"
    r"|\b(?:conjunction|disjunction)\s+(?:introduction|elimination)\b"
    # teamwork audit 1.4: accept PLURAL forms too (syllogisms / quantifiers / tautologies / ...) so a valid
    # citation in the plural is not false-rejected (yield-loss).
    r"|\bsyllogisms?\b"
    r"|\b(?:predicate|propositional)\s+logic\b"
    r"|\b(?:universal|existential)\s+quantifiers?\b"
    r"|\bcontrapositives?\b|\bbiconditionals?\b|\btautolog(?:y|ies)\b"
    # Exact, decidable probability derivations are formal citations too. Keep
    # this list theorem/operation-specific rather than admitting generic words
    # such as "probability", "number", or "calculation".
    r"|\bconditional probability\b|\bBayes(?:'s)? theorem\b"
    r"|\blaw of total probability\b"
    r"|\bexpected value (?:of|for) (?:a )?(?:finite )?random variable\b"
    r"|\bprobability[- ]weighted expectation\b"
    r"|\bE\s*\[\s*[A-Za-z][A-Za-z0-9_]*\s*\]"
    r"|\bexact rational arithmetic\b"
    # Decidable set/relation derivations. Keep the markers theorem-specific;
    # ordinary prose containing generic words such as "set" or "relation"
    # must not satisfy the formal-citation gate.
    r"|\bfinite set algebra\b|\bDe Morgan(?:'s)? law for set(?:s| union)\b"
    r"|\bfinite relation algebra\b|\brelational composition\b"
    r"|\brelational first[- ]order logic\b|\bbinary[- ]predicate logic\b"
    r"|\binverse[- ]relation (?:involution|law)\b"
    r"|[∀∃→¬∧∨↔⊢⊨]",  # formal logic symbols
    re.IGNORECASE,
)
MIN_THOUGHT_CHARS = 30
MIN_THOUGHT_WORDS = 6
_REASONING_DELIMITER_RE = re.compile(
    r"</?(?:thought|think)>", re.IGNORECASE)
_OUTER_REASONING_ENVELOPE_RE = re.compile(
    r"<(thought|think)>(.*)</\1>", re.IGNORECASE | re.DOTALL)


def thought_to_text(thought: Any) -> str:
    """Recursively normalise a thought trace to text."""
    if isinstance(thought, (list, tuple)):
        return "\n".join(thought_to_text(x) for x in thought)
    if isinstance(thought, dict):
        parts = []
        for key, value in thought.items():
            vtext = thought_to_text(value)
            parts.append(f"{key}: {vtext}" if vtext else str(key))
        return "\n".join(parts)
    if thought is None:
        return ""
    return thought if isinstance(thought, str) else str(thought)


def thought_body_text(thought: Any) -> str:
    """Flatten a trace and remove reserved reasoning envelope aliases."""
    return _REASONING_DELIMITER_RE.sub("", thought_to_text(thought)).strip()


def resolve_reasoning_field(
    record: Any,
    aliases: tuple[str, ...] = ("thought", "premise", "reasoning", "logic"),
) -> tuple[Any, str]:
    """Resolve one unambiguous legacy reasoning field and clean body."""
    if not isinstance(record, dict):
        raise TypeError(
            f"reasoning record must be dict, got {type(record).__name__}")
    present = [(key, record[key]) for key in aliases if key in record]
    if not present:
        return "", ""
    supported = (str, list, tuple, dict)
    for key, value in present:
        if value is not None and not isinstance(value, supported):
            raise TypeError(
                f"reasoning alias {key!r} must be text/list/tuple/dict/null, "
                f"got {type(value).__name__}")
    normalized = []
    for key, value in present:
        text = thought_to_text(value).strip()
        # Peel enclosing wrappers only. Deleting interior tags can erase a
        # literal that distinguishes claims; nested outer wrappers are aliases.
        while envelope := _OUTER_REASONING_ENVELOPE_RE.fullmatch(text):
            text = envelope.group(2).strip()
        normalized.append((key, value, text))
    bodies = {body for _key, _value, body in normalized}
    if len(bodies) != 1:
        keys = ", ".join(key for key, _value, _body in normalized)
        raise ValueError(
            f"conflicting reasoning aliases ({keys}); refusing ambiguous trace")
    _key, value, _body = normalized[0]
    return value, thought_body_text(value)


def verify_thought(thought: Any,
                   require_citation: bool = False) -> Dict[str, Any]:
    """Return whether a thought trace is substantive enough to train on."""
    result: Dict[str, Any] = {"passed": False, "errors": [], "citations": []}
    if not isinstance(thought, (str, list, tuple, dict)):
        result["errors"].append(
            f"Thought must be text/list/dict, got {type(thought).__name__}"
        )
        return result
    text = thought_body_text(thought)
    if len(text) < MIN_THOUGHT_CHARS or len(text.split()) < MIN_THOUGHT_WORDS:
        result["errors"].append(
            "Thought trace is empty or too short to be a derivation"
        )
        return result
    citations = _LOGIC_CITATION.findall(text)
    result["citations"] = citations
    if require_citation and not citations:
        result["errors"].append(
            "Thought carries no formal-logic marker (FOL / NIST / inference rule)"
        )
        return result
    result["passed"] = True
    return result
