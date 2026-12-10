"""Trusted deterministic rendering for oracle-backed English family samples.

The offline candidate generator and the admission oracle both import this file.
Keeping scenario framing here prevents either side from silently drifting while
the other continues to authenticate a different instruction surface.
"""

import hashlib
import json
from fractions import Fraction
from typing import Any, Dict, Mapping, Sequence


CONTEXT_ADJECTIVES: Sequence[str] = (
    "amber", "brisk", "cedar", "distant", "ember", "frost", "granite",
    "harbor", "indigo", "juniper", "keystone", "lunar", "meadow",
    "north", "opal", "prairie", "quiet", "river", "silver", "tidal",
    "umber", "violet", "willow", "xenon", "yellow", "zenith",
)

CONTEXT_OBJECTS: Sequence[str] = (
    "audit", "briefing", "catalog", "dataset", "exhibit", "fixture",
    "ledger", "memo", "notebook", "packet", "query", "register",
    "scenario", "ticket", "update", "vignette", "worksheet", "casefile",
    "dossier", "example", "folder", "glossary", "handbook", "incident",
    "journal", "kernel",
)

CONTEXT_SETTINGS: Sequence[str] = (
    "architecture", "calibration", "diagnostic", "education", "fieldwork",
    "governance", "handoff", "inspection", "jurisdiction", "knowledge",
    "laboratory", "monitoring", "negotiation", "operations", "planning",
    "quality", "research", "safety", "training", "validation", "workflow",
    "analysis", "benchmark", "compliance", "design", "evaluation",
)

CONTEXT_ROLES: Sequence[str] = (
    "analyst", "builder", "curator", "dispatcher", "editor", "facilitator",
    "grader", "handler", "inspector", "judge", "keeper", "learner",
    "moderator", "navigator", "operator", "planner", "reviewer",
    "specialist", "teacher", "validator", "writer", "assessor",
    "coordinator", "drafter", "examiner", "forecaster",
)


ANSWER_CONTRACT_SCHEMA = "english-oracle-answer-v1"
ANSWER_CONTRACT_PREFIX = "Oracle v1: "

# Every currently registered oracle kind except ``probability`` has a Boolean
# verdict.  Keep the set explicit: adding a new formal schema without deciding
# how its answer is rendered must fail closed instead of silently treating an
# arbitrary value as prose.
_BOOLEAN_ANSWER_KINDS = frozenset({
    "boolean_eval",
    "tautology",
    "entailment",
    "syllogism",
    "nested_quantifier",
    "modal_axiom",
    "finite_monadic_entailment",
    "finite_set_relation_identity",
    "finite_relational_entailment",
})


def canonical_answer_contract(check: Mapping[str, Any]) -> Dict[str, Any]:
    """Return the smallest exact answer surface derived from a formal record.

    The logic oracle independently proves the record before admission.  This
    renderer binds the response's authoritative answer to the proved value so a
    buggy family cannot make a true formal sidecar accompany an ``INVALID``
    answer.  Explanatory prose remains after this machine-derived first line.
    """
    if not isinstance(check, Mapping):
        raise ValueError("family_contract: _check must be an object")
    kind = check.get("kind")
    if kind in _BOOLEAN_ANSWER_KINDS:
        claim = check.get("claim")
        if type(claim) is not bool:
            raise ValueError(
                "family_contract: Boolean oracle claim must be a JSON boolean"
            )
        return {
            "schema": ANSWER_CONTRACT_SCHEMA,
            "type": "boolean",
            "value": claim,
        }
    if kind == "probability":
        claim = check.get("claim")
        if type(claim) is not bool:
            raise ValueError(
                "family_contract: probability oracle claim must be a JSON boolean"
            )
        # Probability families ask whether a proposed rational is correct.  A
        # false claim therefore means the embedded ``result`` is deliberately
        # wrong; rendering that proposal as the answer would turn a sound
        # negative example into incorrect arithmetic supervision.  Preserve
        # the compact rational answer for admitted true proposals, and bind a
        # rejected proposal to the same exact Boolean verdict used by every
        # other validity family.
        result = check.get("result")
        if not isinstance(result, Mapping) or set(result) != {
            "numerator", "denominator"
        }:
            raise ValueError(
                "family_contract: probability result must contain exactly "
                "numerator and denominator"
            )
        numerator = result.get("numerator")
        denominator = result.get("denominator")
        if (
            isinstance(numerator, bool)
            or not isinstance(numerator, int)
            or isinstance(denominator, bool)
            or not isinstance(denominator, int)
            or denominator <= 0
        ):
            raise ValueError(
                "family_contract: probability result must be an integer "
                "numerator and positive integer denominator"
            )
        reduced = Fraction(numerator, denominator)
        if not claim:
            return {
                "schema": ANSWER_CONTRACT_SCHEMA,
                "type": "boolean",
                "value": False,
            }
        return {
            "denominator": reduced.denominator,
            "numerator": reduced.numerator,
            "schema": ANSWER_CONTRACT_SCHEMA,
            "type": "rational",
        }
    raise ValueError(
        f"family_contract: unsupported oracle answer kind {kind!r}"
    )


def canonical_answer_line(check: Mapping[str, Any]) -> str:
    """Render the exact first response line required by the family contract."""
    contract = canonical_answer_contract(check)
    if contract["type"] == "boolean":
        value = "true" if contract["value"] else "false"
    else:
        value = f"{contract['numerator']}/{contract['denominator']}"
    return ANSWER_CONTRACT_PREFIX + value


def response_has_canonical_answer(
    response: Any, check: Mapping[str, Any]
) -> bool:
    """Return whether ``response`` is exactly the derived answer surface."""
    return isinstance(response, str) and response == canonical_answer_line(check)


def _opaque_key(namespace: str, *coordinates: object) -> str:
    """Return a stable identifier without exposing generation coordinates."""
    payload = json.dumps(
        [namespace, *coordinates],
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:24]


def scenario_frame(index: int) -> str:
    """Return the stable lexical frame associated with one global index."""
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise ValueError("family_contract: index must be a non-negative integer")
    adjective = CONTEXT_ADJECTIVES[index % len(CONTEXT_ADJECTIVES)]
    obj = CONTEXT_OBJECTS[
        (index // len(CONTEXT_ADJECTIVES)) % len(CONTEXT_OBJECTS)
    ]
    setting = CONTEXT_SETTINGS[
        (index // (len(CONTEXT_ADJECTIVES) * len(CONTEXT_OBJECTS)))
        % len(CONTEXT_SETTINGS)
    ]
    role = CONTEXT_ROLES[
        (
            index
            // (
                len(CONTEXT_ADJECTIVES)
                * len(CONTEXT_OBJECTS)
                * len(CONTEXT_SETTINGS)
            )
        )
        % len(CONTEXT_ROLES)
    ]
    # The opaque suffix keeps frames distinct after every lexical wheel cycles
    # without publishing the scheduler coordinate as a model shortcut.
    frame_key = _opaque_key("english-scenario-frame-v1", index)
    return f"{adjective} {obj} / {setting} {role} / case {frame_key}"


def render_oracle_family_triplet(
    raw: Mapping[str, Any],
    *,
    family_name: str,
    global_index: int,
    complexity: int,
) -> Dict[str, str]:
    """Render the exact final triplet authenticated by oracle admission."""
    if not isinstance(raw, Mapping):
        raise ValueError("family_contract: family output must be an object")
    values: Dict[str, str] = {}
    for field in ("instruction", "thought", "response"):
        value = raw.get(field)
        if not isinstance(value, str):
            raise ValueError(
                f"family_contract: family {field} must be text"
            )
        values[field] = value
    if not isinstance(family_name, str) or not family_name:
        raise ValueError("family_contract: family_name must be non-empty text")
    if (
        isinstance(complexity, bool)
        or not isinstance(complexity, int)
        or complexity < 0
    ):
        raise ValueError("family_contract: complexity must be non-negative")
    frame = scenario_frame(global_index)
    case_key = _opaque_key(
        "english-oracle-family-case-v1",
        family_name,
        global_index,
        complexity,
    )
    values["instruction"] = (
        f"Family contract case {case_key}. Scenario frame: {frame}. "
        f"{values['instruction']}"
    )
    check = raw.get("_check")
    if not isinstance(check, Mapping):
        raise ValueError(
            "family_contract: oracle family output must carry an object _check"
        )
    # Deterministic closure: replay cannot authenticate a correct answer prefix
    # followed by contradictory family-authored prose.  Oracle-backed responses
    # are exactly the independently derived value.  Semantic-only families do
    # not call this renderer and retain their explanatory response surface.
    values["response"] = canonical_answer_line(check)
    values["context_frame"] = frame
    return values
