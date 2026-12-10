"""Judge-facing view of `teacher` and `judge` tier candidates (D-20261002-13/-14).

Tier candidates keep their structured shape end to end, so the reviewed bytes are the
bytes filed into cmSamples. This module only derives what the judge chain needs:
a stable task instruction, strict shape validation and a review rendering.
"""
from __future__ import annotations

import json

TIER_DOMAINS = ("teacher", "judge")
TIER_FIELDS = {
    "teacher": {"required": {"target_domain", "behavior", "system", "turns", "response"},
                "optional": {"evidence_mode", "code", "testbench", "tool_calls"}},
    "judge": {"required": {"system", "task", "independent_solve", "candidate_answer", "verdict", "review"},
              "optional": set()},
}
JUDGE_VERDICTS = ("admit", "accept", "reject", "uncertain", "request_repair", "insufficient_evidence")
MAX_TEXT = 200_000


def _text(value, name):
    if not isinstance(value, str) or not value.strip() or len(value.encode("utf-8")) > MAX_TEXT:
        raise ValueError(f"tier field {name} must be bounded nonempty text")


def _tool_calls(calls):
    if not isinstance(calls, list) or not calls:
        raise ValueError("tool_calls must be a non-empty list")
    for call in calls:
        fn = call.get("function") if isinstance(call, dict) else None
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"] \
                or not isinstance(call.get("id"), str) or not call["id"]:
            raise ValueError("Malformed tool call")


def _validate_turn(turn):
    if not isinstance(turn, dict) or turn.get("role") not in ("user", "assistant", "tool"):
        raise ValueError("Malformed teacher turn")
    allowed = {"user": {"role", "content"}, "assistant": {"role", "content", "tool_calls"},
               "tool": {"role", "content", "name", "tool_call_id"}}[turn["role"]]
    if not {"role", "content"} <= set(turn) <= allowed:
        raise ValueError("Unexpected teacher turn fields")
    if turn["role"] == "tool":
        _text(turn.get("name"), "tool name")
        _text(turn.get("tool_call_id"), "tool_call_id")
    if turn.get("tool_calls"):
        _tool_calls(turn["tool_calls"])
        if not isinstance(turn["content"], str):
            raise ValueError("Malformed teacher turn")
    else:
        _text(turn["content"], "turn")


def validate(domain: str, candidate: dict) -> None:
    if domain not in TIER_FIELDS:
        raise ValueError("Unknown tier domain")
    spec = TIER_FIELDS[domain]
    if not isinstance(candidate, dict):
        raise ValueError("Tier candidate must be an object")
    keys = set(candidate)
    if not spec["required"] <= keys or keys - spec["required"] - spec["optional"]:
        raise ValueError("Unexpected tier candidate fields")
    if domain == "teacher":
        if candidate["target_domain"] not in ("english", "strict_c"):
            raise ValueError("Unknown teacher target domain")
        for name in ("behavior", "system"):
            _text(candidate[name], name)
        if "tool_calls" in candidate:
            _tool_calls(candidate["tool_calls"])
            if not isinstance(candidate["response"], str):
                raise ValueError("Teacher response must be text")
        else:
            _text(candidate["response"], "response")
        turns = candidate["turns"]
        if not isinstance(turns, list) or not turns or turns[-1].get("role") not in ("user", "tool"):
            raise ValueError("Teacher turns must end with a user or tool turn")
        for turn in turns:
            _validate_turn(turn)
        for name in ("code", "testbench", "evidence_mode"):
            if name in candidate:
                _text(candidate[name], name)
    else:
        for name in spec["required"]:
            _text(candidate[name], name)
        if candidate["verdict"] not in JUDGE_VERDICTS:
            raise ValueError("Unknown recorded judge verdict")


def instruction(domain: str, candidate: dict) -> str:
    """Stable task text for claims and batching: the request the target turn answers."""
    validate(domain, candidate)
    if domain == "teacher":
        user = [t["content"] for t in candidate["turns"] if t["role"] == "user"]
        return user[-1] if user else candidate["turns"][-1]["content"]
    return candidate["task"]


def render(domain: str, candidate: dict) -> str:
    """Full context shown to the reviewing judge."""
    validate(domain, candidate)
    if domain == "teacher":
        lines = [f"Target domain: {candidate['target_domain']}; behavior: {candidate['behavior']}.",
                 "System prompt given to the teacher:", candidate["system"], "Conversation before the target turn:"]
        lines += [_line(t) for t in candidate["turns"]]
        lines += ["Target assistant turn under review:", candidate["response"]]
        if "tool_calls" in candidate:
            lines += ["Target tool calls:", json.dumps(candidate["tool_calls"], sort_keys=True)]
        for name in ("code", "testbench"):
            if name in candidate:
                lines += [f"Attached {name} (unexecuted):", candidate[name]]
        return "\n".join(lines)
    return "\n".join([
        "System prompt given to the judge:", candidate["system"],
        "Task:", candidate["task"],
        "Judge's independent solve:", candidate["independent_solve"],
        "Candidate answer under review:", candidate["candidate_answer"],
        "Judge's review:", candidate["review"],
        f"Recorded verdict: {candidate['verdict']}"])


def shape_report(domain: str, candidate: dict, binding: str, validator_sha256: str) -> dict:
    """Domain report for reasoning-only tier rows: shape checked, semantics left to the judge."""
    validate(domain, candidate)
    executable = domain == "teacher" and "code" in candidate
    return {"status": "unavailable" if executable else "pass", "scope": "tier_shape", "binding": binding,
            "validator_sha256": validator_sha256, "domain_verified": False,
            "local_evidence": {"status": "pass", "scope": "tier_shape_only",
                               "candidate_sha256_fields": sorted(candidate)},
            "semantic_acceptance": "pending_single_judge", "judge_acceptance_required": True,
            "reason": ("Attached code needs the strict-C sandbox lane; not judged here"
                       if executable else "Reasoning-only tier row; semantic review by judge")}


def dumps(candidate: dict) -> str:
    return json.dumps(candidate, ensure_ascii=False, sort_keys=True)


def json_schema(domain: str) -> dict:
    """Structured shape pinned into prepared review tasks (tier rows are reviewed, never generated)."""
    text = {"type": "string"}
    if domain == "teacher":
        calls = {"type": "array", "minItems": 1, "items": {"type": "object"}}
        turn = {"type": "object", "additionalProperties": False, "required": ["role", "content"],
                "properties": {"role": {"type": "string", "enum": ["user", "assistant", "tool"]}, "content": text,
                               "tool_calls": calls, "name": text, "tool_call_id": text}}
        props = {"target_domain": {"type": "string", "enum": ["english", "strict_c"]}, "behavior": text,
                 "system": text, "turns": {"type": "array", "minItems": 1, "items": turn}, "response": text,
                 "evidence_mode": text, "code": text, "testbench": text, "tool_calls": calls}
    elif domain == "judge":
        props = {name: text for name in TIER_FIELDS["judge"]["required"]}
        props["verdict"] = {"type": "string", "enum": list(JUDGE_VERDICTS)}
    else:
        raise ValueError("Unknown tier domain")
    return {"type": "object", "additionalProperties": False,
            "required": sorted(TIER_FIELDS[domain]["required"]), "properties": props}


def solve_context(domain: str, candidate: dict) -> str:
    """What the reference judge solves before seeing the reviewed turn (never the target itself)."""
    validate(domain, candidate)
    if domain == "judge":
        return candidate["task"]
    lines = ["System contract:", candidate["system"], "Conversation; answer the last user turn:"]
    lines += [_line(t) for t in candidate["turns"]]
    return "\n".join(lines)


def _line(turn):
    extra = ""
    if turn.get("tool_calls"):
        extra = " tool_calls=" + json.dumps(turn["tool_calls"], sort_keys=True)
    if turn["role"] == "tool":
        extra = f" (tool {turn['name']}, call {turn['tool_call_id']})"
    return f"[{turn['role']}]{extra} {turn['content']}"
