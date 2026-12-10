"""Skeptical LLM judge for strict-C thought traces.

Phase 2 only provides the helper. Admission wiring is a later phase, so this
module is fail-closed and side-effect-light: malformed responses, transport
failures, missing configuration, self-grading config, or prompt-injection
signals all return ``verdict="inconclusive"``.
"""

import os
from typing import Any, Dict, Optional

import aiohttp

from src.verification.spec_evidence_judge import (
    contains_injection_attempt,
    fence,
    injection_guard,
    new_marker,
    prompt_endpoints_are_distinct,
)


def _inconclusive(*errors: str) -> Dict[str, Any]:
    return {
        "sound": False,
        "flaws": [],
        "verdict": "inconclusive",
        "errors": list(errors),
    }


async def judge_thought_soundness(
    instruction: str,
    reasoning: str,
    code: str,
    testbench: str,
    judge_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Ask an independent skeptical judge whether a thought trace is sound.

    Returns ``{sound, flaws, verdict, errors}``, where verdict is one of
    ``pass``, ``reject``, or ``inconclusive``. The caller must treat only
    ``reject`` as a demotion signal; ``pass`` is a no-op and never rescues an
    oracle-rejected sample.
    """
    for name, value in (
        ("instruction", instruction),
        ("reasoning", reasoning),
        ("code", code),
        ("testbench", testbench),
    ):
        if not isinstance(value, str):
            return _inconclusive(f"{name} must be str, got {type(value).__name__}")

    judge_url = judge_url or os.getenv("STRICT_C_THOUGHT_JUDGE_URL")
    if not judge_url:
        return _inconclusive(
            "judge_url not configured (STRICT_C_THOUGHT_JUDGE_URL unset and no argument)")

    teacher_url = os.getenv("STRICT_C_TEACHER_URL")
    if teacher_url and not prompt_endpoints_are_distinct(judge_url, teacher_url):
        return _inconclusive(
            f"H2: thought judge URL is not provably distinct from the "
            f"teacher/generation URL ({judge_url!r}); refusing to invoke "
            "(self-grading or invalid-endpoint risk).")

    untrusted_fields = (
        ("instruction", instruction),
        ("reasoning", reasoning),
        ("code", code),
        ("testbench", testbench),
    )
    for label, text in untrusted_fields:
        if contains_injection_attempt(text):
            return _inconclusive(
                f"refused: {label} contains a high-signal injection pattern")

    marker = new_marker()
    system_prompt = (
        "You are a skeptical strict-C reasoning judge. Determine whether the "
        "candidate THOUGHT is a valid derivation that actually supports the C "
        "code and testbench. Be adversarial: default to sound=false unless every "
        "material step is justified by the instruction, code, and testbench. "
        "Return JSON only with keys: sound (boolean), flaws (list of strings), "
        "verdict (one of 'pass', 'reject', 'inconclusive'), errors (list of strings). "
        "Use verdict='reject' only for a clear reasoning flaw; use 'inconclusive' "
        "when the evidence is insufficient."
        + injection_guard(marker)
    )
    user_prompt = (
        fence(marker, "Instruction", instruction) + "\n\n"
        + fence(marker, "Reasoning", reasoning) + "\n\n"
        + fence(marker, "Code", code) + "\n\n"
        + fence(marker, "Testbench", testbench) + "\n\n"
        + "Judge whether the reasoning soundly derives the implementation."
    )

    api_key = api_key or os.getenv("OPENAI_API_KEY") or ""
    payload = {
        "prompt": user_prompt,
        "system": system_prompt,
        "json": True,
        "temperature": 0.2,
        "timeoutMs": 600000,
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    try:
        async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(
                    total=payload["timeoutMs"] / 1000 + 60,
                    sock_connect=30)) as session:
            async with session.post(
                    f"{judge_url}/prompt", headers=headers, json=payload) as resp:
                if resp.status != 200:
                    text = await resp.text()
                    return _inconclusive(
                        f"judge API non-200 ({resp.status}): {text[:200]}")
                data = await resp.json()
    except Exception as exc:
        return _inconclusive(f"judge unreachable: {type(exc).__name__}: {exc}")

    result = data.get("output") if isinstance(data, dict) else None
    if not isinstance(result, dict):
        return _inconclusive(
            f"judge output is not a dict (got {type(result).__name__})")
    verdict = result.get("verdict")
    if verdict not in ("pass", "reject", "inconclusive"):
        return _inconclusive(
            f"judge verdict not in pass/reject/inconclusive: {verdict!r}")
    sound = result.get("sound") is True
    raw_flaws = result.get("flaws")
    raw_errors = result.get("errors")
    flaws = [str(item) for item in raw_flaws] if isinstance(raw_flaws, list) else []
    errors = [str(item) for item in raw_errors] if isinstance(raw_errors, list) else []
    if verdict == "pass" and not sound:
        return _inconclusive("judge returned pass with sound != true")
    return {
        "sound": sound,
        "flaws": flaws,
        "verdict": verdict,
        "errors": errors,
    }
