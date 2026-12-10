import aiohttp
import json
from typing import Any, Dict, List, Optional

from src.config import resolve_prompt_base_url
from src.verification.authority_transport import (
    capture_authority_evidence,
    decode_judge_json,
    prepare_authority_request,
)
from src.verification.judge_prompts import adversarial_judge_prompts
from src.verification.prompt_safety import new_marker


def coerce_bool(value: Any) -> bool:
    """Fail-closed coercion of an LLM 'passed'-style verdict to a real bool.

    The judge may return a Python bool, a 0/1, or a string like 'true'/'false'. A bare
    `result.get('passed', False)` treats the string 'false' as truthy -> a false PASS.
    Anything not clearly affirmative is treated as NOT passed (a judge must fail closed)."""
    if isinstance(value, bool):
        return value
    # Fail-closed on numerics: ONLY an exact 1 is affirmative. The old `value != 0`
    # treated -1, 2, 0.5, and NaN as approval (NaN != 0 is True) -- a judge returning NaN
    # from a parse error read as PASS. (bool is handled above, so this is non-bool ints.)
    if isinstance(value, int):
        return value == 1
    if isinstance(value, float):
        return value == 1.0
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "1", "pass", "passed", "valid", "y"}
    return False


def parse_bool_verdict(value: Any) -> Optional[bool]:
    """Distinguish explicit approval/rejection from missing or malformed evidence."""
    if coerce_bool(value):
        return True
    if isinstance(value, (bool, int, float)) and value == 0:
        return False
    if isinstance(value, str) and value.strip().lower() in {
            "false", "no", "0", "fail", "failed", "invalid", "n"}:
        return False
    return None


class AdversarialJudge:
    """
    Implements multi-agent adversarial judging using the Production LAN API.
    """
    def __init__(self, api_key: str, model_name: str = "gpt-4o",
                 base_url: Optional[str] = None, temperature: float = 0.2):
        self.api_key = api_key
        # Telemetry label for the validator tier; NOT transmitted (the prompt API selects the
        # responder server-side and rejects unknown fields). Choose the tier via base_url.
        self.model_name = model_name
        self.base_url = resolve_prompt_base_url(
            base_url, role="AdversarialJudge prompt API")
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
            raise ValueError("judge temperature must be numeric")
        if not 0 <= temperature <= 2:
            raise ValueError("judge temperature must be in [0, 2]")
        self.temperature = float(temperature)

    async def _call_llm(
        self,
        system_prompt: str,
        user_prompt: str,
        authority_context: Any = None,
    ) -> Dict[str, Any]:
        payload = {
            "prompt": user_prompt,
            "system": system_prompt,
            "json": True,
            "temperature": self.temperature,
            "timeoutMs": 600000
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        authority_request = None
        if authority_context is not None:
            authority_headers, authority_request = prepare_authority_request(
                authority_context,
                role="semantic_adversarial",
                layer="adversarial",
                endpoint=self.base_url,
                payload=payload,
            )
            headers.update(authority_headers)
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=payload["timeoutMs"] / 1000 + 60, sock_connect=30)) as session:
            async with session.post(f"{self.base_url}/prompt", headers=headers, json=payload) as resp:
                if resp.status != 200:
                    text = await resp.text()
                    raise RuntimeError(f"Adversarial API failed ({resp.status}): {text}")
                data = await resp.json(loads=decode_judge_json)
                out = data.get("output")
                # Always hand back a dict so callers can use .get() without None-guards.
                output = out if isinstance(out, dict) else {}
                if authority_request is None:
                    return output
                return {
                    "output": output,
                    "authority_evidence": capture_authority_evidence(
                        authority_request, data),
                    "receipt_present": isinstance(
                        data.get("authority_receipt"), dict),
                }

    async def judge_adversarial(
        self,
        instruction: str,
        response: str,
        authority_context: Any = None,
    ) -> Dict[str, Any]:
        """
        Executes a Unified Adversarial Loop in a single high-pressure call.
        Reduces latency by merging Prosecution, Defense, and Verdict roles.
        """
        marker = new_marker()
        system_prompt, user_prompt = adversarial_judge_prompts(
            instruction, response, marker=marker)

        # Fail closed on transport/API errors too: _call_llm raises on non-200 and can
        # raise aiohttp timeout/connection errors. An unreachable judge must REJECT, not
        # crash the caller (matches the semantic judge's non-200 handling).
        try:
            if authority_context is None:
                verdict = await self._call_llm(system_prompt, user_prompt)
                authority_evidence = None
            else:
                transport = await self._call_llm(
                    system_prompt,
                    user_prompt,
                    authority_context=authority_context,
                )
                verdict = transport.get("output", {})
                authority_evidence = transport.get("authority_evidence")
                if transport.get("receipt_present") is not True:
                    return {
                        "passed": False,
                        "high_judge_reasoning": (
                            "Authenticated adversarial-judge receipt missing "
                            "(fail-closed)"),
                        "prosecution": {"indictment": None},
                        "defense": {"defense": None},
                        "authority_evidence": authority_evidence,
                    }
        except Exception as exc:
            return {
                "passed": False,
                "high_judge_reasoning": f"Adversarial judge unavailable: {exc}",
                "prosecution": {"indictment": None},
                "defense": {"defense": None},
            }

        raw_verdict = verdict.get("passed") if isinstance(verdict, dict) else None
        affirmative = parse_bool_verdict(raw_verdict)
        if affirmative is None:
            # Missing evidence is fail-closed, but not a negative quality label.
            result = {
                "passed": False,
                "high_judge_reasoning": "Adversarial judge unavailable: missing or malformed passed verdict.",
                "prosecution": {"indictment": None},
                "defense": {"defense": None},
            }
            if authority_evidence is not None:
                result["authority_evidence"] = authority_evidence
            return result

        result = {
            "passed": affirmative,
            "high_judge_reasoning": str(verdict.get("reasoning", "")),
            "prosecution": {"indictment": verdict.get("indictment")},
            "defense": {"defense": verdict.get("defense")}
        }
        if authority_evidence is not None:
            result["authority_evidence"] = authority_evidence
        return result
