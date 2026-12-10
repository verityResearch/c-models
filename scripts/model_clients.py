#!/usr/bin/env python3
"""Small stdlib HTTP client for local model profiling scripts."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence


class ModelClientError(RuntimeError):
    """Raised when a local model endpoint cannot satisfy a request."""


@dataclass
class ModelResponse:
    """Normalized model response."""

    texts: List[str]
    raw: Dict[str, Any]
    elapsed_s: float
    provider: str
    endpoint: str


@dataclass
class LocalModelClient:
    """Provider-neutral client for OpenAI-compatible, Ollama, and /prompt APIs."""

    base_url: str
    model: str = "oss20B"
    provider: str = "auto"
    api_key: str = "local"
    timeout_s: float = 120.0
    ollama_num_gpu: Optional[int] = None
    ollama_num_ctx: Optional[int] = None
    default_headers: Dict[str, str] = field(default_factory=dict)

    def resolve_provider(self) -> str:
        if self.provider != "auto":
            return self.provider
        url = self.base_url.rstrip("/")
        if url.endswith("/v1"):
            return "openai"
        if "11434" in url:
            return "ollama"
        return "prompt"

    def _post_json(self, endpoint: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        headers.update(self.default_headers)
        req = urllib.request.Request(endpoint, data=body, headers=headers,
                                     method="POST")
        started = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw_body = resp.read().decode("utf-8", errors="replace")
                data = json.loads(raw_body)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise ModelClientError(
                f"HTTP {exc.code} from {endpoint}: {detail[:500]}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise ModelClientError(f"{type(exc).__name__}: {exc}") from exc
        data["_elapsed_s"] = time.monotonic() - started
        return data

    def generate(self, system: str, prompt: str, *,
                 temperature: float = 0.2,
                 top_p: float = 0.9,
                 max_tokens: int = 1024,
                 samples_per_call: int = 1,
                 json_mode: bool = True,
                 reasoning_effort: Optional[str] = None) -> ModelResponse:
        provider = self.resolve_provider()
        if provider == "openai":
            return self._generate_openai(
                system, prompt, temperature=temperature, top_p=top_p,
                max_tokens=max_tokens, samples_per_call=samples_per_call,
                json_mode=json_mode, reasoning_effort=reasoning_effort)
        if provider == "ollama":
            return self._generate_ollama(
                system, prompt, temperature=temperature, top_p=top_p,
                max_tokens=max_tokens, samples_per_call=samples_per_call,
                json_mode=json_mode)
        if provider == "prompt":
            return self._generate_prompt(
                system, prompt, temperature=temperature, max_tokens=max_tokens,
                samples_per_call=samples_per_call, json_mode=json_mode)
        raise ModelClientError(f"unsupported provider: {provider}")

    def _generate_openai(self, system: str, prompt: str, *,
                         temperature: float,
                         top_p: float,
                         max_tokens: int,
                         samples_per_call: int,
                         json_mode: bool,
                         reasoning_effort: Optional[str]) -> ModelResponse:
        endpoint = self.base_url.rstrip("/") + "/chat/completions"
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "n": max(1, samples_per_call),
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        data = self._post_json(endpoint, payload)
        texts = []
        for choice in data.get("choices", []) or []:
            msg = choice.get("message", {}) if isinstance(choice, dict) else {}
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                texts.append(content)
        return ModelResponse(texts, data, data.get("_elapsed_s", 0.0),
                             "openai", endpoint)

    def _generate_ollama(self, system: str, prompt: str, *,
                         temperature: float,
                         top_p: float,
                         max_tokens: int,
                         samples_per_call: int,
                         json_mode: bool) -> ModelResponse:
        endpoint = self.base_url.rstrip("/") + "/api/chat"
        texts: List[str] = []
        first_raw: Dict[str, Any] = {}
        elapsed = 0.0
        for _ in range(max(1, samples_per_call)):
            payload: Dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "top_p": top_p,
                    "num_predict": max_tokens,
                },
            }
            if self.ollama_num_gpu is not None:
                payload["options"]["num_gpu"] = self.ollama_num_gpu
            if self.ollama_num_ctx is not None:
                payload["options"]["num_ctx"] = self.ollama_num_ctx
            if json_mode:
                payload["format"] = "json"
            data = self._post_json(endpoint, payload)
            if not first_raw:
                first_raw = data
            elapsed += data.get("_elapsed_s", 0.0)
            msg = data.get("message", {})
            content = msg.get("content") if isinstance(msg, dict) else None
            if isinstance(content, str) and content.strip():
                texts.append(content)
        return ModelResponse(texts, first_raw, elapsed, "ollama", endpoint)

    def _generate_prompt(self, system: str, prompt: str, *,
                         temperature: float,
                         max_tokens: int,
                         samples_per_call: int,
                         json_mode: bool) -> ModelResponse:
        endpoint = self.base_url.rstrip("/") + "/prompt"
        payload = {
            "prompt": prompt,
            "system": system,
            "json": bool(json_mode),
            "n": max(1, samples_per_call),
            "temperature": temperature,
            "maxTokens": max_tokens,
            "timeoutMs": int(self.timeout_s * 1000),
        }
        data = self._post_json(endpoint, payload)
        texts: List[str] = []
        if isinstance(data.get("output"), dict):
            texts.append(json.dumps(data["output"]))
        elif isinstance(data.get("output"), str):
            texts.append(data["output"])
        for item in data.get("outputs", []) or []:
            if not isinstance(item, dict):
                continue
            output = item.get("output")
            if isinstance(output, dict):
                texts.append(json.dumps(output))
            elif isinstance(output, str):
                texts.append(output)
        return ModelResponse(texts, data, data.get("_elapsed_s", 0.0),
                             "prompt", endpoint)


def extract_json_objects(text: str) -> List[Dict[str, Any]]:
    """Extract object(s) from a model response.

    Handles a single object, an array of objects, fenced JSON, and several
    adjacent JSON objects separated by newlines or prose.
    """
    cleaned = _strip_code_fences(text.strip())
    direct = _decode_json_payload(cleaned)
    if direct is not None:
        return direct

    objects: List[Dict[str, Any]] = []
    decoder = json.JSONDecoder()
    idx = 0
    while idx < len(cleaned):
        brace = cleaned.find("{", idx)
        if brace < 0:
            break
        try:
            value, end = decoder.raw_decode(cleaned[brace:])
        except json.JSONDecodeError:
            idx = brace + 1
            continue
        if isinstance(value, dict):
            objects.append(value)
        elif isinstance(value, list):
            objects.extend(item for item in value if isinstance(item, dict))
        idx = brace + end
    return objects


def _strip_code_fences(text: str) -> str:
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    return match.group(1).strip() if match else text


def _decode_json_payload(text: str) -> Optional[List[Dict[str, Any]]]:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return None
    if isinstance(value, dict):
        return [value]
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    return []


def coerce_samples(texts: Sequence[str],
                   required_keys: Sequence[str]) -> List[Dict[str, Any]]:
    """Parse and filter model texts by required top-level keys."""
    samples: List[Dict[str, Any]] = []
    for text in texts:
        for obj in extract_json_objects(text):
            normalized = dict(obj)
            if "premise" in normalized and "thought" not in normalized:
                normalized["thought"] = normalized.pop("premise")
            if "logic" in normalized and "thought" not in normalized:
                normalized["thought"] = normalized.pop("logic")
            if all(key in normalized for key in required_keys):
                samples.append(normalized)
    return samples
