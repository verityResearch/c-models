#!/usr/bin/env python3
"""Profile oss20B candidate generation for strict-C and English tracks."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model_clients import LocalModelClient, ModelClientError, coerce_samples


STRICT_TOPIC_TREE = (
    REPO_ROOT / "strict_c_pipeline" / "src" / "generation" / "topic_tree.py"
)
STRICT_ENGINE = (
    REPO_ROOT / "strict_c_pipeline" / "src" / "verification" / "engine.py"
)
ENGLISH_TOPIC_TREE = (
    REPO_ROOT / "english_meaning_pipeline" / "src" / "generation" / "topic_tree.py"
)
ENGLISH_THOUGHT_GATE = (
    REPO_ROOT / "english_meaning_pipeline" / "src" / "verification" / "thought_gate.py"
)

STRICT_KEYS = ("instruction", "reasoning", "code", "testbench")
ENGLISH_KEYS = ("instruction", "thought", "response")

_SKEL_FN = re.compile(r"\bf_\d+\b")
_SKEL_CASE = re.compile(r"\bE\d{8}\b")
_SKEL_NUM = re.compile(r"\b\d+\b")
_SKEL_WS = re.compile(r"\s+")


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


strict_topics_mod = load_module("oss20b_strict_topics", STRICT_TOPIC_TREE)
strict_engine_mod = load_module("oss20b_strict_engine", STRICT_ENGINE)
english_topics_mod = load_module("oss20b_english_topics", ENGLISH_TOPIC_TREE)
english_gate_mod = load_module("oss20b_english_thought_gate", ENGLISH_THOUGHT_GATE)


def sha256_prefix(text: str, n: int = 16) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:n]


def parse_int_list(text: str) -> List[int]:
    values = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        values.append(int(part))
    if not values:
        raise argparse.ArgumentTypeError("expected at least one integer")
    return values


def parse_float_list(text: str) -> List[float]:
    values = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        values.append(float(part))
    if not values:
        raise argparse.ArgumentTypeError("expected at least one float")
    return values


def choose_topics(track: str, limit: int) -> List[str]:
    topics = (
        strict_topics_mod.get_all_topics()
        if track == "strict_c"
        else english_topics_mod.get_all_topics()
    )
    if limit > 0:
        return topics[:limit]
    return topics


def strict_prompt(topic: str, complexity: int, samples_per_call: int) -> Tuple[str, str]:
    container = "JSON array" if samples_per_call > 1 else "JSON object"
    system = (
        "You generate strict ISO C11 synthetic training candidates. "
        "Return only valid JSON, with no markdown or commentary."
    )
    prompt = (
        f"Topic: {topic}\n"
        f"Complexity tier: {complexity}\n"
        f"Return a {container} containing {samples_per_call} candidate(s). "
        "Each candidate MUST have keys: instruction, reasoning, code, testbench. "
        "The code must be self-contained strict ISO C11 and must not define main. "
        "The testbench must be a complete C translation unit with int main(void), "
        "standard-library includes, a prototype for the function under test, and "
        "at least two distinct input rows with distinct expected outputs. "
        "The reasoning must cite ISO C11, CERT C, MISRA C, or a named C rule and "
        "state the safety invariant. Avoid undefined behavior."
    )
    return system, prompt


def english_prompt(topic: str, complexity: int, samples_per_call: int) -> Tuple[str, str]:
    container = "JSON array" if samples_per_call > 1 else "JSON object"
    system = (
        "You generate English reasoning synthetic training candidates. "
        "Return only valid JSON, with no markdown or commentary."
    )
    prompt = (
        f"Topic: {topic}\n"
        f"Complexity tier: {complexity}\n"
        f"Return a {container} containing {samples_per_call} candidate(s). "
        "Each candidate MUST have keys: instruction, thought, response. "
        "The thought must be substantive, use a formal logic marker such as "
        "first-order logic, FOL, modus ponens, contrapositive, quantifier, or "
        "syllogism, and derive a bounded conclusion. The response must answer "
        "the instruction directly and include one limitation that would change "
        "the answer."
    )
    return system, prompt


def dry_run_text(track: str, topic: str, complexity: int,
                 samples_per_call: int) -> str:
    """Return valid placeholder JSON for endpoint-free profiler tests."""
    items = []
    for i in range(max(1, samples_per_call)):
        if track == "strict_c":
            fn = f"f_{complexity}_{i}"
            items.append({
                "instruction": f"Return {complexity + i} for {topic}.",
                "reasoning": (
                    "ISO C11 and CERT C require a defined scalar return path; "
                    "the invariant is that the function has no side effects."
                ),
                "code": f"int {fn}(void) {{ return {complexity + i}; }}",
                "testbench": (
                    "#include <assert.h>\n"
                    f"int {fn}(void);\n"
                    "int main(void) {\n"
                    f"    assert({fn}() == {complexity + i});\n"
                    "    return 0;\n"
                    "}\n"
                ),
            })
        else:
            items.append({
                "instruction": f"Analyze {topic} at complexity {complexity}.",
                "thought": (
                    "In first-order logic, let P be the stated condition and "
                    "Q be the bounded conclusion. By modus ponens, if P "
                    "implies Q and P holds, Q follows for this case."
                ),
                "response": (
                    f"For {topic}, the conclusion is conditional. It applies "
                    "when the stated condition holds, and it should be weakened "
                    "when the condition or context is missing."
                ),
            })
    return json.dumps(items if samples_per_call > 1 else items[0])


def strict_skeleton(sample: Dict[str, Any]) -> str:
    text = "\n".join(str(sample.get(k, "")) for k in STRICT_KEYS)
    text = _SKEL_FN.sub("f", text)
    text = _SKEL_NUM.sub("N", text)
    text = _SKEL_WS.sub(" ", text)
    return text.strip().casefold()


def english_skeleton(sample: Dict[str, Any], topic: str) -> str:
    category, _, subtopic = topic.partition(":")
    text = "\n".join(str(sample.get(k, "")) for k in ENGLISH_KEYS)
    for value, marker in (
        (topic, "TOPIC"),
        (category.strip(), "CATEGORY"),
        (subtopic.strip(), "SUBTOPIC"),
    ):
        if value:
            text = text.replace(value, marker)
    text = _SKEL_CASE.sub("CASE", text)
    text = _SKEL_NUM.sub("N", text)
    text = _SKEL_WS.sub(" ", text)
    return text.strip().casefold()


def validate_strict_shape(sample: Dict[str, Any]) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    for key in STRICT_KEYS:
        if not isinstance(sample.get(key), str) or not sample[key].strip():
            errors.append(f"missing or empty {key}")
    if "main" in str(sample.get("code", "")):
        errors.append("code appears to mention main")
    if "main" not in str(sample.get("testbench", "")):
        errors.append("testbench does not mention main")
    reasoning = strict_engine_mod.verify_reasoning(
        sample.get("reasoning", ""), require_citation=True)
    if not reasoning.get("passed"):
        errors.extend(reasoning.get("errors", []))
    return not errors, errors


def validate_english_shape(sample: Dict[str, Any]) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    for key in ENGLISH_KEYS:
        if not isinstance(sample.get(key), str) or not sample[key].strip():
            errors.append(f"missing or empty {key}")
    thought = english_gate_mod.verify_thought(
        sample.get("thought", ""), require_citation=True)
    if not thought.get("passed"):
        errors.extend(thought.get("errors", []))
    if len(str(sample.get("response", "")).split()) < 20:
        errors.append("response too short")
    return not errors, errors


def sample_fingerprint(track: str, sample: Dict[str, Any]) -> str:
    fields = STRICT_KEYS if track == "strict_c" else ENGLISH_KEYS
    payload = {key: sample.get(key, "") for key in fields}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()


def profile_cell(client: LocalModelClient, track: str, topics: Sequence[str], *,
                 complexity: int,
                 samples_per_cell: int,
                 samples_per_call: int,
                 temperature: float,
                 top_p: float,
                 max_tokens: int,
                 reasoning_effort: str,
                 dry_run: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    fingerprints: set[str] = set()
    skeletons: set[str] = set()
    failures = Counter()
    parsed = 0
    accepted_shape = 0
    request_count = 0
    errors = 0
    elapsed_total = 0.0
    topic_index = 0

    while parsed < samples_per_cell:
        topic = topics[topic_index % len(topics)]
        topic_index += 1
        system, prompt = (
            strict_prompt(topic, complexity, samples_per_call)
            if track == "strict_c"
            else english_prompt(topic, complexity, samples_per_call)
        )
        prompt_hash = sha256_prefix(system + "\n" + prompt)
        request_count += 1

        if dry_run:
            texts = [dry_run_text(track, topic, complexity, samples_per_call)]
            elapsed = 0.0
            provider = client.resolve_provider()
            endpoint = client.base_url
        else:
            try:
                response = client.generate(
                    system, prompt, temperature=temperature, top_p=top_p,
                    max_tokens=max_tokens, samples_per_call=samples_per_call,
                    json_mode=True,
                    reasoning_effort=(reasoning_effort or None),
                )
                texts = response.texts
                elapsed = response.elapsed_s
                provider = response.provider
                endpoint = response.endpoint
            except ModelClientError as exc:
                errors += 1
                failures["request_error"] += 1
                events.append({
                    "event": "request_error",
                    "track": track,
                    "topic": topic,
                    "complexity": complexity,
                    "samples_per_call": samples_per_call,
                    "temperature": temperature,
                    "error": str(exc),
                    "prompt_hash": prompt_hash,
                })
                if errors >= 3:
                    break
                continue

        elapsed_total += elapsed
        required = STRICT_KEYS if track == "strict_c" else ENGLISH_KEYS
        samples = coerce_samples(texts, required)
        if not samples:
            failures["parse_failure"] += 1
        for sample in samples:
            if parsed >= samples_per_cell:
                break
            parsed += 1
            sample["topic"] = sample.get("topic", topic)
            ok, validation_errors = (
                validate_strict_shape(sample)
                if track == "strict_c"
                else validate_english_shape(sample)
            )
            if ok:
                accepted_shape += 1
            else:
                for err in validation_errors:
                    failures[err] += 1
            fp = sample_fingerprint(track, sample)
            skeleton = (
                strict_skeleton(sample)
                if track == "strict_c"
                else english_skeleton(sample, topic)
            )
            duplicate = fp in fingerprints
            fingerprints.add(fp)
            skeletons.add(skeleton)
            events.append({
                "event": "sample",
                "track": track,
                "model": client.model,
                "provider": provider,
                "endpoint": endpoint,
                "topic": topic,
                "complexity": complexity,
                "samples_per_call": samples_per_call,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
                "prompt_hash": prompt_hash,
                "shape_passed": ok,
                "validation_errors": validation_errors,
                "fingerprint": fp,
                "duplicate_fingerprint": duplicate,
                "skeleton_id": sha256_prefix(skeleton),
                "sample": sample,
            })

    summary = {
        "event": "cell_summary",
        "track": track,
        "model": client.model,
        "complexity": complexity,
        "samples_per_call": samples_per_call,
        "temperature": temperature,
        "requested_samples": samples_per_cell,
        "parsed_samples": parsed,
        "shape_passed": accepted_shape,
        "shape_pass_rate": accepted_shape / parsed if parsed else 0.0,
        "request_count": request_count,
        "request_errors": errors,
        "duplicate_rate": (
            (parsed - len(fingerprints)) / parsed if parsed else 0.0
        ),
        "unique_fingerprints": len(fingerprints),
        "unique_skeletons": len(skeletons),
        "unique_skeleton_rate": len(skeletons) / parsed if parsed else 0.0,
        "elapsed_s": elapsed_total,
        "failures": dict(failures),
    }
    return events, summary


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Profile oss20B candidate generation across tracks."
    )
    parser.add_argument("--track", choices=["strict_c", "english", "both"],
                        default="both")
    parser.add_argument("--model", default=os.getenv("OSS20B_MODEL", "gpt-oss:20b"))
    parser.add_argument("--base-url", default=os.getenv(
        "OSS20B_BASE_URL", "http://localhost:11434"))
    parser.add_argument("--provider", default=os.getenv(
        "OSS20B_PROVIDER", "auto"), choices=["auto", "openai", "ollama", "prompt"])
    parser.add_argument("--api-key", default=os.getenv("OSS20B_API_KEY", "local"))
    parser.add_argument("--out", default="")
    parser.add_argument("--samples-per-cell", type=int, default=25)
    parser.add_argument("--samples-per-call", type=parse_int_list, default=[1])
    parser.add_argument("--complexities", type=parse_int_list, default=[0, 1])
    parser.add_argument("--temperatures", type=parse_float_list, default=[0.2])
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--reasoning-effort", default="")
    parser.add_argument("--topic-limit", type=int, default=0)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument(
        "--ollama-num-gpu",
        type=int,
        default=(int(os.environ["OSS20B_OLLAMA_NUM_GPU"])
                 if os.getenv("OSS20B_OLLAMA_NUM_GPU") else None),
        help="Ollama option num_gpu. Use 0 to force CPU when GPU is busy.",
    )
    parser.add_argument(
        "--ollama-num-ctx",
        type=int,
        default=(int(os.environ["OSS20B_OLLAMA_NUM_CTX"])
                 if os.getenv("OSS20B_OLLAMA_NUM_CTX") else None),
        help="Ollama option num_ctx. Lower values reduce memory pressure.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    tracks = ["strict_c", "english"] if args.track == "both" else [args.track]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(args.out) if args.out else (
        REPO_ROOT / "docs" / "reports" / "oss20b" / f"profile_{stamp}.jsonl"
    )
    client = LocalModelClient(
        base_url=args.base_url,
        model=args.model,
        provider=args.provider,
        api_key=args.api_key,
        timeout_s=args.timeout_s,
        ollama_num_gpu=args.ollama_num_gpu,
        ollama_num_ctx=args.ollama_num_ctx,
    )

    all_summaries: List[Dict[str, Any]] = []
    for track in tracks:
        topics = choose_topics(track, args.topic_limit)
        for complexity in args.complexities:
            for samples_per_call in args.samples_per_call:
                for temperature in args.temperatures:
                    events, summary = profile_cell(
                        client, track, topics,
                        complexity=complexity,
                        samples_per_cell=max(1, args.samples_per_cell),
                        samples_per_call=max(1, samples_per_call),
                        temperature=temperature,
                        top_p=args.top_p,
                        max_tokens=args.max_tokens,
                        reasoning_effort=args.reasoning_effort,
                        dry_run=args.dry_run,
                    )
                    write_jsonl(out, events + [summary])
                    all_summaries.append(summary)
                    print(json.dumps(summary, sort_keys=True), flush=True)

    print(json.dumps({
        "out": str(out),
        "cells": len(all_summaries),
        "tracks": tracks,
        "dry_run": args.dry_run,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
