"""Canonical and legacy reasoning-envelope helpers.

Native tokenizers seed Hugging Face-style ``<think>`` output. Legacy
tokenizers keep their trained ``<thought>`` prompt contract. Parsing accepts
either close delimiter, but a seeded completion exposes answer text only after
one close delimiter has actually been generated.
"""

import json
import re
from collections.abc import Mapping
from typing import Any, Optional


CANONICAL_REASONING_TAGS = ("<think>", "</think>")
LEGACY_REASONING_TAGS = ("<thought>", "</thought>")
CANONICAL_REASONING_FORMAT = "think-v1"
LEGACY_REASONING_FORMAT = "thought-legacy"

_LEADING_OPEN_RE = re.compile(r"^\s*<(think|thought)>\s*")
_CLOSE_RE = re.compile(r"</(?:think|thought)>")
_RESERVED_TAG_RE = re.compile(r"</?(?:think|thought)>")


def _encoded_lossless_body(body: str) -> str:
    return json.dumps(body, ensure_ascii=True).replace("<", r"\u003c")


def encode_lossless_reasoning_response(body: str, answer: str) -> str:
    """Serialize the staged think-json-v1 representation without changing text.

    Not registered as a training/checkpoint format yet. This codec performs no
    semantic admission or wrapper normalization, including for empty strings.
    """
    if not isinstance(body, str) or not isinstance(answer, str):
        raise TypeError("lossless reasoning body and answer must be strings")
    return f"<think>{_encoded_lossless_body(body)}</think>\n{answer}"


def decode_lossless_reasoning_response(text: str) -> tuple[str, str]:
    """Decode only the explicit lossless representation, preserving both fields.

    A single newline belongs to the delimiter; additional whitespace belongs to
    the answer. Canonical re-encoding rejects alternate escapes and raw tags.
    Callers must bind the format externally; never infer it from content.
    """
    if not isinstance(text, str):
        raise TypeError("lossless reasoning response must be a string")
    opening = CANONICAL_REASONING_TAGS[0]
    if not text.startswith(opening):
        raise ValueError("lossless response must begin with <think>")
    encoded, delimiter, answer = text[len(opening):].partition("</think>\n")
    if not delimiter or not encoded.startswith('"'):
        raise ValueError("lossless response requires a JSON string and exact delimiter")
    body = json.loads(encoded)
    if not isinstance(body, str) or _encoded_lossless_body(body) != encoded:
        raise ValueError("lossless reasoning body is not canonically encoded")
    return body, answer


def normalize_reasoning_format(reasoning_format: object) -> str:
    """Validate a persisted format; absent pre-P2 metadata means legacy."""
    if reasoning_format is None:
        return LEGACY_REASONING_FORMAT
    if reasoning_format not in (
        CANONICAL_REASONING_FORMAT,
        LEGACY_REASONING_FORMAT,
    ):
        raise ValueError(
            f"unsupported reasoning_format={reasoning_format!r}; expected "
            f"{CANONICAL_REASONING_FORMAT!r} or {LEGACY_REASONING_FORMAT!r}")
    return str(reasoning_format)


def reasoning_format_from_run_config(
    run_config: Optional[Mapping[str, Any]],
) -> str:
    """Resolve a checkpoint's trained format without guessing from its vocab.

    P1 checkpoints may have native ``<think>`` token IDs while still being
    trained on the legacy ``<thought>`` envelope. Therefore a missing format
    field deliberately resolves to legacy.
    """
    if run_config is None:
        return LEGACY_REASONING_FORMAT
    return normalize_reasoning_format(run_config.get("reasoning_format"))


def reasoning_tags_for_format(reasoning_format: object) -> tuple[str, str]:
    """Return delimiters for one explicit or legacy-default format."""
    if normalize_reasoning_format(reasoning_format) == CANONICAL_REASONING_FORMAT:
        return CANONICAL_REASONING_TAGS
    return LEGACY_REASONING_TAGS


def reasoning_tags_for_tokenizer(tokenizer: Any) -> tuple[str, str]:
    """Return the preferred format for a newly trained tokenizer artifact.

    This capability helper must not choose a loaded checkpoint's prompt
    format; use :func:`reasoning_format_from_run_config` for that.
    """
    if bool(getattr(tokenizer, "has_native_think_tokens", False)):
        return CANONICAL_REASONING_TAGS
    return LEGACY_REASONING_TAGS


def reasoning_format_for_tokenizer(tokenizer: Any) -> str:
    """Return the sidecar format identity implied by tokenizer special IDs."""
    if bool(getattr(tokenizer, "has_native_think_tokens", False)):
        return CANONICAL_REASONING_FORMAT
    return LEGACY_REASONING_FORMAT


def prompt_with_reasoning_seed(
    instruction: str,
    tokenizer: Any,
    reasoning_format: object = None,
) -> str:
    """Append the explicitly trained opening delimiter.

    Missing format metadata is legacy by design. Canonical prompting requires
    native IDs so a five-special tokenizer cannot split the control token into
    ordinary BPE pieces.
    """
    normalized = normalize_reasoning_format(reasoning_format)
    if (
        normalized == CANONICAL_REASONING_FORMAT
        and not bool(getattr(tokenizer, "has_native_think_tokens", False))
    ):
        raise ValueError(
            "think-v1 prompting requires native <think>/</think> token IDs")
    open_tag, _ = reasoning_tags_for_format(normalized)
    return f"{instruction}\n{open_tag}\n"


def _body_without_echoed_open(text: str) -> str:
    """Remove one model-echoed opener from a seeded completion body."""
    return _LEADING_OPEN_RE.sub("", text, count=1).strip()


def split_seeded_reasoning_completion(text: str) -> tuple[str, str, bool]:
    """Split a completion generated after a pre-seeded opening delimiter.

    The first canonical or legacy close ends reasoning. Without a close, the
    completion is reasoning-only and the answer is deliberately empty; treating
    a truncated derivation as code would let GRPO reward the wrong channel.
    """
    if not isinstance(text, str):
        raise TypeError(
            "split_seeded_reasoning_completion: text must be str, got "
            f"{type(text).__name__}")
    close = _CLOSE_RE.search(text)
    if close is None:
        return _body_without_echoed_open(text), "", False
    reasoning = _body_without_echoed_open(text[:close.start()])
    return reasoning, text[close.end():].lstrip(), True


def split_reasoning_response(
    text: str,
) -> tuple[Optional[str], str, bool]:
    """Split a full response with a leading canonical or legacy envelope.

    Plain responses remain untouched. A leading but unclosed reasoning envelope
    fails closed with an empty answer instead of leaking its body into code.
    """
    if not isinstance(text, str):
        raise TypeError(
            "split_reasoning_response: text must be str, got "
            f"{type(text).__name__}")
    opening = _LEADING_OPEN_RE.match(text)
    if opening is None:
        return None, text, False
    close = re.search(
        rf"</{re.escape(opening.group(1))}>", text[opening.end():])
    if close is None:
        return text[opening.end():].strip() or None, "", False
    close_start = opening.end() + close.start()
    close_end = opening.end() + close.end()
    reasoning = text[opening.end():close_start].strip() or None
    return reasoning, text[close_end:].lstrip(), True


def validate_canonical_reasoning_response(text: str) -> tuple[str, str]:
    """Validate one canonical training response and return body + answer.

    Only the leading envelope is structural. Tag-shaped text in the answer is
    ordinary answer content and remains untouched.
    """
    if not isinstance(text, str):
        raise TypeError(
            "canonical reasoning response must be str, got "
            f"{type(text).__name__}")
    if not text.startswith(CANONICAL_REASONING_TAGS[0]):
        raise ValueError(
            "response must begin with canonical <think> reasoning envelope")
    close_tag = CANONICAL_REASONING_TAGS[1]
    close_at = text.find(close_tag, len(CANONICAL_REASONING_TAGS[0]))
    if close_at < 0:
        raise ValueError("canonical <think> reasoning envelope is unclosed")
    body = text[len(CANONICAL_REASONING_TAGS[0]):close_at]
    if _RESERVED_TAG_RE.search(body):
        raise ValueError(
            "canonical reasoning body contains nested or mixed reserved tags")
    if not body.strip():
        raise ValueError("canonical reasoning body must not be empty")
    return body.strip(), text[close_at + len(close_tag):].lstrip()


def validate_reasoning_response_for_format(
    text: str,
    reasoning_format: object,
) -> tuple[str, str]:
    """Validate one complete training target against its declared format."""
    normalized = normalize_reasoning_format(reasoning_format)
    if normalized == CANONICAL_REASONING_FORMAT:
        return validate_canonical_reasoning_response(text)
    if not isinstance(text, str):
        raise TypeError(
            "legacy reasoning response must be str, got "
            f"{type(text).__name__}")
    open_tag, close_tag = LEGACY_REASONING_TAGS
    if not text.startswith(open_tag):
        raise ValueError(
            "response must begin with legacy <thought> reasoning envelope")
    close_at = text.find(close_tag, len(open_tag))
    if close_at < 0:
        raise ValueError("legacy <thought> reasoning envelope is unclosed")
    body = text[len(open_tag):close_at]
    if _RESERVED_TAG_RE.search(body):
        raise ValueError(
            "legacy reasoning body contains nested or mixed reserved tags")
    if not body.strip():
        raise ValueError("legacy reasoning body must not be empty")
    return body.strip(), text[close_at + len(close_tag):].lstrip()
