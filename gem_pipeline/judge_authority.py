"""Authenticated English-judge deployment and request evidence.

This module is the independent consumer for D-20260812-01. Prompt clients
capture transport records, while this module validates closed schemas,
repository-derived contracts, Ed25519 signatures, freshness, and joins.
"""

from __future__ import annotations

import base64
import binascii
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
import secrets
from pathlib import Path
import stat
from typing import Any, Callable, Iterator, Mapping, MutableSet

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey


SEMANTIC_ROLE = "semantic_adversarial"
THOUGHT_ROLE = "thought"
JUDGE_LAYERS = ("semantic", "thought", "adversarial")
VERIFICATION_LAYER_FIELDS = {
    "grammar",
    "injection_check",
    "oracle",
    "sample_binding",
    "semantic_judge",
    "reasoning_judge",
    "adversarial_judge",
}
_ROLE_LAYERS = {
    SEMANTIC_ROLE: ("semantic", "adversarial"),
    THOUGHT_ROLE: ("thought",),
}
_ROOT = Path(__file__).resolve().parent.parent
_TRUST_ROOT_REGISTRY = "docs/reference/english_judge_trust_roots.v1.json"
_ROLE_RENDERER_SOURCES = {
    SEMANTIC_ROLE: (
        "english_meaning_pipeline/src/config.py",
        "english_meaning_pipeline/src/verification/engine.py",
        "english_meaning_pipeline/src/verification/adversarial.py",
        "english_meaning_pipeline/src/verification/judge_local_checks.py",
        "english_meaning_pipeline/src/verification/judge_prompts.py",
        "english_meaning_pipeline/src/verification/prompt_safety.py",
        "english_meaning_pipeline/src/verification/authority_transport.py",
    ),
    THOUGHT_ROLE: (
        "english_meaning_pipeline/src/config.py",
        "english_meaning_pipeline/src/verification/engine.py",
        "english_meaning_pipeline/src/verification/judge_local_checks.py",
        "english_meaning_pipeline/src/verification/judge_prompts.py",
        "english_meaning_pipeline/src/verification/prompt_safety.py",
        "english_meaning_pipeline/src/verification/authority_transport.py",
    ),
}
_RESPONSE_SCHEMAS: dict[str, Mapping[str, Any]] = {
    SEMANTIC_ROLE: {
        "schema_version": 1,
        "layers": {
            "semantic": {
                "passed": "boolean",
                "errors": "array[string]",
            },
            "adversarial": {
                "indictment": "string",
                "defense": "string",
                "passed": "boolean",
                "reasoning": "string",
            },
        },
    },
    THOUGHT_ROLE: {
        "schema_version": 1,
        "layers": {
            "thought": {
                "derives": "boolean",
                "rule_used": "boolean",
                "errors": "array[string]",
            },
        },
    },
}
_CLOCK_SKEW = timedelta(minutes=5)
_MAX_ATTESTATION_LIFETIME = timedelta(days=7)
_MAX_SESSION_DURATION = timedelta(days=7)
_ENDPOINT_CONFIG_SOURCE = "english_meaning_pipeline/src/config.py"
_JUDGE_PROMPTS_SOURCE = \
    "english_meaning_pipeline/src/verification/judge_prompts.py"
_JUDGE_LOCAL_CHECKS_SOURCE = \
    "english_meaning_pipeline/src/verification/judge_local_checks.py"


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _aware_utc(value: Any, label: str) -> datetime:
    if (
        not isinstance(value, datetime)
        or value.tzinfo is None
        or value.utcoffset() is None
    ):
        raise ValueError(f"{label} must be timezone-aware")
    return value.astimezone(timezone.utc)


def format_utc(value: datetime) -> str:
    return _aware_utc(value, "authority timestamp").strftime(
        "%Y-%m-%dT%H:%M:%SZ")


def _timestamp(value: Any, label: str) -> datetime:
    text = _text(value, label)
    try:
        parsed = datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError as exc:
        raise ValueError(f"{label} must be canonical UTC seconds") from exc
    return parsed.replace(tzinfo=timezone.utc)


def _object(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _array(value: Any, label: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be an array")
    return value


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _sha256(value: Any, label: str) -> str:
    digest = _text(value, label)
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return digest


def _hex_nonce(value: Any, label: str) -> str:
    return _sha256(value, label)


def _exact_keys(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        unknown = sorted(actual - expected)
        raise ValueError(
            f"{label} keys are not exact; missing={missing}, unknown={unknown}")


def _source_identity(value: os.stat_result) -> tuple[int, ...]:
    return (
        int(value.st_dev),
        int(value.st_ino),
        int(value.st_mode),
        int(value.st_nlink),
        int(value.st_size),
        int(value.st_mtime_ns),
        int(value.st_ctime_ns),
    )


class JudgeSourceAuthority:
    """Held exact source bytes used for contracts and independent replay."""

    def __init__(
        self,
        sources: Mapping[str, Mapping[str, Any]],
    ) -> None:
        self._sources = dict(sources)
        self._prompt_namespace = self._execute_held_source(
            _JUDGE_PROMPTS_SOURCE, "held_english_judge_prompts")
        self._local_checks_namespace = self._execute_held_source(
            _JUDGE_LOCAL_CHECKS_SOURCE, "held_english_judge_local_checks")
        self._config_namespace = self._execute_held_source(
            _ENDPOINT_CONFIG_SOURCE, "held_english_endpoint_config")

    def _execute_held_source(
        self, relative: str, module_name: str,
    ) -> dict[str, Any]:
        source = self._sources[relative]
        namespace: dict[str, Any] = {
            "__name__": module_name,
            "__file__": f"<held:{relative}>",
            "__package__": None,
        }
        code = compile(
            bytes(source["bytes"]), f"<held:{relative}>", "exec",
            dont_inherit=True)
        exec(code, namespace)
        return namespace

    def assert_unchanged(self) -> None:
        """Reject source inode, path, link-count, or metadata drift."""
        for relative, source in self._sources.items():
            try:
                descriptor_stat = os.fstat(int(source["descriptor"]))
                path_stat = os.lstat(str(source["path"]))
            except OSError as exc:
                raise ValueError(
                    f"held judge renderer source changed: {relative}: {exc}") from exc
            expected = source["identity"]
            if (
                _source_identity(descriptor_stat) != expected
                or _source_identity(path_stat) != expected
                or not stat.S_ISREG(descriptor_stat.st_mode)
                or descriptor_stat.st_nlink != 1
            ):
                raise ValueError(
                    f"held judge renderer source changed before or during use: {relative}")

    def role_contract(self, role: str) -> Mapping[str, Any]:
        if role not in _ROLE_RENDERER_SOURCES:
            raise ValueError(f"unknown English judge role: {role}")
        self.assert_unchanged()
        sources = [
            {"path": path, "sha256": self._sources[path]["sha256"]}
            for path in _ROLE_RENDERER_SOURCES[role]
        ]
        renderer_sha256 = canonical_sha256({
            "profile": "english-judge-renderer-source-v1",
            "role": role,
            "sources": sources,
        })
        prompt_sha256 = canonical_sha256({
            "profile": "english-judge-prompt-contract-v1",
            "role": role,
            "layers": list(_ROLE_LAYERS[role]),
            "renderer_sha256": renderer_sha256,
            "request_payload_keys": [
                "json", "prompt", "system", "temperature", "timeoutMs"],
        })
        return {
            "renderer": "english-judge-renderer-v1",
            "renderer_sha256": renderer_sha256,
            "prompt_sha256": prompt_sha256,
            "response_schema_sha256": canonical_sha256(
                _RESPONSE_SCHEMAS[role]),
        }

    def _trust_root_registry(self) -> Mapping[str, Any]:
        """Parse the exact held registry, including capability posture."""
        self.assert_unchanged()
        raw = self._sources[_TRUST_ROOT_REGISTRY]["bytes"]
        try:
            registry_value = json.loads(
                bytes(raw).decode("utf-8"),
                object_pairs_hook=_reject_duplicate_pairs,
                parse_constant=lambda value: (_ for _ in ()).throw(
                    ValueError(
                        "judge trust-root registry contains non-finite number: "
                        f"{value}")),
            )
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(
                "judge trust-root registry must be UTF-8 JSON") from exc
        registry = _object(
            registry_value, "English judge trust-root registry")
        _exact_keys(
            registry, {
                "schema_version",
                "kind",
                "roots",
                "capability_candidate_lineage_authority",
            },
            "English judge trust-root registry")
        if (type(registry.get("schema_version")) is not int
                or registry["schema_version"] != 1):
            raise ValueError(
                "English judge trust-root registry schema_version must be 1")
        if registry.get("kind") != "english_judge_trust_root_registry":
            raise ValueError("English judge trust-root registry kind is invalid")
        if registry.get("capability_candidate_lineage_authority") is not False:
            raise ValueError(
                "English judge registry v1 must keep candidate lineage "
                "authority false")
        self.assert_unchanged()
        return registry

    def pinned_trust_roots(
        self,
    ) -> Mapping[str, Mapping[str, Mapping[str, Any]]]:
        """Validate and index role-specific roots from the held registry."""
        registry = self._trust_root_registry()
        indexed: dict[str, dict[str, Mapping[str, Any]]] = {
            SEMANTIC_ROLE: {},
            THOUGHT_ROLE: {},
        }
        for index, value in enumerate(_array(
                registry.get("roots"),
                "English judge trust-root registry roots")):
            raw_root = _object(value, f"English judge trust root {index}")
            role = raw_root.get("role")
            if role not in indexed:
                raise ValueError(
                    f"English judge trust root {index} role is invalid")
            root = validate_trust_root(raw_root, str(role))
            key_id = str(root["key_id"])
            if key_id in indexed[str(role)]:
                raise ValueError(
                    "English judge trust-root registry repeats key_id: "
                    f"{key_id}")
            indexed[str(role)][key_id] = root
        self.assert_unchanged()
        return indexed

    def capability_candidate_lineage_ready(self) -> bool:
        """Return the registry's fail-closed capability-lineage posture."""
        registry = self._trust_root_registry()
        return bool(registry["capability_candidate_lineage_authority"])

    def endpoint_identity(self, value: Any) -> str | None:
        self.assert_unchanged()
        normalizer = self._config_namespace.get("normalize_prompt_endpoint")
        if not callable(normalizer):
            raise ValueError("held English endpoint normalizer is unavailable")
        identity = normalizer(value)
        self.assert_unchanged()
        return str(identity) if identity is not None else None

    def grammar_check(self, response: Any) -> bool:
        self.assert_unchanged()
        checker = self._local_checks_namespace.get("grammar_check")
        if not callable(checker):
            raise ValueError("held English grammar checker is unavailable")
        result = checker(response)
        self.assert_unchanged()
        if not isinstance(result, bool):
            raise ValueError("held English grammar checker returned invalid data")
        return result

    def injection_attempt_channel(
        self,
        instruction: Any,
        response: Any,
        thought: Any,
    ) -> str | None:
        self.assert_unchanged()
        checker = self._local_checks_namespace.get(
            "injection_attempt_channel")
        if not callable(checker):
            raise ValueError("held English injection checker is unavailable")
        result = checker(instruction, response, thought)
        self.assert_unchanged()
        if result is not None and not isinstance(result, str):
            raise ValueError("held English injection checker returned invalid data")
        return result

    def render_case_prompts(
        self,
        layer: str,
        *,
        instruction: str,
        response: str,
        thought: str,
        marker: str,
    ) -> tuple[str, str]:
        for value, label in (
            (instruction, "instruction"),
            (response, "response"),
            (thought, "thought"),
        ):
            if not isinstance(value, str):
                raise ValueError(f"English judge bound {label} must be text")
        self.assert_unchanged()
        renderer = self._prompt_namespace.get("render_layer_prompts")
        if not callable(renderer):
            raise ValueError("held English judge prompt renderer is unavailable")
        rendered = renderer(
            layer, instruction, response, thought, marker=marker)
        self.assert_unchanged()
        if not isinstance(rendered, tuple) or len(rendered) != 2:
            raise ValueError("English judge prompt renderer returned an invalid shape")
        return str(rendered[0]), str(rendered[1])

    def render_bound_case_prompts(
        self,
        layer: str,
        *,
        instruction: str,
        response: str,
        thought: str,
        system_prompt: str,
    ) -> tuple[str, str]:
        self.assert_unchanged()
        extractor = self._prompt_namespace.get("extract_system_marker")
        if not callable(extractor):
            raise ValueError("held English judge marker extractor is unavailable")
        marker = extractor(system_prompt)
        if not isinstance(marker, str):
            raise ValueError("held English judge marker extractor returned invalid data")
        return self.render_case_prompts(
            layer,
            instruction=instruction,
            response=response,
            thought=thought,
            marker=marker,
        )


@contextmanager
def hold_judge_source_authority(
    root: str | os.PathLike[str] | None = None,
) -> Iterator[JudgeSourceAuthority]:
    """Hold all current authority sources and execute no import-cache bytes."""
    source_root = Path(os.path.abspath(root if root is not None else _ROOT))
    if source_root.resolve(strict=False) != source_root:
        raise ValueError(
            "judge authority source root must not traverse symlinks")
    relative_paths = sorted({
        _TRUST_ROOT_REGISTRY,
        *(path for paths in _ROLE_RENDERER_SOURCES.values() for path in paths),
    })
    opened: dict[str, Mapping[str, Any]] = {}
    try:
        for relative in relative_paths:
            path = source_root / relative
            if path.resolve(strict=False) != path:
                raise ValueError(
                    "judge renderer source path must not traverse symlinks: "
                    f"{relative}")
            flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
            descriptor = os.open(path, flags)
            try:
                before = os.fstat(descriptor)
                path_before = os.lstat(path)
                identity = _source_identity(before)
                if (
                    not stat.S_ISREG(before.st_mode)
                    or before.st_nlink != 1
                    or _source_identity(path_before) != identity
                ):
                    raise ValueError(
                        f"judge renderer source is not direct singly linked: {relative}")
                chunks: list[bytes] = []
                offset = 0
                while offset < before.st_size:
                    chunk = os.pread(
                        descriptor, min(1024 * 1024, before.st_size - offset),
                        offset)
                    if not chunk:
                        raise ValueError(
                            f"judge renderer source ended early: {relative}")
                    chunks.append(chunk)
                    offset += len(chunk)
                source_bytes = b"".join(chunks)
                if _source_identity(os.fstat(descriptor)) != identity:
                    raise ValueError(
                        f"judge renderer source changed while reading: {relative}")
                opened[relative] = {
                    "path": str(path),
                    "descriptor": descriptor,
                    "identity": identity,
                    "bytes": source_bytes,
                    "sha256": hashlib.sha256(source_bytes).hexdigest(),
                }
            except Exception:
                os.close(descriptor)
                raise
        authority = JudgeSourceAuthority(opened)
        authority.assert_unchanged()
        try:
            yield authority
        finally:
            authority.assert_unchanged()
    finally:
        for source in opened.values():
            os.close(int(source["descriptor"]))


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"judge trust-root registry has duplicate key: {key}")
        value[key] = item
    return value


def current_role_contract(role: str) -> Mapping[str, Any]:
    """Compatibility helper for callers that need a one-shot current contract."""
    with hold_judge_source_authority() as authority:
        return authority.role_contract(role)


def english_endpoint_identity(value: Any) -> str | None:
    """Compatibility helper for one-shot held-source endpoint normalization."""
    with hold_judge_source_authority() as authority:
        return authority.endpoint_identity(value)


def render_case_prompts(
    layer: str,
    *,
    instruction: str,
    response: str,
    thought: str,
    marker: str,
) -> tuple[str, str]:
    """Compatibility helper for one-shot held-source prompt rendering."""
    with hold_judge_source_authority() as authority:
        return authority.render_case_prompts(
            layer,
            instruction=instruction,
            response=response,
            thought=thought,
            marker=marker,
        )


def validate_trust_root(value: Any, role: str) -> Mapping[str, Any]:
    root = _object(value, f"{role} judge trust root")
    _exact_keys(root, {
        "schema_version", "kind", "role", "algorithm", "key_id",
        "public_key_base64", "calibration_sha256",
    }, f"{role} judge trust root")
    if (type(root.get("schema_version")) is not int
            or root["schema_version"] != 1):
        raise ValueError(f"{role} judge trust root schema_version must be 1")
    if root.get("kind") != "ed25519_judge_trust_root":
        raise ValueError(f"{role} judge trust root kind is invalid")
    if root.get("role") != role:
        raise ValueError(f"{role} judge trust root role mismatch")
    if root.get("algorithm") != "ed25519":
        raise ValueError(f"{role} judge trust root algorithm must be ed25519")
    encoded = _text(root.get("public_key_base64"), f"{role} judge public key")
    try:
        public_key = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError(f"{role} judge public key must be canonical base64") from exc
    if len(public_key) != 32 or base64.b64encode(public_key).decode("ascii") != encoded:
        raise ValueError(f"{role} judge public key must encode 32 Ed25519 bytes")
    key_id = _sha256(root.get("key_id"), f"{role} judge trust-root key_id")
    if hashlib.sha256(public_key).hexdigest() != key_id:
        raise ValueError(f"{role} judge trust-root key_id mismatch")
    _sha256(
        root.get("calibration_sha256"),
        f"{role} judge trust-root calibration digest")
    return root


def load_pinned_trust_roots() -> Mapping[str, Mapping[str, Mapping[str, Any]]]:
    with hold_judge_source_authority() as authority:
        return authority.pinned_trust_roots()


def _require_pinned_trust_root(
    root: Mapping[str, Any],
    role: str,
    pinned: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> None:
    registered = pinned.get(role, {}).get(str(root["key_id"]))
    if registered != root:
        raise ValueError(
            f"{role} judge trust root is not pinned in {_TRUST_ROOT_REGISTRY}")


def signature_message(kind: str, schema_version: int, payload: Mapping[str, Any]) -> bytes:
    domain = f"c-models:{kind}:v{schema_version}\0".encode("ascii")
    body = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return domain + body


def _verify_envelope(
    value: Any,
    trust_root: Mapping[str, Any],
    *,
    schema_version: int,
    kind: str,
    label: str,
) -> Mapping[str, Any]:
    envelope = _object(value, label)
    _exact_keys(
        envelope, {"schema_version", "kind", "payload", "signature"}, label)
    if (type(envelope.get("schema_version")) is not int
            or envelope["schema_version"] != schema_version):
        raise ValueError(f"{label} schema_version must be {schema_version}")
    if envelope.get("kind") != kind:
        raise ValueError(f"{label} kind is invalid")
    payload = _object(envelope.get("payload"), f"{label} payload")
    signature = _object(envelope.get("signature"), f"{label} signature")
    _exact_keys(signature, {"algorithm", "key_id", "value_base64"},
                f"{label} signature")
    if signature.get("algorithm") != "ed25519":
        raise ValueError(f"{label} signature algorithm must be ed25519")
    if signature.get("key_id") != trust_root.get("key_id"):
        raise ValueError(f"{label} signature key_id does not match trust root")
    try:
        public_key = base64.b64decode(
            str(trust_root["public_key_base64"]), validate=True)
        signature_bytes = base64.b64decode(
            _text(signature.get("value_base64"), f"{label} signature value"),
            validate=True,
        )
    except (ValueError, binascii.Error) as exc:
        raise ValueError(f"{label} signature is not canonical base64") from exc
    if (
        len(signature_bytes) != 64
        or base64.b64encode(signature_bytes).decode("ascii")
        != signature.get("value_base64")
    ):
        raise ValueError(f"{label} signature must encode 64 Ed25519 bytes")
    try:
        Ed25519PublicKey.from_public_bytes(public_key).verify(
            signature_bytes, signature_message(kind, schema_version, payload))
    except (InvalidSignature, ValueError) as exc:
        raise ValueError(f"{label} signature verification failed") from exc
    return payload


def validate_request_semantics(value: Any, label: str) -> Mapping[str, Any]:
    semantics = _object(value, label)
    _exact_keys(semantics, {
        "reasoning_effort", "temperature", "seed", "top_p", "top_k",
        "max_output_tokens", "stop_sequences", "response_format",
    }, label)
    if semantics.get("reasoning_effort") not in {"none", "low", "medium", "high"}:
        raise ValueError(f"{label}.reasoning_effort is invalid")
    temperature = semantics.get("temperature")
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(float(temperature))
        or float(temperature) != 0.0
    ):
        raise ValueError(f"{label}.temperature must be zero")
    seed = semantics.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"{label}.seed must be a nonnegative integer")
    top_p = semantics.get("top_p")
    if (
        isinstance(top_p, bool)
        or not isinstance(top_p, (int, float))
        or not math.isfinite(float(top_p))
        or not 0.0 < float(top_p) <= 1.0
    ):
        raise ValueError(f"{label}.top_p must be in (0, 1]")
    top_k = semantics.get("top_k")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
        raise ValueError(f"{label}.top_k must be a nonnegative integer")
    output_cap = semantics.get("max_output_tokens")
    if (
        isinstance(output_cap, bool)
        or not isinstance(output_cap, int)
        or not 1 <= output_cap <= 1_000_000
    ):
        raise ValueError(f"{label}.max_output_tokens is invalid")
    stops = _array(semantics.get("stop_sequences"), f"{label}.stop_sequences")
    if len(stops) != len(set(stops)):
        raise ValueError(f"{label}.stop_sequences must be unique")
    for index, stop in enumerate(stops):
        _text(stop, f"{label}.stop_sequences[{index}]")
    if semantics.get("response_format") != "json_object":
        raise ValueError(f"{label}.response_format must be json_object")
    return semantics


def validate_deployment_attestation(
    value: Any,
    trust_root_value: Any,
    role: str,
    *,
    observation_time: datetime | None = None,
    expected_endpoint: str | None = None,
    endpoint_identity: Callable[[Any], str | None] | None = None,
    source_authority: JudgeSourceAuthority | None = None,
) -> Mapping[str, Any]:
    root = validate_trust_root(trust_root_value, role)
    payload = _verify_envelope(
        value,
        root,
        schema_version=2,
        kind="model_deployment_attestation",
        label=f"{role} judge deployment attestation",
    )
    _exact_keys(payload, {
        "schema_version", "kind", "role", "endpoint", "model_name",
        "lineage_sha256", "artifact_sha256", "runtime_name",
        "runtime_version", "runtime_build_sha256", "renderer",
        "renderer_sha256", "prompt_sha256", "response_schema_sha256",
        "calibration_sha256", "request_semantics", "startup",
        "issued_at_utc", "expires_at_utc",
    }, f"{role} judge deployment payload")
    if (type(payload.get("schema_version")) is not int
            or payload["schema_version"] != 1):
        raise ValueError(f"{role} judge deployment payload schema_version must be 1")
    if payload.get("kind") != "model_deployment_startup_attestation":
        raise ValueError(f"{role} judge deployment payload kind is invalid")
    if payload.get("role") != role:
        raise ValueError(f"{role} judge deployment payload role mismatch")
    endpoint = _text(payload.get("endpoint"), f"{role} judge deployment endpoint")
    if endpoint_identity is not None:
        identity = endpoint_identity(endpoint)
        if identity is None:
            raise ValueError(f"{role} judge deployment endpoint is ambiguous")
        if expected_endpoint is not None and endpoint_identity(expected_endpoint) != identity:
            raise ValueError(f"{role} judge deployment endpoint does not match runtime")
    elif expected_endpoint is not None and endpoint.rstrip("/") != expected_endpoint.rstrip("/"):
        raise ValueError(f"{role} judge deployment endpoint does not match runtime")
    for field in ("model_name", "runtime_name", "runtime_version"):
        _text(payload.get(field), f"{role} judge deployment {field}")
    for field in (
        "lineage_sha256", "artifact_sha256", "runtime_build_sha256",
        "renderer_sha256", "prompt_sha256", "response_schema_sha256",
        "calibration_sha256",
    ):
        _sha256(payload.get(field), f"{role} judge deployment {field}")
    if payload.get("calibration_sha256") != root.get("calibration_sha256"):
        raise ValueError(
            f"{role} judge deployment calibration is not trust-root approved")
    if source_authority is None:
        raise ValueError("held English judge source authority is required")
    contract = source_authority.role_contract(role)
    for field in ("renderer", "renderer_sha256", "prompt_sha256",
                  "response_schema_sha256"):
        if payload.get(field) != contract[field]:
            raise ValueError(
                f"{role} judge deployment {field} does not match current contract")
    semantics = validate_request_semantics(
        payload.get("request_semantics"), f"{role} judge request semantics")
    startup = _object(payload.get("startup"), f"{role} judge startup evidence")
    _exact_keys(startup, {
        "schema_version", "kind", "startup_nonce", "process_identity_sha256",
        "started_at_utc", "artifact_sha256", "runtime_build_sha256",
        "renderer_sha256", "request_semantics_sha256",
    }, f"{role} judge startup evidence")
    if (type(startup.get("schema_version")) is not int
            or startup["schema_version"] != 1):
        raise ValueError(f"{role} judge startup evidence schema_version must be 1")
    if startup.get("kind") != "model_runtime_startup_evidence":
        raise ValueError(f"{role} judge startup evidence kind is invalid")
    _hex_nonce(startup.get("startup_nonce"), f"{role} judge startup nonce")
    _sha256(startup.get("process_identity_sha256"),
            f"{role} judge process identity")
    for field in ("artifact_sha256", "runtime_build_sha256", "renderer_sha256"):
        if startup.get(field) != payload.get(field):
            raise ValueError(f"{role} judge startup {field} does not match deployment")
    if startup.get("request_semantics_sha256") != canonical_sha256(semantics):
        raise ValueError(
            f"{role} judge startup request semantics digest mismatch")
    started = _timestamp(startup.get("started_at_utc"),
                         f"{role} judge startup time")
    issued = _timestamp(payload.get("issued_at_utc"),
                        f"{role} judge attestation issued time")
    expires = _timestamp(payload.get("expires_at_utc"),
                         f"{role} judge attestation expiry time")
    if started > issued:
        raise ValueError(f"{role} judge startup occurs after attestation issuance")
    if expires <= issued or expires - issued > _MAX_ATTESTATION_LIFETIME:
        raise ValueError(f"{role} judge attestation lifetime is invalid")
    if observation_time is not None:
        observed = _aware_utc(
            observation_time, f"{role} judge observation time")
        if observed < issued - _CLOCK_SKEW or observed > expires:
            raise ValueError(f"{role} judge deployment attestation is stale")
    return payload


def validate_judge_descriptor(
    value: Any,
    *,
    observation_time: datetime | None = None,
    semantic_endpoint: str | None = None,
    thought_endpoint: str | None = None,
    endpoint_identity: Callable[[Any], str | None] | None = None,
    source_authority: JudgeSourceAuthority | None = None,
) -> Mapping[str, Mapping[str, Any]]:
    if source_authority is None:
        raise ValueError("held English judge source authority is required")
    active_endpoint_identity = endpoint_identity or source_authority.endpoint_identity
    descriptor = _object(value, "English evaluation judge descriptor")
    _exact_keys(descriptor, {
        "schema_version", "kind", "adversarial_mode", "require_thought",
        "semantic_adversarial_judge", "semantic_adversarial_trust_root",
        "thought_judge", "thought_trust_root",
    }, "English evaluation judge descriptor")
    if (type(descriptor.get("schema_version")) is not int
            or descriptor["schema_version"] != 2):
        raise ValueError("English evaluation judge descriptor schema_version must be 2")
    if descriptor.get("kind") != "english_evaluation_judge":
        raise ValueError("English evaluation judge descriptor kind is invalid")
    if descriptor.get("adversarial_mode") is not True:
        raise ValueError("English evaluation judge must enable adversarial mode")
    if descriptor.get("require_thought") is not True:
        raise ValueError("English evaluation judge must require thought")
    semantic_root = validate_trust_root(
        descriptor.get("semantic_adversarial_trust_root"), SEMANTIC_ROLE)
    thought_root = validate_trust_root(
        descriptor.get("thought_trust_root"), THOUGHT_ROLE)
    pinned_roots = source_authority.pinned_trust_roots()
    _require_pinned_trust_root(semantic_root, SEMANTIC_ROLE, pinned_roots)
    _require_pinned_trust_root(thought_root, THOUGHT_ROLE, pinned_roots)
    semantic = validate_deployment_attestation(
        descriptor.get("semantic_adversarial_judge"), semantic_root,
        SEMANTIC_ROLE, observation_time=observation_time,
        expected_endpoint=semantic_endpoint,
        endpoint_identity=active_endpoint_identity,
        source_authority=source_authority)
    thought = validate_deployment_attestation(
        descriptor.get("thought_judge"), thought_root, THOUGHT_ROLE,
        observation_time=observation_time, expected_endpoint=thought_endpoint,
        endpoint_identity=active_endpoint_identity,
        source_authority=source_authority)
    endpoints_same = active_endpoint_identity(
        semantic["endpoint"]) == active_endpoint_identity(thought["endpoint"])
    if endpoints_same:
        raise ValueError("English evaluation judge endpoints are not independent")
    for field, label in (
        ("lineage_sha256", "model lineages"),
        ("artifact_sha256", "model artifacts"),
    ):
        if semantic[field] == thought[field]:
            raise ValueError(f"English evaluation judge {label} are not independent")
    if semantic_root["key_id"] == thought_root["key_id"]:
        raise ValueError("English evaluation judge trust roots are not independent")
    semantic_startup = _object(semantic["startup"], "semantic judge startup")
    thought_startup = _object(thought["startup"], "thought judge startup")
    for field, label in (
        ("startup_nonce", "startup identities"),
        ("process_identity_sha256", "process identities"),
    ):
        if semantic_startup[field] == thought_startup[field]:
            raise ValueError(f"English evaluation judge {label} are not independent")
    return {
        SEMANTIC_ROLE: {
            "payload": semantic,
            "attestation": descriptor["semantic_adversarial_judge"],
            "attestation_sha256": canonical_sha256(
                descriptor["semantic_adversarial_judge"]),
            "trust_root": semantic_root,
        },
        THOUGHT_ROLE: {
            "payload": thought,
            "attestation": descriptor["thought_judge"],
            "attestation_sha256": canonical_sha256(descriptor["thought_judge"]),
            "trust_root": thought_root,
        },
    }


def prepare_training_sample_request(
    *,
    instruction: str,
    thought: str,
    response: str,
    case_id: str,
    judge_descriptor: Mapping[str, Any],
    source_authority: JudgeSourceAuthority,
    started_at: datetime,
    semantic_endpoint: str,
    thought_endpoint: str,
) -> dict[str, Any]:
    """Validate judge identities before constructing a training request.

    This performs no model calls and grants no admission. The caller sends the
    canonical request digest and case_id as authority_context to each judge,
    retains this request unchanged, then validates the completed signed evidence.
    """
    for label, value in (("instruction", instruction), ("thought", thought),
                         ("response", response), ("case id", case_id),
                         ("semantic endpoint", semantic_endpoint),
                         ("thought endpoint", thought_endpoint)):
        _text(value, f"English training {label}")
    if not isinstance(started_at, datetime) or started_at.utcoffset() is None:
        raise ValueError("English training start requires a timezone-aware datetime")
    validate_judge_descriptor(
        judge_descriptor, observation_time=started_at,
        semantic_endpoint=semantic_endpoint, thought_endpoint=thought_endpoint,
        source_authority=source_authority,
    )
    return {
        "schema_version": 1,
        "kind": "english_training_sample_judgment_request",
        "session_nonce": secrets.token_hex(32),
        "started_at_utc": format_utc(started_at),
        "case_id": case_id,
        "sample_sha256": canonical_sha256({
            "instruction": instruction, "thought": thought, "response": response,
        }),
        "judge_descriptor_sha256": canonical_sha256(judge_descriptor),
    }


async def judge_training_sample(
    verifier: Any,
    *,
    instruction: str,
    thought: str,
    response: str,
    case_id: str,
    judge_descriptor: Mapping[str, Any],
    source_authority: JudgeSourceAuthority,
    used_nonces: MutableSet[str],
    now: Callable[[], datetime] | None = None,
) -> dict[str, Any]:
    """Judge one triplet and return a receipt-validated converter input row.

    The caller owns the held source context and persists only after it exits
    successfully. Exceptions preserve failure: no unsigned fallback row is returned.
    This API does not authorize calls, provision judges or grant calibration.
    """
    if (verifier.adversarial_mode is not True
            or verifier.require_thought is not True):
        raise ValueError("training judge requires thought and adversarial checks")
    temperature = getattr(verifier, "judge_temperature", None)
    if type(temperature) not in (int, float) or temperature != 0:
        raise ValueError("English signed training judge temperature must be zero")
    clock = now if now is not None else lambda: datetime.now(timezone.utc)
    # Snapshot caller-owned descriptor data before awaiting external work.
    descriptor = json.loads(json.dumps(judge_descriptor, allow_nan=False))
    request = prepare_training_sample_request(
        instruction=instruction, thought=thought, response=response,
        case_id=case_id, judge_descriptor=descriptor,
        source_authority=source_authority, started_at=clock(),
        semantic_endpoint=verifier.base_url,
        thought_endpoint=verifier.thought_judge_url,
    )
    verification = await verifier.verify_english_response(
        instruction, response, thought=thought,
        authority_context={
            "authority_request_sha256": canonical_sha256(request),
            "case_id": case_id,
        },
    )
    completed = clock()
    if not isinstance(completed, datetime) or completed.utcoffset() is None:
        raise ValueError("English training completion requires a timezone-aware datetime")
    authority = {
        "schema_version": 1, "kind": "english_training_sample_authority",
        "request": request, "completed_at_utc": format_utc(completed),
        "judge_descriptor": descriptor,
    }
    pending_nonces = set(used_nonces)
    validate_training_sample_authority(
        authority, verification, instruction=instruction, thought=thought,
        response=response, source_authority=source_authority,
        used_nonces=pending_nonces,
    )
    source_authority.assert_unchanged()
    for nonce in pending_nonces:
        used_nonces.add(nonce)
    return {
        "sample": {"instruction": instruction, "thought": thought, "response": response},
        "verification": verification,
        "semantic_authority": authority,
    }


def validate_training_sample_authority(
    authority: Any,
    verification: Any,
    *,
    instruction: str,
    thought: str,
    response: str,
    source_authority: JudgeSourceAuthority,
    used_nonces: MutableSet[str],
) -> None:
    """Authenticate a training triplet using pinned deployments and signed calls.

    The request is purpose-separated from holdout certification. Its digest is
    authenticated by every judge receipt, not trusted merely because it matches.
    """
    evidence = _object(authority, "English training authority")
    _exact_keys(evidence, {
        "schema_version", "kind", "request", "completed_at_utc",
        "judge_descriptor",
    }, "English training authority")
    if type(evidence.get("schema_version")) is not int or evidence["schema_version"] != 1:
        raise ValueError("English training authority schema_version must be 1")
    if evidence.get("kind") != "english_training_sample_authority":
        raise ValueError("English training authority kind is invalid")
    request = _object(evidence.get("request"), "English training request")
    _exact_keys(request, {
        "schema_version", "kind", "session_nonce", "started_at_utc",
        "case_id", "sample_sha256", "judge_descriptor_sha256",
    }, "English training request")
    if type(request.get("schema_version")) is not int or request["schema_version"] != 1:
        raise ValueError("English training request schema_version must be 1")
    if request.get("kind") != "english_training_sample_judgment_request":
        raise ValueError("English training request kind is invalid")
    _hex_nonce(request.get("session_nonce"), "English training session nonce")
    case_id = _text(request.get("case_id"), "English training case id")
    for label, text in (("instruction", instruction), ("thought", thought),
                        ("response", response)):
        _text(text, f"English training {label}")
    sample_digest = canonical_sha256({
        "instruction": instruction, "thought": thought, "response": response,
    })
    if request.get("sample_sha256") != sample_digest:
        raise ValueError("English training sample digest mismatch")
    descriptor = evidence.get("judge_descriptor")
    if request.get("judge_descriptor_sha256") != canonical_sha256(descriptor):
        raise ValueError("English training judge descriptor digest mismatch")
    started = _timestamp(request.get("started_at_utc"), "English training session start")
    completed = _timestamp(evidence.get("completed_at_utc"), "English training completion")
    if completed < started or completed - started > _MAX_SESSION_DURATION:
        raise ValueError("English training session duration is invalid")
    deployments = validate_judge_descriptor(
        descriptor, observation_time=started, source_authority=source_authority)
    if _object(verification, "English training verification").get("success") is not True:
        raise ValueError("English training judgment must pass")
    # Failed rows must not consume nonces and poison a later valid row.
    pending_nonces = set(used_nonces)
    validate_case_authority_evidence(
        verification, deployments,
        authority_request_sha256=canonical_sha256(request), case_id=case_id,
        instruction=instruction, thought=thought, response=response,
        source_authority=source_authority, session_start=started,
        session_end=completed, used_nonces=pending_nonces, require_complete=True,
    )
    for nonce in pending_nonces:
        used_nonces.add(nonce)


def validate_authority_session(
    value: Any,
    *,
    dataset_sha256: str,
    training_corpora_sha256: list[str],
    diagnostic_exclusions_sha256: list[str],
    evaluation_judge_authority: str,
) -> Mapping[str, Any]:
    session = _object(value, "English judge authority session")
    _exact_keys(session, {
        "schema_version", "kind", "request", "request_sha256",
        "completed_at_utc",
    }, "English judge authority session")
    if (type(session.get("schema_version")) is not int
            or session["schema_version"] != 1):
        raise ValueError("English judge authority session schema_version must be 1")
    if session.get("kind") != "english_holdout_judge_authority_session":
        raise ValueError("English judge authority session kind is invalid")
    request = _object(session.get("request"), "English judge authority request")
    _exact_keys(request, {
        "schema_version", "kind", "session_nonce", "started_at_utc",
        "dataset_sha256", "training_corpora_sha256",
        "diagnostic_exclusions_sha256", "evaluation_judge_authority",
    }, "English judge authority request")
    if (type(request.get("schema_version")) is not int
            or request["schema_version"] != 1):
        raise ValueError("English judge authority request schema_version must be 1")
    if request.get("kind") != "english_holdout_certification_request":
        raise ValueError("English judge authority request kind is invalid")
    _hex_nonce(request.get("session_nonce"), "English judge session nonce")
    request_sha256 = _sha256(
        session.get("request_sha256"), "English judge authority request digest")
    if request_sha256 != canonical_sha256(request):
        raise ValueError("English judge authority request digest mismatch")
    expected = {
        "dataset_sha256": dataset_sha256,
        "training_corpora_sha256": training_corpora_sha256,
        "diagnostic_exclusions_sha256": diagnostic_exclusions_sha256,
        "evaluation_judge_authority": evaluation_judge_authority,
    }
    for field, expected_value in expected.items():
        if request.get(field) != expected_value:
            raise ValueError(f"English judge authority request {field} mismatch")
    started = _timestamp(request.get("started_at_utc"),
                         "English judge session start")
    completed = _timestamp(session.get("completed_at_utc"),
                           "English judge session completion")
    if completed < started or completed - started > _MAX_SESSION_DURATION:
        raise ValueError("English judge authority session duration is invalid")
    return {
        "request_sha256": request_sha256,
        "started": started,
        "completed": completed,
    }


def _validate_output(value: Any, layer: str) -> Mapping[str, Any]:
    output = _object(value, f"{layer} judge raw output")
    if layer == "semantic":
        expected = {"passed", "errors"}
        boolean_field = "passed"
    elif layer == "thought":
        expected = {"derives", "rule_used", "errors"}
        boolean_field = "derives"
    elif layer == "adversarial":
        expected = {"indictment", "defense", "passed", "reasoning"}
        boolean_field = "passed"
    else:
        raise ValueError(f"unknown English judge layer: {layer}")
    _exact_keys(output, expected, f"{layer} judge raw output")
    if not isinstance(output.get(boolean_field), bool):
        raise ValueError(f"{layer} judge {boolean_field} must be boolean")
    if layer == "thought" and not isinstance(output.get("rule_used"), bool):
        raise ValueError("thought judge rule_used must be boolean")
    if layer in {"semantic", "thought"}:
        errors = _array(output.get("errors"), f"{layer} judge errors")
        for index, error in enumerate(errors):
            if not isinstance(error, str):
                raise ValueError(f"{layer} judge errors[{index}] must be text")
    else:
        for field in ("indictment", "defense", "reasoning"):
            if not isinstance(output.get(field), str):
                raise ValueError(f"adversarial judge {field} must be text")
    return output


def _validate_request_record(
    value: Any,
    deployment: Mapping[str, Any],
    *,
    role: str,
    layer: str,
    authority_request_sha256: str,
    case_id: str,
    instruction: str,
    response: str,
    thought: str,
    source_authority: JudgeSourceAuthority,
) -> Mapping[str, Any]:
    request = _object(value, f"{layer} judge request record")
    _exact_keys(request, {
        "schema_version", "kind", "role", "layer", "endpoint",
        "authority_request_sha256", "case_id", "request_nonce", "payload",
    }, f"{layer} judge request record")
    if (type(request.get("schema_version")) is not int
            or request["schema_version"] != 1):
        raise ValueError(f"{layer} judge request schema_version must be 1")
    if request.get("kind") != "judge_prompt_request":
        raise ValueError(f"{layer} judge request kind is invalid")
    expected_scalars = {
        "role": role,
        "layer": layer,
        "endpoint": str(deployment["payload"]["endpoint"]).rstrip("/") + "/prompt",
        "authority_request_sha256": authority_request_sha256,
        "case_id": case_id,
    }
    for field, expected in expected_scalars.items():
        if request.get(field) != expected:
            raise ValueError(f"{layer} judge request {field} mismatch")
    _hex_nonce(request.get("request_nonce"), f"{layer} judge request nonce")
    payload = _object(request.get("payload"), f"{layer} judge request payload")
    _exact_keys(payload, {"prompt", "system", "json", "temperature", "timeoutMs"},
                f"{layer} judge request payload")
    _text(payload.get("prompt"), f"{layer} judge request prompt")
    _text(payload.get("system"), f"{layer} judge request system prompt")
    expected_system, expected_prompt = source_authority.render_bound_case_prompts(
        layer,
        instruction=instruction,
        response=response,
        thought=thought,
        system_prompt=str(payload["system"]),
    )
    if payload.get("system") != expected_system:
        raise ValueError(
            f"{layer} judge system prompt does not match the bound case renderer")
    if payload.get("prompt") != expected_prompt:
        raise ValueError(
            f"{layer} judge prompt does not match the bound case renderer")
    if payload.get("json") is not True:
        raise ValueError(f"{layer} judge request json mode must be true")
    semantics = deployment["payload"]["request_semantics"]
    if payload.get("temperature") != semantics["temperature"]:
        raise ValueError(f"{layer} judge request temperature mismatch")
    timeout_ms = payload.get("timeoutMs")
    if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, int) or timeout_ms != 600000:
        raise ValueError(f"{layer} judge request timeoutMs must be 600000")
    return request


def _validate_receipt_evidence(
    value: Any,
    deployment: Mapping[str, Any],
    *,
    role: str,
    layer: str,
    authority_request_sha256: str,
    case_id: str,
    instruction: str,
    response: str,
    thought: str,
    source_authority: JudgeSourceAuthority,
    session_start: datetime,
    session_end: datetime,
    used_nonces: MutableSet[str],
) -> Mapping[str, Any]:
    session_start = _aware_utc(
        session_start, "English judge authority session start")
    session_end = _aware_utc(
        session_end, "English judge authority session end")
    evidence = _object(value, f"{layer} judge authority evidence")
    _exact_keys(evidence, {"request", "output", "receipt"},
                f"{layer} judge authority evidence")
    request = _validate_request_record(
        evidence.get("request"), deployment, role=role, layer=layer,
        authority_request_sha256=authority_request_sha256, case_id=case_id,
        instruction=instruction, response=response, thought=thought,
        source_authority=source_authority)
    nonce = str(request["request_nonce"])
    if nonce in used_nonces:
        raise ValueError(f"{layer} judge request nonce was replayed")
    output = _validate_output(evidence.get("output"), layer)
    receipt_payload = _verify_envelope(
        evidence.get("receipt"), deployment["trust_root"], schema_version=1,
        kind="judge_request_receipt", label=f"{layer} judge request receipt")
    _exact_keys(receipt_payload, {
        "schema_version", "kind", "role", "layer",
        "deployment_attestation_sha256", "authority_request_sha256",
        "case_id", "request_nonce", "request_sha256", "response_sha256",
        "effective_request", "issued_at_utc",
    }, f"{layer} judge receipt payload")
    if (type(receipt_payload.get("schema_version")) is not int
            or receipt_payload["schema_version"] != 1):
        raise ValueError(f"{layer} judge receipt payload schema_version must be 1")
    if receipt_payload.get("kind") != "judge_prompt_request_receipt":
        raise ValueError(f"{layer} judge receipt payload kind is invalid")
    expected = {
        "role": role,
        "layer": layer,
        "deployment_attestation_sha256": deployment["attestation_sha256"],
        "authority_request_sha256": authority_request_sha256,
        "case_id": case_id,
        "request_nonce": nonce,
        "request_sha256": canonical_sha256(request),
        "response_sha256": canonical_sha256(output),
    }
    for field, expected_value in expected.items():
        if receipt_payload.get(field) != expected_value:
            raise ValueError(f"{layer} judge receipt {field} mismatch")
    effective = validate_request_semantics(
        receipt_payload.get("effective_request"),
        f"{layer} judge receipt effective request")
    if effective != deployment["payload"]["request_semantics"]:
        raise ValueError(f"{layer} judge effective request does not match deployment")
    issued = _timestamp(receipt_payload.get("issued_at_utc"),
                        f"{layer} judge receipt issuance")
    deployment_issued = _timestamp(
        deployment["payload"]["issued_at_utc"], f"{role} deployment issuance")
    deployment_expires = _timestamp(
        deployment["payload"]["expires_at_utc"], f"{role} deployment expiry")
    if issued < deployment_issued - _CLOCK_SKEW or issued > deployment_expires:
        raise ValueError(f"{layer} judge receipt falls outside deployment lifetime")
    if issued < session_start - _CLOCK_SKEW or issued > session_end + _CLOCK_SKEW:
        raise ValueError(f"{layer} judge receipt falls outside authority session")
    used_nonces.add(nonce)
    return output


def validate_case_authority_evidence(
    verification: Any,
    deployments: Mapping[str, Mapping[str, Any]],
    *,
    authority_request_sha256: str,
    case_id: str,
    instruction: str,
    response: str,
    thought: str,
    source_authority: JudgeSourceAuthority,
    session_start: datetime,
    session_end: datetime,
    used_nonces: MutableSet[str],
    require_complete: bool,
) -> None:
    session_start = _aware_utc(
        session_start, "English judge authority session start")
    session_end = _aware_utc(
        session_end, "English judge authority session end")
    if session_end < session_start:
        raise ValueError("English judge authority session bounds are reversed")
    if not source_authority.grammar_check(instruction):
        raise ValueError("English judge instruction must contain visible text")
    verdict = _object(verification, f"English case {case_id} verification")
    success = verdict.get("success")
    if not isinstance(success, bool):
        raise ValueError(f"English case {case_id} success must be boolean")
    authority_evidence = _object(
        verdict.get("authority_evidence"),
        f"English case {case_id} authority evidence")
    layers = _object(verdict.get("layers"), f"English case {case_id} layers")
    _exact_keys(
        layers,
        VERIFICATION_LAYER_FIELDS,
        f"English case {case_id} layers",
    )
    if layers.get("oracle") is not None or layers.get("sample_binding") is not None:
        raise ValueError(
            f"English case {case_id} authority evaluation must not use the "
            "deterministic oracle path")
    expected_grammar = source_authority.grammar_check(response)
    if layers.get("grammar") is not expected_grammar:
        raise ValueError(
            f"English case {case_id} grammar layer disagrees with exact replay")
    expected_injection = source_authority.injection_attempt_channel(
        instruction, response, thought) is None
    if layers.get("injection_check") is not expected_injection:
        raise ValueError(
            f"English case {case_id} injection layer disagrees with exact replay")
    evaluated_layers: list[bool] = []
    for field, value in layers.items():
        if value is None:
            continue
        if not isinstance(value, bool):
            raise ValueError(
                f"English case {case_id} layer {field} must be boolean or null")
        evaluated_layers.append(value)
    if not evaluated_layers:
        raise ValueError(
            f"English case {case_id} has no evaluated verification layers")
    if success is not all(evaluated_layers):
        raise ValueError(
            f"English case {case_id} success disagrees with evaluated layers")

    judge_verdict_fields = {
        "semantic": "semantic_judge",
        "thought": "reasoning_judge",
        "adversarial": "adversarial_judge",
    }
    if success:
        required_success_fields = {
            "grammar",
            "injection_check",
            *judge_verdict_fields.values(),
        }
        if any(layers.get(field) is not True
               for field in required_success_fields):
            raise ValueError(
                f"English case {case_id} successful verification requires "
                "all three judge layers, grammar, and injection to pass")

    expected_layers: set[str] = set()
    for layer, verdict_field in judge_verdict_fields.items():
        if isinstance(layers.get(verdict_field), bool):
            expected_layers.add(layer)
    if require_complete:
        expected_layers = set(JUDGE_LAYERS)
    _exact_keys(authority_evidence, expected_layers,
                f"English case {case_id} authority evidence")
    for layer in JUDGE_LAYERS:
        if layer not in expected_layers:
            continue
        role = THOUGHT_ROLE if layer == "thought" else SEMANTIC_ROLE
        output = _validate_receipt_evidence(
            authority_evidence[layer], deployments[role], role=role, layer=layer,
            authority_request_sha256=authority_request_sha256, case_id=case_id,
            instruction=instruction, response=response, thought=thought,
            source_authority=source_authority,
            session_start=session_start, session_end=session_end,
            used_nonces=used_nonces)
        output_field = "derives" if layer == "thought" else "passed"
        verdict_field = judge_verdict_fields[layer]
        if output[output_field] is not layers.get(verdict_field):
            raise ValueError(
                f"English case {case_id} {layer} receipt disagrees with verdict")
