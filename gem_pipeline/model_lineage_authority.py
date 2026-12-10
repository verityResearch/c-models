"""Authenticated candidate-to-judge common-lineage mappings.

D-20260812-02 requires one independently signed mapping over the exact
candidate bundle and both exact judge deployments. This module holds the
committed root registry and supplied attestation for the complete capability
run, verifies the signature, and rejects correlated canonical lineages.
"""

from __future__ import annotations

import base64
import binascii
import copy
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any, Iterator, Mapping

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from judge_authority import (
    SEMANTIC_ROLE,
    THOUGHT_ROLE,
    canonical_sha256,
    signature_message,
)


_ROOT = Path(__file__).resolve().parent.parent
_REGISTRY = "docs/reference/model_lineage_trust_roots.v1.json"
_MAX_FILE_BYTES = 1024 * 1024
_MAX_ATTESTATION_LIFETIME = timedelta(days=7)
_CLOCK_SKEW = timedelta(minutes=5)
_PAYLOAD_KIND = "candidate_judge_common_lineage_mapping"
_ENVELOPE_KIND = "candidate_judge_lineage_attestation"
_MAPPING_PROFILE = "artifact-provenance-common-lineage-v1"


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
    if len(digest) != 64 or any(
        character not in "0123456789abcdef" for character in digest
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return digest


def _exact_keys(
    value: Mapping[str, Any], expected: set[str], label: str
) -> None:
    actual = set(value)
    if actual != expected:
        raise ValueError(
            f"{label} keys are not exact; "
            f"missing={sorted(expected - actual)}, "
            f"unknown={sorted(actual - expected)}"
        )


def _timestamp(value: Any, label: str) -> datetime:
    text = _text(value, label)
    try:
        parsed = datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError as exc:
        raise ValueError(f"{label} must be canonical UTC seconds") from exc
    return parsed.replace(tzinfo=timezone.utc)


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(
                f"model-lineage authority JSON has duplicate key: {key}"
            )
        result[key] = value
    return result


def _parse_json(data: bytes, label: str) -> Any:
    try:
        return json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_pairs,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(
                    f"{label} contains non-finite JSON number: {value}"
                )
            ),
        )
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} must be UTF-8 JSON") from exc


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


def _open_held_json(path: Path, label: str) -> Mapping[str, Any]:
    absolute = Path(os.path.abspath(path))
    if absolute.resolve(strict=False) != absolute:
        raise ValueError(f"{label} path must not traverse symlinks")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(absolute, flags)
    except OSError as exc:
        raise ValueError(f"cannot open {label}: {exc}") from exc
    try:
        descriptor_stat = os.fstat(descriptor)
        path_stat = os.lstat(absolute)
        identity = _source_identity(descriptor_stat)
        if (
            not stat.S_ISREG(descriptor_stat.st_mode)
            or descriptor_stat.st_nlink != 1
            or _source_identity(path_stat) != identity
        ):
            raise ValueError(f"{label} must be direct and singly linked")
        if not 0 < descriptor_stat.st_size <= _MAX_FILE_BYTES:
            raise ValueError(
                f"{label} byte length must be in 1..{_MAX_FILE_BYTES}"
            )
        chunks: list[bytes] = []
        offset = 0
        while offset < descriptor_stat.st_size:
            chunk = os.pread(
                descriptor,
                min(1024 * 1024, descriptor_stat.st_size - offset),
                offset,
            )
            if not chunk:
                raise ValueError(f"{label} ended before its held byte length")
            chunks.append(chunk)
            offset += len(chunk)
        data = b"".join(chunks)
        if _source_identity(os.fstat(descriptor)) != identity:
            raise ValueError(f"{label} changed while being read")
        return {
            "path": str(absolute),
            "descriptor": descriptor,
            "identity": identity,
            "bytes": data,
            "byte_length": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "value": _parse_json(data, label),
        }
    except Exception:
        os.close(descriptor)
        raise


def _assert_held_unchanged(source: Mapping[str, Any], label: str) -> None:
    try:
        descriptor_stat = os.fstat(int(source["descriptor"]))
        path_stat = os.lstat(str(source["path"]))
    except OSError as exc:
        raise ValueError(f"{label} changed: {exc}") from exc
    if (
        _source_identity(descriptor_stat) != source["identity"]
        or _source_identity(path_stat) != source["identity"]
        or not stat.S_ISREG(descriptor_stat.st_mode)
        or descriptor_stat.st_nlink != 1
    ):
        raise ValueError(f"{label} changed before or during use")


def _validate_root(value: Any) -> Mapping[str, Any]:
    root = _object(value, "model-lineage trust root")
    _exact_keys(
        root,
        {
            "schema_version",
            "kind",
            "algorithm",
            "key_id",
            "public_key_base64",
            "mapping_policy_sha256",
        },
        "model-lineage trust root",
    )
    if root.get("schema_version") != 1:
        raise ValueError("model-lineage trust root schema_version must be 1")
    if root.get("kind") != "ed25519_model_lineage_trust_root":
        raise ValueError("model-lineage trust root kind is invalid")
    if root.get("algorithm") != "ed25519":
        raise ValueError("model-lineage trust root algorithm must be ed25519")
    encoded = _text(
        root.get("public_key_base64"), "model-lineage public key"
    )
    try:
        public_key = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError(
            "model-lineage public key must be canonical base64"
        ) from exc
    if (
        len(public_key) != 32
        or base64.b64encode(public_key).decode("ascii") != encoded
    ):
        raise ValueError("model-lineage public key must encode 32 Ed25519 bytes")
    key_id = _sha256(root.get("key_id"), "model-lineage key_id")
    if hashlib.sha256(public_key).hexdigest() != key_id:
        raise ValueError("model-lineage trust-root key_id mismatch")
    _sha256(
        root.get("mapping_policy_sha256"),
        "model-lineage mapping policy",
    )
    return copy.deepcopy(root)


def _verify_envelope(
    value: Any,
    root: Mapping[str, Any],
) -> Mapping[str, Any]:
    envelope = _object(value, "candidate-judge lineage attestation")
    _exact_keys(
        envelope,
        {"schema_version", "kind", "payload", "signature"},
        "candidate-judge lineage attestation",
    )
    if envelope.get("schema_version") != 1:
        raise ValueError("lineage attestation schema_version must be 1")
    if envelope.get("kind") != _ENVELOPE_KIND:
        raise ValueError("lineage attestation kind is invalid")
    payload = _object(envelope.get("payload"), "lineage attestation payload")
    signature = _object(
        envelope.get("signature"), "lineage attestation signature"
    )
    _exact_keys(
        signature,
        {"algorithm", "key_id", "value_base64"},
        "lineage attestation signature",
    )
    if signature.get("algorithm") != "ed25519":
        raise ValueError("lineage attestation signature must use ed25519")
    if signature.get("key_id") != root.get("key_id"):
        raise ValueError("lineage attestation signature key_id mismatch")
    try:
        public_key = base64.b64decode(
            str(root["public_key_base64"]), validate=True
        )
        signature_bytes = base64.b64decode(
            _text(signature.get("value_base64"), "lineage signature value"),
            validate=True,
        )
    except (ValueError, binascii.Error) as exc:
        raise ValueError("lineage signature is not canonical base64") from exc
    if (
        len(signature_bytes) != 64
        or base64.b64encode(signature_bytes).decode("ascii")
        != signature.get("value_base64")
    ):
        raise ValueError("lineage signature must encode 64 Ed25519 bytes")
    try:
        Ed25519PublicKey.from_public_bytes(public_key).verify(
            signature_bytes,
            signature_message(_ENVELOPE_KIND, 1, payload),
        )
    except (InvalidSignature, ValueError) as exc:
        raise ValueError(
            "lineage attestation signature verification failed"
        ) from exc
    return payload


def _signature_key_id(value: Any) -> str:
    envelope = _object(value, "candidate-judge lineage attestation")
    signature = _object(
        envelope.get("signature"), "lineage attestation signature"
    )
    return _sha256(signature.get("key_id"), "lineage signature key_id")


def _candidate_member(
    value: Any,
    candidate_inputs: Mapping[str, Any],
) -> str:
    member = _object(value, "candidate lineage member")
    _exact_keys(
        member,
        {
            "kind",
            "checkpoint_sha256",
            "sidecar_sha256",
            "tokenizer_sha256",
            "canonical_lineage_sha256",
        },
        "candidate lineage member",
    )
    if member.get("kind") != "candidate_checkpoint_bundle":
        raise ValueError("candidate lineage member kind is invalid")
    for field, label in (
        ("checkpoint_sha256", "candidate checkpoint"),
        ("sidecar_sha256", "candidate sidecar"),
        ("tokenizer_sha256", "candidate tokenizer"),
    ):
        expected = _sha256(candidate_inputs.get(field), label)
        actual = _sha256(member.get(field), f"mapped {label}")
        if actual != expected:
            raise ValueError(f"{label} digest does not match lineage mapping")
    return _sha256(
        member.get("canonical_lineage_sha256"),
        "candidate canonical lineage",
    )


def _judge_member(
    value: Any,
    deployment: Mapping[str, Any],
    role: str,
) -> str:
    member = _object(value, f"{role} lineage member")
    _exact_keys(
        member,
        {
            "role",
            "deployment_attestation_sha256",
            "artifact_sha256",
            "declared_lineage_sha256",
            "canonical_lineage_sha256",
        },
        f"{role} lineage member",
    )
    if member.get("role") != role:
        raise ValueError(f"{role} lineage member role mismatch")
    attestation = _object(
        deployment.get("attestation"), f"{role} deployment attestation"
    )
    actual_attestation_sha256 = canonical_sha256(attestation)
    recorded_attestation_sha256 = _sha256(
        deployment.get("attestation_sha256"),
        f"{role} deployment attestation digest",
    )
    if recorded_attestation_sha256 != actual_attestation_sha256:
        raise ValueError(f"{role} deployment attestation digest is inconsistent")
    if (
        _sha256(
            member.get("deployment_attestation_sha256"),
            f"mapped {role} deployment attestation",
        )
        != actual_attestation_sha256
    ):
        raise ValueError(f"{role} deployment attestation does not match mapping")
    payload = _object(deployment.get("payload"), f"{role} deployment payload")
    for member_field, deployment_field, label in (
        ("artifact_sha256", "artifact_sha256", "artifact"),
        ("declared_lineage_sha256", "lineage_sha256", "declared lineage"),
    ):
        expected = _sha256(
            payload.get(deployment_field), f"{role} deployment {label}"
        )
        actual = _sha256(member.get(member_field), f"mapped {role} {label}")
        if actual != expected:
            raise ValueError(f"{role} {label} does not match lineage mapping")
    return _sha256(
        member.get("canonical_lineage_sha256"),
        f"{role} canonical lineage",
    )


class ModelLineageSourceAuthority:
    """Descriptor-held registry and candidate-judge mapping evidence."""

    def __init__(
        self,
        registry_source: Mapping[str, Any],
        attestation_source: Mapping[str, Any],
    ) -> None:
        self._registry_source = registry_source
        self._attestation_source = attestation_source

    def assert_unchanged(self) -> None:
        """Reject registry or mapping path, inode, link, or metadata drift."""
        _assert_held_unchanged(
            self._registry_source, "model-lineage trust-root registry"
        )
        _assert_held_unchanged(
            self._attestation_source, "candidate-judge lineage attestation"
        )

    def pinned_trust_roots(self) -> Mapping[str, Mapping[str, Any]]:
        """Validate and index the exact committed lineage-root registry."""
        self.assert_unchanged()
        registry = _object(
            self._registry_source["value"],
            "model-lineage trust-root registry",
        )
        _exact_keys(
            registry,
            {"schema_version", "kind", "roots"},
            "model-lineage trust-root registry",
        )
        if registry.get("schema_version") != 1:
            raise ValueError(
                "model-lineage trust-root registry schema_version must be 1"
            )
        if registry.get("kind") != "model_lineage_trust_root_registry":
            raise ValueError("model-lineage trust-root registry kind is invalid")
        roots: dict[str, Mapping[str, Any]] = {}
        for index, value in enumerate(
            _array(registry.get("roots"), "model-lineage registry roots")
        ):
            root = _validate_root(value)
            key_id = str(root["key_id"])
            if key_id in roots:
                raise ValueError(
                    "model-lineage trust-root registry repeats key_id at "
                    f"index {index}: {key_id}"
                )
            roots[key_id] = root
        self.assert_unchanged()
        return roots

    def validate(
        self,
        candidate_inputs: Mapping[str, Any],
        deployments: Mapping[str, Mapping[str, Any]],
        judge_trust_roots: Mapping[str, Mapping[str, Any]],
        *,
        observation_time: datetime,
    ) -> Mapping[str, Any]:
        """Validate one exact, independent three-role lineage mapping."""
        self.assert_unchanged()
        candidate = _object(candidate_inputs, "candidate model inputs")
        deployment_map = _object(deployments, "judge deployments")
        _exact_keys(
            deployment_map,
            {SEMANTIC_ROLE, THOUGHT_ROLE},
            "judge deployments",
        )
        judge_roots = _object(judge_trust_roots, "judge trust roots")
        _exact_keys(
            judge_roots,
            {SEMANTIC_ROLE, THOUGHT_ROLE},
            "judge trust roots",
        )
        envelope = self._attestation_source["value"]
        key_id = _signature_key_id(envelope)
        root = self.pinned_trust_roots().get(key_id)
        if root is None:
            raise ValueError(
                "model-lineage attestation signer is not pinned in "
                f"{_REGISTRY}"
            )
        judge_key_ids = {
            _sha256(
                _object(judge_roots[role], f"{role} judge trust root").get(
                    "key_id"
                ),
                f"{role} judge trust-root key_id",
            )
            for role in (SEMANTIC_ROLE, THOUGHT_ROLE)
        }
        if len(judge_key_ids) != 2:
            raise ValueError(
                "semantic and thought judge signers are not independent"
            )
        if key_id in judge_key_ids:
            raise ValueError(
                "model-lineage signer must differ from judge signers"
            )
        payload = _verify_envelope(envelope, root)
        _exact_keys(
            payload,
            {
                "schema_version",
                "kind",
                "namespace",
                "mapping_profile",
                "mapping_policy_sha256",
                "evidence_manifest_sha256",
                "candidate",
                "semantic_adversarial_judge",
                "thought_judge",
                "issued_at_utc",
                "expires_at_utc",
            },
            "candidate-judge lineage mapping payload",
        )
        if payload.get("schema_version") != 1:
            raise ValueError("lineage mapping payload schema_version must be 1")
        if payload.get("kind") != _PAYLOAD_KIND:
            raise ValueError("lineage mapping payload kind is invalid")
        expected_namespace = f"ed25519:{key_id}"
        if payload.get("namespace") != expected_namespace:
            raise ValueError("lineage mapping namespace does not match signer")
        if payload.get("mapping_profile") != _MAPPING_PROFILE:
            raise ValueError("lineage mapping profile is invalid")
        mapping_policy = _sha256(
            payload.get("mapping_policy_sha256"), "lineage mapping policy"
        )
        if mapping_policy != root["mapping_policy_sha256"]:
            raise ValueError("lineage mapping policy is not root-approved")
        evidence_manifest = _sha256(
            payload.get("evidence_manifest_sha256"),
            "lineage evidence manifest",
        )
        canonical_lineages = {
            "candidate": _candidate_member(payload.get("candidate"), candidate),
            SEMANTIC_ROLE: _judge_member(
                payload.get("semantic_adversarial_judge"),
                deployment_map[SEMANTIC_ROLE],
                SEMANTIC_ROLE,
            ),
            THOUGHT_ROLE: _judge_member(
                payload.get("thought_judge"),
                deployment_map[THOUGHT_ROLE],
                THOUGHT_ROLE,
            ),
        }
        candidate_checkpoint = _sha256(
            candidate.get("checkpoint_sha256"), "candidate checkpoint"
        )
        judge_artifacts = {
            _sha256(
                _object(
                    deployment_map[role].get("payload"),
                    f"{role} deployment payload",
                ).get("artifact_sha256"),
                f"{role} deployment artifact",
            )
            for role in (SEMANTIC_ROLE, THOUGHT_ROLE)
        }
        if len(judge_artifacts) != 2:
            raise ValueError(
                "semantic and thought judge artifacts are not independent"
            )
        if candidate_checkpoint in judge_artifacts:
            raise ValueError(
                "candidate checkpoint is an exact judge artifact; "
                "self-grading is forbidden"
            )
        judge_declared_lineages = {
            _sha256(
                _object(
                    deployment_map[role].get("payload"),
                    f"{role} deployment payload",
                ).get("lineage_sha256"),
                f"{role} declared lineage",
            )
            for role in (SEMANTIC_ROLE, THOUGHT_ROLE)
        }
        if len(judge_declared_lineages) != 2:
            raise ValueError(
                "semantic and thought declared lineages are not independent"
            )
        if len(set(canonical_lineages.values())) != 3:
            raise ValueError(
                "candidate and judge canonical lineages are not independent"
            )
        issued = _timestamp(
            payload.get("issued_at_utc"), "lineage attestation issuance"
        )
        expires = _timestamp(
            payload.get("expires_at_utc"), "lineage attestation expiry"
        )
        if expires <= issued or expires - issued > _MAX_ATTESTATION_LIFETIME:
            raise ValueError("lineage attestation lifetime is invalid")
        if observation_time.tzinfo is None:
            raise ValueError("lineage observation time must be timezone-aware")
        observed = observation_time.astimezone(timezone.utc)
        if observed < issued - _CLOCK_SKEW:
            raise ValueError("lineage attestation was issued in the future")
        if observed > expires:
            raise ValueError("lineage attestation is stale")
        self.assert_unchanged()
        return {
            "schema_version": 1,
            "kind": "candidate_judge_common_lineage_authority",
            "attestation": copy.deepcopy(envelope),
            "attestation_sha256": canonical_sha256(envelope),
            "attestation_file_sha256": self._attestation_source["sha256"],
            "attestation_file_byte_length": self._attestation_source[
                "byte_length"
            ],
            "registry_sha256": self._registry_source["sha256"],
            "signer_key_id": key_id,
            "namespace": expected_namespace,
            "mapping_profile": _MAPPING_PROFILE,
            "mapping_policy_sha256": mapping_policy,
            "evidence_manifest_sha256": evidence_manifest,
            "canonical_lineages": canonical_lineages,
            "issued_at_utc": payload["issued_at_utc"],
            "expires_at_utc": payload["expires_at_utc"],
        }


@contextmanager
def hold_model_lineage_authority(
    attestation_path: str | os.PathLike[str],
    *,
    repo_root: str | os.PathLike[str] | None = None,
) -> Iterator[ModelLineageSourceAuthority]:
    """Hold the exact registry and supplied mapping for one complete run."""
    root = Path(repo_root if repo_root is not None else _ROOT)
    registry_source = _open_held_json(
        root / _REGISTRY, "model-lineage trust-root registry"
    )
    attestation_source: Mapping[str, Any] | None = None
    try:
        attestation_source = _open_held_json(
            Path(attestation_path), "candidate-judge lineage attestation"
        )
        registry_identity = registry_source["identity"][:2]
        attestation_identity = attestation_source["identity"][:2]
        if registry_identity == attestation_identity:
            raise ValueError(
                "lineage registry and attestation must be distinct files"
            )
        authority = ModelLineageSourceAuthority(
            registry_source, attestation_source
        )
        authority.assert_unchanged()
        try:
            yield authority
        finally:
            authority.assert_unchanged()
    finally:
        if attestation_source is not None:
            os.close(int(attestation_source["descriptor"]))
        os.close(int(registry_source["descriptor"]))
