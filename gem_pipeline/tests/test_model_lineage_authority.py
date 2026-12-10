"""Hostile tests for candidate-to-judge common-lineage authority."""

from __future__ import annotations

import base64
import copy
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import judge_authority
import model_lineage_authority


_NOW = datetime.now(timezone.utc).replace(microsecond=0)
_LINEAGE_PRIVATE = Ed25519PrivateKey.from_private_bytes(bytes.fromhex("71" * 32))


def _lineage_root(
    private_key: Ed25519PrivateKey = _LINEAGE_PRIVATE,
    policy_marker: str = "d",
) -> dict[str, object]:
    public = private_key.public_key().public_bytes(
        serialization.Encoding.Raw,
        serialization.PublicFormat.Raw,
    )
    return {
        "schema_version": 1,
        "kind": "ed25519_model_lineage_trust_root",
        "algorithm": "ed25519",
        "key_id": hashlib.sha256(public).hexdigest(),
        "public_key_base64": base64.b64encode(public).decode("ascii"),
        "mapping_policy_sha256": policy_marker * 64,
    }


LINEAGE_ROOT = _lineage_root()
CANDIDATE_INPUTS = {
    "checkpoint_path": "/held/model.pt",
    "checkpoint_sha256": "c" * 64,
    "sidecar_path": "/held/model.train_state.pt",
    "sidecar_sha256": "d" * 64,
    "tokenizer_path": "/held/tokenizer.json",
    "tokenizer_sha256": "e" * 64,
}
JUDGE_ROOTS = {
    judge_authority.SEMANTIC_ROLE: {"key_id": "a" * 64},
    judge_authority.THOUGHT_ROLE: {"key_id": "b" * 64},
}


def _deployments() -> dict[str, dict[str, object]]:
    result: dict[str, dict[str, object]] = {}
    for role, marker in (
        (judge_authority.SEMANTIC_ROLE, "a"),
        (judge_authority.THOUGHT_ROLE, "b"),
    ):
        attestation = {
            "schema_version": 2,
            "kind": "model_deployment_attestation",
            "payload": {
                "artifact_sha256": marker * 64,
                "lineage_sha256": hashlib.sha256(
                    f"{role}-declared".encode("utf-8")
                ).hexdigest(),
            },
            "signature": {"marker": marker},
        }
        result[role] = {
            "payload": attestation["payload"],
            "attestation": attestation,
            "attestation_sha256": judge_authority.canonical_sha256(attestation),
            "trust_root": JUDGE_ROOTS[role],
        }
    return result


def _signed_mapping(
    *,
    private_key: Ed25519PrivateKey = _LINEAGE_PRIVATE,
    root: dict[str, object] = LINEAGE_ROOT,
    mutate=None,
) -> dict[str, object]:
    deployments = _deployments()
    payload: dict[str, object] = {
        "schema_version": 1,
        "kind": "candidate_judge_common_lineage_mapping",
        "namespace": f"ed25519:{root['key_id']}",
        "mapping_profile": "artifact-provenance-common-lineage-v1",
        "mapping_policy_sha256": root["mapping_policy_sha256"],
        "evidence_manifest_sha256": "f" * 64,
        "candidate": {
            "kind": "candidate_checkpoint_bundle",
            "checkpoint_sha256": CANDIDATE_INPUTS["checkpoint_sha256"],
            "sidecar_sha256": CANDIDATE_INPUTS["sidecar_sha256"],
            "tokenizer_sha256": CANDIDATE_INPUTS["tokenizer_sha256"],
            "canonical_lineage_sha256": "1" * 64,
        },
        "semantic_adversarial_judge": {
            "role": judge_authority.SEMANTIC_ROLE,
            "deployment_attestation_sha256": deployments[
                judge_authority.SEMANTIC_ROLE
            ]["attestation_sha256"],
            "artifact_sha256": deployments[judge_authority.SEMANTIC_ROLE][
                "payload"
            ]["artifact_sha256"],
            "declared_lineage_sha256": deployments[
                judge_authority.SEMANTIC_ROLE
            ]["payload"]["lineage_sha256"],
            "canonical_lineage_sha256": "2" * 64,
        },
        "thought_judge": {
            "role": judge_authority.THOUGHT_ROLE,
            "deployment_attestation_sha256": deployments[
                judge_authority.THOUGHT_ROLE
            ]["attestation_sha256"],
            "artifact_sha256": deployments[judge_authority.THOUGHT_ROLE][
                "payload"
            ]["artifact_sha256"],
            "declared_lineage_sha256": deployments[
                judge_authority.THOUGHT_ROLE
            ]["payload"]["lineage_sha256"],
            "canonical_lineage_sha256": "3" * 64,
        },
        "issued_at_utc": judge_authority.format_utc(_NOW - timedelta(minutes=1)),
        "expires_at_utc": judge_authority.format_utc(_NOW + timedelta(days=1)),
    }
    if mutate is not None:
        mutate(payload)
    signature = private_key.sign(
        judge_authority.signature_message(
            "candidate_judge_lineage_attestation", 1, payload
        )
    )
    return {
        "schema_version": 1,
        "kind": "candidate_judge_lineage_attestation",
        "payload": payload,
        "signature": {
            "algorithm": "ed25519",
            "key_id": root["key_id"],
            "value_base64": base64.b64encode(signature).decode("ascii"),
        },
    }


def _write_registry(repo: Path, roots: list[dict[str, object]]) -> Path:
    path = repo / "docs/reference/model_lineage_trust_roots.v1.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "model_lineage_trust_root_registry",
                "roots": roots,
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return path


def _write_attestation(
    path: Path,
    value: dict[str, object] | None = None,
) -> Path:
    path.write_text(
        json.dumps(value or _signed_mapping(), sort_keys=True),
        encoding="utf-8",
    )
    return path


def _validate(
    tmp_path: Path,
    *,
    attestation: dict[str, object] | None = None,
    roots: list[dict[str, object]] | None = None,
    candidate_inputs: dict[str, object] | None = None,
    deployments: dict[str, dict[str, object]] | None = None,
    judge_roots: dict[str, dict[str, object]] | None = None,
    observation_time: datetime = _NOW,
) -> dict[str, object]:
    repo = tmp_path / "repo"
    _write_registry(repo, [LINEAGE_ROOT] if roots is None else roots)
    path = _write_attestation(tmp_path / "mapping.json", attestation)
    with model_lineage_authority.hold_model_lineage_authority(
        path, repo_root=repo
    ) as authority:
        return dict(
            authority.validate(
                candidate_inputs or CANDIDATE_INPUTS,
                deployments or _deployments(),
                judge_roots or JUDGE_ROOTS,
                observation_time=observation_time,
            )
        )


def test_signed_common_lineage_mapping_binds_all_three_roles(tmp_path):
    binding = _validate(tmp_path)

    assert binding["kind"] == "candidate_judge_common_lineage_authority"
    assert binding["attestation"] == _signed_mapping()
    assert binding["attestation_sha256"] == judge_authority.canonical_sha256(
        _signed_mapping()
    )
    assert binding["signer_key_id"] == LINEAGE_ROOT["key_id"]
    assert binding["canonical_lineages"] == {
        "candidate": "1" * 64,
        judge_authority.SEMANTIC_ROLE: "2" * 64,
        judge_authority.THOUGHT_ROLE: "3" * 64,
    }


def test_empty_production_registry_cannot_authorize_mapping(tmp_path):
    path = _write_attestation(tmp_path / "mapping.json")

    with model_lineage_authority.hold_model_lineage_authority(path) as authority:
        with pytest.raises(ValueError, match="not pinned"):
            authority.validate(
                CANDIDATE_INPUTS,
                _deployments(),
                JUDGE_ROOTS,
                observation_time=_NOW,
            )


def test_unpinned_mapping_signer_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="not pinned"):
        _validate(tmp_path, roots=[])


def test_mapping_signer_cannot_reuse_either_judge_root(tmp_path):
    judge_roots = copy.deepcopy(JUDGE_ROOTS)
    judge_roots[judge_authority.THOUGHT_ROLE]["key_id"] = LINEAGE_ROOT["key_id"]

    with pytest.raises(ValueError, match="must differ from judge signers"):
        _validate(tmp_path, judge_roots=judge_roots)


def test_judge_signers_must_remain_independent(tmp_path):
    judge_roots = copy.deepcopy(JUDGE_ROOTS)
    judge_roots[judge_authority.THOUGHT_ROLE]["key_id"] = \
        JUDGE_ROOTS[judge_authority.SEMANTIC_ROLE]["key_id"]

    with pytest.raises(ValueError, match="judge signers are not independent"):
        _validate(tmp_path, judge_roots=judge_roots)


def test_mapping_cannot_relabel_exact_candidate_judge_artifact(tmp_path):
    inputs = dict(CANDIDATE_INPUTS)
    inputs["checkpoint_sha256"] = "a" * 64
    attestation = _signed_mapping(
        mutate=lambda payload: payload["candidate"].__setitem__(
            "checkpoint_sha256", "a" * 64
        )
    )

    with pytest.raises(ValueError, match="exact judge artifact"):
        _validate(
            tmp_path,
            candidate_inputs=inputs,
            attestation=attestation,
        )


def test_forged_mapping_signature_is_rejected(tmp_path):
    attestation = _signed_mapping()
    attestation["signature"]["value_base64"] = base64.b64encode(
        b"\x00" * 64
    ).decode("ascii")

    with pytest.raises(ValueError, match="signature verification failed"):
        _validate(tmp_path, attestation=attestation)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda payload: payload.__setitem__("extra", True), "keys are not exact"),
        (
            lambda payload: payload.__setitem__("mapping_policy_sha256", "0" * 64),
            "mapping policy",
        ),
        (
            lambda payload: payload["candidate"].__setitem__(
                "checkpoint_sha256", "0" * 64
            ),
            "candidate checkpoint",
        ),
        (
            lambda payload: payload["candidate"].__setitem__(
                "sidecar_sha256", "0" * 64
            ),
            "candidate sidecar",
        ),
        (
            lambda payload: payload["candidate"].__setitem__(
                "tokenizer_sha256", "0" * 64
            ),
            "candidate tokenizer",
        ),
        (
            lambda payload: payload["semantic_adversarial_judge"].__setitem__(
                "deployment_attestation_sha256", "0" * 64
            ),
            "deployment attestation",
        ),
        (
            lambda payload: payload["semantic_adversarial_judge"].__setitem__(
                "artifact_sha256", "0" * 64
            ),
            "artifact",
        ),
        (
            lambda payload: payload["thought_judge"].__setitem__(
                "declared_lineage_sha256", "0" * 64
            ),
            "declared lineage",
        ),
        (
            lambda payload: payload["candidate"].__setitem__(
                "canonical_lineage_sha256", "2" * 64
            ),
            "canonical lineages are not independent",
        ),
        (
            lambda payload: payload["thought_judge"].__setitem__(
                "canonical_lineage_sha256", "2" * 64
            ),
            "canonical lineages are not independent",
        ),
        (
            lambda payload: payload.__setitem__(
                "issued_at_utc",
                judge_authority.format_utc(_NOW + timedelta(hours=1)),
            ),
            "issued in the future",
        ),
        (
            lambda payload: payload.__setitem__(
                "expires_at_utc",
                judge_authority.format_utc(_NOW - timedelta(seconds=1)),
            ),
            "stale",
        ),
        (
            lambda payload: payload.__setitem__(
                "expires_at_utc",
                judge_authority.format_utc(_NOW + timedelta(days=8)),
            ),
            "lifetime",
        ),
    ],
)
def test_mapping_substitution_and_time_fail_closed(tmp_path, mutation, message):
    with pytest.raises(ValueError, match=message):
        _validate(tmp_path, attestation=_signed_mapping(mutate=mutation))


def test_missing_candidate_bundle_digest_is_rejected(tmp_path):
    inputs = dict(CANDIDATE_INPUTS)
    inputs["sidecar_sha256"] = None

    with pytest.raises(ValueError, match="candidate sidecar"):
        _validate(tmp_path, candidate_inputs=inputs)


@pytest.mark.parametrize(
    "raw",
    [
        '{"schema_version":1,"schema_version":1}',
        '{"schema_version":1,"kind":"candidate_judge_lineage_attestation",'
        '"payload":NaN,"signature":{}}',
    ],
)
def test_attestation_json_rejects_duplicate_or_nonfinite_values(tmp_path, raw):
    repo = tmp_path / "repo"
    _write_registry(repo, [LINEAGE_ROOT])
    path = tmp_path / "mapping.json"
    path.write_text(raw, encoding="utf-8")

    with pytest.raises(ValueError, match="JSON|duplicate|non-finite"):
        with model_lineage_authority.hold_model_lineage_authority(
            path, repo_root=repo
        ):
            pass


def test_attestation_must_be_direct_and_singly_linked(tmp_path):
    repo = tmp_path / "repo"
    _write_registry(repo, [LINEAGE_ROOT])
    original = _write_attestation(tmp_path / "mapping.json")
    alias = tmp_path / "mapping-alias.json"
    os.link(original, alias)

    with pytest.raises(ValueError, match="singly linked"):
        with model_lineage_authority.hold_model_lineage_authority(
            original, repo_root=repo
        ):
            pass


def test_attestation_symlink_is_rejected(tmp_path):
    repo = tmp_path / "repo"
    _write_registry(repo, [LINEAGE_ROOT])
    target = _write_attestation(tmp_path / "mapping.json")
    alias = tmp_path / "mapping-link.json"
    alias.symlink_to(target)

    with pytest.raises(ValueError, match="symlink"):
        with model_lineage_authority.hold_model_lineage_authority(
            alias, repo_root=repo
        ):
            pass


def test_registry_rejects_unknown_keys_and_duplicate_roots(tmp_path):
    repo = tmp_path / "repo"
    registry = _write_registry(repo, [LINEAGE_ROOT, LINEAGE_ROOT])
    path = _write_attestation(tmp_path / "mapping.json")

    with model_lineage_authority.hold_model_lineage_authority(
        path, repo_root=repo
    ) as authority:
        with pytest.raises(ValueError, match="repeats key_id"):
            authority.pinned_trust_roots()

    registry.write_text(json.dumps({
        "schema_version": 1,
        "kind": "model_lineage_trust_root_registry",
        "roots": [LINEAGE_ROOT],
        "unreviewed": True,
    }), encoding="utf-8")
    with model_lineage_authority.hold_model_lineage_authority(
        path, repo_root=repo
    ) as authority:
        with pytest.raises(ValueError, match="keys are not exact"):
            authority.pinned_trust_roots()


def test_registry_access_cannot_mutate_held_authority(tmp_path):
    repo = tmp_path / "repo"
    _write_registry(repo, [LINEAGE_ROOT])
    path = _write_attestation(tmp_path / "mapping.json")

    with model_lineage_authority.hold_model_lineage_authority(
        path, repo_root=repo
    ) as authority:
        exposed = authority.pinned_trust_roots()
        exposed_root = exposed[str(LINEAGE_ROOT["key_id"])]
        assert isinstance(exposed_root, dict)
        exposed_root["mapping_policy_sha256"] = "0" * 64

        binding = authority.validate(
            CANDIDATE_INPUTS,
            _deployments(),
            JUDGE_ROOTS,
            observation_time=_NOW,
        )

    assert binding["mapping_policy_sha256"] == \
        LINEAGE_ROOT["mapping_policy_sha256"]


def test_registry_path_replacement_is_detected_at_context_exit(tmp_path):
    repo = tmp_path / "repo"
    registry = _write_registry(repo, [LINEAGE_ROOT])
    path = _write_attestation(tmp_path / "mapping.json")
    replacement = tmp_path / "replacement-registry.json"
    replacement.write_text(json.dumps({
        "schema_version": 1,
        "kind": "model_lineage_trust_root_registry",
        "roots": [],
    }), encoding="utf-8")

    with pytest.raises(ValueError, match="changed"):
        with model_lineage_authority.hold_model_lineage_authority(
            path, repo_root=repo
        ) as authority:
            assert LINEAGE_ROOT["key_id"] in authority.pinned_trust_roots()
            os.replace(replacement, registry)


def test_attestation_path_replacement_is_detected_at_context_exit(tmp_path):
    repo = tmp_path / "repo"
    _write_registry(repo, [LINEAGE_ROOT])
    path = _write_attestation(tmp_path / "mapping.json")
    replacement = _write_attestation(
        tmp_path / "replacement.json",
        _signed_mapping(
            mutate=lambda payload: payload.__setitem__(
                "evidence_manifest_sha256", "9" * 64
            )
        ),
    )

    with pytest.raises(ValueError, match="changed"):
        with model_lineage_authority.hold_model_lineage_authority(
            path, repo_root=repo
        ) as authority:
            authority.validate(
                CANDIDATE_INPUTS,
                _deployments(),
                JUDGE_ROOTS,
                observation_time=_NOW,
            )
            os.replace(replacement, path)
