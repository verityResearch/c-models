"""Exact synthetic evidence inventory; no semantic or execution authority."""

from __future__ import annotations

import hashlib
from typing import Any

from english_judge_conversion_review_v2_policy import validate_policy_contract_bytes
from english_judge_conversion_review_v2_synthetic_chain import replay_synthetic_acceptance
from english_judge_conversion_review_v2_git_tree import derive_selected_source_manifest
from validate_english_judge_conversion_review import (
    ConversionReviewValidationError,
    parse_canonical_json,
    canonical_json_bytes,
    project_schema_v2_pair,
)

MAX_EVIDENCE_FILE_BYTES = 4 * 1024 * 1024


def replay_source_evidence_acceptance(
    *, policy_bytes: bytes, preserved_v1_policy_bytes: bytes,
    evidence: tuple[tuple[str, bytes], ...], manifest_bytes: bytes,
    context_bytes: bytes, request_bytes: bytes, findings_bytes: tuple[bytes, bytes],
    attestation_bytes: bytes, result_bytes: bytes, acceptance_bytes: bytes,
    commit_oid: str, commit_bytes: bytes, trees: tuple[tuple[str, bytes], ...],
    sources: tuple[tuple[str, bytes], ...],
) -> dict[str, Any]:
    """Bind selected-source replay into synthetic signatures, not designation."""
    # Validate the exact bounded evidence tuple before indexing any member.
    derive_evidence_inventory(policy_bytes=policy_bytes, evidence=evidence)
    expected_source = derive_selected_source_manifest(
        commit_oid=commit_oid, commit_bytes=commit_bytes, trees=trees, sources=sources)
    if evidence[6][1] != expected_source:
        raise ConversionReviewValidationError("source manifest differs from original objects")
    receipt = replay_evidence_acceptance(
        policy_bytes=policy_bytes, preserved_v1_policy_bytes=preserved_v1_policy_bytes,
        evidence=evidence, manifest_bytes=manifest_bytes, context_bytes=context_bytes,
        request_bytes=request_bytes, findings_bytes=findings_bytes,
        attestation_bytes=attestation_bytes, result_bytes=result_bytes,
        acceptance_bytes=acceptance_bytes)
    return {
        **receipt, "kind": "synthetic_source_evidence_acceptance_replay_v2",
        "source_manifest_matches_objects": True, "source_designation_authenticated": False,
        "complete_import_closure_proved": False,
    }


def derive_evidence_inventory(
    *, policy_bytes: bytes, evidence: tuple[tuple[str, bytes], ...]
) -> dict[str, Any]:
    """Hash exactly eight ordered original byte inputs, without opening paths.

    This is only the inventory step. It does not validate file contents,
    authenticate a manifest, derive a pair, or discharge any review check.
    """
    policy_receipt = validate_policy_contract_bytes(policy_bytes)
    policy = parse_canonical_json(policy_bytes, label="pinned V2 policy", pretty=True)
    names = policy["evidence_files"]
    if type(evidence) is not tuple or len(evidence) != len(names):
        raise ConversionReviewValidationError("exact eight-member evidence tuple required")
    # Validate every type and bound before hashing any member.
    for wanted, member in zip(names, evidence, strict=True):
        if type(member) is not tuple or len(member) != 2:
            raise ConversionReviewValidationError("exact evidence member tuple required")
        name, data = member
        if type(name) is not str or name != wanted:
            raise ConversionReviewValidationError("evidence logical name or order differs")
        if type(data) is not bytes or not 0 < len(data) <= MAX_EVIDENCE_FILE_BYTES:
            raise ConversionReviewValidationError("evidence member must be bounded exact bytes")
    return {
        "kind": "synthetic_evidence_inventory_v2",
        "policy_sha256": policy_receipt["policy_file_sha256"],
        "evidence_files": [
            {"logical_name": name, "byte_length": len(data),
             "sha256": hashlib.sha256(data).hexdigest()}
            for name, data in evidence
        ],
        "contents_validated": False,
        "conversion_review_authority": False,
        "production_activation_authorized": False,
        "downstream_authority": False,
    }


def validate_evidence_file_bindings(
    *, policy_bytes: bytes, evidence: tuple[tuple[str, bytes], ...],
    bindings_bytes: bytes,
) -> dict[str, Any]:
    """Check the manifest's evidence_files map against original bytes.

    The supplied map is not a complete manifest. Its parent authentication,
    shared-closure joins and evidence contents require separate validation.
    """
    inventory = derive_evidence_inventory(policy_bytes=policy_bytes, evidence=evidence)
    if type(bindings_bytes) is not bytes or not 0 < len(bindings_bytes) <= 16384:
        raise ConversionReviewValidationError("evidence bindings must be bounded exact bytes")
    expected = {
        item["logical_name"]: {"byte_length": item["byte_length"], "sha256": item["sha256"]}
        for item in inventory["evidence_files"]
    }
    # Exact canonical bytes also reject extra keys, duplicate keys and bool/int
    # equality confusion. No caller-supplied digest selects the expected map.
    if bindings_bytes != canonical_json_bytes(expected):
        raise ConversionReviewValidationError("evidence file bindings differ from original bytes")
    return {
        **inventory,
        "kind": "synthetic_evidence_file_bindings_v2",
        "file_bindings_matched": True,
        "parent_manifest_authenticated": False,
    }


def project_evidence_pair(
    *, policy_bytes: bytes, preserved_v1_policy_bytes: bytes,
    evidence: tuple[tuple[str, bytes], ...], bindings_bytes: bytes,
) -> dict[str, Any]:
    """Derive report pair joins internally; leave remaining evidence unvalidated."""
    inventory = validate_evidence_file_bindings(
        policy_bytes=policy_bytes, evidence=evidence, bindings_bytes=bindings_bytes)
    pair = project_schema_v2_pair(
        policy_bytes=preserved_v1_policy_bytes,
        semantic_adversarial_report_bytes=evidence[0][1],
        thought_report_bytes=evidence[1][1],
        image_build_report_bytes=evidence[2][1],
        runtime_manifest_bytes=evidence[3][1],
    )
    return {
        **inventory,
        "kind": "synthetic_evidence_pair_projection_v2",
        "pair_members_sha256": pair.pair_members_sha256,
        "partial_shared_projection_canonical_json": pair.partial_shared_projection_canonical_json,
        "roles": [
            {"role": role.role, "deployment_sha256": role.deployment_sha256,
             "conversion_runtime_sha256": role.conversion_runtime_sha256,
             "role_member_sha256": role.role_member_sha256,
             "role_member_canonical_json": role.role_member_canonical_json,
             "replay_report_file_byte_length": role.replay_report_file_byte_length,
             "replay_report_file_sha256": role.replay_report_file_sha256,
             "replay_report_sha256": role.replay_report_sha256}
            for role in pair.roles
        ],
        "all_eight_contents_validated": False,
        "review_checks_executed": False,
    }


def derive_synthetic_evidence_manifest(
    *, policy_bytes: bytes, preserved_v1_policy_bytes: bytes,
    evidence: tuple[tuple[str, bytes], ...],
) -> bytes:
    """Derive a synthetic manifest from original evidence, not caller claims.

    The last four evidence contents are only byte-bound. This deliberately
    cannot produce the production evidence-manifest kind or review authority.
    """
    inventory = derive_evidence_inventory(policy_bytes=policy_bytes, evidence=evidence)
    files = {item["logical_name"]: {"byte_length": item["byte_length"], "sha256": item["sha256"]}
             for item in inventory["evidence_files"]}
    pair = project_evidence_pair(
        policy_bytes=policy_bytes, preserved_v1_policy_bytes=preserved_v1_policy_bytes,
        evidence=evidence, bindings_bytes=canonical_json_bytes(files))
    shared = parse_canonical_json(pair["partial_shared_projection_canonical_json"],
                                  label="derived shared projection", pretty=False)
    shared.update(
        full_regression_log=files["source_full_scripts_regression_log"],
        off_host_backup_manifest=files["off_host_backup_manifest"],
        review_policy_file_sha256=inventory["policy_sha256"],
        pair_members_sha256=pair["pair_members_sha256"],
    )
    value = {
        "schema_version": 2, "kind": "synthetic_evidence_manifest_v2",
        "mode": "synthetic", "policy_sha256": inventory["policy_sha256"],
        "roles": {role["role"]: parse_canonical_json(role["role_member_canonical_json"],
                    label="derived role", pretty=False) for role in pair["roles"]},
        "shared_closure": shared, "evidence_files": files,
        "all_eight_contents_validated": False, "parent_manifest_authenticated": False,
        "review_checks_executed": False, "conversion_review_authority": False,
        "production_activation_authorized": False, "downstream_authority": False,
    }
    value["manifest_sha256"] = hashlib.sha256(canonical_json_bytes(value)).hexdigest()
    return canonical_json_bytes(value)


def validate_synthetic_evidence_manifest(
    *, policy_bytes: bytes, preserved_v1_policy_bytes: bytes,
    evidence: tuple[tuple[str, bytes], ...], manifest_bytes: bytes,
) -> dict[str, Any]:
    """Compare supplied manifest bytes to derivation; do not authenticate origin."""
    if type(manifest_bytes) is not bytes or not 0 < len(manifest_bytes) <= 1024 * 1024:
        raise ConversionReviewValidationError("manifest must be bounded exact bytes")
    expected = derive_synthetic_evidence_manifest(
        policy_bytes=policy_bytes, preserved_v1_policy_bytes=preserved_v1_policy_bytes,
        evidence=evidence)
    if manifest_bytes != expected:
        raise ConversionReviewValidationError("manifest differs from original evidence derivation")
    return {
        "kind": "synthetic_evidence_manifest_comparison_v2",
        "manifest_file_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "manifest_matches_derivation": True,
        "parent_manifest_authenticated": False,
        "all_eight_contents_validated": False,
        "conversion_review_authority": False,
        "production_activation_authorized": False,
        "downstream_authority": False,
    }


def replay_evidence_acceptance(
    *, policy_bytes: bytes, preserved_v1_policy_bytes: bytes,
    evidence: tuple[tuple[str, bytes], ...], manifest_bytes: bytes,
    context_bytes: bytes, request_bytes: bytes, findings_bytes: tuple[bytes, bytes],
    attestation_bytes: bytes, result_bytes: bytes, acceptance_bytes: bytes,
) -> dict[str, Any]:
    """Replay synthetic signatures and evidence joins without production authority."""
    manifest_check = validate_synthetic_evidence_manifest(
        policy_bytes=policy_bytes, preserved_v1_policy_bytes=preserved_v1_policy_bytes,
        evidence=evidence, manifest_bytes=manifest_bytes)
    receipt = replay_synthetic_acceptance(
        policy_bytes=policy_bytes, context_bytes=context_bytes, request_bytes=request_bytes,
        findings_bytes=findings_bytes, attestation_bytes=attestation_bytes,
        result_bytes=result_bytes, acceptance_bytes=acceptance_bytes)
    # Both documents have already passed their complete bounded byte checks.
    manifest = parse_canonical_json(manifest_bytes, label="derived manifest", pretty=False)
    request = parse_canonical_json(request_bytes, label="verified synthetic request", pretty=False)["payload"]
    expected = {
        "manifest_sha256": manifest_check["manifest_file_sha256"],
        "validator_source_sha256": manifest["evidence_files"]["validator_source_closure_manifest"]["sha256"],
        "pair_sha256": manifest["shared_closure"]["pair_members_sha256"],
    }
    for role, prefix in (("semantic_adversarial", "semantic"), ("thought", "thought")):
        for field in ("deployment_sha256", "conversion_runtime_sha256"):
            expected[prefix + "_" + field] = manifest["roles"][role][field]
    for name, value in expected.items():
        if request["bindings"][name] != value:
            raise ConversionReviewValidationError("signed request differs from derived evidence: " + name)
    return {
        **receipt, "kind": "synthetic_evidence_acceptance_replay_v2",
        "evidence_bindings_matched": True,
        "all_eight_contents_validated": False, "review_checks_executed": False,
    }
