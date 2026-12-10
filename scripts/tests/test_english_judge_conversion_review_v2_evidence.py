"""Synthetic byte inventory tests, deliberately not evidence-validity tests."""

import hashlib
import json
from pathlib import Path

import pytest

from english_judge_conversion_review_v2_evidence import (
    MAX_EVIDENCE_FILE_BYTES,
    derive_evidence_inventory,
    validate_evidence_file_bindings,
    project_evidence_pair,
    derive_synthetic_evidence_manifest,
    validate_synthetic_evidence_manifest,
    replay_evidence_acceptance,
)
from validate_english_judge_conversion_review import ConversionReviewValidationError, canonical_json_bytes

POLICY = (Path(__file__).resolve().parents[2] /
          "docs/reference/english_judge_conversion_review_policy.v2.json").read_bytes()
NAMES = json.loads(POLICY)["evidence_files"]
FILES = tuple((name, ("synthetic fixture " + name).encode()) for name in NAMES)


def test_inventory_hashes_original_bytes_without_claiming_validity():
    result = derive_evidence_inventory(policy_bytes=POLICY, evidence=FILES)
    assert len(result["evidence_files"]) == 8
    for item, (name, data) in zip(result["evidence_files"], FILES, strict=True):
        assert item == {"logical_name": name, "byte_length": len(data),
                        "sha256": hashlib.sha256(data).hexdigest()}
    for field in ("contents_validated", "conversion_review_authority",
                  "production_activation_authorized", "downstream_authority"):
        assert result[field] is False


@pytest.mark.parametrize("index", range(8))
@pytest.mark.parametrize("bad", [b"", bytearray(b"x"), "path/to/file", None])
def test_every_member_rejects_invalid_bytes(index, bad):
    files = list(FILES)
    files[index] = (NAMES[index], bad)
    with pytest.raises(ConversionReviewValidationError):
        derive_evidence_inventory(policy_bytes=POLICY, evidence=tuple(files))


@pytest.mark.parametrize("files", [FILES[:-1], FILES + FILES[:1], FILES[::-1],
                                   FILES[:7] + FILES[:1], list(FILES)])
def test_inventory_rejects_omission_extra_order_duplicate_and_mutability(files):
    with pytest.raises(ConversionReviewValidationError):
        derive_evidence_inventory(policy_bytes=POLICY, evidence=files)


@pytest.mark.parametrize("extra", [0, 1])
def test_exact_size_boundary(extra):
    files = ((NAMES[0], b"x" * (MAX_EVIDENCE_FILE_BYTES + extra)),) + FILES[1:]
    if extra:
        with pytest.raises(ConversionReviewValidationError):
            derive_evidence_inventory(policy_bytes=POLICY, evidence=files)
    else:
        result = derive_evidence_inventory(policy_bytes=POLICY, evidence=files)
        assert result["evidence_files"][0]["byte_length"] == MAX_EVIDENCE_FILE_BYTES


@pytest.mark.parametrize("member", [None, (), (NAMES[0],),
                                    (NAMES[0], b"x", "extra"), [NAMES[0], b"x"]])
def test_member_shape_rejects(member):
    with pytest.raises(ConversionReviewValidationError):
        derive_evidence_inventory(policy_bytes=POLICY, evidence=(member,) + FILES[1:])


def test_bytes_subclass_rejects_without_running_overridden_length():
    class HostileBytes(bytes):
        def __len__(self):
            raise AssertionError("untrusted length executed")

    with pytest.raises(ConversionReviewValidationError):
        derive_evidence_inventory(
            policy_bytes=POLICY, evidence=((NAMES[0], HostileBytes(b"x")),) + FILES[1:])


def test_byte_substitution_changes_derived_hash_even_at_same_length():
    original = derive_evidence_inventory(policy_bytes=POLICY, evidence=FILES)
    data = FILES[0][1]
    changed = ((NAMES[0], b"X" + data[1:]),) + FILES[1:]
    result = derive_evidence_inventory(policy_bytes=POLICY, evidence=changed)
    assert result["evidence_files"][0]["byte_length"] == len(data)
    assert result["evidence_files"][0]["sha256"] != original["evidence_files"][0]["sha256"]
    assert result["contents_validated"] is False


def _bindings():
    return {name: {"byte_length": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            for name, data in FILES}


def test_file_bindings_match_original_bytes_without_parent_authority():
    result = validate_evidence_file_bindings(
        policy_bytes=POLICY, evidence=FILES, bindings_bytes=canonical_json_bytes(_bindings()))
    assert result["file_bindings_matched"] is True
    assert result["parent_manifest_authenticated"] is False
    assert result["contents_validated"] is False


@pytest.mark.parametrize("index", range(8))
@pytest.mark.parametrize("field", ["sha256", "byte_length"])
def test_each_file_binding_substitution_rejects(index, field):
    bindings = _bindings()
    bindings[NAMES[index]][field] = "0" * 64 if field == "sha256" else 1
    with pytest.raises(ConversionReviewValidationError):
        validate_evidence_file_bindings(
            policy_bytes=POLICY, evidence=FILES, bindings_bytes=canonical_json_bytes(bindings))


def test_changed_original_bytes_reject_old_manifest_bindings():
    changed = ((NAMES[0], b"X" + FILES[0][1][1:]),) + FILES[1:]
    with pytest.raises(ConversionReviewValidationError):
        validate_evidence_file_bindings(
            policy_bytes=POLICY, evidence=changed, bindings_bytes=canonical_json_bytes(_bindings()))


@pytest.mark.parametrize("change", ["missing", "extra", "bool_length", "extra_field",
                                    "newline", "duplicate", "mutable", "oversize"])
def test_binding_map_schema_and_serialization_reject(change):
    bindings = _bindings()
    if change == "missing":
        del bindings[NAMES[0]]
    elif change == "extra":
        bindings["extra"] = bindings[NAMES[0]]
    elif change == "bool_length":
        bindings[NAMES[0]]["byte_length"] = True
    elif change == "extra_field":
        bindings[NAMES[0]]["approved"] = True
    raw = canonical_json_bytes(bindings)
    if change == "newline":
        raw += b"\n"
    elif change == "duplicate":
        first = canonical_json_bytes({NAMES[0]: bindings[NAMES[0]]})[1:-1]
        raw = b"{" + first + b"," + raw[1:]
    elif change == "mutable":
        raw = bytearray(raw)
    elif change == "oversize":
        raw = b"x" * 16385
    with pytest.raises(ConversionReviewValidationError):
        validate_evidence_file_bindings(policy_bytes=POLICY, evidence=FILES, bindings_bytes=raw)


@pytest.mark.parametrize("mutation", ["none", "swap_roles", "runtime_companion", "build_companion", "v1_policy"])
def test_pair_projection_derives_from_original_reports(mutation):
    from test_validate_english_judge_conversion_review_pair_projection import (
        _fixture, _project, POLICY_BYTES as V1_POLICY,
    )
    fixture = _fixture()
    values = [fixture[key] for key in ("semantic_bytes", "thought_bytes", "build_bytes", "runtime_bytes")]
    if mutation == "swap_roles":
        values[0], values[1] = values[1], values[0]
    elif mutation == "runtime_companion":
        values[3] = _fixture(runtime_worker_byte_length=32, build_worker_byte_length=32)["runtime_bytes"]
    elif mutation == "build_companion":
        values[2] = _fixture(implementation_commit="7" * 40)["build_bytes"]
    files = tuple((NAMES[index], value) for index, value in enumerate(values)) + FILES[4:]
    bindings = canonical_json_bytes({name: {"byte_length": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                                     for name, data in files})
    arguments = dict(policy_bytes=POLICY, preserved_v1_policy_bytes=V1_POLICY,
                     evidence=files, bindings_bytes=bindings)
    if mutation == "v1_policy":
        arguments["preserved_v1_policy_bytes"] = V1_POLICY + b"\n"
    if mutation != "none":
        with pytest.raises(ConversionReviewValidationError):
            project_evidence_pair(**arguments)
    else:
        result = project_evidence_pair(**arguments)
        expected_pair = _project(fixture)
        assert result["pair_members_sha256"] == expected_pair.pair_members_sha256
        assert result["partial_shared_projection_canonical_json"] == expected_pair.partial_shared_projection_canonical_json
        for actual, expected in zip(result["roles"], expected_pair.roles, strict=True):
            assert actual == {
                "role": expected.role,
                "deployment_sha256": expected.deployment_sha256,
                "conversion_runtime_sha256": expected.conversion_runtime_sha256,
                "role_member_sha256": expected.role_member_sha256,
                "role_member_canonical_json": expected.role_member_canonical_json,
                "replay_report_file_byte_length": expected.replay_report_file_byte_length,
                "replay_report_file_sha256": expected.replay_report_file_sha256,
                "replay_report_sha256": expected.replay_report_sha256,
            }
        assert result["all_eight_contents_validated"] is False
        assert result["review_checks_executed"] is False
        assert result["conversion_review_authority"] is False
        manifest_bytes = derive_synthetic_evidence_manifest(
            policy_bytes=POLICY, preserved_v1_policy_bytes=V1_POLICY, evidence=files)
        manifest = json.loads(manifest_bytes)
        digest = manifest.pop("manifest_sha256")
        assert digest == hashlib.sha256(canonical_json_bytes(manifest)).hexdigest()
        assert manifest["kind"] == "synthetic_evidence_manifest_v2"
        assert manifest["evidence_files"] == json.loads(bindings)
        assert manifest["shared_closure"]["pair_members_sha256"] == expected_pair.pair_members_sha256
        for role in expected_pair.roles:
            assert manifest["roles"][role.role] == json.loads(role.role_member_canonical_json)
        assert manifest["all_eight_contents_validated"] is False
        assert manifest["conversion_review_authority"] is False


@pytest.mark.parametrize("change", ["none", "pair", "role", "backup", "authority", "extra"])
def test_manifest_comparison_rejects_rehashed_substitutions(change):
    from test_validate_english_judge_conversion_review_pair_projection import _fixture, POLICY_BYTES as V1_POLICY
    fixture = _fixture()
    values = [fixture[key] for key in ("semantic_bytes", "thought_bytes", "build_bytes", "runtime_bytes")]
    files = tuple((NAMES[index], data) for index, data in enumerate(values)) + FILES[4:]
    args = dict(policy_bytes=POLICY, preserved_v1_policy_bytes=V1_POLICY, evidence=files)
    original = derive_synthetic_evidence_manifest(**args)
    manifest = json.loads(original)
    if change == "pair":
        manifest["shared_closure"]["pair_members_sha256"] = "0" * 64
    elif change == "role":
        manifest["roles"]["semantic_adversarial"]["deployment_sha256"] = "0" * 64
    elif change == "backup":
        manifest["shared_closure"]["off_host_backup_manifest"]["sha256"] = "0" * 64
    elif change == "authority":
        manifest["conversion_review_authority"] = True
    elif change == "extra":
        manifest["approved"] = True
    if change != "none":
        del manifest["manifest_sha256"]
        manifest["manifest_sha256"] = hashlib.sha256(canonical_json_bytes(manifest)).hexdigest()
        with pytest.raises(ConversionReviewValidationError, match="original evidence"):
            validate_synthetic_evidence_manifest(**args, manifest_bytes=canonical_json_bytes(manifest))
    else:
        result = validate_synthetic_evidence_manifest(**args, manifest_bytes=original)
        assert result["manifest_matches_derivation"] is True
        assert result["parent_manifest_authenticated"] is False
        assert result["manifest_file_sha256"] == hashlib.sha256(original).hexdigest()


@pytest.mark.parametrize("mismatch", [None, "manifest_sha256", "pair_sha256",
    "validator_source_sha256",
    "semantic_deployment_sha256", "thought_deployment_sha256",
    "semantic_conversion_runtime_sha256", "thought_conversion_runtime_sha256"])
def test_signed_chain_must_match_derived_evidence(mismatch):
    from test_validate_english_judge_conversion_review_pair_projection import _fixture, POLICY_BYTES as V1_POLICY
    from test_english_judge_conversion_review_v2_synthetic_chain import _fixture as chain_fixture
    fixture = _fixture()
    files = tuple((NAMES[i], fixture[key]) for i, key in enumerate(
        ("semantic_bytes", "thought_bytes", "build_bytes", "runtime_bytes"))) + FILES[4:]
    manifest_bytes = derive_synthetic_evidence_manifest(
        policy_bytes=POLICY, preserved_v1_policy_bytes=V1_POLICY, evidence=files)
    manifest = json.loads(manifest_bytes)
    bindings = {"manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                "validator_source_sha256": hashlib.sha256(files[6][1]).hexdigest(),
                "pair_sha256": manifest["shared_closure"]["pair_members_sha256"]}
    for role, prefix in (("semantic_adversarial", "semantic"), ("thought", "thought")):
        for field in ("deployment_sha256", "conversion_runtime_sha256"):
            bindings[prefix + "_" + field] = manifest["roles"][role][field]
    if mismatch:
        bindings[mismatch] = "0" * 64
    packet = chain_fixture(bindings)
    args = dict(**packet, preserved_v1_policy_bytes=V1_POLICY,
                evidence=files, manifest_bytes=manifest_bytes)
    if mismatch:
        with pytest.raises(ConversionReviewValidationError, match="derived evidence"):
            replay_evidence_acceptance(**args)
    else:
        result = replay_evidence_acceptance(**args)
        assert result["transition"] == "append"
        assert result["evidence_bindings_matched"] is True
        assert result["all_eight_contents_validated"] is False
        assert result["conversion_review_authority"] is False
        context = json.loads(args["context_bytes"])
        context["catalog"] = json.loads(result["catalog_bytes"])
        args["context_bytes"] = canonical_json_bytes(context)
        retry = replay_evidence_acceptance(**args)
        assert retry["transition"] == "identical_retry"
        assert retry["catalog_bytes"] == result["catalog_bytes"]
        # A newly self-consistent manifest cannot borrow the old signatures.
        changed_files = files[:4] + ((files[4][0], b"changed synthetic log"),) + files[5:]
        args["evidence"] = changed_files
        args["manifest_bytes"] = derive_synthetic_evidence_manifest(
            policy_bytes=POLICY, preserved_v1_policy_bytes=V1_POLICY, evidence=changed_files)
        with pytest.raises(ConversionReviewValidationError, match="derived evidence: manifest_sha256"):
            replay_evidence_acceptance(**args)
