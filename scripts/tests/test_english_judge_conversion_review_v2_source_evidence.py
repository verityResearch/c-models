"""Signed source manifests must derive from original Git objects."""

import hashlib
import json

import pytest

from english_judge_conversion_review_v2_git_tree import derive_selected_source_manifest
from english_judge_conversion_review_v2_evidence import (
    derive_synthetic_evidence_manifest, replay_source_evidence_acceptance,
)
from validate_english_judge_conversion_review import canonical_json_bytes, ConversionReviewValidationError
from test_english_judge_conversion_review_v2_git_tree import fixture as source_fixture
from test_english_judge_conversion_review_v2_evidence import POLICY, NAMES, FILES
from test_validate_english_judge_conversion_review_pair_projection import _fixture, POLICY_BYTES as V1_POLICY
from test_english_judge_conversion_review_v2_synthetic_chain import _fixture as chain_fixture


def packet(source_manifest, overrides=None):
    pair = _fixture()
    files = tuple((NAMES[i], pair[key]) for i, key in enumerate(
        ("semantic_bytes", "thought_bytes", "build_bytes", "runtime_bytes"))) + FILES[4:6] + (
            (NAMES[6], source_manifest), FILES[7])
    manifest_bytes = derive_synthetic_evidence_manifest(
        policy_bytes=POLICY, preserved_v1_policy_bytes=V1_POLICY, evidence=files)
    manifest = json.loads(manifest_bytes)
    bindings = {"manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                "validator_source_sha256": hashlib.sha256(source_manifest).hexdigest(),
                "pair_sha256": manifest["shared_closure"]["pair_members_sha256"]}
    for role, prefix in (("semantic_adversarial", "semantic"), ("thought", "thought")):
        for field in ("deployment_sha256", "conversion_runtime_sha256"):
            bindings[prefix + "_" + field] = manifest["roles"][role][field]
    bindings.update(overrides or {})
    return dict(**chain_fixture(bindings), preserved_v1_policy_bytes=V1_POLICY,
                evidence=files, manifest_bytes=manifest_bytes)


def test_original_objects_join_signed_source_member():
    source = source_fixture()
    manifest = derive_selected_source_manifest(**source)
    result = replay_source_evidence_acceptance(**source, **packet(manifest))
    assert result["source_manifest_matches_objects"] is True
    assert result["transition"] == "append"
    assert result["all_eight_contents_validated"] is False
    assert result["source_designation_authenticated"] is False
    assert result["conversion_review_authority"] is False


@pytest.mark.parametrize("change", ["commit", "mode", "digest", "authority", "extra", "whitespace"])
def test_resigned_false_source_manifest_rejects(change):
    source = source_fixture()
    manifest = json.loads(derive_selected_source_manifest(**source))
    if change == "commit":
        manifest["commit_oid"] = "0" * 40
    elif change == "mode":
        manifest["members"][0]["mode"] = "100755"
    elif change == "digest":
        manifest["members"][0]["source_sha256"] = "0" * 64
    elif change == "authority":
        manifest["source_designation_authenticated"] = True
    elif change == "extra":
        manifest["approved"] = True
    encoded = canonical_json_bytes(manifest) + (b"\n" if change == "whitespace" else b"")
    with pytest.raises(ConversionReviewValidationError, match="source manifest"):
        replay_source_evidence_acceptance(**source, **packet(encoded))


def test_original_object_substitution_cannot_reuse_signed_manifest():
    source = source_fixture()
    signed = packet(derive_selected_source_manifest(**source))
    changed = source_fixture(data=b"different\n")
    with pytest.raises(ConversionReviewValidationError, match="source manifest"):
        replay_source_evidence_acceptance(**changed, **signed)


def test_matching_objects_cannot_rescue_wrong_signed_source_binding():
    source = source_fixture()
    signed = packet(derive_selected_source_manifest(**source),
                    {"validator_source_sha256": "0" * 64})
    with pytest.raises(ConversionReviewValidationError, match="validator_source_sha256"):
        replay_source_evidence_acceptance(**source, **signed)


def test_source_integrated_retry_preserves_catalog():
    source = source_fixture()
    args = packet(derive_selected_source_manifest(**source))
    first = replay_source_evidence_acceptance(**source, **args)
    context = json.loads(args["context_bytes"])
    context["catalog"] = json.loads(first["catalog_bytes"])
    args["context_bytes"] = canonical_json_bytes(context)
    retry = replay_source_evidence_acceptance(**source, **args)
    assert retry["transition"] == "identical_retry"
    assert retry["catalog_bytes"] == first["catalog_bytes"]
