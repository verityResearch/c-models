"""Synthetic, production-free contract tests for D-20260905-07."""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
from pathlib import Path
from typing import Any, Iterator

import pytest

from validate_english_judge_conversion_review import (
    ConversionReviewValidationError,
    canonical_json_bytes,
)


ROOT = Path(__file__).resolve().parents[2]
POLICY = ROOT / "docs/reference/english_judge_conversion_review_policy.v2.json"
PROPOSAL = ROOT / (
    "docs/roadmap/tracks/capability_holdout_v2_20260808/"
    "conversion-review-policy-proposal.md"
)
V1_POLICY = ROOT / "docs/reference/english_judge_conversion_review_policy.v1.json"


def _validator() -> Any:
    return importlib.import_module("english_judge_conversion_review_v2_policy")


def _policy() -> dict[str, Any]:
    return json.loads(POLICY.read_bytes())


def _paths(value: Any, path: tuple[Any, ...] = ()) -> Iterator[tuple[Any, ...]]:
    if isinstance(value, dict):
        for key, member in value.items():
            yield from _paths(member, (*path, key))
    elif isinstance(value, list):
        for index, member in enumerate(value):
            yield from _paths(member, (*path, index))
    else:
        yield path


def test_repository_contract_is_pinned_and_non_authoritative() -> None:
    validator = _validator()
    raw = POLICY.read_bytes()
    result = validator.validate_policy_contract_bytes(raw)

    assert hashlib.sha256(raw).hexdigest() == validator.POLICY_FILE_SHA256
    assert result == {
        "schema_version": 2,
        "kind": "english_judge_conversion_review_policy_contract_check_v2",
        "profile": "owner_trusted_role_separation_v2",
        "policy_file_sha256": validator.POLICY_FILE_SHA256,
        "approved_design_sha256": hashlib.sha256(PROPOSAL.read_bytes()).hexdigest(),
        "proof_scope": "exact_pinned_policy_bytes_only",
        "non_authoritative": True,
        "production_activation_authorized": False,
        "conversion_review_authority": False,
        "downstream_authority": False,
        "protected_inputs_consumed": False,
    }
    assert "approved" not in result
    assert "independent_review_completed" not in result


def test_contract_preserves_design_scope_and_v1_inventories() -> None:
    policy = _policy()
    v1 = json.loads(V1_POLICY.read_bytes())
    assert policy["decision"] == "D-20260905-07"
    assert policy["approved_design"]["sha256"] == hashlib.sha256(
        PROPOSAL.read_bytes()
    ).hexdigest()
    assert policy["preserved_v1_policy_sha256"] == hashlib.sha256(
        V1_POLICY.read_bytes()
    ).hexdigest()
    assert policy["roles"] == v1["roles"]
    assert policy["evidence_files"] == v1["evidence"]["request_logical_names"]
    assert len(policy["evidence_files"]) == 8
    assert policy["review_checks"] == v1["schemas"]["review_check_fields"]
    assert len(policy["review_checks"]) == 11
    assert policy["downstream_false_fields"] == v1["acceptance"]["downstream_false_fields"]
    assert policy["implementation_stage"] == "policy_contract_only"
    assert all(value is False for value in policy["production_permissions"].values())
    assert policy["runtime_requirements"]["conversion_worker_decision"] == "D-20260829-03"
    assert policy["runtime_requirements"]["python_startup_flags"] == ["-I", "-B", "-S"]
    assert policy["runtime_requirements"]["designation_checked_at"] == [
        "request_issuance", "owner_acceptance_signing", "first_acceptance_publication"
    ]
    assert policy["publication_requirements"][
        "signed_but_unpublished_requires_current_designation"
    ] is True
    assert all(path.endswith(".v2.json") for path in policy["reserved_git_paths"].values())
    assert len(set(policy["reserved_git_paths"].values())) == len(policy["reserved_git_paths"])
    domains = policy["reserved_signature_domains"]
    assert len(set(domains.values())) == len(domains)


def test_every_policy_leaf_mutation_is_rejected() -> None:
    validator = _validator()
    policy = _policy()
    checked = 0
    for path in _paths(policy):
        changed = copy.deepcopy(policy)
        parent = changed
        for key in path[:-1]:
            parent = parent[key]
        value = parent[path[-1]]
        parent[path[-1]] = not value if type(value) is bool else "changed"
        with pytest.raises(ConversionReviewValidationError):
            validator.validate_policy_contract_bytes(canonical_json_bytes(changed, pretty=True))
        checked += 1
    assert checked >= 80


def test_every_top_level_key_omission_and_unknown_key_is_rejected() -> None:
    validator = _validator()
    policy = _policy()
    for key in policy:
        changed = copy.deepcopy(policy)
        del changed[key]
        with pytest.raises(ConversionReviewValidationError):
            validator.validate_policy_contract_bytes(canonical_json_bytes(changed, pretty=True))
    policy["approved"] = True
    with pytest.raises(ConversionReviewValidationError):
        validator.validate_policy_contract_bytes(canonical_json_bytes(policy, pretty=True))


@pytest.mark.parametrize("field", ["roles", "evidence_files", "review_checks"])
@pytest.mark.parametrize("change", ["reverse", "drop", "duplicate"])
def test_role_evidence_and_check_inventory_drift_rejects(field: str, change: str) -> None:
    validator = _validator()
    policy = _policy()
    if change == "reverse":
        policy[field].reverse()
    elif change == "drop":
        policy[field].pop()
    else:
        policy[field].append(policy[field][0])
    with pytest.raises(ConversionReviewValidationError):
        validator.validate_policy_contract_bytes(canonical_json_bytes(policy, pretty=True))


@pytest.mark.parametrize("data", [
    b"", b"{}\n", b"[]\n", b"null\n", b"true\n", b"NaN\n",
    b'{"duplicate":0,"duplicate":1}', b'{"number":-0}',
    b'{"number":1.0}', b'{"number":1e9999}', b'"\\ud800"', b"\xff",
    pytest.param(b"[" * 65536, id="excessive-nesting"),
    pytest.param(b" " * 65537, id="oversized-policy"),
])
def test_malformed_noncanonical_and_oversize_inputs_reject(data: bytes) -> None:
    with pytest.raises(ConversionReviewValidationError):
        _validator().validate_policy_contract_bytes(data)


def test_semantically_equal_serialization_drift_rejects() -> None:
    validator = _validator()
    raw = POLICY.read_bytes()
    for changed in (b"\xef\xbb\xbf" + raw, raw.rstrip(), raw + b"\n", raw.replace(b"\n", b"\r\n"),
                    json.dumps(json.loads(raw)).encode()):
        with pytest.raises(ConversionReviewValidationError):
            validator.validate_policy_contract_bytes(changed)


def test_v1_policy_and_bool_integer_confusion_reject() -> None:
    validator = _validator()
    with pytest.raises(ConversionReviewValidationError):
        validator.validate_policy_contract_bytes(V1_POLICY.read_bytes())
    policy = _policy()
    for key in policy["production_permissions"]:
        changed = copy.deepcopy(policy)
        changed["production_permissions"][key] = 0
        with pytest.raises(ConversionReviewValidationError):
            validator.validate_policy_contract_bytes(canonical_json_bytes(changed, pretty=True))


def test_exact_bytes_type_required_before_operand_inspection() -> None:
    class HostileBytes(bytes):
        def __len__(self) -> int:
            raise AssertionError("subclass inspected")

    class HostileObject:
        def __bytes__(self) -> bytes:
            raise AssertionError("operand coerced")

    for value in (
        HostileBytes(b"{}"), HostileObject(), bytearray(b"{}"),
        memoryview(b"{}"), None, "{}",
    ):
        with pytest.raises(ConversionReviewValidationError):
            _validator().validate_policy_contract_bytes(value)


def test_validation_has_no_ambient_io_or_mutable_output_reuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    validator = _validator()
    raw = POLICY.read_bytes()

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("policy-byte check attempted ambient I/O")

    with monkeypatch.context() as guard:
        guard.setattr("builtins.open", forbidden)
        guard.setattr("io.open", forbidden)
        guard.setattr("os.open", forbidden)
        guard.setattr("socket.socket", forbidden)
        guard.setattr("subprocess.Popen", forbidden)
        first = validator.validate_policy_contract_bytes(raw)
        first["production_activation_authorized"] = True
        second = validator.validate_policy_contract_bytes(raw)
    assert second["production_activation_authorized"] is False


def test_no_caller_selected_expected_digest() -> None:
    with pytest.raises(TypeError):
        _validator().validate_policy_contract_bytes(b"{}", expected_sha256="0" * 64)
