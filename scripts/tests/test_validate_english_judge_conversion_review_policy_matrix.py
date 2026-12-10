"""Exhaustive synthetic schema matrix for conversion-review policy V1."""

from __future__ import annotations

import base64
import copy
import hashlib
from pathlib import Path
import sys
from typing import Any, Mapping

import pytest


HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import validate_english_judge_conversion_review as validator  # noqa: E402


POLICY_VALUE = validator.parse_canonical_json(
    (validator.REPO_ROOT / validator.POLICY_RELATIVE_PATH).read_bytes(),
    label="matrix policy",
    pretty=True,
)
assert isinstance(POLICY_VALUE, dict)
POLICY: dict[str, Any] = POLICY_VALUE
SCHEMA_NAMES = tuple(POLICY["schemas"])
FIELD_MAP_NAMES = tuple(POLICY["field_schema_map"])
SELF_HASHED_SCHEMA_NAMES = tuple(POLICY["self_digest_fields"])
_STATIC_PUBLIC_BYTES = bytes(32)
_STATIC_SIGNATURE_BYTES = bytes(64)
_STATIC_PUBLIC_BASE64 = base64.b64encode(_STATIC_PUBLIC_BYTES).decode("ascii")
_STATIC_SIGNATURE_BASE64 = base64.b64encode(
    _STATIC_SIGNATURE_BYTES
).decode("ascii")
_STATIC_KEY_ID = hashlib.sha256(_STATIC_PUBLIC_BYTES).hexdigest()
_SHA256 = "a" * 64
_GIT_OID = "b" * 40
_UTC = "2026-01-01T00:00:00Z"


def _policy_lookup(expression: str) -> Any:
    components = expression.split(".")
    if components and components[0] == "policy":
        components = components[1:]
    value: Any = POLICY
    for component in components:
        value = value[component]
    return value


class PolicyValueFactory:
    """Construct minimal schema values without cryptographic operations."""

    def build(
        self,
        schema_name: str,
        *,
        role_hint: str | None = None,
    ) -> dict[str, Any]:
        fields = POLICY["schemas"][schema_name]
        result: dict[str, Any] = {}
        map_rule = POLICY["map_value_constraints"].get(schema_name)
        for field_name in fields:
            if map_rule is not None:
                result[field_name] = self._scalar_value(
                    schema_name,
                    field_name,
                    map_rule,
                    role_hint=role_hint,
                    containing=result,
                )
                continue
            path = f"{schema_name}.{field_name}"
            container = POLICY["container_constraints"].get(path)
            if container is not None:
                result[field_name] = self._container_value(
                    path,
                    container,
                    role_hint=role_hint,
                )
                continue
            child_schema = POLICY["field_schema_map"].get(path)
            if child_schema is None:
                child_schema = POLICY["field_schema_map"].get(
                    f"{schema_name}.*"
                )
            if child_schema is not None:
                result[field_name] = self.build(
                    child_schema,
                    role_hint=role_hint,
                )
                continue
            rule_name, rule = validator._scalar_rule_for(
                POLICY, schema_name, field_name
            )
            result[field_name] = self._scalar_value(
                schema_name,
                field_name,
                rule,
                rule_name=rule_name,
                role_hint=role_hint,
                containing=result,
            )

        self._complete_cross_field_shape(schema_name, result)
        digest_field = POLICY["self_digest_fields"].get(schema_name)
        if digest_field is not None:
            result[digest_field] = validator.self_hashed_object_sha256(
                result, digest_field
            )
        return result

    def _container_value(
        self,
        path: str,
        constraint: Mapping[str, Any],
        *,
        role_hint: str | None,
    ) -> Any:
        if constraint["json_type"] == "array":
            exact_source = constraint.get("exact_array_from")
            if exact_source is not None:
                return list(_policy_lookup(exact_source))
            element_schema = constraint.get("element_schema")
            assert isinstance(element_schema, str)
            return [self.build(element_schema, role_hint=role_hint)]

        exact_source = constraint.get("exact_keys_from")
        if exact_source is not None:
            keys = list(_policy_lookup(exact_source))
        else:
            keys = ["synthetic/file"]
        value_schema = constraint.get("value_schema")
        assert isinstance(value_schema, str)
        result: dict[str, Any] = {}
        for key in keys:
            child_role = key if key in POLICY["roles"] else role_hint
            result[key] = self.build(value_schema, role_hint=child_role)
        return result

    def _scalar_value(
        self,
        schema_name: str,
        field_name: str,
        rule: Mapping[str, Any],
        *,
        containing: Mapping[str, Any],
        role_hint: str | None,
        rule_name: str | None = None,
    ) -> Any:
        if "required_value" in rule:
            return copy.deepcopy(rule["required_value"])
        if "required_value_from" in rule:
            return copy.deepcopy(_policy_lookup(rule["required_value_from"]))
        if "value_map_from" in rule:
            return _policy_lookup(rule["value_map_from"])[schema_name]
        if rule_name == "authorized_role_for_containing_root_schema":
            return rule[schema_name]
        if rule.get("must_match_enclosing_role") is True:
            role = role_hint or containing.get("role") or POLICY["roles"][0]
            return POLICY["role_binding_constraints"][
                "findings_logical_name_by_role"
            ][role]
        if field_name == "role" and role_hint is not None:
            return role_hint
        if "allowed_values" in rule:
            return copy.deepcopy(rule["allowed_values"][0])
        if "allowed_values_from" in rule:
            return copy.deepcopy(_policy_lookup(rule["allowed_values_from"])[0])
        if "allowed_json_types" in rule and "null" in rule[
            "allowed_json_types"
        ]:
            return None

        named_values = {
            "bounded_huggingface_repository_id": "synthetic/model",
            "bounded_kernel_identity_string": "synthetic-kernel",
            "bounded_runtime_version": "3.12.0",
            "canonical_positive_decimal_string": "1.0",
            "canonical_repo_path": "synthetic/file",
            "canonical_request_path": (
                "docs/reports/english_judge_conversion_review/requests/"
                + "a" * 64
                + ".json"
            ),
            "canonical_utc": _UTC,
            "git_oid_sha1": _GIT_OID,
            "lower_hex_sha256": _SHA256,
            "nonnegative_integer": 0,
            "positive_byte_length": 1,
            "positive_integer": 1,
            "python_datetime_utc_isoformat": "2026-01-01T00:00:00+00:00",
            "sha256_image_id": "sha256:" + "a" * 64,
            "strict_base64_32_bytes": _STATIC_PUBLIC_BASE64,
            "strict_base64_64_bytes": _STATIC_SIGNATURE_BASE64,
            "zero_integer": 0,
        }
        if rule_name in named_values:
            return named_values[rule_name]
        json_type = rule.get("json_type")
        if json_type == "boolean":
            return False
        if json_type == "integer":
            return 0
        raise AssertionError(
            f"no synthetic scalar for {schema_name}.{field_name} "
            f"under {rule_name}"
        )

    def _complete_cross_field_shape(
        self,
        schema_name: str,
        value: dict[str, Any],
    ) -> None:
        if schema_name in {"governance_root", "reviewer_root"}:
            value["public_key_base64"] = _STATIC_PUBLIC_BASE64
            value["key_id"] = _STATIC_KEY_ID
        elif schema_name == "signature":
            value["key_id"] = _STATIC_KEY_ID
            value["value_base64"] = _STATIC_SIGNATURE_BASE64
        elif schema_name == "file_inventory":
            for binding in value["files"].values():
                binding["byte_length"] = 1
            value["file_count"] = len(value["files"])
            value["byte_length"] = sum(
                binding["byte_length"] for binding in value["files"].values()
            )
        elif schema_name == "acceptance_entry":
            value["generation"] = 1
            value["previous_entry_sha256"] = None
        elif schema_name == "acceptance_catalog":
            value["generation"] = len(value["acceptances"])
            value["head_entry_sha256"] = value["acceptances"][-1][
                "entry_sha256"
            ]
        elif schema_name == "revocation_payload":
            value["generation"] = 1
            value["previous_revocation_sha256"] = None
        elif schema_name == "revocation_registry":
            value["generation"] = len(value["revocations"])
            value["head_revocation_sha256"] = value["revocations"][-1][
                "revocation_sha256"
            ]


FACTORY = PolicyValueFactory()


def _mapped_children(parent: Any, mapping_path: str) -> list[Any]:
    schema_name, relative = mapping_path.split(".", 1)
    assert isinstance(parent, dict)
    if relative == "*":
        return list(parent.values())
    if relative.endswith("[]"):
        return list(parent[relative[:-2]])
    if relative.endswith(".*"):
        return list(parent[relative[:-2]].values())
    return [parent[relative]]


def test_policy_matrix_has_expected_complete_surface() -> None:
    assert len(SCHEMA_NAMES) == 43
    assert len(FIELD_MAP_NAMES) == 71
    assert len(SELF_HASHED_SCHEMA_NAMES) == 11


def test_every_policy_schema_accepts_its_minimal_synthetic_value() -> None:
    failures: dict[str, str] = {}
    for schema_name in SCHEMA_NAMES:
        try:
            enclosing_role = (
                POLICY["roles"][0]
                if schema_name == "findings_binding"
                else None
            )
            validator.validate_schema(
                FACTORY.build(schema_name),
                schema_name,
                POLICY,
                enclosing_role=enclosing_role,
            )
        except validator.ConversionReviewValidationError as exc:
            failures[schema_name] = str(exc)
    assert failures == {}


@pytest.mark.parametrize("schema_name", SCHEMA_NAMES)
def test_every_schema_rejects_one_missing_field(schema_name: str) -> None:
    value = FACTORY.build(schema_name)
    del value[next(iter(POLICY["schemas"][schema_name]))]

    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="keys are not exact",
    ):
        validator.validate_schema(value, schema_name, POLICY)


@pytest.mark.parametrize("schema_name", SCHEMA_NAMES)
def test_every_schema_rejects_one_extra_field(schema_name: str) -> None:
    value = FACTORY.build(schema_name)
    value["unexpected_matrix_field"] = False

    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="keys are not exact",
    ):
        validator.validate_schema(value, schema_name, POLICY)


def test_every_field_map_resolves_to_the_declared_exact_schema() -> None:
    covered: set[str] = set()
    for mapping_path, child_schema in POLICY["field_schema_map"].items():
        parent_schema = mapping_path.split(".", 1)[0]
        parent = FACTORY.build(parent_schema)
        children = _mapped_children(parent, mapping_path)
        assert children
        expected_keys = set(POLICY["schemas"][child_schema])
        assert all(
            isinstance(child, dict) and set(child) == expected_keys
            for child in children
        )
        covered.add(mapping_path)
    assert covered == set(FIELD_MAP_NAMES)


@pytest.mark.parametrize(
    ("schema_name", "field_name", "replacement"),
    [
        ("artifact_binding", "byte_length", False),
        ("signature", "algorithm", 1),
        ("acceptance_entry", "previous_entry_sha256", "not-a-digest"),
        ("request_publication", "path", "/absolute/request.json"),
        ("revocation_payload", "issued_at_utc", "2026-99-99T00:00:00Z"),
    ],
)
def test_representative_scalar_type_and_domain_mutations_fail(
    schema_name: str,
    field_name: str,
    replacement: Any,
) -> None:
    value = FACTORY.build(schema_name)
    value[field_name] = replacement

    with pytest.raises(validator.ConversionReviewValidationError):
        validator.validate_schema(value, schema_name, POLICY)


@pytest.mark.parametrize(
    ("schema_name", "field_name", "replacement"),
    [
        ("acceptance_catalog", "acceptances", {}),
        ("evidence_manifest", "roles", {"semantic_adversarial": {}}),
        ("file_inventory", "files", []),
        ("request_payload", "requested_roles", list(reversed(POLICY["roles"]))),
    ],
)
def test_representative_container_mutations_fail(
    schema_name: str,
    field_name: str,
    replacement: Any,
) -> None:
    value = FACTORY.build(schema_name)
    value[field_name] = replacement

    with pytest.raises(validator.ConversionReviewValidationError):
        validator.validate_schema(value, schema_name, POLICY)


@pytest.mark.parametrize(
    ("schema_name", "field_name"),
    [
        ("false_authority_flags", "model_authority"),
        ("false_protected_input_flags", "protected_fixture_consumed"),
        ("review_check_fields", "runtime_closed"),
        ("review_observation", "conversion_provenance_reviewed"),
    ],
)
def test_every_policy_map_value_constraint_rejects_its_opposite(
    schema_name: str,
    field_name: str,
) -> None:
    value = FACTORY.build(schema_name)
    value[field_name] = not value[field_name]

    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="forbidden value",
    ):
        validator.validate_schema(value, schema_name, POLICY)


def test_all_self_digests_are_constructed_and_mutation_is_rejected() -> None:
    for schema_name, digest_field in POLICY["self_digest_fields"].items():
        value = FACTORY.build(schema_name)
        assert value[digest_field] == validator.self_hashed_object_sha256(
            value, digest_field
        )

    findings = FACTORY.build("protected_free_findings")
    findings["findings_sha256"] = "f" * 64
    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="does not replay",
    ):
        validator.validate_schema(
            findings, "protected_free_findings", POLICY
        )


def test_schema_valid_candidates_are_not_governed_validation() -> None:
    candidates = {
        schema_name: FACTORY.build(schema_name)
        for schema_name in SCHEMA_NAMES
    }
    for schema_name, candidate in candidates.items():
        enclosing_role = (
            POLICY["roles"][0]
            if schema_name == "findings_binding"
            else None
        )
        validator.validate_schema(
            candidate,
            schema_name,
            POLICY,
            enclosing_role=enclosing_role,
        )
    assert candidates["pair_decision"]["decision"] == "accept"

    denial_cases = (
        (
            validator.validate_positive_review,
            "positive-review rejected: V1 production activation and "
            "positive conversion review are forbidden",
        ),
        (
            validator.validate_ptrace_runtime,
            "ptrace-runtime rejected: the governed ptrace runtime validator "
            "is not implemented",
        ),
        (
            validator.validate_fresh_remote_authority,
            "fresh-remote rejected: fresh remote authority and its "
            "ptrace-supervised Git/HTTPS closure are not implemented",
        ),
        (
            validator.validate_governance_acceptance,
            "governance-acceptance rejected: V1 has no eligible governance "
            "root, the acceptance catalog must remain empty, and governed "
            "acceptance validation is not implemented",
        ),
        (
            validator.validate_review_request,
            "request rejected: V1 has no eligible governance or reviewer root "
            "and cannot validate a signed request",
        ),
        (
            validator.validate_review_attestation,
            "review-attestation rejected: V1 has no eligible reviewer root "
            "and governed reviewer-attestation validation is not implemented",
        ),
        (
            validator.validate_pair_result,
            "result rejected: sealed pair-result validation and its authority "
            "joins are not implemented",
        ),
        (
            validator.validate_pair_decision,
            "pair-decision rejected: V1 forbids positive review and governed "
            "pair-decision validation is not implemented",
        ),
    )
    for call, message in denial_cases:
        for candidate in candidates.values():
            with pytest.raises(
                validator.UnsupportedGovernedOperation,
                match=message,
            ):
                call(candidate)

    for forbidden_surface in (
        "activate_production",
        "admit_positive_review",
        "allow_positive_review",
        "append_acceptance",
        "append_acceptance_catalog",
        "append_acceptance_entry",
        "apply_acceptance",
        "apply_governance_acceptance",
        "approve_positive_review",
        "authenticate_acceptance",
        "authenticate_acceptance_catalog",
        "authenticate_acceptance_entry",
        "authenticate_governance_acceptance",
        "authenticate_request",
        "authenticate_request_publication",
        "authenticate_review_attestation",
        "authenticate_review_request",
        "authenticate_reviewer_attestation",
        "authenticate_remote_transport",
        "authenticate_runtime_closure",
        "authenticate_runtime_closure_manifest",
        "authorize_positive_review",
        "attach_process",
        "attach_ptrace_runtime",
        "attach_tracee",
        "build_acceptance",
        "build_acceptance_catalog",
        "build_acceptance_entry",
        "build_governance_acceptance",
        "construct_acceptance",
        "construct_acceptance_catalog",
        "construct_acceptance_entry",
        "construct_governance_acceptance",
        "construct_positive_review",
        "create_acceptance",
        "create_acceptance_catalog",
        "create_acceptance_entry",
        "create_governance_acceptance",
        "create_positive_review",
        "derive_acceptance",
        "derive_governance_acceptance",
        "emit_acceptance",
        "emit_acceptance_entry",
        "emit_governance_acceptance",
        "load_acceptance",
        "load_acceptance_catalog",
        "load_acceptance_entry",
        "load_governance_acceptance",
        "build_request",
        "build_request_publication",
        "build_review_request",
        "build_pair_decision",
        "build_pair_result",
        "build_positive_review",
        "build_review_attestation",
        "build_reviewer_attestation",
        "build_fresh_remote_authority",
        "build_ptrace_runtime",
        "build_ptrace_runtime_authority",
        "build_ptrace_runtime_manifest",
        "build_remote_snapshot",
        "build_runtime_closure",
        "build_runtime_closure_manifest",
        "build_runtime_manifest",
        "construct_ptrace_runtime",
        "construct_remote_snapshot",
        "construct_runtime_closure",
        "create_ptrace_runtime",
        "create_private_bare_repository",
        "create_runtime_closure",
        "decode_syscall",
        "duplicate_tracee_fd",
        "emit_ptrace_runtime",
        "emit_remote_snapshot",
        "emit_runtime_closure_manifest",
        "fetch_remote_ref",
        "inspect_process",
        "inspect_process_memory",
        "inspect_procfs",
        "inspect_runtime_manifest",
        "inspect_syscalls",
        "launch_tracee",
        "load_ca_bundle",
        "load_elf",
        "load_process",
        "load_ptrace_runtime_manifest",
        "load_remote_credential",
        "load_remote_snapshot",
        "load_runtime_closure_manifest",
        "load_runtime_manifest",
        "mint_positive_review",
        "open_process_descriptor",
        "open_procfs",
        "parse_acceptance",
        "parse_acceptance_catalog",
        "parse_acceptance_entry",
        "parse_governance_acceptance",
        "parse_request",
        "parse_request_publication",
        "parse_review_request",
        "parse_review_attestation",
        "parse_reviewer_attestation",
        "parse_remote_snapshot",
        "parse_elf",
        "parse_ptrace_runtime_manifest",
        "parse_runtime_closure_manifest",
        "parse_runtime_manifest",
        "ptrace_attach",
        "ptrace_detach",
        "publish_acceptance",
        "publish_acceptance_catalog",
        "publish_acceptance_entry",
        "publish_governance_acceptance",
        "publish_request",
        "publish_request_publication",
        "publish_review_request",
        "publish_pair_decision",
        "publish_pair_result",
        "publish_positive_review",
        "publish_review_attestation",
        "publish_reviewer_attestation",
        "publish_ptrace_runtime",
        "publish_remote_snapshot",
        "publish_runtime_closure_manifest",
        "read_acceptance",
        "read_acceptance_catalog",
        "read_acceptance_entry",
        "read_governance_acceptance",
        "read_request",
        "read_request_publication",
        "read_review_request",
        "read_review_attestation",
        "read_reviewer_attestation",
        "read_remote_history",
        "read_remote_snapshot",
        "read_process_memory",
        "read_process_registers",
        "read_proc_maps",
        "read_procfs",
        "read_ptrace_runtime_manifest",
        "read_runtime_closure_manifest",
        "read_runtime_manifest",
        "resolve_acceptance_root",
        "resolve_acceptance_catalog",
        "resolve_governance_root",
        "resolve_remote_ref",
        "resolve_elf_closure",
        "resolve_process_id",
        "resolve_thread_id",
        "select_acceptance_root",
        "select_acceptance_catalog",
        "select_governance_root",
        "select_request_root",
        "select_reviewer_root",
        "select_remote_credential",
        "sign_acceptance",
        "sign_acceptance_entry",
        "sign_governance_acceptance",
        "sign_request",
        "sign_request_publication",
        "sign_review_request",
        "sign_pair_decision",
        "sign_positive_review",
        "sign_review_attestation",
        "sign_reviewer_attestation",
        "trace_remote_transport",
        "trace_child_process",
        "trace_child_runtime",
        "trace_process",
        "trace_syscalls",
        "validate_acceptance",
        "validate_acceptance_catalog",
        "validate_acceptance_chain",
        "validate_acceptance_entry",
        "validate_acceptance_history",
        "validate_acceptance_publication",
        "validate_acceptance_request_result_join",
        "validate_acceptance_signature",
        "validate_acceptance_time_window",
        "validate_governance_acceptance_history",
        "validate_governance_acceptance_signature",
        "validate_request_signature",
        "validate_request_nonce_history",
        "validate_request_publication",
        "validate_request_time_window",
        "validate_review_request_signature",
        "validate_review_attestation_signature",
        "validate_remote_history",
        "validate_remote_snapshot",
        "validate_ptrace_runtime_authority",
        "validate_ptrace_runtime_manifest",
        "validate_runtime_closure",
        "validate_runtime_closure_manifest",
        "validate_runtime_supervision",
        "verify_acceptance",
        "verify_acceptance_catalog",
        "verify_acceptance_entry",
        "verify_governance_acceptance",
        "verify_request",
        "verify_request_publication",
        "verify_review_request",
        "verify_review_attestation",
        "verify_reviewer_attestation",
        "verify_positive_review",
        "verify_remote_snapshot",
        "verify_ptrace_runtime",
        "verify_runtime_closure",
        "verify_runtime_closure_manifest",
        "verify_runtime_manifest",
        "spawn_tracee",
        "supervise_child_runtime",
        "wait_for_child_process",
        "wait_for_process",
        "wait_for_tracee",
        "write_acceptance",
        "write_acceptance_catalog",
        "write_acceptance_entry",
        "write_governance_acceptance",
        "write_request",
        "write_request_publication",
        "write_review_request",
        "write_pair_decision",
        "write_pair_result",
        "write_positive_review",
        "write_review_attestation",
        "write_reviewer_attestation",
        "write_remote_snapshot",
        "write_process_memory",
        "write_process_registers",
        "write_ptrace_runtime_manifest",
        "write_runtime_closure_manifest",
        "ctypes",
        "cryptography",
        "elftools",
        "http",
        "procfs",
        "psutil",
        "ptrace",
        "requests",
        "selectors",
        "signal",
        "socket",
        "ssl",
        "subprocess",
        "urllib",
    ):
        assert not hasattr(validator, forbidden_surface)


def test_role_key_context_rejects_embedded_role_and_findings_swaps() -> None:
    manifest = FACTORY.build("evidence_manifest")
    semantic = manifest["roles"]["semantic_adversarial"]
    semantic["role"] = "thought"
    semantic["role_member_sha256"] = validator.self_hashed_object_sha256(
        semantic,
        "role_member_sha256",
    )
    manifest["manifest_sha256"] = validator.self_hashed_object_sha256(
        manifest,
        "manifest_sha256",
    )
    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="does not match its enclosing role key",
    ):
        validator.validate_schema(manifest, "evidence_manifest", POLICY)

    decision = FACTORY.build("pair_decision")
    decision["roles"]["semantic_adversarial"]["logical_name"] = (
        POLICY["role_binding_constraints"]["findings_logical_name_by_role"][
            "thought"
        ]
    )
    decision["decision_sha256"] = validator.self_hashed_object_sha256(
        decision,
        "decision_sha256",
    )
    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="does not match its role",
    ):
        validator.validate_schema(decision, "pair_decision", POLICY)
