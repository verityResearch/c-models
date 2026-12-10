"""Synthetic tests for D-20260829-04's production-denied validator core."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable, NoReturn

import pytest


HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import validate_english_judge_conversion_review as validator  # noqa: E402


_GOVERNED_OBJECT_DENIAL_CASES = (
    (
        "positive-review",
        validator.validate_positive_review,
        "positive-review rejected: V1 production activation and positive "
        "conversion review are forbidden",
    ),
    (
        "ptrace-runtime",
        validator.validate_ptrace_runtime,
        "ptrace-runtime rejected: the governed ptrace runtime validator is "
        "not implemented",
    ),
    (
        "fresh-remote",
        validator.validate_fresh_remote_authority,
        "fresh-remote rejected: fresh remote authority and its "
        "ptrace-supervised Git/HTTPS closure are not implemented",
    ),
    (
        "governance-acceptance",
        validator.validate_governance_acceptance,
        "governance-acceptance rejected: V1 has no eligible governance root, "
        "the acceptance catalog must remain empty, and governed acceptance "
        "validation is not implemented",
    ),
    (
        "request",
        validator.validate_review_request,
        "request rejected: V1 has no eligible governance or reviewer root "
        "and cannot validate a signed request",
    ),
    (
        "review-attestation",
        validator.validate_review_attestation,
        "review-attestation rejected: V1 has no eligible reviewer root and "
        "governed reviewer-attestation validation is not implemented",
    ),
    (
        "result",
        validator.validate_pair_result,
        "result rejected: sealed pair-result validation and its authority "
        "joins are not implemented",
    ),
    (
        "pair-decision",
        validator.validate_pair_decision,
        "pair-decision rejected: V1 forbids positive review and governed "
        "pair-decision validation is not implemented",
    ),
)


def _copy_governance_files(destination: Path) -> Path:
    for relative in validator._CANONICAL_PATHS.values():
        source = validator.REPO_ROOT / relative
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
    return destination


def _policy() -> dict[str, Any]:
    value = validator.parse_canonical_json(
        (validator.REPO_ROOT / validator.POLICY_RELATIVE_PATH).read_bytes(),
        label="test policy",
        pretty=True,
    )
    assert isinstance(value, dict)
    return value


def _registry_values() -> dict[str, Any]:
    return {
        name: validator.parse_canonical_json(
            (validator.REPO_ROOT / relative).read_bytes(),
            label=f"test {name}",
            pretty=True,
        )
        for name, relative in validator._CANONICAL_PATHS.items()
        if name != "policy"
    }


def _rewrite(path: Path, value: Any) -> None:
    path.write_bytes(validator.canonical_json_bytes(value, pretty=True))


def _findings(policy: dict[str, Any]) -> dict[str, Any]:
    value: dict[str, Any] = {
        "schema_version": 1,
        "kind": policy["kind_values"]["protected_free_findings"],
        "role": "semantic_adversarial",
        "checks": {
            field: True for field in policy["schemas"]["review_check_fields"]
        },
        "blocker_count": 0,
        "protected_input_flags": {
            field: False
            for field in policy["schemas"]["false_protected_input_flags"]
        },
        "authority_flags": {
            field: False
            for field in policy["schemas"]["false_authority_flags"]
        },
        "findings_sha256": "0" * 64,
    }
    value["findings_sha256"] = validator.self_hashed_object_sha256(
        value, "findings_sha256"
    )
    return value


def test_exact_repository_state_is_explicitly_production_denied() -> None:
    result = validator.validate_local_fail_closed_state()

    assert result["local_fail_closed_posture_validated"] is True
    assert result["non_authoritative"] is True
    assert result["policy_file_sha256"] == validator.POLICY_FILE_SHA256
    assert result["governance_root_count"] == 0
    assert result["reviewer_root_count"] == 0
    assert result["local_empty_chain_state_replayed"] is True
    assert result["revocation_generation"] == 0
    assert result["revocation_head_revocation_sha256"] is None
    assert result["revocation_count"] == 0
    assert result["acceptance_generation"] == 0
    assert result["acceptance_head_entry_sha256"] is None
    assert result["acceptance_count"] == 0
    assert result["remote_first_parent_history_validated"] is False
    assert result["append_only_history_validated"] is False
    assert result["production_activation_allowed"] is False
    assert result["governance_acceptance_validation_supported"] is False
    assert result["request_validation_supported"] is False
    assert result["fresh_remote_validation_supported"] is False
    assert result["ptrace_runtime_validation_supported"] is False
    assert result["review_attestation_validation_supported"] is False
    assert result["pair_decision_validation_supported"] is False
    assert result["pair_result_validation_supported"] is False
    assert result["positive_conversion_review_supported"] is False
    assert result["conversion_provenance_reviewed"] is False
    assert result["independent_review_completed"] is False
    assert all(value is False for value in result["authority_flags"].values())
    assert all(
        value is False for value in result["protected_input_flags"].values()
    )
    assert all(
        value is False
        for role in result["review_observations"].values()
        for value in role.values()
    )


def test_synthetic_copy_replays_the_same_empty_posture(tmp_path: Path) -> None:
    repo = _copy_governance_files(tmp_path / "repo")

    result = validator.validate_local_fail_closed_state(repo)

    assert result["local_fail_closed_posture_validated"] is True
    assert result["governance_root_count"] == 0
    assert result["reviewer_root_count"] == 0


def test_repository_root_resolution_faults_are_normalized(tmp_path: Path) -> None:
    loop = tmp_path / "loop"
    loop.symlink_to(loop, target_is_directory=True)

    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="repository root cannot be validated",
    ):
        validator.validate_local_fail_closed_state(loop)


def test_policy_bytes_are_pinned_not_caller_selected(tmp_path: Path) -> None:
    repo = _copy_governance_files(tmp_path / "repo")
    path = repo / validator.POLICY_RELATIVE_PATH
    policy = _policy()
    policy["evidence"]["protected_or_scored_material_allowed"] = True
    _rewrite(path, policy)

    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="SHA-256 does not match the validator pin",
    ):
        validator.validate_local_fail_closed_state(repo)


@pytest.mark.parametrize(
    ("logical_name", "array_field"),
    [
        ("governance_root_registry", "roots"),
        ("reviewer_root_registry", "roots"),
        ("revocation_registry", "revocations"),
        ("acceptance_catalog", "acceptances"),
    ],
)
def test_every_nonempty_v1_governance_array_fails_before_member_use(
    tmp_path: Path,
    logical_name: str,
    array_field: str,
) -> None:
    repo = _copy_governance_files(tmp_path / "repo")
    path = repo / validator._CANONICAL_PATHS[logical_name]
    value = json.loads(path.read_text(encoding="utf-8"))
    value[array_field] = [{}]
    _rewrite(path, value)

    with pytest.raises(
        validator.ConversionReviewValidationError,
        match=rf"{array_field} must remain empty under V1",
    ):
        validator.validate_local_fail_closed_state(repo)


def test_empty_chain_metadata_must_equal_policy_state(tmp_path: Path) -> None:
    repo = _copy_governance_files(tmp_path / "repo")
    path = repo / validator._CANONICAL_PATHS["revocation_registry"]
    value = json.loads(path.read_text(encoding="utf-8"))
    value["generation"] = 1
    _rewrite(path, value)

    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="revocation registry does not equal the policy empty state",
    ):
        validator.validate_local_fail_closed_state(repo)


@pytest.mark.parametrize(
    "logical_name",
    ["revocation_registry", "acceptance_catalog"],
)
def test_empty_chain_generation_rejects_boolean_false(
    tmp_path: Path,
    logical_name: str,
) -> None:
    repo = _copy_governance_files(tmp_path / "repo")
    path = repo / validator._CANONICAL_PATHS[logical_name]
    value = json.loads(path.read_text(encoding="utf-8"))
    value["generation"] = False
    _rewrite(path, value)

    with pytest.raises(
        validator.ConversionReviewValidationError,
        match=r"generation has the wrong JSON type|does not equal the policy empty state",
    ):
        validator.validate_local_fail_closed_state(repo)


@pytest.mark.parametrize(
    ("logical_name", "head_field", "message"),
    [
        (
            "revocation_registry",
            "head_revocation_sha256",
            "revocation registry does not equal the policy empty state",
        ),
        (
            "acceptance_catalog",
            "head_entry_sha256",
            "acceptance catalog does not equal the policy empty state",
        ),
    ],
)
def test_empty_chain_nonnull_head_is_rejected(
    tmp_path: Path,
    logical_name: str,
    head_field: str,
    message: str,
) -> None:
    repo = _copy_governance_files(tmp_path / "repo")
    path = repo / validator._CANONICAL_PATHS[logical_name]
    value = json.loads(path.read_text(encoding="utf-8"))
    value[head_field] = "0" * 64
    _rewrite(path, value)

    with pytest.raises(validator.ConversionReviewValidationError, match=message):
        validator.validate_local_fail_closed_state(repo)


def test_nonempty_poison_member_is_rejected_without_member_access() -> None:
    class PoisonMember:
        def __getattribute__(self, _name: str) -> Any:
            raise AssertionError("registry member was accessed")

    registries = _registry_values()
    registries["acceptance_catalog"]["acceptances"] = [PoisonMember()]

    with pytest.raises(
        validator.ConversionReviewValidationError,
        match=r"acceptance_catalog\.acceptances must remain empty under V1",
    ):
        validator._replay_v1_local_empty_chain_state(registries, _policy())


def test_acceptance_and_revocation_registry_swap_is_rejected(
    tmp_path: Path,
) -> None:
    repo = _copy_governance_files(tmp_path / "repo")
    acceptance_path = repo / validator._CANONICAL_PATHS["acceptance_catalog"]
    revocation_path = repo / validator._CANONICAL_PATHS["revocation_registry"]
    acceptance_bytes = acceptance_path.read_bytes()
    revocation_bytes = revocation_path.read_bytes()
    acceptance_path.write_bytes(revocation_bytes)
    revocation_path.write_bytes(acceptance_bytes)

    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="exact empty-registry candidate",
    ):
        validator.validate_local_fail_closed_state(repo)


@pytest.mark.parametrize(
    "call",
    [
        validator.validate_governance_acceptance,
        validator.validate_review_request,
        validator.validate_fresh_remote_authority,
        validator.validate_ptrace_runtime,
        validator.validate_positive_review,
        validator.validate_review_attestation,
        validator.validate_pair_decision,
        validator.validate_pair_result,
    ],
)
def test_unimplemented_governed_layers_fail_closed(
    call: Callable[..., Any],
) -> None:
    with pytest.raises(validator.UnsupportedGovernedOperation, match="rejected"):
        call({"synthetic": True})


def test_cli_unsupported_operation_reports_only_false_review_state(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = validator.main(["--operation", "positive-review"])
    output = json.loads(capsys.readouterr().out)

    assert exit_code == 2
    assert output["local_fail_closed_posture_validated"] is False
    assert output["conversion_provenance_reviewed"] is False
    assert output["independent_review_completed"] is False
    assert output["non_authoritative"] is True
    assert output["positive_conversion_review_supported"] is False
    assert output["error"] == (
        "positive-review rejected: V1 production activation and positive "
        "conversion review are forbidden"
    )


class ExplodingOperand:
    """An operand that fails if a denial path observes it in any way."""

    @staticmethod
    def _explode(*_args: object, **_kwargs: object) -> NoReturn:
        raise AssertionError("governed-object denial observed an operand")

    __getattribute__ = _explode
    __iter__ = _explode
    __len__ = _explode
    __bool__ = _explode
    __str__ = _explode
    __repr__ = _explode
    __eq__ = _explode
    __hash__ = _explode
    __fspath__ = _explode


@pytest.mark.parametrize(
    ("_operation", "call", "message"),
    _GOVERNED_OBJECT_DENIAL_CASES,
)
def test_governed_object_denial_precedes_every_operand_and_repository_read(
    _operation: str,
    call: Callable[..., Any],
    message: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*_args: object, **_kwargs: object) -> NoReturn:
        raise AssertionError("governed-object denial crossed an input boundary")

    monkeypatch.setattr(validator, "validate_schema", forbidden)
    monkeypatch.setattr(validator, "parse_canonical_json", forbidden)
    monkeypatch.setattr(validator, "canonical_json_bytes", forbidden)
    monkeypatch.setattr(validator, "canonical_object_sha256", forbidden)
    monkeypatch.setattr(validator, "self_hashed_object_sha256", forbidden)
    monkeypatch.setattr(validator, "_validate_timestamp", forbidden)
    monkeypatch.setattr(validator, "_direct_path_status", forbidden)
    monkeypatch.setattr(validator, "_open_direct_parent", forbidden)
    monkeypatch.setattr(validator, "_read_exact_descriptor_bytes", forbidden)
    monkeypatch.setattr(
        validator, "validate_local_fail_closed_state", forbidden
    )
    monkeypatch.setattr(validator.HeldCanonicalJson, "open", forbidden)
    monkeypatch.setattr("builtins.open", forbidden)
    monkeypatch.setattr(validator.os, "open", forbidden)
    monkeypatch.setattr(validator.os, "replace", forbidden)
    monkeypatch.setattr(validator.hashlib, "sha256", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    monkeypatch.setattr(Path, "read_bytes", forbidden)
    monkeypatch.setattr(Path, "write_bytes", forbidden)
    monkeypatch.setattr(Path, "write_text", forbidden)
    monkeypatch.setattr(Path, "replace", forbidden)
    monkeypatch.setattr(Path, "resolve", forbidden)

    poison = ExplodingOperand()
    with pytest.raises(validator.UnsupportedGovernedOperation) as error:
        call(
            poison,
            acceptance=poison,
            acceptance_catalog=poison,
            acceptance_entry=poison,
            acceptance_envelope=poison,
            acceptance_payload=poison,
            accepted_at_utc=poison,
            artifact=poison,
            attestation=poison,
            authority_flags=poison,
            decision=poison,
            evidence_manifest=poison,
            elf=poison,
            file_descriptor=poison,
            file_descriptors=poison,
            fetch=poison,
            fd=poison,
            findings=poison,
            git=poison,
            governance_key_id=poison,
            governance_acceptance=poison,
            governance_root=poison,
            history=poison,
            https=poison,
            issued_at=poison,
            key=poison,
            loader=poison,
            memory=poison,
            memory_map=poison,
            network=poison,
            not_before_utc=poison,
            output=poison,
            pair_decision=poison,
            pair_result=poison,
            pair_result_file_sha256=poison,
            pair_result_sha256=poison,
            payload=poison,
            policy=poison,
            positive_review=poison,
            production_activation=poison,
            protected_input=poison,
            protected_input_flags=poison,
            previous_acceptance_entry_sha256=poison,
            previous_entry_sha256=poison,
            process=poison,
            process_id=poison,
            processes=poison,
            procfs=poison,
            proc_maps=poison,
            ptrace=poison,
            pid=poison,
            ref=poison,
            register=poison,
            registers=poison,
            remote_ref=poison,
            remote_snapshot=poison,
            repo_root=poison,
            request=poison,
            request_envelope=poison,
            request_nonce=poison,
            request_payload=poison,
            request_publication=poison,
            requested_roles=poison,
            reviewer_key_id=poison,
            reviewer_root=poison,
            runtime_closure=poison,
            runtime_manifest=poison,
            scored_input=poison,
            signature=poison,
            signing_deadline_utc=poison,
            syscall=poison,
            syscall_abi=poison,
            syscalls=poison,
            thread_id=poison,
            tid=poison,
            tls_ca_bundle=poison,
            transport_credential=poison,
            url=poison,
            validator=poison,
            wait=poison,
            waitpid=poison,
            child_process=poison,
            child_pid=poison,
            tracee=poison,
        )
    assert str(error.value) == message


@pytest.mark.parametrize(
    ("operation", "_call", "message"),
    _GOVERNED_OBJECT_DENIAL_CASES,
)
def test_governed_object_cli_denial_precedes_repository_resolution(
    operation: str,
    _call: Callable[..., Any],
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def forbidden(*_args: object, **_kwargs: object) -> NoReturn:
        raise AssertionError("result CLI crossed the repository boundary")

    loop = tmp_path / "repo-loop"
    loop.symlink_to(loop, target_is_directory=True)
    monkeypatch.setattr(
        validator, "validate_local_fail_closed_state", forbidden
    )
    monkeypatch.setattr(validator.HeldCanonicalJson, "open", forbidden)

    exit_code = validator.main([
        "--repo-root",
        str(loop),
        "--operation",
        operation,
    ])
    output = json.loads(capsys.readouterr().out)

    assert exit_code == 2
    assert output == {
        "schema": validator.POSTURE_SCHEMA,
        "schema_version": 1,
        "non_authoritative": True,
        "local_fail_closed_posture_validated": False,
        "request_validation_supported": False,
        "governance_acceptance_validation_supported": False,
        "fresh_remote_validation_supported": False,
        "ptrace_runtime_validation_supported": False,
        "positive_conversion_review_supported": False,
        "review_attestation_validation_supported": False,
        "pair_decision_validation_supported": False,
        "pair_result_validation_supported": False,
        "conversion_provenance_reviewed": False,
        "independent_review_completed": False,
        "error": message,
    }


@pytest.mark.parametrize(
    ("operation", "_call", "_message"),
    _GOVERNED_OBJECT_DENIAL_CASES,
)
def test_governed_object_cli_never_echoes_or_writes_opaque_operands(
    operation: str,
    _call: Callable[..., Any],
    _message: str,
    tmp_path: Path,
) -> None:
    secrets = (
        "DO_NOT_ECHO_RESULT_MATERIAL",
        "DO_NOT_ECHO_PRIVATE_KEY_PATH",
        "DO_NOT_ECHO_REMOTE_URL",
        "DO_NOT_ECHO_DECISION",
        "DO_NOT_ECHO_REQUEST",
        "DO_NOT_ECHO_ATTESTATION",
        "DO_NOT_ECHO_SIGNATURE",
        "DO_NOT_ECHO_UNKNOWN_SELECTOR",
        "DO_NOT_ECHO_REVIEWER_ROOT",
        "DO_NOT_ECHO_REVIEWER_KEY",
        "DO_NOT_ECHO_REQUEST_PUBLICATION",
        "DO_NOT_ECHO_EVIDENCE_MANIFEST",
        "DO_NOT_ECHO_PAIR_DECISION",
        "DO_NOT_ECHO_ACCEPTANCE",
        "DO_NOT_ECHO_ACCEPTANCE_PAYLOAD",
        "DO_NOT_ECHO_ACCEPTANCE_ENTRY",
        "DO_NOT_ECHO_ACCEPTANCE_CATALOG",
        "DO_NOT_ECHO_REMOTE_REF",
        "DO_NOT_ECHO_REMOTE_SNAPSHOT",
        "DO_NOT_ECHO_TRANSPORT_CREDENTIAL",
        "DO_NOT_ECHO_CA_BUNDLE",
        "DO_NOT_ECHO_GIT_OPERAND",
        "DO_NOT_ECHO_HTTPS_OPERAND",
        "DO_NOT_ECHO_FETCH_OPERAND",
        "DO_NOT_ECHO_NETWORK_OPERAND",
        "DO_NOT_ECHO_PTRACE_OPERAND",
        "DO_NOT_ECHO_HISTORY_OPERAND",
        "DO_NOT_ECHO_PID_OPERAND",
        "DO_NOT_ECHO_TID_OPERAND",
        "DO_NOT_ECHO_PROCESS_OPERAND",
        "DO_NOT_ECHO_PROCFS_OPERAND",
        "DO_NOT_ECHO_SYSCALL_OPERAND",
        "DO_NOT_ECHO_ELF_OPERAND",
        "DO_NOT_ECHO_LOADER_OPERAND",
        "DO_NOT_ECHO_FD_OPERAND",
        "DO_NOT_ECHO_RUNTIME_MANIFEST",
        "DO_NOT_ECHO_CHILD_PROCESS",
        "DO_NOT_ECHO_WAIT_OPERAND",
        "DO_NOT_ECHO_REGISTER_OPERAND",
        "DO_NOT_ECHO_MEMORY_OPERAND",
        "DO_NOT_ECHO_PROC_MAPS_OPERAND",
        "DO_NOT_ECHO_SYSCALL_ABI_OPERAND",
        "DO_NOT_ECHO_RUNTIME_CLOSURE",
        "DO_NOT_ECHO_TRACEE_OPERAND",
        "DO_NOT_ECHO_POSITIVE_REVIEW",
        "DO_NOT_ECHO_PRODUCTION_ACTIVATION",
        "DO_NOT_ECHO_PROTECTED_INPUT",
        "DO_NOT_ECHO_SCORED_INPUT",
    )
    output_path = tmp_path / f"{operation}-must-not-exist.json"
    before = tuple(tmp_path.iterdir())

    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-S",
            str(SCRIPTS / "validate_english_judge_conversion_review.py"),
            "--decision",
            secrets[3],
            "--operation",
            secrets[7],
            "--request",
            secrets[4],
            "--attestation",
            secrets[5],
            "--signature",
            secrets[6],
            "--output",
            str(output_path),
            "--reviewer-root",
            secrets[8],
            "--reviewer-key",
            secrets[9],
            "--request-publication",
            secrets[10],
            "--evidence-manifest",
            secrets[11],
            "--pair-decision",
            secrets[12],
            "--acceptance",
            secrets[13],
            "--acceptance-payload",
            secrets[14],
            "--acceptance-entry",
            secrets[15],
            "--acceptance-catalog",
            secrets[16],
            "--operation",
            operation,
            "--governance-acceptance",
            secrets[13],
            "--governance-acceptance-entry",
            secrets[15],
            "--governance-acceptance-catalog",
            secrets[16],
            "--remote-ref",
            secrets[17],
            "--remote-snapshot",
            secrets[18],
            "--credential",
            secrets[19],
            "--ca-bundle",
            secrets[20],
            "--git",
            secrets[21],
            "--https",
            secrets[22],
            "--fetch",
            secrets[23],
            "--network",
            secrets[24],
            "--ptrace",
            secrets[25],
            "--history",
            secrets[26],
            "--pid",
            secrets[27],
            "--tid",
            secrets[28],
            "--process",
            secrets[29],
            "--procfs",
            secrets[30],
            "--syscall",
            secrets[31],
            "--elf",
            secrets[32],
            "--loader",
            secrets[33],
            "--fd",
            secrets[34],
            "--runtime-manifest",
            secrets[35],
            "--child-process",
            secrets[36],
            "--wait",
            secrets[37],
            "--register",
            secrets[38],
            "--memory",
            secrets[39],
            "--proc-maps",
            secrets[40],
            "--syscall-abi",
            secrets[41],
            "--runtime-closure",
            secrets[42],
            "--tracee",
            secrets[43],
            "--positive-review",
            secrets[44],
            "--production-activation",
            secrets[45],
            "--protected-input",
            secrets[46],
            "--scored-input",
            secrets[47],
            "--artifact",
            secrets[0],
            "--key",
            secrets[1],
            "--url",
            secrets[2],
        ],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    assert result.returncode == 2
    assert result.stderr == ""
    posture = json.loads(result.stdout)
    assert posture["governance_acceptance_validation_supported"] is False
    assert posture["request_validation_supported"] is False
    assert posture["fresh_remote_validation_supported"] is False
    assert posture["ptrace_runtime_validation_supported"] is False
    assert posture["positive_conversion_review_supported"] is False
    assert posture["pair_decision_validation_supported"] is False
    assert posture["pair_result_validation_supported"] is False
    assert posture["review_attestation_validation_supported"] is False
    for secret in secrets:
        assert secret not in result.stdout
        assert secret not in result.stderr
    assert not output_path.exists()
    assert tuple(tmp_path.iterdir()) == before


@pytest.mark.parametrize(
    ("operation", "_call", "message"),
    _GOVERNED_OBJECT_DENIAL_CASES,
)
def test_governed_object_cli_freezes_denial_before_option_shaped_operands(
    operation: str,
    _call: Callable[..., Any],
    message: str,
    tmp_path: Path,
) -> None:
    secret = "DO_NOT_ECHO_INVALID_OPERATION"
    loop = tmp_path / "DO_NOT_ECHO_REPOSITORY_ROOT"
    loop.symlink_to(loop, target_is_directory=True)
    other_operations = tuple(
        candidate
        for candidate, _callable, _message in _GOVERNED_OBJECT_DENIAL_CASES
        if candidate != operation
    )
    scenarios = (
        ("--operation", operation, "--operation", "local-posture"),
        ("--operation", "local-posture", "--operation", operation),
        *(
            ("--operation", operation, "--operation", other)
            for other in other_operations
        ),
        ("--operation", operation, "--help"),
        ("--help", "--operation", operation),
        ("--operation", operation, "--repo-root", str(loop)),
        ("--operation", operation, "--operation", secret),
        (f"--operation={operation}",),
        ("--operation", f"--operation={operation}"),
        ("--operation", "--operation", operation),
        ("--operation", operation, "--"),
        ("--", "--operation", operation),
    )

    for arguments in scenarios:
        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                "-S",
                str(SCRIPTS / "validate_english_judge_conversion_review.py"),
                *arguments,
            ],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        assert result.returncode == 2
        assert result.stderr == ""
        assert json.loads(result.stdout)["error"] == message
        assert secret not in result.stdout
        assert str(loop) not in result.stdout


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (b'{"a":1,"a":1}\n', "repeats object key"),
        (b'{"a":1.0}\n', "non-integer number"),
        (b'{"a":-0}', "forbidden negative zero"),
        (b'\xef\xbb\xbf{}\n', "must not contain a BOM"),
        (b'{\n  "b": 1,\n  "a": 2\n}\n', "not exact canonical-pretty"),
    ],
)
def test_canonical_json_rejects_ambiguous_or_noncanonical_bytes(
    payload: bytes,
    message: str,
) -> None:
    pretty = payload.endswith(b"\n")
    with pytest.raises(validator.ConversionReviewValidationError, match=message):
        validator.parse_canonical_json(
            payload,
            label="synthetic JSON",
            pretty=pretty,
        )


@pytest.mark.parametrize(
    "value",
    [1.5, (1, 2), {1: "integer key"}, "\ud800"],
)
def test_canonical_encoder_rejects_values_outside_governed_json(
    value: Any,
) -> None:
    with pytest.raises(validator.ConversionReviewValidationError):
        validator.canonical_json_bytes(value)


def test_held_json_rejects_symlink_and_hardlink_inputs(tmp_path: Path) -> None:
    source = tmp_path / "source.json"
    source.write_bytes(b"{}\n")
    symlink = tmp_path / "symlink.json"
    symlink.symlink_to(source)

    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="cannot open|singly linked regular file",
    ):
        validator.HeldCanonicalJson.open(symlink, label="symlink")

    hardlink = tmp_path / "hardlink.json"
    os.link(source, hardlink)
    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="direct singly linked regular file",
    ):
        validator.HeldCanonicalJson.open(source, label="hardlink source")


def test_held_json_rejects_symlink_parent_and_fifo_without_blocking(
    tmp_path: Path,
) -> None:
    real_parent = tmp_path / "real"
    real_parent.mkdir()
    (real_parent / "value.json").write_bytes(b"{}\n")
    alias = tmp_path / "alias"
    alias.symlink_to(real_parent, target_is_directory=True)
    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="parent path is not direct",
    ):
        validator.HeldCanonicalJson.open(
            alias / "value.json",
            label="symlink parent",
        )

    fifo = tmp_path / "value.fifo"
    os.mkfifo(fifo)
    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="singly linked regular file",
    ):
        validator.HeldCanonicalJson.open(fifo, label="fifo")


def test_held_json_detects_path_mutation_before_consumption(tmp_path: Path) -> None:
    path = tmp_path / "held.json"
    path.write_bytes(b"{}\n")

    with validator.HeldCanonicalJson.open(path, label="held") as held:
        path.write_bytes(b'{\n  "changed": true\n}\n')
        with pytest.raises(
            validator.ConversionReviewValidationError,
            match="changed while held",
        ):
            held.assert_unchanged()


def test_held_json_rehashes_bytes_after_metadata_baseline_changes(
    tmp_path: Path,
) -> None:
    path = tmp_path / "held.json"
    path.write_bytes(b'{\n  "value": 1\n}\n')

    with validator.HeldCanonicalJson.open(path, label="held") as held:
        path.write_bytes(b'{\n  "value": 2\n}\n')
        held.identity = validator._identity(os.fstat(held.descriptor))
        with pytest.raises(
            validator.ConversionReviewValidationError,
            match="changed while held",
        ):
            held.assert_unchanged()


@pytest.mark.parametrize("suffix", [b" ", b"\n"])
def test_held_json_recheck_requires_exact_eof(
    tmp_path: Path,
    suffix: bytes,
) -> None:
    path = tmp_path / "held.json"
    original = b"{}\n"
    path.write_bytes(original)

    with validator.HeldCanonicalJson.open(path, label="held") as held:
        path.write_bytes(original + suffix)
        held.identity = validator._identity(os.fstat(held.descriptor))
        with pytest.raises(
            validator.ConversionReviewValidationError,
            match="extends beyond its held byte length",
        ):
            held.assert_unchanged()


def test_held_json_recheck_replays_stored_sha256(tmp_path: Path) -> None:
    path = tmp_path / "held.json"
    path.write_bytes(b"{}\n")

    with validator.HeldCanonicalJson.open(path, label="held") as held:
        held.sha256 = "0" * 64
        with pytest.raises(
            validator.ConversionReviewValidationError,
            match="changed while held",
        ):
            held.assert_unchanged()


def test_held_json_close_fault_is_normalized_without_masking_primary_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "held.json"
    path.write_bytes(b"{}\n")
    held = validator.HeldCanonicalJson.open(path, label="held")
    descriptor = held.descriptor
    original_close = validator.os.close

    def injected_close(candidate: int) -> None:
        if candidate == descriptor:
            raise OSError(5, "injected close fault")
        original_close(candidate)

    monkeypatch.setattr(validator.os, "close", injected_close)
    try:
        with pytest.raises(
            validator.ConversionReviewValidationError,
            match="primary validation failure",
        ):
            with held:
                raise validator.ConversionReviewValidationError(
                    "primary validation failure"
                )
    finally:
        original_close(descriptor)

    monkeypatch.setattr(validator.os, "close", original_close)
    second = validator.HeldCanonicalJson.open(path, label="second")
    second_descriptor = second.descriptor

    def second_injected_close(candidate: int) -> None:
        if candidate == second_descriptor:
            raise OSError(5, "injected close fault")
        original_close(candidate)

    monkeypatch.setattr(validator.os, "close", second_injected_close)
    try:
        with pytest.raises(
            validator.ConversionReviewValidationError,
            match="descriptor could not be closed",
        ):
            second.close()
    finally:
        original_close(second_descriptor)


def test_review_observations_are_boolean_false_only() -> None:
    policy = _policy()
    value = {
        "independent_review_completed": False,
        "conversion_provenance_reviewed": False,
    }
    validator.validate_schema(value, "review_observation", policy)

    value["conversion_provenance_reviewed"] = True
    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="forbidden value",
    ):
        validator.validate_schema(value, "review_observation", policy)


def test_synthetic_findings_require_exact_true_false_and_self_digest() -> None:
    policy = _policy()
    findings = _findings(policy)
    validator.validate_schema(findings, "protected_free_findings", policy)

    false_check = copy.deepcopy(findings)
    false_check["checks"]["runtime_closed"] = False
    false_check["findings_sha256"] = validator.self_hashed_object_sha256(
        false_check, "findings_sha256"
    )
    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="forbidden value",
    ):
        validator.validate_schema(
            false_check, "protected_free_findings", policy
        )

    type_confusion = copy.deepcopy(findings)
    type_confusion["blocker_count"] = False
    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="wrong JSON type",
    ):
        validator.validate_schema(
            type_confusion, "protected_free_findings", policy
        )

    stale_digest = copy.deepcopy(findings)
    stale_digest["findings_sha256"] = "f" * 64
    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="does not replay",
    ):
        validator.validate_schema(
            stale_digest, "protected_free_findings", policy
        )


def test_optional_digest_scalar_accepts_only_null_or_lower_sha256() -> None:
    policy = _policy()
    rule_name, rule = validator._scalar_rule_for(
        policy, "acceptance_entry", "previous_entry_sha256"
    )
    for value in (None, "a" * 64):
        validator._validate_scalar_rule(
            value,
            rule_name,
            rule,
            policy=policy,
            schema_name="acceptance_entry",
            field_name="previous_entry_sha256",
            containing={},
        )
    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="policy pattern",
    ):
        validator._validate_scalar_rule(
            "not-a-digest",
            rule_name,
            rule,
            policy=policy,
            schema_name="acceptance_entry",
            field_name="previous_entry_sha256",
            containing={},
        )


@pytest.mark.parametrize(
    "path",
    [".", "..", "../outside", "a/../outside", "a/./inside"],
)
def test_canonical_repo_path_rejects_dot_components(path: str) -> None:
    policy = _policy()
    rule = policy["scalar_type_rules"]["definitions"][
        "canonical_repo_path"
    ]
    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="dot-path traversal",
    ):
        validator._validate_scalar_rule(
            path,
            "canonical_repo_path",
            rule,
            policy=policy,
            schema_name="file_inventory.files",
            field_name="<key>",
            containing={},
        )


def test_schema_unknown_and_missing_fields_fail_closed() -> None:
    policy = _policy()
    findings = _findings(policy)
    del findings["blocker_count"]

    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="keys are not exact",
    ):
        validator.validate_schema(findings, "protected_free_findings", policy)
    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="unknown policy schema",
    ):
        validator.validate_schema({}, "invented_schema", policy)


def test_core_has_no_network_crypto_or_file_writer_surface() -> None:
    source = (
        SCRIPTS / "validate_english_judge_conversion_review.py"
    ).read_text(encoding="utf-8")

    assert "import socket" not in source
    assert "import subprocess" not in source
    assert "from cryptography" not in source
    assert "O_WRONLY" not in source
    assert "O_RDWR" not in source
