"""Focused tests for the D-20260829-04 denial-only bootstrap."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from typing import Callable, Iterator

import pytest


HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
REPO_ROOT = SCRIPTS.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import bootstrap_english_judge_conversion_review_validator as bootstrap  # noqa: E402
import validate_english_judge_conversion_review as validator  # noqa: E402


_REQUEST_DENIAL_MESSAGE = (
    "request rejected: V1 has no eligible governance or reviewer root and "
    "cannot validate a signed request"
)
_GOVERNANCE_ACCEPTANCE_DENIAL_MESSAGE = (
    "governance-acceptance rejected: V1 has no eligible governance root, "
    "the acceptance catalog must remain empty, and governed acceptance "
    "validation is not implemented"
)
_FRESH_REMOTE_DENIAL_MESSAGE = (
    "fresh-remote rejected: fresh remote authority and its "
    "ptrace-supervised Git/HTTPS closure are not implemented"
)
_PTRACE_RUNTIME_DENIAL_MESSAGE = (
    "ptrace-runtime rejected: the governed ptrace runtime validator is not "
    "implemented"
)
_POSITIVE_REVIEW_DENIAL_MESSAGE = (
    "positive-review rejected: V1 production activation and positive "
    "conversion review are forbidden"
)
_REVIEW_ATTESTATION_DENIAL_MESSAGE = (
    "review-attestation rejected: V1 has no eligible reviewer root and "
    "governed reviewer-attestation validation is not implemented"
)
_PAIR_DECISION_DENIAL_MESSAGE = (
    "pair-decision rejected: V1 forbids positive review and governed "
    "pair-decision validation is not implemented"
)
_PAIR_RESULT_DENIAL_MESSAGE = (
    "result rejected: sealed pair-result validation and its authority joins "
    "are not implemented"
)


def _run_bootstrap(repo_root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-S",
            str(SCRIPTS /
                "bootstrap_english_judge_conversion_review_validator.py"),
            "--repo-root",
            str(repo_root),
        ],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _install_fake_validator(
    monkeypatch: pytest.MonkeyPatch,
    deny_request: Callable[[], object],
    *,
    deny_positive_review: Callable[[], object] | None = None,
    deny_ptrace_runtime: Callable[[], object] | None = None,
    deny_fresh_remote: Callable[[], object] | None = None,
    deny_governance_acceptance: Callable[[], object] | None = None,
    deny_review_attestation: Callable[[], object] | None = None,
    deny_pair_decision: Callable[[], object] | None = None,
    deny_pair_result: Callable[[], object] | None = None,
    validate_state: Callable[[Path], object] | None = None,
    include_pair_result: bool = True,
) -> None:
    if deny_positive_review is None:
        deny_positive_review = validator.validate_positive_review
    if deny_ptrace_runtime is None:
        deny_ptrace_runtime = validator.validate_ptrace_runtime
    if deny_fresh_remote is None:
        deny_fresh_remote = validator.validate_fresh_remote_authority
    if deny_governance_acceptance is None:
        deny_governance_acceptance = validator.validate_governance_acceptance
    if deny_review_attestation is None:
        deny_review_attestation = validator.validate_review_attestation
    if deny_pair_decision is None:
        deny_pair_decision = validator.validate_pair_decision
    if deny_pair_result is None:
        deny_pair_result = validator.validate_pair_result
    if validate_state is None:
        validate_state = (
            lambda _root: validator.validate_local_fail_closed_state(REPO_ROOT)
        )
    module = SimpleNamespace(
        validate_local_fail_closed_state=validate_state,
        validate_review_attestation=deny_review_attestation,
        validate_pair_decision=deny_pair_decision,
        validate_positive_review=deny_positive_review,
        validate_ptrace_runtime=deny_ptrace_runtime,
        validate_fresh_remote_authority=deny_fresh_remote,
        validate_governance_acceptance=deny_governance_acceptance,
        validate_review_request=deny_request,
        UnsupportedGovernedOperation=validator.UnsupportedGovernedOperation,
    )
    if include_pair_result:
        module.validate_pair_result = deny_pair_result

    @contextmanager
    def fake_load(_root: Path) -> Iterator[SimpleNamespace]:
        yield module

    monkeypatch.setattr(bootstrap, "_require_isolated_runtime", lambda: None)
    monkeypatch.setattr(
        bootstrap, "_direct_repository_root", lambda _root: REPO_ROOT
    )
    monkeypatch.setattr(bootstrap, "_load_exact_validator", fake_load)


def test_exact_isolated_bootstrap_replays_state_then_denies_request() -> None:
    result = _run_bootstrap(REPO_ROOT)

    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr == (
        "conversion-review bootstrap denied: request rejected: V1 has no "
        "eligible governance or reviewer root and cannot validate a signed "
        "request\n"
    )


def test_request_denial_requires_the_exact_exception_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class ForgedDenial(validator.UnsupportedGovernedOperation):
        pass

    def forged_request_denial() -> object:
        raise ForgedDenial(_REQUEST_DENIAL_MESSAGE)

    _install_fake_validator(monkeypatch, forged_request_denial)
    with pytest.raises(ForgedDenial, match=_REQUEST_DENIAL_MESSAGE):
        bootstrap.bootstrap_validator(REPO_ROOT)


def test_request_denial_requires_the_exact_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def drifted_request_denial() -> object:
        raise validator.UnsupportedGovernedOperation(
            "request rejected: drifted denial"
        )

    _install_fake_validator(monkeypatch, drifted_request_denial)
    with pytest.raises(
        bootstrap.BootstrapValidationError,
        match="pinned validator request denial text drifted",
    ):
        bootstrap.bootstrap_validator(REPO_ROOT)


def test_request_denial_cannot_return(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_validator(monkeypatch, lambda: None)
    with pytest.raises(
        bootstrap.BootstrapValidationError,
        match="returned from its mandatory request-denial path",
    ):
        bootstrap.bootstrap_validator(REPO_ROOT)


def test_positive_review_denial_requires_the_exact_exception_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class ForgedDenial(validator.UnsupportedGovernedOperation):
        pass

    def forged_positive_review_denial() -> object:
        raise ForgedDenial(_POSITIVE_REVIEW_DENIAL_MESSAGE)

    _install_fake_validator(
        monkeypatch,
        validator.validate_review_request,
        deny_positive_review=forged_positive_review_denial,
    )
    with pytest.raises(ForgedDenial, match="positive-review rejected"):
        bootstrap.bootstrap_validator(REPO_ROOT)


def test_positive_review_denial_requires_the_exact_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def drifted_positive_review_denial() -> object:
        raise validator.UnsupportedGovernedOperation(
            "positive-review rejected: drifted denial"
        )

    _install_fake_validator(
        monkeypatch,
        validator.validate_review_request,
        deny_positive_review=drifted_positive_review_denial,
    )
    with pytest.raises(
        bootstrap.BootstrapValidationError,
        match="pinned validator positive-review denial text drifted",
    ):
        bootstrap.bootstrap_validator(REPO_ROOT)


def test_positive_review_denial_cannot_return(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_validator(
        monkeypatch,
        validator.validate_review_request,
        deny_positive_review=lambda: None,
    )
    with pytest.raises(
        bootstrap.BootstrapValidationError,
        match="returned from positive-review denial",
    ):
        bootstrap.bootstrap_validator(REPO_ROOT)


def test_pair_result_denial_requires_the_exact_exception_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class ForgedDenial(validator.UnsupportedGovernedOperation):
        pass

    def forged_pair_result_denial() -> object:
        raise ForgedDenial(_PAIR_RESULT_DENIAL_MESSAGE)

    _install_fake_validator(
        monkeypatch,
        validator.validate_review_request,
        deny_pair_result=forged_pair_result_denial,
    )
    with pytest.raises(ForgedDenial, match="result rejected"):
        bootstrap.bootstrap_validator(REPO_ROOT)


def test_pair_result_denial_requires_the_exact_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def drifted_pair_result_denial() -> object:
        raise validator.UnsupportedGovernedOperation(
            "result rejected: drifted denial"
        )

    _install_fake_validator(
        monkeypatch,
        validator.validate_review_request,
        deny_pair_result=drifted_pair_result_denial,
    )
    with pytest.raises(
        bootstrap.BootstrapValidationError,
        match="pinned validator pair-result denial text drifted",
    ):
        bootstrap.bootstrap_validator(REPO_ROOT)


def test_pair_result_denial_cannot_return(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_validator(
        monkeypatch,
        validator.validate_review_request,
        deny_pair_result=lambda: None,
    )
    with pytest.raises(
        bootstrap.BootstrapValidationError,
        match="returned from pair-result denial",
    ):
        bootstrap.bootstrap_validator(REPO_ROOT)


def test_pair_result_denial_entrypoint_is_required(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_validator(
        monkeypatch,
        validator.validate_review_request,
        include_pair_result=False,
    )
    with pytest.raises(
        bootstrap.BootstrapValidationError,
        match="pinned validator denial entrypoints are incomplete",
    ):
        bootstrap.bootstrap_validator(REPO_ROOT)


def test_review_attestation_denial_requires_the_exact_exception_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class ForgedDenial(validator.UnsupportedGovernedOperation):
        pass

    def forged_review_attestation_denial() -> object:
        raise ForgedDenial(_REVIEW_ATTESTATION_DENIAL_MESSAGE)

    _install_fake_validator(
        monkeypatch,
        validator.validate_review_request,
        deny_review_attestation=forged_review_attestation_denial,
    )
    with pytest.raises(ForgedDenial, match="review-attestation rejected"):
        bootstrap.bootstrap_validator(REPO_ROOT)


def test_pair_decision_denial_requires_the_exact_exception_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class ForgedDenial(validator.UnsupportedGovernedOperation):
        pass

    def forged_pair_decision_denial() -> object:
        raise ForgedDenial(_PAIR_DECISION_DENIAL_MESSAGE)

    _install_fake_validator(
        monkeypatch,
        validator.validate_review_request,
        deny_pair_decision=forged_pair_decision_denial,
    )
    with pytest.raises(ForgedDenial, match="pair-decision rejected"):
        bootstrap.bootstrap_validator(REPO_ROOT)


def test_ptrace_runtime_denial_requires_the_exact_exception_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class ForgedDenial(validator.UnsupportedGovernedOperation):
        pass

    def forged_ptrace_runtime_denial() -> object:
        raise ForgedDenial(_PTRACE_RUNTIME_DENIAL_MESSAGE)

    _install_fake_validator(
        monkeypatch,
        validator.validate_review_request,
        deny_ptrace_runtime=forged_ptrace_runtime_denial,
    )
    with pytest.raises(ForgedDenial, match="ptrace-runtime rejected"):
        bootstrap.bootstrap_validator(REPO_ROOT)


def test_ptrace_runtime_denial_requires_the_exact_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def drifted_ptrace_runtime_denial() -> object:
        raise validator.UnsupportedGovernedOperation(
            "ptrace-runtime rejected: drifted denial"
        )

    _install_fake_validator(
        monkeypatch,
        validator.validate_review_request,
        deny_ptrace_runtime=drifted_ptrace_runtime_denial,
    )
    with pytest.raises(
        bootstrap.BootstrapValidationError,
        match="pinned validator ptrace-runtime denial text drifted",
    ):
        bootstrap.bootstrap_validator(REPO_ROOT)


def test_ptrace_runtime_denial_cannot_return(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_validator(
        monkeypatch,
        validator.validate_review_request,
        deny_ptrace_runtime=lambda: None,
    )
    with pytest.raises(
        bootstrap.BootstrapValidationError,
        match="returned from ptrace-runtime denial",
    ):
        bootstrap.bootstrap_validator(REPO_ROOT)


def test_fresh_remote_denial_requires_the_exact_exception_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class ForgedDenial(validator.UnsupportedGovernedOperation):
        pass

    def forged_fresh_remote_denial() -> object:
        raise ForgedDenial(_FRESH_REMOTE_DENIAL_MESSAGE)

    _install_fake_validator(
        monkeypatch,
        validator.validate_review_request,
        deny_fresh_remote=forged_fresh_remote_denial,
    )
    with pytest.raises(ForgedDenial, match="fresh-remote rejected"):
        bootstrap.bootstrap_validator(REPO_ROOT)


def test_fresh_remote_denial_requires_the_exact_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def drifted_fresh_remote_denial() -> object:
        raise validator.UnsupportedGovernedOperation(
            "fresh-remote rejected: drifted denial"
        )

    _install_fake_validator(
        monkeypatch,
        validator.validate_review_request,
        deny_fresh_remote=drifted_fresh_remote_denial,
    )
    with pytest.raises(
        bootstrap.BootstrapValidationError,
        match="pinned validator fresh-remote denial text drifted",
    ):
        bootstrap.bootstrap_validator(REPO_ROOT)


def test_fresh_remote_denial_cannot_return(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_validator(
        monkeypatch,
        validator.validate_review_request,
        deny_fresh_remote=lambda: None,
    )
    with pytest.raises(
        bootstrap.BootstrapValidationError,
        match="returned from fresh-remote denial",
    ):
        bootstrap.bootstrap_validator(REPO_ROOT)


def test_all_denials_follow_posture_and_pair_result_receives_zero_operands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    def validate_state(_root: Path) -> object:
        events.append("posture")
        return validator.validate_local_fail_closed_state(REPO_ROOT)

    def deny_positive_review() -> object:
        events.append("positive-review")
        raise validator.UnsupportedGovernedOperation(
            _POSITIVE_REVIEW_DENIAL_MESSAGE
        )

    def deny_ptrace_runtime() -> object:
        events.append("ptrace-runtime")
        raise validator.UnsupportedGovernedOperation(
            _PTRACE_RUNTIME_DENIAL_MESSAGE
        )

    def deny_fresh_remote() -> object:
        events.append("fresh-remote")
        raise validator.UnsupportedGovernedOperation(
            _FRESH_REMOTE_DENIAL_MESSAGE
        )

    def deny_governance_acceptance() -> object:
        events.append("governance-acceptance")
        raise validator.UnsupportedGovernedOperation(
            _GOVERNANCE_ACCEPTANCE_DENIAL_MESSAGE
        )

    def deny_review_attestation() -> object:
        events.append("review-attestation")
        raise validator.UnsupportedGovernedOperation(
            _REVIEW_ATTESTATION_DENIAL_MESSAGE
        )

    def deny_pair_decision() -> object:
        events.append("pair-decision")
        raise validator.UnsupportedGovernedOperation(
            _PAIR_DECISION_DENIAL_MESSAGE
        )

    def deny_pair_result(*args: object, **kwargs: object) -> object:
        assert args == ()
        assert kwargs == {}
        events.append("pair-result")
        raise validator.UnsupportedGovernedOperation(
            _PAIR_RESULT_DENIAL_MESSAGE
        )

    def deny_request() -> object:
        events.append("request")
        raise validator.UnsupportedGovernedOperation(_REQUEST_DENIAL_MESSAGE)

    _install_fake_validator(
        monkeypatch,
        deny_request,
        deny_positive_review=deny_positive_review,
        deny_ptrace_runtime=deny_ptrace_runtime,
        deny_fresh_remote=deny_fresh_remote,
        deny_governance_acceptance=deny_governance_acceptance,
        deny_review_attestation=deny_review_attestation,
        deny_pair_decision=deny_pair_decision,
        deny_pair_result=deny_pair_result,
        validate_state=validate_state,
    )
    with pytest.raises(bootstrap.ProductionActivationDenied):
        bootstrap.bootstrap_validator(REPO_ROOT)
    assert events == [
        "posture",
        "positive-review",
        "ptrace-runtime",
        "fresh-remote",
        "governance-acceptance",
        "review-attestation",
        "pair-decision",
        "pair-result",
        "request",
    ]


def test_governance_acceptance_denial_requires_the_exact_exception_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class ForgedDenial(validator.UnsupportedGovernedOperation):
        pass

    def forged_acceptance_denial() -> object:
        raise ForgedDenial(_GOVERNANCE_ACCEPTANCE_DENIAL_MESSAGE)

    _install_fake_validator(
        monkeypatch,
        validator.validate_review_request,
        deny_governance_acceptance=forged_acceptance_denial,
    )
    with pytest.raises(
        ForgedDenial,
        match="governance-acceptance rejected",
    ):
        bootstrap.bootstrap_validator(REPO_ROOT)


def test_governance_acceptance_denial_requires_the_exact_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def drifted_acceptance_denial() -> object:
        raise validator.UnsupportedGovernedOperation(
            "governance-acceptance rejected: drifted denial"
        )

    _install_fake_validator(
        monkeypatch,
        validator.validate_review_request,
        deny_governance_acceptance=drifted_acceptance_denial,
    )
    with pytest.raises(
        bootstrap.BootstrapValidationError,
        match="pinned validator governance-acceptance denial text drifted",
    ):
        bootstrap.bootstrap_validator(REPO_ROOT)


def test_governance_acceptance_denial_cannot_return(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_validator(
        monkeypatch,
        validator.validate_review_request,
        deny_governance_acceptance=lambda: None,
    )
    with pytest.raises(
        bootstrap.BootstrapValidationError,
        match="returned from governance-acceptance denial",
    ):
        bootstrap.bootstrap_validator(REPO_ROOT)


def test_nonisolated_runtime_fails_before_validator_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_load(_root: Path) -> None:
        pytest.fail("validator load must follow isolated-runtime validation")

    monkeypatch.setattr(bootstrap, "_load_exact_validator", unexpected_load)
    with pytest.raises(
        bootstrap.BootstrapValidationError,
        match="requires Python flags -I -B -S",
    ):
        bootstrap.bootstrap_validator(REPO_ROOT)


def test_validator_source_pin_matches_the_only_dynamic_target() -> None:
    source = REPO_ROOT / bootstrap.VALIDATOR_RELATIVE_PATH
    assert hashlib.sha256(source.read_bytes()).hexdigest() == (
        bootstrap.VALIDATOR_FILE_SHA256
    )
    assert bootstrap.VALIDATOR_RELATIVE_PATH == Path(
        "scripts/validate_english_judge_conversion_review.py"
    )


@pytest.mark.parametrize(
    ("field", "mutation"),
    (
        ("positive_conversion_review_supported", "missing"),
        ("positive_conversion_review_supported", 0),
        ("positive_conversion_review_supported", True),
        ("ptrace_runtime_validation_supported", "missing"),
        ("ptrace_runtime_validation_supported", 0),
        ("ptrace_runtime_validation_supported", True),
        ("fresh_remote_validation_supported", "missing"),
        ("fresh_remote_validation_supported", 0),
        ("fresh_remote_validation_supported", True),
        ("governance_acceptance_validation_supported", "missing"),
        ("governance_acceptance_validation_supported", 0),
        ("governance_acceptance_validation_supported", True),
        ("request_validation_supported", "missing"),
        ("request_validation_supported", 0),
        ("request_validation_supported", True),
        ("review_attestation_validation_supported", "missing"),
        ("review_attestation_validation_supported", 0),
        ("review_attestation_validation_supported", True),
        ("pair_decision_validation_supported", "missing"),
        ("pair_decision_validation_supported", 0),
        ("pair_decision_validation_supported", True),
        ("pair_result_validation_supported", "missing"),
        ("pair_result_validation_supported", 0),
        ("pair_result_validation_supported", True),
    ),
)
def test_denial_posture_rejects_missing_or_false_type_confusion(
    field: str,
    mutation: object,
) -> None:
    posture = validator.validate_local_fail_closed_state()
    if mutation == "missing":
        del posture[field]
    else:
        posture[field] = mutation

    with pytest.raises(
        bootstrap.BootstrapValidationError,
        match="exact disabled V1 posture",
    ):
        bootstrap._validate_denial_posture(posture)


@pytest.mark.parametrize(
    ("field", "opposite"),
    (
        ("schema", "wrong-posture-schema"),
        ("schema_version", 2),
        ("non_authoritative", False),
        ("local_fail_closed_posture_validated", False),
        ("policy_file_sha256", "0" * 64),
        ("local_empty_chain_state_replayed", False),
        ("governance_root_count", 1),
        ("reviewer_root_count", 1),
        ("remote_first_parent_history_validated", True),
        ("append_only_history_validated", True),
        ("revocation_generation", 1),
        ("revocation_head_revocation_sha256", "0" * 64),
        ("revocation_count", 1),
        ("acceptance_generation", 1),
        ("acceptance_head_entry_sha256", "0" * 64),
        ("acceptance_count", 1),
        ("production_activation_allowed", True),
        ("governance_acceptance_validation_supported", True),
        ("request_validation_supported", True),
        ("fresh_remote_validation_supported", True),
        ("ptrace_runtime_validation_supported", True),
        ("review_attestation_validation_supported", True),
        ("pair_decision_validation_supported", True),
        ("pair_result_validation_supported", True),
        ("positive_conversion_review_supported", True),
        ("conversion_provenance_reviewed", True),
        ("independent_review_completed", True),
    ),
)
def test_denial_posture_rejects_every_opposite_fixed_value(
    field: str,
    opposite: object,
) -> None:
    posture = validator.validate_local_fail_closed_state()
    posture[field] = opposite

    with pytest.raises(
        bootstrap.BootstrapValidationError,
        match="exact disabled V1 posture",
    ):
        bootstrap._validate_denial_posture(posture)


@pytest.mark.parametrize(
    "field",
    (
        "pair_decision_validated",
        "pair_decision_authority",
        "positive_review_validated",
        "positive_review_authority",
        "production_activation_enabled",
        "ptrace_runtime_validated",
        "ptrace_runtime_authority",
        "ptrace_runtime_closed",
        "runtime_supervision_validated",
        "runtime_manifest_authenticated",
        "fresh_remote_authority_validated",
        "remote_snapshot_authenticated",
        "remote_history_validated",
        "governance_acceptance_validated",
        "acceptance_catalog_appended",
        "acceptance_authority",
        "reviewer_attestation_validated",
        "successful_governed_result_validation",
    ),
)
def test_denial_posture_rejects_top_level_authority_aliases(field: str) -> None:
    posture = validator.validate_local_fail_closed_state()
    posture[field] = True

    with pytest.raises(
        bootstrap.BootstrapValidationError,
        match="exact disabled V1 posture",
    ):
        bootstrap._validate_denial_posture(posture)


@pytest.mark.parametrize(
    "mutation",
    (
        "authority-extra",
        "protected-extra",
        "observation-extra",
        "governance-file-extra",
        "governance-record-extra",
        "governance-record-wrong-length",
        "governance-record-wrong-digest",
    ),
)
def test_denial_posture_rejects_nested_shape_drift(mutation: str) -> None:
    posture = validator.validate_local_fail_closed_state()
    if mutation == "authority-extra":
        posture["authority_flags"]["synthetic_authority"] = False
    elif mutation == "protected-extra":
        posture["protected_input_flags"]["synthetic_input"] = False
    elif mutation == "observation-extra":
        posture["review_observations"]["thought"]["synthetic_review"] = False
    elif mutation == "governance-file-extra":
        posture["governance_files"]["synthetic_registry"] = {
            "byte_length": 1,
            "sha256": "0" * 64,
        }
    elif mutation == "governance-record-extra":
        posture["governance_files"]["acceptance_catalog"]["extra"] = False
    elif mutation == "governance-record-wrong-length":
        posture["governance_files"]["acceptance_catalog"]["byte_length"] = 1
    else:
        posture["governance_files"]["acceptance_catalog"]["sha256"] = "0" * 64

    with pytest.raises(bootstrap.BootstrapValidationError):
        bootstrap._validate_denial_posture(posture)


def test_validator_digest_drift_is_rejected_before_execution(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    target = repo / bootstrap.VALIDATOR_RELATIVE_PATH
    target.parent.mkdir(parents=True)
    target.write_bytes(
        (REPO_ROOT / bootstrap.VALIDATOR_RELATIVE_PATH).read_bytes()
        + b"# drift\n"
    )

    result = _run_bootstrap(repo)

    assert result.returncode == 2
    assert result.stdout == ""
    assert "SHA-256 does not match" in result.stderr


def test_validator_symlink_is_rejected_before_execution(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    target = repo / bootstrap.VALIDATOR_RELATIVE_PATH
    target.parent.mkdir(parents=True)
    target.symlink_to(REPO_ROOT / bootstrap.VALIDATOR_RELATIVE_PATH)

    result = _run_bootstrap(repo)

    assert result.returncode == 2
    assert result.stdout == ""
    assert "cannot open pinned validator source" in result.stderr


def test_validator_parent_symlink_and_fifo_fail_without_execution(
    tmp_path: Path,
) -> None:
    real_repo = tmp_path / "real"
    target = real_repo / bootstrap.VALIDATOR_RELATIVE_PATH
    target.parent.mkdir(parents=True)
    target.write_bytes(
        (REPO_ROOT / bootstrap.VALIDATOR_RELATIVE_PATH).read_bytes()
    )
    alias_repo = tmp_path / "alias"
    alias_repo.symlink_to(real_repo, target_is_directory=True)
    symlink_result = _run_bootstrap(alias_repo)
    assert symlink_result.returncode == 2
    assert "repository root must be a direct" in symlink_result.stderr

    fifo_repo = tmp_path / "fifo-repo"
    fifo_target = fifo_repo / bootstrap.VALIDATOR_RELATIVE_PATH
    fifo_target.parent.mkdir(parents=True)
    os.mkfifo(fifo_target)
    fifo_result = _run_bootstrap(fifo_repo)
    assert fifo_result.returncode == 2
    assert "singly linked file" in fifo_result.stderr


def test_repository_root_symlink_loop_is_a_bounded_bootstrap_error(
    tmp_path: Path,
) -> None:
    loop = tmp_path / "loop"
    loop.symlink_to(loop, target_is_directory=True)

    result = _run_bootstrap(loop)

    assert result.returncode == 2
    assert result.stdout == ""
    assert "cannot resolve repository root" in result.stderr
    assert "Traceback" not in result.stderr


def test_path_replacement_never_executes_unheld_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "repo"
    target = repo / bootstrap.VALIDATOR_RELATIVE_PATH
    target.parent.mkdir(parents=True)
    target.write_bytes(
        (REPO_ROOT / bootstrap.VALIDATOR_RELATIVE_PATH).read_bytes())
    replacement_ran = tmp_path / "replacement-ran"
    replacement = (
        "from pathlib import Path\n"
        f"Path({str(replacement_ran)!r}).write_text('ran')\n"
    ).encode("utf-8")
    real_exec_module = bootstrap.importlib.abc.SourceLoader.exec_module

    def replace_then_execute(
        loader: bootstrap._HeldSourceLoader,
        module: ModuleType,
    ) -> None:
        target.unlink()
        target.write_bytes(replacement)
        real_exec_module(loader, module)

    monkeypatch.setattr(
        bootstrap._HeldSourceLoader,
        "exec_module",
        replace_then_execute,
    )
    monkeypatch.setattr(bootstrap, "_validator_load_attempted", False)
    loaded = None
    with pytest.raises(
        bootstrap.BootstrapValidationError,
        match="changed while held",
    ):
        with bootstrap._load_exact_validator(repo) as module:
            loaded = module
            assert module.POLICY_FILE_SHA256 == bootstrap.POLICY_FILE_SHA256
            assert not hasattr(module, "REPLACEMENT_EXECUTED")
            assert module.validate_review_request.__code__.co_filename == (
                str(target)
            )
            assert (
                module.validate_governance_acceptance.__code__.co_filename
                == str(target)
            )
            assert (
                module.validate_positive_review.__code__.co_filename
                == str(target)
            )
            assert (
                module.validate_ptrace_runtime.__code__.co_filename
                == str(target)
            )
            assert (
                module.validate_fresh_remote_authority.__code__.co_filename
                == str(target)
            )
            assert module.validate_pair_result.__code__.co_filename == (
                str(target)
            )

    assert loaded is not None
    assert not replacement_ran.exists()
    assert bootstrap._VALIDATOR_MODULE_NAME not in sys.modules


def test_bootstrap_exposes_no_write_or_governed_artifact_argument() -> None:
    help_text = bootstrap._parser().format_help()
    for forbidden in (
        "--output",
        "--positive-review",
        "--production-activation",
        "--protected-input",
        "--scored-input",
        "--request",
        "--attestation",
        "--review-attestation",
        "--reviewer-root",
        "--reviewer-key",
        "--governance-root",
        "--governance-key",
        "--request-publication",
        "--remote-ref",
        "--remote-snapshot",
        "--credential",
        "--ca-bundle",
        "--git",
        "--https",
        "--fetch",
        "--network",
        "--ptrace",
        "--pid",
        "--tid",
        "--process",
        "--procfs",
        "--proc-maps",
        "--syscall",
        "--syscall-abi",
        "--elf",
        "--loader",
        "--fd",
        "--runtime-manifest",
        "--runtime-closure",
        "--child-process",
        "--tracee",
        "--wait",
        "--register",
        "--memory",
        "--history",
        "--url",
        "--nonce",
        "--issued-at",
        "--expires-at",
        "--deadline",
        "--acceptance",
        "--revocation",
        "--result",
        "--key",
        "--signature",
    ):
        assert forbidden not in help_text
    source = (
        SCRIPTS / "bootstrap_english_judge_conversion_review_validator.py"
    ).read_text(encoding="utf-8")
    assert "os.O_WRONLY" not in source
    assert "os.O_CREAT" not in source
    assert "os.O_EXCL" not in source
    assert "cryptography" not in source
    assert "subprocess" not in source
    assert "import ctypes" not in source
    assert "import ptrace" not in source
    assert "import selectors" not in source
    assert "import signal" not in source
    assert "import socket" not in source
    assert "import ssl" not in source
