#!/usr/bin/env python3
"""Exact, denial-only bootstrap for D-20260829-04 conversion review.

The current policy has empty governance and reviewer roots and forbids positive
conversion review. Under Python ``-I -B -S``, this bootstrap loads exactly one
pinned validator source file, asks it to replay that disabled posture, exercises
the positive-review, ptrace-runtime, fresh-remote, governance-acceptance,
reviewer-attestation, pair-decision, and pair-result denials, and then
terminates through the request-denial path. It has no publication, key,
signature, protected-input, scored-input, or network interface and no governed
runtime-validation, positive-review success, or production-activation success
path.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.abc
import importlib.util
import os
from pathlib import Path
import stat
import sys
from types import ModuleType
from typing import Any, Iterator, Mapping, NoReturn, Sequence


REPO_ROOT = Path(__file__).resolve().parent.parent
POLICY_RELATIVE_PATH = Path(
    "docs/reference/english_judge_conversion_review_policy.v1.json"
)
POLICY_FILE_SHA256 = (
    "ad9e88e9ce11a97762b60992c91ba94bf49fa08dcdbc58334d0307f36fabfae9"
)
VALIDATOR_RELATIVE_PATH = Path(
    "scripts/validate_english_judge_conversion_review.py"
)
VALIDATOR_FILE_SHA256 = (
    "d11e3f915ae84fe85cd28ba9fc8722d2a10ccabb8d4843f10ba9162bb0bfc98a"
)
_VALIDATOR_MODULE_NAME = "_pinned_english_judge_conversion_review_validator"
_MAX_VALIDATOR_BYTES = 1024 * 1024
_validator_load_attempted = False


class BootstrapValidationError(ValueError):
    """The exact isolated bootstrap boundary did not validate."""


class ProductionActivationDenied(RuntimeError):
    """V1 intentionally denied a governed conversion-review request."""


def _identity(value: os.stat_result) -> tuple[int, ...]:
    return (
        int(value.st_dev),
        int(value.st_ino),
        int(value.st_mode),
        int(value.st_nlink),
        int(value.st_size),
        int(value.st_mtime_ns),
        int(value.st_ctime_ns),
    )


def _close_descriptor_quietly(descriptor: int) -> None:
    """Best-effort cleanup that preserves the bootstrap failure in flight."""
    if descriptor < 0:
        return
    try:
        os.close(descriptor)
    except OSError:
        pass


def _open_direct_parent(path: Path) -> tuple[int, str]:
    raw = str(path)
    if not raw.startswith("/") or raw.startswith("//") \
            or raw == "/" or raw.endswith("/") \
            or os.path.normpath(raw) != raw:
        raise BootstrapValidationError(
            "pinned validator path must be direct, normalized, and absolute"
        )
    components = raw.split("/")[1:]
    if not components or any(
            component in {"", ".", ".."} for component in components):
        raise BootstrapValidationError(
            "pinned validator path contains an alias or traversal"
        )
    if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
        raise BootstrapValidationError(
            "pinned validator source requires O_DIRECTORY and O_NOFOLLOW"
        )
    flags = (
        os.O_RDONLY
        | os.O_DIRECTORY
        | os.O_NOFOLLOW
        | getattr(os, "O_CLOEXEC", 0)
    )
    descriptors: list[int] = []
    try:
        descriptors.append(os.open("/", flags))
        for component in components[:-1]:
            descriptors.append(
                os.open(
                    component,
                    flags,
                    dir_fd=descriptors[-1],
                )
            )
    except OSError as exc:
        for descriptor in reversed(descriptors):
            _close_descriptor_quietly(descriptor)
        raise BootstrapValidationError(
            f"pinned validator parent path is not direct: {exc}"
        ) from exc

    parent_descriptor = descriptors.pop()
    close_error: OSError | None = None
    for descriptor in reversed(descriptors):
        try:
            os.close(descriptor)
        except OSError as exc:
            if close_error is None:
                close_error = exc
    if close_error is not None:
        _close_descriptor_quietly(parent_descriptor)
        raise BootstrapValidationError(
            f"pinned validator parent traversal could not be closed: "
            f"{close_error}"
        ) from close_error
    return parent_descriptor, components[-1]


def _direct_source_status(path: Path) -> os.stat_result:
    parent_descriptor, leaf = _open_direct_parent(path)
    try:
        result = os.stat(
            leaf,
            dir_fd=parent_descriptor,
            follow_symlinks=False,
        )
    except OSError as exc:
        _close_descriptor_quietly(parent_descriptor)
        raise BootstrapValidationError(
            f"pinned validator path cannot be restated directly: {exc}"
        ) from exc
    try:
        os.close(parent_descriptor)
    except OSError as exc:
        raise BootstrapValidationError(
            f"pinned validator parent descriptor could not be closed: {exc}"
        ) from exc
    return result


def _direct_repository_root(value: str | os.PathLike[str]) -> Path:
    try:
        root = Path(os.path.abspath(os.fspath(value)))
        resolved = root.resolve(strict=True)
        root_is_directory = root.is_dir()
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise BootstrapValidationError(
            f"cannot resolve repository root: {exc}"
        ) from exc
    if resolved != root or not root_is_directory:
        raise BootstrapValidationError(
            "repository root must be a direct existing directory"
        )
    return root


@contextmanager
def _hold_exact_validator(root: Path) -> Iterator[tuple[Path, bytes]]:
    path = root / VALIDATOR_RELATIVE_PATH
    parent_descriptor, leaf = _open_direct_parent(path)
    try:
        descriptor = os.open(
            leaf,
            os.O_RDONLY
            | os.O_NONBLOCK
            | os.O_CLOEXEC
            | os.O_NOFOLLOW,
            dir_fd=parent_descriptor,
        )
    except OSError as exc:
        _close_descriptor_quietly(parent_descriptor)
        raise BootstrapValidationError(
            f"cannot open pinned validator source: {exc}"
        ) from exc
    try:
        opened = os.fstat(descriptor)
        identity = _identity(opened)
        if not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1 \
                or _identity(os.stat(
                    leaf,
                    dir_fd=parent_descriptor,
                    follow_symlinks=False,
                )) != identity:
            raise BootstrapValidationError(
                "pinned validator source must be a direct singly linked file"
            )
        if not 0 < opened.st_size <= _MAX_VALIDATOR_BYTES:
            raise BootstrapValidationError(
                "pinned validator source has an invalid byte length"
            )
        chunks: list[bytes] = []
        offset = 0
        while offset < opened.st_size:
            chunk = os.pread(
                descriptor,
                min(1024 * 1024, opened.st_size - offset),
                offset,
            )
            if not chunk:
                raise BootstrapValidationError(
                    "pinned validator source ended before its held byte length"
                )
            chunks.append(chunk)
            offset += len(chunk)
        source = b"".join(chunks)
        if hashlib.sha256(source).hexdigest() != VALIDATOR_FILE_SHA256:
            raise BootstrapValidationError(
                "pinned validator source SHA-256 does not match the bootstrap"
            )
        if _identity(os.fstat(descriptor)) != identity \
                or _identity(_direct_source_status(path)) != identity:
            raise BootstrapValidationError(
                "pinned validator source changed while being authenticated"
            )
        try:
            yield path, source
        finally:
            if _identity(os.fstat(descriptor)) != identity \
                    or _identity(_direct_source_status(path)) != identity:
                raise BootstrapValidationError(
                    "pinned validator source changed while held"
                )
    finally:
        _close_descriptor_quietly(descriptor)
        _close_descriptor_quietly(parent_descriptor)


class _HeldSourceLoader(importlib.abc.SourceLoader):
    """Load one reviewably named module only from authenticated held bytes."""

    def __init__(self, name: str, filename: Path, source: bytes) -> None:
        self._name = name
        self._filename = str(filename)
        self._source = source
        self.read_count = 0

    def get_filename(self, fullname: str) -> str:
        if fullname != self._name:
            raise ImportError("held source loader received an unknown module")
        return self._filename

    def get_data(self, path: str) -> bytes:
        if path != self._filename or self.read_count != 0:
            raise OSError("held source loader refused an additional byte read")
        self.read_count += 1
        return self._source


def _require_isolated_runtime() -> None:
    if not sys.flags.isolated or not sys.flags.dont_write_bytecode \
            or not sys.flags.no_site:
        raise BootstrapValidationError(
            "conversion-review bootstrap requires Python flags -I -B -S"
        )


@contextmanager
def _load_exact_validator(root: Path) -> Iterator[ModuleType]:
    global _validator_load_attempted
    if _validator_load_attempted:
        raise BootstrapValidationError(
            "conversion-review validator dynamic load was already attempted"
        )
    _validator_load_attempted = True

    original_path = tuple(sys.path)
    if _VALIDATOR_MODULE_NAME in sys.modules:
        raise BootstrapValidationError(
            "pinned validator module name was already occupied"
        )
    with _hold_exact_validator(root) as (source_path, source):
        loader = _HeldSourceLoader(
            _VALIDATOR_MODULE_NAME,
            source_path,
            source,
        )
        spec = importlib.util.spec_from_file_location(
            _VALIDATOR_MODULE_NAME,
            source_path,
            loader=loader,
        )
        if spec is None or spec.loader is not loader:
            raise BootstrapValidationError(
                "cannot create the exact validator module specification"
            )
        module = importlib.util.module_from_spec(spec)
        sys.modules[_VALIDATOR_MODULE_NAME] = module
        try:
            loader.exec_module(module)
            if loader.read_count != 1:
                raise BootstrapValidationError(
                    "pinned validator did not consume exactly one held source"
                )
            if getattr(module, "__file__", None) != str(source_path):
                raise BootstrapValidationError(
                    "dynamic load lost the reviewable validator filename"
                )
            if getattr(module, "POLICY_RELATIVE_PATH", None) != (
                    POLICY_RELATIVE_PATH) \
                    or getattr(module, "POLICY_FILE_SHA256", None) != (
                        POLICY_FILE_SHA256):
                raise BootstrapValidationError(
                    "pinned validator policy binding differs from the bootstrap"
                )
            yield module
        finally:
            module_entry = sys.modules.pop(_VALIDATOR_MODULE_NAME, None)
            if module_entry is not module:
                raise BootstrapValidationError(
                    "pinned validator module registration changed during use"
                )
            if tuple(sys.path) != original_path:
                raise BootstrapValidationError(
                    "pinned validator changed the isolated import path"
                )


def _validate_denial_posture(value: Any) -> Mapping[str, Any]:
    if type(value) is not dict:
        raise BootstrapValidationError(
            "pinned validator denial posture must be an object"
        )
    exact = {
        "schema": "english-judge-conversion-review-local-posture-v1",
        "schema_version": 1,
        "non_authoritative": True,
        "local_fail_closed_posture_validated": True,
        "policy_file_sha256": POLICY_FILE_SHA256,
        "local_empty_chain_state_replayed": True,
        "governance_root_count": 0,
        "reviewer_root_count": 0,
        "remote_first_parent_history_validated": False,
        "append_only_history_validated": False,
        "revocation_generation": 0,
        "revocation_head_revocation_sha256": None,
        "revocation_count": 0,
        "acceptance_generation": 0,
        "acceptance_head_entry_sha256": None,
        "acceptance_count": 0,
        "production_activation_allowed": False,
        "governance_acceptance_validation_supported": False,
        "request_validation_supported": False,
        "fresh_remote_validation_supported": False,
        "ptrace_runtime_validation_supported": False,
        "review_attestation_validation_supported": False,
        "pair_decision_validation_supported": False,
        "pair_result_validation_supported": False,
        "positive_conversion_review_supported": False,
        "conversion_provenance_reviewed": False,
        "independent_review_completed": False,
    }
    nested_fields = {
        "governance_files",
        "review_observations",
        "protected_input_flags",
        "authority_flags",
    }
    if set(value) != set(exact) | nested_fields or any(
        field not in value
        or type(value[field]) is not type(expected)
        or value[field] != expected
        for field, expected in exact.items()
    ):
        raise BootstrapValidationError(
            "pinned validator did not return the exact disabled V1 posture"
        )

    governance_files = value["governance_files"]
    expected_governance_files = {
        "acceptance_catalog": {
            "byte_length": 159,
            "sha256": (
                "2fea1987d0c872edc405b7f3bb306608b1d1529b8850a61f9ab4ed572a1a573c"
            ),
        },
        "governance_root_registry": {
            "byte_length": 111,
            "sha256": (
                "3e8d1a085b2b3795926bf011487ddc4b8494ac3293a0265acc71640070e0bc0a"
            ),
        },
        "reviewer_root_registry": {
            "byte_length": 109,
            "sha256": (
                "87c78fd817759cd50976e2735a49c52422583c892d53767f0f9ccc420c856280"
            ),
        },
        "revocation_registry": {
            "byte_length": 165,
            "sha256": (
                "15f8f66bc0198d5377f89fa5a7639209dbc29b05774c853a6e0f4872d2d64e7c"
            ),
        },
    }
    if type(governance_files) is not dict \
            or set(governance_files) != set(expected_governance_files):
        raise BootstrapValidationError(
            "pinned validator governance files are not the exact V1 set"
        )
    for name, expected_record in expected_governance_files.items():
        record = governance_files[name]
        if type(record) is not dict or set(record) != {"byte_length", "sha256"} \
                or any(
                    type(record[field]) is not type(expected)
                    or record[field] != expected
                    for field, expected in expected_record.items()
                ):
            raise BootstrapValidationError(
                "pinned validator governance file record is not exact"
            )

    false_flag_fields = {
        "protected_input_flags": {
            "emitted_failure_identifier_consumed",
            "failed_row_body_consumed",
            "protected_fixture_consumed",
            "scored_failure_rows_consumed",
        },
        "authority_flags": {
            "benchmark_authority",
            "calibration_authority",
            "calibration_digest_eligible",
            "capability_authority",
            "certificate_authority",
            "deployment_authority",
            "historical_execution_authority",
            "judge_authority",
            "lineage_authority",
            "mapping_authority",
            "model_authority",
            "promotion_authority",
            "service_authority",
            "training_run_authority",
        },
    }
    for field, expected_fields in false_flag_fields.items():
        flags = value[field]
        if type(flags) is not dict or set(flags) != expected_fields \
                or any(member is not False for member in flags.values()):
            raise BootstrapValidationError(
                f"pinned validator {field} are not exact false claims"
            )
    observations = value.get("review_observations")
    if type(observations) is not dict \
            or set(observations) != {"semantic_adversarial", "thought"}:
        raise BootstrapValidationError(
            "pinned validator review observations are not the exact role pair"
        )
    for observation in observations.values():
        if type(observation) is not dict or set(observation) != {
            "conversion_provenance_reviewed",
            "independent_review_completed",
        } \
                or any(member is not False for member in observation.values()):
            raise BootstrapValidationError(
                "pinned validator review observations are not all false"
            )
    return value


def bootstrap_validator(
    repo_root: str | os.PathLike[str] = REPO_ROOT,
) -> NoReturn:
    """Exercise positive-review and governed-object denials, then request."""
    _require_isolated_runtime()
    root = _direct_repository_root(repo_root)
    with _load_exact_validator(root) as module:
        validate_state = getattr(
            module, "validate_local_fail_closed_state", None)
        deny_review_attestation = getattr(
            module, "validate_review_attestation", None)
        deny_pair_decision = getattr(module, "validate_pair_decision", None)
        deny_pair_result = getattr(module, "validate_pair_result", None)
        deny_positive_review = getattr(
            module, "validate_positive_review", None)
        deny_ptrace_runtime = getattr(
            module, "validate_ptrace_runtime", None)
        deny_fresh_remote = getattr(
            module, "validate_fresh_remote_authority", None)
        deny_governance_acceptance = getattr(
            module, "validate_governance_acceptance", None)
        deny_request = getattr(module, "validate_review_request", None)
        unsupported = getattr(module, "UnsupportedGovernedOperation", None)
        if not callable(validate_state) \
                or not callable(deny_review_attestation) \
                or not callable(deny_pair_decision) \
                or not callable(deny_pair_result) \
                or not callable(deny_positive_review) \
                or not callable(deny_ptrace_runtime) \
                or not callable(deny_fresh_remote) \
                or not callable(deny_governance_acceptance) \
                or not callable(deny_request) \
                or not isinstance(unsupported, type):
            raise BootstrapValidationError(
                "pinned validator denial entrypoints are incomplete"
            )
        _validate_denial_posture(validate_state(root))
        try:
            deny_positive_review()
        except Exception as exc:
            if type(exc) is not unsupported:
                raise
            if str(exc) != (
                "positive-review rejected: V1 production activation and "
                "positive conversion review are forbidden"
            ):
                raise BootstrapValidationError(
                    "pinned validator positive-review denial text drifted"
                ) from exc
        else:
            raise BootstrapValidationError(
                "pinned validator returned from positive-review denial"
            )
        try:
            deny_ptrace_runtime()
        except Exception as exc:
            if type(exc) is not unsupported:
                raise
            if str(exc) != (
                "ptrace-runtime rejected: the governed ptrace runtime "
                "validator is not implemented"
            ):
                raise BootstrapValidationError(
                    "pinned validator ptrace-runtime denial text drifted"
                ) from exc
        else:
            raise BootstrapValidationError(
                "pinned validator returned from ptrace-runtime denial"
            )
        try:
            deny_fresh_remote()
        except Exception as exc:
            if type(exc) is not unsupported:
                raise
            if str(exc) != (
                "fresh-remote rejected: fresh remote authority and its "
                "ptrace-supervised Git/HTTPS closure are not implemented"
            ):
                raise BootstrapValidationError(
                    "pinned validator fresh-remote denial text drifted"
                ) from exc
        else:
            raise BootstrapValidationError(
                "pinned validator returned from fresh-remote denial"
            )
        try:
            deny_governance_acceptance()
        except Exception as exc:
            if type(exc) is not unsupported:
                raise
            if str(exc) != (
                "governance-acceptance rejected: V1 has no eligible "
                "governance root, the acceptance catalog must remain empty, "
                "and governed acceptance validation is not implemented"
            ):
                raise BootstrapValidationError(
                    "pinned validator governance-acceptance denial text "
                    "drifted"
                ) from exc
        else:
            raise BootstrapValidationError(
                "pinned validator returned from governance-acceptance denial"
            )
        try:
            deny_review_attestation()
        except Exception as exc:
            if type(exc) is not unsupported:
                raise
            if str(exc) != (
                "review-attestation rejected: V1 has no eligible reviewer "
                "root and governed reviewer-attestation validation is not "
                "implemented"
            ):
                raise BootstrapValidationError(
                    "pinned validator reviewer-attestation denial text "
                    "drifted"
                ) from exc
        else:
            raise BootstrapValidationError(
                "pinned validator returned from reviewer-attestation denial"
            )
        try:
            deny_pair_decision()
        except Exception as exc:
            if type(exc) is not unsupported:
                raise
            if str(exc) != (
                "pair-decision rejected: V1 forbids positive review and "
                "governed pair-decision validation is not implemented"
            ):
                raise BootstrapValidationError(
                    "pinned validator pair-decision denial text drifted"
                ) from exc
        else:
            raise BootstrapValidationError(
                "pinned validator returned from pair-decision denial"
            )
        try:
            deny_pair_result()
        except Exception as exc:
            if type(exc) is not unsupported:
                raise
            if str(exc) != (
                "result rejected: sealed pair-result validation and its "
                "authority joins are not implemented"
            ):
                raise BootstrapValidationError(
                    "pinned validator pair-result denial text drifted"
                ) from exc
        else:
            raise BootstrapValidationError(
                "pinned validator returned from pair-result denial"
            )
        try:
            deny_request()
        except Exception as exc:
            if type(exc) is not unsupported:
                raise
            if str(exc) != (
                "request rejected: V1 has no eligible governance or reviewer "
                "root and cannot validate a signed request"
            ):
                raise BootstrapValidationError(
                    "pinned validator request denial text drifted"
                ) from exc
            raise ProductionActivationDenied(str(exc)) from exc
        raise BootstrapValidationError(
            "pinned validator returned from its mandatory request-denial path"
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Load the exact conversion-review validator under -I -B -S, "
            "replay empty V1 governance, and deny request activation."
        )
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="direct repository root containing the exact pinned validator",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    arguments = parser.parse_args(argv)
    try:
        bootstrap_validator(arguments.repo_root)
    except Exception as exc:
        parser.exit(2, f"conversion-review bootstrap denied: {exc}\n")
    raise AssertionError("disabled V1 bootstrap returned unexpectedly")


if __name__ == "__main__":
    raise SystemExit(main())
