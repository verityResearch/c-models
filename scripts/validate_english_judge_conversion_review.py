#!/usr/bin/env python3
"""Validate D-20260829-04's local, production-denied V1 posture.

This core deliberately implements only the protected-free plumbing that can be
authoritative under the initial empty-root policy: strict canonical JSON,
policy-driven schema and digest checks, held direct-file reads, and validation
of the empty governance state.  Request signatures, fresh-remote validation,
ptrace runtime closure, reviewer-attestation validation, sealed-result
validation, publication, acceptance, and positive review are hard failures
until a later implementation supplies every governed boundary.

No successful result from this module grants conversion review or downstream
authority.
"""

from __future__ import annotations

import argparse
import base64
import binascii
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
from types import TracebackType
from typing import Any, Mapping, NoReturn, Sequence


REPO_ROOT = Path(__file__).resolve().parent.parent
POLICY_RELATIVE_PATH = Path(
    "docs/reference/english_judge_conversion_review_policy.v1.json"
)
POLICY_FILE_SHA256 = (
    "ad9e88e9ce11a97762b60992c91ba94bf49fa08dcdbc58334d0307f36fabfae9"
)
POSTURE_SCHEMA = "english-judge-conversion-review-local-posture-v1"
_MAX_HELD_FILE_BYTES = 4 * 1024 * 1024
_READ_CHUNK_BYTES = 1024 * 1024
_PAIR_PROJECTION_MAX_BYTES = 4 * 1024 * 1024
_CANONICAL_PATHS = {
    "acceptance_catalog": (
        "docs/reference/english_judge_conversion_review_acceptances.v1.json"
    ),
    "governance_root_registry": (
        "docs/reference/english_judge_conversion_review_governance_roots.v1.json"
    ),
    "policy": POLICY_RELATIVE_PATH.as_posix(),
    "reviewer_root_registry": (
        "docs/reference/english_judge_conversion_review_trust_roots.v1.json"
    ),
    "revocation_registry": (
        "docs/reference/english_judge_conversion_review_revocations.v1.json"
    ),
}
_FINDINGS_LOGICAL_NAME_ITEMS = (
    ("semantic_adversarial", "semantic_adversarial_review_findings"),
    ("thought", "thought_review_findings"),
)
_UNSUPPORTED_OPERATIONS = {
    "fresh-remote": (
        "fresh remote authority and its ptrace-supervised Git/HTTPS closure "
        "are not implemented"
    ),
    "governance-acceptance": (
        "V1 has no eligible governance root, the acceptance catalog must "
        "remain empty, and governed acceptance validation is not implemented"
    ),
    "pair-decision": (
        "V1 forbids positive review and governed pair-decision validation is "
        "not implemented"
    ),
    "positive-review": (
        "V1 production activation and positive conversion review are forbidden"
    ),
    "ptrace-runtime": "the governed ptrace runtime validator is not implemented",
    "review-attestation": (
        "V1 has no eligible reviewer root and governed reviewer-attestation "
        "validation is not implemented"
    ),
    "request": (
        "V1 has no eligible governance or reviewer root and cannot validate "
        "a signed request"
    ),
    "result": (
        "sealed pair-result validation and its authority joins are not "
        "implemented"
    ),
}


class ConversionReviewValidationError(ValueError):
    """A fail-closed conversion-review validation error."""


class UnsupportedGovernedOperation(ConversionReviewValidationError):
    """A governed operation that this production-denied core cannot perform."""


def _reject_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ConversionReviewValidationError(
                f"JSON repeats object key: {key}"
            )
        result[key] = value
    return result


def _reject_number(value: str) -> NoReturn:
    raise ConversionReviewValidationError(
        f"governed JSON contains a non-integer number: {value}"
    )


def _parse_integer(value: str) -> int:
    if value == "-0":
        raise ConversionReviewValidationError(
            "governed JSON contains forbidden negative zero"
        )
    return int(value)


def strict_json_loads(data: bytes, *, label: str) -> Any:
    """Decode governed UTF-8 JSON with duplicate and number rejection."""
    if data.startswith(b"\xef\xbb\xbf"):
        raise ConversionReviewValidationError(f"{label} must not contain a BOM")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ConversionReviewValidationError(
            f"{label} must be valid UTF-8"
        ) from exc
    try:
        return json.loads(
            text,
            object_pairs_hook=_reject_pairs,
            parse_constant=_reject_number,
            parse_float=_reject_number,
            parse_int=_parse_integer,
        )
    except ConversionReviewValidationError:
        raise
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise ConversionReviewValidationError(
            f"{label} must be strict JSON"
        ) from exc


def _require_json_domain(value: Any, *, label: str = "JSON value") -> None:
    if value is None or type(value) in {bool, int}:
        return
    if type(value) is str:
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ConversionReviewValidationError(
                f"{label} is not valid UTF-8 text"
            ) from exc
        return
    if type(value) is list:
        for index, member in enumerate(value):
            _require_json_domain(member, label=f"{label}[{index}]")
        return
    if type(value) is dict:
        for key, member in value.items():
            if type(key) is not str:
                raise ConversionReviewValidationError(
                    f"{label} contains a non-string object key"
                )
            _require_json_domain(key, label=f"{label} object key")
            _require_json_domain(member, label=f"{label}.{key}")
        return
    raise ConversionReviewValidationError(
        f"{label} contains a non-governed JSON type: {type(value).__name__}"
    )


def canonical_json_bytes(value: Any, *, pretty: bool = False) -> bytes:
    """Encode the policy's compact or canonical-pretty JSON form."""
    _require_json_domain(value)
    try:
        if pretty:
            encoded = json.dumps(
                value,
                allow_nan=False,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            ) + "\n"
        else:
            encoded = json.dumps(
                value,
                allow_nan=False,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            )
        return encoded.encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError, RecursionError) as exc:
        raise ConversionReviewValidationError(
            "value cannot be encoded as canonical governed JSON"
        ) from exc


def parse_canonical_json(
    data: bytes,
    *,
    label: str,
    pretty: bool,
) -> Any:
    """Parse governed JSON and require exact canonical byte equality."""
    value = strict_json_loads(data, label=label)
    if canonical_json_bytes(value, pretty=pretty) != data:
        form = "canonical-pretty" if pretty else "canonical-compact"
        raise ConversionReviewValidationError(
            f"{label} is not exact {form} JSON"
        )
    return value


def canonical_object_sha256(value: Any) -> str:
    """Hash one compact canonical JSON object."""
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def self_hashed_object_sha256(value: Mapping[str, Any], field: str) -> str:
    """Hash an object after removing only its declared self-digest field."""
    if field not in value:
        raise ConversionReviewValidationError(
            f"self-hashed object is missing digest field: {field}"
        )
    unsigned = dict(value)
    del unsigned[field]
    return canonical_object_sha256(unsigned)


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
    """Best-effort cleanup that never hides the validation failure in flight."""
    if descriptor < 0:
        return
    try:
        os.close(descriptor)
    except OSError:
        pass


def _open_direct_parent(
    path: str | os.PathLike[str],
    *,
    label: str,
) -> tuple[Path, int, str]:
    """Open an absolute file's parent without following any path symlink."""
    try:
        raw = os.fspath(path)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise ConversionReviewValidationError(
            f"{label} path cannot be represented: {exc}"
        ) from exc
    if type(raw) is not str or not raw or "\x00" in raw:
        raise ConversionReviewValidationError(f"{label} path is invalid")
    if not raw.startswith("/") or raw.startswith("//") \
            or raw == "/" or raw.endswith("/") \
            or os.path.normpath(raw) != raw:
        raise ConversionReviewValidationError(
            f"{label} path must be direct, normalized, and absolute"
        )
    components = raw.split("/")[1:]
    if not components or any(
            component in {"", ".", ".."} for component in components):
        raise ConversionReviewValidationError(
            f"{label} path must not contain aliases or traversal"
        )
    if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
        raise ConversionReviewValidationError(
            f"{label} requires O_DIRECTORY and O_NOFOLLOW"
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
        raise ConversionReviewValidationError(
            f"{label} parent path is not direct: {exc}"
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
        raise ConversionReviewValidationError(
            f"{label} parent traversal could not be closed: {close_error}"
        ) from close_error
    return Path(raw), parent_descriptor, components[-1]


def _direct_path_status(path: Path, *, label: str) -> os.stat_result:
    absolute, parent_descriptor, leaf = _open_direct_parent(path, label=label)
    try:
        if absolute != path:
            raise ConversionReviewValidationError(
                f"{label} path identity is not exact"
            )
        result = os.stat(
            leaf,
            dir_fd=parent_descriptor,
            follow_symlinks=False,
        )
    except ConversionReviewValidationError:
        _close_descriptor_quietly(parent_descriptor)
        raise
    except OSError as exc:
        _close_descriptor_quietly(parent_descriptor)
        raise ConversionReviewValidationError(
            f"{label} path cannot be restated directly: {exc}"
        ) from exc
    try:
        os.close(parent_descriptor)
    except OSError as exc:
        raise ConversionReviewValidationError(
            f"{label} parent descriptor could not be closed: {exc}"
        ) from exc
    return result


def _read_exact_descriptor_bytes(
    descriptor: int,
    byte_length: int,
    *,
    label: str,
) -> bytes:
    """Read one bounded descriptor image and require EOF at its exact length."""
    chunks: list[bytes] = []
    offset = 0
    while offset < byte_length:
        chunk = os.pread(
            descriptor,
            min(_READ_CHUNK_BYTES, byte_length - offset),
            offset,
        )
        if not chunk:
            raise ConversionReviewValidationError(
                f"{label} ended before its held byte length"
            )
        chunks.append(chunk)
        offset += len(chunk)
    if os.pread(descriptor, 1, byte_length):
        raise ConversionReviewValidationError(
            f"{label} extends beyond its held byte length"
        )
    return b"".join(chunks)


@dataclass
class HeldCanonicalJson:
    """One direct singly linked canonical JSON file held by descriptor."""

    path: Path
    label: str
    descriptor: int
    identity: tuple[int, ...]
    data: bytes
    sha256: str
    value: Any

    @classmethod
    def open(
        cls,
        path: str | os.PathLike[str],
        *,
        label: str,
        pretty: bool = True,
        expected_sha256: str | None = None,
        max_bytes: int = _MAX_HELD_FILE_BYTES,
    ) -> "HeldCanonicalJson":
        absolute, parent_descriptor, leaf = _open_direct_parent(
            path,
            label=label,
        )
        flags = (
            os.O_RDONLY
            | os.O_NONBLOCK
            | os.O_NOFOLLOW
            | getattr(os, "O_CLOEXEC", 0)
        )
        try:
            descriptor = os.open(
                leaf,
                flags,
                dir_fd=parent_descriptor,
            )
        except OSError as exc:
            _close_descriptor_quietly(parent_descriptor)
            raise ConversionReviewValidationError(
                f"cannot open {label}: {exc}"
            ) from exc
        try:
            os.close(parent_descriptor)
        except OSError as exc:
            _close_descriptor_quietly(descriptor)
            raise ConversionReviewValidationError(
                f"{label} parent descriptor could not be closed: {exc}"
            ) from exc
        try:
            opened = os.fstat(descriptor)
            identity = _identity(opened)
            path_status = _direct_path_status(absolute, label=label)
            if (
                not stat.S_ISREG(opened.st_mode)
                or opened.st_nlink != 1
                or _identity(path_status) != identity
            ):
                raise ConversionReviewValidationError(
                    f"{label} must be a direct singly linked regular file"
                )
            if not 0 < opened.st_size <= max_bytes:
                raise ConversionReviewValidationError(
                    f"{label} size must be in 1..{max_bytes} bytes"
                )
            data = _read_exact_descriptor_bytes(
                descriptor,
                opened.st_size,
                label=label,
            )
            digest = hashlib.sha256(data).hexdigest()
            if expected_sha256 is not None and digest != expected_sha256:
                raise ConversionReviewValidationError(
                    f"{label} SHA-256 does not match the validator pin"
                )
            value = parse_canonical_json(
                data,
                label=label,
                pretty=pretty,
            )
            held = cls(
                path=absolute,
                label=label,
                descriptor=descriptor,
                identity=identity,
                data=data,
                sha256=digest,
                value=value,
            )
            held.assert_unchanged()
            return held
        except ConversionReviewValidationError:
            _close_descriptor_quietly(descriptor)
            raise
        except OSError as exc:
            _close_descriptor_quietly(descriptor)
            raise ConversionReviewValidationError(
                f"{label} changed or became unreadable while held: {exc}"
            ) from exc
        except Exception:
            _close_descriptor_quietly(descriptor)
            raise

    def assert_unchanged(self) -> None:
        """Replay exact held bytes plus descriptor and pathname identity."""
        if self.descriptor < 0:
            raise ConversionReviewValidationError(
                f"{self.label} descriptor is already closed"
            )
        try:
            descriptor_before = os.fstat(self.descriptor)
            path_before = _direct_path_status(self.path, label=self.label)
            if (
                _identity(descriptor_before) != self.identity
                or _identity(path_before) != self.identity
                or not stat.S_ISREG(descriptor_before.st_mode)
                or descriptor_before.st_nlink != 1
            ):
                raise ConversionReviewValidationError(
                    f"{self.label} changed while held"
                )
            replayed = _read_exact_descriptor_bytes(
                self.descriptor,
                len(self.data),
                label=self.label,
            )
            descriptor_after = os.fstat(self.descriptor)
            path_after = _direct_path_status(self.path, label=self.label)
        except (OSError, ConversionReviewValidationError) as exc:
            raise ConversionReviewValidationError(
                f"{self.label} changed while held: {exc}"
            ) from exc
        if (
            _identity(descriptor_after) != self.identity
            or _identity(path_after) != self.identity
            or not stat.S_ISREG(descriptor_after.st_mode)
            or descriptor_after.st_nlink != 1
            or replayed != self.data
            or hashlib.sha256(replayed).hexdigest() != self.sha256
        ):
            raise ConversionReviewValidationError(
                f"{self.label} changed while held"
            )

    def close(self) -> None:
        if self.descriptor >= 0:
            descriptor = self.descriptor
            self.descriptor = -1
            try:
                os.close(descriptor)
            except OSError as exc:
                raise ConversionReviewValidationError(
                    f"{self.label} descriptor could not be closed: {exc}"
                ) from exc

    def __enter__(self) -> "HeldCanonicalJson":
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        _exception: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        if exception_type is None:
            self.close()
            return
        try:
            self.close()
        except ConversionReviewValidationError:
            # Preserve the validation error already unwinding the context.
            pass


def _policy_lookup(policy: Mapping[str, Any], expression: str) -> Any:
    components = expression.split(".")
    if components and components[0] == "policy":
        components = components[1:]
    value: Any = policy
    for component in components:
        if not isinstance(value, Mapping) or component not in value:
            raise ConversionReviewValidationError(
                f"policy lookup is unresolved: {expression}"
            )
        value = value[component]
    return value


def _json_type_matches(value: Any, name: str) -> bool:
    if name == "null":
        return value is None
    if name == "boolean":
        return type(value) is bool
    if name == "integer":
        return type(value) is int
    if name in {"string", "contextual_string_enum"}:
        return type(value) is str
    if name == "array":
        return type(value) is list
    if name == "object":
        return type(value) is dict
    raise ConversionReviewValidationError(f"unknown policy JSON type: {name}")


def _validate_timestamp(value: str, rule_name: str, rule: Mapping[str, Any]) -> None:
    try:
        if rule_name == "canonical_utc":
            datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
        elif rule_name == "python_datetime_utc_isoformat":
            parsed = datetime.fromisoformat(value)
            offset = parsed.utcoffset()
            if offset is None or offset.total_seconds() != 0:
                raise ValueError("timestamp is not UTC")
            if parsed.isoformat() != value:
                raise ValueError("timestamp does not round-trip exactly")
    except ValueError as exc:
        raise ConversionReviewValidationError(
            f"value does not satisfy {rule_name}"
        ) from exc
    if rule.get("calendar_validity_required") is not True:
        raise ConversionReviewValidationError(
            f"timestamp rule is missing calendar validity: {rule_name}"
        )


def _validate_scalar_rule(
    value: Any,
    rule_name: str,
    rule: Mapping[str, Any],
    *,
    policy: Mapping[str, Any],
    schema_name: str,
    field_name: str,
    containing: Mapping[str, Any],
    enclosing_role: str | None = None,
) -> None:
    allowed_types = rule.get("allowed_json_types")
    if allowed_types is not None:
        if type(allowed_types) is not list or not any(
            _json_type_matches(value, str(name)) for name in allowed_types
        ):
            raise ConversionReviewValidationError(
                f"{schema_name}.{field_name} has the wrong JSON type"
            )
        if value is None:
            return
    else:
        json_type = rule.get("json_type")
        if type(json_type) is not str or not _json_type_matches(value, json_type):
            raise ConversionReviewValidationError(
                f"{schema_name}.{field_name} has the wrong JSON type"
            )

    if "required_value" in rule and value != rule["required_value"]:
        raise ConversionReviewValidationError(
            f"{schema_name}.{field_name} has a forbidden value"
        )
    if "required_value_from" in rule:
        expected = _policy_lookup(policy, str(rule["required_value_from"]))
        if value != expected:
            raise ConversionReviewValidationError(
                f"{schema_name}.{field_name} does not match policy"
            )

    allowed_values = rule.get("allowed_values")
    if allowed_values is not None and value not in allowed_values:
        raise ConversionReviewValidationError(
            f"{schema_name}.{field_name} is outside its closed enum"
        )
    if "allowed_values_from" in rule:
        values = _policy_lookup(policy, str(rule["allowed_values_from"]))
        if value not in values:
            raise ConversionReviewValidationError(
                f"{schema_name}.{field_name} is outside its policy enum"
            )
    if "value_map_from" in rule:
        values = _policy_lookup(policy, str(rule["value_map_from"]))
        if not isinstance(values, Mapping) or value != values.get(schema_name):
            raise ConversionReviewValidationError(
                f"{schema_name}.{field_name} does not match its schema kind"
            )
    if rule_name == "authorized_role_for_containing_root_schema":
        expected = rule.get(schema_name)
        if value != expected:
            raise ConversionReviewValidationError(
                f"{schema_name}.{field_name} does not match its root role"
            )
    if rule.get("must_match_enclosing_role") is True:
        role = enclosing_role or containing.get("role")
        if role not in policy["roles"]:
            raise ConversionReviewValidationError(
                f"{schema_name}.{field_name} has no exact enclosing role"
            )
        expected = policy["role_binding_constraints"][
            "findings_logical_name_by_role"
        ].get(role)
        if value != expected:
            raise ConversionReviewValidationError(
                f"{schema_name}.{field_name} does not match its role"
            )
    if field_name == "role" and enclosing_role is not None \
            and value != enclosing_role:
        raise ConversionReviewValidationError(
            f"{schema_name}.role does not match its enclosing role key"
        )

    if type(value) is str:
        if rule.get("allow_absolute") is False and value.startswith("/"):
            raise ConversionReviewValidationError(
                f"{schema_name}.{field_name} must be relative"
            )
        if rule.get("allow_backslash") is False and "\\" in value:
            raise ConversionReviewValidationError(
                f"{schema_name}.{field_name} must not contain backslashes"
            )
        components = value.split("/")
        if rule.get("allow_empty_component") is False \
                and any(component == "" for component in components):
            raise ConversionReviewValidationError(
                f"{schema_name}.{field_name} has an empty path component"
            )
        if rule.get("allow_dot_or_dotdot_component") is False \
                and any(component in {".", ".."} for component in components):
            raise ConversionReviewValidationError(
                f"{schema_name}.{field_name} contains dot-path traversal"
            )
        pattern = rule.get("pattern", rule.get("string_pattern"))
        if "pattern_from" in rule:
            pattern = _policy_lookup(policy, str(rule["pattern_from"]))
        if pattern is not None and re.fullmatch(str(pattern), value) is None:
            raise ConversionReviewValidationError(
                f"{schema_name}.{field_name} does not match its policy pattern"
            )
        maximum = rule.get("max_utf8_bytes")
        if type(maximum) is int:
            try:
                encoded_length = len(value.encode("utf-8"))
            except UnicodeEncodeError as exc:
                raise ConversionReviewValidationError(
                    f"{schema_name}.{field_name} is not valid UTF-8 text"
                ) from exc
            if encoded_length > maximum:
                raise ConversionReviewValidationError(
                    f"{schema_name}.{field_name} exceeds its byte limit"
                )
        if rule.get("strict_rfc4648_base64") is True:
            try:
                decoded = base64.b64decode(value, validate=True)
            except (ValueError, binascii.Error) as exc:
                raise ConversionReviewValidationError(
                    f"{schema_name}.{field_name} is not strict base64"
                ) from exc
            if base64.b64encode(decoded).decode("ascii") != value:
                raise ConversionReviewValidationError(
                    f"{schema_name}.{field_name} is not canonical base64"
                )
            expected_length = rule.get("decoded_byte_length")
            if type(expected_length) is int and len(decoded) != expected_length:
                raise ConversionReviewValidationError(
                    f"{schema_name}.{field_name} has the wrong decoded length"
                )
        if rule_name in {"canonical_utc", "python_datetime_utc_isoformat"}:
            _validate_timestamp(value, rule_name, rule)

    if type(value) is int:
        minimum = rule.get("minimum")
        maximum = rule.get("maximum")
        if type(minimum) is int and value < minimum:
            raise ConversionReviewValidationError(
                f"{schema_name}.{field_name} is below its minimum"
            )
        if type(maximum) is int and value > maximum:
            raise ConversionReviewValidationError(
                f"{schema_name}.{field_name} is above its maximum"
            )


def _scalar_rule_for(
    policy: Mapping[str, Any], schema_name: str, field_name: str
) -> tuple[str, Mapping[str, Any]]:
    scalar_rules = policy["scalar_type_rules"]
    definitions = scalar_rules["definitions"]
    exact_path = f"{schema_name}.{field_name}"
    rule_name = scalar_rules["exact_path_overrides"].get(exact_path)
    if rule_name is None:
        rule_name = scalar_rules["exact_field_names"].get(field_name)
    if rule_name is None:
        matches = [
            name
            for suffix, name in scalar_rules["field_name_suffixes"].items()
            if field_name.endswith(suffix)
        ]
        if len(matches) != 1:
            raise ConversionReviewValidationError(
                f"{exact_path} has no unique scalar policy rule"
            )
        rule_name = matches[0]
    rule = definitions.get(rule_name)
    if not isinstance(rule, Mapping):
        raise ConversionReviewValidationError(
            f"{exact_path} references an unknown scalar rule: {rule_name}"
        )
    return str(rule_name), rule


def _validate_container(
    value: Any,
    constraint: Mapping[str, Any],
    *,
    policy: Mapping[str, Any],
    label: str,
    enclosing_role: str | None = None,
) -> None:
    json_type = constraint.get("json_type")
    if type(json_type) is not str or not _json_type_matches(value, json_type):
        raise ConversionReviewValidationError(f"{label} has the wrong container type")
    if type(value) is list:
        if "exact_array_from" in constraint:
            expected = _policy_lookup(policy, str(constraint["exact_array_from"]))
            if value != expected:
                raise ConversionReviewValidationError(
                    f"{label} does not equal its policy-ordered array"
                )
        element_schema = constraint.get("element_schema")
        if element_schema is not None:
            for element in value:
                validate_schema(
                    element,
                    str(element_schema),
                    policy,
                    enclosing_role=enclosing_role,
                )
        return

    if "exact_keys_from" in constraint:
        expected_keys = set(
            _policy_lookup(policy, str(constraint["exact_keys_from"]))
        )
        if set(value) != expected_keys:
            raise ConversionReviewValidationError(
                f"{label} keys do not match policy"
            )
    minimum_entries = constraint.get("minimum_entries")
    if type(minimum_entries) is int and len(value) < minimum_entries:
        raise ConversionReviewValidationError(
            f"{label} has too few entries"
        )
    key_rule_name = constraint.get("key_type")
    if key_rule_name is not None:
        definitions = policy["scalar_type_rules"]["definitions"]
        key_rule = definitions.get(key_rule_name)
        if not isinstance(key_rule, Mapping):
            raise ConversionReviewValidationError(
                f"{label} references an unknown key rule"
            )
        for key in value:
            _validate_scalar_rule(
                key,
                str(key_rule_name),
                key_rule,
                policy=policy,
                schema_name=label,
                field_name="<key>",
                containing=value,
            )
    value_schema = constraint.get("value_schema")
    if value_schema is not None:
        for key, element in value.items():
            child_role = key if key in policy["roles"] else enclosing_role
            validate_schema(
                element,
                str(value_schema),
                policy,
                enclosing_role=child_role,
            )


def validate_schema(
    value: Any,
    schema_name: str,
    policy: Mapping[str, Any],
    *,
    enclosing_role: str | None = None,
) -> None:
    """Validate exact structure only; this grants no governance or authority.

    Nested schemas, scalar constraints, and self-hashes are replayed, but no
    request, signature, reviewer, history, runtime, or publication join is
    authenticated by this structural helper.
    """
    schemas = policy.get("schemas")
    if not isinstance(schemas, Mapping) or schema_name not in schemas:
        raise ConversionReviewValidationError(f"unknown policy schema: {schema_name}")
    expected_fields = schemas[schema_name]
    if type(value) is not dict or type(expected_fields) is not list:
        raise ConversionReviewValidationError(f"{schema_name} must be an object")
    expected = set(expected_fields)
    actual = set(value)
    if actual != expected:
        raise ConversionReviewValidationError(
            f"{schema_name} keys are not exact; "
            f"missing={sorted(expected - actual)}, "
            f"unknown={sorted(actual - expected)}"
        )

    map_rule = policy["map_value_constraints"].get(schema_name)
    if map_rule is not None:
        for field_name, field_value in value.items():
            _validate_scalar_rule(
                field_value,
                schema_name,
                map_rule,
                policy=policy,
                schema_name=schema_name,
                field_name=field_name,
                containing=value,
                enclosing_role=enclosing_role,
            )
    else:
        for field_name, field_value in value.items():
            path = f"{schema_name}.{field_name}"
            container = policy["container_constraints"].get(path)
            if container is not None:
                _validate_container(
                    field_value,
                    container,
                    policy=policy,
                    label=path,
                    enclosing_role=enclosing_role,
                )
                continue
            child_schema = policy["field_schema_map"].get(path)
            if child_schema is None:
                child_schema = policy["field_schema_map"].get(f"{schema_name}.*")
            if child_schema is not None:
                validate_schema(
                    field_value,
                    str(child_schema),
                    policy,
                    enclosing_role=enclosing_role,
                )
                continue
            rule_name, rule = _scalar_rule_for(policy, schema_name, field_name)
            _validate_scalar_rule(
                field_value,
                rule_name,
                rule,
                policy=policy,
                schema_name=schema_name,
                field_name=field_name,
                containing=value,
                enclosing_role=enclosing_role,
            )

    digest_field = policy["self_digest_fields"].get(schema_name)
    if digest_field is not None:
        expected_digest = self_hashed_object_sha256(value, str(digest_field))
        if value.get(digest_field) != expected_digest:
            raise ConversionReviewValidationError(
                f"{schema_name}.{digest_field} does not replay"
            )


def reject_unsupported_operation(operation: str) -> NoReturn:
    """Fail closed for every governed layer not implemented in this core."""
    reason = _UNSUPPORTED_OPERATIONS.get(operation)
    if reason is None:
        raise UnsupportedGovernedOperation(
            f"unknown governed operation is unsupported: {operation}"
        )
    raise UnsupportedGovernedOperation(f"{operation} rejected: {reason}")


def validate_review_request(*_: object, **__: object) -> NoReturn:
    reject_unsupported_operation("request")


def validate_governance_acceptance(*_: object, **__: object) -> NoReturn:
    reject_unsupported_operation("governance-acceptance")


def validate_fresh_remote_authority(*_: object, **__: object) -> NoReturn:
    reject_unsupported_operation("fresh-remote")


def validate_ptrace_runtime(*_: object, **__: object) -> NoReturn:
    reject_unsupported_operation("ptrace-runtime")


def validate_positive_review(*_: object, **__: object) -> NoReturn:
    reject_unsupported_operation("positive-review")


def validate_review_attestation(*_: object, **__: object) -> NoReturn:
    reject_unsupported_operation("review-attestation")


def validate_pair_decision(*_: object, **__: object) -> NoReturn:
    reject_unsupported_operation("pair-decision")


def validate_pair_result(*_: object, **__: object) -> NoReturn:
    reject_unsupported_operation("result")


@dataclass(frozen=True, slots=True)
class FrozenRoleProjection:
    """Immutable, non-authoritative projection of one schema-v2 replay.

    Instances are ordinary in-process values and are therefore forgeable by a
    caller.  Neither construction nor successful validation grants review,
    runtime-closure, publication, or downstream authority.
    """

    role: str
    role_member_canonical_json: bytes
    role_member_sha256: str
    replay_report_file_byte_length: int
    replay_report_file_sha256: str
    replay_report_sha256: str
    deployment_sha256: str
    conversion_runtime_sha256: str


@dataclass(frozen=True, slots=True)
class FrozenPairProjection:
    """Immutable diagnostic projection of the exact two-role replay pair.

    This value is intentionally not a serializable evidence artifact.  It is
    forgeable by local Python code and grants no authority of any kind.
    """

    roles: tuple[FrozenRoleProjection, FrozenRoleProjection]
    partial_shared_projection_canonical_json: bytes
    pair_members_sha256: str
    non_authoritative: bool = field(init=False, default=True)
    conversion_provenance_reviewed: bool = field(init=False, default=False)
    independent_review_completed: bool = field(init=False, default=False)
    evidence_manifest_built: bool = field(init=False, default=False)
    runtime_closure_validated: bool = field(init=False, default=False)


@dataclass(frozen=True, slots=True)
class FrozenFindingsBinding:
    """Immutable file-binding metadata for caller-declared findings text.

    The binding deliberately omits the findings checks. Validation establishes
    only that supplied canonical text matches the policy schema; it does not
    authenticate, measure, or adopt any check as a fact.
    """

    role: str
    logical_name: str
    file_byte_length: int
    file_sha256: str
    findings_sha256: str


@dataclass(frozen=True, slots=True)
class FrozenPairFindingsProjection:
    """Forgeable pair plus bounded findings metadata with no review authority."""

    pair_projection: FrozenPairProjection
    findings: tuple[FrozenFindingsBinding, FrozenFindingsBinding]
    non_authoritative: bool = field(init=False, default=True)
    findings_claims_authenticated: bool = field(init=False, default=False)
    evidence_manifest_built: bool = field(init=False, default=False)
    review_request_validated: bool = field(init=False, default=False)
    reviewer_attestation_validated: bool = field(init=False, default=False)
    pair_decision_validated: bool = field(init=False, default=False)
    review_result_built: bool = field(init=False, default=False)
    independent_review_completed: bool = field(init=False, default=False)
    conversion_provenance_reviewed: bool = field(init=False, default=False)


_ProjectionPath = tuple[str, ...]
_RootedProjectionPath = tuple[str, _ProjectionPath]

_REPORT_CONSTANT_PATHS: dict[str, _ProjectionPath] = {
    "report.conversion_reproduced": ("conversion_reproduced",),
    "report.conversion_runtime_closed_observed": (
        "conversion_runtime_closed_observed",
    ),
    "report.mode": ("mode",),
    "report.non_authoritative": ("non_authoritative",),
    "report.schema": ("schema",),
    "report.staged_inputs_authenticated": ("staged_inputs_authenticated",),
}
_DEPLOYMENT_CONSTANT_PATHS: dict[str, _ProjectionPath] = {
    "report.deployment.adapter_gguf.outtype": (
        "deployment", "adapter_gguf", "outtype",
    ),
    "report.deployment.base_gguf.outtype": (
        "deployment", "base_gguf", "outtype",
    ),
    "report.deployment.schema": ("deployment", "schema"),
}
_PER_ROLE_CONSTANT_PATHS: dict[str, _ProjectionPath] = {
    "report.conversion_runtime.schema": ("conversion_runtime", "schema"),
    "report.deployment.adapter_gguf.outtype": (
        "deployment", "adapter_gguf", "outtype",
    ),
    "report.deployment.base_gguf.outtype": (
        "deployment", "base_gguf", "outtype",
    ),
    "report.replay.adapter.exact_match": (
        "replay", "adapter", "exact_match",
    ),
    "report.replay.adapter.exit_code": (
        "replay", "adapter", "exit_code",
    ),
    "report.replay.base.exact_match": ("replay", "base", "exact_match"),
    "report.replay.base.exit_code": ("replay", "base", "exit_code"),
    "report.staged_inputs.directories_mode": (
        "staged_inputs", "directories_mode",
    ),
    "report.staged_inputs.files_mode": ("staged_inputs", "files_mode"),
    "report.staged_inputs.symlink_free": ("staged_inputs", "symlink_free"),
}
_RUNTIME_BUILD_CONSTANT_PATHS: dict[str, _RootedProjectionPath] = {
    "opened_conversion_image_build_report.mode": (
        "image_build", ("mode",),
    ),
    "opened_conversion_image_build_report.non_authoritative": (
        "image_build", ("non_authoritative",),
    ),
    "opened_conversion_image_build_report.schema": (
        "image_build", ("schema",),
    ),
    "opened_conversion_runtime_manifest.non_authoritative": (
        "runtime_manifest", ("non_authoritative",),
    ),
    "opened_conversion_runtime_manifest.schema": (
        "runtime_manifest", ("schema",),
    ),
    "report.conversion_runtime.image.architecture": (
        "report", ("conversion_runtime", "image", "architecture"),
    ),
    "report.conversion_runtime.image.os": (
        "report", ("conversion_runtime", "image", "os"),
    ),
    "report.worker_evidence.preflight.input_symlink_free": (
        "report", ("worker_evidence", "preflight", "input_symlink_free"),
    ),
    "report.worker_evidence.preflight.torch_cuda_available": (
        "report", ("worker_evidence", "preflight", "torch_cuda_available"),
    ),
    "report.worker_evidence.preflight.torch_cuda_built": (
        "report", ("worker_evidence", "preflight", "torch_cuda_built"),
    ),
    "report.worker_evidence.preflight.torch_cuda_version": (
        "report", ("worker_evidence", "preflight", "torch_cuda_version"),
    ),
}
_OPEN_IMAGE_BUILD_CONSTANT_PATHS: dict[str, _ProjectionPath] = {
    "base_image.architecture": ("base_image", "architecture"),
    "base_image.os": ("base_image", "os"),
    "build.buildkit": ("build", "buildkit"),
    "build.cache": ("build", "cache"),
    "build.exit_code": ("build", "exit_code"),
    "build.force_remove_intermediate_containers": (
        "build", "force_remove_intermediate_containers",
    ),
    "build.network": ("build", "network"),
    "build.platform": ("build", "platform"),
    "build.pull": ("build", "pull"),
    "image.absent_before_build": ("image", "absent_before_build"),
    "image.architecture": ("image", "architecture"),
    "image.os": ("image", "os"),
    "mode": ("mode",),
    "non_authoritative": ("non_authoritative",),
    "runtime_manifest.path": ("runtime_manifest", "path"),
    "runtime_manifest.schema": ("runtime_manifest", "schema"),
    "schema": ("schema",),
}
_OPEN_RUNTIME_CONSTANT_PATHS: dict[str, _ProjectionPath] = {
    "cpu_only.rejected_elf_gpu_references": (
        "cpu_only", "rejected_elf_gpu_references",
    ),
    "cpu_only.rejected_libraries": ("cpu_only", "rejected_libraries"),
    "cpu_only.rejected_packages": ("cpu_only", "rejected_packages"),
    "cpu_only.torch_cuda_available": ("cpu_only", "torch_cuda_available"),
    "cpu_only.torch_cuda_built": ("cpu_only", "torch_cuda_built"),
    "cpu_only.torch_cuda_version": ("cpu_only", "torch_cuda_version"),
    "llama_cpp_inventory.path": ("llama_cpp_inventory", "path"),
    "non_authoritative": ("non_authoritative",),
    "package_inventory.path": ("package_inventory", "path"),
    "python.version": ("python", "version"),
    "requirements_lock.path": ("requirements_lock", "path"),
    "schema": ("schema",),
    "shared_library_inventory.path": ("shared_library_inventory", "path"),
    "worker.path": ("worker", "path"),
}

_REPORT_DIGEST_RULES = {
    "report.conversion_runtime_sha256": (
        "canonical_object_over_exact_report.conversion_runtime"
    ),
    "report.deployment_sha256": "canonical_object_over_exact_report.deployment",
    "report.replay.adapter.command_sha256": (
        "canonical_object_over_exact_report.replay.adapter.command"
    ),
    "report.replay.base.command_sha256": (
        "canonical_object_over_exact_report.replay.base.command"
    ),
    "report.report_sha256": (
        "self_hashed_object_over_exact_report_removing_only_report_sha256"
    ),
    "report.staged_inputs.inventory_sha256": (
        "canonical_object_over_exact_report.staged_inputs.inventory"
    ),
}
_INTERNAL_DIGEST_RULES = {
    key: _REPORT_DIGEST_RULES[key]
    for key in (
        "report.conversion_runtime_sha256",
        "report.deployment_sha256",
        "report.report_sha256",
    )
}

_ROLE_MEMBER_SOURCE_PATHS: dict[str, _ProjectionPath] = {
    "adapter_gguf.byte_length": (
        "deployment", "adapter_gguf", "byte_length",
    ),
    "adapter_gguf.sha256": ("deployment", "adapter_gguf", "sha256"),
    "base_gguf.byte_length": ("deployment", "base_gguf", "byte_length"),
    "base_gguf.sha256": ("deployment", "base_gguf", "sha256"),
    "base_repository": ("deployment", "base_repository"),
    "base_revision": ("deployment", "base_revision"),
    "conversion_runtime_sha256": ("conversion_runtime_sha256",),
    "deployment_sha256": ("deployment_sha256",),
    "replay_report.report_sha256": ("report_sha256",),
    "role": ("role",),
    "runtime_lora_scale": ("deployment", "runtime_lora_scale"),
    "training_manifest_sha256": ("deployment", "training_manifest_sha256"),
}
_ROLE_MEMBER_POLICY_SOURCES = {
    key: "report." + ".".join(path)
    for key, path in _ROLE_MEMBER_SOURCE_PATHS.items()
}

_SHARED_SOURCE_PATHS: dict[str, _ProjectionPath] = {
    "shared_closure.image_build_report.file_byte_length": (
        "conversion_runtime", "image_build_report", "byte_length",
    ),
    "shared_closure.image_build_report.file_sha256": (
        "conversion_runtime", "image_build_report", "sha256",
    ),
    "shared_closure.image_build_report.report_sha256": (
        "conversion_runtime", "image_build_report", "report_sha256",
    ),
    "shared_closure.image_id": ("conversion_runtime", "image", "id"),
    "shared_closure.implementation_commit": ("implementation", "commit"),
    "shared_closure.implementation_tree": ("implementation", "tree"),
    "shared_closure.llama_cpp_commit": (
        "conversion_runtime", "image_build_report", "converter", "commit",
    ),
    "shared_closure.llama_cpp_tree": (
        "conversion_runtime", "image_build_report", "converter", "tree",
    ),
    "shared_closure.runtime_manifest.file_byte_length": (
        "conversion_runtime", "runtime_manifest", "byte_length",
    ),
    "shared_closure.runtime_manifest.file_sha256": (
        "conversion_runtime", "runtime_manifest", "sha256",
    ),
    "shared_closure.runtime_manifest.manifest_sha256": (
        "conversion_runtime", "runtime_manifest", "manifest_sha256",
    ),
}
_SHARED_POLICY_SOURCES = {
    key: "report." + ".".join(path)
    for key, path in _SHARED_SOURCE_PATHS.items()
}


def _pair_path_value(
    value: Any,
    path: _ProjectionPath,
    *,
    label: str,
) -> Any:
    """Resolve one statically compiled projection path."""
    current = value
    for component in path:
        if type(current) is not dict or component not in current:
            raise ConversionReviewValidationError(
                f"{label} is missing exact projection path: "
                f"{'.'.join(path)}"
            )
        current = current[component]
    return current


def _require_projection_constant_group(
    policy_projection: Mapping[str, Any],
    group_name: str,
    root: Any,
    paths: Mapping[str, _ProjectionPath],
) -> None:
    constants = policy_projection.get(group_name)
    if type(constants) is not dict or set(constants) != set(paths):
        raise ConversionReviewValidationError(
            f"schema-v2 {group_name} policy contract drifted"
        )
    for expression, path in paths.items():
        observed = _pair_path_value(root, path, label=expression)
        if not _strict_json_equal(observed, constants[expression]):
            raise ConversionReviewValidationError(
                f"schema-v2 required constant drifted: {expression}"
            )


def _require_projection_rooted_constants(
    policy_projection: Mapping[str, Any],
    roots: Mapping[str, Any],
) -> None:
    constants = policy_projection.get("runtime_build_required_constants")
    if type(constants) is not dict or set(constants) != set(
        _RUNTIME_BUILD_CONSTANT_PATHS
    ):
        raise ConversionReviewValidationError(
            "schema-v2 runtime/build constant policy contract drifted"
        )
    for expression, (root_name, path) in _RUNTIME_BUILD_CONSTANT_PATHS.items():
        if root_name not in roots:
            raise ConversionReviewValidationError(
                f"schema-v2 projection root is missing: {root_name}"
            )
        observed = _pair_path_value(roots[root_name], path, label=expression)
        if not _strict_json_equal(observed, constants[expression]):
            raise ConversionReviewValidationError(
                f"schema-v2 required constant drifted: {expression}"
            )


def _require_projection_equality(
    values: Sequence[tuple[str, Any]],
    *,
    label: str,
) -> None:
    if not values:
        raise ConversionReviewValidationError(
            f"{label} contains no equality members"
        )
    reference = values[0][1]
    if any(not _strict_json_equal(reference, value) for _, value in values[1:]):
        raise ConversionReviewValidationError(f"{label} does not join exactly")


def _require_exact_projection_keys(
    value: Any,
    *,
    fixed_keys: Any,
    false_fields: tuple[str, ...],
    label: str,
    exact_key_count: int,
) -> None:
    if type(fixed_keys) is not list or any(
        type(key) is not str for key in fixed_keys
    ):
        raise ConversionReviewValidationError(
            f"{label} fixed-key policy contract drifted"
        )
    expected = set(fixed_keys) | set(false_fields)
    if len(expected) != len(fixed_keys) + len(false_fields):
        raise ConversionReviewValidationError(
            f"{label} fixed-key policy contract overlaps"
        )
    if len(expected) != exact_key_count:
        raise ConversionReviewValidationError(
            f"{label} policy does not require exactly {exact_key_count} keys"
        )
    if type(value) is not dict or len(value) != exact_key_count \
            or set(value) != expected:
        raise ConversionReviewValidationError(
            f"{label} keys are not the exact policy projection boundary"
        )
    for field_name in false_fields:
        if value[field_name] is not False:
            raise ConversionReviewValidationError(
                f"{label}.{field_name} must be the boolean false"
            )


def _parse_pair_projection_input(data: bytes, *, label: str) -> dict[str, Any]:
    if type(data) is not bytes:
        raise ConversionReviewValidationError(
            f"{label} must be exact immutable bytes"
        )
    if not 0 < len(data) <= _PAIR_PROJECTION_MAX_BYTES:
        raise ConversionReviewValidationError(
            f"{label} must contain 1..{_PAIR_PROJECTION_MAX_BYTES} bytes"
        )
    value = parse_canonical_json(data, label=label, pretty=True)
    if type(value) is not dict:
        raise ConversionReviewValidationError(f"{label} must be an exact object")
    return value


def _parse_pinned_pair_projection_policy(
    policy_bytes: bytes,
) -> Mapping[str, Any]:
    """Parse only the exact immutable policy pinned into this validator."""
    if type(policy_bytes) is not bytes:
        raise ConversionReviewValidationError(
            "conversion-review policy must be exact immutable bytes"
        )
    if not 0 < len(policy_bytes) <= _PAIR_PROJECTION_MAX_BYTES:
        raise ConversionReviewValidationError(
            "conversion-review policy must contain "
            f"1..{_PAIR_PROJECTION_MAX_BYTES} bytes"
        )
    if hashlib.sha256(policy_bytes).hexdigest() != POLICY_FILE_SHA256:
        raise ConversionReviewValidationError(
            "conversion-review policy SHA-256 does not match the validator pin"
        )
    policy_value = parse_canonical_json(
        policy_bytes, label="conversion-review policy", pretty=True
    )
    if type(policy_value) is not dict:
        raise ConversionReviewValidationError(
            "conversion-review policy must be an exact object"
        )
    policy: Mapping[str, Any] = policy_value
    _require_policy_v1_fail_closed(policy)
    return policy


def _require_projection_timestamp(
    value: Mapping[str, Any],
    *,
    label: str,
    policy: Mapping[str, Any],
) -> None:
    definitions = policy.get("scalar_type_rules", {}).get("definitions", {})
    rule = definitions.get("python_datetime_utc_isoformat") \
        if isinstance(definitions, Mapping) else None
    timestamp = value.get("created_at_utc")
    if type(rule) is not dict or type(timestamp) is not str:
        raise ConversionReviewValidationError(
            f"{label}.created_at_utc policy contract is not exact"
        )
    _validate_timestamp(timestamp, "python_datetime_utc_isoformat", rule)


def _replay_schema_v2_report_digests(report: Mapping[str, Any]) -> None:
    conversion_runtime = _pair_path_value(
        report, ("conversion_runtime",), label="report.conversion_runtime"
    )
    deployment = _pair_path_value(
        report, ("deployment",), label="report.deployment"
    )
    replay = _pair_path_value(report, ("replay",), label="report.replay")
    staged_inputs = _pair_path_value(
        report, ("staged_inputs",), label="report.staged_inputs"
    )
    expected = {
        "conversion_runtime_sha256": canonical_object_sha256(conversion_runtime),
        "deployment_sha256": canonical_object_sha256(deployment),
        "adapter_command_sha256": canonical_object_sha256(
            _pair_path_value(
                replay, ("adapter", "command"),
                label="report.replay.adapter.command",
            )
        ),
        "base_command_sha256": canonical_object_sha256(
            _pair_path_value(
                replay, ("base", "command"),
                label="report.replay.base.command",
            )
        ),
        "report_sha256": self_hashed_object_sha256(report, "report_sha256"),
        "inventory_sha256": canonical_object_sha256(
            _pair_path_value(
                staged_inputs, ("inventory",),
                label="report.staged_inputs.inventory",
            )
        ),
    }
    observed = {
        "conversion_runtime_sha256": report.get("conversion_runtime_sha256"),
        "deployment_sha256": report.get("deployment_sha256"),
        "adapter_command_sha256": _pair_path_value(
            replay, ("adapter", "command_sha256"),
            label="report.replay.adapter.command_sha256",
        ),
        "base_command_sha256": _pair_path_value(
            replay, ("base", "command_sha256"),
            label="report.replay.base.command_sha256",
        ),
        "report_sha256": report.get("report_sha256"),
        "inventory_sha256": _pair_path_value(
            staged_inputs, ("inventory_sha256",),
            label="report.staged_inputs.inventory_sha256",
        ),
    }
    for field_name, digest in expected.items():
        if observed[field_name] != digest:
            raise ConversionReviewValidationError(
                f"schema-v2 internal digest does not replay: {field_name}"
            )


def _require_report_local_equalities(
    report: Mapping[str, Any],
    *,
    role: str,
) -> None:
    groups: tuple[tuple[str, tuple[_ProjectionPath, ...]], ...] = (
        (
            "role binding",
            (("role",), ("training_packet", "role"), ("deployment", "role")),
        ),
        (
            "training manifest",
            (
                ("training_packet", "manifest_sha256"),
                ("deployment", "training_manifest_sha256"),
            ),
        ),
        (
            "base repository",
            (
                ("training_packet", "base_repository"),
                ("deployment", "base_repository"),
            ),
        ),
        (
            "base revision",
            (
                ("training_packet", "base_revision"),
                ("deployment", "base_revision"),
            ),
        ),
        (
            "source validation",
            (("source_training_validation",), ("staged_inputs", "validation")),
        ),
        (
            "base byte length",
            (
                ("expected_deployment_artifacts", "base", "byte_length"),
                ("replay", "base", "generated", "byte_length"),
                ("deployment", "base_gguf", "byte_length"),
            ),
        ),
        (
            "base SHA-256",
            (
                ("expected_deployment_artifacts", "base", "sha256"),
                ("replay", "base", "generated", "sha256"),
                ("deployment", "base_gguf", "sha256"),
            ),
        ),
        (
            "adapter byte length",
            (
                ("expected_deployment_artifacts", "adapter", "byte_length"),
                ("replay", "adapter", "generated", "byte_length"),
                ("deployment", "adapter_gguf", "byte_length"),
            ),
        ),
        (
            "adapter SHA-256",
            (
                ("expected_deployment_artifacts", "adapter", "sha256"),
                ("replay", "adapter", "generated", "sha256"),
                ("deployment", "adapter_gguf", "sha256"),
            ),
        ),
    )
    for group_name, paths in groups:
        values = tuple(
            (".".join(path), _pair_path_value(report, path, label=group_name))
            for path in paths
        )
        _require_projection_equality(values, label=f"{role} {group_name}")
    if _pair_path_value(report, ("role",), label="report.role") != role:
        raise ConversionReviewValidationError(
            f"schema-v2 report role is not policy role {role}"
        )


def _require_normalized_image_build_projection(
    embedded: Any,
    opened: Mapping[str, Any],
    policy_projection: Mapping[str, Any],
) -> None:
    contract = policy_projection.get("normalized_image_build_report_projection")
    if type(contract) is not dict or type(embedded) is not dict:
        raise ConversionReviewValidationError(
            "normalized image-build projection contract is not exact"
        )
    expected_keys = contract.get("target_exact_keys")
    if type(expected_keys) is not list or any(
        type(key) is not str for key in expected_keys
    ) or set(embedded) != set(expected_keys) or len(embedded) != len(expected_keys):
        raise ConversionReviewValidationError(
            "embedded image-build projection keys are not exact"
        )
    if contract.get("target_path_field_is_non_authoritative") is not True:
        raise ConversionReviewValidationError(
            "embedded image-build path posture drifted"
        )
    groups = (
        ("whole_object_equal_fields", (), ()),
        ("converter_equal_fields", ("converter",), ("converter",)),
        (
            "converter_closure_equal_fields",
            ("converter", "closure"),
            ("converter", "closure"),
        ),
        ("build_equal_fields", ("build",), ("build",)),
    )
    for field_group, embedded_prefix, opened_prefix in groups:
        fields = contract.get(field_group)
        if type(fields) is not list or any(type(item) is not str for item in fields):
            raise ConversionReviewValidationError(
                f"normalized image-build {field_group} contract drifted"
            )
        for field_name in fields:
            _require_projection_equality(
                (
                    (
                        "embedded",
                        _pair_path_value(
                            embedded,
                            (*embedded_prefix, field_name),
                            label=f"embedded image build {field_name}",
                        ),
                    ),
                    (
                        "opened",
                        _pair_path_value(
                            opened,
                            (*opened_prefix, field_name),
                            label=f"opened image build {field_name}",
                        ),
                    ),
                ),
                label=f"normalized image-build {field_name}",
            )


def _require_host_runtime_projection(report: Mapping[str, Any]) -> None:
    live = _pair_path_value(
        report, ("conversion_runtime", "host_runtime"),
        label="report live host runtime",
    )
    built = _pair_path_value(
        report, ("conversion_runtime", "image_build_report", "host_runtime"),
        label="report image-build host runtime",
    )
    for field_name in ("git_client", "docker_client", "docker_socket", "runc"):
        _require_projection_equality(
            (
                ("live", _pair_path_value(live, (field_name,), label=field_name)),
                ("build", _pair_path_value(built, (field_name,), label=field_name)),
            ),
            label=f"host runtime {field_name}",
        )
    live_docker = _pair_path_value(live, ("docker_server",), label="live docker")
    built_docker = _pair_path_value(
        built, ("docker_server",), label="build docker"
    )
    for field_name in (
        "client_version",
        "client_api_version",
        "server_version",
        "os",
        "architecture",
        "default_runtime",
        "runc_path",
        "runc_commit",
        "pids_limit",
        "cgroup_driver",
        "cgroup_version",
        "security_options",
    ):
        _require_projection_equality(
            (
                (
                    "live",
                    _pair_path_value(live_docker, (field_name,), label=field_name),
                ),
                (
                    "build",
                    _pair_path_value(built_docker, (field_name,), label=field_name),
                ),
            ),
            label=f"host docker-server {field_name}",
        )
    _require_projection_equality(
        (
            ("live.id", _pair_path_value(live_docker, ("id",), label="docker id")),
            (
                "build.server_id",
                _pair_path_value(
                    built_docker, ("server_id",), label="docker server id"
                ),
            ),
        ),
        label="host docker-server renamed identity",
    )


def _require_companion_file_joins(
    report: Mapping[str, Any],
    *,
    role: str,
    image_build: Mapping[str, Any],
    image_build_bytes: bytes,
    runtime_manifest: Mapping[str, Any],
    runtime_manifest_bytes: bytes,
) -> None:
    embedded = _pair_path_value(
        report,
        ("conversion_runtime", "image_build_report"),
        label=f"{role} embedded image-build report",
    )
    image_file_sha = hashlib.sha256(image_build_bytes).hexdigest()
    runtime_file_sha = hashlib.sha256(runtime_manifest_bytes).hexdigest()
    image_groups: tuple[tuple[str, tuple[tuple[str, Any], ...]], ...] = (
        (
            "image-build byte length",
            (
                ("opened", len(image_build_bytes)),
                (
                    "embedded",
                    _pair_path_value(embedded, ("byte_length",), label="build length"),
                ),
            ),
        ),
        (
            "image-build file SHA-256",
            (
                ("opened", image_file_sha),
                ("embedded", _pair_path_value(embedded, ("sha256",), label="build sha")),
            ),
        ),
        (
            "image-build object SHA-256",
            (
                (
                    "opened",
                    _pair_path_value(
                        image_build, ("report_sha256",), label="build object sha"
                    ),
                ),
                (
                    "embedded",
                    _pair_path_value(
                        embedded, ("report_sha256",), label="embedded object sha"
                    ),
                ),
            ),
        ),
    )
    for name, values in image_groups:
        _require_projection_equality(values, label=f"{role} {name}")

    report_runtime = _pair_path_value(
        report, ("conversion_runtime", "runtime_manifest"),
        label=f"{role} runtime-manifest binding",
    )
    embedded_runtime = _pair_path_value(
        embedded, ("runtime_manifest",), label="embedded runtime manifest"
    )
    embedded_companion = _pair_path_value(
        embedded, ("runtime_manifest_companion",),
        label="embedded runtime-manifest companion",
    )
    opened_runtime = _pair_path_value(
        image_build, ("runtime_manifest",), label="opened build runtime manifest"
    )
    opened_companion = _pair_path_value(
        image_build, ("runtime_manifest_companion",),
        label="opened runtime-manifest companion",
    )
    runtime_groups = (
        (
            "runtime-manifest byte length",
            (
                ("opened", len(runtime_manifest_bytes)),
                ("report", _pair_path_value(report_runtime, ("byte_length",), label="runtime length")),
                ("embedded", _pair_path_value(embedded_runtime, ("byte_length",), label="runtime length")),
                ("embedded companion", _pair_path_value(embedded_companion, ("byte_length",), label="runtime length")),
                ("opened build", _pair_path_value(opened_runtime, ("byte_length",), label="runtime length")),
                ("opened companion", _pair_path_value(opened_companion, ("byte_length",), label="runtime length")),
            ),
        ),
        (
            "runtime-manifest file SHA-256",
            (
                ("opened", runtime_file_sha),
                ("report", _pair_path_value(report_runtime, ("sha256",), label="runtime sha")),
                ("embedded", _pair_path_value(embedded_runtime, ("sha256",), label="runtime sha")),
                ("embedded companion", _pair_path_value(embedded_companion, ("sha256",), label="runtime sha")),
                ("opened build", _pair_path_value(opened_runtime, ("sha256",), label="runtime sha")),
                ("opened companion", _pair_path_value(opened_companion, ("sha256",), label="runtime sha")),
            ),
        ),
        (
            "runtime-manifest object SHA-256",
            (
                (
                    "opened",
                    _pair_path_value(
                        runtime_manifest, ("manifest_sha256",), label="runtime object sha"
                    ),
                ),
                ("report", _pair_path_value(report_runtime, ("manifest_sha256",), label="runtime object sha")),
                ("embedded", _pair_path_value(embedded_runtime, ("manifest_sha256",), label="runtime object sha")),
                ("opened build", _pair_path_value(opened_runtime, ("manifest_sha256",), label="runtime object sha")),
            ),
        ),
        (
            "runtime-manifest schema",
            (
                ("opened", _pair_path_value(runtime_manifest, ("schema",), label="runtime schema")),
                ("embedded", _pair_path_value(embedded_runtime, ("schema",), label="runtime schema")),
                ("opened build", _pair_path_value(opened_runtime, ("schema",), label="runtime schema")),
            ),
        ),
    )
    for name, values in runtime_groups:
        _require_projection_equality(values, label=f"{role} {name}")


def _require_runtime_source_joins(
    report: Mapping[str, Any],
    *,
    role: str,
    image_build: Mapping[str, Any],
    runtime_manifest: Mapping[str, Any],
) -> None:
    # The implementation source key is literal policy data, not a dotted path.
    worker_source_key = (
        "scripts/containers/english_judge_gguf_conversion/conversion_worker.py"
    )
    groups: tuple[tuple[str, tuple[tuple[Any, _ProjectionPath], ...]], ...] = (
        (
            "worker source byte length",
            (
                (runtime_manifest, ("worker", "byte_length")),
                (
                    image_build,
                    ("implementation", "sources", worker_source_key, "byte_length"),
                ),
            ),
        ),
        (
            "worker source SHA-256",
            (
                (runtime_manifest, ("worker", "sha256")),
                (
                    image_build,
                    ("implementation", "sources", worker_source_key, "sha256"),
                ),
            ),
        ),
        (
            "requirements lock byte length",
            (
                (runtime_manifest, ("requirements_lock", "byte_length")),
                (image_build, ("requirements_lock", "byte_length")),
            ),
        ),
        (
            "requirements lock SHA-256",
            (
                (runtime_manifest, ("requirements_lock", "sha256")),
                (image_build, ("requirements_lock", "sha256")),
            ),
        ),
        (
            "llama inventory byte length",
            (
                (runtime_manifest, ("llama_cpp_inventory", "byte_length")),
                (image_build, ("embedded_llama_inventory", "byte_length")),
            ),
        ),
        (
            "llama inventory SHA-256",
            (
                (runtime_manifest, ("llama_cpp_inventory", "sha256")),
                (image_build, ("embedded_llama_inventory", "sha256")),
            ),
        ),
        (
            "llama inventory closure SHA-256",
            (
                (image_build, ("embedded_llama_inventory", "file_inventory_sha256")),
                (image_build, ("converter", "closure", "inventory_sha256")),
            ),
        ),
        (
            "operator uid",
            (
                (report, ("worker_evidence", "preflight", "uid")),
                (report, ("conversion_runtime", "host_runtime", "invoking_operator", "uid")),
            ),
        ),
        (
            "operator gid",
            (
                (report, ("worker_evidence", "preflight", "gid")),
                (report, ("conversion_runtime", "host_runtime", "invoking_operator", "gid")),
            ),
        ),
        (
            "host cgroup namespace inode",
            (
                (report, ("worker_evidence", "preflight", "cgroup", "host_namespace_inode")),
                (report, ("conversion_runtime", "host_runtime", "cgroup_namespace", "inode")),
            ),
        ),
        (
            "host cgroup namespace link",
            (
                (report, ("worker_evidence", "preflight", "cgroup", "host_namespace_link")),
                (report, ("conversion_runtime", "host_runtime", "cgroup_namespace", "link")),
            ),
        ),
        (
            "container pids maximum",
            (
                (report, ("worker_evidence", "preflight", "cgroup", "pids_max")),
                (report, ("conversion_runtime", "container", "pids_limit")),
            ),
        ),
        (
            "torch version",
            (
                (report, ("worker_evidence", "preflight", "torch_version")),
                (runtime_manifest, ("cpu_only", "torch_version")),
            ),
        ),
        (
            "torch CUDA version",
            (
                (report, ("worker_evidence", "preflight", "torch_cuda_version")),
                (runtime_manifest, ("cpu_only", "torch_cuda_version")),
            ),
        ),
        (
            "torch CUDA availability",
            (
                (report, ("worker_evidence", "preflight", "torch_cuda_available")),
                (runtime_manifest, ("cpu_only", "torch_cuda_available")),
            ),
        ),
        (
            "torch CUDA build posture",
            (
                (report, ("worker_evidence", "preflight", "torch_cuda_built")),
                (runtime_manifest, ("cpu_only", "torch_cuda_built")),
            ),
        ),
    )
    for name, members in groups:
        values = tuple(
            (
                ".".join(path),
                _pair_path_value(root, path, label=f"{role} {name}"),
            )
            for root, path in members
        )
        _require_projection_equality(values, label=f"{role} {name}")


def _require_report_shared_joins(
    report: Mapping[str, Any],
    *,
    role: str,
    image_build: Mapping[str, Any],
) -> None:
    embedded = _pair_path_value(
        report, ("conversion_runtime", "image_build_report"),
        label=f"{role} embedded image-build report",
    )
    groups: tuple[tuple[str, tuple[tuple[Any, _ProjectionPath], ...]], ...] = (
        (
            "implementation commit",
            (
                (report, ("implementation", "commit")),
                (embedded, ("implementation", "commit")),
                (image_build, ("implementation", "commit")),
            ),
        ),
        (
            "implementation tree",
            (
                (report, ("implementation", "tree")),
                (embedded, ("implementation", "tree")),
                (image_build, ("implementation", "tree")),
            ),
        ),
        (
            "llama.cpp commit",
            (
                (embedded, ("converter", "commit")),
                (image_build, ("converter", "commit")),
            ),
        ),
        (
            "llama.cpp tree",
            (
                (embedded, ("converter", "tree")),
                (image_build, ("converter", "tree")),
            ),
        ),
        (
            "conversion image id",
            (
                (report, ("conversion_runtime", "image", "id")),
                (report, ("conversion_runtime", "container", "image_id")),
                (embedded, ("image", "image_id")),
                (image_build, ("image", "image_id")),
            ),
        ),
        (
            "conversion image inspect SHA-256",
            (
                (report, ("conversion_runtime", "image", "inspect_sha256")),
                (embedded, ("image", "inspect_sha256")),
                (image_build, ("image", "inspect_sha256")),
            ),
        ),
        (
            "conversion image OS",
            (
                (report, ("conversion_runtime", "image", "os")),
                (embedded, ("image", "os")),
                (image_build, ("image", "os")),
            ),
        ),
        (
            "conversion image architecture",
            (
                (report, ("conversion_runtime", "image", "architecture")),
                (embedded, ("image", "architecture")),
                (image_build, ("image", "architecture")),
            ),
        ),
    )
    for name, members in groups:
        values = tuple(
            (
                ".".join(path),
                _pair_path_value(root, path, label=f"{role} {name}"),
            )
            for root, path in members
        )
        _require_projection_equality(values, label=f"{role} {name}")


def _derive_role_member(
    report: Mapping[str, Any],
    report_bytes: bytes,
    *,
    role: str,
    policy: Mapping[str, Any],
) -> tuple[dict[str, Any], bytes]:
    member: dict[str, Any] = {
        "role": role,
        "training_manifest_sha256": _pair_path_value(
            report, ("deployment", "training_manifest_sha256"),
            label=f"{role} training manifest",
        ),
        "base_repository": _pair_path_value(
            report, ("deployment", "base_repository"),
            label=f"{role} base repository",
        ),
        "base_revision": _pair_path_value(
            report, ("deployment", "base_revision"),
            label=f"{role} base revision",
        ),
        "base_gguf": {
            "byte_length": _pair_path_value(
                report, ("deployment", "base_gguf", "byte_length"),
                label=f"{role} base byte length",
            ),
            "sha256": _pair_path_value(
                report, ("deployment", "base_gguf", "sha256"),
                label=f"{role} base SHA-256",
            ),
        },
        "adapter_gguf": {
            "byte_length": _pair_path_value(
                report, ("deployment", "adapter_gguf", "byte_length"),
                label=f"{role} adapter byte length",
            ),
            "sha256": _pair_path_value(
                report, ("deployment", "adapter_gguf", "sha256"),
                label=f"{role} adapter SHA-256",
            ),
        },
        "runtime_lora_scale": _pair_path_value(
            report, ("deployment", "runtime_lora_scale"),
            label=f"{role} runtime LoRA scale",
        ),
        "replay_report": {
            "file_byte_length": len(report_bytes),
            "file_sha256": hashlib.sha256(report_bytes).hexdigest(),
            "report_sha256": report["report_sha256"],
        },
        "deployment_sha256": report["deployment_sha256"],
        "conversion_runtime_sha256": report["conversion_runtime_sha256"],
        "role_member_sha256": "",
    }
    member["role_member_sha256"] = self_hashed_object_sha256(
        member, "role_member_sha256"
    )
    validate_schema(member, "role_member", policy, enclosing_role=role)
    return member, canonical_json_bytes(member)


def _derive_partial_shared_projection(report: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "implementation_commit": _pair_path_value(
            report, ("implementation", "commit"), label="implementation commit"
        ),
        "implementation_tree": _pair_path_value(
            report, ("implementation", "tree"), label="implementation tree"
        ),
        "llama_cpp_commit": _pair_path_value(
            report,
            ("conversion_runtime", "image_build_report", "converter", "commit"),
            label="llama.cpp commit",
        ),
        "llama_cpp_tree": _pair_path_value(
            report,
            ("conversion_runtime", "image_build_report", "converter", "tree"),
            label="llama.cpp tree",
        ),
        "image_id": _pair_path_value(
            report, ("conversion_runtime", "image", "id"), label="image id"
        ),
        "image_build_report": {
            "file_byte_length": _pair_path_value(
                report,
                ("conversion_runtime", "image_build_report", "byte_length"),
                label="image-build byte length",
            ),
            "file_sha256": _pair_path_value(
                report,
                ("conversion_runtime", "image_build_report", "sha256"),
                label="image-build file SHA-256",
            ),
            "report_sha256": _pair_path_value(
                report,
                ("conversion_runtime", "image_build_report", "report_sha256"),
                label="image-build object SHA-256",
            ),
        },
        "runtime_manifest": {
            "file_byte_length": _pair_path_value(
                report,
                ("conversion_runtime", "runtime_manifest", "byte_length"),
                label="runtime-manifest byte length",
            ),
            "file_sha256": _pair_path_value(
                report,
                ("conversion_runtime", "runtime_manifest", "sha256"),
                label="runtime-manifest file SHA-256",
            ),
            "manifest_sha256": _pair_path_value(
                report,
                ("conversion_runtime", "runtime_manifest", "manifest_sha256"),
                label="runtime-manifest object SHA-256",
            ),
        },
    }


def _validate_partial_shared_projection(
    value: Mapping[str, Any],
    policy: Mapping[str, Any],
) -> None:
    """Validate the seven containers carrying eleven shared projected leaves."""
    scalar_fields = (
        "implementation_commit",
        "implementation_tree",
        "llama_cpp_commit",
        "llama_cpp_tree",
        "image_id",
    )
    expected = {*scalar_fields, "image_build_report", "runtime_manifest"}
    if type(value) is not dict or set(value) != expected or len(value) != 7:
        raise ConversionReviewValidationError(
            "partial shared projection keys are not exact"
        )
    for field_name in scalar_fields:
        rule_name, rule = _scalar_rule_for(policy, "shared_closure", field_name)
        _validate_scalar_rule(
            value[field_name],
            rule_name,
            rule,
            policy=policy,
            schema_name="shared_closure",
            field_name=field_name,
            containing=value,
        )
    validate_schema(value["image_build_report"], "replay_report_binding", policy)
    validate_schema(value["runtime_manifest"], "runtime_manifest_binding", policy)


_PAIR_ROLE_INEQUALITY_CONTRACT = [
    [
        "evidence_manifest.roles.semantic_adversarial.role_member_sha256",
        "evidence_manifest.roles.thought.role_member_sha256",
    ],
    [
        "evidence_manifest.roles.semantic_adversarial.training_manifest_sha256",
        "evidence_manifest.roles.thought.training_manifest_sha256",
    ],
    [
        "evidence_manifest.roles.semantic_adversarial.adapter_gguf.sha256",
        "evidence_manifest.roles.thought.adapter_gguf.sha256",
    ],
    [
        "evidence_manifest.roles.semantic_adversarial.replay_report.file_sha256",
        "evidence_manifest.roles.thought.replay_report.file_sha256",
    ],
    [
        "evidence_manifest.roles.semantic_adversarial.replay_report.report_sha256",
        "evidence_manifest.roles.thought.replay_report.report_sha256",
    ],
    [
        "evidence_manifest.roles.semantic_adversarial.deployment_sha256",
        "evidence_manifest.roles.thought.deployment_sha256",
    ],
    [
        "evidence_manifest.roles.semantic_adversarial.conversion_runtime_sha256",
        "evidence_manifest.roles.thought.conversion_runtime_sha256",
    ],
]


def _require_pair_role_inequalities(
    policy: Mapping[str, Any],
    role_members: Sequence[Mapping[str, Any]],
) -> None:
    inequalities = policy.get("required_inequalities")
    if type(inequalities) is not list or inequalities[3:10] != (
        _PAIR_ROLE_INEQUALITY_CONTRACT
    ):
        raise ConversionReviewValidationError(
            "schema-v2 pair inequality policy contract drifted"
        )
    if len(role_members) != 2:
        raise ConversionReviewValidationError(
            "schema-v2 pair must contain exactly two role members"
        )
    left, right = role_members
    comparisons = (
        (
            "role-member SHA-256",
            left["role_member_sha256"],
            right["role_member_sha256"],
        ),
        (
            "training-manifest SHA-256",
            left["training_manifest_sha256"],
            right["training_manifest_sha256"],
        ),
        (
            "adapter SHA-256",
            _pair_path_value(left, ("adapter_gguf", "sha256"), label="adapter"),
            _pair_path_value(right, ("adapter_gguf", "sha256"), label="adapter"),
        ),
        (
            "replay-report file SHA-256",
            _pair_path_value(
                left, ("replay_report", "file_sha256"), label="replay report"
            ),
            _pair_path_value(
                right, ("replay_report", "file_sha256"), label="replay report"
            ),
        ),
        (
            "replay-report object SHA-256",
            _pair_path_value(
                left, ("replay_report", "report_sha256"), label="replay report"
            ),
            _pair_path_value(
                right, ("replay_report", "report_sha256"), label="replay report"
            ),
        ),
        (
            "deployment SHA-256",
            left["deployment_sha256"],
            right["deployment_sha256"],
        ),
        (
            "conversion-runtime SHA-256",
            left["conversion_runtime_sha256"],
            right["conversion_runtime_sha256"],
        ),
    )
    for label, left_value, right_value in comparisons:
        if _strict_json_equal(left_value, right_value):
            raise ConversionReviewValidationError(
                f"schema-v2 pair {label} values must be distinct"
            )
    # A shared base GGUF is deliberate and is not an inequality in policy.


def project_schema_v2_pair(
    *,
    policy_bytes: bytes,
    semantic_adversarial_report_bytes: bytes,
    thought_report_bytes: bytes,
    image_build_report_bytes: bytes,
    runtime_manifest_bytes: bytes,
) -> FrozenPairProjection:
    """Replay an exact schema-v2 pair into a forgeable diagnostic projection.

    All five arguments must be exact immutable canonical-pretty JSON bytes.  No
    path, descriptor, network, signature, closure, request, review, or
    publication claim is made.  The returned frozen values are convenient
    local projections only and grant no conversion or downstream authority.
    """
    policy = _parse_pinned_pair_projection_policy(policy_bytes)

    projection = policy.get("schema_v2_replay_projection")
    if type(projection) is not dict:
        raise ConversionReviewValidationError(
            "schema-v2 replay projection policy is not exact"
        )
    false_value = projection.get("report_false_fields")
    if type(false_value) is not list or len(false_value) != 20 or any(
        type(field_name) is not str for field_name in false_value
    ) or len(set(false_value)) != len(false_value):
        raise ConversionReviewValidationError(
            "schema-v2 false-field policy contract drifted"
        )
    false_fields = tuple(false_value)
    if projection.get("per_role_required_digest_replay") != _REPORT_DIGEST_RULES \
            or projection.get("internal_digest_replay") != _INTERNAL_DIGEST_RULES:
        raise ConversionReviewValidationError(
            "schema-v2 internal-digest policy contract drifted"
        )
    if projection.get("role_member_field_sources") != _ROLE_MEMBER_POLICY_SOURCES:
        raise ConversionReviewValidationError(
            "schema-v2 role-member source policy contract drifted"
        )
    if projection.get("cross_role_shared_field_sources") != _SHARED_POLICY_SOURCES:
        raise ConversionReviewValidationError(
            "schema-v2 shared-projection source policy contract drifted"
        )
    if projection.get("shared_projection_must_equal_for_both_policy_roles") \
            is not True:
        raise ConversionReviewValidationError(
            "schema-v2 cross-role shared projection policy drifted"
        )

    image_build = _parse_pair_projection_input(
        image_build_report_bytes, label="conversion image-build report"
    )
    runtime_manifest = _parse_pair_projection_input(
        runtime_manifest_bytes, label="conversion runtime manifest"
    )
    companion_contracts = projection.get("opened_companion_contracts")
    if type(companion_contracts) is not dict:
        raise ConversionReviewValidationError(
            "schema-v2 companion policy contract drifted"
        )
    image_contract = companion_contracts.get(
        "opened_conversion_image_build_report"
    )
    runtime_contract = companion_contracts.get(
        "opened_conversion_runtime_manifest"
    )
    if type(image_contract) is not dict or type(runtime_contract) is not dict:
        raise ConversionReviewValidationError(
            "schema-v2 companion contracts are not exact"
        )
    _require_exact_projection_keys(
        image_build,
        fixed_keys=image_contract.get("required_keys_fixed"),
        false_fields=false_fields,
        label="conversion image-build report",
        exact_key_count=37,
    )
    _require_exact_projection_keys(
        runtime_manifest,
        fixed_keys=runtime_contract.get("required_keys_fixed"),
        false_fields=false_fields,
        label="conversion runtime manifest",
        exact_key_count=30,
    )
    _require_projection_timestamp(
        image_build,
        label="conversion image-build report",
        policy=policy,
    )
    _require_projection_constant_group(
        image_contract,
        "required_constants",
        image_build,
        _OPEN_IMAGE_BUILD_CONSTANT_PATHS,
    )
    _require_projection_constant_group(
        runtime_contract,
        "required_constants",
        runtime_manifest,
        _OPEN_RUNTIME_CONSTANT_PATHS,
    )
    if image_build.get("report_sha256") != self_hashed_object_sha256(
        image_build, "report_sha256"
    ):
        raise ConversionReviewValidationError(
            "conversion image-build report self-digest does not replay"
        )
    if runtime_manifest.get("manifest_sha256") != self_hashed_object_sha256(
        runtime_manifest, "manifest_sha256"
    ):
        raise ConversionReviewValidationError(
            "conversion runtime-manifest self-digest does not replay"
        )

    report_inputs = {
        "semantic_adversarial": semantic_adversarial_report_bytes,
        "thought": thought_report_bytes,
    }
    if policy.get("roles") != list(report_inputs):
        raise ConversionReviewValidationError(
            "schema-v2 pair role order drifted from policy"
        )

    role_results: list[FrozenRoleProjection] = []
    role_members: list[dict[str, Any]] = []
    shared_projections: list[dict[str, Any]] = []
    for role, report_bytes in report_inputs.items():
        report = _parse_pair_projection_input(
            report_bytes, label=f"{role} schema-v2 replay report"
        )
        _require_exact_projection_keys(
            report,
            fixed_keys=projection.get("report_required_keys_fixed"),
            false_fields=false_fields,
            label=f"{role} schema-v2 replay report",
            exact_key_count=40,
        )
        _require_projection_timestamp(
            report,
            label=f"{role} schema-v2 replay report",
            policy=policy,
        )
        _require_projection_constant_group(
            projection,
            "report_required_constants",
            report,
            _REPORT_CONSTANT_PATHS,
        )
        _require_projection_constant_group(
            projection,
            "deployment_constants",
            report,
            _DEPLOYMENT_CONSTANT_PATHS,
        )
        _require_projection_constant_group(
            projection,
            "per_role_required_constants",
            report,
            _PER_ROLE_CONSTANT_PATHS,
        )
        _require_projection_rooted_constants(
            projection,
            {
                "report": report,
                "image_build": image_build,
                "runtime_manifest": runtime_manifest,
            },
        )
        _replay_schema_v2_report_digests(report)
        _require_report_local_equalities(report, role=role)
        embedded = _pair_path_value(
            report,
            ("conversion_runtime", "image_build_report"),
            label=f"{role} embedded image-build report",
        )
        _require_normalized_image_build_projection(
            embedded, image_build, projection
        )
        _require_host_runtime_projection(report)
        _require_report_shared_joins(
            report, role=role, image_build=image_build
        )
        _require_companion_file_joins(
            report,
            role=role,
            image_build=image_build,
            image_build_bytes=image_build_report_bytes,
            runtime_manifest=runtime_manifest,
            runtime_manifest_bytes=runtime_manifest_bytes,
        )
        _require_runtime_source_joins(
            report,
            role=role,
            image_build=image_build,
            runtime_manifest=runtime_manifest,
        )
        member, member_bytes = _derive_role_member(
            report, report_bytes, role=role, policy=policy
        )
        role_members.append(member)
        role_results.append(FrozenRoleProjection(
            role=role,
            role_member_canonical_json=member_bytes,
            role_member_sha256=member["role_member_sha256"],
            replay_report_file_byte_length=len(report_bytes),
            replay_report_file_sha256=hashlib.sha256(report_bytes).hexdigest(),
            replay_report_sha256=report["report_sha256"],
            deployment_sha256=report["deployment_sha256"],
            conversion_runtime_sha256=report["conversion_runtime_sha256"],
        ))
        shared_projection = _derive_partial_shared_projection(report)
        _validate_partial_shared_projection(shared_projection, policy)
        shared_projections.append(shared_projection)

    _require_projection_equality(
        (
            ("semantic_adversarial", shared_projections[0]),
            ("thought", shared_projections[1]),
        ),
        label="cross-role partial shared projection",
    )
    _require_pair_role_inequalities(policy, role_members)
    pair_contract = policy.get("pair_members_digest")
    if pair_contract != {
        "algorithm": "sha256",
        "element_source": (
            "evidence_manifest.roles.<policy_role>.role_member_sha256"
        ),
        "json_type": "array",
        "length": 2,
        "order_source": "policy.roles",
        "serialization": "sha256_compact_sorted_utf8_json",
        "unique_elements_required": True,
    }:
        raise ConversionReviewValidationError(
            "pair-members digest policy contract drifted"
        )
    member_digests = [item.role_member_sha256 for item in role_results]
    if len(set(member_digests)) != 2:
        raise ConversionReviewValidationError(
            "pair role-member SHA-256 values must be distinct"
        )
    pair_members_sha256 = canonical_object_sha256(member_digests)
    return FrozenPairProjection(
        roles=(role_results[0], role_results[1]),
        partial_shared_projection_canonical_json=canonical_json_bytes(
            shared_projections[0]
        ),
        pair_members_sha256=pair_members_sha256,
    )


def project_schema_v2_pair_with_findings(
    *,
    policy_bytes: bytes,
    semantic_adversarial_report_bytes: bytes,
    thought_report_bytes: bytes,
    image_build_report_bytes: bytes,
    runtime_manifest_bytes: bytes,
    semantic_adversarial_findings_bytes: bytes,
    thought_findings_bytes: bytes,
) -> FrozenPairFindingsProjection:
    """Bind one exact replay pair to two caller-declared findings files.

    The pair is always derived internally from all five original byte inputs;
    callers cannot supply a prior projection. Findings checks are schema text,
    not authenticated observations or measured facts. This pure projection
    builds no manifest, request, attestation, decision, result, review, or
    downstream authority, and it intentionally derives no aggregate findings
    digest.
    """
    pair_projection = project_schema_v2_pair(
        policy_bytes=policy_bytes,
        semantic_adversarial_report_bytes=semantic_adversarial_report_bytes,
        thought_report_bytes=thought_report_bytes,
        image_build_report_bytes=image_build_report_bytes,
        runtime_manifest_bytes=runtime_manifest_bytes,
    )

    # Independently replay the pin instead of trusting the earlier dynamic
    # pair-projector call or a value carried by its forgeable return object.
    policy = _parse_pinned_pair_projection_policy(policy_bytes)

    findings_inputs = {
        "semantic_adversarial": semantic_adversarial_findings_bytes,
        "thought": thought_findings_bytes,
    }
    policy_roles = policy.get("roles")
    if type(policy_roles) is not list or policy_roles != list(findings_inputs):
        raise ConversionReviewValidationError(
            "protected-free findings role order drifted from policy"
        )
    role_constraints = policy.get("role_binding_constraints")
    if type(role_constraints) is not dict:
        raise ConversionReviewValidationError(
            "protected-free findings role bindings drifted from policy"
        )
    logical_names = role_constraints.get("findings_logical_name_by_role")
    if type(logical_names) is not dict or set(logical_names) != set(policy_roles):
        raise ConversionReviewValidationError(
            "protected-free findings logical-name map drifted from policy"
        )
    if logical_names != dict(_FINDINGS_LOGICAL_NAME_ITEMS):
        raise ConversionReviewValidationError(
            "protected-free findings logical-name evidence contract drifted"
        )
    ordered_logical_names: list[str] = []
    for role in policy_roles:
        logical_name = logical_names[role]
        if type(logical_name) is not str or not logical_name:
            raise ConversionReviewValidationError(
                "protected-free findings logical-name evidence contract drifted"
            )
        ordered_logical_names.append(logical_name)
    evidence = policy.get("evidence")
    evidence_logical_names = evidence.get("review_findings_logical_names") \
        if type(evidence) is dict else None
    if (
        len(set(ordered_logical_names)) != len(ordered_logical_names)
        or type(evidence_logical_names) is not list
        or ordered_logical_names != evidence_logical_names
    ):
        raise ConversionReviewValidationError(
            "protected-free findings logical-name evidence contract drifted"
        )

    findings_bindings: list[FrozenFindingsBinding] = []
    for role, logical_name in zip(
        policy_roles,
        ordered_logical_names,
        strict=True,
    ):
        findings_bytes = findings_inputs[role]
        findings = _parse_pair_projection_input(
            findings_bytes,
            label=f"{role} protected-free findings",
        )
        validate_schema(
            findings,
            "protected_free_findings",
            policy,
            enclosing_role=role,
        )
        findings_bindings.append(FrozenFindingsBinding(
            role=role,
            logical_name=logical_name,
            file_byte_length=len(findings_bytes),
            file_sha256=hashlib.sha256(findings_bytes).hexdigest(),
            findings_sha256=findings["findings_sha256"],
        ))

    findings_digests = [item.findings_sha256 for item in findings_bindings]
    if len(set(findings_digests)) != len(findings_bindings):
        raise ConversionReviewValidationError(
            "protected-free findings self-digests must be distinct"
        )
    return FrozenPairFindingsProjection(
        pair_projection=pair_projection,
        findings=(findings_bindings[0], findings_bindings[1]),
    )


def project_held_schema_v2_pair(
    *,
    policy_path: str | os.PathLike[str],
    semantic_adversarial_report_path: str | os.PathLike[str],
    thought_report_path: str | os.PathLike[str],
    image_build_report_path: str | os.PathLike[str],
    runtime_manifest_path: str | os.PathLike[str],
) -> FrozenPairProjection:
    """Project sequentially rechecked file snapshots into pair non-authority.

    This holds all five descriptors through projection, but does not establish a
    simultaneous filesystem snapshot, path history, or review authority.
    """
    with ExitStack() as stack:
        policy = stack.enter_context(
            HeldCanonicalJson.open(
                policy_path,
                label="conversion-review policy",
                pretty=True,
                expected_sha256=POLICY_FILE_SHA256,
                max_bytes=_PAIR_PROJECTION_MAX_BYTES,
            )
        )
        semantic_adversarial_report = stack.enter_context(
            HeldCanonicalJson.open(
                semantic_adversarial_report_path,
                label="semantic_adversarial schema-v2 replay report",
                pretty=True,
                max_bytes=_PAIR_PROJECTION_MAX_BYTES,
            )
        )
        thought_report = stack.enter_context(
            HeldCanonicalJson.open(
                thought_report_path,
                label="thought schema-v2 replay report",
                pretty=True,
                max_bytes=_PAIR_PROJECTION_MAX_BYTES,
            )
        )
        image_build_report = stack.enter_context(
            HeldCanonicalJson.open(
                image_build_report_path,
                label="conversion image-build report",
                pretty=True,
                max_bytes=_PAIR_PROJECTION_MAX_BYTES,
            )
        )
        runtime_manifest = stack.enter_context(
            HeldCanonicalJson.open(
                runtime_manifest_path,
                label="conversion runtime manifest",
                pretty=True,
                max_bytes=_PAIR_PROJECTION_MAX_BYTES,
            )
        )
        held_inputs = (
            policy,
            semantic_adversarial_report,
            thought_report,
            image_build_report,
            runtime_manifest,
        )
        file_identities = {
            (item.identity[0], item.identity[1]) for item in held_inputs
        }
        if len(file_identities) != len(held_inputs):
            raise ConversionReviewValidationError(
                "held schema-v2 pair inputs must have distinct device/inode identities"
            )

        result = project_schema_v2_pair(
            policy_bytes=policy.data,
            semantic_adversarial_report_bytes=semantic_adversarial_report.data,
            thought_report_bytes=thought_report.data,
            image_build_report_bytes=image_build_report.data,
            runtime_manifest_bytes=runtime_manifest.data,
        )
        for item in held_inputs:
            item.assert_unchanged()
        return result


def project_held_schema_v2_pair_with_findings(
    *,
    policy_path: str | os.PathLike[str],
    semantic_adversarial_report_path: str | os.PathLike[str],
    thought_report_path: str | os.PathLike[str],
    image_build_report_path: str | os.PathLike[str],
    runtime_manifest_path: str | os.PathLike[str],
    semantic_adversarial_findings_path: str | os.PathLike[str],
    thought_findings_path: str | os.PathLike[str],
) -> FrozenPairFindingsProjection:
    """Project seven held files into bounded, forgeable non-authority.

    All descriptors stay open through the internal pair and findings stages and
    are sequentially rechecked before return. This is not a simultaneous
    filesystem snapshot, complete path history, continuous-immutability claim,
    authentication of findings, or grant of review/downstream authority.
    """
    with ExitStack() as stack:
        open_specs = (
            (
                "policy",
                policy_path,
                "conversion-review policy",
                POLICY_FILE_SHA256,
            ),
            (
                "semantic_adversarial_report",
                semantic_adversarial_report_path,
                "semantic_adversarial schema-v2 replay report",
                None,
            ),
            (
                "thought_report",
                thought_report_path,
                "thought schema-v2 replay report",
                None,
            ),
            (
                "image_build_report",
                image_build_report_path,
                "conversion image-build report",
                None,
            ),
            (
                "runtime_manifest",
                runtime_manifest_path,
                "conversion runtime manifest",
                None,
            ),
            (
                "semantic_adversarial_findings",
                semantic_adversarial_findings_path,
                "semantic_adversarial protected-free findings",
                None,
            ),
            (
                "thought_findings",
                thought_findings_path,
                "thought protected-free findings",
                None,
            ),
        )
        held: dict[str, HeldCanonicalJson] = {}
        for key, path, label, expected_sha256 in open_specs:
            held[key] = stack.enter_context(HeldCanonicalJson.open(
                path,
                label=label,
                pretty=True,
                expected_sha256=expected_sha256,
                max_bytes=_PAIR_PROJECTION_MAX_BYTES,
            ))
        held_inputs = tuple(held[key] for key, *_rest in open_specs)
        file_identities = {
            (item.identity[0], item.identity[1]) for item in held_inputs
        }
        if len(file_identities) != len(held_inputs):
            raise ConversionReviewValidationError(
                "held pair-plus-findings inputs must have distinct "
                "device/inode identities"
            )

        result = project_schema_v2_pair_with_findings(
            policy_bytes=held["policy"].data,
            semantic_adversarial_report_bytes=(
                held["semantic_adversarial_report"].data
            ),
            thought_report_bytes=held["thought_report"].data,
            image_build_report_bytes=held["image_build_report"].data,
            runtime_manifest_bytes=held["runtime_manifest"].data,
            semantic_adversarial_findings_bytes=(
                held["semantic_adversarial_findings"].data
            ),
            thought_findings_bytes=held["thought_findings"].data,
        )
        for item in held_inputs:
            item.assert_unchanged()
        return result


def _require_policy_v1_fail_closed(policy: Mapping[str, Any]) -> None:
    if policy.get("schema_version") != 1 or policy.get("kind") != (
        "english_judge_conversion_provenance_review_policy"
    ):
        raise ConversionReviewValidationError(
            "conversion-review policy identity drifted"
        )
    if policy.get("canonical_git_paths") != _CANONICAL_PATHS:
        raise ConversionReviewValidationError("canonical governance paths drifted")
    activation = policy.get("production_activation")
    if not isinstance(activation, Mapping) or any(
        activation.get(field) is not False
        for field in (
            "nonempty_governance_root_registry_allowed",
            "nonempty_reviewer_root_registry_allowed",
            "positive_conversion_review_allowed",
        )
    ):
        raise ConversionReviewValidationError(
            "V1 production activation must remain explicitly denied"
        )
    acceptance = policy.get("acceptance")
    if not isinstance(acceptance, Mapping) or acceptance.get(
        "current_policy_derivation_enabled"
    ) is not False:
        raise ConversionReviewValidationError(
            "V1 conversion-review derivation must remain disabled"
        )
    review_rule = policy.get("map_value_constraints", {}).get(
        "review_observation"
    )
    if not isinstance(review_rule, Mapping) or review_rule.get(
        "required_value"
    ) is not False:
        raise ConversionReviewValidationError(
            "V1 review observations must remain false"
        )
    evidence = policy.get("evidence")
    if not isinstance(evidence, Mapping) or evidence.get(
        "protected_or_scored_material_allowed"
    ) is not False:
        raise ConversionReviewValidationError(
            "V1 protected/scored input embargo drifted"
        )
    validator = policy.get("validator_constraints")
    if not isinstance(validator, Mapping) or validator.get("source_path") != (
        "scripts/validate_english_judge_conversion_review.py"
    ):
        raise ConversionReviewValidationError("validator source path drifted")


def _require_empty_registry_candidate(
    value: Any,
    *,
    schema_name: str,
    array_field: str,
) -> None:
    """Reject a nonempty V1 registry before inspecting any array member."""
    if type(value) is not dict or type(value.get(array_field)) is not list:
        raise ConversionReviewValidationError(
            f"{schema_name} is not an exact empty-registry candidate"
        )
    if value[array_field]:
        raise ConversionReviewValidationError(
            f"{schema_name}.{array_field} must remain empty under V1"
        )


def _strict_json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values without Python's ``False == 0`` coercion."""
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        return set(left) == set(right) and all(
            _strict_json_equal(left[key], right[key]) for key in left
        )
    if type(left) is list:
        return len(left) == len(right) and all(
            _strict_json_equal(left_item, right_item)
            for left_item, right_item in zip(left, right)
        )
    return bool(left == right)


def _replay_v1_local_empty_chain_state(
    registries: Mapping[str, Any],
    policy: Mapping[str, Any],
) -> dict[str, Any]:
    """Replay V1's exact empty registries from an already-held local snapshot."""
    registry_contract = (
        ("governance_root_registry", "roots"),
        ("reviewer_root_registry", "roots"),
        ("revocation_registry", "revocations"),
        ("acceptance_catalog", "acceptances"),
    )

    # This complete preflight is deliberately separate from schema traversal.
    # A nonempty sequence is rejected without consulting even its first member.
    for schema_name, array_field in registry_contract:
        if schema_name not in registries:
            raise ConversionReviewValidationError(
                f"held local snapshot is missing {schema_name}"
            )
        _require_empty_registry_candidate(
            registries[schema_name],
            schema_name=schema_name,
            array_field=array_field,
        )

    for schema_name, _array_field in registry_contract:
        validate_schema(registries[schema_name], schema_name, policy)

    chain_constraints = policy.get("chain_state_constraints")
    if type(chain_constraints) is not dict:
        raise ConversionReviewValidationError(
            "V1 chain-state constraints are not exact"
        )
    chain_contract = (
        (
            "revocation",
            "revocation_registry",
            "revocations",
            "head_revocation_sha256",
        ),
        (
            "acceptance",
            "acceptance_catalog",
            "acceptances",
            "head_entry_sha256",
        ),
    )
    result: dict[str, Any] = {
        "local_empty_chain_state_replayed": True,
        "governance_root_count": len(
            registries["governance_root_registry"]["roots"]
        ),
        "reviewer_root_count": len(
            registries["reviewer_root_registry"]["roots"]
        ),
        "remote_first_parent_history_validated": False,
        "append_only_history_validated": False,
    }
    for chain_name, schema_name, array_field, head_field in chain_contract:
        constraint = chain_constraints.get(chain_name)
        if type(constraint) is not dict or type(
            constraint.get("empty_state")
        ) is not dict:
            raise ConversionReviewValidationError(
                f"{chain_name} policy empty state is not exact"
            )
        value = registries[schema_name]
        empty_state = constraint["empty_state"]
        if not all(
            key in value and _strict_json_equal(value[key], expected)
            for key, expected in empty_state.items()
        ):
            label = (
                "revocation registry"
                if chain_name == "revocation"
                else "acceptance catalog"
            )
            raise ConversionReviewValidationError(
                f"{label} does not equal the policy empty state"
            )
        result[f"{chain_name}_generation"] = value["generation"]
        result[f"{chain_name}_{head_field}"] = value[head_field]
        result[f"{chain_name}_count"] = len(value[array_field])
    return result


def validate_local_fail_closed_state(
    repo_root: str | os.PathLike[str] = REPO_ROOT,
) -> dict[str, Any]:
    """Validate exact local policy bytes and all four empty governance files."""
    try:
        supplied_root = Path(os.path.abspath(os.fspath(repo_root)))
        resolved_root = supplied_root.resolve(strict=False)
        root_is_directory = supplied_root.is_dir()
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise ConversionReviewValidationError(
            f"repository root cannot be validated: {exc}"
        ) from exc
    if resolved_root != supplied_root:
        raise ConversionReviewValidationError(
            "repository root must not traverse a symlink"
        )
    if not root_is_directory:
        raise ConversionReviewValidationError("repository root must be a directory")

    with ExitStack() as stack:
        policy_file = stack.enter_context(
            HeldCanonicalJson.open(
                supplied_root / POLICY_RELATIVE_PATH,
                label="conversion-review policy",
                expected_sha256=POLICY_FILE_SHA256,
            )
        )
        if not isinstance(policy_file.value, Mapping):
            raise ConversionReviewValidationError(
                "conversion-review policy must be an object"
            )
        policy = policy_file.value
        _require_policy_v1_fail_closed(policy)

        held: dict[str, HeldCanonicalJson] = {"policy": policy_file}
        for logical_name, relative in _CANONICAL_PATHS.items():
            if logical_name == "policy":
                continue
            held[logical_name] = stack.enter_context(
                HeldCanonicalJson.open(
                    supplied_root / relative,
                    label=logical_name.replace("_", " "),
                )
            )

        empty_chain_state = _replay_v1_local_empty_chain_state(
            {
                name: item.value
                for name, item in held.items()
                if name != "policy"
            },
            policy,
        )

        for item in held.values():
            item.assert_unchanged()

        protected_fields = policy["schemas"]["false_protected_input_flags"]
        authority_fields = policy["schemas"]["false_authority_flags"]
        observation_fields = policy["schemas"]["review_observation"]
        roles = policy["roles"]
        return {
            "schema": POSTURE_SCHEMA,
            "schema_version": 1,
            "non_authoritative": True,
            "local_fail_closed_posture_validated": True,
            "policy_file_sha256": policy_file.sha256,
            "governance_files": {
                name: {
                    "byte_length": len(item.data),
                    "sha256": item.sha256,
                }
                for name, item in sorted(held.items())
                if name != "policy"
            },
            **empty_chain_state,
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
            "review_observations": {
                role: {field: False for field in observation_fields}
                for role in roles
            },
            "protected_input_flags": {
                field: False for field in protected_fields
            },
            "authority_flags": {field: False for field in authority_fields},
        }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--repo-root", default=str(REPO_ROOT))
    parser.add_argument(
        "--operation",
        choices=("local-posture", *_UNSUPPORTED_OPERATIONS),
        default="local-posture",
    )
    return parser


def _preparse_unsupported_operation(argv: Sequence[str]) -> str | None:
    """Freeze the first unsupported selector before parsing any later token."""
    index = 0
    while index < len(argv):
        argument = argv[index]
        operation: str | None = None
        if type(argument) is str and argument == "--operation":
            if index + 1 < len(argv) \
                    and type(argv[index + 1]) is str \
                    and not argv[index + 1].startswith("-"):
                operation = argv[index + 1]
                index += 1
        elif type(argument) is str and argument.startswith("--operation="):
            operation = argument.removeprefix("--operation=")
        if operation in _UNSUPPORTED_OPERATIONS:
            return operation
        index += 1
    return None


def _emit_false_posture(exc: ConversionReviewValidationError) -> int:
    print(json.dumps(
        {
            "schema": POSTURE_SCHEMA,
            "schema_version": 1,
            "non_authoritative": True,
            "local_fail_closed_posture_validated": False,
            "governance_acceptance_validation_supported": False,
            "request_validation_supported": False,
            "fresh_remote_validation_supported": False,
            "ptrace_runtime_validation_supported": False,
            "positive_conversion_review_supported": False,
            "review_attestation_validation_supported": False,
            "pair_decision_validation_supported": False,
            "pair_result_validation_supported": False,
            "conversion_provenance_reviewed": False,
            "independent_review_completed": False,
            "error": str(exc),
        },
        indent=2,
        sort_keys=True,
    ))
    return 2


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = tuple(sys.argv[1:] if argv is None else argv)
    early_operation = _preparse_unsupported_operation(raw_argv)
    if early_operation is not None:
        try:
            reject_unsupported_operation(early_operation)
        except ConversionReviewValidationError as exc:
            return _emit_false_posture(exc)
        raise AssertionError("unsupported operation returned unexpectedly")

    parser = build_arg_parser()
    args = parser.parse_args(raw_argv)
    try:
        if args.operation != "local-posture":
            reject_unsupported_operation(args.operation)
        result = validate_local_fail_closed_state(args.repo_root)
    except ConversionReviewValidationError as exc:
        return _emit_false_posture(exc)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
