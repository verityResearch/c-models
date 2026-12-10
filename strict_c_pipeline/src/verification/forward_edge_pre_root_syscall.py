"""Pinned, non-authoritative policy for the marked pre-root syscall sequence.

The registry artifact is independent of any current observation.  This module
loads and validates it before a live run, then compares one normalized 197-row
observation to the pinned sequence.  Raw transcripts and root-to-protected
zero-event evidence deliberately remain outside the stable policy digest.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import threading
from types import MappingProxyType
from typing import Any, Mapping, NoReturn
import weakref

from .forward_edge_live_object_policy import (
    LiveObjectPolicy,
    PHASE1D4_SAFE_FIXTURE_POLICY_NAME,
    PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_POLICY_NAME,
    PHASE1D5_EAGER_SAFE_FIXTURE_POLICY_NAME,
    make_phase1d4_safe_fixture_live_object_policy,
    make_phase1d5_confined_eager_safe_fixture_live_object_policy,
    make_phase1d5_eager_safe_fixture_live_object_policy,
)
from .forward_edge_ordered_startup import (
    OrderedStartupPolicy,
    make_phase1d5_confined_eager_safe_fixture_ordered_startup_policy,
    make_phase1d5_eager_safe_fixture_ordered_startup_policy,
    make_phase1d5_safe_fixture_ordered_startup_policy,
)


SCHEMA_VERSION = 1
BACKEND = "marked-pre-root-syscall-policy-x86_64-v1"
POLICY_NAME = "phase1d5-safe-fixture-pre-root-syscalls-v1"
EAGER_POLICY_NAME = "phase1d5-eager-safe-fixture-pre-root-syscalls-v1"
POLICY_SHA256 = "e54c1273ff830c48ded1be6188b97ec302d4df969bc48886946f577155540a59"
EAGER_POLICY_SHA256 = (
    "aabc8de01bf4d807461be7287b2b7139adf488978062a508a0d7a905ce029721"
)
CONFINED_EAGER_POLICY_NAME = (
    "phase1d5-confined-eager-safe-fixture-pre-root-syscalls-v1"
)
CONFINED_EAGER_POLICY_SHA256 = (
    "bb6d4b189a7a4b52992644bd403f6a8cdd15a2bce7d08c4a5e816c2bc7e18afb"
)
NORMALIZED_SEQUENCE_SHA256 = (
    "3ada987f6c09d9949b49a67c6e3d4f5661d9b9ee655c9bd18ae22fcebe73c6a1"
)
CONFINED_EAGER_NORMALIZED_SEQUENCE_SHA256 = (
    "48cb32cce74dbd339dfcba29045925a6f120025f2fd5a5b2e07c3a964641fced"
)
TRACE_ALL_LAUNCHER_SHA256 = (
    "440748fe4f8e9e9637723a913a3c52372df83b6d2369077f5c0d5f6d433168e8"
)
PROTECTED_START_RIP = 0x515701
RETURNING_SYSCALLS = 197
TRACE_OPTIONS = 0x1000FF
TRACE_TAG = 0x0D8E
AUDIT_ARCH = 0xC000003E
_ARTIFACT = Path(__file__).with_name("forward_edge_pre_root_syscall_policy.json")
_EAGER_ARTIFACT = Path(__file__).with_name(
    "forward_edge_pre_root_syscall_eager_policy.json"
)
_CONFINED_EAGER_ARTIFACT = Path(__file__).with_name(
    "forward_edge_pre_root_syscall_confined_eager_policy.json"
)
_DOMAIN = b"c-models-pre-root-syscall-policy-v1\0"
_TOKEN = object()
_UINT64_MAX = (1 << 64) - 1
_MAX_ARTIFACT_BYTES = 1024 * 1024
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_MAPPING_PROXY_TYPE = type(MappingProxyType({}))
_MINT_REGISTRY_LOCK = threading.Lock()
_MINT_REGISTRY: dict[
    int,
    tuple[weakref.ReferenceType[object], str, object],
] = {}


class PreRootSyscallPolicyError(RuntimeError):
    """The pinned policy or an observed sequence failed closed."""


def _release_mint(key: int, observed: weakref.ReferenceType[object]) -> None:
    with _MINT_REGISTRY_LOCK:
        retained = _MINT_REGISTRY.get(key)
        if retained is not None and retained[0] is observed:
            del _MINT_REGISTRY[key]


def _retain_mint(instance: object, policy_sha256: str) -> object:
    witness = object()
    key = id(instance)
    observed = weakref.ref(
        instance,
        lambda reference, retained_key=key: _release_mint(
            retained_key, reference
        ),
    )
    with _MINT_REGISTRY_LOCK:
        if key in _MINT_REGISTRY:
            raise PreRootSyscallPolicyError(
                "pre-root policy mint identity collided"
            )
        _MINT_REGISTRY[key] = (observed, policy_sha256, witness)
    return witness


def _mint_is_current(
    instance: object,
    policy_sha256: object,
    witness: object,
) -> bool:
    with _MINT_REGISTRY_LOCK:
        retained = _MINT_REGISTRY.get(id(instance))
        return bool(
            retained is not None
            and retained[0]() is instance
            and type(policy_sha256) is str
            and retained[1] == policy_sha256
            and retained[2] is witness
        )


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")


def _reject_duplicate_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise PreRootSyscallPolicyError(
                f"pre-root policy artifact has duplicate JSON key {key!r}"
            )
        result[key] = value
    return result


def _reject_json_constant(value: str) -> NoReturn:
    raise PreRootSyscallPolicyError(
        f"pre-root policy artifact has non-finite JSON value {value}"
    )


def _read_artifact_bytes(path: Path) -> bytes:
    """Read one descriptor-pinned regular artifact with a hard size bound."""
    nofollow = getattr(os, "O_NOFOLLOW", None)
    if type(nofollow) is not int or nofollow == 0:
        raise PreRootSyscallPolicyError(
            "pre-root policy artifact no-follow support is unavailable"
        )
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | nofollow
        | getattr(os, "O_NONBLOCK", 0)
    )
    descriptor = -1
    try:
        descriptor = os.open(path, flags)
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or not 1 <= before.st_size <= _MAX_ARTIFACT_BYTES
        ):
            raise PreRootSyscallPolicyError(
                "pre-root policy artifact is not one bounded regular file"
            )
        chunks: list[bytes] = []
        remaining = before.st_size + 1
        while remaining:
            chunk = os.read(descriptor, min(64 * 1024, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
        after = os.fstat(descriptor)
        identity_before = (
            before.st_dev,
            before.st_ino,
            before.st_mode,
            before.st_size,
            before.st_mtime_ns,
            before.st_ctime_ns,
        )
        identity_after = (
            after.st_dev,
            after.st_ino,
            after.st_mode,
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        )
        if (
            identity_after != identity_before
            or len(raw) != before.st_size
            or len(raw) > _MAX_ARTIFACT_BYTES
        ):
            raise PreRootSyscallPolicyError(
                "pre-root policy artifact changed during descriptor read"
            )
        return raw
    except OSError as exc:
        raise PreRootSyscallPolicyError(
            "pre-root policy artifact is unavailable"
        ) from exc
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _load_artifact_document(path: Path) -> object:
    try:
        text = _read_artifact_bytes(path).decode("ascii", "strict")
        return json.loads(
            text,
            object_pairs_hook=_reject_duplicate_pairs,
            parse_constant=_reject_json_constant,
        )
    except PreRootSyscallPolicyError:
        raise
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise PreRootSyscallPolicyError(
            "pre-root policy artifact is unavailable"
        ) from exc


def _digest(value: object, label: str) -> str:
    if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
        raise PreRootSyscallPolicyError(f"{label} is not lowercase SHA-256")
    return value


def _uint64(value: object, label: str, *, positive: bool = False) -> int:
    minimum = 1 if positive else 0
    if type(value) is not int or not minimum <= value <= _UINT64_MAX:
        raise PreRootSyscallPolicyError(f"{label} is not uint64")
    return value


@dataclass(frozen=True, slots=True)
class PreRootSyscallRule:
    """One stable object-relative expected syscall and return class."""

    ordinal: int
    object_index: int
    object_path: str
    object_sha256: str
    object_size: int
    syscall_instruction_file_offset: int
    syscall_instruction_virtual_address: int
    post_instruction_virtual_address: int
    syscall_number: int
    expected_errno: int | None
    return_class: str

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        if type(self.ordinal) is not int or not 0 <= self.ordinal < RETURNING_SYSCALLS:
            raise PreRootSyscallPolicyError("pre-root rule ordinal is invalid")
        if type(self.object_index) is not int or self.object_index < 0:
            raise PreRootSyscallPolicyError("pre-root rule object index is invalid")
        if (
            type(self.object_path) is not str
            or not self.object_path.startswith("/")
            or "\0" in self.object_path
        ):
            raise PreRootSyscallPolicyError("pre-root rule object path is invalid")
        _digest(self.object_sha256, "pre-root rule object digest")
        _uint64(self.object_size, "pre-root rule object size", positive=True)
        _uint64(
            self.syscall_instruction_file_offset,
            "pre-root rule instruction file offset",
        )
        _uint64(
            self.syscall_instruction_virtual_address,
            "pre-root rule instruction virtual address",
        )
        _uint64(
            self.post_instruction_virtual_address,
            "pre-root rule post-instruction virtual address",
            positive=True,
        )
        if (
            self.post_instruction_virtual_address
            != self.syscall_instruction_virtual_address + 2
        ):
            raise PreRootSyscallPolicyError("pre-root rule is not a two-byte syscall")
        if (
            type(self.syscall_number) is not int
            or not 0 <= self.syscall_number <= (1 << 31) - 1
        ):
            raise PreRootSyscallPolicyError("pre-root rule syscall number is invalid")
        if self.return_class not in {"success", "errno"}:
            raise PreRootSyscallPolicyError("pre-root rule return class is invalid")
        if (
            self.return_class == "success"
            and self.expected_errno is not None
        ) or (
            self.return_class == "errno"
            and (
                type(self.expected_errno) is not int
                or not 1 <= self.expected_errno <= 4095
            )
        ):
            raise PreRootSyscallPolicyError("pre-root rule errno differs from class")

    def policy_payload(self) -> dict[str, object]:
        self._validate()
        return {
            "expected_errno": self.expected_errno,
            "object_index": self.object_index,
            "object_path": self.object_path,
            "object_sha256": self.object_sha256,
            "object_size": self.object_size,
            "ordinal": self.ordinal,
            "post_instruction_virtual_address": (
                self.post_instruction_virtual_address
            ),
            "return_class": self.return_class,
            "syscall_instruction_file_offset": (
                self.syscall_instruction_file_offset
            ),
            "syscall_instruction_virtual_address": (
                self.syscall_instruction_virtual_address
            ),
            "syscall_number": self.syscall_number,
        }

    def observation_payload(self) -> dict[str, object]:
        payload = self.policy_payload()
        del payload["object_size"]
        return payload


def _registry_inputs(
    metadata: Mapping[str, object],
) -> tuple[str, LiveObjectPolicy, OrderedStartupPolicy]:
    """Resolve only the three exact registry profiles from sealed metadata."""
    name = metadata.get("name")
    if name == POLICY_NAME:
        return (
            POLICY_SHA256,
            make_phase1d4_safe_fixture_live_object_policy(),
            make_phase1d5_safe_fixture_ordered_startup_policy(),
        )
    if name == EAGER_POLICY_NAME:
        return (
            EAGER_POLICY_SHA256,
            make_phase1d5_eager_safe_fixture_live_object_policy(),
            make_phase1d5_eager_safe_fixture_ordered_startup_policy(),
        )
    if name == CONFINED_EAGER_POLICY_NAME:
        return (
            CONFINED_EAGER_POLICY_SHA256,
            make_phase1d5_confined_eager_safe_fixture_live_object_policy(),
            make_phase1d5_confined_eager_safe_fixture_ordered_startup_policy(),
        )
    raise PreRootSyscallPolicyError("pre-root policy profile is unknown")


@dataclass(frozen=True, slots=True, weakref_slot=True, init=False)
class PreRootSyscallPolicy:
    """Immutable registry policy; never verifier or rollout authority."""

    metadata: Mapping[str, object]
    rules: tuple[PreRootSyscallRule, ...]
    policy_sha256: str
    non_authoritative: bool
    verifier_authority: bool
    rollout_authority: bool
    _minted_policy_sha256: str = field(repr=False, compare=False)
    _mint_witness: object = field(repr=False, compare=False)
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        metadata: dict[str, object],
        rules: tuple[PreRootSyscallRule, ...],
        policy_sha256: str,
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("PreRootSyscallPolicy is registry-minted")
        frozen_metadata = dict(metadata)
        transition = frozen_metadata.get("seccomp_filter_transition")
        if type(transition) is list:
            frozen_metadata["seccomp_filter_transition"] = tuple(transition)
        object.__setattr__(self, "metadata", MappingProxyType(frozen_metadata))
        object.__setattr__(self, "rules", rules)
        object.__setattr__(self, "policy_sha256", policy_sha256)
        object.__setattr__(self, "non_authoritative", True)
        object.__setattr__(self, "verifier_authority", False)
        object.__setattr__(self, "rollout_authority", False)
        object.__setattr__(self, "_minted_policy_sha256", policy_sha256)
        object.__setattr__(self, "_provenance", token)
        object.__setattr__(
            self, "_mint_witness", _retain_mint(self, policy_sha256)
        )
        self._validate()

    def payload(self) -> dict[str, object]:
        self._validate()
        return self._payload_unchecked()

    def _payload_unchecked(self) -> dict[str, object]:
        metadata = dict(self.metadata)
        metadata["seccomp_filter_transition"] = list(
            metadata["seccomp_filter_transition"]
        )
        return {
            **metadata,
            "rules": [rule.policy_payload() for rule in self.rules],
        }

    def _payload_bytes_unchecked(self) -> bytes:
        return _canonical_bytes(self._payload_unchecked())

    def _validate(self, *, check_digest: bool = True) -> None:
        try:
            valid = (
                type(self) is PreRootSyscallPolicy
                and self._provenance is _TOKEN
                and self.policy_sha256 == self._minted_policy_sha256
                and _mint_is_current(
                    self, self.policy_sha256, self._mint_witness
                )
                and type(self.metadata) is _MAPPING_PROXY_TYPE
                and type(self.rules) is tuple
                and len(self.rules) == RETURNING_SYSCALLS
                and all(type(rule) is PreRootSyscallRule for rule in self.rules)
                and tuple(rule.ordinal for rule in self.rules)
                == tuple(range(RETURNING_SYSCALLS))
                and self.non_authoritative is True
                and self.verifier_authority is False
                and self.rollout_authority is False
            )
            if valid:
                for rule in self.rules:
                    rule._validate()
                expected_policy_sha256, live_policy, ordered_policy = (
                    _registry_inputs(self.metadata)
                )
                _validate_registry_binding(
                    dict(self.metadata),
                    self.rules,
                    live_policy,
                    ordered_policy,
                )
            if valid and check_digest:
                valid = (
                    self.policy_sha256 == expected_policy_sha256
                    and hashlib.sha256(
                        _DOMAIN + self._payload_bytes_unchecked()
                    ).hexdigest()
                    == self.policy_sha256
                )
        except (AttributeError, PreRootSyscallPolicyError, TypeError, ValueError):
            valid = False
        if not valid:
            raise PreRootSyscallPolicyError("pre-root policy state seal changed")

    def payload_bytes(self) -> bytes:
        self._validate()
        return self._payload_bytes_unchecked()

    def compare_observation(
        self,
        rows: object,
        sequence_sha256: object,
        *,
        raw_transcript_sha256: object,
        phase_contract_sha256: object,
    ) -> str:
        """Fail closed unless one live normalized sequence exactly matches."""
        self._validate()
        _digest(sequence_sha256, "observed pre-root sequence digest")
        raw_digest = _digest(
            raw_transcript_sha256, "observed raw transcript digest"
        )
        phase_digest = _digest(
            phase_contract_sha256, "observed phase contract digest"
        )
        expected = [rule.observation_payload() for rule in self.rules]
        if (
            type(rows) is not list
            or rows != expected
            or hashlib.sha256(_canonical_bytes(rows)).hexdigest()
            != sequence_sha256
            or sequence_sha256 != self.metadata["normalized_sequence_sha256"]
        ):
            raise PreRootSyscallPolicyError(
                "observed pre-root syscall sequence differs from policy"
            )
        return hashlib.sha256(
            b"c-models-pre-root-syscall-policy-match-v1\0"
            + self.policy_sha256.encode("ascii")
            + sequence_sha256.encode("ascii")
            + raw_digest.encode("ascii")
            + phase_digest.encode("ascii")
        ).hexdigest()

    def compare_current_run_observation(
        self,
        rows: object,
        sequence_sha256: object,
        *,
        raw_transcript_sha256: object,
        binding_context_sha256: object,
    ) -> str:
        """Bind one exact pre-root match captured before this run resumes root."""
        self._validate()
        _digest(sequence_sha256, "current-run pre-root sequence digest")
        raw_digest = _digest(
            raw_transcript_sha256, "current-run raw transcript digest"
        )
        context_digest = _digest(
            binding_context_sha256, "current-run binding context digest"
        )
        expected = [rule.observation_payload() for rule in self.rules]
        if (
            type(rows) is not list
            or rows != expected
            or hashlib.sha256(_canonical_bytes(rows)).hexdigest()
            != sequence_sha256
            or sequence_sha256 != self.metadata["normalized_sequence_sha256"]
        ):
            raise PreRootSyscallPolicyError(
                "current-run pre-root syscall sequence differs from policy"
            )
        return hashlib.sha256(
            b"c-models-current-run-pre-root-syscall-policy-match-v1\0"
            + self.policy_sha256.encode("ascii")
            + sequence_sha256.encode("ascii")
            + raw_digest.encode("ascii")
            + context_digest.encode("ascii")
        ).hexdigest()

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("PreRootSyscallPolicy cannot be serialized as authority")


def _validate_registry_binding(
    metadata: Mapping[str, Any],
    rules: tuple[PreRootSyscallRule, ...],
    live_policy: LiveObjectPolicy,
    ordered_policy: OrderedStartupPolicy,
) -> None:
    live_policy.canonical_bytes()
    ordered_policy.canonical_bytes()
    if (
        ordered_policy.live_object_policy_sha256
        != live_policy.policy_sha256
        or ordered_policy.environment_sha256
        != live_policy.loader_policy.environment_sha256
        or ordered_policy.loader_policy_sha256
        != live_policy.loader_policy.digest()
        or ordered_policy.closure_sha256
        != live_policy.expected_closure_sha256
    ):
        raise PreRootSyscallPolicyError(
            "pre-root ordered-startup profile differs from live policy"
        )
    manifest = live_policy.manifest
    if live_policy.name == PHASE1D4_SAFE_FIXTURE_POLICY_NAME:
        expected_name = POLICY_NAME
        expected_sequence_sha256 = NORMALIZED_SEQUENCE_SHA256
    elif live_policy.name == PHASE1D5_EAGER_SAFE_FIXTURE_POLICY_NAME:
        expected_name = EAGER_POLICY_NAME
        expected_sequence_sha256 = NORMALIZED_SEQUENCE_SHA256
    elif live_policy.name == PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_POLICY_NAME:
        expected_name = CONFINED_EAGER_POLICY_NAME
        expected_sequence_sha256 = CONFINED_EAGER_NORMALIZED_SEQUENCE_SHA256
    else:
        raise PreRootSyscallPolicyError(
            "pre-root live-object policy profile is unknown"
        )
    expected_metadata = {
        "audit_arch": AUDIT_ARCH,
        "backend": BACKEND,
        "elf_sha256": manifest.objects[0].sha256,
        "image_sha256": live_policy.image_sha256,
        "kernel_policy_sha256": live_policy.expected_kernel_policy_sha256,
        "live_object_policy_sha256": live_policy.policy_sha256,
        "loader_policy_sha256": live_policy.loader_policy.digest(),
        "name": expected_name,
        "non_authoritative": True,
        "normalized_sequence_sha256": expected_sequence_sha256,
        "object_closure_sha256": live_policy.expected_closure_sha256,
        "object_manifest_sha256": manifest.digest(),
        "ordered_startup_policy_sha256": ordered_policy.policy_sha256,
        "outer_seccomp_profile": "docker-unconfined+self-installed-allow-all-v1",
        "pre_root_returning_syscall_count": RETURNING_SYSCALLS,
        "protected_start_rip": PROTECTED_START_RIP,
        "ptrace_options": TRACE_OPTIONS,
        "root_entry_rip": ordered_policy.root_entry_rip,
        "root_return_rip": ordered_policy.root_return_rip,
        "rollout_authority": False,
        "schema_version": SCHEMA_VERSION,
        "seccomp_filter_transition": (0, 1, 2),
        "trace_all_launcher_sha256": TRACE_ALL_LAUNCHER_SHA256,
        "trace_tag": TRACE_TAG,
        "verifier_authority": False,
    }
    if set(metadata) != set(expected_metadata) or any(
        metadata.get(key) != value for key, value in expected_metadata.items()
    ):
        raise PreRootSyscallPolicyError("pre-root registry metadata differs")
    _digest(metadata["normalized_sequence_sha256"], "normalized sequence digest")
    _digest(metadata["trace_all_launcher_sha256"], "trace-all launcher digest")
    _uint64(metadata["protected_start_rip"], "protected start RIP", positive=True)
    for rule in rules:
        if rule.object_index >= len(manifest.objects):
            raise PreRootSyscallPolicyError("pre-root rule object index is out of range")
        planned = manifest.objects[rule.object_index]
        if (
            rule.object_path != planned.canonical_path
            or rule.object_sha256 != planned.sha256
            or rule.object_size != planned.size
            or sum(
                segment.file_offset <= rule.syscall_instruction_file_offset
                and rule.syscall_instruction_file_offset + 2
                <= segment.file_offset + segment.file_size
                and rule.syscall_instruction_virtual_address
                == segment.virtual_address
                + rule.syscall_instruction_file_offset
                - segment.file_offset
                for segment in planned.executable_segments
            ) != 1
        ):
            raise PreRootSyscallPolicyError("pre-root rule differs from manifest")
    observed = [rule.observation_payload() for rule in rules]
    if hashlib.sha256(_canonical_bytes(observed)).hexdigest() != metadata[
        "normalized_sequence_sha256"
    ]:
        raise PreRootSyscallPolicyError("pre-root registry sequence digest differs")


def _mint_full_artifact_policy(
    document: object,
    *,
    expected_name: str,
) -> PreRootSyscallPolicy:
    """Validate and mint one full metadata-plus-rules policy document."""
    if (
        type(document) is not dict
        or set(document) != {"policy", "policy_sha256"}
        or type(document.get("policy")) is not dict
    ):
        raise PreRootSyscallPolicyError("pre-root policy artifact shape differs")
    payload = document["policy"]
    raw_rules = payload.get("rules")
    if type(raw_rules) is not list or len(raw_rules) != RETURNING_SYSCALLS:
        raise PreRootSyscallPolicyError("pre-root policy rule table is incomplete")
    try:
        rules = tuple(PreRootSyscallRule(**row) for row in raw_rules)
    except (TypeError, PreRootSyscallPolicyError) as exc:
        raise PreRootSyscallPolicyError("pre-root policy rule table is malformed") from exc
    metadata = {key: value for key, value in payload.items() if key != "rules"}
    if type(metadata.get("seccomp_filter_transition")) is list:
        metadata["seccomp_filter_transition"] = tuple(
            metadata["seccomp_filter_transition"]
        )
    if metadata.get("name") != expected_name:
        raise PreRootSyscallPolicyError(
            "pre-root policy artifact profile differs"
        )
    expected_policy_sha256, live_policy, ordered_policy = _registry_inputs(
        metadata
    )
    _validate_registry_binding(metadata, rules, live_policy, ordered_policy)
    policy_sha256 = _digest(document["policy_sha256"], "pre-root policy digest")
    if (
        policy_sha256 != expected_policy_sha256
        or hashlib.sha256(_DOMAIN + _canonical_bytes(payload)).hexdigest()
        != policy_sha256
    ):
        raise PreRootSyscallPolicyError("pre-root policy artifact digest differs")
    return PreRootSyscallPolicy(
        _TOKEN, metadata=metadata, rules=rules, policy_sha256=policy_sha256
    )


def load_phase1d5_pre_root_syscall_policy() -> PreRootSyscallPolicy:
    """Load the historical committed pre-root policy artifact."""
    return _mint_full_artifact_policy(
        _load_artifact_document(_ARTIFACT),
        expected_name=POLICY_NAME,
    )


def load_phase1d5_eager_pre_root_syscall_policy() -> PreRootSyscallPolicy:
    """Load eager metadata plus the exact descriptor-pinned shared rule table."""
    document = _load_artifact_document(_EAGER_ARTIFACT)
    if (
        type(document) is not dict
        or set(document)
        != {"policy_metadata", "policy_sha256", "rules_source_policy_sha256"}
        or type(document.get("policy_metadata")) is not dict
    ):
        raise PreRootSyscallPolicyError(
            "eager pre-root policy artifact shape differs"
        )
    source = load_phase1d5_pre_root_syscall_policy()
    if document["rules_source_policy_sha256"] != source.policy_sha256:
        raise PreRootSyscallPolicyError(
            "eager pre-root rule source differs from historical pin"
        )
    metadata = dict(document["policy_metadata"])
    if type(metadata.get("seccomp_filter_transition")) is list:
        metadata["seccomp_filter_transition"] = tuple(
            metadata["seccomp_filter_transition"]
        )
    expected_policy_sha256, live_policy, ordered_policy = _registry_inputs(
        metadata
    )
    if metadata.get("name") != EAGER_POLICY_NAME:
        raise PreRootSyscallPolicyError(
            "eager pre-root policy artifact profile differs"
        )
    _validate_registry_binding(metadata, source.rules, live_policy, ordered_policy)
    payload = {
        **metadata,
        "seccomp_filter_transition": list(
            metadata["seccomp_filter_transition"]
        ),
        "rules": [rule.policy_payload() for rule in source.rules],
    }
    policy_sha256 = _digest(
        document["policy_sha256"], "eager pre-root policy digest"
    )
    if (
        policy_sha256 != expected_policy_sha256
        or hashlib.sha256(_DOMAIN + _canonical_bytes(payload)).hexdigest()
        != policy_sha256
    ):
        raise PreRootSyscallPolicyError(
            "eager pre-root policy artifact digest differs"
        )
    return PreRootSyscallPolicy(
        _TOKEN,
        metadata=metadata,
        rules=source.rules,
        policy_sha256=policy_sha256,
    )


def load_phase1d5_confined_eager_pre_root_syscall_policy(
) -> PreRootSyscallPolicy:
    """Load the independently calibrated confined-eager full rule table."""
    return _mint_full_artifact_policy(
        _load_artifact_document(_CONFINED_EAGER_ARTIFACT),
        expected_name=CONFINED_EAGER_POLICY_NAME,
    )
