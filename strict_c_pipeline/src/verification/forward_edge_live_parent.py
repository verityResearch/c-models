"""Pure contracts for the default-off forward-edge live parent.

Phase 1C binds held-ELF, launcher, code-map, trusted-entry, and stopped-tracee
evidence. Phase 1D4 optionally binds the provenance-minted object policy and
the pure runtime-object seal to that exact snapshot. This module does not
collect ``/proc`` state, own a pidfd, call ptrace, execute candidate code, or
grant verifier authority; those remain trusted-parent obligations.

This module is an API-discipline boundary for that trusted Python parent. Its
module-private minting token prevents accidental construction through public
constructors; it is not opaque to hostile Python already executing in-process.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import json
import os
import re
import stat
from typing import Callable, NamedTuple, NoReturn

from .forward_edge_disassembly import ExecutableSegment
from .forward_edge_live_object_policy import LiveObjectPolicy
from .forward_edge_object_closure import LoaderResolutionPolicy
from .forward_edge_ordered_startup import (
    MainEntryAnchor,
    OrderedStartupError,
    OrderedStartupPolicy,
    OrderedStartupTransition,
    validate_ordered_startup_evidence,
)
from .forward_edge_runtime_object_bijection import (
    RuntimeObjectSeal,
    RuntimeWritableFd,
    validate_runtime_object_bijection,
)
from .forward_edge_tool_runner import HeldFinalElf, SnapshotIdentity, ToolRunnerError
from .forward_edge_trace_model import (
    BACKEND,
    MAX_INDIRECT_SITES,
    MAX_INDIRECT_TARGETS,
    MAX_TARGETS_PER_SITE,
    MAX_TOTAL_INDIRECT_TARGETS,
    TraceBlock,
    TraceEntry,
    TraceStep,
    TraceVerdict,
    trace_blocks_from_manifest,
    validate_trace,
)


_MAX_MAPS_BYTES = 1024 * 1024
_MAX_MAPS = 4096
_MAX_FDS = 4096
_MAX_THREADS = 256
_MAX_PATH_BYTES = 4096
_MAX_FD_TEXT_BYTES = 1024 * 1024
_MAX_TRUSTED_EXEC_BYTES = 16 * 1024 * 1024
_MAX_HELD_ELF_BYTES = 64 * 1024 * 1024
_MAX_PLAN_BYTES = 64 * 1024 * 1024
_MAX_ATTESTED_BYTES = 64 * 1024 * 1024
_MAX_ATTESTED_INSTRUCTIONS = 4_000_000
_MAX_SNAPSHOT_BYTES = 16 * 1024 * 1024
_MAX_ENVIRONMENT_BYTES = 4096
_MAX_ENVIRONMENT_ENTRIES = 64
_MAX_EXECUTABLE_SEGMENTS = 32
_MAX_CODE_INSTRUCTIONS = 100_000
_MAX_BLOCKS = 100_000
_MAX_SUPPLEMENTARY_GROUPS = 256
_DEFAULT_RUNTIME_APP_PATH = "/sbx/app"
_UINT64_MAX = (1 << 64) - 1
_UINT32_MAX = (1 << 32) - 1
_PROVENANCE_TOKEN = object()
_MAP_RE = re.compile(
    r"^([0-9A-Fa-f]+)-([0-9A-Fa-f]+)\s+"
    r"([r-][w-][x-][ps])\s+([0-9A-Fa-f]+)\s+"
    r"([0-9A-Fa-f]+:[0-9A-Fa-f]+)\s+(\d+)"
    r"(?:\s+(.*))?$"
)
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_ENVIRONMENT_NAME_RE = re.compile(r"[A-Z_][A-Z0-9_]*\Z")
_DEVICE_RE = re.compile(r"[0-9a-f]{2,16}:[0-9a-f]{2,16}\Z")
_PROC_MEM_RE = re.compile(
    r"^/proc/(?:self|thread-self|\d+)/(?:task/\d+/)?mem(?:\s|$)"
)
_ALLOWED_X86_KERNEL_EXEC_MAPS = frozenset(("[vdso]", "[vsyscall]"))
_KNOWN_TEMP_EXEC_ROOTS = (
    "/dev/shm",
    "/run",
    "/tmp",
    "/var/run",
    "/var/tmp",
)


class LiveParentError(RuntimeError):
    """Live-parent inputs cannot support fail-closed execution."""


def _is_positive_uint64(value: object) -> bool:
    """Return whether ``value`` fits one nonzero x86-64 register."""
    return type(value) is int and 0 < value <= _UINT64_MAX


def _is_nonnegative_uint64(value: object) -> bool:
    """Return whether ``value`` fits one unsigned 64-bit metadata field."""
    return type(value) is int and 0 <= value <= _UINT64_MAX


def _is_nonnegative_uint32(value: object) -> bool:
    """Return whether ``value`` is one concrete Linux uid/gid value."""
    return type(value) is int and 0 <= value < _UINT32_MAX


def _is_canonical_device(value: object) -> bool:
    """Accept bounded lowercase ``major:minor`` text emitted by procfs."""
    if type(value) is not str or _DEVICE_RE.fullmatch(value) is None:
        return False
    major, minor = value.split(":", 1)
    return all(
        component == f"{int(component, 16):02x}"
        for component in (major, minor)
    )


def _bounded_line(value: str, label: str, *, allow_empty: bool = False) -> None:
    if (
        not isinstance(value, str)
        or (not allow_empty and not value)
        or "\n" in value
        or "\r" in value
        or "\x00" in value
    ):
        raise ValueError(f"{label} must be one bounded line")
    try:
        size = len(value.encode("utf-8", "strict"))
    except UnicodeError as exc:
        raise ValueError(f"{label} must be valid UTF-8") from exc
    if size > _MAX_PATH_BYTES:
        raise ValueError(f"{label} exceeds hard byte capacity")


def _identity(info: os.stat_result) -> SnapshotIdentity:
    return SnapshotIdentity(
        int(info.st_dev),
        int(info.st_ino),
        int(info.st_mode),
        int(info.st_nlink),
        int(info.st_uid),
        int(info.st_gid),
        int(info.st_size),
        int(info.st_mtime_ns),
        int(info.st_ctime_ns),
    )


@dataclass(frozen=True, order=True, slots=True)
class RuntimeMap:
    """One canonical Linux ``/proc/<pid>/maps`` row."""

    start: int
    end: int
    permissions: str
    file_offset: int
    device: str
    inode: int
    path: str = ""

    def __post_init__(self) -> None:
        if (
            not _is_positive_uint64(self.start)
            or not _is_positive_uint64(self.end)
            or self.end <= self.start
        ):
            raise ValueError("runtime map must be a positive uint64 half-open span")
        if re.fullmatch(r"[r-][w-][x-][ps]", self.permissions) is None:
            raise ValueError("runtime map permissions are malformed")
        span = self.end - self.start
        if (
            not _is_nonnegative_uint64(self.file_offset)
            or self.file_offset > _UINT64_MAX - span
        ):
            raise ValueError("runtime map file span exceeds uint64")
        if not _is_canonical_device(self.device):
            raise ValueError("runtime map device must be canonical lowercase hex")
        if not _is_nonnegative_uint64(self.inode):
            raise ValueError("runtime map inode must be uint64")
        _bounded_line(self.path, "runtime map path", allow_empty=True)

    @property
    def file_end(self) -> int:
        return self.file_offset + self.end - self.start


def _is_unsafe_foreign_executable_map(
    row: RuntimeMap,
    runtime_identity: tuple[str, int],
) -> bool:
    """Reject bounded unsafe RX classes; this is not a full map allowlist.

    Normal file-backed loader/library mappings remain admissible. The caller
    separately binds the held application identity. This partial gate closes
    anonymous, memfd, deleted-file, and conventional temp/tmpfs executable
    mappings while the exact production executable-map allowlist is pending.
    """
    if "x" not in row.permissions:
        return False
    if (row.device, row.inode) == runtime_identity:
        return False
    path = row.path
    if path in _ALLOWED_X86_KERNEL_EXEC_MAPS:
        return False
    if (
        not path
        or row.inode == 0
        or path.startswith(("/memfd:", "memfd:"))
        or path.endswith(" (deleted)")
        or path.startswith("[")
    ):
        return True
    return any(
        path == root or path.startswith(f"{root}/")
        for root in _KNOWN_TEMP_EXEC_ROOTS
    )


@dataclass(frozen=True, slots=True)
class RuntimeExecutable:
    """Opened ``/proc/<pid>/exe`` identity and exact runtime bytes."""

    target: str
    device: str
    inode: int
    sha256: str

    def __post_init__(self) -> None:
        _bounded_line(self.target, "runtime executable target")
        if not _is_canonical_device(self.device):
            raise ValueError(
                "runtime executable device must be canonical lowercase hex"
            )
        if not _is_positive_uint64(self.inode):
            raise ValueError("runtime executable inode must be a positive uint64")
        if (
            type(self.sha256) is not str
            or _SHA256_RE.fullmatch(self.sha256) is None
        ):
            raise ValueError("runtime executable digest must be lowercase SHA-256")


@dataclass(frozen=True, order=True, slots=True)
class RuntimeFd:
    """One exact stopped-tracee descriptor row from fd and fdinfo."""

    number: int
    target: str
    flags: int
    device: str
    inode: int

    def __post_init__(self) -> None:
        if type(self.number) is not int or not 0 <= self.number < 1_000_000:
            raise ValueError("runtime fd number is outside hard capacity")
        _bounded_line(self.target, "runtime fd target")
        if type(self.flags) is not int or not 0 <= self.flags < 1 << 63:
            raise ValueError("runtime fd flags are malformed")
        if not _is_canonical_device(self.device):
            raise ValueError("runtime fd device must be canonical lowercase hex")
        if not _is_nonnegative_uint64(self.inode):
            raise ValueError("runtime fd inode must be uint64")

    @property
    def writable(self) -> bool:
        return self.flags & os.O_ACCMODE in {os.O_WRONLY, os.O_RDWR}


@dataclass(frozen=True, slots=True)
class CredentialPolicy:
    """Fixed candidate credential boundary bound into every live-parent plan."""

    candidate_uid: int
    candidate_gid: int
    supplementary_groups: tuple[int, ...]
    cap_inheritable: int
    cap_permitted: int
    cap_effective: int
    cap_bounding: int
    cap_ambient: int
    no_new_privs: int
    seccomp_mode: int
    seccomp_filter_delta: int

    def __post_init__(self) -> None:
        if not _is_nonnegative_uint32(self.candidate_uid):
            raise ValueError("candidate uid must be uint32")
        if not _is_nonnegative_uint32(self.candidate_gid):
            raise ValueError("candidate gid must be uint32")
        if (
            type(self.supplementary_groups) is not tuple
            or len(self.supplementary_groups) > _MAX_SUPPLEMENTARY_GROUPS
            or any(
                not _is_nonnegative_uint32(group)
                for group in self.supplementary_groups
            )
            or self.supplementary_groups
            != tuple(sorted(set(self.supplementary_groups)))
        ):
            raise ValueError("candidate supplementary groups must be canonical")
        if any(
            not _is_nonnegative_uint64(value)
            for value in (
                self.cap_inheritable,
                self.cap_permitted,
                self.cap_effective,
                self.cap_bounding,
                self.cap_ambient,
            )
        ):
            raise ValueError("candidate capability masks must be uint64")
        if type(self.no_new_privs) is not int or self.no_new_privs not in {0, 1}:
            raise ValueError("candidate no_new_privs must be zero or one")
        if (
            type(self.seccomp_mode) is not int
            or self.seccomp_mode not in {0, 1, 2}
        ):
            raise ValueError("candidate seccomp mode is invalid")
        if (
            type(self.seccomp_filter_delta) is not int
            or not 0 <= self.seccomp_filter_delta <= _UINT32_MAX
        ):
            raise ValueError("candidate seccomp filter delta must be uint32")


PHASE1D1_CREDENTIAL_POLICY = CredentialPolicy(
    candidate_uid=65_534,
    candidate_gid=65_534,
    supplementary_groups=(),
    cap_inheritable=0,
    cap_permitted=0,
    cap_effective=0,
    cap_bounding=0,
    cap_ambient=0,
    no_new_privs=1,
    seccomp_mode=2,
    seccomp_filter_delta=1,
)


@dataclass(frozen=True, slots=True)
class RuntimeCredentials:
    """Canonical stopped-tracee credentials read from Linux procfs."""

    uids: tuple[int, int, int, int]
    gids: tuple[int, int, int, int]
    supplementary_groups: tuple[int, ...]
    cap_inheritable: int
    cap_permitted: int
    cap_effective: int
    cap_bounding: int
    cap_ambient: int
    no_new_privs: int
    seccomp_mode: int
    seccomp_filters: int

    def __post_init__(self) -> None:
        for values, label in ((self.uids, "uids"), (self.gids, "gids")):
            if (
                type(values) is not tuple
                or len(values) != 4
                or any(not _is_nonnegative_uint32(value) for value in values)
            ):
                raise ValueError(f"runtime credential {label} must be four uint32s")
        if (
            type(self.supplementary_groups) is not tuple
            or len(self.supplementary_groups) > _MAX_SUPPLEMENTARY_GROUPS
            or any(
                not _is_nonnegative_uint32(group)
                for group in self.supplementary_groups
            )
            or self.supplementary_groups
            != tuple(sorted(set(self.supplementary_groups)))
        ):
            raise ValueError(
                "runtime credential supplementary groups must be canonical"
            )
        if any(
            not _is_nonnegative_uint64(value)
            for value in (
                self.cap_inheritable,
                self.cap_permitted,
                self.cap_effective,
                self.cap_bounding,
                self.cap_ambient,
            )
        ):
            raise ValueError("runtime credential capability masks must be uint64")
        if type(self.no_new_privs) is not int or self.no_new_privs not in {0, 1}:
            raise ValueError("runtime credential no_new_privs must be zero or one")
        if (
            type(self.seccomp_mode) is not int
            or self.seccomp_mode not in {0, 1, 2}
        ):
            raise ValueError("runtime credential seccomp mode is invalid")
        if (
            type(self.seccomp_filters) is not int
            or not 0 <= self.seccomp_filters <= _UINT32_MAX
        ):
            raise ValueError("runtime credential seccomp filter count must be uint32")


@dataclass(frozen=True, slots=True)
class RuntimeSnapshot:
    """One stopped process, credential, executable, map, thread, and fd seal."""

    tracee_pid: int
    start_time_ticks: int
    executable: RuntimeExecutable
    maps: tuple[RuntimeMap, ...]
    tids: tuple[int, ...]
    fds: tuple[RuntimeFd, ...] = ()
    credentials: RuntimeCredentials = field(kw_only=True)

    def __post_init__(self) -> None:
        if not _is_positive_uint64(self.tracee_pid):
            raise ValueError("tracee pid must be a positive uint64")
        if not _is_positive_uint64(self.start_time_ticks):
            raise ValueError("tracee start time must be a positive uint64")
        if type(self.executable) is not RuntimeExecutable:
            raise ValueError("runtime executable identity is required")
        if type(self.credentials) is not RuntimeCredentials:
            raise ValueError("runtime credential evidence is required")
        if (
            type(self.maps) is not tuple
            or not self.maps
            or len(self.maps) > _MAX_MAPS
            or any(type(row) is not RuntimeMap for row in self.maps)
            or self.maps != tuple(sorted(self.maps))
        ):
            raise ValueError("runtime maps must be canonical and bounded")
        for left, right in zip(self.maps, self.maps[1:]):
            if right.start < left.end:
                raise ValueError("runtime maps overlap")
        if (
            type(self.tids) is not tuple
            or len(self.tids) > _MAX_THREADS
            or any(not _is_positive_uint64(tid) for tid in self.tids)
            or self.tids != tuple(sorted(set(self.tids)))
            or self.tracee_pid not in self.tids
        ):
            raise ValueError("runtime tids must be canonical positive uint64 values")
        if (
            type(self.fds) is not tuple
            or len(self.fds) > _MAX_FDS
            or any(type(row) is not RuntimeFd for row in self.fds)
            or self.fds != tuple(sorted(self.fds))
            or len({row.number for row in self.fds}) != len(self.fds)
            or sum(len(row.target.encode("utf-8")) for row in self.fds)
            > _MAX_FD_TEXT_BYTES
        ):
            raise ValueError("runtime fds must be canonical and bounded")
        _snapshot_bytes(self)


def _decode_runtime_environment(
    raw_environment: bytes,
) -> tuple[tuple[str, str], ...]:
    """Decode one bounded, sorted, NUL-terminated app-exec environment."""
    if (
        type(raw_environment) is not bytes
        or not raw_environment
        or len(raw_environment) > _MAX_ENVIRONMENT_BYTES
        or raw_environment[-1:] != b"\0"
    ):
        raise ValueError("runtime environment bytes are not canonical")
    raw_rows = raw_environment[:-1].split(b"\0")
    if (
        not raw_rows
        or len(raw_rows) > _MAX_ENVIRONMENT_ENTRIES
        or any(not row or b"=" not in row for row in raw_rows)
    ):
        raise ValueError("runtime environment entries are not canonical")
    decoded: list[tuple[str, str]] = []
    try:
        for row in raw_rows:
            raw_name, raw_value = row.split(b"=", 1)
            name = raw_name.decode("ascii")
            value = raw_value.decode("ascii")
            if (
                _ENVIRONMENT_NAME_RE.fullmatch(name) is None
                or "\0" in value
            ):
                raise ValueError("runtime environment entry is malformed")
            decoded.append((name, value))
    except UnicodeDecodeError as exc:
        raise ValueError("runtime environment is not ASCII") from exc
    environment = tuple(decoded)
    if environment != tuple(sorted(environment)) or len({
        name for name, _value in environment
    }) != len(environment):
        raise ValueError("runtime environment is reordered or duplicated")
    return environment


def _runtime_environment_rows_are_exact(rows: object) -> bool:
    return (
        type(rows) is tuple
        and 0 < len(rows) <= _MAX_ENVIRONMENT_ENTRIES
        and all(
            type(row) is tuple
            and len(row) == 2
            and type(row[0]) is str
            and type(row[1]) is str
            for row in rows
        )
    )


def _same_exact_runtime_environment(
    observed: object,
    expected: object,
) -> bool:
    if not _runtime_environment_rows_are_exact(
        observed
    ) or not _runtime_environment_rows_are_exact(expected):
        return False
    return len(observed) == len(expected) and all(
        observed_row[0] == expected_row[0]
        and observed_row[1] == expected_row[1]
        for observed_row, expected_row in zip(observed, expected)
    )


@dataclass(frozen=True, slots=True)
class RuntimeEnvironmentEvidence:
    """Exact environment bytes observed at the application exec stop."""

    schema_version: int
    tracee_pid: int
    start_time_ticks: int
    executable_sha256: str
    environment_entry_count: int
    raw_environment: bytes
    environment_sha256: str
    loader_policy_sha256: str
    closure_sha256: str
    live_object_policy_sha256: str
    bind_now: bool

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("runtime environment schema is unsupported")
        if not _is_positive_uint64(self.tracee_pid) or not _is_positive_uint64(
            self.start_time_ticks
        ):
            raise ValueError("runtime environment process identity is malformed")
        if any(
            type(value) is not str or _SHA256_RE.fullmatch(value) is None
            for value in (
                self.executable_sha256,
                self.environment_sha256,
                self.loader_policy_sha256,
                self.closure_sha256,
                self.live_object_policy_sha256,
            )
        ):
            raise ValueError("runtime environment digest is malformed")
        environment = _decode_runtime_environment(self.raw_environment)
        if (
            type(self.environment_entry_count) is not int
            or self.environment_entry_count != len(environment)
            or self.bind_now is not True
        ):
            raise ValueError("runtime environment shape or eager flag is wrong")

    @property
    def environment(self) -> tuple[tuple[str, str], ...]:
        """Return the canonical decoded environment without caller callbacks."""
        return _decode_runtime_environment(self.raw_environment)

    def canonical_bytes(self) -> bytes:
        payload = {
            "bind_now": self.bind_now,
            "closure_sha256": self.closure_sha256,
            "environment_entry_count": self.environment_entry_count,
            "environment_sha256": self.environment_sha256,
            "executable_sha256": self.executable_sha256,
            "live_object_policy_sha256": self.live_object_policy_sha256,
            "loader_policy_sha256": self.loader_policy_sha256,
            "raw_environment_hex": self.raw_environment.hex(),
            "schema_version": self.schema_version,
            "start_time_ticks": self.start_time_ticks,
            "tracee_pid": self.tracee_pid,
        }
        return json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")

    def digest(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()


_RUNTIME_ENVIRONMENT_SEAL_BACKEND = (
    "phase1d5d8i3d-runtime-environment-seal-x86_64-v1"
)


@dataclass(frozen=True, slots=True, init=False)
class RuntimeEnvironmentSeal:
    """Provenance-minted app-exec evidence bound to one stopped snapshot."""

    plan_sha256: str
    app_exec_record_sha256: str
    live_object_policy_sha256: str
    loader_policy_sha256: str
    environment_sha256: str
    closure_sha256: str
    object_seal_sha256: str
    snapshot_pid: int
    snapshot_start_time_ticks: int
    snapshot_sha256: str
    environment: tuple[tuple[str, str], ...]
    seal_sha256: str
    schema_version: int
    backend: str
    snapshot_only: bool
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        plan_sha256: str,
        app_exec_record_sha256: str,
        live_object_policy_sha256: str,
        loader_policy_sha256: str,
        environment_sha256: str,
        closure_sha256: str,
        object_seal_sha256: str,
        snapshot_pid: int,
        snapshot_start_time_ticks: int,
        snapshot_sha256: str,
        environment: tuple[tuple[str, str], ...],
    ) -> None:
        if token is not _PROVENANCE_TOKEN:
            raise TypeError(
                "RuntimeEnvironmentSeal is minted from app-exec evidence"
            )
        values = {
            "plan_sha256": plan_sha256,
            "app_exec_record_sha256": app_exec_record_sha256,
            "live_object_policy_sha256": live_object_policy_sha256,
            "loader_policy_sha256": loader_policy_sha256,
            "environment_sha256": environment_sha256,
            "closure_sha256": closure_sha256,
            "object_seal_sha256": object_seal_sha256,
            "snapshot_pid": snapshot_pid,
            "snapshot_start_time_ticks": snapshot_start_time_ticks,
            "snapshot_sha256": snapshot_sha256,
            "environment": environment,
            "schema_version": 1,
            "backend": _RUNTIME_ENVIRONMENT_SEAL_BACKEND,
            "snapshot_only": True,
            "_provenance": token,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        seal_sha256 = hashlib.sha256(self.canonical_bytes()).hexdigest()
        object.__setattr__(self, "seal_sha256", seal_sha256)

    def canonical_bytes(self) -> bytes:
        payload = {
            "app_exec_record_sha256": self.app_exec_record_sha256,
            "backend": self.backend,
            "closure_sha256": self.closure_sha256,
            "environment": [list(row) for row in self.environment],
            "environment_sha256": self.environment_sha256,
            "live_object_policy_sha256": self.live_object_policy_sha256,
            "loader_policy_sha256": self.loader_policy_sha256,
            "object_seal_sha256": self.object_seal_sha256,
            "plan_sha256": self.plan_sha256,
            "schema_version": self.schema_version,
            "snapshot_only": self.snapshot_only,
            "snapshot_pid": self.snapshot_pid,
            "snapshot_sha256": self.snapshot_sha256,
            "snapshot_start_time_ticks": self.snapshot_start_time_ticks,
        }
        return json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")

    def digest(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()


@dataclass(frozen=True, slots=True, init=False)
class RuntimeBinding:
    """Exact initial stopped-tracee seal bound to one plan and held ELF."""

    plan_sha256: str
    elf_sha256: str
    runtime_app_path: str
    tracee_pid: int
    start_time_ticks: int
    root_tid: int
    app_device: str
    app_inode: int
    snapshot_sha256: str
    closure_sha256: str | None
    kernel_policy_sha256: str | None
    object_seal_sha256: str | None
    environment_sha256: str | None
    loader_policy_sha256: str | None
    environment_seal_sha256: str | None
    _plan: LiveParentPlan = field(repr=False, compare=False)
    _object_seal: RuntimeObjectSeal | None = field(repr=False, compare=False)
    _environment_seal: RuntimeEnvironmentSeal | None = field(
        repr=False,
        compare=False,
    )
    _minted_state: _RuntimeBindingSnapshot = field(repr=False, compare=False)
    _minted_state_identity: _RuntimeBindingSnapshot = field(
        repr=False,
        compare=False,
    )
    _minted_state_seal: tuple[object, ...] = field(repr=False, compare=False)
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        plan_sha256: str,
        elf_sha256: str,
        runtime_app_path: str,
        tracee_pid: int,
        start_time_ticks: int,
        root_tid: int,
        app_device: str,
        app_inode: int,
        snapshot_sha256: str,
        closure_sha256: str | None,
        kernel_policy_sha256: str | None,
        object_seal_sha256: str | None,
        environment_sha256: str | None,
        loader_policy_sha256: str | None,
        environment_seal_sha256: str | None,
        plan: LiveParentPlan,
        object_seal: RuntimeObjectSeal | None,
        environment_seal: RuntimeEnvironmentSeal | None,
    ) -> None:
        if token is not _PROVENANCE_TOKEN:
            raise TypeError("RuntimeBinding is minted by bind_runtime_snapshot")
        for name, value in (
            ("plan_sha256", plan_sha256),
            ("elf_sha256", elf_sha256),
            ("runtime_app_path", runtime_app_path),
            ("tracee_pid", tracee_pid),
            ("start_time_ticks", start_time_ticks),
            ("root_tid", root_tid),
            ("app_device", app_device),
            ("app_inode", app_inode),
            ("snapshot_sha256", snapshot_sha256),
            ("closure_sha256", closure_sha256),
            ("kernel_policy_sha256", kernel_policy_sha256),
            ("object_seal_sha256", object_seal_sha256),
            ("environment_sha256", environment_sha256),
            ("loader_policy_sha256", loader_policy_sha256),
            ("environment_seal_sha256", environment_seal_sha256),
            ("_plan", plan),
            ("_object_seal", object_seal),
            ("_environment_seal", environment_seal),
            ("_provenance", token),
        ):
            object.__setattr__(self, name, value)
        minted_state = _RuntimeBindingSnapshot(
            plan_sha256,
            elf_sha256,
            runtime_app_path,
            tracee_pid,
            start_time_ticks,
            root_tid,
            app_device,
            app_inode,
            snapshot_sha256,
            closure_sha256,
            kernel_policy_sha256,
            object_seal_sha256,
            environment_sha256,
            loader_policy_sha256,
            environment_seal_sha256,
            id(plan),
            None if object_seal is None else id(object_seal),
            None if environment_seal is None else id(environment_seal),
        )
        object.__setattr__(self, "_minted_state", minted_state)
        object.__setattr__(self, "_minted_state_identity", minted_state)
        object.__setattr__(self, "_minted_state_seal", tuple(minted_state))


class _RuntimeBindingSnapshot(NamedTuple):
    """Tuple-backed runtime binding fixed for one attestation session."""

    plan_sha256: str
    elf_sha256: str
    runtime_app_path: str
    tracee_pid: int
    start_time_ticks: int
    root_tid: int
    app_device: str
    app_inode: int
    snapshot_sha256: str
    closure_sha256: str | None
    kernel_policy_sha256: str | None
    object_seal_sha256: str | None
    environment_sha256: str | None
    loader_policy_sha256: str | None
    environment_seal_sha256: str | None
    plan_identity: int
    object_seal_identity: int | None
    environment_seal_identity: int | None


class _RuntimeObjectSealHotSnapshot(NamedTuple):
    """Constant-time active-session view of one fully reminted object seal.

    Nested evidence rows are deliberately represented only by container
    identity.  The live trace never consumes those caller-owned rows after the
    full bijection check that precedes session minting.
    """

    object_seal_identity: int
    closure_sha256: str
    seal_sha256: str
    snapshot_pid: int
    snapshot_start_time_ticks: int
    snapshot_sha256: str
    schema_version: int
    backend: str
    snapshot_only: bool
    provenance_identity: int
    held_objects_identity: int
    maps_identity: int
    writable_fds_identity: int
    load_biases_identity: int
    kernel_policy_identity: int
    policy_identity: int
    policy_name: str
    policy_image_sha256: str
    policy_root_path: str
    policy_kernel_release: str
    policy_machine: str
    policy_sha256: str
    policy_expected_closure_sha256: str
    policy_expected_kernel_policy_sha256: str
    policy_schema_version: int
    policy_backend: str
    policy_provenance_identity: int
    policy_loader_identity: int
    policy_manifest_identity: int
    policy_kernel_identity: int


class _RuntimeEnvironmentSealHotSnapshot(NamedTuple):
    """Fixed-cost active-session view of one fully validated env seal."""

    environment_seal_identity: int
    plan_sha256: str
    app_exec_record_sha256: str
    live_object_policy_sha256: str
    loader_policy_sha256: str
    environment_sha256: str
    closure_sha256: str
    object_seal_sha256: str
    snapshot_pid: int
    snapshot_start_time_ticks: int
    snapshot_sha256: str
    seal_sha256: str
    schema_version: int
    backend: str
    snapshot_only: bool
    provenance_identity: int
    environment_identity: int
    environment_rows: tuple[tuple[str, str], ...]
    policy_identity: int
    policy_sha256: str
    loader_policy_identity: int
    loader_image_sha256: str
    loader_resolver_policy_sha256: str
    loader_system_directories_identity: int
    loader_system_directories: tuple[str, ...]
    loader_interpreter_request: str
    loader_interpreter_canonical_path: str
    loader_environment_identity: int
    loader_environment_rows: tuple[tuple[str, str], ...]
    loader_environment_sha256: str
    loader_cache_sha256: str
    loader_cache_disabled: bool
    loader_preload_absent: bool
    loader_hwcaps_variants_absent: bool
    loader_glibc_tunables: str | None
    loader_bind_now: bool


def _same_exact_primitive_row(
    left: tuple[object, ...],
    right: tuple[object, ...],
) -> bool:
    """Compare fixed primitive rows without subclass equality dispatch."""
    return len(left) == len(right) and all(
        type(observed) is type(expected) and observed == expected
        for observed, expected in zip(left, right)
    )


def _runtime_binding_snapshot_is_exact(
    snapshot: object,
) -> bool:
    if type(snapshot) is not _RuntimeBindingSnapshot:
        return False
    required_digests = (
        snapshot.plan_sha256,
        snapshot.elf_sha256,
        snapshot.snapshot_sha256,
    )
    optional_digests = (
        snapshot.closure_sha256,
        snapshot.kernel_policy_sha256,
        snapshot.object_seal_sha256,
        snapshot.environment_sha256,
        snapshot.loader_policy_sha256,
        snapshot.environment_seal_sha256,
    )
    return (
        all(
            type(value) is str and _SHA256_RE.fullmatch(value) is not None
            for value in required_digests
        )
        and all(
            value is None
            or (type(value) is str and _SHA256_RE.fullmatch(value) is not None)
            for value in optional_digests
        )
        and type(snapshot.runtime_app_path) is str
        and snapshot.runtime_app_path.startswith("/")
        and _is_positive_uint64(snapshot.tracee_pid)
        and _is_positive_uint64(snapshot.start_time_ticks)
        and _is_positive_uint64(snapshot.root_tid)
        and _is_canonical_device(snapshot.app_device)
        and _is_positive_uint64(snapshot.app_inode)
        and type(snapshot.plan_identity) is int
        and snapshot.plan_identity > 0
        and (
            snapshot.object_seal_identity is None
            or (
                type(snapshot.object_seal_identity) is int
                and snapshot.object_seal_identity > 0
            )
        )
        and (
            snapshot.environment_seal_identity is None
            or (
                type(snapshot.environment_seal_identity) is int
                and snapshot.environment_seal_identity > 0
            )
        )
    )


def _snapshot_runtime_binding(
    binding: RuntimeBinding,
    *,
    reattest_environment: bool = True,
) -> _RuntimeBindingSnapshot:
    """Copy all binding fields used by an active trace window."""
    if (
        type(binding) is not RuntimeBinding
        or getattr(binding, "_provenance", None) is not _PROVENANCE_TOKEN
    ):
        raise LiveParentError("runtime binding has the wrong exact type")
    environment_seal = binding._environment_seal
    policy = binding._plan.live_object_policy
    if environment_seal is None:
        if (
            binding.environment_sha256 is not None
            or binding.loader_policy_sha256 is not None
            or binding.environment_seal_sha256 is not None
            or _live_object_policy_is_eager(policy)
        ):
            raise LiveParentError("runtime binding environment seal is missing")
    else:
        if (
            type(policy) is not LiveObjectPolicy
            or type(environment_seal) is not RuntimeEnvironmentSeal
        ):
            raise LiveParentError("runtime binding environment policy is missing")
        if reattest_environment:
            _reattest_runtime_environment_seal(policy, environment_seal)
            if (
                environment_seal.plan_sha256 != binding.plan_sha256
                or environment_seal.object_seal_sha256
                != binding.object_seal_sha256
                or environment_seal.snapshot_pid != binding.tracee_pid
                or environment_seal.snapshot_start_time_ticks
                != binding.start_time_ticks
                or environment_seal.snapshot_sha256 != binding.snapshot_sha256
                or environment_seal.environment_sha256
                != binding.environment_sha256
                or environment_seal.loader_policy_sha256
                != binding.loader_policy_sha256
                or environment_seal.seal_sha256
                != binding.environment_seal_sha256
            ):
                raise LiveParentError(
                    "runtime binding environment seal differs from binding"
                )
    snapshot = _RuntimeBindingSnapshot(
        binding.plan_sha256,
        binding.elf_sha256,
        binding.runtime_app_path,
        binding.tracee_pid,
        binding.start_time_ticks,
        binding.root_tid,
        binding.app_device,
        binding.app_inode,
        binding.snapshot_sha256,
        binding.closure_sha256,
        binding.kernel_policy_sha256,
        binding.object_seal_sha256,
        binding.environment_sha256,
        binding.loader_policy_sha256,
        binding.environment_seal_sha256,
        id(binding._plan),
        None if binding._object_seal is None else id(binding._object_seal),
        (
            None
            if binding._environment_seal is None
            else id(binding._environment_seal)
        ),
    )
    minted_state = binding._minted_state
    minted_seal = binding._minted_state_seal
    if (
        not _runtime_binding_snapshot_is_exact(snapshot)
        or not _runtime_binding_snapshot_is_exact(minted_state)
        or binding._minted_state is not binding._minted_state_identity
        or type(minted_seal) is not tuple
        or not _same_exact_primitive_row(tuple(minted_state), minted_seal)
        or not _same_exact_primitive_row(tuple(snapshot), tuple(minted_state))
        or not _same_exact_primitive_row(tuple(snapshot), tuple(_RuntimeBindingSnapshot(
            binding.plan_sha256,
            binding.elf_sha256,
            binding.runtime_app_path,
            binding.tracee_pid,
            binding.start_time_ticks,
            binding.root_tid,
            binding.app_device,
            binding.app_inode,
            binding.snapshot_sha256,
            binding.closure_sha256,
            binding.kernel_policy_sha256,
            binding.object_seal_sha256,
            binding.environment_sha256,
            binding.loader_policy_sha256,
            binding.environment_seal_sha256,
            id(binding._plan),
            None if binding._object_seal is None else id(binding._object_seal),
            (
                None
                if binding._environment_seal is None
                else id(binding._environment_seal)
            ),
        )))
    ):
        raise LiveParentError("runtime binding changed while it was snapshotted")
    return snapshot


@dataclass(frozen=True, slots=True)
class TraceStop:
    """Parent-observed registers at one stopped block boundary."""

    tid: int
    rip: int
    rsp: int
    ssp: int

    def __post_init__(self) -> None:
        if type(self.tid) is not int or self.tid <= 0:
            raise ValueError("trace stop tid must be a positive integer")
        if any(
            not _is_positive_uint64(value)
            for value in (self.rip, self.rsp, self.ssp)
        ):
            raise ValueError("trace stop registers must be positive uint64 values")


class _TraceStopSnapshot(NamedTuple):
    """Tuple-backed stopped registers owned by one trace session."""

    tid: int
    rip: int
    rsp: int
    ssp: int


class _TraceEntrySnapshot(NamedTuple):
    """Tuple-backed trusted entry transition owned by one trace session."""

    tid: int
    rip_before: int
    rip_after: int
    rsp_before: int
    rsp_after: int
    ssp_before: int
    ssp_after: int
    stack_return_rip: int
    shadow_return_rip: int
    byte_digest: str

    def to_trace_entry(self) -> TraceEntry:
        return TraceEntry(*self)


class _TraceStepSnapshot(NamedTuple):
    """Tuple-backed completed transition owned by one trace session."""

    tid: int
    rip_before: int
    rip_after: int
    rsp_before: int
    rsp_after: int
    ssp_before: int
    ssp_after: int
    byte_digest: str

    def to_trace_step(self) -> TraceStep:
        return TraceStep(*self)


class _PendingStep(NamedTuple):
    """One pre-resume block attestation awaiting its post-stop registers."""

    before: _TraceStopSnapshot
    block: _TraceBlockSnapshot


class _TraceReturnFrame(NamedTuple):
    """Persistent modeled-return stack node with constant-time pop."""

    return_rip: int
    parent: _TraceReturnFrame | None
    depth: int


class _TraceStepNode(NamedTuple):
    """Persistent authenticated transcript node."""

    step: _TraceStepSnapshot
    parent: _TraceStepNode | None
    depth: int
    event_sha256: str


def _snapshot_indirect_site_policy(
    plan: _TracePlanSnapshot,
    rows: tuple[tuple[int, tuple[int, ...]], ...] | None,
    policy_sha256: str | None,
) -> tuple[tuple[tuple[int, tuple[int, ...]], ...] | None, str | None]:
    """Copy one decoder-derived candidate policy into exact session storage."""
    if rows is None or policy_sha256 is None:
        if rows is not None or policy_sha256 is not None:
            raise LiveParentError(
                "candidate site rows and policy digest must be paired"
            )
        return None, None
    if (
        type(policy_sha256) is not str
        or _SHA256_RE.fullmatch(policy_sha256) is None
        or type(rows) is not tuple
        or len(rows) > MAX_INDIRECT_SITES
    ):
        raise LiveParentError("candidate site policy is malformed")
    owned: list[tuple[int, tuple[int, ...]]] = []
    total_targets = 0
    for row in rows:
        if (
            type(row) is not tuple
            or len(row) != 2
            or not _is_positive_uint64(row[0])
            or type(row[1]) is not tuple
            or not row[1]
            or len(row[1]) > MAX_TARGETS_PER_SITE
            or row[1] != tuple(sorted(set(row[1])))
            or any(not _is_positive_uint64(target) for target in row[1])
        ):
            raise LiveParentError("candidate site rule is malformed")
        total_targets += len(row[1])
        if total_targets > MAX_TOTAL_INDIRECT_TARGETS:
            raise LiveParentError("candidate site policy exceeds hard capacity")
        owned.append((row[0], tuple(row[1])))
    snapshot = tuple(owned)
    indirect_sites = tuple(
        block.start_rip
        for block in plan.blocks
        if block.edge_kind in {"call_indirect", "jump_indirect"}
    )
    block_starts = {block.start_rip for block in plan.blocks}
    if (
        snapshot != tuple(sorted(snapshot))
        or len({site for site, _targets in snapshot}) != len(snapshot)
        or tuple(site for site, _targets in snapshot) != indirect_sites
        or any(not set(targets) <= block_starts for _site, targets in snapshot)
        or rows != snapshot
    ):
        raise LiveParentError(
            "candidate site policy does not exactly cover indirect blocks"
        )
    return snapshot, policy_sha256


def _session_indirect_targets(
    session: TraceAttestationSession,
    site: int,
) -> tuple[int, ...] | None:
    rows = session._indirect_site_targets
    if rows is None:
        return None
    low = 0
    high = len(rows)
    while low < high:
        middle = (low + high) // 2
        if rows[middle][0] < site:
            low = middle + 1
        else:
            high = middle
    if low >= len(rows) or rows[low][0] != site:
        raise LiveParentError("candidate indirect site lacks bound authority")
    return rows[low][1]


@dataclass(slots=True, init=False)
class TraceAttestationSession:
    """One ordered, budgeted trace window for one exact runtime snapshot."""

    plan_sha256: str
    snapshot_sha256: str
    tracee_pid: int
    start_time_ticks: int
    _steps_attested: int
    _attested_bytes: int
    _attested_instructions: int
    _completed_attested_bytes: int
    _completed_attested_instructions: int
    _plan: LiveParentPlan = field(repr=False)
    _plan_identity: LiveParentPlan = field(repr=False)
    _plan_snapshot: _TracePlanSnapshot = field(repr=False)
    _plan_snapshot_identity: _TracePlanSnapshot = field(repr=False)
    _plan_snapshot_seal: tuple[object, ...] = field(repr=False)
    _plan_hot_state: tuple[object, ...] = field(repr=False)
    _plan_container_refs: tuple[object, ...] = field(repr=False)
    _plan_live_object_policy: LiveObjectPolicy | None = field(repr=False)
    _plan_ordered_startup_policy: OrderedStartupPolicy | None = field(repr=False)
    _indirect_site_targets: (
        tuple[tuple[int, tuple[int, ...]], ...] | None
    ) = field(repr=False)
    _indirect_site_policy_sha256: str | None = field(repr=False)
    _binding: RuntimeBinding = field(repr=False)
    _binding_identity: RuntimeBinding = field(repr=False)
    _binding_snapshot: _RuntimeBindingSnapshot = field(repr=False)
    _binding_snapshot_identity: _RuntimeBindingSnapshot = field(repr=False)
    _object_seal_hot_snapshot: _RuntimeObjectSealHotSnapshot | None = field(
        repr=False
    )
    _object_seal_hot_snapshot_identity: (
        _RuntimeObjectSealHotSnapshot | None
    ) = field(repr=False)
    _object_seal_hot_snapshot_seal: tuple[object, ...] | None = field(
        repr=False
    )
    _object_seal_source: RuntimeObjectSeal | None = field(repr=False)
    _object_seal_container_refs: tuple[object, ...] = field(repr=False)
    _object_policy_source: LiveObjectPolicy | None = field(repr=False)
    _object_policy_container_refs: tuple[object, ...] = field(repr=False)
    _environment_seal_hot_snapshot: (
        _RuntimeEnvironmentSealHotSnapshot | None
    ) = field(repr=False)
    _environment_seal_hot_snapshot_identity: (
        _RuntimeEnvironmentSealHotSnapshot | None
    ) = field(repr=False)
    _environment_seal_hot_snapshot_seal: tuple[object, ...] | None = field(
        repr=False
    )
    _entry_snapshot: _TraceEntrySnapshot = field(repr=False)
    _transcript: _TraceStepNode | None = field(repr=False)
    _expected_stop: _TraceStopSnapshot = field(repr=False)
    _pending: _PendingStep | None = field(repr=False)
    _return_stack: _TraceReturnFrame | None = field(repr=False)
    _root_return_seen: bool = field(repr=False)
    _closed: bool = field(repr=False)
    _state_seal: tuple[object, ...] = field(repr=False)
    _provenance: object = field(repr=False)

    def __init__(
        self,
        token: object,
        plan: LiveParentPlan,
        plan_snapshot: _TracePlanSnapshot,
        binding: RuntimeBinding,
        entry: TraceEntry,
        indirect_site_targets: tuple[tuple[int, tuple[int, ...]], ...] | None,
        indirect_site_policy_sha256: str | None,
    ) -> None:
        if token is not _PROVENANCE_TOKEN:
            raise TypeError(
                "TraceAttestationSession is minted by begin_trace_attestation"
            )
        self.plan_sha256 = plan_snapshot.plan_sha256
        self.snapshot_sha256 = binding.snapshot_sha256
        self.tracee_pid = binding.tracee_pid
        self.start_time_ticks = binding.start_time_ticks
        self._steps_attested = 0
        self._attested_bytes = 0
        self._attested_instructions = 0
        self._completed_attested_bytes = 0
        self._completed_attested_instructions = 0
        self._plan = plan
        self._plan_identity = plan
        self._plan_snapshot = plan_snapshot
        self._plan_snapshot_identity = plan_snapshot
        self._plan_snapshot_seal = _trace_plan_snapshot_seal(plan_snapshot)
        plan_hot_state = tuple(
            getattr(plan, name) for name in _TRACE_PLAN_HOT_FIELDS
        )
        if (
            plan_snapshot.plan_sha256 != plan_hot_state[22]
            or plan_snapshot.call_rip != plan_hot_state[16]
            or plan_snapshot.target_entry_rip != plan_hot_state[15]
            or plan_snapshot.root_return_rip != plan_hot_state[17]
            or plan_snapshot.call_byte_digest != plan_hot_state[18]
            or plan_snapshot.max_steps != plan_hot_state[19]
            or plan_snapshot.max_attested_bytes != plan_hot_state[20]
            or plan_snapshot.max_attested_instructions != plan_hot_state[21]
        ):
            raise LiveParentError("trace plan snapshot differs from source baseline")
        self._plan_hot_state = plan_hot_state
        self._plan_container_refs = tuple(
            getattr(plan, field_name)
            for field_name in _TRACE_PLAN_CONTAINER_FIELDS
        )
        self._plan_live_object_policy = plan.live_object_policy
        self._plan_ordered_startup_policy = plan.ordered_startup_policy
        (
            self._indirect_site_targets,
            self._indirect_site_policy_sha256,
        ) = _snapshot_indirect_site_policy(
            plan_snapshot,
            indirect_site_targets,
            indirect_site_policy_sha256,
        )
        self._binding = binding
        self._binding_identity = binding
        binding_snapshot = _snapshot_runtime_binding(binding)
        self._binding_snapshot = binding_snapshot
        self._binding_snapshot_identity = binding_snapshot
        (
            object_hot_snapshot,
            object_seal_source,
            object_seal_container_refs,
            object_policy_source,
            object_policy_container_refs,
        ) = _capture_runtime_object_hot_baseline(plan, binding)
        self._object_seal_hot_snapshot = object_hot_snapshot
        self._object_seal_hot_snapshot_identity = object_hot_snapshot
        self._object_seal_hot_snapshot_seal = (
            None
            if object_hot_snapshot is None
            else tuple(object_hot_snapshot)
        )
        self._object_seal_source = object_seal_source
        self._object_seal_container_refs = object_seal_container_refs
        self._object_policy_source = object_policy_source
        self._object_policy_container_refs = object_policy_container_refs
        environment_hot_snapshot = _capture_runtime_environment_hot_baseline(
            plan,
            binding,
        )
        self._environment_seal_hot_snapshot = environment_hot_snapshot
        self._environment_seal_hot_snapshot_identity = environment_hot_snapshot
        self._environment_seal_hot_snapshot_seal = (
            None
            if environment_hot_snapshot is None
            else tuple(environment_hot_snapshot)
        )
        self._entry_snapshot = _snapshot_trace_entry(entry)
        self._transcript = None
        self._expected_stop = _TraceStopSnapshot(
            entry.tid,
            entry.rip_after,
            entry.rsp_after,
            entry.ssp_after,
        )
        self._pending = None
        self._return_stack = _TraceReturnFrame(
            plan_snapshot.root_return_rip,
            None,
            1,
        )
        self._root_return_seen = False
        self._closed = False
        self._provenance = token
        self._state_seal = _trace_session_state_seal(self)

    @property
    def steps_attested(self) -> int:
        """Number of completed, transcript-owned trace steps."""
        return self._steps_attested

    @property
    def attested_bytes(self) -> int:
        """Bytes charged for completed steps and any pending resume."""
        return self._attested_bytes

    @property
    def attested_instructions(self) -> int:
        """Instructions charged for completed steps and any pending resume."""
        return self._attested_instructions


def _snapshot_trace_entry(entry: TraceEntry) -> _TraceEntrySnapshot:
    """Copy one validated entry into an immutable session-owned row."""
    if type(entry) is not TraceEntry:
        raise LiveParentError("entry transition has the wrong exact type")
    fields = (
        entry.tid,
        entry.rip_before,
        entry.rip_after,
        entry.rsp_before,
        entry.rsp_after,
        entry.ssp_before,
        entry.ssp_after,
        entry.stack_return_rip,
        entry.shadow_return_rip,
        entry.byte_digest,
    )
    snapshot = _TraceEntrySnapshot(*fields)
    if fields != tuple(getattr(entry, name) for name in TraceEntry.__dataclass_fields__):
        raise LiveParentError("entry transition changed while it was snapshotted")
    return snapshot


def _snapshot_trace_stop(stop: TraceStop, label: str) -> _TraceStopSnapshot:
    """Copy and validate stopped registers without invoking caller callbacks."""
    if type(stop) is not TraceStop:
        raise LiveParentError(f"{label} has the wrong exact type")
    fields = (stop.tid, stop.rip, stop.rsp, stop.ssp)
    snapshot = _TraceStopSnapshot(*fields)
    if type(snapshot.tid) is not int or snapshot.tid <= 0 or any(
        not _is_positive_uint64(value)
        for value in (snapshot.rip, snapshot.rsp, snapshot.ssp)
    ):
        raise LiveParentError(f"{label} is malformed")
    if fields != (stop.tid, stop.rip, stop.rsp, stop.ssp):
        raise LiveParentError(f"{label} changed while it was snapshotted")
    return snapshot


def _trace_step_chain_hash(previous: str, step: _TraceStepSnapshot) -> str:
    """Extend the transcript chain with one primitive immutable step row."""
    payload = json.dumps(
        list(step),
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(
        b"cmodels-live-trace-step-v1\0"
        + bytes.fromhex(previous)
        + payload
    ).hexdigest()


def _trace_transcript_seed(session: TraceAttestationSession) -> str:
    """Derive the transcript seed from immutable plan, binding, and entry data."""
    environment_seal_sha256 = (
        session._binding_snapshot.environment_seal_sha256
    )
    if environment_seal_sha256 is not None:
        values = [
            "phase1d5d8i3d-eager-environment-v1",
            session._plan_snapshot.plan_sha256,
            session._binding_snapshot.snapshot_sha256,
            session._binding_snapshot.object_seal_sha256,
            environment_seal_sha256,
            session._indirect_site_policy_sha256,
            session._indirect_site_targets,
            *session._entry_snapshot,
        ]
        domain = b"cmodels-live-trace-seed-phase1d5d8i3d-v1\0"
    elif session._indirect_site_targets is None:
        values: list[object] = [
            session._plan_snapshot.plan_sha256,
            session._binding_snapshot.snapshot_sha256,
            *session._entry_snapshot,
        ]
        domain = b"cmodels-live-trace-seed-v1\0"
    else:
        values = [
            "phase1d5d2-candidate-site-policy-v1",
            session._plan_snapshot.plan_sha256,
            session._binding_snapshot.snapshot_sha256,
            session._indirect_site_policy_sha256,
            session._indirect_site_targets,
            *session._entry_snapshot,
        ]
        domain = b"cmodels-live-trace-seed-phase1d5d2-v1\0"
    payload = json.dumps(
        values,
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(domain + payload).hexdigest()


def _trace_session_state_seal(
    session: TraceAttestationSession,
) -> tuple[object, ...]:
    """Capture dynamic trace state without scanning transcript or stack depth."""
    pending = session._pending
    transcript = session._transcript
    return_stack = session._return_stack
    return (
        session._entry_snapshot,
        id(session._entry_snapshot),
        session._binding_snapshot,
        id(session._binding_snapshot),
        id(session._binding),
        id(session._plan),
        session._plan_snapshot,
        id(session._plan_snapshot),
        session._plan_snapshot_seal,
        session._plan_hot_state,
        tuple(id(value) for value in session._plan_container_refs),
        id(session._plan_live_object_policy),
        id(session._plan_ordered_startup_policy),
        session._indirect_site_policy_sha256,
        session._indirect_site_targets,
        id(session._indirect_site_targets),
        session._object_seal_hot_snapshot,
        id(session._object_seal_hot_snapshot),
        session._object_seal_hot_snapshot_seal,
        id(session._object_seal_source),
        tuple(id(value) for value in session._object_seal_container_refs),
        id(session._object_policy_source),
        tuple(id(value) for value in session._object_policy_container_refs),
        session._environment_seal_hot_snapshot,
        id(session._environment_seal_hot_snapshot),
        session._environment_seal_hot_snapshot_seal,
        session._expected_stop,
        (
            None
            if pending is None
            else (id(pending), pending.before, id(pending.block))
        ),
        (
            None
            if transcript is None
            else (
                id(transcript),
                transcript.depth,
                transcript.event_sha256,
                transcript.step,
            )
        ),
        (
            None
            if return_stack is None
            else (
                id(return_stack),
                return_stack.return_rip,
                return_stack.depth,
            )
        ),
        session._steps_attested,
        session._attested_bytes,
        session._attested_instructions,
        session._completed_attested_bytes,
        session._completed_attested_instructions,
        session._root_return_seen,
        session._closed,
    )


def _refresh_trace_session_state(session: TraceAttestationSession) -> None:
    """Commit the current dynamic state after one internal transition."""
    session._state_seal = _trace_session_state_seal(session)


def _trace_steps_bottom_to_top(
    session: TraceAttestationSession,
) -> tuple[TraceStep, ...]:
    """Materialize and authenticate the persistent transcript once at close."""
    nodes: list[_TraceStepNode] = []
    node = session._transcript
    while node is not None:
        if type(node) is not _TraceStepNode:
            raise LiveParentError("trace transcript node has the wrong exact type")
        nodes.append(node)
        node = node.parent
    nodes.reverse()
    previous = _trace_transcript_seed(session)
    steps: list[TraceStep] = []
    for depth, current in enumerate(nodes, 1):
        expected_hash = _trace_step_chain_hash(previous, current.step)
        if current.depth != depth or current.event_sha256 != expected_hash:
            raise LiveParentError("trace transcript chain changed")
        previous = expected_hash
        steps.append(current.step.to_trace_step())
    if len(nodes) != session._steps_attested:
        raise LiveParentError("trace transcript depth changed")
    return tuple(steps)


@dataclass(frozen=True, order=True, slots=True)
class CodeInstruction:
    """One expected instruction stored once for live byte comparison."""

    address: int
    raw_bytes: bytes

    def __post_init__(self) -> None:
        if not isinstance(self.raw_bytes, bytes) or not 1 <= len(self.raw_bytes) <= 15:
            raise ValueError("code instruction bytes must contain 1..15 bytes")
        if (
            not _is_positive_uint64(self.address)
            or self.address > _UINT64_MAX - len(self.raw_bytes)
        ):
            raise ValueError("code instruction span must fit positive uint64")

    @property
    def end_rip(self) -> int:
        return self.address + len(self.raw_bytes)


class _HeldLauncher:
    """One shared descriptor-held launcher identity behind plan leases."""

    __slots__ = (
        "_closed",
        "_fd",
        "_identity",
        "_leases",
        "_path",
        "_sha256",
    )

    def __init__(
        self,
        fd: int,
        path: str,
        identity: SnapshotIdentity,
        sha256: str,
    ) -> None:
        self._fd = fd
        self._path = path
        self._identity = identity
        self._sha256 = sha256
        self._leases: set[object] = set()
        self._closed = False

    @classmethod
    def open(cls, path: str) -> _HeldLauncher:
        fd, identity, digest = _open_bound_file(
            path,
            label="launcher",
            max_bytes=_MAX_TRUSTED_EXEC_BYTES,
        )
        return cls(fd, path, identity, digest)

    def matches(
        self,
        path: str,
        identity: SnapshotIdentity,
        sha256: str,
    ) -> bool:
        return (
            not self._closed
            and self._path == path
            and self._identity == identity
            and self._sha256 == sha256
        )

    def attest(self) -> None:
        if self._closed:
            raise LiveParentError("launcher descriptor is closed")
        identity, digest = _read_bound_descriptor(
            self._fd,
            self._path,
            label="launcher",
            max_bytes=_MAX_TRUSTED_EXEC_BYTES,
            expected_identity=self._identity,
            expected_digest=self._sha256,
        )
        if identity != self._identity or digest != self._sha256:
            raise LiveParentError("launcher changed after plan construction")

    def retain(self, token: object) -> None:
        if self._closed:
            raise LiveParentError("launcher descriptor is closed")
        if token in self._leases:
            raise RuntimeError("launcher lease token is already retained")
        self._leases.add(token)

    def release(self, token: object) -> None:
        try:
            self._leases.discard(token)
        finally:
            if not self._leases:
                self._close()

    def close_unleased(self) -> None:
        if self._leases:
            raise RuntimeError("cannot close a leased launcher descriptor")
        self._close()

    def _close(self) -> None:
        if self._closed:
            return
        descriptor = self._fd
        try:
            os.close(descriptor)
        except OSError:
            pass
        finally:
            self._fd = -1
            self._closed = True

    def __copy__(self) -> NoReturn:
        raise TypeError("held launcher capabilities cannot be copied")

    def __deepcopy__(self, _memo: dict[int, object]) -> NoReturn:
        raise TypeError("held launcher capabilities cannot be deep-copied")

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("held launcher capabilities cannot be pickled")


class _LauncherLease:
    """One idempotently releasable reference owned by one plan instance."""

    __slots__ = ("_closed", "_hold", "_token")

    def __init__(self, hold: _HeldLauncher) -> None:
        self._hold = hold
        self._token = object()
        self._closed = False
        try:
            hold.retain(self._token)
        except BaseException:
            try:
                hold.release(self._token)
            finally:
                self._closed = (
                    self._token not in hold._leases
                    and (bool(hold._leases) or hold._closed)
                )
            raise

    def __del__(self) -> None:
        try:
            self.close()
        except (AttributeError, LiveParentError, OSError):
            pass

    def attest(self) -> None:
        if self._closed:
            raise LiveParentError("launcher plan lease is closed")
        self._hold.attest()

    def close(self) -> None:
        if self._closed:
            return
        try:
            self._hold.release(self._token)
        finally:
            self._closed = (
                self._token not in self._hold._leases
                and (bool(self._hold._leases) or self._hold._closed)
            )

    def __copy__(self) -> NoReturn:
        raise TypeError("launcher leases cannot be copied")

    def __deepcopy__(self, _memo: dict[int, object]) -> NoReturn:
        raise TypeError("launcher leases cannot be deep-copied")

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("launcher leases cannot be pickled")


def _validate_ordered_startup_policy_binding(
    *,
    ordered_policy: OrderedStartupPolicy,
    live_object_policy: LiveObjectPolicy | None,
    runtime_app_path: str,
    elf_sha256: str,
    caller_rip: int,
) -> None:
    """Bind the narrow startup capability to the exact live-object plan."""
    if type(ordered_policy) is not OrderedStartupPolicy:
        raise ValueError("ordered-startup policy has the wrong exact type")
    try:
        ordered_policy.canonical_bytes()
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("ordered-startup policy is forged or stale") from exc
    if type(live_object_policy) is not LiveObjectPolicy:
        raise ValueError("ordered-startup policy requires a live-object policy")
    try:
        live_object_policy.canonical_bytes()
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("ordered-startup live-object policy is forged") from exc

    root = live_object_policy.manifest.objects[0]
    libc_objects = tuple(
        item
        for item in live_object_policy.manifest.objects
        if item.canonical_path == ordered_policy.libc_path
    )
    if (
        ordered_policy.image_sha256 != live_object_policy.image_sha256
        or ordered_policy.live_object_policy_sha256
        != live_object_policy.policy_sha256
        or ordered_policy.environment_sha256
        != live_object_policy.loader_policy.environment_sha256
        or ordered_policy.loader_policy_sha256
        != live_object_policy.loader_policy.digest()
        or ordered_policy.closure_sha256
        != live_object_policy.expected_closure_sha256
        or ordered_policy.root_path != runtime_app_path
        or ordered_policy.root_path != live_object_policy.root_path
        or ordered_policy.root_path != root.canonical_path
        or ordered_policy.root_sha256 != elf_sha256
        or ordered_policy.root_sha256 != root.sha256
        or caller_rip != ordered_policy.caller_rip
        or len(libc_objects) != 1
        or libc_objects[0].sha256 != ordered_policy.libc_sha256
    ):
        raise ValueError(
            "ordered-startup policy differs from live object or caller binding"
        )

    if len(root.executable_segments) != 1:
        raise ValueError("ordered-startup root executable segment is ambiguous")
    root_segment = root.executable_segments[0]
    root_block_end = (
        ordered_policy.root_entry_rip
        + len(ordered_policy.root_block_bytes)
    )
    if (
        root_block_end != ordered_policy.root_return_rip
        or not root_segment.virtual_address
        <= ordered_policy.root_entry_rip
        <= ordered_policy.root_call_rip
        < ordered_policy.root_return_rip
        <= root_segment.virtual_address + root_segment.file_size
        or ordered_policy.root_call_rip - ordered_policy.root_entry_rip
        + 6
        != len(ordered_policy.root_block_bytes)
        or ordered_policy.root_block_bytes[-6:] != bytes.fromhex(
            "ff15233a1400"
        )
    ):
        raise ValueError("ordered-startup root block differs from executable")

    libc = libc_objects[0]
    if len(libc.executable_segments) != 1:
        raise ValueError("ordered-startup libc executable segment is ambiguous")
    libc_segment = libc.executable_segments[0]
    libc_offsets = (
        ordered_policy.libc_start_main_offset,
        ordered_policy.helper_call_offset,
        ordered_policy.helper_return_offset,
        ordered_policy.main_call_offset,
        ordered_policy.main_return_offset,
    )
    if (
        libc_segment.virtual_address
        != ordered_policy.libc_exec_segment_virtual_address
        or libc_segment.file_offset
        != ordered_policy.libc_exec_segment_file_offset
        or any(
            not libc_segment.virtual_address
            <= offset
            < libc_segment.virtual_address + libc_segment.file_size
            for offset in libc_offsets
        )
        or ordered_policy.helper_call_offset + 5
        != ordered_policy.helper_return_offset
        or ordered_policy.main_call_offset + 2
        != ordered_policy.main_return_offset
    ):
        raise ValueError("ordered-startup libc segment differs from pin")


def _validate_live_parent_plan_containers(
    *,
    trusted_ranges: object,
    executable_segments: object,
    code_instructions: object,
    indirect_target_rips: object,
    blocks: object,
) -> None:
    """Require the exact immutable, canonical plan container structure."""
    if (
        type(trusted_ranges) is not tuple
        or not trusted_ranges
        or any(
            type(span) is not tuple
            or len(span) != 2
            or not _is_positive_uint64(span[0])
            or not _is_positive_uint64(span[1])
            or span[1] <= span[0]
            for span in trusted_ranges
        )
        or trusted_ranges != tuple(sorted(set(trusted_ranges)))
    ):
        raise ValueError(
            "live-parent trusted ranges must be canonical uint64 spans"
        )
    if (
        type(executable_segments) is not tuple
        or not executable_segments
        or len(executable_segments) > _MAX_EXECUTABLE_SEGMENTS
        or any(
            type(segment) is not ExecutableSegment
            for segment in executable_segments
        )
        or executable_segments != tuple(sorted(executable_segments))
    ):
        raise ValueError("live-parent executable segments must be canonical")
    if (
        type(blocks) is not tuple
        or not blocks
        or len(blocks) > _MAX_BLOCKS
        or any(type(block) is not TraceBlock for block in blocks)
        or blocks != tuple(sorted(blocks, key=lambda block: block.start_rip))
        or len({block.start_rip for block in blocks}) != len(blocks)
    ):
        raise ValueError("live-parent blocks must be canonical")
    if (
        type(code_instructions) is not tuple
        or not code_instructions
        or len(code_instructions) > _MAX_CODE_INSTRUCTIONS
        or any(
            type(instruction) is not CodeInstruction
            for instruction in code_instructions
        )
        or code_instructions != tuple(sorted(code_instructions))
    ):
        raise ValueError("live-parent code instructions must be canonical")
    if (
        type(indirect_target_rips) is not tuple
        or len(indirect_target_rips) > MAX_INDIRECT_TARGETS
        or any(
            not _is_positive_uint64(address)
            for address in indirect_target_rips
        )
        or indirect_target_rips
        != tuple(sorted(set(indirect_target_rips)))
    ):
        raise ValueError("live-parent indirect policy must be canonical")


def _live_object_policy_is_eager(
    live_object_policy: LiveObjectPolicy | None,
) -> bool:
    """Return whether one exact registry policy selects eager binding."""
    return (
        type(live_object_policy) is LiveObjectPolicy
        and live_object_policy.loader_policy.bind_now is True
    )


def _validate_launcher_policy_compatibility(
    live_object_policy: LiveObjectPolicy | None,
    ordered_startup_policy: OrderedStartupPolicy | None,
) -> None:
    """Allow only an ordered-startup mint for the exact loader profile."""
    if ordered_startup_policy is None:
        return
    if type(live_object_policy) is not LiveObjectPolicy:
        raise ValueError("ordered-startup evidence requires a live-object policy")
    if type(ordered_startup_policy) is not OrderedStartupPolicy:
        raise ValueError("ordered-startup evidence has the wrong exact type")
    live_object_policy.canonical_bytes()
    ordered_startup_policy.canonical_bytes()
    if (
        ordered_startup_policy.live_object_policy_sha256
        != live_object_policy.policy_sha256
        or ordered_startup_policy.environment_sha256
        != live_object_policy.loader_policy.environment_sha256
        or ordered_startup_policy.loader_policy_sha256
        != live_object_policy.loader_policy.digest()
        or ordered_startup_policy.closure_sha256
        != live_object_policy.expected_closure_sha256
    ):
        raise ValueError(
            "ordered-startup evidence belongs to another loader profile"
        )


@dataclass(frozen=True, slots=True)
class LiveParentPlan:
    """Immutable wire contract consumed by a future ptrace parent."""

    backend: str
    elf_snapshot_path: str
    elf_identity: SnapshotIdentity
    elf_sha256: str
    manifest_sha256: str
    runtime_app_path: str
    credential_policy: CredentialPolicy
    launcher_path: str
    launcher_sha256: str
    launcher_identity: SnapshotIdentity
    caller_rip: int
    caller_call_rip: int
    caller_return_rip: int
    caller_call_byte_digest: str
    wrapper_rip: int
    target_entry_rip: int
    call_rip: int
    root_return_rip: int
    call_byte_digest: str
    trusted_ranges: tuple[tuple[int, int], ...]
    executable_segments: tuple[ExecutableSegment, ...]
    code_instructions: tuple[CodeInstruction, ...]
    indirect_target_rips: tuple[int, ...]
    blocks: tuple[TraceBlock, ...]
    max_steps: int
    max_attested_bytes: int
    max_attested_instructions: int
    plan_sha256: str
    live_object_policy: LiveObjectPolicy | None = None
    ordered_startup_policy: OrderedStartupPolicy | None = None
    _launcher_hold: _HeldLauncher | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    _launcher_lease: _LauncherLease = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if self.backend != BACKEND:
            raise ValueError("live-parent backend mismatch")
        if type(self.elf_identity) is not SnapshotIdentity:
            raise ValueError("live-parent ELF identity has wrong type")
        if type(self.launcher_identity) is not SnapshotIdentity:
            raise ValueError("live-parent launcher identity has wrong type")
        if (
            type(self.credential_policy) is not CredentialPolicy
            or self.credential_policy != PHASE1D1_CREDENTIAL_POLICY
        ):
            raise ValueError("live-parent credential policy is not the fixed policy")
        if self.live_object_policy is not None:
            if type(self.live_object_policy) is not LiveObjectPolicy:
                raise ValueError("live-object policy has the wrong exact type")
            try:
                self.live_object_policy.canonical_bytes()
            except (AttributeError, TypeError, ValueError) as exc:
                raise ValueError("live-object policy is forged or stale") from exc
            _validate_launcher_policy_compatibility(
                self.live_object_policy,
                self.ordered_startup_policy,
            )
            root = self.live_object_policy.manifest.objects[0]
            if (
                self.live_object_policy.root_path != self.runtime_app_path
                or root.canonical_path != self.runtime_app_path
                or root.sha256 != self.elf_sha256
            ):
                raise ValueError(
                    "live-object policy root differs from the runtime held ELF"
                )
        if self.ordered_startup_policy is not None:
            _validate_ordered_startup_policy_binding(
                ordered_policy=self.ordered_startup_policy,
                live_object_policy=self.live_object_policy,
                runtime_app_path=self.runtime_app_path,
                elf_sha256=self.elf_sha256,
                caller_rip=self.caller_rip,
            )
        for value, label in (
            (self.elf_sha256, "ELF digest"),
            (self.manifest_sha256, "manifest digest"),
            (self.launcher_sha256, "launcher digest"),
            (self.caller_call_byte_digest, "caller CALL digest"),
            (self.call_byte_digest, "CALL digest"),
            (self.plan_sha256, "plan digest"),
        ):
            if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
                raise ValueError(f"live-parent {label} must be lowercase SHA-256")
        for value, label in (
            (self.caller_rip, "caller_rip"),
            (self.caller_call_rip, "caller_call_rip"),
            (self.caller_return_rip, "caller_return_rip"),
            (self.wrapper_rip, "wrapper_rip"),
            (self.target_entry_rip, "target_entry_rip"),
            (self.call_rip, "call_rip"),
            (self.root_return_rip, "root_return_rip"),
        ):
            if not _is_positive_uint64(value):
                raise ValueError(f"live-parent {label} must be positive uint64")
        _validate_live_parent_plan_containers(
            trusted_ranges=self.trusted_ranges,
            executable_segments=self.executable_segments,
            code_instructions=self.code_instructions,
            indirect_target_rips=self.indirect_target_rips,
            blocks=self.blocks,
        )
        for left, right in zip(self.trusted_ranges, self.trusted_ranges[1:]):
            if right[0] < left[1]:
                raise ValueError("live-parent trusted ranges overlap")
        if tuple(start for start, _end in self.trusted_ranges) != tuple(
            sorted((self.caller_rip, self.wrapper_rip))
        ):
            raise ValueError(
                "live-parent trusted ranges must exactly name caller and wrapper"
            )
        for segment in self.executable_segments:
            if (
                not _is_positive_uint64(segment.virtual_address)
                or not _is_positive_uint64(segment.memory_size)
                or not _is_nonnegative_uint64(segment.file_offset)
                or not _is_positive_uint64(segment.file_size)
                or not _is_positive_uint64(segment.alignment)
                or segment.virtual_address
                > _UINT64_MAX - segment.memory_size
                or segment.file_offset > _UINT64_MAX - segment.file_size
            ):
                raise ValueError("live-parent executable segment exceeds uint64")
        for left, right in zip(
            self.executable_segments,
            self.executable_segments[1:],
        ):
            if right.virtual_address < left.memory_end:
                raise ValueError("live-parent executable segments overlap")
        for left, right in zip(self.code_instructions, self.code_instructions[1:]):
            if right.address < left.end_rip:
                raise ValueError("live-parent code instructions overlap")
        block_starts = {block.start_rip for block in self.blocks}
        if not set(self.indirect_target_rips) <= block_starts:
            raise ValueError("live-parent indirect policy names unknown code")
        if (
            type(self.max_steps) is not int
            or not 1 <= self.max_steps <= 1_000_000
            or
            type(self.max_attested_bytes) is not int
            or not 1 <= self.max_attested_bytes <= _MAX_ATTESTED_BYTES
            or type(self.max_attested_instructions) is not int
            or not 1
            <= self.max_attested_instructions
            <= _MAX_ATTESTED_INSTRUCTIONS
        ):
            raise ValueError("live-parent attestation budgets are malformed")
        if self.target_entry_rip not in block_starts:
            raise ValueError("live-parent target entry lacks a canonical block")
        if not any(
            start == self.caller_rip
            and start <= self.caller_call_rip < self.caller_return_rip < end
            for start, end in self.trusted_ranges
        ):
            raise ValueError("live-parent caller/CALL span is not trusted")
        if not any(
            start == self.wrapper_rip
            and start <= self.call_rip < self.root_return_rip < end
            for start, end in self.trusted_ranges
        ):
            raise ValueError("live-parent wrapper/CALL span is not trusted")
        if any(
            start <= self.target_entry_rip < end
            for start, end in self.trusted_ranges
        ):
            raise ValueError("live-parent target entry is trusted")
        if any(
            block.start_rip < trusted_end
            and trusted_start < block.end_rip
            for block in self.blocks
            for trusted_start, trusted_end in self.trusted_ranges
        ):
            raise ValueError("live-parent candidate block intersects trusted code")

        code_by_address = {
            instruction.address: index
            for index, instruction in enumerate(self.code_instructions)
        }
        contiguous_lengths = [1] * len(self.code_instructions)
        for index in range(len(self.code_instructions) - 2, -1, -1):
            if (
                self.code_instructions[index].end_rip
                == self.code_instructions[index + 1].address
            ):
                contiguous_lengths[index] = contiguous_lengths[index + 1] + 1
        for instruction in self.code_instructions:
            if sum(
                segment.virtual_address
                <= instruction.address
                < instruction.end_rip
                <= segment.file_end_rip
                for segment in self.executable_segments
            ) != 1:
                raise ValueError(
                    "live-parent code instruction lacks one executable segment"
                )
        for block in self.blocks:
            index = code_by_address.get(block.start_rip)
            if (
                index is None
                or block.instruction_count > contiguous_lengths[index]
                or index + block.instruction_count > len(self.code_instructions)
                or self.code_instructions[
                    index + block.instruction_count - 1
                ].end_rip
                != block.end_rip
                or abs(block.rsp_delta) > _UINT64_MAX
            ):
                raise ValueError("live-parent block/code cost mismatch")
            expected_digest = hashlib.sha256(
                (
                    f"cmodels-trace-block-v2:{self.manifest_sha256}:"
                    f"{block.start_rip:x}:{block.end_rip:x}"
                ).encode("ascii")
            ).hexdigest()
            if block.byte_digest != expected_digest:
                raise ValueError("live-parent block digest mismatch")
        caller_call_index = code_by_address.get(self.caller_call_rip)
        if caller_call_index is None:
            raise ValueError(
                "live-parent caller CALL lacks canonical instruction bytes"
            )
        caller_call_instruction = self.code_instructions[caller_call_index]
        caller_call_bytes = caller_call_instruction.raw_bytes
        if (
            caller_call_instruction.end_rip != self.caller_return_rip
            or len(caller_call_bytes) != 5
            or caller_call_bytes[0] != 0xE8
            or self.caller_return_rip
            + int.from_bytes(caller_call_bytes[1:], "little", signed=True)
            != self.wrapper_rip
            or hashlib.sha256(caller_call_bytes).hexdigest()
            != self.caller_call_byte_digest
        ):
            raise ValueError("live-parent caller CALL/code mismatch")
        call_index = code_by_address.get(self.call_rip)
        if call_index is None:
            raise ValueError("live-parent CALL lacks canonical instruction bytes")
        call_instruction = self.code_instructions[call_index]
        call_bytes = call_instruction.raw_bytes
        if (
            call_instruction.end_rip != self.root_return_rip
            or len(call_bytes) != 5
            or call_bytes[0] != 0xE8
            or self.root_return_rip
            + int.from_bytes(call_bytes[1:], "little", signed=True)
            != self.target_entry_rip
            or hashlib.sha256(call_bytes).hexdigest()
            != self.call_byte_digest
        ):
            raise ValueError("live-parent CALL/code mismatch")
        self.attest_integrity()
        launcher_hold = self._launcher_hold
        opened_here = launcher_hold is None
        if opened_here:
            launcher_hold = _HeldLauncher.open(self.launcher_path)
        lease: _LauncherLease | None = None
        try:
            if (
                type(launcher_hold) is not _HeldLauncher
                or not launcher_hold.matches(
                    self.launcher_path,
                    self.launcher_identity,
                    self.launcher_sha256,
                )
            ):
                raise ValueError("live-parent launcher hold is missing or stale")
            launcher_hold.attest()
            object.__setattr__(self, "_launcher_hold", launcher_hold)
            lease = _LauncherLease(launcher_hold)
            object.__setattr__(self, "_launcher_lease", lease)
        except BaseException:
            if lease is not None:
                lease.close()
            if opened_here and type(launcher_hold) is _HeldLauncher:
                launcher_hold.close_unleased()
            raise

    def __enter__(self) -> LiveParentPlan:
        """Reattest this plan's existing launcher lease."""
        self._launcher_lease.attest()
        return self

    def __exit__(
        self,
        _exception_type: object,
        _exception: object,
        _traceback: object,
    ) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self._launcher_lease.close()
        except (AttributeError, LiveParentError, OSError):
            pass

    def close(self) -> None:
        """Idempotently release this plan's descriptor-held launcher lease."""
        self._launcher_lease.close()

    def __copy__(self) -> LiveParentPlan:
        """Copy immutable plan data while minting an independent FD lease."""
        return replace(self)

    def __deepcopy__(self, memo: dict[int, object]) -> LiveParentPlan:
        """Deep-copy as immutable data without duplicating raw FD ownership."""
        copied = replace(self)
        memo[id(self)] = copied
        return copied

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        """Forbid serialization of process-local descriptor capabilities."""
        raise TypeError("live-parent plans with held launchers cannot be pickled")

    @property
    def block_map(self) -> dict[int, TraceBlock]:
        """Return a diagnostic snapshot; hot paths should use ``block_at``."""
        return {block.start_rip: block for block in self.blocks}

    def block_at(self, rip: int) -> TraceBlock | None:
        """Find one canonical block without allocating a per-step lookup."""
        low = 0
        high = len(self.blocks)
        while low < high:
            middle = (low + high) // 2
            block = self.blocks[middle]
            if block.start_rip < rip:
                low = middle + 1
            else:
                high = middle
        if low < len(self.blocks) and self.blocks[low].start_rip == rip:
            return self.blocks[low]
        return None

    def code_index(self, rip: int) -> int | None:
        """Find an exact expected instruction start by binary search."""
        low = 0
        high = len(self.code_instructions)
        while low < high:
            middle = (low + high) // 2
            address = self.code_instructions[middle].address
            if address < rip:
                low = middle + 1
            else:
                high = middle
        if (
            low < len(self.code_instructions)
            and self.code_instructions[low].address == rip
        ):
            return low
        return None

    def attest_integrity(self) -> None:
        """Recompute the canonical plan hash before any load-bearing use."""
        try:
            _validate_launcher_policy_compatibility(
                self.live_object_policy,
                self.ordered_startup_policy,
            )
        except (AttributeError, TypeError, ValueError) as exc:
            raise LiveParentError(
                "ordered-startup loader-profile binding is stale"
            ) from exc
        try:
            _validate_live_parent_plan_containers(
                trusted_ranges=self.trusted_ranges,
                executable_segments=self.executable_segments,
                code_instructions=self.code_instructions,
                indirect_target_rips=self.indirect_target_rips,
                blocks=self.blocks,
            )
        except (AttributeError, TypeError, ValueError) as exc:
            raise LiveParentError(
                "live-parent plan containers are forged or stale"
            ) from exc
        payload = _plan_payload(
            elf_snapshot_path=self.elf_snapshot_path,
            elf_identity=self.elf_identity,
            elf_sha256=self.elf_sha256,
            manifest_sha256=self.manifest_sha256,
            runtime_app_path=self.runtime_app_path,
            credential_policy=self.credential_policy,
            launcher_path=self.launcher_path,
            launcher_sha256=self.launcher_sha256,
            launcher_identity=self.launcher_identity,
            caller_rip=self.caller_rip,
            caller_call_rip=self.caller_call_rip,
            caller_return_rip=self.caller_return_rip,
            caller_call_byte_digest=self.caller_call_byte_digest,
            wrapper_rip=self.wrapper_rip,
            target_entry_rip=self.target_entry_rip,
            call_rip=self.call_rip,
            root_return_rip=self.root_return_rip,
            call_byte_digest=self.call_byte_digest,
            trusted_ranges=self.trusted_ranges,
            executable_segments=self.executable_segments,
            code_instructions=self.code_instructions,
            indirect_target_rips=self.indirect_target_rips,
            blocks=self.blocks,
            max_steps=self.max_steps,
            max_attested_bytes=self.max_attested_bytes,
            max_attested_instructions=self.max_attested_instructions,
            live_object_policy=self.live_object_policy,
            ordered_startup_policy=self.ordered_startup_policy,
        )
        if hashlib.sha256(payload).hexdigest() != self.plan_sha256:
            raise LiveParentError("live-parent plan hash mismatch")


_TRACE_PLAN_CONTAINER_FIELDS = (
    "trusted_ranges",
    "executable_segments",
    "code_instructions",
    "indirect_target_rips",
    "blocks",
)

_TRACE_PLAN_HOT_FIELDS = (
    "backend",
    "elf_snapshot_path",
    "elf_identity",
    "elf_sha256",
    "manifest_sha256",
    "runtime_app_path",
    "credential_policy",
    "launcher_path",
    "launcher_sha256",
    "launcher_identity",
    "caller_rip",
    "caller_call_rip",
    "caller_return_rip",
    "caller_call_byte_digest",
    "wrapper_rip",
    "target_entry_rip",
    "call_rip",
    "root_return_rip",
    "call_byte_digest",
    "max_steps",
    "max_attested_bytes",
    "max_attested_instructions",
    "plan_sha256",
)


class _TraceBlockSnapshot(NamedTuple):
    """Tuple-backed block row that cannot be changed with object.__setattr__."""

    start_rip: int
    end_rip: int
    edge_kind: str
    fallthrough_rip: int | None
    direct_target_rip: int | None
    rsp_delta: int
    instruction_count: int
    byte_digest: str
    has_shadow_stack_control: bool

    def to_trace_block(self) -> TraceBlock:
        return TraceBlock(*self)


class _CodeInstructionSnapshot(NamedTuple):
    """Tuple-backed decoded instruction owned only by one trace session."""

    address: int
    raw_bytes: bytes

    @property
    def end_rip(self) -> int:
        return self.address + len(self.raw_bytes)


class _TracePlanSnapshot(NamedTuple):
    """Tuple-backed trace fields authenticated by the complete plan digest."""

    plan_sha256: str
    call_rip: int
    target_entry_rip: int
    root_return_rip: int
    call_byte_digest: str
    trusted_ranges: tuple[tuple[int, int], ...]
    code_instructions: tuple[_CodeInstructionSnapshot, ...]
    indirect_target_rips: tuple[int, ...]
    indirect_target_set: frozenset[int]
    blocks: tuple[_TraceBlockSnapshot, ...]
    max_steps: int
    max_attested_bytes: int
    max_attested_instructions: int

    def block_at(self, rip: int) -> _TraceBlockSnapshot | None:
        """Find an exact candidate block in the session-owned snapshot."""
        low = 0
        high = len(self.blocks)
        while low < high:
            middle = (low + high) // 2
            if self.blocks[middle].start_rip < rip:
                low = middle + 1
            else:
                high = middle
        if low < len(self.blocks) and self.blocks[low].start_rip == rip:
            return self.blocks[low]
        return None

    def code_index(self, rip: int) -> int | None:
        """Find an exact instruction start in the session-owned snapshot."""
        low = 0
        high = len(self.code_instructions)
        while low < high:
            middle = (low + high) // 2
            if self.code_instructions[middle].address < rip:
                low = middle + 1
            else:
                high = middle
        if (
            low < len(self.code_instructions)
            and self.code_instructions[low].address == rip
        ):
            return low
        return None

    @property
    def block_map(self) -> dict[int, TraceBlock]:
        """Materialize the final pure-verifier map from owned blocks."""
        return {
            block.start_rip: block.to_trace_block()
            for block in self.blocks
        }


def _trace_plan_snapshot_seal(
    snapshot: _TracePlanSnapshot,
) -> tuple[object, ...]:
    """Return a constant-time value/container seal for an immutable snapshot."""
    return (
        snapshot.plan_sha256,
        snapshot.call_rip,
        snapshot.target_entry_rip,
        snapshot.root_return_rip,
        snapshot.call_byte_digest,
        snapshot.max_steps,
        snapshot.max_attested_bytes,
        snapshot.max_attested_instructions,
        id(snapshot.trusted_ranges),
        id(snapshot.code_instructions),
        id(snapshot.indirect_target_rips),
        id(snapshot.indirect_target_set),
        id(snapshot.blocks),
    )


def _trace_plan_snapshot_is_exact(snapshot: object) -> bool:
    """Validate fixed-size owned-plan fields before seal comparison/use."""
    return (
        type(snapshot) is _TracePlanSnapshot
        and type(snapshot.plan_sha256) is str
        and _SHA256_RE.fullmatch(snapshot.plan_sha256) is not None
        and all(
            _is_positive_uint64(value)
            for value in (
                snapshot.call_rip,
                snapshot.target_entry_rip,
                snapshot.root_return_rip,
            )
        )
        and type(snapshot.call_byte_digest) is str
        and _SHA256_RE.fullmatch(snapshot.call_byte_digest) is not None
        and type(snapshot.trusted_ranges) is tuple
        and type(snapshot.code_instructions) is tuple
        and type(snapshot.indirect_target_rips) is tuple
        and type(snapshot.indirect_target_set) is frozenset
        and type(snapshot.blocks) is tuple
        and type(snapshot.max_steps) is int
        and 1 <= snapshot.max_steps <= 1_000_000
        and type(snapshot.max_attested_bytes) is int
        and 1 <= snapshot.max_attested_bytes <= _MAX_ATTESTED_BYTES
        and type(snapshot.max_attested_instructions) is int
        and 1
        <= snapshot.max_attested_instructions
        <= _MAX_ATTESTED_INSTRUCTIONS
    )


def _trace_plan_hot_state_is_exact(state: object) -> bool:
    """Validate the fixed plan-source row without subclass equality."""
    if type(state) is not tuple or len(state) != len(_TRACE_PLAN_HOT_FIELDS):
        return False
    digest_indexes = (3, 4, 8, 13, 18, 22)
    path_indexes = (0, 1, 5, 7)
    rip_indexes = tuple(range(10, 13)) + tuple(range(14, 18))
    return (
        all(
            type(state[index]) is str
            and _SHA256_RE.fullmatch(state[index]) is not None
            for index in digest_indexes
        )
        and all(
            type(state[index]) is str and bool(state[index])
            for index in path_indexes
        )
        and type(state[2]) is SnapshotIdentity
        and type(state[6]) is CredentialPolicy
        and type(state[9]) is SnapshotIdentity
        and all(_is_positive_uint64(state[index]) for index in rip_indexes)
        and type(state[19]) is int
        and 1 <= state[19] <= 1_000_000
        and type(state[20]) is int
        and 1 <= state[20] <= _MAX_ATTESTED_BYTES
        and type(state[21]) is int
        and 1 <= state[21] <= _MAX_ATTESTED_INSTRUCTIONS
    )


def _same_trace_plan_hot_state(
    observed: tuple[object, ...],
    expected: tuple[object, ...],
) -> bool:
    """Compare plan scalars by value and capability rows by identity."""
    if (
        not _trace_plan_hot_state_is_exact(observed)
        or not _trace_plan_hot_state_is_exact(expected)
    ):
        return False
    identity_indexes = frozenset((2, 6, 9))
    return all(
        (left is right if index in identity_indexes else left == right)
        for index, (left, right) in enumerate(zip(observed, expected))
    )


def _trace_plan_hot_state(plan: LiveParentPlan) -> tuple[object, ...]:
    """Return scalar/value fields that must not drift during a trace window."""
    return tuple(getattr(plan, name) for name in _TRACE_PLAN_HOT_FIELDS)


def _snapshot_trace_plan(plan: LiveParentPlan) -> _TracePlanSnapshot:
    """Deep-copy trace inputs, then authenticate that exact copy once."""
    if type(plan) is not LiveParentPlan:
        raise LiveParentError("trace plan has the wrong exact type")
    plan.attest_integrity()
    container_refs = tuple(
        getattr(plan, field_name) for field_name in _TRACE_PLAN_CONTAINER_FIELDS
    )
    hot_state = tuple(getattr(plan, name) for name in _TRACE_PLAN_HOT_FIELDS)
    live_object_policy = plan.live_object_policy
    ordered_startup_policy = plan.ordered_startup_policy
    trusted_ranges = tuple((start, end) for start, end in plan.trusted_ranges)
    executable_segments = tuple(
        ExecutableSegment(
            segment.virtual_address,
            segment.memory_size,
            segment.file_offset,
            segment.file_size,
            segment.flags,
            segment.alignment,
        )
        for segment in plan.executable_segments
    )
    code_instructions = tuple(
        CodeInstruction(instruction.address, bytes(instruction.raw_bytes))
        for instruction in plan.code_instructions
    )
    indirect_target_rips = tuple(plan.indirect_target_rips)
    blocks = tuple(
        TraceBlock(
            block.start_rip,
            block.end_rip,
            block.edge_kind,
            block.fallthrough_rip,
            block.direct_target_rip,
            block.rsp_delta,
            block.instruction_count,
            block.byte_digest,
            block.has_shadow_stack_control,
        )
        for block in plan.blocks
    )
    try:
        _validate_live_parent_plan_containers(
            trusted_ranges=trusted_ranges,
            executable_segments=executable_segments,
            code_instructions=code_instructions,
            indirect_target_rips=indirect_target_rips,
            blocks=blocks,
        )
        payload = _plan_payload(
            elf_snapshot_path=hot_state[1],
            elf_identity=hot_state[2],
            elf_sha256=hot_state[3],
            manifest_sha256=hot_state[4],
            runtime_app_path=hot_state[5],
            credential_policy=hot_state[6],
            launcher_path=hot_state[7],
            launcher_sha256=hot_state[8],
            launcher_identity=hot_state[9],
            caller_rip=hot_state[10],
            caller_call_rip=hot_state[11],
            caller_return_rip=hot_state[12],
            caller_call_byte_digest=hot_state[13],
            wrapper_rip=hot_state[14],
            target_entry_rip=hot_state[15],
            call_rip=hot_state[16],
            root_return_rip=hot_state[17],
            call_byte_digest=hot_state[18],
            trusted_ranges=trusted_ranges,
            executable_segments=executable_segments,
            code_instructions=code_instructions,
            indirect_target_rips=indirect_target_rips,
            blocks=blocks,
            max_steps=hot_state[19],
            max_attested_bytes=hot_state[20],
            max_attested_instructions=hot_state[21],
            live_object_policy=live_object_policy,
            ordered_startup_policy=ordered_startup_policy,
        )
    except (AttributeError, LiveParentError, TypeError, ValueError) as exc:
        raise LiveParentError("trace plan snapshot is forged or stale") from exc
    plan.attest_integrity()
    source_after = tuple(
        getattr(plan, name) for name in _TRACE_PLAN_HOT_FIELDS
    )
    if (
        hashlib.sha256(payload).hexdigest() != hot_state[22]
        or source_after != hot_state
        or plan.live_object_policy is not live_object_policy
        or plan.ordered_startup_policy is not ordered_startup_policy
        or any(
            getattr(plan, field_name, None) is not expected
            for field_name, expected in zip(
                _TRACE_PLAN_CONTAINER_FIELDS,
                container_refs,
            )
        )
    ):
        raise LiveParentError("trace plan changed while it was snapshotted")
    owned_code = tuple(
        _CodeInstructionSnapshot(item.address, item.raw_bytes)
        for item in code_instructions
    )
    owned_blocks = tuple(
        _TraceBlockSnapshot(
            block.start_rip,
            block.end_rip,
            block.edge_kind,
            block.fallthrough_rip,
            block.direct_target_rip,
            block.rsp_delta,
            block.instruction_count,
            block.byte_digest,
            block.has_shadow_stack_control,
        )
        for block in blocks
    )
    return _TracePlanSnapshot(
        plan_sha256=hot_state[22],
        call_rip=hot_state[16],
        target_entry_rip=hot_state[15],
        root_return_rip=hot_state[17],
        call_byte_digest=hot_state[18],
        trusted_ranges=trusted_ranges,
        code_instructions=owned_code,
        indirect_target_rips=indirect_target_rips,
        indirect_target_set=frozenset(indirect_target_rips),
        blocks=owned_blocks,
        max_steps=hot_state[19],
        max_attested_bytes=hot_state[20],
        max_attested_instructions=hot_state[21],
    )


def validate_ordered_startup_transitions(
    plan: LiveParentPlan,
    startup: OrderedStartupTransition,
    main: MainEntryAnchor,
) -> None:
    """Validate exact plan-bound anchors without claiming missing history.

    This check lives beside ``LiveParentPlan`` so its exact-type identity stays
    coupled to the module generation that imported it. Repository test helpers
    may replace the top-level ``src`` package graph between suites; consulting
    ``sys.modules`` here would then reject a valid older graph spuriously.
    """
    if type(plan) is not LiveParentPlan:
        raise OrderedStartupError("ordered-startup plan has the wrong exact type")
    plan.attest_integrity()
    policy = plan.ordered_startup_policy
    if type(policy) is not OrderedStartupPolicy:
        raise OrderedStartupError("ordered-startup capability is absent or forged")
    validate_ordered_startup_evidence(
        policy,
        plan.caller_rip,
        startup,
        main,
    )


def parse_proc_maps(text: str) -> tuple[RuntimeMap, ...]:
    """Parse bounded Linux maps text into a canonical immutable tuple."""
    if not isinstance(text, str):
        raise LiveParentError("proc maps must be text")
    if len(text.encode("utf-8", "strict")) > _MAX_MAPS_BYTES:
        raise LiveParentError("proc maps exceed hard byte capacity")
    rows: list[RuntimeMap] = []
    for raw in text.splitlines():
        match = _MAP_RE.fullmatch(raw)
        if match is None:
            raise LiveParentError("proc maps contain a malformed row")
        start, end, permissions, offset, device, inode, path = match.groups()
        try:
            row = RuntimeMap(
                int(start, 16),
                int(end, 16),
                permissions,
                int(offset, 16),
                device.casefold(),
                int(inode),
                path or "",
            )
        except ValueError as exc:
            raise LiveParentError("proc maps contain invalid values") from exc
        rows.append(row)
        if len(rows) > _MAX_MAPS:
            raise LiveParentError("proc maps exceed hard row capacity")
    if not rows or rows != sorted(rows):
        raise LiveParentError("proc maps must be nonempty and address ordered")
    for left, right in zip(rows, rows[1:]):
        if right.start < left.end:
            raise LiveParentError("proc maps overlap")
    return tuple(rows)


def _open_bound_file(
    path: str,
    *,
    label: str,
    max_bytes: int,
) -> tuple[int, SnapshotIdentity, str]:
    if not isinstance(path, str) or not os.path.isabs(path):
        raise LiveParentError(f"{label} path must be absolute")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise LiveParentError(
            f"{label} cannot be opened without following links"
        ) from exc
    try:
        identity, digest = _read_bound_descriptor(
            fd,
            path,
            label=label,
            max_bytes=max_bytes,
        )
        return fd, identity, digest
    except BaseException:
        os.close(fd)
        raise


def _read_bound_descriptor(
    fd: int,
    path: str,
    *,
    label: str,
    max_bytes: int,
    expected_identity: SnapshotIdentity | None = None,
    expected_digest: str | None = None,
) -> tuple[SnapshotIdentity, str]:
    try:
        opened = os.fstat(fd)
        bound = os.stat(path, follow_symlinks=False)
    except OSError as exc:
        message = (
            f"{label} identity cannot be read"
            if expected_identity is None
            else f"{label} changed after plan construction"
        )
        raise LiveParentError(message) from exc
    opened_identity = _identity(opened)
    if (
        not stat.S_ISREG(opened.st_mode)
        or not stat.S_ISREG(bound.st_mode)
        or opened_identity != _identity(bound)
        or opened.st_nlink != 1
        or not 0 < opened.st_size <= max_bytes
        or not opened.st_mode & 0o111
        or opened.st_mode & 0o022
    ):
        message = (
            f"{label} lacks one regular path identity"
            if expected_identity is None
            else f"{label} changed after plan construction"
        )
        raise LiveParentError(message)
    if expected_identity is not None and opened_identity != expected_identity:
        raise LiveParentError(f"{label} changed after plan construction")
    digest = hashlib.sha256()
    offset = 0
    while offset < opened.st_size:
        try:
            chunk = os.pread(fd, min(65536, opened.st_size - offset), offset)
        except OSError as exc:
            raise LiveParentError(f"{label} changed during hashing") from exc
        if not chunk:
            raise LiveParentError(f"{label} changed during hashing")
        digest.update(chunk)
        offset += len(chunk)
    try:
        grew = os.pread(fd, 1, opened.st_size)
        after = os.fstat(fd)
        rebound = os.stat(path, follow_symlinks=False)
    except OSError as exc:
        raise LiveParentError(f"{label} identity changed during hashing") from exc
    observed_digest = digest.hexdigest()
    if (
        grew
        or _identity(after) != opened_identity
        or _identity(rebound) != opened_identity
        or (expected_digest is not None and observed_digest != expected_digest)
    ):
        message = (
            f"{label} identity changed during hashing"
            if expected_identity is None
            else f"{label} changed after plan construction"
        )
        raise LiveParentError(message)
    return opened_identity, observed_digest


def _read_bound_file(
    path: str,
    *,
    label: str,
    max_bytes: int,
) -> tuple[SnapshotIdentity, str]:
    fd, identity, digest = _open_bound_file(
        path,
        label=label,
        max_bytes=max_bytes,
    )
    try:
        return identity, digest
    finally:
        os.close(fd)


def _identity_values(identity: SnapshotIdentity) -> list[int]:
    return [
        identity.device,
        identity.inode,
        identity.mode,
        identity.link_count,
        identity.uid,
        identity.gid,
        identity.size,
        identity.mtime_ns,
        identity.ctime_ns,
    ]


def _plan_payload(
    *,
    elf_snapshot_path: str,
    elf_identity: SnapshotIdentity,
    elf_sha256: str,
    manifest_sha256: str,
    runtime_app_path: str,
    credential_policy: CredentialPolicy,
    launcher_path: str,
    launcher_sha256: str,
    launcher_identity: SnapshotIdentity,
    caller_rip: int,
    caller_call_rip: int,
    caller_return_rip: int,
    caller_call_byte_digest: str,
    wrapper_rip: int,
    target_entry_rip: int,
    call_rip: int,
    root_return_rip: int,
    call_byte_digest: str,
    trusted_ranges: tuple[tuple[int, int], ...],
    executable_segments: tuple[ExecutableSegment, ...],
    code_instructions: tuple[CodeInstruction, ...],
    indirect_target_rips: tuple[int, ...],
    blocks: tuple[TraceBlock, ...],
    max_steps: int,
    max_attested_bytes: int,
    max_attested_instructions: int,
    live_object_policy: LiveObjectPolicy | None = None,
    ordered_startup_policy: OrderedStartupPolicy | None = None,
) -> bytes:
    payload = {
        "backend": BACKEND,
        "blocks": [
            {
                "byte_digest": block.byte_digest,
                "direct_target_rip": block.direct_target_rip,
                "edge_kind": block.edge_kind,
                "end_rip": block.end_rip,
                "fallthrough_rip": block.fallthrough_rip,
                "has_shadow_stack_control": block.has_shadow_stack_control,
                "instruction_count": block.instruction_count,
                "rsp_delta": block.rsp_delta,
                "start_rip": block.start_rip,
            }
            for block in blocks
        ],
        "caller_call_byte_digest": caller_call_byte_digest,
        "caller_call_rip": caller_call_rip,
        "caller_return_rip": caller_return_rip,
        "caller_rip": caller_rip,
        "call_byte_digest": call_byte_digest,
        "call_rip": call_rip,
        "credential_policy": {
            "candidate_gid": credential_policy.candidate_gid,
            "candidate_uid": credential_policy.candidate_uid,
            "cap_ambient": credential_policy.cap_ambient,
            "cap_bounding": credential_policy.cap_bounding,
            "cap_effective": credential_policy.cap_effective,
            "cap_inheritable": credential_policy.cap_inheritable,
            "cap_permitted": credential_policy.cap_permitted,
            "no_new_privs": credential_policy.no_new_privs,
            "seccomp_filter_delta": credential_policy.seccomp_filter_delta,
            "seccomp_mode": credential_policy.seccomp_mode,
            "supplementary_groups": list(
                credential_policy.supplementary_groups
            ),
        },
        "code_instructions": [
            [item.address, item.raw_bytes.hex()] for item in code_instructions
        ],
        "elf_identity": _identity_values(elf_identity),
        "elf_sha256": elf_sha256,
        "elf_snapshot_path": elf_snapshot_path,
        "executable_segments": [
            [
                segment.virtual_address,
                segment.memory_size,
                segment.file_offset,
                segment.file_size,
                segment.flags,
                segment.alignment,
            ]
            for segment in executable_segments
        ],
        "indirect_target_rips": list(indirect_target_rips),
        "launcher_identity": _identity_values(launcher_identity),
        "launcher_path": launcher_path,
        "launcher_sha256": launcher_sha256,
        "manifest_sha256": manifest_sha256,
        "max_attested_bytes": max_attested_bytes,
        "max_attested_instructions": max_attested_instructions,
        "max_steps": max_steps,
        "root_return_rip": root_return_rip,
        "runtime_app_path": runtime_app_path,
        "target_entry_rip": target_entry_rip,
        "trusted_ranges": [list(span) for span in trusted_ranges],
        "wrapper_rip": wrapper_rip,
    }
    if live_object_policy is not None:
        if type(live_object_policy) is not LiveObjectPolicy:
            raise LiveParentError("live-object policy has the wrong exact type")
        try:
            policy_sha256 = live_object_policy.digest()
        except (AttributeError, TypeError, ValueError) as exc:
            raise LiveParentError("live-object policy is forged or stale") from exc
        payload["live_object_policy"] = {
            "expected_closure_sha256": (
                live_object_policy.expected_closure_sha256
            ),
            "expected_kernel_policy_sha256": (
                live_object_policy.expected_kernel_policy_sha256
            ),
            "policy_sha256": policy_sha256,
        }
    if ordered_startup_policy is not None:
        if type(ordered_startup_policy) is not OrderedStartupPolicy:
            raise LiveParentError(
                "ordered-startup policy has the wrong exact type"
            )
        try:
            ordered_policy_sha256 = ordered_startup_policy.digest()
        except (AttributeError, TypeError, ValueError) as exc:
            raise LiveParentError(
                "ordered-startup policy is forged or stale"
            ) from exc
        payload["ordered_startup_policy"] = {
            "policy_sha256": ordered_policy_sha256,
        }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    if len(encoded) > _MAX_PLAN_BYTES:
        raise LiveParentError("live-parent plan exceeds hard byte capacity")
    return encoded


def make_live_parent_plan(
    held: HeldFinalElf,
    *,
    launcher_path: str,
    runtime_app_path: str = _DEFAULT_RUNTIME_APP_PATH,
    max_steps: int = 100_000,
    max_attested_bytes: int = _MAX_ATTESTED_BYTES,
    max_attested_instructions: int = _MAX_ATTESTED_INSTRUCTIONS,
    live_object_policy: LiveObjectPolicy | None = None,
    ordered_startup_policy: OrderedStartupPolicy | None = None,
) -> LiveParentPlan:
    """Bind held metadata and explicit execution paths into a parent plan."""
    if not isinstance(held, HeldFinalElf):
        raise LiveParentError("held must be HeldFinalElf")
    if type(max_steps) is not int or not 1 <= max_steps <= 1_000_000:
        raise LiveParentError("max_steps must be in [1, 1000000]")
    if (
        type(max_attested_bytes) is not int
        or not 1 <= max_attested_bytes <= _MAX_ATTESTED_BYTES
        or type(max_attested_instructions) is not int
        or not 1
        <= max_attested_instructions
        <= _MAX_ATTESTED_INSTRUCTIONS
    ):
        raise LiveParentError("attestation budgets are outside hard capacity")
    try:
        _bounded_line(runtime_app_path, "runtime app path")
    except ValueError as exc:
        raise LiveParentError("runtime app path is malformed") from exc
    if not os.path.isabs(runtime_app_path):
        raise LiveParentError("runtime app path must be absolute")
    if (
        os.path.normpath(runtime_app_path) != runtime_app_path
        or runtime_app_path.startswith("//")
    ):
        raise LiveParentError("runtime app path must be canonical")
    if live_object_policy is not None:
        if type(live_object_policy) is not LiveObjectPolicy:
            raise LiveParentError("live-object policy has the wrong exact type")
        try:
            live_object_policy.canonical_bytes()
        except (AttributeError, TypeError, ValueError) as exc:
            raise LiveParentError("live-object policy is forged or stale") from exc
    if ordered_startup_policy is not None:
        if type(ordered_startup_policy) is not OrderedStartupPolicy:
            raise LiveParentError(
                "ordered-startup policy has the wrong exact type"
            )
        try:
            ordered_startup_policy.canonical_bytes()
        except (AttributeError, TypeError, ValueError) as exc:
            raise LiveParentError(
                "ordered-startup policy is forged or stale"
            ) from exc
    try:
        held.attest()
    except ToolRunnerError as exc:
        raise LiveParentError("held ELF evidence is forged or stale") from exc
    elf_snapshot_path = held.snapshot_path
    elf_identity = held.snapshot_identity
    if held.elf_sha256 != held.manifest.elf_sha256:
        raise LiveParentError("held and manifest ELF digests differ")
    if live_object_policy is not None:
        root = live_object_policy.manifest.objects[0]
        if (
            live_object_policy.root_path != runtime_app_path
            or root.canonical_path != runtime_app_path
            or root.sha256 != held.elf_sha256
        ):
            raise LiveParentError(
                "live-object policy root differs from the runtime held ELF"
            )
    if ordered_startup_policy is not None:
        try:
            _validate_ordered_startup_policy_binding(
                ordered_policy=ordered_startup_policy,
                live_object_policy=live_object_policy,
                runtime_app_path=runtime_app_path,
                elf_sha256=held.elf_sha256,
                caller_rip=held.caller_call.wrapper_rip,
            )
        except ValueError as exc:
            raise LiveParentError(
                "ordered-startup policy does not bind this held plan"
            ) from exc
    launcher_identity, launcher_sha256 = _read_bound_file(
        launcher_path,
        label="launcher",
        max_bytes=_MAX_TRUSTED_EXEC_BYTES,
    )
    block_map = trace_blocks_from_manifest(held.manifest)
    caller_edge = held.caller_call
    edge = held.direct_call
    if caller_edge.target_rip != edge.wrapper_rip:
        raise LiveParentError("bound caller does not enter the trusted wrapper")
    if edge.target_rip not in block_map:
        raise LiveParentError("bound target lacks candidate trace block")
    callers = [
        entry
        for entry in held.manifest.function_entries
        if entry.address == caller_edge.wrapper_rip and entry.selected_root
    ]
    wrappers = [
        entry
        for entry in held.manifest.function_entries
        if entry.address == edge.wrapper_rip and entry.selected_root
    ]
    trusted_entries = tuple(
        entry.address
        for entry in held.manifest.function_entries
        if entry.selected_root
    )
    if (
        len(callers) != 1
        or len(wrappers) != 1
        or trusted_entries
        != tuple(sorted((caller_edge.wrapper_rip, edge.wrapper_rip)))
    ):
        raise LiveParentError(
            "bound caller/wrapper lack exact trusted manifest scopes"
        )
    caller = callers[0]
    wrapper = wrappers[0]
    if not (
        caller.address
        <= caller_edge.call_rip
        < caller_edge.return_rip
        < caller.end_rip
    ):
        raise LiveParentError("bound call/return lies outside trusted caller")
    if not wrapper.address <= edge.call_rip < edge.return_rip < wrapper.end_rip:
        raise LiveParentError("bound call/return lies outside trusted wrapper")
    caller_call_matches = [
        item
        for item in held.manifest.instructions
        if (
            item.address == caller_edge.call_rip
            and item.end_rip == caller_edge.return_rip
            and item.terminator == "call_direct"
            and item.target_scope == "candidate"
            and item.direct_target_rip == caller_edge.target_rip
            and item.byte_digest == caller_edge.byte_digest
        )
    ]
    if len(caller_call_matches) != 1:
        raise LiveParentError(
            "bound caller direct-call metadata is stale or ambiguous"
        )
    call_matches = [
        item
        for item in held.manifest.instructions
        if (
            item.address == edge.call_rip
            and item.end_rip == edge.return_rip
            and item.terminator == "call_direct"
            and item.target_scope == "candidate"
            and item.direct_target_rip == edge.target_rip
            and item.byte_digest == edge.byte_digest
        )
    ]
    if len(call_matches) != 1:
        raise LiveParentError("bound direct-call metadata is stale or ambiguous")
    trusted_ranges = tuple(sorted((
        (caller.address, caller.end_rip),
        (wrapper.address, wrapper.end_rip),
    )))
    blocks = tuple(block_map[address] for address in sorted(block_map))
    code_instructions = tuple(
        CodeInstruction(item.address, item.raw_bytes)
        for item in held.manifest.instructions
    )
    indirect_target_rips = held.manifest.indirect_entry_rips
    if len(indirect_target_rips) > MAX_INDIRECT_TARGETS:
        raise LiveParentError("indirect target policy exceeds trace capacity")
    manifest_sha256 = held.manifest.digest()
    payload = _plan_payload(
        elf_snapshot_path=elf_snapshot_path,
        elf_identity=elf_identity,
        elf_sha256=held.elf_sha256,
        manifest_sha256=manifest_sha256,
        runtime_app_path=runtime_app_path,
        credential_policy=PHASE1D1_CREDENTIAL_POLICY,
        launcher_path=launcher_path,
        launcher_sha256=launcher_sha256,
        launcher_identity=launcher_identity,
        caller_rip=caller_edge.wrapper_rip,
        caller_call_rip=caller_edge.call_rip,
        caller_return_rip=caller_edge.return_rip,
        caller_call_byte_digest=caller_edge.byte_digest,
        wrapper_rip=edge.wrapper_rip,
        target_entry_rip=edge.target_rip,
        call_rip=edge.call_rip,
        root_return_rip=edge.return_rip,
        call_byte_digest=edge.byte_digest,
        trusted_ranges=trusted_ranges,
        executable_segments=held.manifest.executable_segments,
        code_instructions=code_instructions,
        indirect_target_rips=indirect_target_rips,
        blocks=blocks,
        max_steps=max_steps,
        max_attested_bytes=max_attested_bytes,
        max_attested_instructions=max_attested_instructions,
        live_object_policy=live_object_policy,
        ordered_startup_policy=ordered_startup_policy,
    )
    held.attest()
    launcher_hold = _HeldLauncher.open(launcher_path)
    if not launcher_hold.matches(
        launcher_path,
        launcher_identity,
        launcher_sha256,
    ):
        launcher_hold.close_unleased()
        raise LiveParentError("launcher changed during plan construction")
    try:
        return LiveParentPlan(
            backend=BACKEND,
            elf_snapshot_path=elf_snapshot_path,
            elf_identity=elf_identity,
            elf_sha256=held.elf_sha256,
            manifest_sha256=manifest_sha256,
            runtime_app_path=runtime_app_path,
            credential_policy=PHASE1D1_CREDENTIAL_POLICY,
            launcher_path=launcher_path,
            launcher_sha256=launcher_sha256,
            launcher_identity=launcher_identity,
            caller_rip=caller_edge.wrapper_rip,
            caller_call_rip=caller_edge.call_rip,
            caller_return_rip=caller_edge.return_rip,
            caller_call_byte_digest=caller_edge.byte_digest,
            wrapper_rip=edge.wrapper_rip,
            target_entry_rip=edge.target_rip,
            call_rip=edge.call_rip,
            root_return_rip=edge.return_rip,
            call_byte_digest=edge.byte_digest,
            trusted_ranges=trusted_ranges,
            executable_segments=held.manifest.executable_segments,
            code_instructions=code_instructions,
            indirect_target_rips=indirect_target_rips,
            blocks=blocks,
            max_steps=max_steps,
            max_attested_bytes=max_attested_bytes,
            max_attested_instructions=max_attested_instructions,
            plan_sha256=hashlib.sha256(payload).hexdigest(),
            live_object_policy=live_object_policy,
            ordered_startup_policy=ordered_startup_policy,
            _launcher_hold=launcher_hold,
        )
    except BaseException:
        launcher_hold.close_unleased()
        raise


def attest_held_elf(plan: LiveParentPlan) -> None:
    """Rehash the still-live private held path before initial execution."""
    identity, digest = _read_bound_file(
        plan.elf_snapshot_path,
        label="held ELF",
        max_bytes=_MAX_HELD_ELF_BYTES,
    )
    if identity != plan.elf_identity or digest != plan.elf_sha256:
        raise LiveParentError("held ELF changed after plan construction")


def attest_launcher(plan: LiveParentPlan) -> None:
    """Recheck the same descriptor-held launcher bound into ``plan``."""
    if not isinstance(plan, LiveParentPlan):
        raise LiveParentError("plan must be a LiveParentPlan")
    launcher_hold = plan._launcher_hold
    if (
        type(launcher_hold) is not _HeldLauncher
        or not launcher_hold.matches(
            plan.launcher_path,
            plan.launcher_identity,
            plan.launcher_sha256,
        )
    ):
        raise LiveParentError("launcher hold does not match live-parent plan")
    plan._launcher_lease.attest()


def _snapshot_bytes(snapshot: RuntimeSnapshot) -> bytes:
    """Serialize one complete bounded snapshot without omitting text fields."""
    payload = {
        "credentials": {
            "cap_ambient": snapshot.credentials.cap_ambient,
            "cap_bounding": snapshot.credentials.cap_bounding,
            "cap_effective": snapshot.credentials.cap_effective,
            "cap_inheritable": snapshot.credentials.cap_inheritable,
            "cap_permitted": snapshot.credentials.cap_permitted,
            "gids": list(snapshot.credentials.gids),
            "no_new_privs": snapshot.credentials.no_new_privs,
            "seccomp_filters": snapshot.credentials.seccomp_filters,
            "seccomp_mode": snapshot.credentials.seccomp_mode,
            "supplementary_groups": list(
                snapshot.credentials.supplementary_groups
            ),
            "uids": list(snapshot.credentials.uids),
        },
        "executable": [
            snapshot.executable.target,
            snapshot.executable.device,
            snapshot.executable.inode,
            snapshot.executable.sha256,
        ],
        "fds": [
            [row.number, row.target, row.flags, row.device, row.inode]
            for row in snapshot.fds
        ],
        "maps": [
            [
                row.start,
                row.end,
                row.permissions,
                row.file_offset,
                row.device,
                row.inode,
                row.path,
            ]
            for row in snapshot.maps
        ],
        "start_time_ticks": snapshot.start_time_ticks,
        "tids": list(snapshot.tids),
        "tracee_pid": snapshot.tracee_pid,
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    if len(encoded) > _MAX_SNAPSHOT_BYTES:
        raise ValueError("runtime snapshot exceeds hard byte capacity")
    return encoded


def _clone_runtime_snapshot(
    snapshot: RuntimeSnapshot,
) -> tuple[RuntimeSnapshot, bytes]:
    """Deep-clone one validated snapshot and bind its source bytes two-sided."""
    if type(snapshot) is not RuntimeSnapshot:
        raise LiveParentError("runtime snapshot has the wrong exact type")
    try:
        snapshot.__post_init__()
        snapshot.executable.__post_init__()
        snapshot.credentials.__post_init__()
        for row in snapshot.maps:
            row.__post_init__()
        for row in snapshot.fds:
            row.__post_init__()
        source_bytes = _snapshot_bytes(snapshot)
        executable = RuntimeExecutable(
            str(snapshot.executable.target),
            str(snapshot.executable.device),
            snapshot.executable.inode,
            str(snapshot.executable.sha256),
        )
        maps = tuple(
            RuntimeMap(
                row.start,
                row.end,
                str(row.permissions),
                row.file_offset,
                str(row.device),
                row.inode,
                str(row.path),
            )
            for row in snapshot.maps
        )
        fds = tuple(
            RuntimeFd(
                row.number,
                str(row.target),
                row.flags,
                str(row.device),
                row.inode,
            )
            for row in snapshot.fds
        )
        credentials = RuntimeCredentials(
            tuple(value for value in snapshot.credentials.uids),
            tuple(value for value in snapshot.credentials.gids),
            tuple(
                value
                for value in snapshot.credentials.supplementary_groups
            ),
            snapshot.credentials.cap_inheritable,
            snapshot.credentials.cap_permitted,
            snapshot.credentials.cap_effective,
            snapshot.credentials.cap_bounding,
            snapshot.credentials.cap_ambient,
            snapshot.credentials.no_new_privs,
            snapshot.credentials.seccomp_mode,
            snapshot.credentials.seccomp_filters,
        )
        owned = RuntimeSnapshot(
            snapshot.tracee_pid,
            snapshot.start_time_ticks,
            executable,
            maps,
            tuple(value for value in snapshot.tids),
            fds,
            credentials=credentials,
        )
        if _snapshot_bytes(snapshot) != source_bytes or _snapshot_bytes(owned) != source_bytes:
            raise ValueError("runtime snapshot changed while it was cloned")
    except (AttributeError, TypeError, ValueError) as exc:
        raise LiveParentError("runtime snapshot is forged, stale, or unstable") from exc
    return owned, source_bytes


def runtime_snapshot_digest(snapshot: RuntimeSnapshot) -> str:
    """Return the one canonical digest used for snapshot and object binding."""
    if type(snapshot) is not RuntimeSnapshot:
        raise ValueError("runtime snapshot digest requires an exact snapshot")
    return hashlib.sha256(_snapshot_bytes(snapshot)).hexdigest()


def _reattest_runtime_object_seal(
    policy: LiveObjectPolicy,
    object_seal: RuntimeObjectSeal,
) -> None:
    """Remint one seal from policy inputs and require exact canonical identity."""
    try:
        policy.digest()
        encoded = object_seal.canonical_bytes()
        reminted = validate_runtime_object_bijection(
            policy.manifest,
            object_seal.held_objects,
            object_seal.maps,
            object_seal.writable_fds,
            expected_closure_sha256=policy.expected_closure_sha256,
            expected_kernel_policy_sha256=(
                policy.expected_kernel_policy_sha256
            ),
            kernel_policy=policy.kernel_policy,
            snapshot_pid=object_seal.snapshot_pid,
            snapshot_start_time_ticks=(
                object_seal.snapshot_start_time_ticks
            ),
            snapshot_sha256=object_seal.snapshot_sha256,
        )
        if (
            reminted.canonical_bytes() != encoded
            or reminted.digest() != object_seal.digest()
        ):
            raise ValueError("runtime object seal remint differs")
    except (AttributeError, TypeError, ValueError) as exc:
        raise LiveParentError(
            "runtime binding object seal is forged or stale"
        ) from exc


def _require_object_seal_snapshot_binding(
    object_seal: RuntimeObjectSeal,
    *,
    tracee_pid: int,
    start_time_ticks: int,
    snapshot_sha256: str,
) -> None:
    if (
        object_seal.snapshot_pid,
        object_seal.snapshot_start_time_ticks,
        object_seal.snapshot_sha256,
    ) != (tracee_pid, start_time_ticks, snapshot_sha256):
        raise LiveParentError(
            "runtime object seal belongs to a different stopped snapshot"
        )


def _snapshot_runtime_environment_evidence(
    evidence: RuntimeEnvironmentEvidence,
) -> RuntimeEnvironmentEvidence:
    """Copy caller-owned app-exec evidence into one exact immutable value."""
    if type(evidence) is not RuntimeEnvironmentEvidence:
        raise LiveParentError("runtime environment evidence has the wrong type")
    try:
        snapshot = RuntimeEnvironmentEvidence(
            schema_version=evidence.schema_version,
            tracee_pid=evidence.tracee_pid,
            start_time_ticks=evidence.start_time_ticks,
            executable_sha256=evidence.executable_sha256,
            environment_entry_count=evidence.environment_entry_count,
            raw_environment=evidence.raw_environment,
            environment_sha256=evidence.environment_sha256,
            loader_policy_sha256=evidence.loader_policy_sha256,
            closure_sha256=evidence.closure_sha256,
            live_object_policy_sha256=(
                evidence.live_object_policy_sha256
            ),
            bind_now=evidence.bind_now,
        )
        if snapshot.canonical_bytes() != evidence.canonical_bytes():
            raise ValueError("runtime environment evidence changed")
    except (AttributeError, TypeError, ValueError) as exc:
        raise LiveParentError(
            "runtime environment evidence is malformed or stale"
        ) from exc
    return snapshot


def _reattest_runtime_environment_seal(
    policy: LiveObjectPolicy,
    seal: RuntimeEnvironmentSeal,
) -> None:
    """Recompute one small provenance seal without trusting public fields."""
    if type(policy) is not LiveObjectPolicy or type(seal) is not RuntimeEnvironmentSeal:
        raise LiveParentError("runtime environment seal has the wrong exact type")
    try:
        policy.canonical_bytes()
        reminted = RuntimeEnvironmentSeal(
            _PROVENANCE_TOKEN,
            plan_sha256=seal.plan_sha256,
            app_exec_record_sha256=seal.app_exec_record_sha256,
            live_object_policy_sha256=seal.live_object_policy_sha256,
            loader_policy_sha256=seal.loader_policy_sha256,
            environment_sha256=seal.environment_sha256,
            closure_sha256=seal.closure_sha256,
            object_seal_sha256=seal.object_seal_sha256,
            snapshot_pid=seal.snapshot_pid,
            snapshot_start_time_ticks=seal.snapshot_start_time_ticks,
            snapshot_sha256=seal.snapshot_sha256,
            environment=seal.environment,
        )
        expected_raw_environment = b"".join(
            f"{name}={value}".encode("ascii") + b"\0"
            for name, value in policy.loader_policy.environment
        )
        expected_record = RuntimeEnvironmentEvidence(
            schema_version=1,
            tracee_pid=seal.snapshot_pid,
            start_time_ticks=seal.snapshot_start_time_ticks,
            executable_sha256=policy.manifest.objects[0].sha256,
            environment_entry_count=len(policy.loader_policy.environment),
            raw_environment=expected_raw_environment,
            environment_sha256=policy.loader_policy.environment_sha256,
            loader_policy_sha256=policy.loader_policy.digest(),
            closure_sha256=policy.expected_closure_sha256,
            live_object_policy_sha256=policy.digest(),
            bind_now=True,
        )
        digest_values = (
            seal.plan_sha256,
            seal.app_exec_record_sha256,
            seal.live_object_policy_sha256,
            seal.loader_policy_sha256,
            seal.environment_sha256,
            seal.closure_sha256,
            seal.object_seal_sha256,
            seal.snapshot_sha256,
            seal.seal_sha256,
        )
        if (
            getattr(seal, "_provenance", None) is not _PROVENANCE_TOKEN
            or any(
                type(value) is not str
                or _SHA256_RE.fullmatch(value) is None
                for value in digest_values
            )
            or not _is_positive_uint64(seal.snapshot_pid)
            or not _is_positive_uint64(seal.snapshot_start_time_ticks)
            or not _same_exact_runtime_environment(
                seal.environment,
                policy.loader_policy.environment,
            )
            or seal.schema_version != 1
            or seal.backend != _RUNTIME_ENVIRONMENT_SEAL_BACKEND
            or seal.snapshot_only is not True
            or seal.live_object_policy_sha256 != policy.digest()
            or seal.app_exec_record_sha256 != expected_record.digest()
            or seal.loader_policy_sha256 != policy.loader_policy.digest()
            or seal.environment_sha256
            != policy.loader_policy.environment_sha256
            or seal.closure_sha256 != policy.expected_closure_sha256
            or seal.canonical_bytes() != reminted.canonical_bytes()
            or seal.seal_sha256 != reminted.seal_sha256
            or seal.digest() != seal.seal_sha256
        ):
            raise ValueError("runtime environment seal differs from remint")
    except (AttributeError, TypeError, ValueError) as exc:
        raise LiveParentError("runtime environment seal is forged or stale") from exc


def _mint_runtime_environment_seal(
    plan: LiveParentPlan,
    snapshot: RuntimeSnapshot,
    object_seal: RuntimeObjectSeal,
    evidence: RuntimeEnvironmentEvidence,
) -> RuntimeEnvironmentSeal:
    """Mint exact app-exec evidence into one stopped-snapshot seal."""
    if type(plan) is not LiveParentPlan or type(snapshot) is not RuntimeSnapshot:
        raise LiveParentError("runtime environment seal inputs have wrong types")
    policy = plan.live_object_policy
    if not _live_object_policy_is_eager(policy) or type(policy) is not LiveObjectPolicy:
        raise LiveParentError("runtime environment seal requires an eager policy")
    if type(object_seal) is not RuntimeObjectSeal:
        raise LiveParentError("runtime environment seal requires an object seal")
    observed = _snapshot_runtime_environment_evidence(evidence)
    _reattest_runtime_object_seal(policy, object_seal)
    snapshot_sha256 = runtime_snapshot_digest(snapshot)
    _require_object_seal_snapshot_binding(
        object_seal,
        tracee_pid=snapshot.tracee_pid,
        start_time_ticks=snapshot.start_time_ticks,
        snapshot_sha256=snapshot_sha256,
    )
    expected_raw = b"".join(
        f"{name}={value}".encode("ascii") + b"\0"
        for name, value in policy.loader_policy.environment
    )
    if (
        observed.tracee_pid != snapshot.tracee_pid
        or observed.start_time_ticks != snapshot.start_time_ticks
        or observed.executable_sha256 != plan.elf_sha256
        or observed.environment_entry_count
        != len(policy.loader_policy.environment)
        or observed.raw_environment != expected_raw
        or observed.environment != policy.loader_policy.environment
        or observed.environment_sha256
        != policy.loader_policy.environment_sha256
        or observed.loader_policy_sha256 != policy.loader_policy.digest()
        or observed.closure_sha256 != policy.expected_closure_sha256
        or observed.live_object_policy_sha256 != policy.digest()
        or observed.bind_now is not True
        or policy.loader_policy.bind_now is not True
        or object_seal.closure_sha256 != policy.expected_closure_sha256
    ):
        raise LiveParentError(
            "runtime environment evidence differs from plan or snapshot"
        )
    seal = RuntimeEnvironmentSeal(
        _PROVENANCE_TOKEN,
        plan_sha256=plan.plan_sha256,
        app_exec_record_sha256=observed.digest(),
        live_object_policy_sha256=policy.digest(),
        loader_policy_sha256=policy.loader_policy.digest(),
        environment_sha256=policy.loader_policy.environment_sha256,
        closure_sha256=policy.expected_closure_sha256,
        object_seal_sha256=object_seal.digest(),
        snapshot_pid=snapshot.tracee_pid,
        snapshot_start_time_ticks=snapshot.start_time_ticks,
        snapshot_sha256=snapshot_sha256,
        environment=observed.environment,
    )
    _reattest_runtime_environment_seal(policy, seal)
    return seal


def _bind_runtime_environment_seal(
    plan: LiveParentPlan,
    snapshot: RuntimeSnapshot,
    object_seal: RuntimeObjectSeal | None,
    environment_seal: RuntimeEnvironmentSeal | None,
) -> tuple[str | None, str | None, str | None]:
    """Require environment evidence exactly for the eager object profile."""
    policy = plan.live_object_policy
    eager = _live_object_policy_is_eager(policy)
    if not eager:
        if environment_seal is not None:
            raise LiveParentError(
                "historical plan cannot accept a runtime environment seal"
            )
        return None, None, None
    if type(policy) is not LiveObjectPolicy:
        raise LiveParentError("eager environment policy is forged")
    if environment_seal is None:
        raise LiveParentError("eager policy requires a runtime environment seal")
    if type(object_seal) is not RuntimeObjectSeal:
        raise LiveParentError("runtime environment seal lacks an object seal")
    _reattest_runtime_environment_seal(policy, environment_seal)
    snapshot_sha256 = runtime_snapshot_digest(snapshot)
    if (
        environment_seal.plan_sha256 != plan.plan_sha256
        or environment_seal.object_seal_sha256 != object_seal.digest()
        or environment_seal.snapshot_pid != snapshot.tracee_pid
        or environment_seal.snapshot_start_time_ticks
        != snapshot.start_time_ticks
        or environment_seal.snapshot_sha256 != snapshot_sha256
    ):
        raise LiveParentError(
            "runtime environment seal belongs to a different snapshot or object"
        )
    return (
        environment_seal.environment_sha256,
        environment_seal.loader_policy_sha256,
        environment_seal.digest(),
    )


def _require_binding(
    plan: LiveParentPlan,
    binding: RuntimeBinding,
    *,
    verify_plan: bool = False,
) -> None:
    if type(plan) is not LiveParentPlan or type(binding) is not RuntimeBinding:
        raise LiveParentError("runtime binding inputs have wrong types")
    _snapshot_runtime_binding(binding)
    if verify_plan:
        plan.attest_integrity()
        attest_held_elf(plan)
        attest_launcher(plan)
    policy = plan.live_object_policy
    bound_object_seal = getattr(binding, "_object_seal", None)
    bound_environment_seal = getattr(binding, "_environment_seal", None)
    if policy is None:
        expected_object_digests: tuple[str | None, str | None] = (None, None)
        expected_object_seal_sha256: str | None = None
    else:
        if type(bound_object_seal) is not RuntimeObjectSeal:
            raise LiveParentError("runtime binding object seal is missing or forged")
        _reattest_runtime_object_seal(policy, bound_object_seal)
        _require_object_seal_snapshot_binding(
            bound_object_seal,
            tracee_pid=binding.tracee_pid,
            start_time_ticks=binding.start_time_ticks,
            snapshot_sha256=binding.snapshot_sha256,
        )
        expected_object_digests = (
            policy.expected_closure_sha256,
            policy.expected_kernel_policy_sha256,
        )
        if (
            bound_object_seal.closure_sha256 != expected_object_digests[0]
            or bound_object_seal.kernel_policy != policy.kernel_policy
            or bound_object_seal.kernel_policy.digest()
            != expected_object_digests[1]
        ):
            raise LiveParentError(
                "runtime binding object seal belongs to a different policy"
            )
        expected_object_seal_sha256 = bound_object_seal.digest()
    if _live_object_policy_is_eager(policy):
        if type(policy) is not LiveObjectPolicy or type(
            bound_environment_seal
        ) is not RuntimeEnvironmentSeal:
            raise LiveParentError(
                "runtime binding environment seal is missing or forged"
            )
        _reattest_runtime_environment_seal(policy, bound_environment_seal)
        if (
            bound_environment_seal.plan_sha256 != plan.plan_sha256
            or bound_environment_seal.object_seal_sha256
            != expected_object_seal_sha256
            or bound_environment_seal.snapshot_pid != binding.tracee_pid
            or bound_environment_seal.snapshot_start_time_ticks
            != binding.start_time_ticks
            or bound_environment_seal.snapshot_sha256
            != binding.snapshot_sha256
        ):
            raise LiveParentError(
                "runtime binding environment seal belongs to another plan"
            )
        expected_environment_digests: tuple[
            str | None, str | None, str | None
        ] = (
            policy.loader_policy.environment_sha256,
            policy.loader_policy.digest(),
            bound_environment_seal.digest(),
        )
    else:
        if bound_environment_seal is not None:
            raise LiveParentError(
                "historical runtime binding gained environment evidence"
            )
        expected_environment_digests = (None, None, None)
    binding_object_seal_sha256 = getattr(binding, "object_seal_sha256", None)
    if (
        getattr(binding, "_provenance", None) is not _PROVENANCE_TOKEN
        or not hasattr(binding, "plan_sha256")
        or getattr(binding, "_plan", None) is not plan
        or binding.plan_sha256 != plan.plan_sha256
        or binding.elf_sha256 != plan.elf_sha256
        or binding.runtime_app_path != plan.runtime_app_path
        or (
            getattr(binding, "closure_sha256", None),
            getattr(binding, "kernel_policy_sha256", None),
        )
        != expected_object_digests
        or binding_object_seal_sha256 != expected_object_seal_sha256
        or (
            getattr(binding, "environment_sha256", None),
            getattr(binding, "loader_policy_sha256", None),
            getattr(binding, "environment_seal_sha256", None),
        )
        != expected_environment_digests
        or (policy is None and bound_object_seal is not None)
        or (
            policy is not None
            and (
                type(binding_object_seal_sha256) is not str
                or _SHA256_RE.fullmatch(binding_object_seal_sha256) is None
            )
        )
    ):
        raise LiveParentError("runtime binding belongs to a different plan")


def _bind_runtime_object_seal(
    plan: LiveParentPlan,
    snapshot: RuntimeSnapshot,
    object_seal: RuntimeObjectSeal | None,
) -> tuple[str | None, str | None, str | None]:
    """Bind one provenance-minted object seal to the exact runtime snapshot."""
    policy = plan.live_object_policy
    if policy is None:
        if object_seal is not None:
            raise LiveParentError("legacy plan cannot accept a runtime object seal")
        return None, None, None
    if object_seal is None:
        raise LiveParentError("live-object policy requires a runtime object seal")
    if type(object_seal) is not RuntimeObjectSeal:
        raise LiveParentError("runtime object seal has the wrong exact type")
    _reattest_runtime_object_seal(policy, object_seal)
    if (
        object_seal.closure_sha256 != policy.expected_closure_sha256
        or object_seal.kernel_policy != policy.kernel_policy
        or object_seal.kernel_policy.digest()
        != policy.expected_kernel_policy_sha256
    ):
        raise LiveParentError("runtime object seal differs from the plan policy")

    if not object_seal.held_objects:
        raise LiveParentError("runtime object seal lacks the root held object")
    root = object_seal.held_objects[0]
    executable = snapshot.executable
    if (
        root.object_index != 0
        or root.canonical_path != policy.root_path
        or root.canonical_path != executable.target
        or root.sha256 != plan.elf_sha256
        or root.sha256 != executable.sha256
        or root.device != executable.device
        or root.inode != executable.inode
    ):
        raise LiveParentError(
            "runtime root held object differs from the executed image"
        )

    try:
        projected_maps = tuple(
            RuntimeMap(
                row.start,
                row.end,
                row.permissions,
                row.file_offset,
                row.device,
                row.inode,
                row.path,
            )
            for row in object_seal.maps
        )
        projected_writable_fds = tuple(
            RuntimeWritableFd(row.number, row.target, row.device, row.inode)
            for row in snapshot.fds
            if row.flags & os.O_ACCMODE in {os.O_WRONLY, os.O_RDWR}
        )
    except ValueError as exc:
        raise LiveParentError("runtime object seal projection is malformed") from exc
    if projected_maps != snapshot.maps:
        raise LiveParentError(
            "runtime object seal maps differ from the complete runtime snapshot"
        )
    if projected_writable_fds != object_seal.writable_fds:
        raise LiveParentError(
            "runtime object seal writable fds differ from complete fd flags"
        )
    _require_object_seal_snapshot_binding(
        object_seal,
        tracee_pid=snapshot.tracee_pid,
        start_time_ticks=snapshot.start_time_ticks,
        snapshot_sha256=runtime_snapshot_digest(snapshot),
    )
    return (
        object_seal.closure_sha256,
        object_seal.kernel_policy.digest(),
        object_seal.digest(),
    )


def _attest_runtime_span(
    plan: LiveParentPlan | _TracePlanSnapshot,
    start_rip: int,
    end_rip: int,
    read_memory: Callable[[int, int], bytes],
) -> tuple[bytes, int]:
    if not callable(read_memory):
        raise LiveParentError("read_memory must be callable")
    index = plan.code_index(start_rip)
    if index is None or end_rip <= start_rip:
        raise LiveParentError("runtime span lacks canonical expected code")
    try:
        data = read_memory(start_rip, end_rip - start_rip)
    except Exception as exc:
        raise LiveParentError("runtime instruction bytes could not be read") from exc
    if not isinstance(data, bytes) or len(data) != end_rip - start_rip:
        raise LiveParentError("runtime instruction read was short or malformed")
    view = memoryview(data)
    current = start_rip
    offset = 0
    instruction_count = 0
    while current < end_rip:
        if index >= len(plan.code_instructions):
            raise LiveParentError("runtime span crosses a canonical decode gap")
        instruction = plan.code_instructions[index]
        if instruction.address != current or instruction.end_rip > end_rip:
            raise LiveParentError("runtime span crosses a canonical decode gap")
        size = len(instruction.raw_bytes)
        if view[offset:offset + size] != instruction.raw_bytes:
            raise LiveParentError("runtime instruction bytes changed")
        current = instruction.end_rip
        offset += size
        index += 1
        instruction_count += 1
    if current != end_rip:
        raise LiveParentError("runtime span ends mid-instruction")
    return data, instruction_count


def attest_runtime_call(
    plan: LiveParentPlan | _TracePlanSnapshot,
    read_memory: Callable[[int, int], bytes],
) -> None:
    """Bind the live trusted E8 bytes before the target-call transition."""
    data, _instruction_count = _attest_runtime_span(
        plan,
        plan.call_rip,
        plan.root_return_rip,
        read_memory,
    )
    if hashlib.sha256(data).hexdigest() != plan.call_byte_digest:
        raise LiveParentError("runtime trusted CALL bytes changed")


def bind_runtime_snapshot(
    plan: LiveParentPlan,
    snapshot: RuntimeSnapshot,
    read_memory: Callable[[int, int], bytes],
    object_seal: RuntimeObjectSeal | None = None,
    environment_seal: RuntimeEnvironmentSeal | None = None,
) -> RuntimeBinding:
    """Validate/freeze one stopped single-thread post-loader snapshot."""
    if type(plan) is not LiveParentPlan or type(snapshot) is not RuntimeSnapshot:
        raise LiveParentError("runtime binding inputs have wrong types")
    plan.attest_integrity()
    plan_hot_state = tuple(
        getattr(plan, name) for name in _TRACE_PLAN_HOT_FIELDS
    )
    plan_container_refs = tuple(
        getattr(plan, name) for name in _TRACE_PLAN_CONTAINER_FIELDS
    )
    source_snapshot = snapshot
    snapshot, source_snapshot_bytes = _clone_runtime_snapshot(snapshot)
    attest_held_elf(plan)
    attest_launcher(plan)
    (
        closure_sha256,
        kernel_policy_sha256,
        object_seal_sha256,
    ) = _bind_runtime_object_seal(plan, snapshot, object_seal)
    (
        environment_sha256,
        loader_policy_sha256,
        environment_seal_sha256,
    ) = _bind_runtime_environment_seal(
        plan,
        snapshot,
        object_seal,
        environment_seal,
    )
    object_seal_baseline = (
        None
        if object_seal is None
        else (
            id(object_seal),
            object_seal.canonical_bytes(),
            object_seal.digest(),
        )
    )
    environment_seal_baseline = (
        None
        if environment_seal is None
        else (
            id(environment_seal),
            environment_seal.canonical_bytes(),
            environment_seal.digest(),
        )
    )
    policy = plan.credential_policy
    credentials = snapshot.credentials
    expected_uids = (policy.candidate_uid,) * 4
    expected_gids = (policy.candidate_gid,) * 4
    if (
        credentials.uids != expected_uids
        or credentials.gids != expected_gids
        or credentials.supplementary_groups != policy.supplementary_groups
        or credentials.cap_inheritable != policy.cap_inheritable
        or credentials.cap_permitted != policy.cap_permitted
        or credentials.cap_effective != policy.cap_effective
        or credentials.cap_bounding != policy.cap_bounding
        or credentials.cap_ambient != policy.cap_ambient
        or credentials.no_new_privs != policy.no_new_privs
        or credentials.seccomp_mode != policy.seccomp_mode
        or credentials.seccomp_filters < 1 + policy.seccomp_filter_delta
    ):
        raise LiveParentError("runtime credentials differ from plan policy")
    if snapshot.tids != (snapshot.tracee_pid,):
        raise LiveParentError("Phase-1 runtime requires exactly one root thread")
    if any(_PROC_MEM_RE.match(row.target) for row in snapshot.fds):
        raise LiveParentError("tracee retained a proc-mem descriptor")
    if any("w" in row.permissions and "x" in row.permissions for row in snapshot.maps):
        raise LiveParentError("runtime contains a writable-executable map")
    runtime_identity = (
        snapshot.executable.device,
        snapshot.executable.inode,
    )
    if any(
        _is_unsafe_foreign_executable_map(row, runtime_identity)
        for row in snapshot.maps
    ):
        raise LiveParentError("runtime contains an unsafe foreign executable map")
    if snapshot.executable.sha256 != plan.elf_sha256:
        raise LiveParentError("executed image bytes differ from the held ELF")
    path_aliases = [
        row for row in snapshot.maps if row.path == plan.runtime_app_path
    ]
    if any(
        (row.device, row.inode) != runtime_identity for row in path_aliases
    ):
        raise LiveParentError("runtime app path aliases wrong identity")
    app_maps = [
        row
        for row in snapshot.maps
        if (row.device, row.inode) == runtime_identity
    ]
    if not app_maps:
        raise LiveParentError("executed image is not the held ELF")
    executable_app_maps = [row for row in app_maps if "x" in row.permissions]
    if not executable_app_maps:
        raise LiveParentError("runtime app executable mapping is missing")
    for segment in plan.executable_segments:
        matches = [
            row
            for row in executable_app_maps
            if (
                row.start <= segment.virtual_address < segment.file_end_rip <= row.end
                and row.file_offset + segment.virtual_address - row.start
                == segment.file_offset
            )
        ]
        if len(matches) != 1:
            raise LiveParentError(
                "manifest executable segment lacks one runtime mapping"
            )
    executable_file_ranges = [
        (segment.file_offset, segment.file_offset + segment.file_size)
        for segment in plan.executable_segments
    ]
    for row in snapshot.maps:
        if (
            (row.device, row.inode) == runtime_identity
            and "w" in row.permissions
            and any(
                row.file_offset < end and start < row.file_end
                for start, end in executable_file_ranges
            )
        ):
            raise LiveParentError("runtime has a writable alias of executable bytes")
    if any(
        (row.device, row.inode) == runtime_identity and row.writable
        for row in snapshot.fds
    ):
        raise LiveParentError("tracee retained a writable held-ELF descriptor")
    attest_runtime_call(plan, read_memory)
    try:
        plan.attest_integrity()
        attest_held_elf(plan)
        attest_launcher(plan)
        source_unchanged = _snapshot_bytes(source_snapshot) == source_snapshot_bytes
        if object_seal is not None:
            assert plan.live_object_policy is not None
            _reattest_runtime_object_seal(plan.live_object_policy, object_seal)
            _require_object_seal_snapshot_binding(
                object_seal,
                tracee_pid=snapshot.tracee_pid,
                start_time_ticks=snapshot.start_time_ticks,
                snapshot_sha256=runtime_snapshot_digest(snapshot),
            )
            object_seal_unchanged = object_seal_baseline == (
                id(object_seal),
                object_seal.canonical_bytes(),
                object_seal.digest(),
            )
        else:
            object_seal_unchanged = object_seal_baseline is None
        if environment_seal is not None:
            assert plan.live_object_policy is not None
            _reattest_runtime_environment_seal(
                plan.live_object_policy,
                environment_seal,
            )
            environment_seal_unchanged = environment_seal_baseline == (
                id(environment_seal),
                environment_seal.canonical_bytes(),
                environment_seal.digest(),
            )
        else:
            environment_seal_unchanged = environment_seal_baseline is None
    except (AttributeError, LiveParentError, TypeError, ValueError):
        source_unchanged = False
        object_seal_unchanged = False
        environment_seal_unchanged = False
    if (
        not source_unchanged
        or not object_seal_unchanged
        or not environment_seal_unchanged
        or tuple(getattr(plan, name) for name in _TRACE_PLAN_HOT_FIELDS)
        != plan_hot_state
        or any(
            getattr(plan, name, None) is not expected
            for name, expected in zip(
                _TRACE_PLAN_CONTAINER_FIELDS,
                plan_container_refs,
            )
        )
    ):
        raise LiveParentError("runtime binding inputs changed during attestation")
    return RuntimeBinding(
        _PROVENANCE_TOKEN,
        plan.plan_sha256,
        plan.elf_sha256,
        plan.runtime_app_path,
        snapshot.tracee_pid,
        snapshot.start_time_ticks,
        snapshot.tracee_pid,
        runtime_identity[0],
        runtime_identity[1],
        runtime_snapshot_digest(snapshot),
        closure_sha256,
        kernel_policy_sha256,
        object_seal_sha256,
        environment_sha256,
        loader_policy_sha256,
        environment_seal_sha256,
        plan,
        object_seal,
        environment_seal,
    )


def attest_runtime_snapshot(
    plan: LiveParentPlan,
    binding: RuntimeBinding,
    snapshot: RuntimeSnapshot,
    read_memory: Callable[[int, int], bytes],
    object_seal: RuntimeObjectSeal | None = None,
    environment_seal: RuntimeEnvironmentSeal | None = None,
) -> None:
    """Explicitly resample the initial seal; not a per-block hot-path API."""
    _require_binding(plan, binding, verify_plan=True)
    current = bind_runtime_snapshot(
        plan,
        snapshot,
        read_memory,
        object_seal,
        environment_seal,
    )
    if current != binding:
        raise LiveParentError("post-loader runtime state drifted")


def validate_outer_call_transition(
    plan: LiveParentPlan,
    entry: TraceEntry,
) -> None:
    """Validate one observed outer caller-to-wrapper E8 callsite transition.

    This pure contract intentionally does not bind a runtime thread or resume
    a tracee. The future parent must separately prove that the same root thread
    produced this transition before it accepts the inner wrapper CALL.
    """
    if not isinstance(plan, LiveParentPlan):
        raise LiveParentError("outer CALL plan has the wrong type")
    plan.attest_integrity()
    if not isinstance(entry, TraceEntry):
        raise LiveParentError("outer CALL transition has the wrong type")
    registers = (
        entry.rip_before,
        entry.rip_after,
        entry.rsp_before,
        entry.rsp_after,
        entry.ssp_before,
        entry.ssp_after,
        entry.stack_return_rip,
        entry.shadow_return_rip,
    )
    if (
        type(entry.tid) is not int
        or entry.tid <= 0
        or any(not _is_positive_uint64(value) for value in registers)
        or type(entry.byte_digest) is not str
        or _SHA256_RE.fullmatch(entry.byte_digest) is None
    ):
        raise LiveParentError("outer CALL transition is malformed")
    if (
        entry.rip_before != plan.caller_call_rip
        or entry.rip_after != plan.wrapper_rip
        or entry.byte_digest != plan.caller_call_byte_digest
    ):
        raise LiveParentError("outer CALL transition mismatch")
    if (
        entry.rsp_after != entry.rsp_before - 8
        or entry.ssp_after != entry.ssp_before - 8
    ):
        raise LiveParentError("outer CALL did not push return slots")
    if (
        entry.stack_return_rip != plan.caller_return_rip
        or entry.shadow_return_rip != plan.caller_return_rip
    ):
        raise LiveParentError("outer CALL return slots are wrong")


def begin_trace_attestation(
    plan: LiveParentPlan,
    binding: RuntimeBinding,
    entry: TraceEntry,
    read_memory: Callable[[int, int], bytes],
    *,
    indirect_site_targets: tuple[tuple[int, tuple[int, ...]], ...] | None = None,
    indirect_site_policy_sha256: str | None = None,
) -> TraceAttestationSession:
    """Open one entry-bound, ordered attestation window for one snapshot."""
    _require_binding(plan, binding, verify_plan=True)
    plan_snapshot = _snapshot_trace_plan(plan)
    attest_runtime_call(plan_snapshot, read_memory)
    try:
        _require_binding(plan, binding, verify_plan=True)
        source_snapshot = _snapshot_trace_plan(plan)
    except (AttributeError, LiveParentError, TypeError, ValueError) as exc:
        raise LiveParentError("trace inputs changed during entry attestation") from exc
    if source_snapshot != plan_snapshot:
        raise LiveParentError("trace inputs changed during entry attestation")
    if type(entry) is not TraceEntry:
        raise LiveParentError("entry transition has the wrong exact type")
    entry_registers = (
        entry.rip_before,
        entry.rip_after,
        entry.rsp_before,
        entry.rsp_after,
        entry.ssp_before,
        entry.ssp_after,
        entry.stack_return_rip,
        entry.shadow_return_rip,
    )
    if (
        type(entry.tid) is not int
        or entry.tid <= 0
        or any(
            not _is_positive_uint64(value)
            for value in entry_registers
        )
        or type(entry.byte_digest) is not str
        or len(entry.byte_digest) != 64
        or any(
            char not in "0123456789abcdef"
            for char in entry.byte_digest
        )
    ):
        raise LiveParentError("entry transition is malformed")
    if entry.tid != binding.root_tid:
        raise LiveParentError("entry transition belongs to another thread")
    if (
        entry.rip_before != plan_snapshot.call_rip
        or entry.rip_after != plan_snapshot.target_entry_rip
        or entry.byte_digest != plan_snapshot.call_byte_digest
    ):
        raise LiveParentError("trusted CALL transition mismatch")
    if (
        entry.rsp_after != entry.rsp_before - 8
        or entry.ssp_after != entry.ssp_before - 8
    ):
        raise LiveParentError("trusted CALL did not push return slots")
    if (
        entry.stack_return_rip != plan_snapshot.root_return_rip
        or entry.shadow_return_rip != plan_snapshot.root_return_rip
    ):
        raise LiveParentError("trusted CALL return slots are wrong")
    return TraceAttestationSession(
        _PROVENANCE_TOKEN,
        plan,
        plan_snapshot,
        binding,
        entry,
        indirect_site_targets,
        indirect_site_policy_sha256,
    )


def _runtime_object_hot_source_snapshot(
    plan: LiveParentPlan,
    binding: RuntimeBinding,
) -> tuple[
    _RuntimeObjectSealHotSnapshot | None,
    RuntimeObjectSeal | None,
    tuple[object, ...],
    LiveObjectPolicy | None,
    tuple[object, ...],
]:
    """Read only fixed-cost fields needed by an active trace session."""
    policy = plan.live_object_policy
    object_seal = binding._object_seal
    if policy is None:
        if (
            object_seal is not None
            or binding.closure_sha256 is not None
            or binding.kernel_policy_sha256 is not None
            or binding.object_seal_sha256 is not None
        ):
            raise LiveParentError("legacy binding gained live-object evidence")
        return None, None, (), None, ()
    if type(policy) is not LiveObjectPolicy or type(object_seal) is not RuntimeObjectSeal:
        raise LiveParentError("runtime object hot seal has wrong exact types")

    seal_container_refs = (
        object_seal.held_objects,
        object_seal.maps,
        object_seal.writable_fds,
        object_seal.load_biases,
        object_seal.kernel_policy,
    )
    policy_container_refs = (
        policy.loader_policy,
        policy.manifest,
        policy.kernel_policy,
    )
    digest_values = (
        object_seal.closure_sha256,
        object_seal.seal_sha256,
        object_seal.snapshot_sha256,
        policy.policy_sha256,
        policy.expected_closure_sha256,
        policy.expected_kernel_policy_sha256,
    )
    line_values = (
        object_seal.backend,
        policy.name,
        policy.root_path,
        policy.kernel_release,
        policy.machine,
        policy.backend,
    )
    if (
        any(
            type(value) is not str or _SHA256_RE.fullmatch(value) is None
            for value in digest_values
        )
        or type(policy.image_sha256) is not str
        or not policy.image_sha256.startswith("sha256:")
        or _SHA256_RE.fullmatch(policy.image_sha256[7:]) is None
        or any(type(value) is not str or not value for value in line_values)
        or any(type(value) is not tuple for value in seal_container_refs[:4])
        or not _is_positive_uint64(object_seal.snapshot_pid)
        or not _is_positive_uint64(object_seal.snapshot_start_time_ticks)
        or type(object_seal.schema_version) is not int
        or object_seal.snapshot_only is not True
        or type(policy.schema_version) is not int
        or object_seal.kernel_policy is not policy.kernel_policy
        or object_seal.closure_sha256 != binding.closure_sha256
        or object_seal.seal_sha256 != binding.object_seal_sha256
        or policy.expected_closure_sha256 != binding.closure_sha256
        or policy.expected_kernel_policy_sha256
        != binding.kernel_policy_sha256
        or (
            object_seal.snapshot_pid,
            object_seal.snapshot_start_time_ticks,
            object_seal.snapshot_sha256,
        )
        != (
            binding.tracee_pid,
            binding.start_time_ticks,
            binding.snapshot_sha256,
        )
    ):
        raise LiveParentError("runtime object hot seal differs from binding")
    snapshot = _RuntimeObjectSealHotSnapshot(
        id(object_seal),
        object_seal.closure_sha256,
        object_seal.seal_sha256,
        object_seal.snapshot_pid,
        object_seal.snapshot_start_time_ticks,
        object_seal.snapshot_sha256,
        object_seal.schema_version,
        object_seal.backend,
        object_seal.snapshot_only,
        id(object_seal._provenance),
        *(id(value) for value in seal_container_refs),
        id(policy),
        policy.name,
        policy.image_sha256,
        policy.root_path,
        policy.kernel_release,
        policy.machine,
        policy.policy_sha256,
        policy.expected_closure_sha256,
        policy.expected_kernel_policy_sha256,
        policy.schema_version,
        policy.backend,
        id(policy._provenance),
        *(id(value) for value in policy_container_refs),
    )
    return (
        snapshot,
        object_seal,
        seal_container_refs,
        policy,
        policy_container_refs,
    )


def _capture_runtime_object_hot_baseline(
    plan: LiveParentPlan,
    binding: RuntimeBinding,
) -> tuple[
    _RuntimeObjectSealHotSnapshot | None,
    RuntimeObjectSeal | None,
    tuple[object, ...],
    LiveObjectPolicy | None,
    tuple[object, ...],
]:
    """Capture one stable active-session baseline after full validation."""
    try:
        first = _runtime_object_hot_source_snapshot(plan, binding)
        second = _runtime_object_hot_source_snapshot(plan, binding)
    except (AttributeError, LiveParentError, TypeError, ValueError) as exc:
        raise LiveParentError("runtime object hot seal could not be captured") from exc
    if (
        first[0] != second[0]
        or first[1] is not second[1]
        or first[3] is not second[3]
        or len(first[2]) != len(second[2])
        or len(first[4]) != len(second[4])
        or any(left is not right for left, right in zip(first[2], second[2]))
        or any(left is not right for left, right in zip(first[4], second[4]))
    ):
        raise LiveParentError("runtime object hot seal changed while captured")
    return first


def _runtime_object_hot_snapshot_is_exact(snapshot: object) -> bool:
    """Require exact primitives before comparing a replaceable hot row."""
    if type(snapshot) is not _RuntimeObjectSealHotSnapshot:
        return False
    digest_values = (
        snapshot.closure_sha256,
        snapshot.seal_sha256,
        snapshot.snapshot_sha256,
        snapshot.policy_sha256,
        snapshot.policy_expected_closure_sha256,
        snapshot.policy_expected_kernel_policy_sha256,
    )
    line_values = (
        snapshot.backend,
        snapshot.policy_name,
        snapshot.policy_root_path,
        snapshot.policy_kernel_release,
        snapshot.policy_machine,
        snapshot.policy_backend,
    )
    identity_values = (
        snapshot.object_seal_identity,
        snapshot.provenance_identity,
        snapshot.held_objects_identity,
        snapshot.maps_identity,
        snapshot.writable_fds_identity,
        snapshot.load_biases_identity,
        snapshot.kernel_policy_identity,
        snapshot.policy_identity,
        snapshot.policy_provenance_identity,
        snapshot.policy_loader_identity,
        snapshot.policy_manifest_identity,
        snapshot.policy_kernel_identity,
    )
    return (
        all(
            type(value) is str and _SHA256_RE.fullmatch(value) is not None
            for value in digest_values
        )
        and type(snapshot.policy_image_sha256) is str
        and snapshot.policy_image_sha256.startswith("sha256:")
        and _SHA256_RE.fullmatch(snapshot.policy_image_sha256[7:]) is not None
        and all(type(value) is str and value for value in line_values)
        and _is_positive_uint64(snapshot.snapshot_pid)
        and _is_positive_uint64(snapshot.snapshot_start_time_ticks)
        and type(snapshot.schema_version) is int
        and snapshot.schema_version > 0
        and type(snapshot.policy_schema_version) is int
        and snapshot.policy_schema_version > 0
        and snapshot.snapshot_only is True
        and all(type(value) is int and value > 0 for value in identity_values)
    )


def _require_runtime_object_hot_baseline(
    session: TraceAttestationSession,
    plan: LiveParentPlan,
    binding: RuntimeBinding,
) -> None:
    """Recheck active object evidence in O(1), without reminting its maps."""
    try:
        baseline = session._object_seal_hot_snapshot
        current = _runtime_object_hot_source_snapshot(plan, binding)
        sealed = (
            type(session._object_seal_container_refs) is tuple
            and type(session._object_policy_container_refs) is tuple
            and baseline is session._object_seal_hot_snapshot_identity
            and (
                (baseline is None and session._object_seal_hot_snapshot_seal is None)
                or (
                    _runtime_object_hot_snapshot_is_exact(baseline)
                    and type(session._object_seal_hot_snapshot_seal) is tuple
                    and _same_exact_primitive_row(
                        tuple(baseline),
                        session._object_seal_hot_snapshot_seal,
                    )
                )
            )
            and (
                (current[0] is None and baseline is None)
                or (
                    _runtime_object_hot_snapshot_is_exact(current[0])
                    and baseline is not None
                    and _same_exact_primitive_row(
                        tuple(current[0]), tuple(baseline)
                    )
                )
            )
            and current[1] is session._object_seal_source
            and current[3] is session._object_policy_source
            and len(current[2]) == len(session._object_seal_container_refs)
            and len(current[4]) == len(session._object_policy_container_refs)
            and all(
                observed is expected
                for observed, expected in zip(
                    current[2], session._object_seal_container_refs
                )
            )
            and all(
                observed is expected
                for observed, expected in zip(
                    current[4], session._object_policy_container_refs
                )
            )
        )
    except (AttributeError, LiveParentError, TypeError, ValueError):
        sealed = False
    if not sealed:
        raise LiveParentError("trace attestation session seal changed")


def _runtime_environment_hot_source_snapshot(
    plan: LiveParentPlan,
    binding: RuntimeBinding,
) -> _RuntimeEnvironmentSealHotSnapshot | None:
    """Read fixed environment fields without hashing active-session state."""
    policy = plan.live_object_policy
    environment_seal = binding._environment_seal
    if not _live_object_policy_is_eager(policy):
        if (
            environment_seal is not None
            or binding.environment_sha256 is not None
            or binding.loader_policy_sha256 is not None
            or binding.environment_seal_sha256 is not None
        ):
            raise LiveParentError(
                "historical runtime binding gained environment evidence"
            )
        return None
    if (
        type(policy) is not LiveObjectPolicy
        or type(environment_seal) is not RuntimeEnvironmentSeal
        or type(policy.loader_policy) is not LoaderResolutionPolicy
    ):
        raise LiveParentError("runtime environment hot seal has wrong exact types")

    loader_policy = policy.loader_policy
    manifest = policy.manifest
    environment = environment_seal.environment
    system_directories = loader_policy.system_directories
    loader_environment = loader_policy.environment
    digest_values = (
        environment_seal.plan_sha256,
        environment_seal.app_exec_record_sha256,
        environment_seal.live_object_policy_sha256,
        environment_seal.loader_policy_sha256,
        environment_seal.environment_sha256,
        environment_seal.closure_sha256,
        environment_seal.object_seal_sha256,
        environment_seal.snapshot_sha256,
        environment_seal.seal_sha256,
        policy.policy_sha256,
        policy.expected_closure_sha256,
        manifest.loader_policy_sha256,
        manifest.environment_sha256,
        loader_policy.resolver_policy_sha256,
        loader_policy.cache_sha256,
        binding.plan_sha256,
        binding.snapshot_sha256,
        binding.closure_sha256,
        binding.object_seal_sha256,
        binding.environment_sha256,
        binding.loader_policy_sha256,
        binding.environment_seal_sha256,
    )
    if (
        any(
            type(value) is not str or _SHA256_RE.fullmatch(value) is None
            for value in digest_values
        )
        or getattr(environment_seal, "_provenance", None)
        is not _PROVENANCE_TOKEN
        or not _is_positive_uint64(environment_seal.snapshot_pid)
        or not _is_positive_uint64(
            environment_seal.snapshot_start_time_ticks
        )
        or type(environment_seal.schema_version) is not int
        or environment_seal.schema_version != 1
        or type(environment_seal.backend) is not str
        or environment_seal.backend != _RUNTIME_ENVIRONMENT_SEAL_BACKEND
        or environment_seal.snapshot_only is not True
        or loader_policy.bind_now is not True
        or type(loader_policy.image_sha256) is not str
        or not loader_policy.image_sha256.startswith("sha256:")
        or _SHA256_RE.fullmatch(loader_policy.image_sha256[7:]) is None
        or loader_policy.image_sha256 != policy.image_sha256
        or type(system_directories) is not tuple
        or not system_directories
        or any(type(path) is not str or not path for path in system_directories)
        or type(loader_policy.interpreter_request) is not str
        or not loader_policy.interpreter_request
        or type(loader_policy.interpreter_canonical_path) is not str
        or not loader_policy.interpreter_canonical_path
        or loader_policy.cache_disabled is not True
        or loader_policy.preload_absent is not True
        or loader_policy.hwcaps_variants_absent is not True
        or (
            loader_policy.glibc_tunables is not None
            and type(loader_policy.glibc_tunables) is not str
        )
        or not _same_exact_runtime_environment(
            environment,
            loader_environment,
        )
        or environment_seal.plan_sha256 != plan.plan_sha256
        or environment_seal.plan_sha256 != binding.plan_sha256
        or environment_seal.live_object_policy_sha256
        != policy.policy_sha256
        or environment_seal.loader_policy_sha256
        != manifest.loader_policy_sha256
        or environment_seal.loader_policy_sha256
        != binding.loader_policy_sha256
        or environment_seal.environment_sha256
        != manifest.environment_sha256
        or environment_seal.environment_sha256
        != binding.environment_sha256
        or environment_seal.closure_sha256
        != policy.expected_closure_sha256
        or environment_seal.closure_sha256 != binding.closure_sha256
        or environment_seal.object_seal_sha256
        != binding.object_seal_sha256
        or environment_seal.snapshot_pid != binding.tracee_pid
        or environment_seal.snapshot_start_time_ticks
        != binding.start_time_ticks
        or environment_seal.snapshot_sha256 != binding.snapshot_sha256
        or environment_seal.seal_sha256
        != binding.environment_seal_sha256
    ):
        raise LiveParentError("runtime environment hot seal differs from binding")

    return _RuntimeEnvironmentSealHotSnapshot(
        id(environment_seal),
        environment_seal.plan_sha256,
        environment_seal.app_exec_record_sha256,
        environment_seal.live_object_policy_sha256,
        environment_seal.loader_policy_sha256,
        environment_seal.environment_sha256,
        environment_seal.closure_sha256,
        environment_seal.object_seal_sha256,
        environment_seal.snapshot_pid,
        environment_seal.snapshot_start_time_ticks,
        environment_seal.snapshot_sha256,
        environment_seal.seal_sha256,
        environment_seal.schema_version,
        environment_seal.backend,
        environment_seal.snapshot_only,
        id(environment_seal._provenance),
        id(environment),
        tuple((name, value) for name, value in environment),
        id(policy),
        policy.policy_sha256,
        id(loader_policy),
        loader_policy.image_sha256,
        loader_policy.resolver_policy_sha256,
        id(system_directories),
        tuple(path for path in system_directories),
        loader_policy.interpreter_request,
        loader_policy.interpreter_canonical_path,
        id(loader_environment),
        tuple((name, value) for name, value in loader_environment),
        manifest.environment_sha256,
        loader_policy.cache_sha256,
        loader_policy.cache_disabled,
        loader_policy.preload_absent,
        loader_policy.hwcaps_variants_absent,
        loader_policy.glibc_tunables,
        loader_policy.bind_now,
    )


def _capture_runtime_environment_hot_baseline(
    plan: LiveParentPlan,
    binding: RuntimeBinding,
) -> _RuntimeEnvironmentSealHotSnapshot | None:
    """Capture a stable environment baseline after full seal validation."""
    try:
        first = _runtime_environment_hot_source_snapshot(plan, binding)
        second = _runtime_environment_hot_source_snapshot(plan, binding)
    except (AttributeError, LiveParentError, TypeError, ValueError) as exc:
        raise LiveParentError(
            "runtime environment hot seal could not be captured"
        ) from exc
    if (
        (first is None) != (second is None)
        or (
            first is not None
            and second is not None
            and not _same_exact_primitive_row(tuple(first), tuple(second))
        )
    ):
        raise LiveParentError("runtime environment hot seal changed while captured")
    return first


def _runtime_environment_hot_snapshot_is_exact(snapshot: object) -> bool:
    """Require exact primitive and nested rows before hot comparison."""
    if type(snapshot) is not _RuntimeEnvironmentSealHotSnapshot:
        return False
    digest_values = (
        snapshot.plan_sha256,
        snapshot.app_exec_record_sha256,
        snapshot.live_object_policy_sha256,
        snapshot.loader_policy_sha256,
        snapshot.environment_sha256,
        snapshot.closure_sha256,
        snapshot.object_seal_sha256,
        snapshot.snapshot_sha256,
        snapshot.seal_sha256,
        snapshot.policy_sha256,
        snapshot.loader_resolver_policy_sha256,
        snapshot.loader_environment_sha256,
        snapshot.loader_cache_sha256,
    )
    identity_values = (
        snapshot.environment_seal_identity,
        snapshot.provenance_identity,
        snapshot.environment_identity,
        snapshot.policy_identity,
        snapshot.loader_policy_identity,
        snapshot.loader_system_directories_identity,
        snapshot.loader_environment_identity,
    )
    return (
        all(
            type(value) is str and _SHA256_RE.fullmatch(value) is not None
            for value in digest_values
        )
        and _is_positive_uint64(snapshot.snapshot_pid)
        and _is_positive_uint64(snapshot.snapshot_start_time_ticks)
        and type(snapshot.schema_version) is int
        and snapshot.schema_version == 1
        and type(snapshot.backend) is str
        and snapshot.backend == _RUNTIME_ENVIRONMENT_SEAL_BACKEND
        and type(snapshot.loader_image_sha256) is str
        and snapshot.loader_image_sha256.startswith("sha256:")
        and _SHA256_RE.fullmatch(snapshot.loader_image_sha256[7:]) is not None
        and type(snapshot.loader_system_directories) is tuple
        and bool(snapshot.loader_system_directories)
        and all(
            type(path) is str and bool(path)
            for path in snapshot.loader_system_directories
        )
        and type(snapshot.loader_interpreter_request) is str
        and bool(snapshot.loader_interpreter_request)
        and type(snapshot.loader_interpreter_canonical_path) is str
        and bool(snapshot.loader_interpreter_canonical_path)
        and snapshot.snapshot_only is True
        and snapshot.loader_cache_disabled is True
        and snapshot.loader_preload_absent is True
        and snapshot.loader_hwcaps_variants_absent is True
        and (
            snapshot.loader_glibc_tunables is None
            or type(snapshot.loader_glibc_tunables) is str
        )
        and snapshot.loader_bind_now is True
        and all(type(value) is int and value > 0 for value in identity_values)
        and _runtime_environment_rows_are_exact(snapshot.environment_rows)
        and _runtime_environment_rows_are_exact(
            snapshot.loader_environment_rows
        )
        and _same_exact_runtime_environment(
            snapshot.environment_rows,
            snapshot.loader_environment_rows,
        )
    )


def _require_runtime_environment_hot_baseline(
    session: TraceAttestationSession,
    plan: LiveParentPlan,
    binding: RuntimeBinding,
) -> None:
    """Recheck active environment evidence without canonical serialization."""
    try:
        baseline = session._environment_seal_hot_snapshot
        current = _runtime_environment_hot_source_snapshot(plan, binding)
        sealed = (
            baseline is session._environment_seal_hot_snapshot_identity
            and (
                (
                    baseline is None
                    and session._environment_seal_hot_snapshot_seal is None
                )
                or (
                    baseline is not None
                    and _runtime_environment_hot_snapshot_is_exact(baseline)
                    and type(
                        session._environment_seal_hot_snapshot_seal
                    ) is tuple
                    and _same_exact_primitive_row(
                        tuple(baseline),
                        session._environment_seal_hot_snapshot_seal,
                    )
                )
            )
            and (
                (current is None and baseline is None)
                or (
                    current is not None
                    and baseline is not None
                    and _runtime_environment_hot_snapshot_is_exact(current)
                    and _same_exact_primitive_row(
                        tuple(current),
                        tuple(baseline),
                    )
                )
            )
        )
    except (AttributeError, LiveParentError, TypeError, ValueError):
        sealed = False
    if not sealed:
        raise LiveParentError("trace attestation session seal changed")


def _trace_stop_snapshot_is_exact(value: object) -> bool:
    return (
        type(value) is _TraceStopSnapshot
        and type(value.tid) is int
        and value.tid > 0
        and _is_positive_uint64(value.rip)
        and _is_positive_uint64(value.rsp)
        and _is_positive_uint64(value.ssp)
    )


def _trace_step_snapshot_is_exact(value: object) -> bool:
    return (
        type(value) is _TraceStepSnapshot
        and type(value.tid) is int
        and value.tid > 0
        and all(
            _is_positive_uint64(register)
            for register in (
                value.rip_before,
                value.rip_after,
                value.rsp_before,
                value.rsp_after,
                value.ssp_before,
                value.ssp_after,
            )
        )
        and type(value.byte_digest) is str
        and _SHA256_RE.fullmatch(value.byte_digest) is not None
    )


def _trace_entry_snapshot_is_exact(value: object) -> bool:
    return (
        type(value) is _TraceEntrySnapshot
        and type(value.tid) is int
        and value.tid > 0
        and all(
            _is_positive_uint64(register)
            for register in (
                value.rip_before,
                value.rip_after,
                value.rsp_before,
                value.rsp_after,
                value.ssp_before,
                value.ssp_after,
                value.stack_return_rip,
                value.shadow_return_rip,
            )
        )
        and type(value.byte_digest) is str
        and _SHA256_RE.fullmatch(value.byte_digest) is not None
    )


def _trace_block_snapshot_is_exact(value: object) -> bool:
    if type(value) is not _TraceBlockSnapshot:
        return False
    try:
        TraceBlock(*value)
    except (TypeError, ValueError):
        return False
    return True


def _validate_trace_session_hot_state(session: TraceAttestationSession) -> None:
    """Exact-type dynamic state before equality, truth, or arithmetic use."""
    pending = session._pending
    transcript = session._transcript
    return_stack = session._return_stack
    counters = (
        session._steps_attested,
        session._attested_bytes,
        session._attested_instructions,
        session._completed_attested_bytes,
        session._completed_attested_instructions,
    )
    pending_valid = pending is None or (
        type(pending) is _PendingStep
        and _trace_stop_snapshot_is_exact(pending.before)
        and _trace_block_snapshot_is_exact(pending.block)
    )
    transcript_valid = transcript is None or (
        type(transcript) is _TraceStepNode
        and _trace_step_snapshot_is_exact(transcript.step)
        and (
            transcript.parent is None
            or type(transcript.parent) is _TraceStepNode
        )
        and type(transcript.depth) is int
        and transcript.depth > 0
        and type(transcript.event_sha256) is str
        and _SHA256_RE.fullmatch(transcript.event_sha256) is not None
    )
    return_stack_valid = return_stack is None or (
        type(return_stack) is _TraceReturnFrame
        and _is_positive_uint64(return_stack.return_rip)
        and (
            return_stack.parent is None
            or type(return_stack.parent) is _TraceReturnFrame
        )
        and type(return_stack.depth) is int
        and return_stack.depth > 0
    )
    try:
        site_rows, site_digest = _snapshot_indirect_site_policy(
            session._plan_snapshot,
            session._indirect_site_targets,
            session._indirect_site_policy_sha256,
        )
        site_policy_valid = (
            site_rows == session._indirect_site_targets
            and site_digest == session._indirect_site_policy_sha256
        )
    except (AttributeError, LiveParentError, TypeError, ValueError):
        site_policy_valid = False
    if (
        type(session.plan_sha256) is not str
        or _SHA256_RE.fullmatch(session.plan_sha256) is None
        or type(session.snapshot_sha256) is not str
        or _SHA256_RE.fullmatch(session.snapshot_sha256) is None
        or not _is_positive_uint64(session.tracee_pid)
        or not _is_positive_uint64(session.start_time_ticks)
        or not _runtime_binding_snapshot_is_exact(session._binding_snapshot)
        or not _trace_entry_snapshot_is_exact(session._entry_snapshot)
        or not _trace_stop_snapshot_is_exact(session._expected_stop)
        or not pending_valid
        or not transcript_valid
        or not return_stack_valid
        or not site_policy_valid
        or any(type(value) is not int or value < 0 for value in counters)
        or type(session._root_return_seen) is not bool
        or type(session._closed) is not bool
        or type(session._state_seal) is not tuple
    ):
        raise LiveParentError("trace attestation session seal changed")


def _require_open_session(
    session: TraceAttestationSession,
) -> tuple[_TracePlanSnapshot, _RuntimeBindingSnapshot]:
    if (
        type(session) is not TraceAttestationSession
        or getattr(session, "_provenance", None) is not _PROVENANCE_TOKEN
    ):
        raise LiveParentError("trace attestation session was not minted here")
    try:
        _validate_trace_session_hot_state(session)
    except (AttributeError, TypeError, ValueError) as exc:
        raise LiveParentError("trace attestation session seal changed") from exc
    if session._closed:
        raise LiveParentError("trace attestation session is closed")
    plan = session._plan
    plan_snapshot = session._plan_snapshot
    binding = session._binding
    try:
        source_plan_hot_state = tuple(
            getattr(plan, name) for name in _TRACE_PLAN_HOT_FIELDS
        )
        snapshot_seal = _trace_plan_snapshot_seal(plan_snapshot)
        plan_sealed = (
            type(plan) is LiveParentPlan
            and plan is session._plan_identity
            and _trace_plan_snapshot_is_exact(plan_snapshot)
            and plan_snapshot is session._plan_snapshot_identity
            and type(session._plan_snapshot_seal) is tuple
            and _same_exact_primitive_row(
                snapshot_seal, session._plan_snapshot_seal
            )
            and _trace_plan_hot_state_is_exact(session._plan_hot_state)
            and session.plan_sha256 == plan_snapshot.plan_sha256
            and plan_snapshot.plan_sha256 == session._plan_hot_state[22]
            and plan_snapshot.max_steps == session._plan_hot_state[19]
            and plan_snapshot.max_attested_bytes == session._plan_hot_state[20]
            and plan_snapshot.max_attested_instructions
            == session._plan_hot_state[21]
            and _same_trace_plan_hot_state(
                source_plan_hot_state, session._plan_hot_state
            )
            and type(session._plan_container_refs) is tuple
            and plan.live_object_policy is session._plan_live_object_policy
            and plan.ordered_startup_policy
            is session._plan_ordered_startup_policy
            and all(
                getattr(plan, field_name, None) is expected
                for field_name, expected in zip(
                    _TRACE_PLAN_CONTAINER_FIELDS,
                    session._plan_container_refs,
                )
            )
        )
    except (AttributeError, TypeError, ValueError):
        plan_sealed = False
    if not plan_sealed:
        raise LiveParentError("trace attestation session seal changed")
    try:
        binding_sealed = (
            type(binding) is RuntimeBinding
            and binding is session._binding_identity
            and type(session._binding_snapshot) is _RuntimeBindingSnapshot
            and session._binding_snapshot
            is session._binding_snapshot_identity
            and _same_exact_primitive_row(
                tuple(
                    _snapshot_runtime_binding(
                        binding,
                        reattest_environment=False,
                    )
                ),
                tuple(session._binding_snapshot),
            )
        )
    except (AttributeError, LiveParentError, TypeError, ValueError):
        binding_sealed = False
    if not binding_sealed:
        raise LiveParentError("trace attestation session seal changed")
    _require_runtime_object_hot_baseline(session, plan, binding)
    _require_runtime_environment_hot_baseline(session, plan, binding)
    try:
        state_sealed = (
            _trace_session_state_seal(session) == session._state_seal
        )
    except (AttributeError, TypeError, ValueError):
        state_sealed = False
    if not state_sealed:
        raise LiveParentError("trace attestation session seal changed")
    pending = session._pending
    pending_bytes = 0
    pending_instructions = 0
    pending_is_canonical = True
    if type(pending) is _PendingStep:
        canonical_block = plan_snapshot.block_at(pending.before.rip)
        pending_is_canonical = (
            pending.before == session._expected_stop
            and pending.block is canonical_block
        )
        pending_bytes = pending.block.end_rip - pending.block.start_rip
        pending_instructions = pending.block.instruction_count
    if (
        session.snapshot_sha256 != session._binding_snapshot.snapshot_sha256
        or session.tracee_pid != session._binding_snapshot.tracee_pid
        or session.start_time_ticks != session._binding_snapshot.start_time_ticks
        or type(session._entry_snapshot) is not _TraceEntrySnapshot
        or session._entry_snapshot.tid != session._binding_snapshot.root_tid
        or type(session._steps_attested) is not int
        or session._steps_attested
        != (0 if session._transcript is None else session._transcript.depth)
        or type(session._attested_bytes) is not int
        or type(session._attested_instructions) is not int
        or type(session._completed_attested_bytes) is not int
        or type(session._completed_attested_instructions) is not int
        or type(session._expected_stop) is not _TraceStopSnapshot
        or (
            pending is not None
            and type(pending) is not _PendingStep
        )
        or (
            session._return_stack is not None
            and type(session._return_stack) is not _TraceReturnFrame
        )
        or not pending_is_canonical
        or session._attested_bytes
        != session._completed_attested_bytes + pending_bytes
        or session._attested_instructions
        != session._completed_attested_instructions + pending_instructions
        or not 0 <= session._steps_attested <= plan_snapshot.max_steps
        or not 0
        <= session._completed_attested_bytes
        <= session._attested_bytes
        <= plan_snapshot.max_attested_bytes
        or not 0
        <= session._completed_attested_instructions
        <= session._attested_instructions
        <= plan_snapshot.max_attested_instructions
    ):
        raise LiveParentError("trace attestation session seal changed")
    return plan_snapshot, session._binding_snapshot


def _reject_transition(
    session: TraceAttestationSession,
    reason: str,
) -> NoReturn:
    session._pending = None
    session._closed = True
    _refresh_trace_session_state(session)
    raise LiveParentError(reason)


def attest_runtime_block(
    plan: LiveParentPlan,
    binding: RuntimeBinding,
    rip: int,
    read_memory: Callable[[int, int], bytes],
) -> TraceBlock:
    """Compare exact live bytes for the candidate block about to resume."""
    _require_binding(plan, binding, verify_plan=True)
    plan_snapshot = _snapshot_trace_plan(plan)
    block = plan_snapshot.block_at(rip)
    if block is None:
        raise LiveParentError("runtime RIP lacks a canonical candidate block")
    _attest_runtime_span(
        plan_snapshot,
        block.start_rip,
        block.end_rip,
        read_memory,
    )
    _require_binding(plan, binding, verify_plan=True)
    if _snapshot_trace_plan(plan) != plan_snapshot:
        raise LiveParentError("runtime block inputs changed during attestation")
    return block.to_trace_block()


def attest_next_block(
    session: TraceAttestationSession,
    before: TraceStop,
    read_memory: Callable[[int, int], bytes],
) -> None:
    """Attest and charge one block before the parent resumes it."""
    plan, binding = _require_open_session(session)
    if session._root_return_seen:
        raise LiveParentError("trace already reached the root return")
    if session._pending is not None:
        raise LiveParentError("prior block attestation awaits a post-stop")
    before_snapshot = _snapshot_trace_stop(before, "trace stop")
    plan, binding = _require_open_session(session)
    if before_snapshot.tid != binding.root_tid:
        raise LiveParentError("trace stop belongs to another thread")
    if before_snapshot != session._expected_stop:
        _reject_transition(session, "trace stop register state is discontinuous")
    block = plan.block_at(before_snapshot.rip)
    if block is None:
        raise LiveParentError("runtime RIP lacks a canonical candidate block")
    next_steps = session._steps_attested + 1
    next_bytes = session._attested_bytes + block.end_rip - block.start_rip
    next_instructions = (
        session._attested_instructions + block.instruction_count
    )
    if next_steps > plan.max_steps:
        raise LiveParentError("trace step budget exceeded")
    if next_bytes > plan.max_attested_bytes:
        raise LiveParentError("trace attested-byte budget exceeded")
    if next_instructions > plan.max_attested_instructions:
        raise LiveParentError("trace attested-instruction budget exceeded")
    data, instruction_count = _attest_runtime_span(
        plan,
        block.start_rip,
        block.end_rip,
        read_memory,
    )
    _require_open_session(session)
    if len(data) != block.end_rip - block.start_rip:
        raise LiveParentError("runtime block byte cost changed")
    if instruction_count != block.instruction_count:
        raise LiveParentError("runtime block instruction cost changed")
    session._attested_bytes = next_bytes
    session._attested_instructions = next_instructions
    session._pending = _PendingStep(before_snapshot, block)
    _refresh_trace_session_state(session)


def complete_trace_step(
    session: TraceAttestationSession,
    after: TraceStop,
) -> bool:
    """Consume one pre-resume attestation with its immediate post-stop state."""
    plan, binding = _require_open_session(session)
    pending = session._pending
    if pending is None:
        raise LiveParentError("trace step lacks a pre-resume block attestation")
    after_snapshot = _snapshot_trace_stop(after, "post-stop")
    plan, binding = _require_open_session(session)
    if after_snapshot.tid != binding.root_tid:
        _reject_transition(session, "post-stop belongs to another thread")
    before = pending.before
    block = pending.block
    step = _TraceStepSnapshot(
        before.tid,
        before.rip,
        after_snapshot.rip,
        before.rsp,
        after_snapshot.rsp,
        before.ssp,
        after_snapshot.ssp,
        block.byte_digest,
    )
    if block.has_shadow_stack_control:
        _reject_transition(session, "shadow-stack control instruction")
    if after_snapshot.rsp - before.rsp != block.rsp_delta:
        _reject_transition(session, "unmodeled RSP transition")
    in_trusted = any(
        start <= after_snapshot.rip < end for start, end in plan.trusted_ranges
    )
    root_returned = False
    if block.edge_kind in {"call_direct", "call_indirect"}:
        if after_snapshot.ssp - before.ssp != -8:
            _reject_transition(session, "call did not push shadow return")
        if (
            block.edge_kind == "call_direct"
            and after_snapshot.rip != block.direct_target_rip
        ):
            _reject_transition(session, "direct call target mismatch")
        if block.edge_kind == "call_indirect":
            site_targets = _session_indirect_targets(session, block.start_rip)
            if after_snapshot.rip not in (
                plan.indirect_target_set
                if site_targets is None
                else site_targets
            ):
                _reject_transition(
                    session,
                    (
                        "indirect call target is not allowlisted"
                        if site_targets is None
                        else "indirect call target is not allowed at site"
                    ),
                )
        if plan.block_at(after_snapshot.rip) is None or in_trusted:
            _reject_transition(session, "call target is not canonical candidate code")
        if block.fallthrough_rip is None:
            _reject_transition(session, "call block lacks a modeled return")
        session._return_stack = _TraceReturnFrame(
            block.fallthrough_rip,
            session._return_stack,
            1 if session._return_stack is None else session._return_stack.depth + 1,
        )
    elif block.edge_kind == "ret":
        if after_snapshot.ssp - before.ssp != 8:
            _reject_transition(session, "return did not pop one shadow slot")
        if session._return_stack is None:
            _reject_transition(session, "return stack underflow")
        expected = session._return_stack
        if after_snapshot.rip != expected.return_rip:
            _reject_transition(session, "return target mismatch")
        if expected.return_rip == plan.root_return_rip:
            if expected.depth != 1 or expected.parent is not None:
                _reject_transition(session, "root return with live call frames")
            if (
                after_snapshot.rsp != session._entry_snapshot.rsp_after + 8
                or after_snapshot.ssp != session._entry_snapshot.ssp_after + 8
            ):
                _reject_transition(session, "root return state mismatch")
            root_returned = True
        elif plan.block_at(after_snapshot.rip) is None or in_trusted:
            _reject_transition(session, "return target is not canonical candidate code")
        session._return_stack = expected.parent
    else:
        if after_snapshot.ssp != before.ssp:
            _reject_transition(session, "non-call edge changed SSP")
        if (
            block.edge_kind == "jump_direct"
            and after_snapshot.rip != block.direct_target_rip
        ):
            _reject_transition(session, "direct jump target mismatch")
        if block.edge_kind == "jump_indirect":
            site_targets = _session_indirect_targets(session, block.start_rip)
            if after_snapshot.rip not in (
                plan.indirect_target_set
                if site_targets is None
                else site_targets
            ):
                _reject_transition(
                    session,
                    (
                        "indirect jump target is not allowlisted"
                        if site_targets is None
                        else "indirect jump target is not allowed at site"
                    ),
                )
        if (
            block.edge_kind == "conditional"
            and after_snapshot.rip
            not in {block.direct_target_rip, block.fallthrough_rip}
        ):
            _reject_transition(session, "conditional target mismatch")
        if after_snapshot.rip == plan.root_return_rip:
            _reject_transition(session, "non-RET entered root continuation")
        if plan.block_at(after_snapshot.rip) is None or in_trusted:
            _reject_transition(session, "jump target is not canonical candidate code")
    session._pending = None
    previous_hash = (
        _trace_transcript_seed(session)
        if session._transcript is None
        else session._transcript.event_sha256
    )
    session._transcript = _TraceStepNode(
        step,
        session._transcript,
        session._steps_attested + 1,
        _trace_step_chain_hash(previous_hash, step),
    )
    session._steps_attested += 1
    session._completed_attested_bytes = session._attested_bytes
    session._completed_attested_instructions = session._attested_instructions
    session._expected_stop = after_snapshot
    session._root_return_seen = root_returned
    _refresh_trace_session_state(session)
    return root_returned


def validate_bound_trace(
    session: TraceAttestationSession,
) -> TraceVerdict:
    """Close and validate one ordered transcript owned by this session."""
    plan, _binding = _require_open_session(session)
    if session._pending is not None:
        raise LiveParentError("trace has an unconsumed pre-resume attestation")
    steps = _trace_steps_bottom_to_top(session)
    session._closed = True
    _refresh_trace_session_state(session)
    return validate_trace(
        plan.block_map,
        steps,
        trusted_ranges=plan.trusted_ranges,
        entry_transition=session._entry_snapshot.to_trace_entry(),
        call_rip=plan.call_rip,
        target_entry_rip=plan.target_entry_rip,
        root_return_rip=plan.root_return_rip,
        call_byte_digest=plan.call_byte_digest,
        indirect_target_rips=(
            plan.indirect_target_rips
            if session._indirect_site_targets is None
            else ()
        ),
        indirect_site_targets=(
            None
            if session._indirect_site_targets is None
            else dict(session._indirect_site_targets)
        ),
        max_steps=plan.max_steps,
    )
