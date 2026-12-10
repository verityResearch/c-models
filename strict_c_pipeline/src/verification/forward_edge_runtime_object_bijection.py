"""Pure snapshot-only runtime executable-object bijection for Phase 1D3B.

This module validates one already stopped process snapshot against an
``ObjectClosureManifest``.  It opens no file, reads no process, and resumes no
tracee.  The trusted collector must obtain every non-kernel executable mapping
through ``/proc/<pid>/map_files/<start>-<end>``, hold that descriptor, perform
an fstat/hash/fstat sandwich, and supply both expected and live span digests.
This validator binds those digests to exact span metadata in its seal, but does
not derive either byte digest itself; correct derivation is a trusted-collector
obligation.  Procfs display paths are diagnostic only, never identity evidence.
The expected closure and stable kernel-policy digests must come from independent
trusted production, calibration, or approval boundaries; recomputing either pin
from its caller-supplied value would not authenticate that input.

A clear seal records the relationship among those trusted inputs and one
observed snapshot.  Phase 1D4 supplies the optional PID, start-time, and full
snapshot digest binding; omitting it preserves the Phase-1D3 seal format for
pure callers, but is not sufficient for the live-policy lane.  A seal is not
standalone proof of execution history, future map stability, startup/caller
provenance, data/GOT integrity, syscall or signal confinement, process
topology, or control-flow integrity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import re

from .forward_edge_object_closure import (
    ET_DYN,
    ET_EXEC,
    ClosureObject,
    ExecutableLoadSegment,
    ObjectClosureManifest,
)


SCHEMA_VERSION = 1
BACKEND = "linux-proc-map-files-object-bijection-x86_64-v1"
KERNEL_POLICY_SCHEMA_VERSION = 1
KERNEL_POLICY_BACKEND = "linux-x86_64-kernel-exec-policy-v1"

_PAGE_SIZE = 4_096
_MAX_MAPS = 4_096
_MAX_FDS = 4_096
_MAX_PATH_BYTES = 4_096
_MAX_SEAL_BYTES = 64 * 1024 * 1024
_MAX_KERNEL_POLICY_BYTES = 4_096
_MAX_UINT64 = (1 << 64) - 1
_MAX_FD_NUMBER = 999_999
_VDSO_MAX_BYTES = 1024 * 1024
_VSYSCALL_START = 0xFFFF_FFFF_FF60_0000
_VSYSCALL_END = _VSYSCALL_START + _PAGE_SIZE
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_DEVICE_RE = re.compile(r"[0-9a-f]{2,16}:[0-9a-f]{2,16}\Z")
_PERMISSIONS_RE = re.compile(r"[r-][w-][x-][ps]\Z")
_PROVENANCE_TOKEN = object()


class RuntimeObjectBijectionError(ValueError):
    """One runtime snapshot cannot support an exact object bijection."""


def _is_uint64(value: object, *, positive: bool = False) -> bool:
    return (
        type(value) is int
        and (0 < value if positive else 0 <= value)
        and value <= _MAX_UINT64
    )


def _digest(value: object, label: str) -> None:
    if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{label} must be lowercase SHA-256")


def _device(value: object, label: str) -> None:
    if type(value) is not str or _DEVICE_RE.fullmatch(value) is None:
        raise ValueError(f"{label} must be canonical lowercase major:minor")
    major, minor = value.split(":", 1)
    if major != f"{int(major, 16):02x}" or minor != f"{int(minor, 16):02x}":
        raise ValueError(f"{label} must be canonical lowercase major:minor")


def _line(value: object, label: str, *, allow_empty: bool = False) -> None:
    if (
        type(value) is not str
        or (not value and not allow_empty)
        or any(character in value for character in "\0\r\n")
    ):
        raise ValueError(f"{label} must be one bounded line")
    try:
        encoded = value.encode("utf-8", "strict")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{label} must be valid UTF-8") from exc
    if len(encoded) > _MAX_PATH_BYTES:
        raise ValueError(f"{label} exceeds hard byte capacity")


def _checked_end(start: int, size: int, label: str) -> int:
    if not _is_uint64(start) or not _is_uint64(size) or size > _MAX_UINT64 - start:
        raise RuntimeObjectBijectionError(f"{label} overflows uint64")
    return start + size


def _round_down(value: int, alignment: int) -> int:
    return value & -alignment


def _round_up(value: int, alignment: int, label: str) -> int:
    if value > _MAX_UINT64 - (alignment - 1):
        raise RuntimeObjectBijectionError(f"{label} overflows uint64")
    return (value + alignment - 1) & -alignment


@dataclass(frozen=True, order=True, slots=True)
class RuntimeHeldObject:
    """One parent-held, descriptor-hashed closure object."""

    object_index: int
    canonical_path: str
    sha256: str
    size: int
    device: str
    inode: int
    descriptor_number: int

    def __post_init__(self) -> None:
        if type(self.object_index) is not int or self.object_index < 0:
            raise ValueError("held object index must be nonnegative")
        _line(self.canonical_path, "held object path")
        if not self.canonical_path.startswith("/"):
            raise ValueError("held object path must be absolute")
        _digest(self.sha256, "held object digest")
        if not _is_uint64(self.size, positive=True):
            raise ValueError("held object size must be positive uint64")
        _device(self.device, "held object device")
        if not _is_uint64(self.inode, positive=True):
            raise ValueError("held object inode must be positive uint64")
        if (
            type(self.descriptor_number) is not int
            or not 0 <= self.descriptor_number <= _MAX_FD_NUMBER
        ):
            raise ValueError("held object descriptor is outside hard capacity")


@dataclass(frozen=True, order=True, slots=True)
class RuntimeObjectMap:
    """One complete proc-maps row plus optional held map-files evidence.

    ``expected_live_sha256`` is collector-synthesized from the held object FD
    and ELF segment policy for this exact runtime span, including required zero
    fill. ``live_sha256`` covers the same bytes read from the stopped tracee.
    Executable rows require both and equality. This pure validator binds their
    association with start/end/offset/object evidence; it cannot recompute them.
    """

    start: int
    end: int
    permissions: str
    file_offset: int
    device: str
    inode: int
    path: str = ""
    map_file_descriptor: int | None = None
    map_file_device: str | None = None
    map_file_inode: int | None = None
    map_file_size: int | None = None
    map_file_sha256: str | None = None
    expected_live_sha256: str | None = None
    live_sha256: str | None = None

    def __post_init__(self) -> None:
        if (
            not _is_uint64(self.start, positive=True)
            or not _is_uint64(self.end, positive=True)
            or self.end <= self.start
        ):
            raise ValueError("runtime map must be one positive uint64 span")
        if type(self.permissions) is not str or _PERMISSIONS_RE.fullmatch(
            self.permissions
        ) is None:
            raise ValueError("runtime map permissions are malformed")
        span = self.end - self.start
        if not _is_uint64(self.file_offset) or self.file_offset > _MAX_UINT64 - span:
            raise ValueError("runtime map file span overflows uint64")
        _device(self.device, "runtime map device")
        if not _is_uint64(self.inode):
            raise ValueError("runtime map inode must be uint64")
        _line(self.path, "runtime map path", allow_empty=True)

        file_evidence = (
            self.map_file_descriptor,
            self.map_file_device,
            self.map_file_inode,
            self.map_file_size,
            self.map_file_sha256,
        )
        present = tuple(value is not None for value in file_evidence)
        if any(present) and not all(present):
            raise ValueError("map-files evidence must be complete or absent")
        if all(present):
            if (
                type(self.map_file_descriptor) is not int
                or not 0 <= self.map_file_descriptor <= _MAX_FD_NUMBER
            ):
                raise ValueError("map-files descriptor is outside hard capacity")
            _device(self.map_file_device, "map-files device")
            if not _is_uint64(self.map_file_inode, positive=True):
                raise ValueError("map-files inode must be positive uint64")
            if not _is_uint64(self.map_file_size, positive=True):
                raise ValueError("map-files size must be positive uint64")
            _digest(self.map_file_sha256, "map-files digest")
        for value, label in (
            (self.expected_live_sha256, "expected live-span digest"),
            (self.live_sha256, "live-span digest"),
        ):
            if value is not None:
                _digest(value, label)
        if (self.expected_live_sha256 is None) != (self.live_sha256 is None):
            raise ValueError("expected and observed live-span digests are paired")

    @property
    def executable(self) -> bool:
        return "x" in self.permissions

    @property
    def writable(self) -> bool:
        return "w" in self.permissions

    @property
    def file_end(self) -> int:
        return self.file_offset + self.end - self.start

    @property
    def has_map_file_evidence(self) -> bool:
        return self.map_file_descriptor is not None


@dataclass(frozen=True, order=True, slots=True)
class RuntimeWritableFd:
    """One tracee FD whose fdinfo access mode is O_WRONLY or O_RDWR."""

    number: int
    target: str
    device: str
    inode: int

    def __post_init__(self) -> None:
        if type(self.number) is not int or not 0 <= self.number <= _MAX_FD_NUMBER:
            raise ValueError("writable descriptor number is outside hard capacity")
        _line(self.target, "writable descriptor target")
        _device(self.device, "writable descriptor device")
        if not _is_uint64(self.inode):
            raise ValueError("writable descriptor inode must be uint64")


@dataclass(frozen=True, slots=True)
class RuntimeKernelExecPolicy:
    """Stable independently calibrated policy for x86 kernel executable maps."""

    vdso_size: int
    vdso_sha256: str
    vdso_permissions: str
    vsyscall_permissions: str | None
    page_size: int = _PAGE_SIZE

    def __post_init__(self) -> None:
        if type(self.page_size) is not int or self.page_size != _PAGE_SIZE:
            raise ValueError("runtime object lane requires 4096-byte pages")
        if (
            not _is_uint64(self.vdso_size, positive=True)
            or self.vdso_size % self.page_size
            or self.vdso_size > _VDSO_MAX_BYTES
        ):
            raise ValueError("vDSO size is malformed or unbounded")
        _digest(self.vdso_sha256, "vDSO digest")
        if (
            type(self.vdso_permissions) is not str
            or self.vdso_permissions != "r-xp"
        ):
            raise ValueError("vDSO permissions must be exactly r-xp")
        if self.vsyscall_permissions is not None and (
            type(self.vsyscall_permissions) is not str
            or self.vsyscall_permissions not in ("--xp", "r-xp")
        ):
            raise ValueError("vsyscall permissions policy is unsupported")

    def canonical_bytes(self) -> bytes:
        """Return stable policy bytes with no ASLR-observed address."""
        encoded = json.dumps(
            _kernel_payload(self),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
        if len(encoded) > _MAX_KERNEL_POLICY_BYTES:
            raise ValueError("kernel executable policy exceeds hard capacity")
        return encoded

    def digest(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()


@dataclass(frozen=True, order=True, slots=True)
class _ExpectedRegion:
    file_start: int
    file_end: int
    virtual_start: int
    virtual_end: int


def _held_payload(item: RuntimeHeldObject) -> list[object]:
    return [
        item.object_index,
        item.canonical_path,
        item.sha256,
        item.size,
        item.device,
        item.inode,
        item.descriptor_number,
    ]


def _map_payload(item: RuntimeObjectMap) -> list[object]:
    return [
        item.start,
        item.end,
        item.permissions,
        item.file_offset,
        item.device,
        item.inode,
        item.path,
        item.map_file_descriptor,
        item.map_file_device,
        item.map_file_inode,
        item.map_file_size,
        item.map_file_sha256,
        item.expected_live_sha256,
        item.live_sha256,
    ]


def _map_sort_key(item: RuntimeObjectMap) -> tuple[int, int, bytes]:
    """Return a total key even when optional evidence differs at equal spans."""
    encoded = json.dumps(
        _map_payload(item), separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    return item.start, item.end, encoded


def _fd_payload(item: RuntimeWritableFd) -> list[object]:
    return [item.number, item.target, item.device, item.inode]


def _kernel_payload(policy: RuntimeKernelExecPolicy) -> dict[str, object]:
    return {
        "backend": KERNEL_POLICY_BACKEND,
        "page_size": policy.page_size,
        "schema_version": KERNEL_POLICY_SCHEMA_VERSION,
        "vdso_permissions": policy.vdso_permissions,
        "vdso_sha256": policy.vdso_sha256,
        "vdso_size": policy.vdso_size,
        "vsyscall_permissions": policy.vsyscall_permissions,
    }


def _seal_bytes(
    *,
    closure_sha256: str,
    held_objects: tuple[RuntimeHeldObject, ...],
    maps: tuple[RuntimeObjectMap, ...],
    writable_fds: tuple[RuntimeWritableFd, ...],
    load_biases: tuple[tuple[int, int], ...],
    kernel_policy: RuntimeKernelExecPolicy,
    snapshot_pid: int | None = None,
    snapshot_start_time_ticks: int | None = None,
    snapshot_sha256: str | None = None,
) -> bytes:
    payload = {
        "backend": BACKEND,
        "closure_sha256": closure_sha256,
        "held_objects": [_held_payload(item) for item in held_objects],
        "kernel_policy": _kernel_payload(kernel_policy),
        "load_biases": [list(item) for item in load_biases],
        "maps": [_map_payload(item) for item in maps],
        "schema_version": SCHEMA_VERSION,
        "snapshot_only": True,
        "writable_fds": [_fd_payload(item) for item in writable_fds],
    }
    snapshot_fields = (
        snapshot_pid,
        snapshot_start_time_ticks,
        snapshot_sha256,
    )
    if any(value is not None for value in snapshot_fields):
        if not all(value is not None for value in snapshot_fields):
            raise RuntimeObjectBijectionError(
                "runtime snapshot binding must be complete or absent"
            )
        if not _is_uint64(snapshot_pid, positive=True):
            raise RuntimeObjectBijectionError(
                "runtime snapshot pid must be positive uint64"
            )
        if not _is_uint64(snapshot_start_time_ticks, positive=True):
            raise RuntimeObjectBijectionError(
                "runtime snapshot start time must be positive uint64"
            )
        _digest(snapshot_sha256, "runtime snapshot digest")
        payload["snapshot_binding"] = {
            "sha256": snapshot_sha256,
            "start_time_ticks": snapshot_start_time_ticks,
            "tracee_pid": snapshot_pid,
        }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    if len(encoded) > _MAX_SEAL_BYTES:
        raise RuntimeObjectBijectionError("runtime object seal exceeds hard capacity")
    return encoded


@dataclass(frozen=True, slots=True, init=False)
class RuntimeObjectSeal:
    """Authenticated shape of one snapshot, never history or CFI authority."""

    closure_sha256: str
    held_objects: tuple[RuntimeHeldObject, ...]
    maps: tuple[RuntimeObjectMap, ...]
    writable_fds: tuple[RuntimeWritableFd, ...]
    load_biases: tuple[tuple[int, int], ...]
    kernel_policy: RuntimeKernelExecPolicy
    snapshot_pid: int | None
    snapshot_start_time_ticks: int | None
    snapshot_sha256: str | None
    seal_sha256: str
    schema_version: int = field(default=SCHEMA_VERSION)
    backend: str = field(default=BACKEND)
    snapshot_only: bool = field(default=True)
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        closure_sha256: str,
        held_objects: tuple[RuntimeHeldObject, ...],
        maps: tuple[RuntimeObjectMap, ...],
        writable_fds: tuple[RuntimeWritableFd, ...],
        load_biases: tuple[tuple[int, int], ...],
        kernel_policy: RuntimeKernelExecPolicy,
        *,
        snapshot_pid: int | None = None,
        snapshot_start_time_ticks: int | None = None,
        snapshot_sha256: str | None = None,
    ) -> None:
        if token is not _PROVENANCE_TOKEN:
            raise TypeError("RuntimeObjectSeal is minted by validation")
        encoded = _seal_bytes(
            closure_sha256=closure_sha256,
            held_objects=held_objects,
            maps=maps,
            writable_fds=writable_fds,
            load_biases=load_biases,
            kernel_policy=kernel_policy,
            snapshot_pid=snapshot_pid,
            snapshot_start_time_ticks=snapshot_start_time_ticks,
            snapshot_sha256=snapshot_sha256,
        )
        values = {
            "closure_sha256": closure_sha256,
            "held_objects": held_objects,
            "maps": maps,
            "writable_fds": writable_fds,
            "load_biases": load_biases,
            "kernel_policy": kernel_policy,
            "snapshot_pid": snapshot_pid,
            "snapshot_start_time_ticks": snapshot_start_time_ticks,
            "snapshot_sha256": snapshot_sha256,
            "seal_sha256": hashlib.sha256(encoded).hexdigest(),
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "snapshot_only": True,
            "_provenance": token,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)

    def canonical_bytes(self) -> bytes:
        """Return bounded canonical evidence bytes for this exact snapshot."""
        if (
            self._provenance is not _PROVENANCE_TOKEN
            or self.schema_version != SCHEMA_VERSION
            or self.backend != BACKEND
            or self.snapshot_only is not True
        ):
            raise RuntimeObjectBijectionError(
                "runtime object seal provenance or schema is stale"
            )
        encoded = _seal_bytes(
            closure_sha256=self.closure_sha256,
            held_objects=self.held_objects,
            maps=self.maps,
            writable_fds=self.writable_fds,
            load_biases=self.load_biases,
            kernel_policy=self.kernel_policy,
            snapshot_pid=self.snapshot_pid,
            snapshot_start_time_ticks=self.snapshot_start_time_ticks,
            snapshot_sha256=self.snapshot_sha256,
        )
        if hashlib.sha256(encoded).hexdigest() != self.seal_sha256:
            raise RuntimeObjectBijectionError("runtime object seal digest mismatch")
        return encoded

    def digest(self) -> str:
        self.canonical_bytes()
        return self.seal_sha256


def _expected_regions(
    item: ClosureObject,
    page_size: int,
) -> tuple[_ExpectedRegion, ...]:
    regions: list[_ExpectedRegion] = []
    for segment in item.executable_segments:
        if type(segment) is not ExecutableLoadSegment:
            raise RuntimeObjectBijectionError("closure segment has the wrong type")
        file_end = _checked_end(
            segment.file_offset, segment.file_size, "PF_X file span"
        )
        memory_file_end = _checked_end(
            segment.virtual_address, segment.file_size, "PF_X virtual file span"
        )
        memory_end = _checked_end(
            segment.virtual_address, segment.memory_size, "PF_X memory span"
        )
        if file_end > item.size:
            raise RuntimeObjectBijectionError("PF_X file span exceeds object bytes")
        if segment.virtual_address % page_size != segment.file_offset % page_size:
            raise RuntimeObjectBijectionError("PF_X page congruence is broken")
        virtual_start = _round_down(segment.virtual_address, page_size)
        file_start = _round_down(segment.file_offset, page_size)
        virtual_file_end = _round_up(
            memory_file_end, page_size, "PF_X file-backed virtual span"
        )
        virtual_memory_end = _round_up(memory_end, page_size, "PF_X memory span")
        if virtual_memory_end > virtual_file_end:
            raise RuntimeObjectBijectionError(
                "PF_X requires an anonymous executable tail"
            )
        length = virtual_file_end - virtual_start
        region_file_end = _checked_end(file_start, length, "PF_X page file span")
        if region_file_end > _round_up(item.size, page_size, "object page span"):
            raise RuntimeObjectBijectionError("PF_X page span exceeds object page")
        regions.append(
            _ExpectedRegion(
                file_start,
                region_file_end,
                virtual_start,
                virtual_file_end,
            )
        )
    regions.sort()
    for left, right in zip(regions, regions[1:]):
        if (
            right.file_start < left.file_end
            or right.virtual_start < left.virtual_end
        ):
            raise RuntimeObjectBijectionError("PF_X page regions overlap")
    return tuple(regions)


def _merge_intervals(
    values: list[tuple[int, int]],
    *,
    label: str,
) -> tuple[tuple[int, int], ...]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(values):
        if end <= start:
            raise RuntimeObjectBijectionError(f"{label} contains an empty span")
        if merged and start < merged[-1][1]:
            raise RuntimeObjectBijectionError(f"{label} overlaps or duplicates")
        if merged and start == merged[-1][1]:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return tuple(merged)


def _row_bias(
    row: RuntimeObjectMap,
    regions: tuple[_ExpectedRegion, ...],
) -> int:
    start = row.file_offset
    end = row.file_end
    cursor = start
    bias: int | None = None
    for region in regions:
        overlap_start = max(cursor, region.file_start)
        overlap_end = min(end, region.file_end)
        if overlap_end <= overlap_start:
            continue
        if overlap_start != cursor:
            raise RuntimeObjectBijectionError("executable map crosses a PF_X gap")
        runtime_address = row.start + overlap_start - start
        expected_address = region.virtual_start + overlap_start - region.file_start
        if runtime_address < expected_address:
            raise RuntimeObjectBijectionError("runtime load bias is negative")
        candidate = runtime_address - expected_address
        if bias is None:
            bias = candidate
        elif candidate != bias:
            raise RuntimeObjectBijectionError("runtime map has inconsistent load bias")
        cursor = overlap_end
        if cursor == end:
            break
    if cursor != end or bias is None:
        raise RuntimeObjectBijectionError("executable map extends outside PF_X pages")
    return bias


def _require_map_file_evidence(
    row: RuntimeObjectMap,
    held: RuntimeHeldObject,
    *,
    executable: bool,
) -> None:
    if not row.has_map_file_evidence:
        raise RuntimeObjectBijectionError("object map lacks held map-files evidence")
    if (
        row.device != held.device
        or row.inode != held.inode
        or row.map_file_device != held.device
        or row.map_file_inode != held.inode
        or row.map_file_size != held.size
        or row.map_file_sha256 != held.sha256
    ):
        raise RuntimeObjectBijectionError(
            "object map-files identity, digest, or size differs from held object"
        )
    if executable and (
        row.expected_live_sha256 is None
        or row.live_sha256 is None
        or row.expected_live_sha256 != row.live_sha256
    ):
        raise RuntimeObjectBijectionError(
            "executable live bytes differ from held object span"
        )


def _require_kernel_maps(
    maps: tuple[RuntimeObjectMap, ...],
    policy: RuntimeKernelExecPolicy,
) -> frozenset[RuntimeObjectMap]:
    vdso = tuple(row for row in maps if row.path == "[vdso]")
    if len(vdso) != 1:
        raise RuntimeObjectBijectionError("runtime requires exactly one vDSO map")
    row = vdso[0]
    if (
        row.start % policy.page_size
        or row.end - row.start != policy.vdso_size
        or row.permissions != policy.vdso_permissions
        or row.file_offset != 0
        or row.device != "00:00"
        or row.inode != 0
        or row.has_map_file_evidence
        or row.expected_live_sha256 is None
        or row.live_sha256 != policy.vdso_sha256
        or row.expected_live_sha256 != policy.vdso_sha256
    ):
        raise RuntimeObjectBijectionError("vDSO map differs from exact kernel policy")

    vsyscall = tuple(row for row in maps if row.path == "[vsyscall]")
    if len(vsyscall) != int(policy.vsyscall_permissions is not None):
        raise RuntimeObjectBijectionError("vsyscall presence differs from policy")
    if vsyscall:
        row = vsyscall[0]
        if (
            row.start != _VSYSCALL_START
            or row.end != _VSYSCALL_END
            or row.permissions != policy.vsyscall_permissions
            or row.file_offset != 0
            or row.device != "00:00"
            or row.inode != 0
            or row.has_map_file_evidence
            or row.expected_live_sha256 is not None
            or row.live_sha256 is not None
        ):
            raise RuntimeObjectBijectionError(
                "vsyscall map differs from exact x86 policy"
            )
    return frozenset((*vdso, *vsyscall))


def validate_runtime_object_bijection(
    manifest: ObjectClosureManifest,
    held_objects: tuple[RuntimeHeldObject, ...],
    maps: tuple[RuntimeObjectMap, ...],
    writable_fds: tuple[RuntimeWritableFd, ...] = (),
    *,
    expected_closure_sha256: str,
    expected_kernel_policy_sha256: str,
    kernel_policy: RuntimeKernelExecPolicy,
    snapshot_pid: int | None = None,
    snapshot_start_time_ticks: int | None = None,
    snapshot_sha256: str | None = None,
) -> RuntimeObjectSeal:
    """Validate and seal one exact stopped-process executable snapshot.

    Input completeness is a trusted-collector obligation: ``maps`` must contain
    every proc-maps row, and ``writable_fds`` every O_WRONLY/O_RDWR tracee FD.
    The expected closure and stable kernel-policy digests must be independently
    pinned by trusted production, calibration, or approval boundaries, not
    derived from the supplied values at this call site.  This function records
    their relationship to the snapshot; it cannot prove collection history.
    Snapshot identity is optional here only for legacy pure callers. Live
    policy consumers must provide and independently require all three fields.
    """
    if type(manifest) is not ObjectClosureManifest:
        raise RuntimeObjectBijectionError("manifest has the wrong type")
    if type(kernel_policy) is not RuntimeKernelExecPolicy:
        raise RuntimeObjectBijectionError("kernel policy has the wrong type")
    _digest(expected_closure_sha256, "expected closure digest")
    _digest(expected_kernel_policy_sha256, "expected kernel policy digest")
    snapshot_fields = (
        snapshot_pid,
        snapshot_start_time_ticks,
        snapshot_sha256,
    )
    if any(value is not None for value in snapshot_fields):
        if not all(value is not None for value in snapshot_fields):
            raise RuntimeObjectBijectionError(
                "runtime snapshot binding must be complete or absent"
            )
        if not _is_uint64(snapshot_pid, positive=True):
            raise RuntimeObjectBijectionError(
                "runtime snapshot pid must be positive uint64"
            )
        if not _is_uint64(snapshot_start_time_ticks, positive=True):
            raise RuntimeObjectBijectionError(
                "runtime snapshot start time must be positive uint64"
            )
        _digest(snapshot_sha256, "runtime snapshot digest")
    manifest.canonical_bytes()
    closure_sha256 = manifest.digest()
    if closure_sha256 != expected_closure_sha256:
        raise RuntimeObjectBijectionError(
            "closure manifest differs from trusted digest pin"
        )
    kernel_policy_sha256 = kernel_policy.digest()
    if kernel_policy_sha256 != expected_kernel_policy_sha256:
        raise RuntimeObjectBijectionError(
            "kernel executable policy differs from trusted digest pin"
        )
    if (
        type(held_objects) is not tuple
        or len(held_objects) != len(manifest.objects)
        or any(type(item) is not RuntimeHeldObject for item in held_objects)
        or held_objects != tuple(sorted(held_objects))
    ):
        raise RuntimeObjectBijectionError(
            "held objects must exactly match canonical closure cardinality"
        )
    if (
        type(maps) is not tuple
        or not maps
        or len(maps) > _MAX_MAPS
        or any(type(item) is not RuntimeObjectMap for item in maps)
        or maps != tuple(sorted(maps, key=_map_sort_key))
    ):
        raise RuntimeObjectBijectionError("runtime maps are not canonical and bounded")
    if (
        type(writable_fds) is not tuple
        or len(writable_fds) > _MAX_FDS
        or any(type(item) is not RuntimeWritableFd for item in writable_fds)
        or writable_fds != tuple(sorted(writable_fds))
        or len({item.number for item in writable_fds}) != len(writable_fds)
    ):
        raise RuntimeObjectBijectionError(
            "runtime writable descriptors are not canonical and bounded"
        )
    for left, right in zip(maps, maps[1:]):
        if right.start < left.end:
            raise RuntimeObjectBijectionError("runtime maps overlap")
    if any(row.start % _PAGE_SIZE or row.end % _PAGE_SIZE for row in maps):
        raise RuntimeObjectBijectionError("runtime maps are not page aligned")
    map_file_descriptors = [
        row.map_file_descriptor for row in maps if row.map_file_descriptor is not None
    ]
    if len(set(map_file_descriptors)) != len(map_file_descriptors):
        raise RuntimeObjectBijectionError("map-files descriptors are not uniquely held")

    identities: dict[tuple[str, int], RuntimeHeldObject] = {}
    for index, (planned, held) in enumerate(zip(manifest.objects, held_objects)):
        if (
            held.object_index != index
            or held.canonical_path != planned.canonical_path
            or held.sha256 != planned.sha256
            or held.size != planned.size
        ):
            raise RuntimeObjectBijectionError(
                "held object index, path, digest, or size differs from closure"
            )
        identity = (held.device, held.inode)
        if identity in identities:
            raise RuntimeObjectBijectionError(
                "held object runtime identities are not bijective"
            )
        identities[identity] = held
    if len({item.descriptor_number for item in held_objects}) != len(held_objects):
        raise RuntimeObjectBijectionError("held object descriptors are not unique")
    if set(map_file_descriptors) & {
        item.descriptor_number for item in held_objects
    }:
        raise RuntimeObjectBijectionError(
            "object and map-files descriptor capabilities overlap"
        )

    kernel_exec_maps = _require_kernel_maps(maps, kernel_policy)
    regions_by_index = {
        index: _expected_regions(item, kernel_policy.page_size)
        for index, item in enumerate(manifest.objects)
    }
    executable_by_index: dict[int, list[RuntimeObjectMap]] = {
        index: [] for index in range(len(manifest.objects))
    }

    for row in maps:
        proc_identity = (row.device, row.inode)
        held: RuntimeHeldObject | None = None
        if row.has_map_file_evidence:
            map_file_device = row.map_file_device
            map_file_inode = row.map_file_inode
            if type(map_file_device) is not str or type(map_file_inode) is not int:
                raise RuntimeObjectBijectionError(
                    "map-files evidence lost its validated identity"
                )
            map_file_identity = (map_file_device, map_file_inode)
            if proc_identity != map_file_identity:
                raise RuntimeObjectBijectionError(
                    "proc-map and map-files identities differ"
                )
            held = identities.get(map_file_identity)
        elif proc_identity in identities:
            raise RuntimeObjectBijectionError(
                "object map lacks held map-files evidence"
            )
        if held is not None:
            _require_map_file_evidence(row, held, executable=row.executable)
            if row.executable and row.permissions != "r-xp":
                raise RuntimeObjectBijectionError(
                    "object executable map is writable, shared, or noncanonical"
                )
            if row.writable and any(
                row.file_offset < region.file_end
                and region.file_start < row.file_end
                for region in regions_by_index[held.object_index]
            ):
                raise RuntimeObjectBijectionError(
                    "runtime has a writable alias of dependency PF_X pages"
                )
            if row.executable:
                if row.file_offset % kernel_policy.page_size:
                    raise RuntimeObjectBijectionError(
                        "object executable map offset is not page aligned"
                    )
                executable_by_index[held.object_index].append(row)
            continue
        if row.executable and row not in kernel_exec_maps:
            raise RuntimeObjectBijectionError(
                "runtime contains an unexpected executable mapping"
            )

    for descriptor in writable_fds:
        held = identities.get((descriptor.device, descriptor.inode))
        if held is not None:
            raise RuntimeObjectBijectionError(
                "tracee retains a writable descriptor for a closure object"
            )

    load_biases: list[tuple[int, int]] = []
    for index, planned in enumerate(manifest.objects):
        regions = regions_by_index[index]
        runtime_rows = executable_by_index[index]
        if not runtime_rows:
            raise RuntimeObjectBijectionError(
                "closure object has no executable runtime mapping"
            )
        expected_coverage = _merge_intervals(
            [(region.file_start, region.file_end) for region in regions],
            label="planned PF_X coverage",
        )
        runtime_coverage = _merge_intervals(
            [(row.file_offset, row.file_end) for row in runtime_rows],
            label="runtime PF_X coverage",
        )
        if runtime_coverage != expected_coverage:
            raise RuntimeObjectBijectionError(
                "runtime PF_X coverage has a gap, extension, or missing interval"
            )
        biases = {_row_bias(row, regions) for row in runtime_rows}
        if len(biases) != 1:
            raise RuntimeObjectBijectionError(
                "closure object has duplicate or inconsistent load instances"
            )
        bias = next(iter(biases))
        if planned.elf_type == ET_EXEC and bias != 0:
            raise RuntimeObjectBijectionError("ET_EXEC runtime load bias is nonzero")
        if planned.elf_type == ET_DYN and bias % kernel_policy.page_size:
            raise RuntimeObjectBijectionError("ET_DYN runtime load bias is unaligned")
        if planned.elf_type not in {ET_EXEC, ET_DYN}:
            raise RuntimeObjectBijectionError("closure object ELF type is unsupported")
        load_biases.append((index, bias))

    return RuntimeObjectSeal(
        _PROVENANCE_TOKEN,
        closure_sha256,
        held_objects,
        maps,
        writable_fds,
        tuple(load_biases),
        kernel_policy,
        snapshot_pid=snapshot_pid,
        snapshot_start_time_ticks=snapshot_start_time_ticks,
        snapshot_sha256=snapshot_sha256,
    )
