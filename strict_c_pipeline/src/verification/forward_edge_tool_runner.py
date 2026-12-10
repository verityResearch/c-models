"""Held-final-ELF GNU tool adapter for the default-off CFI reference.

This Phase-1B adapter establishes immutable file and tool provenance for the
pure manifest builder.  It neither runs the candidate nor grants runtime trace
or verifier authority.  Callers must keep the returned context open across any
future consumer that needs the same snapshot identity.

Candidate-controlled paths and bytes are hostile.  Host root, the Docker
daemon, and processes running with the parent process's uid are trusted.  A
private mode-0700 copy excludes other uids; parent re-attestation plus a fixed
in-container hash gate binds every tool to that copy within this threat model.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import fcntl
from functools import wraps
import hashlib
from itertools import islice
import json
import math
import os
from pathlib import Path
import posixpath
import re
import secrets
import selectors
import shutil
import signal
import stat
import subprocess
import tempfile
import threading
import time
from typing import Callable, Iterable, Iterator, TypeVar
import weakref

from .forward_edge_disassembly import (
    DisassemblyManifest,
    ExactDecodedInstruction,
    ExactDecodedSpan,
    ExactSpan,
    ExactSpanManifest,
    ManifestError,
    OBJDUMP_PROFILE,
    ToolVersions,
    TruncatedExactSpanError,
    UnsupportedExactSpanSuffixError,
    build_exact_span_manifest,
    build_manifest,
    resolve_function_spans,
)


_IMAGE_RE = re.compile(r"sha256:[0-9a-f]{64}\Z")
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_MAX_ELF_BYTES = 64 * 1024 * 1024
_MAX_TOOL_STDOUT = 8 * 1024 * 1024
_MAX_TOOL_STDERR = 64 * 1024
_MAX_TIMEOUT_SECONDS = 60.0
_MAX_SPOOLED_STDOUT = 64 * 1024 * 1024
_MAX_SPOOLED_STDERR = 64 * 1024
_MAX_SPOOLED_TIMEOUT_SECONDS = 300.0
_MAX_SYMBOLS = 16_384
_MAX_SELECTED_SPANS = 4_096
_MAX_VERSION_CACHE_ENTRIES = 32
_SNAPSHOT_MODE = 0o555
_CONTAINER_ELF = "/sbx/final.elf"
_HASH_AND_EXEC = (
    'set -eu; actual=$(/usr/bin/sha256sum /sbx/final.elf); '
    '[ "${actual%% *}" = "$CMODELS_ELF_SHA256" ] || exit 96; exec "$@"'
)
_VERSION_SCRIPT = (
    'set -eu; [ "$#" -eq 3 ] || exit 97; '
    'printf "__CMODELS_READELF__\\n"; "$1" --version; '
    'printf "__CMODELS_OBJDUMP__\\n"; "$2" --version; '
    'printf "__CMODELS_NM__\\n"; "$3" --version; '
    'printf "__CMODELS_VERSIONS_END__\\n"'
)
_RANGED_OBJDUMP_SCRIPT = (
    'set -eu; [ "$#" -ge 3 ] || exit 97; tool=$1; shift; '
    '[ $(( $# % 2 )) -eq 0 ] || exit 97; '
    'while [ "$#" -gt 0 ]; do '
    '"$tool" -d -w -M intel --show-raw-insn --disassemble-zeroes '
    '--start-address="$1" --stop-address="$2" /sbx/final.elf; '
    'shift 2; done'
)
_VERSION_CACHE_LOCK = threading.Lock()
_VERIFIED_VERSION_CONTRACTS: dict[
    tuple[tuple[str, ...], str], ToolVersions
] = {}
_DECODE_RESULT_TOKEN = object()
_DECODE_PREAMBLE_TOKEN = object()
_CONFINEMENT_MANIFEST_TOKEN = object()
_CONFINEMENT_GADGET_SYMBOL = "cmodels_phase1d5_syscall_gadget"
_CONFINEMENT_FILTER_SYMBOL = "cmodels_phase1d5_kill_filter"
_CONFINEMENT_FPROG_SYMBOL = "cmodels_phase1d5_kill_fprog"
_CONFINEMENT_GADGET_BYTES = b"\x0f\x05"
_CONFINEMENT_FILTER_BYTES = bytes.fromhex("0600000000000080")
_T = TypeVar("_T")


def _is_finite_number(value: object) -> bool:
    """Recognize int/float values that can be normalized without overflow."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, TypeError, ValueError):
        return False


def _retry_interrupted(operation: Callable[[], _T]) -> _T:
    """Retry one idempotent syscall operation at most three times."""
    last_error: InterruptedError | None = None
    for _attempt in range(3):
        try:
            return operation()
        except InterruptedError as exc:
            last_error = exc
    assert last_error is not None
    raise last_error


class ToolRunnerError(RuntimeError):
    """The held image or controlled GNU tool run failed closed."""


class IncompleteExactSpanError(ToolRunnerError):
    """A held exact-span decode ended after an authenticated complete prefix."""

    def __init__(
        self,
        retry_end: int,
        *,
        prefix_result: object | None = None,
    ) -> None:
        if type(retry_end) is not int or not 0 < retry_end <= (1 << 64) - 1:
            raise ValueError("incomplete exact-span retry end is malformed")
        self.retry_end = retry_end
        self.prefix_result = prefix_result
        super().__init__(
            f"immutable exact span has incomplete tail after 0x{retry_end:x}"
        )


@dataclass(frozen=True, slots=True)
class ConfinementSymbolRequirement:
    """Opt-in request for the one exact Phase-1D5 confinement anchor set."""

    syscall_gadget_symbol: str = _CONFINEMENT_GADGET_SYMBOL
    kill_filter_symbol: str = _CONFINEMENT_FILTER_SYMBOL
    filter_program_symbol: str = _CONFINEMENT_FPROG_SYMBOL

    def __post_init__(self) -> None:
        if (
            type(self.syscall_gadget_symbol) is not str
            or self.syscall_gadget_symbol != _CONFINEMENT_GADGET_SYMBOL
            or type(self.kill_filter_symbol) is not str
            or self.kill_filter_symbol != _CONFINEMENT_FILTER_SYMBOL
            or type(self.filter_program_symbol) is not str
            or self.filter_program_symbol != _CONFINEMENT_FPROG_SYMBOL
        ):
            raise ValueError("confinement symbol requirement is not the exact profile")


@dataclass(frozen=True, slots=True)
class HeldConfinementLoadSegment:
    """One PT_LOAD row; ``segment_index`` is its zero-based LOAD ordinal."""

    segment_index: int
    file_offset: int
    virtual_address: int
    file_size: int
    memory_size: int
    readable: bool
    writable: bool
    executable: bool


@dataclass(frozen=True, slots=True)
class HeldConfinementAnchor:
    """One exact strong symbol resolved from both GNU symtab views."""

    symbol_name: str
    symbol_type: str
    load_segment_index: int
    file_offset: int
    virtual_address: int
    symbol_size: int
    raw_bytes: bytes
    executable: bool
    writable: bool


@dataclass(frozen=True, slots=True, init=False)
class HeldConfinementAnchorManifest:
    """Runner-minted exact anchors from one descriptor-held ELF snapshot."""

    held_elf_sha256: str
    held_elf_size: int
    disassembly_manifest_sha256: str
    load_segments: tuple[HeldConfinementLoadSegment, ...]
    syscall_gadget: HeldConfinementAnchor
    kill_filter: HeldConfinementAnchor
    filter_program: HeldConfinementAnchor
    manifest_sha256: str
    non_authoritative: bool
    _minted_state: tuple[object, ...]
    _provenance: object

    def __init__(
        self,
        token: object,
        *,
        held_elf_sha256: str,
        held_elf_size: int,
        disassembly_manifest_sha256: str,
        load_segments: tuple[HeldConfinementLoadSegment, ...],
        syscall_gadget: HeldConfinementAnchor,
        kill_filter: HeldConfinementAnchor,
        filter_program: HeldConfinementAnchor,
    ) -> None:
        if token is not _CONFINEMENT_MANIFEST_TOKEN:
            raise TypeError("held confinement anchor manifest is runner-minted")
        values: dict[str, object] = {
            "held_elf_sha256": held_elf_sha256,
            "held_elf_size": held_elf_size,
            "disassembly_manifest_sha256": disassembly_manifest_sha256,
            "load_segments": load_segments,
            "syscall_gadget": syscall_gadget,
            "kill_filter": kill_filter,
            "filter_program": filter_program,
            "non_authoritative": True,
            "_provenance": token,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self, "manifest_sha256", hashlib.sha256(self._payload_bytes()).hexdigest()
        )
        object.__setattr__(self, "_minted_state", self._source_state())

    def _source_state(self) -> tuple[object, ...]:
        segment_state = tuple(
            (
                row.segment_index,
                row.file_offset,
                row.virtual_address,
                row.file_size,
                row.memory_size,
                row.readable,
                row.writable,
                row.executable,
            )
            for row in self.load_segments
        )
        anchor_state = tuple(
            (
                row.symbol_name,
                row.symbol_type,
                row.load_segment_index,
                row.file_offset,
                row.virtual_address,
                row.symbol_size,
                row.raw_bytes,
                row.executable,
                row.writable,
            )
            for row in (self.syscall_gadget, self.kill_filter, self.filter_program)
        )
        return (
            self.held_elf_sha256,
            self.held_elf_size,
            self.disassembly_manifest_sha256,
            segment_state,
            anchor_state,
            self.manifest_sha256,
            self.non_authoritative,
            id(self._provenance),
        )

    def _payload_bytes(self) -> bytes:
        def segment(row: HeldConfinementLoadSegment) -> dict[str, object]:
            return {
                "executable": row.executable,
                "file_offset": row.file_offset,
                "file_size": row.file_size,
                "memory_size": row.memory_size,
                "readable": row.readable,
                "segment_index": row.segment_index,
                "virtual_address": row.virtual_address,
                "writable": row.writable,
            }

        def anchor(row: HeldConfinementAnchor) -> dict[str, object]:
            return {
                "executable": row.executable,
                "load_segment_index": row.load_segment_index,
                "file_offset": row.file_offset,
                "raw_bytes_hex": row.raw_bytes.hex(),
                "symbol_name": row.symbol_name,
                "symbol_size": row.symbol_size,
                "symbol_type": row.symbol_type,
                "virtual_address": row.virtual_address,
                "writable": row.writable,
            }

        return json.dumps(
            {
                "disassembly_manifest_sha256": self.disassembly_manifest_sha256,
                "filter_program": anchor(self.filter_program),
                "held_elf_sha256": self.held_elf_sha256,
                "held_elf_size": self.held_elf_size,
                "kill_filter": anchor(self.kill_filter),
                "load_segments": [segment(row) for row in self.load_segments],
                "non_authoritative": True,
                "syscall_gadget": anchor(self.syscall_gadget),
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")

    def canonical_bytes(self) -> bytes:
        if (
            self._provenance is not _CONFINEMENT_MANIFEST_TOKEN
            or self._source_state() != self._minted_state
            or type(self.held_elf_sha256) is not str
            or _SHA256_RE.fullmatch(self.held_elf_sha256) is None
            or type(self.disassembly_manifest_sha256) is not str
            or _SHA256_RE.fullmatch(self.disassembly_manifest_sha256) is None
            or type(self.held_elf_size) is not int
            or not 1 <= self.held_elf_size <= _MAX_ELF_BYTES
            or self.non_authoritative is not True
        ):
            raise ToolRunnerError("held confinement anchor provenance is stale")
        if (
            type(self.load_segments) is not tuple
            or not 1 <= len(self.load_segments) <= 32
            or any(type(row) is not HeldConfinementLoadSegment for row in self.load_segments)
            or tuple(row.segment_index for row in self.load_segments)
            != tuple(range(len(self.load_segments)))
            or any(
                type(value) is not int
                for row in self.load_segments
                for value in (
                    row.segment_index,
                    row.file_offset,
                    row.virtual_address,
                    row.file_size,
                    row.memory_size,
                )
            )
            or any(
                row.file_offset < 0
                or row.virtual_address <= 0
                or row.file_size <= 0
                or row.memory_size < row.file_size
                or row.file_offset + row.file_size > self.held_elf_size
                or row.virtual_address + row.memory_size > 1 << 64
                or type(row.readable) is not bool
                or type(row.writable) is not bool
                or type(row.executable) is not bool
                for row in self.load_segments
            )
        ):
            raise ToolRunnerError("held confinement load segments are stale")
        for left, right in zip(self.load_segments, self.load_segments[1:]):
            if (
                right.file_offset < left.file_offset + left.file_size
                or right.virtual_address < left.virtual_address + left.memory_size
            ):
                raise ToolRunnerError("held confinement load segments overlap")
        expected = (
            (self.syscall_gadget, _CONFINEMENT_GADGET_SYMBOL, "STT_FUNC", 2,
             _CONFINEMENT_GADGET_BYTES, True),
            (self.kill_filter, _CONFINEMENT_FILTER_SYMBOL, "STT_OBJECT", 8,
             _CONFINEMENT_FILTER_BYTES, False),
            (self.filter_program, _CONFINEMENT_FPROG_SYMBOL, "STT_OBJECT", 16,
             None, False),
        )
        for row, name, symbol_type, size, raw, executable in expected:
            if (
                type(row) is not HeldConfinementAnchor
                or row.symbol_name != name
                or row.symbol_type != symbol_type
                or type(row.load_segment_index) is not int
                or not 0 <= row.load_segment_index < len(self.load_segments)
                or type(row.file_offset) is not int
                or row.file_offset < 0
                or type(row.virtual_address) is not int
                or row.virtual_address <= 0
                or type(row.symbol_size) is not int
                or row.symbol_size != size
                or type(row.raw_bytes) is not bytes
                or len(row.raw_bytes) != size
                or (raw is not None and row.raw_bytes != raw)
                or row.file_offset + size > self.held_elf_size
                or row.virtual_address + size > 1 << 64
                or type(row.executable) is not bool
                or row.executable is not executable
                or type(row.writable) is not bool
                or row.writable is not False
            ):
                raise ToolRunnerError("held confinement anchor row is stale")
            segment = self.load_segments[row.load_segment_index]
            if (
                row.file_offset < segment.file_offset
                or row.file_offset + size > segment.file_offset + segment.file_size
                or row.virtual_address
                != segment.virtual_address + row.file_offset - segment.file_offset
                or segment.readable is not True
                or segment.writable is not False
                or segment.executable is not executable
            ):
                raise ToolRunnerError("held confinement anchor geometry is stale")
        if (
            self.filter_program.raw_bytes[:8] != b"\x01\x00" + b"\x00" * 6
            or int.from_bytes(self.filter_program.raw_bytes[8:], "little")
            != self.kill_filter.virtual_address
        ):
            raise ToolRunnerError("held confinement fprog is stale")
        anchors = (self.syscall_gadget, self.kill_filter, self.filter_program)
        for left_index, left in enumerate(anchors):
            for right in anchors[left_index + 1:]:
                if max(left.file_offset, right.file_offset) < min(
                    left.file_offset + left.symbol_size,
                    right.file_offset + right.symbol_size,
                ) or max(left.virtual_address, right.virtual_address) < min(
                    left.virtual_address + left.symbol_size,
                    right.virtual_address + right.symbol_size,
                ):
                    raise ToolRunnerError("held confinement anchors overlap")
        encoded = self._payload_bytes()
        if hashlib.sha256(encoded).hexdigest() != self.manifest_sha256:
            raise ToolRunnerError("held confinement anchor manifest is stale")
        return encoded

    def digest(self) -> str:
        self.canonical_bytes()
        return self.manifest_sha256

    def __reduce_ex__(self, _protocol: int) -> object:
        raise TypeError("held confinement anchor manifests cannot be pickled")


@dataclass(frozen=True, slots=True)
class RunnerContract:
    """Exact immutable execution lane and bounded subprocess contract."""

    image_sha256: str
    tool_versions: ToolVersions
    timeout_seconds: float = 10.0
    stdout_cap_bytes: int = _MAX_TOOL_STDOUT
    stderr_cap_bytes: int = _MAX_TOOL_STDERR

    def __post_init__(self) -> None:
        if not isinstance(self.image_sha256, str) or not _IMAGE_RE.fullmatch(
            self.image_sha256
        ):
            raise ValueError("image_sha256 must be sha256:<64 lowercase hex>")
        if not isinstance(self.tool_versions, ToolVersions):
            raise TypeError("tool_versions must be ToolVersions")
        timeout = self.timeout_seconds
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not _is_finite_number(timeout)
            or not 0 < timeout <= _MAX_TIMEOUT_SECONDS
        ):
            raise ValueError("timeout_seconds must be finite and in (0, 60]")
        for value, maximum, label in (
            (self.stdout_cap_bytes, _MAX_TOOL_STDOUT, "stdout_cap_bytes"),
            (self.stderr_cap_bytes, _MAX_TOOL_STDERR, "stderr_cap_bytes"),
        ):
            if type(value) is not int or not 1 <= value <= maximum:
                raise ValueError(f"{label} must be in [1, {maximum}]")


@dataclass(frozen=True, slots=True)
class DirectCallRequirement:
    """Required unique strong-symbol caller-to-wrapper-to-target call chain."""

    caller_symbol: str
    wrapper_symbol: str
    target_symbol: str

    def __post_init__(self) -> None:
        for value, label in (
            (self.caller_symbol, "caller_symbol"),
            (self.wrapper_symbol, "wrapper_symbol"),
            (self.target_symbol, "target_symbol"),
        ):
            if (
                not isinstance(value, str)
                or not value
                or "\n" in value
                or "\r" in value
            ):
                raise ValueError(f"{label} must be one nonempty line")
        if len({self.caller_symbol, self.wrapper_symbol, self.target_symbol}) != 3:
            raise ValueError("caller, wrapper, and target symbols must differ")


@dataclass(frozen=True, slots=True)
class ImmutableObjectDecodeRequest:
    """Exact held-object identity and bounded spans requested from the decoder."""

    object_index: int
    canonical_path: str
    elf_sha256: str
    elf_type: str
    spans: tuple[ExactSpan, ...]

    def __post_init__(self) -> None:
        if type(self.object_index) is not int or not 0 <= self.object_index < 64:
            raise ValueError("decoder object index is outside hard capacity")
        if (
            type(self.canonical_path) is not str
            or not self.canonical_path.startswith("/")
            or posixpath.normpath(self.canonical_path) != self.canonical_path
            or any(character in self.canonical_path for character in "\0\r\n")
            or len(self.canonical_path.encode("utf-8", "strict")) > 4_096
        ):
            raise ValueError("decoder object path must be canonical and absolute")
        if type(self.elf_sha256) is not str or _SHA256_RE.fullmatch(
            self.elf_sha256
        ) is None:
            raise ValueError("decoder object digest must be lowercase SHA-256")
        if self.elf_type not in {"ET_EXEC", "ET_DYN"}:
            raise ValueError("decoder object ELF type is unsupported")
        if (
            type(self.spans) is not tuple
            or not self.spans
            or len(self.spans) > _MAX_SELECTED_SPANS
            or any(type(item) is not ExactSpan for item in self.spans)
            or self.spans != tuple(sorted(self.spans))
            or len(set(self.spans)) != len(self.spans)
            or any(
                right.start_virtual_address < left.end_virtual_address
                for left, right in zip(self.spans, self.spans[1:])
            )
        ):
            raise ValueError("decoder object spans must be canonical and bounded")

    def canonical_bytes(self) -> bytes:
        self.__post_init__()
        return json.dumps(
            {
                "canonical_path": self.canonical_path,
                "elf_sha256": self.elf_sha256,
                "elf_type": self.elf_type,
                "object_index": self.object_index,
                "spans": [
                    [item.start_virtual_address, item.end_virtual_address]
                    for item in self.spans
                ],
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")

    def digest(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()


@dataclass(frozen=True, slots=True, init=False)
class ImmutableObjectDecodePreamble:
    """Runner-minted immutable-object readelf evidence reusable across spans."""

    elf_sha256: str
    elf_type: str
    image_sha256: str
    tool_versions: ToolVersions
    readelf_text: str
    evidence_sha256: str
    _provenance: object

    def __init__(
        self,
        token: object,
        *,
        request: ImmutableObjectDecodeRequest,
        contract: RunnerContract,
        readelf_text: str,
    ) -> None:
        if token is not _DECODE_PREAMBLE_TOKEN:
            raise TypeError("immutable object decode preamble is runner-minted")
        if type(request) is not ImmutableObjectDecodeRequest:
            raise TypeError("decode request has the wrong exact type")
        if type(contract) is not RunnerContract:
            raise TypeError("runner contract has the wrong exact type")
        if (
            type(readelf_text) is not str
            or not readelf_text
            or not readelf_text.isascii()
            or len(readelf_text) > contract.stdout_cap_bytes
        ):
            raise ToolRunnerError("immutable decoder readelf preamble is malformed")
        values = {
            "elf_sha256": request.elf_sha256,
            "elf_type": request.elf_type,
            "image_sha256": contract.image_sha256,
            "tool_versions": contract.tool_versions,
            "readelf_text": readelf_text,
            "_provenance": token,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "evidence_sha256",
            hashlib.sha256(self._evidence_bytes()).hexdigest(),
        )

    def _evidence_bytes(self) -> bytes:
        return json.dumps(
            {
                "elf_sha256": self.elf_sha256,
                "elf_type": self.elf_type,
                "image_sha256": self.image_sha256,
                "readelf_text": self.readelf_text,
                "tool_versions": {
                    "nm": self.tool_versions.nm,
                    "objdump": self.tool_versions.objdump,
                    "readelf": self.tool_versions.readelf,
                },
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")

    def validate(
        self,
        request: ImmutableObjectDecodeRequest,
        contract: RunnerContract,
    ) -> str:
        if (
            self._provenance is not _DECODE_PREAMBLE_TOKEN
            or type(request) is not ImmutableObjectDecodeRequest
            or type(contract) is not RunnerContract
            or type(self.tool_versions) is not ToolVersions
            or self.elf_sha256 != request.elf_sha256
            or self.elf_type != request.elf_type
            or self.image_sha256 != contract.image_sha256
            or self.tool_versions != contract.tool_versions
            or type(self.readelf_text) is not str
            or not self.readelf_text
            or not self.readelf_text.isascii()
            or len(self.readelf_text) > contract.stdout_cap_bytes
            or hashlib.sha256(self._evidence_bytes()).hexdigest()
            != self.evidence_sha256
        ):
            raise ToolRunnerError("immutable decoder readelf preamble is stale")
        return self.readelf_text


@dataclass(frozen=True, slots=True, init=False)
class ImmutableObjectDecodeResult:
    """Provenance-minted immutable-image exact-span decoder result."""

    request: ImmutableObjectDecodeRequest
    manifest: ExactSpanManifest
    request_sha256: str
    manifest_sha256: str
    immutable_tool_provenance_bound: bool
    selected_spans_complete: bool
    whole_object_complete: bool
    non_authoritative: bool
    preamble: ImmutableObjectDecodePreamble | None
    _minted_request_sha256: str
    _minted_manifest_sha256: str
    _provenance: object

    def __init__(
        self,
        token: object,
        request: ImmutableObjectDecodeRequest,
        manifest: ExactSpanManifest,
        *,
        deadline_monotonic: float | None = None,
        preamble: ImmutableObjectDecodePreamble | None = None,
    ) -> None:
        if token is not _DECODE_RESULT_TOKEN:
            raise TypeError("immutable object decode result is runner-minted")
        if type(request) is not ImmutableObjectDecodeRequest:
            raise TypeError("decode request has the wrong exact type")
        if type(manifest) is not ExactSpanManifest:
            raise TypeError("exact-span manifest has the wrong exact type")
        if preamble is not None:
            if type(preamble) is not ImmutableObjectDecodePreamble:
                raise TypeError("decoder result preamble has the wrong exact type")
            preamble.validate(
                request,
                RunnerContract(
                    manifest.image_sha256,
                    manifest.tool_versions,
                ),
            )
        if deadline_monotonic is not None and (
            isinstance(deadline_monotonic, bool)
            or not isinstance(deadline_monotonic, (int, float))
            or not _is_finite_number(deadline_monotonic)
        ):
            raise ValueError("decoder result deadline must be finite")
        if (
            deadline_monotonic is not None
            and time.monotonic() >= float(deadline_monotonic)
        ):
            raise ToolRunnerError("decoder result deadline expired before mint")
        request_sha256 = request.digest()
        manifest_sha256 = manifest.digest(deadline_monotonic)
        values = {
            "request": request,
            "manifest": manifest,
            "request_sha256": request_sha256,
            "manifest_sha256": manifest_sha256,
            "immutable_tool_provenance_bound": True,
            "selected_spans_complete": True,
            "whole_object_complete": False,
            "non_authoritative": True,
            "preamble": preamble,
            "_minted_request_sha256": request_sha256,
            "_minted_manifest_sha256": manifest_sha256,
            "_provenance": token,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        if (
            deadline_monotonic is not None
            and time.monotonic() >= float(deadline_monotonic)
        ):
            raise ToolRunnerError("decoder result deadline expired during mint")

    def canonical_bytes(self, deadline_monotonic: float | None = None) -> bytes:
        if (
            self._provenance is not _DECODE_RESULT_TOKEN
            or type(self.request) is not ImmutableObjectDecodeRequest
            or type(self.manifest) is not ExactSpanManifest
            or self.immutable_tool_provenance_bound is not True
            or self.selected_spans_complete is not True
            or self.whole_object_complete is not False
            or self.non_authoritative is not True
            or (
                self.preamble is not None
                and type(self.preamble) is not ImmutableObjectDecodePreamble
            )
            or self.request_sha256 != self._minted_request_sha256
            or self.manifest_sha256 != self._minted_manifest_sha256
        ):
            raise ToolRunnerError("immutable decoder provenance or flags are stale")
        request_bytes = self.request.canonical_bytes()
        manifest_bytes = self.manifest.canonical_bytes(deadline_monotonic)
        if self.preamble is not None:
            self.preamble.validate(
                self.request,
                RunnerContract(
                    self.manifest.image_sha256,
                    self.manifest.tool_versions,
                ),
            )
        if (
            hashlib.sha256(request_bytes).hexdigest() != self.request_sha256
            or hashlib.sha256(manifest_bytes).hexdigest() != self.manifest_sha256
            or self.manifest.elf_sha256 != self.request.elf_sha256
            or self.manifest.elf_type != self.request.elf_type
            or self.manifest.spans != self.request.spans
        ):
            raise ToolRunnerError("immutable decoder result binding is stale")
        return json.dumps(
            {
                "immutable_tool_provenance_bound": True,
                "manifest_sha256": self.manifest_sha256,
                "non_authoritative": True,
                "request_sha256": self.request_sha256,
                "selected_spans_complete": True,
                "whole_object_complete": False,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")

    def digest(self, deadline_monotonic: float | None = None) -> str:
        return hashlib.sha256(
            self.canonical_bytes(deadline_monotonic)
        ).hexdigest()


@dataclass(frozen=True, slots=True)
class BoundDirectCall:
    """Raw-byte-bound E8 edge selected from the canonical manifest."""

    wrapper_rip: int
    target_rip: int
    call_rip: int
    return_rip: int
    byte_digest: str


@dataclass(frozen=True, slots=True)
class CommandResult:
    """Bounded raw subprocess result used by the injectable command adapter."""

    returncode: int | None
    stdout: bytes
    stderr: bytes
    timed_out: bool = False
    oversized: bool = False
    transport_error: bool = False

    def __post_init__(self) -> None:
        if self.returncode is not None and type(self.returncode) is not int:
            raise TypeError("returncode must be an exact integer or None")
        if type(self.stdout) is not bytes or type(self.stderr) is not bytes:
            raise TypeError("command output must be exact bytes")
        if any(
            type(value) is not bool
            for value in (self.timed_out, self.oversized, self.transport_error)
        ):
            raise TypeError("command status flags must be exact booleans")
        if self.returncode is None and not any(
            (self.timed_out, self.oversized, self.transport_error)
        ):
            raise ValueError("missing returncode requires a command fault")

    @property
    def succeeded(self) -> bool:
        """Return whether bounded transport exited successfully."""
        return self.returncode == 0 and not any(
            (self.timed_out, self.oversized, self.transport_error)
        )


@dataclass(frozen=True, slots=True, weakref_slot=True)
class SpooledCommandResult:
    """Bounded metadata for output written directly to two private FDs."""

    returncode: int | None
    stdout_sha256: str
    stderr_sha256: str
    stdout_byte_count: int
    stderr_byte_count: int
    stdout_device: int
    stdout_inode: int
    stderr_device: int
    stderr_inode: int
    timed_out: bool = False
    cancelled: bool = False
    oversized: bool = False
    transport_error: bool = False
    write_error: bool = False
    stdout_complete: bool = False
    stderr_complete: bool = False

    def __post_init__(self) -> None:
        if self.returncode is not None and type(self.returncode) is not int:
            raise TypeError("spooled returncode must be an exact integer or None")
        if any(
            type(value) is not str or _SHA256_RE.fullmatch(value) is None
            for value in (self.stdout_sha256, self.stderr_sha256)
        ):
            raise ValueError("spooled output digest is malformed")
        if any(
            type(value) is not int or value < 0
            for value in (
                self.stdout_byte_count,
                self.stderr_byte_count,
                self.stdout_device,
                self.stdout_inode,
                self.stderr_device,
                self.stderr_inode,
            )
        ):
            raise ValueError("spooled output count or identity is malformed")
        if any(
            type(value) is not bool
            for value in (
                self.timed_out,
                self.cancelled,
                self.oversized,
                self.transport_error,
                self.write_error,
                self.stdout_complete,
                self.stderr_complete,
            )
        ):
            raise TypeError("spooled output status flags must be exact booleans")
        if self.returncode is None and not any(
            (
                self.timed_out,
                self.cancelled,
                self.oversized,
                self.transport_error,
                self.write_error,
            )
        ):
            raise ValueError("missing returncode requires a spooled command fault")

    @property
    def succeeded(self) -> bool:
        """Return whether the complete bounded transport exited successfully."""
        return (
            self.returncode == 0
            and self.stdout_complete
            and self.stderr_complete
            and not any(
                (
                    self.timed_out,
                    self.cancelled,
                    self.oversized,
                    self.transport_error,
                    self.write_error,
                )
            )
        )


_SPOOLED_RESULT_LOCK = threading.Lock()
_SPOOLED_RESULT_MINTS: dict[
    int,
    tuple[
        weakref.ReferenceType[SpooledCommandResult],
        tuple[str, ...],
        tuple[object, ...],
    ],
] = {}


def _spooled_result_state(result: SpooledCommandResult) -> tuple[object, ...]:
    return (
        result.returncode,
        result.stdout_sha256,
        result.stderr_sha256,
        result.stdout_byte_count,
        result.stderr_byte_count,
        result.stdout_device,
        result.stdout_inode,
        result.stderr_device,
        result.stderr_inode,
        result.timed_out,
        result.cancelled,
        result.oversized,
        result.transport_error,
        result.write_error,
        result.stdout_complete,
        result.stderr_complete,
    )


def _register_production_spooled_result(
    result: SpooledCommandResult,
    command: tuple[str, ...],
) -> None:
    key = id(result)

    def remove(reference: weakref.ReferenceType[SpooledCommandResult]) -> None:
        with _SPOOLED_RESULT_LOCK:
            current = _SPOOLED_RESULT_MINTS.get(key)
            if current is not None and current[0] is reference:
                _SPOOLED_RESULT_MINTS.pop(key, None)

    reference = weakref.ref(result, remove)
    with _SPOOLED_RESULT_LOCK:
        _SPOOLED_RESULT_MINTS[key] = (
            reference,
            command,
            _spooled_result_state(result),
        )


def _is_production_spooled_result(
    result: SpooledCommandResult,
    command: tuple[str, ...],
) -> bool:
    if type(result) is not SpooledCommandResult or type(command) is not tuple:
        return False
    with _SPOOLED_RESULT_LOCK:
        current = _SPOOLED_RESULT_MINTS.get(id(result))
        return (
            current is not None
            and current[0]() is result
            and current[1] == command
            and current[2] == _spooled_result_state(result)
        )


_Executor = Callable[..., CommandResult]
_DockerPrefix = tuple[str, ...]
_Cleanup = Callable[[_DockerPrefix, str, float], None]


@dataclass(frozen=True, slots=True)
class SnapshotIdentity:
    """Full stable stat identity for a held regular file."""

    device: int
    inode: int
    mode: int
    link_count: int
    uid: int
    gid: int
    size: int
    mtime_ns: int
    ctime_ns: int


class HeldFinalElf:
    """Opaque live capability for one descriptor-held private ELF snapshot."""

    __slots__ = (
        "_caller_call_binding",
        "_confinement_anchors_binding",
        "_direct_call_binding",
        "_fd",
        "_identity",
        "_manifest_digest",
        "_path",
        "_sha256",
        "manifest",
        "caller_call",
        "direct_call",
        "confinement_anchors",
    )

    def __init__(
        self,
        fd: int,
        path: str,
        identity: SnapshotIdentity,
        sha256: str,
        manifest: DisassemblyManifest,
        caller_call: BoundDirectCall,
        direct_call: BoundDirectCall,
        confinement_anchors: HeldConfinementAnchorManifest | None = None,
    ) -> None:
        if (
            type(manifest) is not DisassemblyManifest
            or type(caller_call) is not BoundDirectCall
            or type(direct_call) is not BoundDirectCall
        ):
            raise TypeError("held ELF evidence has the wrong exact type")
        entries = {entry.address: entry for entry in manifest.function_entries}
        instructions = {
            instruction.address: instruction
            for instruction in manifest.instructions
        }

        def binds(edge: BoundDirectCall) -> bool:
            wrapper = entries.get(edge.wrapper_rip)
            target = entries.get(edge.target_rip)
            instruction = instructions.get(edge.call_rip)
            if wrapper is None or target is None or instruction is None:
                return False
            raw = instruction.raw_bytes
            return (
                wrapper.address <= edge.call_rip
                and edge.return_rip < wrapper.end_rip
                and instruction.terminator == "call_direct"
                and instruction.target_scope == "candidate"
                and instruction.direct_target_rip == edge.target_rip
                and instruction.fallthrough_rip == edge.return_rip
                and instruction.end_rip == edge.return_rip
                and instruction.byte_digest == edge.byte_digest
                and len(raw) == 5
                and raw[0] == 0xE8
                and edge.call_rip
                + 5
                + int.from_bytes(raw[1:], "little", signed=True)
                == edge.target_rip
            )

        caller_entry = entries.get(caller_call.wrapper_rip)
        wrapper_entry = entries.get(direct_call.wrapper_rip)
        target_entry = entries.get(direct_call.target_rip)
        if (
            manifest.elf_sha256 != sha256
            or caller_entry is None
            or wrapper_entry is None
            or target_entry is None
            or caller_call.target_rip != direct_call.wrapper_rip
            or len({
                caller_call.wrapper_rip,
                direct_call.wrapper_rip,
                direct_call.target_rip,
            }) != 3
            or any(
                entry.aliases or entry.symbol_type not in {"T", "t"}
                for entry in (caller_entry, wrapper_entry, target_entry)
            )
            or not caller_entry.selected_root
            or caller_entry.direct_scope
            or not wrapper_entry.selected_root
            or wrapper_entry.direct_scope
            or not target_entry.direct_scope
            or target_entry.selected_root
            or not binds(caller_call)
            or not binds(direct_call)
        ):
            raise ToolRunnerError("held ELF evidence does not bind its manifest")
        manifest_digest = manifest.digest()
        self._fd = fd
        self._path = path
        self._identity = identity
        self._sha256 = sha256
        self.manifest = manifest
        self.caller_call = caller_call
        self.direct_call = direct_call
        if confinement_anchors is not None:
            if type(confinement_anchors) is not HeldConfinementAnchorManifest:
                raise TypeError("confinement anchors have the wrong exact type")
            confinement_anchors.canonical_bytes()
            if (
                confinement_anchors.held_elf_sha256 != sha256
                or confinement_anchors.held_elf_size != identity.size
                or confinement_anchors.disassembly_manifest_sha256
                != manifest.digest()
            ):
                raise ToolRunnerError("confinement anchors differ from held ELF")
        self.confinement_anchors = confinement_anchors
        self._manifest_digest = manifest_digest
        self._caller_call_binding = caller_call
        self._direct_call_binding = direct_call
        self._confinement_anchors_binding = confinement_anchors

    @property
    def elf_sha256(self) -> str:
        return self._sha256

    @property
    def snapshot_identity(self) -> SnapshotIdentity:
        return self._identity

    @property
    def snapshot_path(self) -> str:
        """Return the private path only while its held identity still attests."""
        self.attest()
        return self._path

    def attest(self) -> str:
        """Recheck the held descriptor/path identity and full ELF digest."""
        try:
            evidence_is_current = (
                type(self.manifest) is DisassemblyManifest
                and self.manifest.digest() == self._manifest_digest
                and type(self.caller_call) is BoundDirectCall
                and self.caller_call == self._caller_call_binding
                and type(self.direct_call) is BoundDirectCall
                and self.direct_call == self._direct_call_binding
                and self.confinement_anchors
                == self._confinement_anchors_binding
            )
        except (AttributeError, TypeError, ValueError):
            evidence_is_current = False
        if not evidence_is_current:
            raise ToolRunnerError("held ELF evidence is forged or stale")
        _check_snapshot_digest(
            self._fd, self._path, self._identity, self._sha256
        )
        if self.confinement_anchors is not None:
            if type(self.confinement_anchors) is not HeldConfinementAnchorManifest:
                raise ToolRunnerError("held confinement anchors were replaced")
            self.confinement_anchors.canonical_bytes()
            if (
                self.confinement_anchors.held_elf_sha256 != self._sha256
                or self.confinement_anchors.held_elf_size != self._identity.size
                or self.confinement_anchors.disassembly_manifest_sha256
                != self.manifest.digest()
            ):
                raise ToolRunnerError("held confinement anchor binding is stale")
        return self._sha256


def _identity(info: os.stat_result) -> SnapshotIdentity:
    return SnapshotIdentity(
        device=int(info.st_dev),
        inode=int(info.st_ino),
        mode=int(info.st_mode),
        link_count=int(info.st_nlink),
        uid=int(info.st_uid),
        gid=int(info.st_gid),
        size=int(info.st_size),
        mtime_ns=int(info.st_mtime_ns),
        ctime_ns=int(info.st_ctime_ns),
    )


def _open_flags() -> int:
    return (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )


def _open_held_path(
    path: str,
    flags: int,
    *,
    failure: str,
    mode: int | None = None,
) -> int:
    """Open one held path through bounded interruption retry."""
    try:
        if mode is None:
            return _retry_interrupted(lambda: os.open(path, flags))
        return _retry_interrupted(lambda: os.open(path, flags, mode))
    except OSError as exc:
        raise ToolRunnerError(failure) from exc


def _require_regular_binding(
    fd: int,
    path: str,
    *,
    expected: SnapshotIdentity | None = None,
    snapshot: bool = False,
) -> SnapshotIdentity:
    def binding_snapshot() -> tuple[os.stat_result, os.stat_result]:
        return (
            os.fstat(fd),
            os.stat(path, follow_symlinks=False),
        )

    try:
        opened, bound = _retry_interrupted(binding_snapshot)
    except OSError as exc:
        raise ToolRunnerError("held ELF path or descriptor is unavailable") from exc
    opened_identity = _identity(opened)
    if (
        not stat.S_ISREG(opened.st_mode)
        or not stat.S_ISREG(bound.st_mode)
        or opened.st_nlink != 1
        or bound.st_nlink != 1
        or opened_identity != _identity(bound)
        or (expected is not None and opened_identity != expected)
        or (
            snapshot
            and (
                stat.S_IMODE(opened.st_mode) != _SNAPSHOT_MODE
                or opened.st_uid != os.geteuid()
                or opened.st_gid != os.getegid()
            )
        )
    ):
        raise ToolRunnerError("held ELF is not the expected private regular file")
    if snapshot:
        try:
            directory = _retry_interrupted(
                lambda: os.stat(
                    os.path.dirname(path), follow_symlinks=False
                )
            )
        except OSError as exc:
            raise ToolRunnerError("held ELF private directory is unavailable") from exc
        if (
            not stat.S_ISDIR(directory.st_mode)
            or stat.S_IMODE(directory.st_mode) != 0o700
            or directory.st_uid != os.geteuid()
            or directory.st_gid != os.getegid()
        ):
            raise ToolRunnerError("held ELF private directory is not mode 0700")
    if not 0 < opened.st_size <= _MAX_ELF_BYTES:
        raise ToolRunnerError("held ELF byte length is outside hard capacity")
    return opened_identity


def _pread_snapshot(fd: int, byte_count: int, offset: int) -> bytes:
    try:
        chunk = _retry_interrupted(lambda: os.pread(fd, byte_count, offset))
    except OSError as exc:
        raise ToolRunnerError("held ELF descriptor cannot be read") from exc
    if type(chunk) is not bytes or len(chunk) > byte_count:
        raise ToolRunnerError("held ELF descriptor returned invalid bytes")
    return chunk


def _held_fd_grew(fd: int, size: int) -> bool:
    return bool(_pread_snapshot(fd, 1, size))


def _read_fd(fd: int, size: int) -> bytes:
    chunks: list[bytes] = []
    offset = 0
    while offset < size:
        chunk = _pread_snapshot(fd, min(1024 * 1024, size - offset), offset)
        if not chunk:
            raise ToolRunnerError("held ELF changed during descriptor read")
        chunks.append(chunk)
        offset += len(chunk)
    if _held_fd_grew(fd, size):
        raise ToolRunnerError("held ELF grew during descriptor read")
    return b"".join(chunks)


def _check_snapshot(
    fd: int,
    path: str,
    identity: SnapshotIdentity,
    sha256: str,
) -> bytes:
    current = _require_regular_binding(
        fd, path, expected=identity, snapshot=True
    )
    raw = _read_fd(fd, current.size)
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ToolRunnerError("held ELF bytes changed")
    _require_regular_binding(fd, path, expected=identity, snapshot=True)
    return raw


def _check_snapshot_digest(
    fd: int,
    path: str,
    identity: SnapshotIdentity,
    sha256: str,
) -> None:
    """Reattest identity and digest with bounded memory."""

    current = _require_regular_binding(
        fd, path, expected=identity, snapshot=True
    )
    hasher = hashlib.sha256()
    offset = 0
    while offset < current.size:
        chunk = _pread_snapshot(
            fd, min(1024 * 1024, current.size - offset), offset
        )
        if not chunk:
            raise ToolRunnerError("held ELF changed during descriptor read")
        hasher.update(chunk)
        offset += len(chunk)
    if _held_fd_grew(fd, current.size):
        raise ToolRunnerError("held ELF grew during descriptor read")
    if hasher.hexdigest() != sha256:
        raise ToolRunnerError("held ELF bytes changed")
    _require_regular_binding(fd, path, expected=identity, snapshot=True)


def _check_snapshot_matches(
    fd: int,
    path: str,
    identity: SnapshotIdentity,
    sha256: str,
    expected: bytes,
) -> None:
    """Reattest exact bytes and digest without materializing a second ELF."""

    current = _require_regular_binding(
        fd, path, expected=identity, snapshot=True
    )
    if type(expected) is not bytes or current.size != len(expected):
        raise ToolRunnerError("held ELF bytes changed")
    expected_view = memoryview(expected)
    hasher = hashlib.sha256()
    offset = 0
    while offset < current.size:
        chunk = _pread_snapshot(
            fd, min(1024 * 1024, current.size - offset), offset
        )
        if not chunk:
            raise ToolRunnerError("held ELF changed during descriptor read")
        end = offset + len(chunk)
        if memoryview(chunk) != expected_view[offset:end]:
            raise ToolRunnerError("held ELF bytes changed")
        hasher.update(chunk)
        offset = end
    if _held_fd_grew(fd, current.size):
        raise ToolRunnerError("held ELF grew during descriptor read")
    if hasher.hexdigest() != sha256:
        raise ToolRunnerError("held ELF bytes changed")
    _require_regular_binding(fd, path, expected=identity, snapshot=True)


def _write_all(fd: int, raw: bytes) -> None:
    raw_view = memoryview(raw)
    offset = 0
    while offset < len(raw):
        try:
            written = _retry_interrupted(
                lambda: os.write(fd, raw_view[offset:])
            )
        except OSError as exc:
            raise ToolRunnerError("private ELF snapshot cannot be written") from exc
        if type(written) is not int or written > len(raw) - offset:
            raise ToolRunnerError(
                "private ELF snapshot write returned invalid progress"
            )
        if written <= 0:
            raise ToolRunnerError("private ELF snapshot write made no progress")
        offset += written


def _finalize_snapshot_writer(fd: int) -> None:
    """Persist and freeze one snapshot through bounded syscall retries."""
    if type(fd) is not int or fd < 3:
        raise TypeError("snapshot writer must be an exact int >= 3")
    try:
        _retry_interrupted(lambda: os.fsync(fd))
        _retry_interrupted(lambda: os.fchmod(fd, _SNAPSHOT_MODE))
        _retry_interrupted(lambda: os.fsync(fd))
    except OSError as exc:
        raise ToolRunnerError("private ELF snapshot cannot be finalized") from exc


def _secure_snapshot_directory(path: str) -> None:
    """Set one private snapshot directory to its exact required mode."""
    try:
        _retry_interrupted(lambda: os.chmod(path, 0o700))
    except OSError as exc:
        raise ToolRunnerError(
            "private snapshot directory cannot be secured"
        ) from exc


def _duplicate_snapshot_fd(fd: int, identity: SnapshotIdentity) -> int:
    """Duplicate, confine, and reattest one held snapshot descriptor."""
    if type(fd) is not int or fd < 3 or type(identity) is not SnapshotIdentity:
        raise TypeError("snapshot duplicate inputs are malformed")
    duplicate = -1
    try:
        duplicate = _retry_interrupted(lambda: os.dup(fd))
        _retry_interrupted(lambda: os.set_inheritable(duplicate, False))
        duplicate_identity = _identity(
            _retry_interrupted(lambda: os.fstat(duplicate))
        )
        if duplicate_identity != identity:
            raise ToolRunnerError("snapshot duplicate changed identity")
        return duplicate
    except BaseException as exc:
        if duplicate >= 0:
            _close_fds_after_failure(exc, duplicate)
        raise


class ImmutableObjectDecodeSnapshot:
    """Reusable descriptor-held exact ELF snapshot for bounded decoding."""

    __slots__ = (
        "_directory", "_fd", "_identity", "_lock", "_path", "_sha256",
    )

    def __init__(self, elf_bytes: bytes, elf_sha256: str) -> None:
        if (
            type(elf_bytes) is not bytes
            or not 64 <= len(elf_bytes) <= _MAX_ELF_BYTES
            or type(elf_sha256) is not str
            or _SHA256_RE.fullmatch(elf_sha256) is None
            or hashlib.sha256(elf_bytes).hexdigest() != elf_sha256
        ):
            raise ToolRunnerError("decoder snapshot source is malformed")
        directory = tempfile.TemporaryDirectory(
            prefix="cmodels-held-object-decode-"
        )
        path = str(Path(directory.name) / "final.elf")
        fd = -1
        writer = -1
        try:
            _secure_snapshot_directory(directory.name)
            writer = _open_held_path(
                path,
                os.O_WRONLY
                | os.O_CREAT
                | os.O_EXCL
                | getattr(os, "O_CLOEXEC", 0)
                | getattr(os, "O_NOFOLLOW", 0),
                mode=0o600,
                failure="private ELF snapshot cannot be opened for writing",
            )
            _write_all(writer, elf_bytes)
            _finalize_snapshot_writer(writer)
            writer_to_close = writer
            writer = -1
            os.close(writer_to_close)
            fd = _open_held_path(
                path,
                _open_flags(),
                failure="private ELF snapshot cannot be opened for reading",
            )
            identity = _require_regular_binding(fd, path, snapshot=True)
            _check_snapshot_matches(
                fd, path, identity, elf_sha256, elf_bytes
            )
        except BaseException as exc:
            _close_fds_after_failure(
                exc,
                *(candidate for candidate in (writer, fd) if candidate >= 0),
            )
            try:
                directory.cleanup()
            except BaseException as cleanup_error:
                _add_rollback_note(
                    exc, cleanup_error, "snapshot directory"
                )
            raise
        self._directory: tempfile.TemporaryDirectory[str] | None = directory
        self._fd = fd
        self._identity = identity
        self._lock = threading.RLock()
        self._path = path
        self._sha256 = elf_sha256

    @contextlib.contextmanager
    def borrow(
        self, elf_bytes: bytes, elf_sha256: str
    ) -> Iterator[tuple[str, int, SnapshotIdentity]]:
        """Yield one duplicate held descriptor after exact reattestation."""

        with self._lock:
            if (
                self._directory is None
                or self._fd < 0
                or elf_sha256 != self._sha256
            ):
                raise ToolRunnerError("decoder snapshot is unavailable or stale")
            _check_snapshot_matches(
                self._fd,
                self._path,
                self._identity,
                self._sha256,
                elf_bytes,
            )
            duplicate = _duplicate_snapshot_fd(self._fd, self._identity)
            try:
                yield self._path, duplicate, self._identity
            except BaseException as exc:
                _close_fds_after_failure(exc, duplicate)
                raise
            else:
                os.close(duplicate)

    def close(self) -> None:
        """Close held descriptor and remove only this private directory."""

        with self._lock:
            directory = self._directory
            if directory is None:
                return
            fd = self._fd
            self._fd = -1
            first_error: BaseException | None = None
            if fd >= 0:
                try:
                    os.close(fd)
                except BaseException as exc:
                    first_error = exc
            try:
                directory.cleanup()
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
            else:
                self._directory = None
            if first_error is not None:
                raise first_error

    def __enter__(self) -> ImmutableObjectDecodeSnapshot:
        return self

    def __exit__(
        self,
        _exc_type: object,
        exc_value: object,
        _traceback: object,
    ) -> None:
        if isinstance(exc_value, BaseException):
            try:
                self.close()
            except BaseException as cleanup_error:
                _add_rollback_note(
                    exc_value, cleanup_error, "snapshot context"
                )
            return
        self.close()


class ImmutableDockerToolSession:
    """ID-owned hardened container reused for one exact decoder snapshot."""

    __slots__ = (
        "_container_id", "_contract", "_docker_prefix", "_elf_bytes",
        "_elf_sha256", "_executor", "_lock", "_name", "_snapshot",
        "_state",
    )

    def __init__(
        self,
        snapshot: ImmutableObjectDecodeSnapshot,
        elf_bytes: bytes,
        elf_sha256: str,
        contract: RunnerContract,
        docker_prefix: Iterable[str],
        *,
        deadline_monotonic: float,
        executor: _Executor | None = None,
    ) -> None:
        if (
            type(snapshot) is not ImmutableObjectDecodeSnapshot
            or type(contract) is not RunnerContract
            or isinstance(deadline_monotonic, bool)
            or not isinstance(deadline_monotonic, (int, float))
            or not _is_finite_number(deadline_monotonic)
            or time.monotonic() >= float(deadline_monotonic)
            or executor is not None and not callable(executor)
        ):
            raise ToolRunnerError("immutable Docker session inputs are malformed")
        frozen = _freeze_docker_prefix(docker_prefix, None)
        self._container_id: str | None = None
        self._contract = contract
        self._docker_prefix = frozen
        self._elf_bytes = elf_bytes
        self._elf_sha256 = elf_sha256
        self._executor = _run_capped if executor is None else executor
        self._lock = threading.RLock()
        self._name = f"cmodels_cfi_session_{secrets.token_hex(12)}"
        self._snapshot = snapshot
        self._state = "starting"
        try:
            with snapshot.borrow(elf_bytes, elf_sha256) as (
                snapshot_path, _fd, _identity,
            ):
                result = self._run(
                    (
                        *frozen,
                        "create",
                        "--name", self._name,
                        "--pull=never",
                        "--network=none",
                        "--read-only",
                        "--tmpfs", "/tmp:exec,size=64m",
                        "--cap-drop=ALL",
                        "--security-opt=no-new-privileges",
                        "-u", "65534:65534",
                        "--memory=128m",
                        "--pids-limit=64",
                        "--cpus=1",
                        "-e", "LC_ALL=C",
                        "-e", f"CMODELS_ELF_SHA256={elf_sha256}",
                        "-v", f"{snapshot_path}:{_CONTAINER_ELF}:ro",
                        "--entrypoint=/bin/sh",
                        contract.image_sha256,
                        "-c", "while :; do /bin/sleep 3600; done",
                    ),
                    deadline=float(deadline_monotonic),
                    stdout_cap=256,
                    stderr_cap=contract.stderr_cap_bytes,
                )
            try:
                container_id = result.stdout.decode("ascii", "strict").strip()
            except UnicodeDecodeError as exc:
                raise ToolRunnerError(
                    "immutable Docker session create ID is malformed"
                ) from exc
            if re.fullmatch(r"[0-9a-f]{64}", container_id) is None:
                raise ToolRunnerError(
                    "immutable Docker session create ID is malformed"
                )
            self._container_id = container_id
            started = self._run(
                (*frozen, "start", container_id),
                deadline=float(deadline_monotonic),
                stdout_cap=256,
                stderr_cap=contract.stderr_cap_bytes,
            )
            try:
                started_id = started.stdout.decode("ascii", "strict").strip()
            except UnicodeDecodeError as exc:
                raise ToolRunnerError(
                    "immutable Docker session start ID differs"
                ) from exc
            if started_id != container_id:
                raise ToolRunnerError(
                    "immutable Docker session start ID differs"
                )
            with snapshot.borrow(elf_bytes, elf_sha256):
                pass
            self._state = "ready"
        except BaseException:
            self._state = "poisoned"
            try:
                self._remove_and_require_absent(
                    # Cleanup is a separate security obligation. The failed
                    # create/start operation may have consumed its complete
                    # shared deadline, but removal must still get one bounded
                    # attempt before startup failure returns.
                    deadline=time.monotonic()
                    + min(5.0, float(contract.timeout_seconds))
                )
            except BaseException as cleanup_error:
                raise ToolRunnerError(
                    "immutable Docker session startup cleanup failed"
                ) from cleanup_error
            raise

    def _run(
        self,
        command: tuple[str, ...],
        *,
        deadline: float,
        stdout_cap: int,
        stderr_cap: int,
    ) -> CommandResult:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ToolRunnerError("immutable Docker session deadline expired")
        try:
            result = self._executor(
                command,
                timeout_seconds=min(
                    float(self._contract.timeout_seconds), remaining,
                ),
                stdout_cap_bytes=stdout_cap,
                stderr_cap_bytes=stderr_cap,
            )
            _validate_result(
                result, stdout_cap=stdout_cap, stderr_cap=stderr_cap,
            )
            return result
        except ToolRunnerError:
            raise
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit, GeneratorExit)):
                raise
            raise ToolRunnerError(
                "immutable Docker session command failed closed"
            ) from exc

    def execute(
        self,
        tool_argv: tuple[str, ...],
        *,
        deadline_monotonic: float,
        stdout_cap_bytes: int,
    ) -> str:
        """Run one hash-gated bounded tool command inside owned container."""

        with self._lock:
            container_id = self._container_id
            if (
                self._state != "ready"
                or type(container_id) is not str
                or type(tool_argv) is not tuple
                or not tool_argv
                or any(
                    type(part) is not str
                    or not part
                    or any(mark in part for mark in ("\0", "\r", "\n"))
                    for part in tool_argv
                )
                or type(stdout_cap_bytes) is not int
                or not 1 <= stdout_cap_bytes <= self._contract.stdout_cap_bytes
            ):
                raise ToolRunnerError(
                    "immutable Docker session execution is malformed"
                )
            try:
                with self._snapshot.borrow(
                    self._elf_bytes, self._elf_sha256
                ):
                    result = self._run(
                        (
                            *self._docker_prefix,
                            "exec",
                            "-e", "LC_ALL=C",
                            "-e", f"CMODELS_ELF_SHA256={self._elf_sha256}",
                            container_id,
                            "/bin/sh", "-c", _HASH_AND_EXEC,
                            "cmodels-cfi-tool", *tool_argv,
                        ),
                        deadline=float(deadline_monotonic),
                        stdout_cap=stdout_cap_bytes,
                        stderr_cap=self._contract.stderr_cap_bytes,
                    )
                with self._snapshot.borrow(
                    self._elf_bytes, self._elf_sha256
                ):
                    pass
                return result.stdout.decode("utf-8", "strict")
            except BaseException:
                self._state = "poisoned"
                raise

    def binds(
        self,
        snapshot: ImmutableObjectDecodeSnapshot,
        elf_sha256: str,
        contract: RunnerContract,
    ) -> bool:
        """Report exact immutable inputs without exposing container identity."""

        with self._lock:
            return (
                self._state == "ready"
                and self._snapshot is snapshot
                and self._elf_sha256 == elf_sha256
                and self._contract == contract
            )

    def _remove_and_require_absent(self, *, deadline: float) -> None:
        identity = self._container_id
        selector = (
            f"id={identity}"
            if type(identity) is str
            else f"name=^/{self._name}$"
        )
        target = identity if type(identity) is str else self._name
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ToolRunnerError(
                "immutable Docker session cleanup deadline expired"
            )
        try:
            self._executor(
                (*self._docker_prefix, "container", "rm", "--force", target),
                timeout_seconds=min(float(self._contract.timeout_seconds), remaining),
                stdout_cap_bytes=256,
                stderr_cap_bytes=self._contract.stderr_cap_bytes,
            )
        except BaseException:
            pass
        observed = self._run(
            (
                *self._docker_prefix,
                "ps", "-aq", "--no-trunc", "--filter", selector,
            ),
            deadline=deadline,
            stdout_cap=256,
            stderr_cap=self._contract.stderr_cap_bytes,
        )
        if observed.stdout.strip():
            raise ToolRunnerError(
                "immutable Docker session container remains after cleanup"
            )
        self._container_id = None

    def close(self, *, deadline_monotonic: float) -> None:
        """Remove exact owned container and prove its full ID absent."""

        with self._lock:
            if self._state == "closed":
                return
            try:
                self._remove_and_require_absent(
                    deadline=float(deadline_monotonic)
                )
            except BaseException:
                self._state = "poisoned"
                raise
            self._state = "closed"


@contextlib.contextmanager
def _borrow_decode_snapshot(
    elf_bytes: bytes,
    elf_sha256: str,
    snapshot: ImmutableObjectDecodeSnapshot | None,
) -> Iterator[tuple[str, int, SnapshotIdentity]]:
    if snapshot is not None:
        if type(snapshot) is not ImmutableObjectDecodeSnapshot:
            raise ToolRunnerError("decoder snapshot has the wrong exact type")
        with snapshot.borrow(elf_bytes, elf_sha256) as borrowed:
            yield borrowed
        return
    with ImmutableObjectDecodeSnapshot(elf_bytes, elf_sha256) as temporary:
        with temporary.borrow(elf_bytes, elf_sha256) as borrowed:
            yield borrowed


def _kill_group(proc: subprocess.Popen[bytes]) -> None:
    for _attempt in range(3):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
            return
        except InterruptedError:
            continue
        except OSError:
            break
    for _attempt in range(3):
        try:
            proc.kill()
            return
        except InterruptedError:
            continue
        except OSError:
            return


def _group_is_absent(process_group: int) -> bool:
    for _attempt in range(3):
        try:
            os.killpg(process_group, 0)
        except InterruptedError:
            continue
        except ProcessLookupError:
            return True
        except OSError:
            return False
        return False
    return False


def _wait_until_deadline(
    proc: subprocess.Popen[bytes], deadline_monotonic: float
) -> bool:
    """Wait through transient interruptions without extending the deadline."""
    last_error: InterruptedError | None = None
    for _attempt in range(3):
        remaining = deadline_monotonic - time.monotonic()
        if remaining <= 0:
            return False
        try:
            proc.wait(timeout=remaining)
            if type(proc.returncode) is not int:
                raise ToolRunnerError(
                    "process wait returned without an exact exit status"
                )
            return True
        except InterruptedError as exc:
            last_error = exc
        except subprocess.TimeoutExpired:
            return False
    assert last_error is not None
    raise last_error


def _poll_exit(proc: subprocess.Popen[bytes]) -> bool:
    """Poll through transient interruptions and attest an observed status."""
    try:
        _retry_interrupted(lambda: proc.wait(timeout=0))
    except subprocess.TimeoutExpired:
        return False
    if type(proc.returncode) is not int:
        raise ToolRunnerError(
            "process wait returned without an exact exit status"
        )
    return True


def _reap_after_kill(proc: subprocess.Popen[bytes]) -> bool:
    """Bounded kill/reap; prove child exit and process-group absence."""
    reaped = False
    for _kill_attempt in range(2):
        _kill_group(proc)
        for _wait_attempt in range(3):
            try:
                proc.wait(timeout=2.0)
                reaped = type(proc.returncode) is int
                break
            except InterruptedError:
                continue
            except subprocess.TimeoutExpired:
                break
        if reaped:
            break
    if not reaped:
        return False
    group_deadline = time.monotonic() + 2.0
    while time.monotonic() < group_deadline:
        if _group_is_absent(proc.pid):
            return True
        _kill_group(proc)
        time.sleep(0.01)
    return False


def _cleanup_capped_resources(
    selector: selectors.BaseSelector | None,
    proc: subprocess.Popen[bytes],
    primary_error: BaseException | None = None,
) -> None:
    cleanup_error: BaseException | None = None
    resources = (
        ("selector", None if selector is None else selector.close),
        (
            "stdout stream",
            None if proc.stdout is None else proc.stdout.close,
        ),
        (
            "stderr stream",
            None if proc.stderr is None else proc.stderr.close,
        ),
    )
    for label, cleanup in resources:
        if cleanup is None:
            continue
        try:
            cleanup()
        except BaseException as exc:
            if primary_error is not None:
                _add_rollback_note(primary_error, exc, label)
            elif cleanup_error is None:
                cleanup_error = exc
    if cleanup_error is not None:
        raise cleanup_error


def _run_capped(
    argv: tuple[str, ...],
    *,
    timeout_seconds: float,
    stdout_cap_bytes: int,
    stderr_cap_bytes: int,
) -> CommandResult:
    """Run argv without a shell; cap both pipes and reap its process group."""
    if (
        type(argv) is not tuple
        or not argv
        or any(
            type(value) is not str
            or not value
            or "\0" in value
            or "\n" in value
            or "\r" in value
            for value in argv
        )
    ):
        raise TypeError("capped argv must be one exact tuple of safe strings")
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not _is_finite_number(timeout_seconds)
        or not 0 < float(timeout_seconds) <= _MAX_TIMEOUT_SECONDS
    ):
        raise ValueError("timeout_seconds must be finite and in (0, 60]")
    for value, maximum, label in (
        (stdout_cap_bytes, _MAX_TOOL_STDOUT, "stdout_cap_bytes"),
        (stderr_cap_bytes, _MAX_TOOL_STDERR, "stderr_cap_bytes"),
    ):
        if type(value) is not int or not 1 <= value <= maximum:
            raise ValueError(f"{label} must be in [1, {maximum}]")

    proc = subprocess.Popen(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        close_fds=True,
        start_new_session=True,
    )
    selector: selectors.BaseSelector | None = None
    buffers = {"stdout": bytearray(), "stderr": bytearray()}
    caps = {"stdout": stdout_cap_bytes, "stderr": stderr_cap_bytes}
    deadline = time.monotonic() + timeout_seconds
    timed_out = False
    oversized = False
    transport_error = False
    try:
        selector = selectors.DefaultSelector()
        for stream, name in ((proc.stdout, "stdout"), (proc.stderr, "stderr")):
            if stream is None:
                transport_error = True
                break
            selector.register(stream, selectors.EVENT_READ, name)
        while selector.get_map() and not oversized and not transport_error:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            events = selector.select(remaining)
            if not events:
                timed_out = True
                break
            for key, _ in events:
                try:
                    chunk = os.read(key.fileobj.fileno(), 65_536)
                except InterruptedError:
                    continue
                except OSError:
                    transport_error = True
                    break
                if not chunk:
                    selector.unregister(key.fileobj)
                    continue
                name = key.data
                remaining_bytes = caps[name] + 1 - len(buffers[name])
                buffers[name].extend(chunk[:remaining_bytes])
                if len(buffers[name]) > caps[name] or len(chunk) > remaining_bytes:
                    oversized = True
                    break
        if not timed_out and not oversized and not transport_error:
            if not _wait_until_deadline(proc, deadline):
                timed_out = True
        if timed_out or oversized or transport_error:
            if not _reap_after_kill(proc):
                transport_error = True
        if not _wait_until_deadline(proc, time.monotonic() + 2.0):
            if not _reap_after_kill(proc):
                transport_error = True
        if proc.returncode is not None and not _group_is_absent(proc.pid):
            transport_error = True
            if not _reap_after_kill(proc):
                transport_error = True
    except BaseException as exc:
        try:
            if not _reap_after_kill(proc):
                raise ToolRunnerError(
                    "process group cleanup could not be proven"
                )
        except BaseException as cleanup_error:
            _add_rollback_note(exc, cleanup_error, "process reap")
        _cleanup_capped_resources(selector, proc, exc)
        raise
    else:
        _cleanup_capped_resources(selector, proc)
    return CommandResult(
        proc.returncode,
        bytes(memoryview(buffers["stdout"])[:stdout_cap_bytes]),
        bytes(memoryview(buffers["stderr"])[:stderr_cap_bytes]),
        timed_out,
        oversized,
        transport_error,
    )


@dataclass(frozen=True, slots=True)
class _SpoolBinding:
    caller_fd: int
    held_fd: int
    device: int
    inode: int
    mode: int
    uid: int
    gid: int
    link_count: int
    caller_offset: int


def _close_fds(*fds: int) -> None:
    """Close every descriptor, then report the first cleanup fault."""
    cleanup_error: BaseException | None = None
    for fd in fds:
        try:
            os.close(fd)
        except BaseException as exc:
            if cleanup_error is None:
                cleanup_error = exc
    if cleanup_error is not None:
        raise cleanup_error


def _close_spool_held_fds(*bindings: _SpoolBinding) -> None:
    _close_fds(*(binding.held_fd for binding in bindings))


def _add_rollback_note(
    primary_error: BaseException,
    cleanup_error: BaseException,
    resource: str,
) -> None:
    try:
        primary_error.add_note(f"{resource} rollback also failed: {cleanup_error!r}")
    except BaseException:
        pass


def _close_fds_after_failure(primary_error: BaseException, *fds: int) -> None:
    """Attempt rollback closes without replacing the triggering failure."""
    for fd in fds:
        try:
            os.close(fd)
        except BaseException as cleanup_error:
            _add_rollback_note(primary_error, cleanup_error, "descriptor")


def _spool_stat_tuple(info: os.stat_result) -> tuple[int, ...]:
    return (
        int(info.st_dev),
        int(info.st_ino),
        int(info.st_mode),
        int(info.st_uid),
        int(info.st_gid),
        int(info.st_nlink),
    )


def _prepare_private_spool(fd: int, label: str) -> _SpoolBinding:
    if type(fd) is not int or fd < 3:
        raise TypeError(f"{label} spool descriptor must be an exact int >= 3")
    try:
        info, flags, offset = _retry_interrupted(
            lambda: (
                os.fstat(fd),
                fcntl.fcntl(fd, fcntl.F_GETFL),
                os.lseek(fd, 0, os.SEEK_CUR),
            )
        )
    except OSError as exc:
        raise ToolRunnerError(f"{label} spool descriptor is unavailable") from exc
    if (
        not stat.S_ISREG(info.st_mode)
        or stat.S_IMODE(info.st_mode) != 0o600
        or info.st_uid != os.geteuid()
        or info.st_gid != os.getegid()
        or info.st_nlink != 0
        or info.st_size != 0
        or flags & os.O_ACCMODE == os.O_RDONLY
        or flags & getattr(os, "O_APPEND", 0)
    ):
        raise ToolRunnerError(
            f"{label} spool must be one empty unlinked writable mode-0600 regular descriptor"
        )
    held_fd = -1
    try:
        held_fd = _retry_interrupted(lambda: os.dup(fd))
        _retry_interrupted(lambda: os.set_inheritable(held_fd, False))
        held_info, held_flags = _retry_interrupted(
            lambda: (
                os.fstat(held_fd),
                fcntl.fcntl(held_fd, fcntl.F_GETFL),
            )
        )
        if (
            _spool_stat_tuple(held_info) != _spool_stat_tuple(info)
            or held_flags & os.O_ACCMODE == os.O_RDONLY
            or held_flags & getattr(os, "O_APPEND", 0)
        ):
            raise ToolRunnerError(f"{label} spool duplicate changed identity")
    except BaseException as exc:
        if held_fd >= 0:
            _close_fds_after_failure(exc, held_fd)
        raise
    return _SpoolBinding(
        fd,
        held_fd,
        int(info.st_dev),
        int(info.st_ino),
        int(info.st_mode),
        int(info.st_uid),
        int(info.st_gid),
        int(info.st_nlink),
        int(offset),
    )


def _binding_identity(binding: _SpoolBinding) -> tuple[int, ...]:
    return (
        binding.device,
        binding.inode,
        binding.mode,
        binding.uid,
        binding.gid,
        binding.link_count,
    )


def _pwrite_hashed(
    fd: int,
    raw: bytes,
    offset: int,
    digest: "hashlib._Hash",
    deadline_monotonic: float,
) -> tuple[int, bool]:
    raw_view = memoryview(raw)
    written_total = 0
    while written_total < len(raw):
        if time.monotonic() >= deadline_monotonic:
            return written_total, False
        try:
            written = os.pwrite(
                fd,
                raw_view[written_total:],
                offset + written_total,
            )
        except InterruptedError:
            continue
        except OSError:
            return written_total, False
        if written <= 0 or written > len(raw) - written_total:
            return written_total, False
        digest.update(raw_view[written_total:written_total + written])
        written_total += written
    return written_total, True


def _spool_reap(proc: subprocess.Popen[bytes]) -> bool:
    return _reap_after_kill(proc)


def _spool_binding_is_current(
    binding: _SpoolBinding,
    byte_count: int,
) -> bool:
    for _attempt in range(3):
        try:
            held_info = os.fstat(binding.held_fd)
            caller_info = os.fstat(binding.caller_fd)
            return (
                _spool_stat_tuple(held_info) == _binding_identity(binding)
                and _spool_stat_tuple(caller_info) == _binding_identity(binding)
                and held_info.st_size == byte_count
                and caller_info.st_size == byte_count
                and os.lseek(binding.caller_fd, 0, os.SEEK_CUR)
                == binding.caller_offset
            )
        except InterruptedError:
            continue
        except OSError:
            return False
    return False


def _attest_spool(
    binding: _SpoolBinding,
    byte_count: int,
    expected_digest: str,
    deadline_monotonic: float,
    cancel_event: threading.Event | None,
) -> bool:
    """Fsync and replay one held spool while rechecking the caller binding."""
    try:
        if (
            time.monotonic() >= deadline_monotonic
            or cancel_event is not None
            and cancel_event.is_set()
        ):
            return False
        while True:
            if (
                time.monotonic() >= deadline_monotonic
                or cancel_event is not None
                and cancel_event.is_set()
            ):
                return False
            try:
                os.fsync(binding.held_fd)
                break
            except InterruptedError:
                continue
        if (
            time.monotonic() >= deadline_monotonic
            or cancel_event is not None
            and cancel_event.is_set()
        ):
            return False
        if not _spool_binding_is_current(binding, byte_count):
            return False
        digest = hashlib.sha256()
        offset = 0
        while offset < byte_count:
            if (
                time.monotonic() >= deadline_monotonic
                or cancel_event is not None
                and cancel_event.is_set()
            ):
                return False
            try:
                chunk = os.pread(
                    binding.held_fd,
                    min(1024 * 1024, byte_count - offset),
                    offset,
                )
            except InterruptedError:
                continue
            if not chunk:
                return False
            digest.update(chunk)
            offset += len(chunk)
        if (
            time.monotonic() >= deadline_monotonic
            or cancel_event is not None
            and cancel_event.is_set()
        ):
            return False
        while True:
            if (
                time.monotonic() >= deadline_monotonic
                or cancel_event is not None
                and cancel_event.is_set()
            ):
                return False
            try:
                growth = os.pread(binding.held_fd, 1, byte_count)
                break
            except InterruptedError:
                continue
        if growth:
            return False
        return (
            digest.hexdigest() == expected_digest
            and time.monotonic() < deadline_monotonic
            and (cancel_event is None or not cancel_event.is_set())
        )
    except OSError:
        return False


def _run_spooled_capped(
    argv: tuple[str, ...],
    *,
    stdout_fd: int,
    stderr_fd: int,
    deadline_monotonic: float,
    stdout_cap_bytes: int,
    stderr_cap_bytes: int,
    cancel_event: threading.Event | None = None,
) -> SpooledCommandResult:
    """Drain argv into pinned files borrowed without concurrent caller mutation."""
    if (
        type(argv) is not tuple
        or not argv
        or any(
            type(value) is not str
            or not value
            or "\0" in value
            or "\n" in value
            or "\r" in value
            for value in argv
        )
    ):
        raise TypeError("spooled argv must be one exact tuple of safe strings")
    if (
        isinstance(deadline_monotonic, bool)
        or not isinstance(deadline_monotonic, (int, float))
        or not _is_finite_number(deadline_monotonic)
    ):
        raise ValueError("spooled command deadline must be finite")
    for value, maximum, label in (
        (stdout_cap_bytes, _MAX_SPOOLED_STDOUT, "stdout cap"),
        (stderr_cap_bytes, _MAX_SPOOLED_STDERR, "stderr cap"),
    ):
        if type(value) is not int or not 1 <= value <= maximum:
            raise ValueError(f"spooled command {label} is outside hard capacity")
    if cancel_event is not None and type(cancel_event) is not threading.Event:
        raise TypeError("spooled cancel_event must be an exact threading.Event")

    now = time.monotonic()
    if deadline_monotonic <= now:
        raise ToolRunnerError("spooled command deadline has expired")
    if deadline_monotonic > now + _MAX_SPOOLED_TIMEOUT_SECONDS:
        raise ValueError(
            "spooled command deadline must be within 300 seconds"
        )
    deadline = float(deadline_monotonic)
    stdout_binding = _prepare_private_spool(stdout_fd, "stdout")
    try:
        stderr_binding = _prepare_private_spool(stderr_fd, "stderr")
    except BaseException as exc:
        _close_fds_after_failure(exc, stdout_binding.held_fd)
        raise
    bindings = {"stdout": stdout_binding, "stderr": stderr_binding}
    if (stdout_binding.device, stdout_binding.inode) == (
        stderr_binding.device,
        stderr_binding.inode,
    ):
        error = ToolRunnerError("spooled stdout and stderr descriptors must differ")
        _close_fds_after_failure(
            error, stdout_binding.held_fd, stderr_binding.held_fd
        )
        raise error
    proc: subprocess.Popen[bytes] | None = None
    selector: selectors.BaseSelector | None = None
    digests = {"stdout": hashlib.sha256(), "stderr": hashlib.sha256()}
    counts = {"stdout": 0, "stderr": 0}
    caps = {"stdout": stdout_cap_bytes, "stderr": stderr_cap_bytes}
    complete = {"stdout": False, "stderr": False}
    timed_out = False
    cancelled = cancel_event is not None and cancel_event.is_set()
    oversized = False
    transport_error = False
    write_error = False
    cleanup_error: BaseException | None = None
    try:
        if not cancelled:
            proc = subprocess.Popen(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                close_fds=True,
                start_new_session=True,
            )
        if proc is None:
            returncode = None
        else:
            returncode = proc.returncode
        selector = selectors.DefaultSelector()
        if proc is not None:
            for stream, name in ((proc.stdout, "stdout"), (proc.stderr, "stderr")):
                if stream is None:
                    transport_error = True
                    break
                selector.register(stream, selectors.EVENT_READ, name)
        while (
            selector.get_map()
            and not oversized
            and not transport_error
            and not write_error
        ):
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            events = selector.select(min(remaining, 0.05))
            if not events:
                continue
            for key, _mask in events:
                try:
                    chunk = os.read(key.fileobj.fileno(), 65_536)
                except InterruptedError:
                    continue
                except OSError:
                    transport_error = True
                    break
                if not chunk:
                    selector.unregister(key.fileobj)
                    complete[key.data] = True
                    continue
                name = key.data
                # Retain one sentinel byte so exact-cap EOF and cap+1 differ.
                available = caps[name] + 1 - counts[name]
                retained = chunk[:max(0, available)]
                written, write_complete = _pwrite_hashed(
                    bindings[name].held_fd,
                    retained,
                    counts[name],
                    digests[name],
                    deadline,
                )
                counts[name] += written
                if not write_complete:
                    write_error = True
                    break
                if counts[name] > caps[name] or len(chunk) > available:
                    oversized = True
                    break
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break
        faulted = (
            timed_out
            or cancelled
            or oversized
            or transport_error
            or write_error
        )
        if proc is not None and faulted:
            if not _spool_reap(proc):
                transport_error = True
        elif proc is not None:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                if not _spool_reap(proc):
                    transport_error = True
            elif time.monotonic() >= deadline:
                timed_out = True
                if not _spool_reap(proc):
                    transport_error = True
            else:
                if not _wait_until_deadline(proc, deadline):
                    timed_out = True
                    if not _spool_reap(proc):
                        transport_error = True
        if proc is not None and proc.returncode is None:
            if not _poll_exit(proc):
                if not _spool_reap(proc):
                    transport_error = True
        if (
            proc is not None
            and proc.returncode is not None
            and not _group_is_absent(proc.pid)
        ):
            transport_error = True
            if not _spool_reap(proc):
                transport_error = True
        returncode = None if proc is None else proc.returncode
    except BaseException as exc:
        if proc is not None:
            try:
                if not _spool_reap(proc):
                    raise ToolRunnerError(
                        "process group cleanup could not be proven"
                    )
            except BaseException as cleanup_error:
                _add_rollback_note(exc, cleanup_error, "process reap")
        _close_fds_after_failure(
            exc, stdout_binding.held_fd, stderr_binding.held_fd
        )
        raise
    finally:
        if selector is not None:
            try:
                selector.close()
            except BaseException as exc:
                cleanup_error = exc
                transport_error = True
        if proc is not None:
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except BaseException as exc:
                        if cleanup_error is None:
                            cleanup_error = exc
                        transport_error = True

    try:
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
        for name, binding in bindings.items():
            if not _attest_spool(
                binding,
                counts[name],
                digests[name].hexdigest(),
                deadline,
                cancel_event,
            ):
                write_error = True
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
            if time.monotonic() >= deadline:
                timed_out = True
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
        if time.monotonic() >= deadline:
            timed_out = True
        if any(
            not _spool_binding_is_current(binding, counts[name])
            for name, binding in bindings.items()
        ):
            write_error = True
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
        if time.monotonic() >= deadline:
            timed_out = True
    except BaseException as exc:
        _close_fds_after_failure(
            exc, stdout_binding.held_fd, stderr_binding.held_fd
        )
        raise
    if cleanup_error is not None:
        _close_fds_after_failure(
            cleanup_error, stdout_binding.held_fd, stderr_binding.held_fd
        )
        raise cleanup_error
    _close_spool_held_fds(stdout_binding, stderr_binding)
    result = SpooledCommandResult(
        returncode=returncode,
        stdout_sha256=digests["stdout"].hexdigest(),
        stderr_sha256=digests["stderr"].hexdigest(),
        stdout_byte_count=counts["stdout"],
        stderr_byte_count=counts["stderr"],
        stdout_device=stdout_binding.device,
        stdout_inode=stdout_binding.inode,
        stderr_device=stderr_binding.device,
        stderr_inode=stderr_binding.inode,
        timed_out=timed_out,
        cancelled=cancelled,
        oversized=oversized,
        transport_error=transport_error,
        write_error=write_error,
        stdout_complete=complete["stdout"],
        stderr_complete=complete["stderr"],
    )
    return result


def _bind_production_spooled_registrar(
    executor: Callable[..., SpooledCommandResult],
    registrar: Callable[[SpooledCommandResult, tuple[str, ...]], None],
) -> Callable[..., SpooledCommandResult]:
    @wraps(executor)
    def registered(
        argv: tuple[str, ...],
        **kwargs: object,
    ) -> SpooledCommandResult:
        result = executor(argv, **kwargs)
        registrar(result, argv)
        return result

    return registered


_run_spooled_capped = _bind_production_spooled_registrar(
    _run_spooled_capped,
    _register_production_spooled_result,
)
del _bind_production_spooled_registrar
del _register_production_spooled_result


def _cleanup_container(
    docker_prefix: _DockerPrefix,
    name: str,
    timeout: float,
) -> None:
    try:
        _run_capped(
            (*docker_prefix, "rm", "-f", name),
            timeout_seconds=min(5.0, max(1.0, timeout)),
            stdout_cap_bytes=1024,
            stderr_cap_bytes=1024,
        )
    except Exception:
        pass


@dataclass(frozen=True, slots=True, weakref_slot=True)
class _ContainerAbsenceReceipt:
    docker_prefix: _DockerPrefix
    name: str


_ABSENCE_RECEIPT_LOCK = threading.Lock()
_ABSENCE_RECEIPTS: dict[
    int,
    tuple[weakref.ReferenceType[_ContainerAbsenceReceipt], _DockerPrefix, str],
] = {}


def _register_absence_receipt(
    receipt: _ContainerAbsenceReceipt,
) -> _ContainerAbsenceReceipt:
    key = id(receipt)

    def remove(reference: weakref.ReferenceType[_ContainerAbsenceReceipt]) -> None:
        with _ABSENCE_RECEIPT_LOCK:
            current = _ABSENCE_RECEIPTS.get(key)
            if current is not None and current[0] is reference:
                _ABSENCE_RECEIPTS.pop(key, None)

    reference = weakref.ref(receipt, remove)
    with _ABSENCE_RECEIPT_LOCK:
        _ABSENCE_RECEIPTS[key] = (
            reference,
            receipt.docker_prefix,
            receipt.name,
        )
    return receipt


def _is_verified_absence_receipt(
    receipt: object,
    docker_prefix: _DockerPrefix,
    name: str,
) -> bool:
    if type(receipt) is not _ContainerAbsenceReceipt:
        return False
    with _ABSENCE_RECEIPT_LOCK:
        current = _ABSENCE_RECEIPTS.get(id(receipt))
        return (
            current is not None
            and current[0]() is receipt
            and current[1] == docker_prefix
            and current[2] == name
            and receipt.docker_prefix == docker_prefix
            and receipt.name == name
        )


def _cleanup_container_verified(
    docker_prefix: _DockerPrefix,
    name: str,
    timeout: float,
) -> _ContainerAbsenceReceipt | None:
    """Remove one named container and prove no exact-name row remains."""
    if (
        type(docker_prefix) is not tuple
        or type(name) is not str
        or re.fullmatch(r"cmodels_cfi_[a-z0-9_]{1,64}", name) is None
        or isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not _is_finite_number(timeout)
        or timeout <= 0
    ):
        return None
    bounded = min(5.0, max(0.1, float(timeout)))
    with contextlib.suppress(Exception):
        _run_capped(
            (*docker_prefix, "rm", "-f", name),
            timeout_seconds=bounded,
            stdout_cap_bytes=4_096,
            stderr_cap_bytes=4_096,
        )
    try:
        result = _run_capped(
            (
                *docker_prefix,
                "ps",
                "-aq",
                "--no-trunc",
                "--filter",
                f"name=^/{name}$",
            ),
            timeout_seconds=bounded,
            stdout_cap_bytes=4_096,
            stderr_cap_bytes=4_096,
        )
    except Exception:
        return None
    proven = (
        type(result) is CommandResult
        and result.succeeded
        and result.stdout.strip() == b""
        and result.stderr == b""
    )
    if not proven:
        return None
    return _ContainerAbsenceReceipt(docker_prefix, name)


def _bind_absence_registrar(
    cleanup: Callable[..., _ContainerAbsenceReceipt | None],
    registrar: Callable[[_ContainerAbsenceReceipt], _ContainerAbsenceReceipt],
) -> Callable[..., _ContainerAbsenceReceipt | None]:
    @wraps(cleanup)
    def registered(
        docker_prefix: _DockerPrefix,
        name: str,
        timeout: float,
    ) -> _ContainerAbsenceReceipt | None:
        receipt = cleanup(docker_prefix, name, timeout)
        return None if receipt is None else registrar(receipt)

    return registered


_cleanup_container_verified = _bind_absence_registrar(
    _cleanup_container_verified,
    _register_absence_receipt,
)
del _bind_absence_registrar
del _register_absence_receipt


def _freeze_docker_prefix(
    docker_prefix: Iterable[str] | None,
    docker_client: str | None,
) -> _DockerPrefix:
    """Bind tool runs to one absolute client and optional canonical socket."""
    if docker_prefix is not None and docker_client is not None:
        raise ToolRunnerError(
            "docker_prefix and _docker_client are mutually exclusive"
        )
    if docker_prefix is None:
        client = docker_client or shutil.which("docker")
        raw: tuple[object, ...] = (client,)
    else:
        if isinstance(docker_prefix, (str, bytes)):
            raise ToolRunnerError("docker_prefix must be an argv iterable")
        try:
            raw = tuple(islice(iter(docker_prefix), 4))
        except TypeError as exc:
            raise ToolRunnerError(
                "docker_prefix must be an argv iterable"
            ) from exc
    if len(raw) not in (1, 3):
        raise ToolRunnerError("docker_prefix has an unsupported shape")
    if any(
        not isinstance(value, str)
        or not value
        or "\n" in value
        or "\r" in value
        or "\0" in value
        for value in raw
    ):
        raise ToolRunnerError("docker_prefix contains an invalid argument")
    frozen = tuple(raw)
    client = frozen[0]
    if not os.path.isabs(client):
        raise ToolRunnerError("absolute Docker client is unavailable")
    if len(frozen) == 3:
        if frozen[1] != "--host" or not frozen[2].startswith("unix://"):
            raise ToolRunnerError(
                "docker_prefix must bind one canonical Unix socket"
            )
        socket_path = frozen[2].removeprefix("unix://")
        if (
            not os.path.isabs(socket_path)
            or os.path.realpath(socket_path) != socket_path
            or frozen[2] != f"unix://{socket_path}"
        ):
            raise ToolRunnerError(
                "docker_prefix must bind one canonical Unix socket"
            )
    return frozen


def _freeze_symbols(values: Iterable[str], label: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise ToolRunnerError(f"{label} must be an iterable of names")
    try:
        result = tuple(islice(iter(values), _MAX_SYMBOLS + 1))
    except TypeError as exc:
        raise ToolRunnerError(f"{label} must be an iterable of names") from exc
    if len(result) > _MAX_SYMBOLS:
        raise ToolRunnerError(f"{label} exceeds hard capacity")
    if any(
        not isinstance(value, str)
        or not value
        or "\n" in value
        or "\r" in value
        for value in result
    ):
        raise ToolRunnerError(f"{label} must contain one-line names")
    if len(set(result)) != len(result):
        raise ToolRunnerError(f"{label} must not contain duplicates")
    return result


def _validate_result(
    result: CommandResult,
    *,
    stdout_cap: int,
    stderr_cap: int,
) -> str:
    if type(result) is not CommandResult:
        raise ToolRunnerError("tool executor returned an invalid result")
    if result.transport_error:
        raise ToolRunnerError("GNU tool output transport failed")
    if (
        not isinstance(result.stdout, bytes)
        or not isinstance(result.stderr, bytes)
        or len(result.stdout) > stdout_cap
        or len(result.stderr) > stderr_cap
        or result.oversized
    ):
        raise ToolRunnerError("GNU tool output exceeded its hard capacity")
    if result.timed_out or result.returncode is None:
        raise ToolRunnerError("GNU tool invocation timed out or was not reaped")
    if type(result.returncode) is not int or result.returncode != 0:
        raise ToolRunnerError("GNU tool invocation failed")
    if result.stderr:
        raise ToolRunnerError("GNU tool emitted unexpected stderr")
    try:
        return result.stdout.decode("utf-8", "strict")
    except UnicodeDecodeError as exc:
        raise ToolRunnerError("GNU tool output is not UTF-8") from exc


def _docker_command(
    docker_prefix: _DockerPrefix,
    name: str,
    snapshot_path: str,
    image_sha256: str,
    elf_sha256: str,
    tool_argv: tuple[str, ...],
) -> tuple[str, ...]:
    return (
        *docker_prefix,
        "run",
        "--name",
        name,
        "--rm",
        "--pull=never",
        "--network=none",
        "--read-only",
        "--tmpfs",
        "/tmp:exec,size=64m",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "-u",
        "65534:65534",
        "--memory=128m",
        "--pids-limit=64",
        "--cpus=1",
        "-e",
        "LC_ALL=C",
        "-e",
        f"CMODELS_ELF_SHA256={elf_sha256}",
        "-v",
        f"{snapshot_path}:{_CONTAINER_ELF}:ro",
        "--entrypoint=/bin/sh",
        image_sha256,
        "-c",
        _HASH_AND_EXEC,
        "cmodels-cfi-tool",
        *tool_argv,
    )


def _invoke(
    docker_prefix: _DockerPrefix,
    snapshot_path: str,
    elf_sha256: str,
    contract: RunnerContract,
    tool_argv: tuple[str, ...],
    check: Callable[[], None],
    executor: _Executor,
    cleanup: _Cleanup,
    *,
    stdout_cap: int,
    deadline: float,
    tool_session: ImmutableDockerToolSession | None = None,
) -> str:
    if tool_session is not None:
        if type(tool_session) is not ImmutableDockerToolSession:
            raise ToolRunnerError("immutable Docker tool session has wrong type")
        check()
        text = tool_session.execute(
            tool_argv,
            deadline_monotonic=deadline,
            stdout_cap_bytes=stdout_cap,
        )
        check()
        if time.monotonic() > deadline:
            raise ToolRunnerError(
                "GNU tool capture exceeded its shared deadline"
            )
        return text
    name = f"cmodels_cfi_tools_{secrets.token_hex(12)}"
    command = _docker_command(
        docker_prefix,
        name,
        snapshot_path,
        contract.image_sha256,
        elf_sha256,
        tool_argv,
    )
    check()
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ToolRunnerError("GNU tool capture exceeded its shared deadline")
    try:
        try:
            result = executor(
                command,
                timeout_seconds=remaining,
                stdout_cap_bytes=stdout_cap,
                stderr_cap_bytes=contract.stderr_cap_bytes,
            )
            text = _validate_result(
                result,
                stdout_cap=stdout_cap,
                stderr_cap=contract.stderr_cap_bytes,
            )
        except BaseException as exc:
            try:
                cleanup(
                    docker_prefix,
                    name,
                    min(float(contract.timeout_seconds), remaining),
                )
            except BaseException:
                pass
            if isinstance(exc, ToolRunnerError):
                raise
            if isinstance(exc, (KeyboardInterrupt, SystemExit, GeneratorExit)):
                raise
            raise ToolRunnerError("GNU tool invocation failed closed") from exc
    finally:
        check()
    if time.monotonic() > deadline:
        raise ToolRunnerError("GNU tool capture exceeded its shared deadline")
    return text


def _parse_version_batch(text: str, expected: ToolVersions) -> None:
    markers = (
        ("__CMODELS_READELF__", expected.readelf, "readelf"),
        ("__CMODELS_OBJDUMP__", expected.objdump, "objdump"),
        ("__CMODELS_NM__", expected.nm, "nm"),
    )
    lines = text.splitlines()
    positions: list[int] = []
    for marker, _expected, _label in markers:
        matches = [index for index, line in enumerate(lines) if line == marker]
        if len(matches) != 1:
            raise ToolRunnerError("GNU tool version batch framing is invalid")
        positions.append(matches[0])
    end_matches = [
        index for index, line in enumerate(lines)
        if line == "__CMODELS_VERSIONS_END__"
    ]
    if (
        len(end_matches) != 1
        or positions != sorted(positions)
        or positions[-1] >= end_matches[0]
    ):
        raise ToolRunnerError("GNU tool version batch framing is invalid")
    boundaries = (*positions[1:], end_matches[0])
    for position, boundary, (_marker, wanted, label) in zip(
        positions, boundaries, markers
    ):
        first = next(
            (line for line in lines[position + 1:boundary] if line), ""
        )
        if first != wanted:
            raise ToolRunnerError(f"{label} version does not match contract")


def _validate_tool_versions(
    docker_prefix: _DockerPrefix,
    snapshot_path: str,
    elf_sha256: str,
    contract: RunnerContract,
    check: Callable[[], None],
    executor: _Executor,
    cleanup: _Cleanup,
    deadline: float,
    tool_session: ImmutableDockerToolSession | None = None,
) -> None:
    text = _invoke(
        docker_prefix,
        snapshot_path,
        elf_sha256,
        contract,
        (
            "/bin/sh",
            "-c",
            _VERSION_SCRIPT,
            "cmodels-tool-versions",
            "/usr/bin/readelf",
            "/usr/bin/objdump",
            "/usr/bin/nm",
        ),
        check,
        executor,
        cleanup,
        stdout_cap=min(65_536, contract.stdout_cap_bytes),
        deadline=deadline,
        tool_session=tool_session,
    )
    _parse_version_batch(text, contract.tool_versions)


def _ensure_tool_versions(
    docker_prefix: _DockerPrefix,
    snapshot_path: str,
    elf_sha256: str,
    contract: RunnerContract,
    check: Callable[[], None],
    executor: _Executor,
    cleanup: _Cleanup,
    deadline: float,
    tool_session: ImmutableDockerToolSession | None = None,
) -> None:
    """Validate once per immutable image in production; always for test adapters."""
    if executor is not _run_capped:
        _validate_tool_versions(
            docker_prefix,
            snapshot_path,
            elf_sha256,
            contract,
            check,
            executor,
            cleanup,
            deadline,
            tool_session,
        )
        return
    cache_prefix = (
        os.path.realpath(docker_prefix[0]),
        *docker_prefix[1:],
    )
    key = (cache_prefix, contract.image_sha256)
    remaining = deadline - time.monotonic()
    if remaining <= 0 or not _VERSION_CACHE_LOCK.acquire(timeout=remaining):
        raise ToolRunnerError("GNU tool version cache exceeded shared deadline")
    try:
        if time.monotonic() > deadline:
            raise ToolRunnerError("GNU tool version cache exceeded shared deadline")
        cached = _VERIFIED_VERSION_CONTRACTS.get(key)
        if cached is not None:
            if cached != contract.tool_versions:
                raise ToolRunnerError("cached GNU tool versions conflict with contract")
            return
        _validate_tool_versions(
            docker_prefix,
            snapshot_path,
            elf_sha256,
            contract,
            check,
            executor,
            cleanup,
            deadline,
            tool_session,
        )
        _VERIFIED_VERSION_CONTRACTS[key] = contract.tool_versions
        while len(_VERIFIED_VERSION_CONTRACTS) > _MAX_VERSION_CACHE_ENTRIES:
            oldest = next(iter(_VERIFIED_VERSION_CONTRACTS))
            del _VERIFIED_VERSION_CONTRACTS[oldest]
    finally:
        _VERSION_CACHE_LOCK.release()


def _ranged_objdump_argv(
    spans: tuple[tuple[int, int], ...],
) -> tuple[str, ...]:
    if not spans or len(spans) > _MAX_SELECTED_SPANS:
        raise ToolRunnerError("selected function span count exceeds hard capacity")
    if (
        any(
            not isinstance(span, tuple)
            or len(span) != 2
            or type(span[0]) is not int
            or type(span[1]) is not int
            or not 0 < span[0] < span[1] <= 2**64
            for span in spans
        )
        or spans != tuple(sorted(set(spans)))
        or any(right[0] < left[1] for left, right in zip(spans, spans[1:]))
    ):
        raise ToolRunnerError("selected function spans are malformed or overlapping")
    range_args = tuple(
        value
        for start, stop in spans
        for value in (f"0x{start:x}", f"0x{stop:x}")
    )
    return (
        "/bin/sh",
        "-c",
        _RANGED_OBJDUMP_SCRIPT,
        "cmodels-ranged-objdump",
        "/usr/bin/objdump",
        *range_args,
    )


def _bind_call_edge(
    manifest: DisassemblyManifest,
    caller_name: str,
    callee_name: str,
    edge_label: str,
    *,
    callee_is_root: bool,
) -> BoundDirectCall:
    def exact_strong(name: str):
        matches = [entry for entry in manifest.function_entries if name in entry.names]
        if len(matches) != 1:
            raise ToolRunnerError(f"symbol {name!r} lacks unique function identity")
        entry = matches[0]
        if entry.name != name or entry.aliases or entry.symbol_type not in {"T", "t"}:
            raise ToolRunnerError(f"symbol {name!r} is weak or aliased")
        return entry

    wrapper = exact_strong(caller_name)
    target = exact_strong(callee_name)
    target_has_exact_scope = (
        target.selected_root and not target.direct_scope
        if callee_is_root
        else target.direct_scope and not target.selected_root
    )
    if not wrapper.selected_root or not target_has_exact_scope:
        raise ToolRunnerError(f"{edge_label} symbols lack exact manifest scope")
    calls = [
        instruction
        for instruction in manifest.instructions
        if wrapper.address <= instruction.address < wrapper.end_rip
        and instruction.terminator == "call_direct"
        and instruction.target_scope == "candidate"
        and instruction.direct_target_rip == target.address
    ]
    if len(calls) != 1:
        raise ToolRunnerError(f"{edge_label} direct call is not unique")
    call = calls[0]
    if len(call.raw_bytes) != 5 or call.raw_bytes[0] != 0xE8:
        raise ToolRunnerError(f"{edge_label} edge is not raw E8 rel32")
    if call.fallthrough_rip != call.end_rip or not (
        wrapper.address <= call.fallthrough_rip < wrapper.end_rip
    ):
        raise ToolRunnerError(f"{edge_label} E8 fallthrough is outside caller")
    displacement = int.from_bytes(call.raw_bytes[1:], "little", signed=True)
    if call.address + 5 + displacement != target.address:
        raise ToolRunnerError(f"{edge_label} raw E8 displacement does not bind callee")
    return BoundDirectCall(
        wrapper.address,
        target.address,
        call.address,
        call.address + 5,
        call.byte_digest,
    )


def _bind_direct_calls(
    manifest: DisassemblyManifest,
    requirement: DirectCallRequirement,
) -> tuple[BoundDirectCall, BoundDirectCall]:
    """Bind both trusted E8 edges from the same canonical manifest."""
    caller_call = _bind_call_edge(
        manifest,
        requirement.caller_symbol,
        requirement.wrapper_symbol,
        "caller-to-wrapper",
        callee_is_root=True,
    )
    direct_call = _bind_call_edge(
        manifest,
        requirement.wrapper_symbol,
        requirement.target_symbol,
        "wrapper-to-target",
        callee_is_root=False,
    )
    return caller_call, direct_call


def _bind_direct_call(
    manifest: DisassemblyManifest,
    requirement: DirectCallRequirement,
) -> BoundDirectCall:
    """Compatibility helper returning the inner wrapper-to-target edge."""
    return _bind_direct_calls(manifest, requirement)[1]


@dataclass(frozen=True, slots=True)
class _ConfinementSection:
    index: int
    virtual_address: int
    file_offset: int
    size: int
    flags: str


@dataclass(frozen=True, slots=True)
class _ConfinementSymbol:
    name: str
    virtual_address: int
    size: int
    symbol_type: str
    section_index: int


_SECTION_ROW_RE = re.compile(
    r"^\s*\[\s*(\d+)\]\s+\S+\s+\S+\s+([0-9a-fA-F]+)\s+"
    r"([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+\S+\s+([A-Z]*)\s+"
)
_SYMBOL_ROW_RE = re.compile(
    r"^\s*\d+:\s*([0-9a-fA-F]+)\s+(\d+)\s+(\S+)\s+(\S+)\s+"
    r"\S+\s+(\S+)\s+(.+?)\s*$"
)
_NM_ROW_RE = re.compile(
    r"^\s*([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+(\S)\s+(.+?)\s*$"
)
_RELOCATION_ROW_RE = re.compile(
    r"^\s*([0-9a-fA-F]{8,16})\s+[0-9a-fA-F]+\s+R_\S+"
)


def _parse_confinement_load_segments(
    readelf_text: str,
) -> tuple[HeldConfinementLoadSegment, ...]:
    rows: list[HeldConfinementLoadSegment] = []
    for line in readelf_text.splitlines():
        fields = line.split()
        if not fields or fields[0] != "LOAD" or len(fields) < 8:
            continue
        try:
            file_offset = int(fields[1], 16)
            virtual_address = int(fields[2], 16)
            file_size = int(fields[4], 16)
            memory_size = int(fields[5], 16)
        except ValueError as exc:
            raise ToolRunnerError("confinement PT_LOAD row is malformed") from exc
        flag_text = "".join(fields[6:-1])
        if (
            not flag_text
            or any(character not in "RWE" for character in flag_text)
            or file_offset < 0
            or virtual_address <= 0
            or file_size <= 0
            or memory_size < file_size
            or file_offset + file_size > _MAX_ELF_BYTES
            or virtual_address + memory_size > 1 << 64
        ):
            raise ToolRunnerError("confinement PT_LOAD geometry is invalid")
        rows.append(HeldConfinementLoadSegment(
            len(rows),
            file_offset,
            virtual_address,
            file_size,
            memory_size,
            "R" in flag_text,
            "W" in flag_text,
            "E" in flag_text,
        ))
    if not 1 <= len(rows) <= 32:
        raise ToolRunnerError("confinement PT_LOAD count is outside capacity")
    return tuple(rows)


def _parse_confinement_sections(readelf_text: str) -> dict[int, _ConfinementSection]:
    sections: dict[int, _ConfinementSection] = {}
    for line in readelf_text.splitlines():
        match = _SECTION_ROW_RE.match(line)
        if match is None:
            continue
        index, address, offset, size, flags = match.groups()
        row = _ConfinementSection(
            int(index), int(address, 16), int(offset, 16), int(size, 16), flags
        )
        if row.index in sections:
            raise ToolRunnerError("duplicate confinement section index")
        sections[row.index] = row
    if not sections:
        raise ToolRunnerError("confinement section table is absent")
    return sections


def _parse_confinement_symbols(
    readelf_text: str,
    nm_text: str,
    requirement: ConfinementSymbolRequirement,
) -> dict[str, _ConfinementSymbol]:
    required = {
        requirement.syscall_gadget_symbol: ("STT_FUNC", 2),
        requirement.kill_filter_symbol: ("STT_OBJECT", 8),
        requirement.filter_program_symbol: ("STT_OBJECT", 16),
    }
    rows: dict[str, list[_ConfinementSymbol]] = {name: [] for name in required}
    in_symtab = False
    saw_symtab = False
    for line in readelf_text.splitlines():
        if line.startswith("Symbol table '"):
            in_symtab = line.startswith("Symbol table '.symtab'")
            saw_symtab = saw_symtab or in_symtab
            continue
        if not in_symtab:
            continue
        match = _SYMBOL_ROW_RE.match(line)
        if match is None:
            continue
        address, size, symbol_type, binding, section_index, name = match.groups()
        if name not in required:
            continue
        if binding != "GLOBAL" or section_index in {"UND", "ABS", "COMMON"}:
            raise ToolRunnerError("confinement symbol is not strong GLOBAL defined")
        try:
            index = int(section_index)
        except ValueError as exc:
            raise ToolRunnerError("confinement symbol has a non-section definition") from exc
        rows[name].append(_ConfinementSymbol(
            name,
            int(address, 16),
            int(size),
            "STT_" + symbol_type,
            index,
        ))
    if not saw_symtab:
        raise ToolRunnerError("confinement anchors require the full .symtab")
    resolved: dict[str, _ConfinementSymbol] = {}
    for name, expected in required.items():
        if len(rows[name]) != 1:
            raise ToolRunnerError("confinement symbol is absent or non-unique in .symtab")
        symbol = rows[name][0]
        if (symbol.symbol_type, symbol.size) != expected or symbol.virtual_address <= 0:
            raise ToolRunnerError("confinement symbol type or size is wrong")
        nm_rows = []
        for line in nm_text.splitlines():
            match = _NM_ROW_RE.match(line)
            if match is None or match.group(4) != name:
                continue
            nm_rows.append((int(match.group(1), 16), int(match.group(2), 16), match.group(3)))
        if len(nm_rows) != 1:
            raise ToolRunnerError("confinement symbol is absent or non-unique in nm")
        nm_address, nm_size, nm_type = nm_rows[0]
        if (
            nm_address != symbol.virtual_address
            or nm_size != symbol.size
            or not nm_type.isupper()
            or nm_type in {"U", "W", "V"}
        ):
            raise ToolRunnerError("confinement .symtab and nm evidence disagree")
        resolved[name] = symbol
    return resolved


def _mint_confinement_anchor_manifest(
    *,
    readelf_text: str,
    nm_text: str,
    held_bytes: bytes,
    elf_sha256: str,
    disassembly_manifest_sha256: str,
    requirement: ConfinementSymbolRequirement,
) -> HeldConfinementAnchorManifest:
    """Authenticate and mint the exact anchors from one already-held snapshot."""
    if type(requirement) is not ConfinementSymbolRequirement:
        raise ToolRunnerError("confinement symbol requirement has the wrong exact type")
    if (
        type(held_bytes) is not bytes
        or not 64 <= len(held_bytes) <= _MAX_ELF_BYTES
        or type(elf_sha256) is not str
        or _SHA256_RE.fullmatch(elf_sha256) is None
        or hashlib.sha256(held_bytes).hexdigest() != elf_sha256
        or type(disassembly_manifest_sha256) is not str
        or _SHA256_RE.fullmatch(disassembly_manifest_sha256) is None
    ):
        raise ToolRunnerError("confinement held ELF or manifest identity is invalid")
    if not all(
        re.search(pattern, readelf_text, re.MULTILINE) is not None
        for pattern in (
            r"^\s*Class:\s+ELF64\s*$",
            r"^\s*Data:\s+2's complement, little endian\s*$",
            r"^\s*Type:\s+EXEC \(Executable file\)\s*$",
            r"^\s*Machine:\s+Advanced Micro Devices X86-64\s*$",
        )
    ):
        raise ToolRunnerError("confinement ELF header is not exact ELF64 LE ET_EXEC x86-64")
    segments = _parse_confinement_load_segments(readelf_text)
    for segment in segments:
        if segment.file_offset + segment.file_size > len(held_bytes):
            raise ToolRunnerError("confinement PT_LOAD exceeds the held ELF")
    for left, right in zip(segments, segments[1:]):
        if (
            right.file_offset < left.file_offset
            or right.virtual_address < left.virtual_address
            or right.file_offset < left.file_offset + left.file_size
            or right.virtual_address < left.virtual_address + left.memory_size
        ):
            raise ToolRunnerError("confinement PT_LOAD rows overlap or are unsorted")
    sections = _parse_confinement_sections(readelf_text)
    symbols = _parse_confinement_symbols(readelf_text, nm_text, requirement)
    relocation_offsets = tuple(
        int(match.group(1), 16)
        for line in readelf_text.splitlines()
        if (match := _RELOCATION_ROW_RE.match(line)) is not None
    )

    def anchor(
        name: str,
        *,
        executable: bool,
        expected_bytes: bytes | None,
    ) -> HeldConfinementAnchor:
        symbol = symbols[name]
        section = sections.get(symbol.section_index)
        if section is None or "A" not in section.flags:
            raise ToolRunnerError("confinement symbol section is absent or unallocated")
        if ("X" in section.flags) is not executable or "W" in section.flags:
            raise ToolRunnerError("confinement symbol section permissions are wrong")
        if not (
            section.virtual_address <= symbol.virtual_address
            and symbol.virtual_address + symbol.size
            <= section.virtual_address + section.size
        ):
            raise ToolRunnerError("confinement symbol exceeds its section")
        translations = []
        for segment in segments:
            delta = symbol.virtual_address - segment.virtual_address
            if (
                delta >= 0
                and delta + symbol.size <= segment.file_size
                and segment.file_offset + delta + symbol.size <= len(held_bytes)
            ):
                translations.append((segment, segment.file_offset + delta))
        if len(translations) != 1:
            raise ToolRunnerError("confinement symbol lacks a unique file-backed PT_LOAD")
        segment, file_offset = translations[0]
        if (
            segment.readable is not True
            or segment.writable is not False
            or segment.executable is not executable
            or file_offset != section.file_offset
            + symbol.virtual_address - section.virtual_address
        ):
            raise ToolRunnerError("confinement section and PT_LOAD geometry disagree")
        raw = held_bytes[file_offset:file_offset + symbol.size]
        if expected_bytes is not None and raw != expected_bytes:
            raise ToolRunnerError("confinement anchor held bytes are wrong")
        if any(
            offset < symbol.virtual_address + symbol.size
            and offset + 8 > symbol.virtual_address
            for offset in relocation_offsets
        ):
            raise ToolRunnerError("relocation covers a confinement anchor")
        return HeldConfinementAnchor(
            symbol.name,
            symbol.symbol_type,
            segment.segment_index,
            file_offset,
            symbol.virtual_address,
            symbol.size,
            raw,
            executable,
            False,
        )

    gadget = anchor(
        requirement.syscall_gadget_symbol,
        executable=True,
        expected_bytes=_CONFINEMENT_GADGET_BYTES,
    )
    kill_filter = anchor(
        requirement.kill_filter_symbol,
        executable=False,
        expected_bytes=_CONFINEMENT_FILTER_BYTES,
    )
    fprog = anchor(
        requirement.filter_program_symbol,
        executable=False,
        expected_bytes=None,
    )
    anchors = (gadget, kill_filter, fprog)
    for left_index, left in enumerate(anchors):
        for right in anchors[left_index + 1:]:
            if max(left.file_offset, right.file_offset) < min(
                left.file_offset + left.symbol_size,
                right.file_offset + right.symbol_size,
            ) or max(left.virtual_address, right.virtual_address) < min(
                left.virtual_address + left.symbol_size,
                right.virtual_address + right.symbol_size,
            ):
                raise ToolRunnerError("confinement anchor spans overlap")
    if (
        fprog.raw_bytes[:8] != b"\x01\x00" + b"\x00" * 6
        or int.from_bytes(fprog.raw_bytes[8:], "little")
        != kill_filter.virtual_address
    ):
        raise ToolRunnerError("confinement fprog length, padding, or pointer is wrong")
    result = HeldConfinementAnchorManifest(
        _CONFINEMENT_MANIFEST_TOKEN,
        held_elf_sha256=elf_sha256,
        held_elf_size=len(held_bytes),
        disassembly_manifest_sha256=disassembly_manifest_sha256,
        load_segments=segments,
        syscall_gadget=gadget,
        kill_filter=kill_filter,
        filter_program=fprog,
    )
    result.canonical_bytes()
    return result


@contextlib.contextmanager
def hold_final_elf_manifest(
    elf_path: os.PathLike[str] | str,
    *,
    contract: RunnerContract,
    direct_call: DirectCallRequirement,
    direct_entry_symbols: Iterable[str] = (),
    indirect_entry_symbols: Iterable[str] = (),
    confinement_symbols: ConfinementSymbolRequirement | None = None,
    deadline_monotonic: float | None = None,
    _executor: _Executor = _run_capped,
    _cleanup: _Cleanup = _cleanup_container,
    _docker_client: str | None = None,
    docker_prefix: Iterable[str] | None = None,
) -> Iterator[HeldFinalElf]:
    """Yield a held snapshot, canonical manifest, and exact two-E8 chain.

    The snapshot remains descriptor-held until context exit.  This adapter is
    metadata-only: yielding it does not authenticate a live tracee or verdict.
    """
    if not isinstance(contract, RunnerContract):
        raise ToolRunnerError("contract must be RunnerContract")
    if not isinstance(direct_call, DirectCallRequirement):
        raise ToolRunnerError("direct_call must be DirectCallRequirement")
    if confinement_symbols is not None and type(
        confinement_symbols
    ) is not ConfinementSymbolRequirement:
        raise ToolRunnerError(
            "confinement_symbols must be an exact ConfinementSymbolRequirement"
        )
    started = time.monotonic()
    local_deadline = started + float(contract.timeout_seconds)
    if deadline_monotonic is None:
        deadline = local_deadline
    elif (
        isinstance(deadline_monotonic, bool)
        or not isinstance(deadline_monotonic, (int, float))
        or not _is_finite_number(deadline_monotonic)
    ):
        raise ToolRunnerError("deadline_monotonic must be finite")
    else:
        deadline = min(local_deadline, float(deadline_monotonic))
    if deadline <= started:
        raise ToolRunnerError("GNU tool capture deadline has expired")
    direct = _freeze_symbols(direct_entry_symbols, "direct entries")
    indirect = _freeze_symbols(indirect_entry_symbols, "indirect entries")
    reserved = {
        direct_call.caller_symbol,
        direct_call.wrapper_symbol,
        direct_call.target_symbol,
    }
    if reserved.intersection(direct):
        raise ToolRunnerError(
            "extra direct entries must exclude caller, wrapper, and required target"
        )
    if {direct_call.caller_symbol, direct_call.wrapper_symbol}.intersection(indirect):
        raise ToolRunnerError(
            "trusted caller and wrapper must not enter the indirect candidate scope"
        )
    raw_path = os.fspath(elf_path)
    if not isinstance(raw_path, str) or not raw_path:
        raise ToolRunnerError("elf_path must be a nonempty text path")
    source_path = os.path.abspath(raw_path)
    frozen_docker_prefix = _freeze_docker_prefix(
        docker_prefix, _docker_client
    )

    source_fd: int | None = None
    snapshot_fd: int | None = None
    held: HeldFinalElf | None = None
    try:
        source_fd = _open_held_path(
            source_path,
            _open_flags(),
            failure="final ELF cannot be opened without following links",
        )
        source_identity = _require_regular_binding(source_fd, source_path)
        source_bytes = _read_fd(source_fd, source_identity.size)
        _require_regular_binding(source_fd, source_path, expected=source_identity)

        with tempfile.TemporaryDirectory(prefix="cmodels-held-final-") as directory:
            _secure_snapshot_directory(directory)
            snapshot_path = str(Path(directory) / "final.elf")
            writer: int | None = None
            try:
                writer = _open_held_path(
                    snapshot_path,
                    os.O_WRONLY
                    | os.O_CREAT
                    | os.O_EXCL
                    | getattr(os, "O_CLOEXEC", 0)
                    | getattr(os, "O_NOFOLLOW", 0),
                    mode=0o600,
                    failure="private ELF snapshot cannot be opened for writing",
                )
                _write_all(writer, source_bytes)
                _finalize_snapshot_writer(writer)
            except BaseException as exc:
                if writer is not None:
                    _close_fds_after_failure(exc, writer)
                    writer = None
                raise
            else:
                writer_to_close = writer
                writer = None
                os.close(writer_to_close)
            snapshot_fd = _open_held_path(
                snapshot_path,
                _open_flags(),
                failure="private ELF snapshot cannot be opened for reading",
            )
            snapshot_identity = _require_regular_binding(
                snapshot_fd, snapshot_path, snapshot=True
            )
            held_bytes = _read_fd(snapshot_fd, snapshot_identity.size)
            if held_bytes != source_bytes:
                raise ToolRunnerError("private ELF snapshot differs from source descriptor")
            elf_sha256 = hashlib.sha256(held_bytes).hexdigest()
            source_fd_to_close = source_fd
            source_fd = None
            os.close(source_fd_to_close)

            def check() -> None:
                _check_snapshot_digest(
                    snapshot_fd, snapshot_path, snapshot_identity, elf_sha256
                )

            _ensure_tool_versions(
                frozen_docker_prefix,
                snapshot_path,
                elf_sha256,
                contract,
                check,
                _executor,
                _cleanup,
                deadline,
            )

            readelf_text = _invoke(
                frozen_docker_prefix,
                snapshot_path,
                elf_sha256,
                contract,
                ("/usr/bin/readelf", "-hW", "-lW", _CONTAINER_ELF),
                check,
                _executor,
                _cleanup,
                stdout_cap=contract.stdout_cap_bytes,
                deadline=deadline,
            )
            nm_text = _invoke(
                frozen_docker_prefix,
                snapshot_path,
                elf_sha256,
                contract,
                ("/usr/bin/nm", "-n", "-S", "--defined-only", _CONTAINER_ELF),
                check,
                _executor,
                _cleanup,
                stdout_cap=contract.stdout_cap_bytes,
                deadline=deadline,
            )
            confinement_readelf_text: str | None = None
            if confinement_symbols is not None:
                confinement_readelf_text = _invoke(
                    frozen_docker_prefix,
                    snapshot_path,
                    elf_sha256,
                    contract,
                    (
                        "/usr/bin/readelf",
                        "-hW",
                        "-lW",
                        "-SW",
                        "-sW",
                        "-rW",
                        _CONTAINER_ELF,
                    ),
                    check,
                    _executor,
                    _cleanup,
                    stdout_cap=contract.stdout_cap_bytes,
                    deadline=deadline,
                )
            selected_names = tuple(dict.fromkeys(
                (
                    direct_call.caller_symbol,
                    direct_call.wrapper_symbol,
                    direct_call.target_symbol,
                    *direct,
                    *indirect,
                )
            ))
            try:
                selected_spans = resolve_function_spans(nm_text, selected_names)
            except (ManifestError, TypeError, ValueError) as exc:
                raise ToolRunnerError("selected function span resolution failed") from exc
            objdump_text = _invoke(
                frozen_docker_prefix,
                snapshot_path,
                elf_sha256,
                contract,
                _ranged_objdump_argv(selected_spans),
                check,
                _executor,
                _cleanup,
                stdout_cap=contract.stdout_cap_bytes,
                deadline=deadline,
            )
            held_bytes = _check_snapshot(
                snapshot_fd, snapshot_path, snapshot_identity, elf_sha256
            )
            try:
                manifest = build_manifest(
                    readelf_text,
                    objdump_text,
                    nm_text,
                    elf_bytes=held_bytes,
                    image_sha256=contract.image_sha256,
                    tool_versions=contract.tool_versions,
                    objdump_profile=OBJDUMP_PROFILE,
                    root_symbols=(
                        direct_call.caller_symbol,
                        direct_call.wrapper_symbol,
                    ),
                    direct_entry_symbols=(direct_call.target_symbol, *direct),
                    indirect_entry_symbols=indirect,
                )
            except (ManifestError, TypeError, ValueError) as exc:
                raise ToolRunnerError("canonical manifest construction failed") from exc
            caller_edge, target_edge = _bind_direct_calls(manifest, direct_call)
            confinement_anchors = None
            if confinement_symbols is not None:
                if confinement_readelf_text is None:
                    raise ToolRunnerError("confinement readelf transcript is absent")
                held_bytes = _check_snapshot(
                    snapshot_fd, snapshot_path, snapshot_identity, elf_sha256
                )
                confinement_anchors = _mint_confinement_anchor_manifest(
                    readelf_text=confinement_readelf_text,
                    nm_text=nm_text,
                    held_bytes=held_bytes,
                    elf_sha256=elf_sha256,
                    disassembly_manifest_sha256=manifest.digest(),
                    requirement=confinement_symbols,
                )
            held = HeldFinalElf(
                snapshot_fd,
                snapshot_path,
                snapshot_identity,
                elf_sha256,
                manifest,
                caller_edge,
                target_edge,
                confinement_anchors,
            )
            check()
            if time.monotonic() > deadline:
                raise ToolRunnerError("GNU tool capture exceeded its shared deadline")
            try:
                yield held
            except BaseException as body_error:
                try:
                    check()
                except BaseException as attestation_error:
                    _add_rollback_note(
                        body_error,
                        attestation_error,
                        "held snapshot attestation",
                    )
                raise
            else:
                check()
            held_fd_to_close = held._fd
            held._fd = -1
            snapshot_fd = None
            os.close(held_fd_to_close)
    except BaseException as exc:
        if held is not None:
            held._fd = -1
        _close_fds_after_failure(
            exc,
            *(
                fd
                for fd in (snapshot_fd, source_fd)
                if fd is not None
            ),
        )
        raise
    else:
        _close_fds(
            *(fd for fd in (snapshot_fd, source_fd) if fd is not None)
        )


def decode_immutable_object_spans(
    elf_bytes: bytes,
    *,
    request: ImmutableObjectDecodeRequest,
    contract: RunnerContract,
    deadline_monotonic: float | None = None,
    _executor: _Executor = _run_capped,
    _cleanup: _Cleanup = _cleanup_container,
    _docker_client: str | None = None,
    docker_prefix: Iterable[str] | None = None,
    preamble: ImmutableObjectDecodePreamble | None = None,
    snapshot: ImmutableObjectDecodeSnapshot | None = None,
    tool_session: ImmutableDockerToolSession | None = None,
) -> ImmutableObjectDecodeResult:
    """Decode exact raw-ELF spans inside one pinned immutable image.

    The bytes are copied into one private descriptor-held mode-0555 snapshot.
    Every GNU invocation reattests that snapshot and its digest.  The result is
    selected-span evidence only; it explicitly carries no whole-object, live
    history, verifier, or rollout authority.
    """
    if type(request) is not ImmutableObjectDecodeRequest:
        raise ToolRunnerError("request must be ImmutableObjectDecodeRequest")
    if type(contract) is not RunnerContract:
        raise ToolRunnerError("contract must be RunnerContract")
    if preamble is not None and type(preamble) is not ImmutableObjectDecodePreamble:
        raise ToolRunnerError("preamble must be an immutable decoder preamble")
    if tool_session is not None and (
        type(tool_session) is not ImmutableDockerToolSession
        or snapshot is None
        or not tool_session.binds(snapshot, request.elf_sha256, contract)
    ):
        raise ToolRunnerError(
            "immutable Docker tool session differs from decoder inputs"
        )
    request.canonical_bytes()
    if type(elf_bytes) is not bytes or not 64 <= len(elf_bytes) <= _MAX_ELF_BYTES:
        raise ToolRunnerError("raw decoder ELF bytes are outside hard capacity")
    if hashlib.sha256(elf_bytes).hexdigest() != request.elf_sha256:
        raise ToolRunnerError("raw decoder ELF digest differs from request")

    started = time.monotonic()
    local_deadline = started + float(contract.timeout_seconds)
    if deadline_monotonic is None:
        deadline = local_deadline
    elif (
        isinstance(deadline_monotonic, bool)
        or not isinstance(deadline_monotonic, (int, float))
        or not _is_finite_number(deadline_monotonic)
    ):
        raise ToolRunnerError("deadline_monotonic must be finite")
    else:
        deadline = min(local_deadline, float(deadline_monotonic))
    if deadline <= started:
        raise ToolRunnerError("GNU exact-span decoder deadline has expired")
    frozen_docker_prefix = _freeze_docker_prefix(
        docker_prefix, _docker_client
    )

    with _borrow_decode_snapshot(
        elf_bytes, request.elf_sha256, snapshot,
    ) as (snapshot_path, snapshot_fd, identity):
        try:
            def check() -> None:
                if snapshot_fd is None:
                    raise ToolRunnerError("private decoder snapshot is unavailable")
                _check_snapshot_matches(
                    snapshot_fd,
                    snapshot_path,
                    identity,
                    request.elf_sha256,
                    elf_bytes,
                )

            _ensure_tool_versions(
                frozen_docker_prefix,
                snapshot_path,
                request.elf_sha256,
                contract,
                check,
                _executor,
                _cleanup,
                deadline,
                tool_session,
            )
            if preamble is None:
                readelf_text = _invoke(
                    frozen_docker_prefix,
                    snapshot_path,
                    request.elf_sha256,
                    contract,
                    ("/usr/bin/readelf", "-hW", "-lW", _CONTAINER_ELF),
                    check,
                    _executor,
                    _cleanup,
                    stdout_cap=contract.stdout_cap_bytes,
                    deadline=deadline,
                    tool_session=tool_session,
                )
                active_preamble = ImmutableObjectDecodePreamble(
                    _DECODE_PREAMBLE_TOKEN,
                    request=request,
                    contract=contract,
                    readelf_text=readelf_text,
                )
            else:
                check()
                readelf_text = preamble.validate(request, contract)
                active_preamble = preamble
            range_tuples = tuple(
                (item.start_virtual_address, item.end_virtual_address)
                for item in request.spans
            )
            objdump_text = _invoke(
                frozen_docker_prefix,
                snapshot_path,
                request.elf_sha256,
                contract,
                _ranged_objdump_argv(range_tuples),
                check,
                _executor,
                _cleanup,
                stdout_cap=contract.stdout_cap_bytes,
                deadline=deadline,
                tool_session=tool_session,
            )
            check()
            try:
                manifest = build_exact_span_manifest(
                    readelf_text,
                    objdump_text,
                    elf_bytes=elf_bytes,
                    image_sha256=contract.image_sha256,
                    tool_versions=contract.tool_versions,
                    objdump_profile=OBJDUMP_PROFILE,
                    spans=request.spans,
                    deadline_monotonic=deadline,
                )
            except UnsupportedExactSpanSuffixError as exc:
                prefix_manifest = exc.prefix_manifest
                prefix_result = None
                if prefix_manifest is not None:
                    if type(prefix_manifest) is not ExactSpanManifest:
                        raise ToolRunnerError(
                            "authenticated prefix manifest has wrong type"
                        )
                    prefix_request = ImmutableObjectDecodeRequest(
                        request.object_index,
                        request.canonical_path,
                        request.elf_sha256,
                        request.elf_type,
                        prefix_manifest.spans,
                    )
                    prefix_result = ImmutableObjectDecodeResult(
                        _DECODE_RESULT_TOKEN,
                        prefix_request,
                        prefix_manifest,
                        deadline_monotonic=deadline,
                        preamble=active_preamble,
                    )
                raise IncompleteExactSpanError(
                    exc.retry_end,
                    prefix_result=prefix_result,
                ) from exc
            except TruncatedExactSpanError as exc:
                raise IncompleteExactSpanError(exc.retry_end) from exc
            except (ManifestError, TypeError, ValueError) as exc:
                raise ToolRunnerError(
                    "immutable exact-span manifest construction failed"
                ) from exc
            if manifest.elf_type != request.elf_type:
                raise ToolRunnerError("decoded ELF type differs from request")
            result = ImmutableObjectDecodeResult(
                _DECODE_RESULT_TOKEN,
                request,
                manifest,
                deadline_monotonic=deadline,
                preamble=active_preamble,
            )
            if time.monotonic() > deadline:
                raise ToolRunnerError(
                    "GNU exact-span decoder exceeded its shared deadline"
                )
            check()
            return result
        finally:
            # Borrowing owner closes duplicate after this exact decode.
            pass


def _validated_immutable_object_suffix_layout(
    source: ImmutableObjectDecodeResult,
    deadline_monotonic: float | None,
) -> tuple[
    tuple[ExactDecodedInstruction, ...],
    tuple[tuple[int, int], ...],
]:
    if type(source) is not ImmutableObjectDecodeResult:
        raise ToolRunnerError("suffix source must be an immutable decoder result")
    if deadline_monotonic is not None and (
        isinstance(deadline_monotonic, bool)
        or not isinstance(deadline_monotonic, (int, float))
        or not _is_finite_number(deadline_monotonic)
    ):
        raise ToolRunnerError("suffix derivation deadline must be finite")

    def check_deadline() -> None:
        if (
            deadline_monotonic is not None
            and time.monotonic() >= float(deadline_monotonic)
        ):
            raise ToolRunnerError("suffix derivation deadline expired")

    check_deadline()
    source.canonical_bytes(deadline_monotonic)
    spans = source.manifest.decoded_spans
    if len(spans) != 1 or source.request.spans != (spans[0].span,):
        raise ToolRunnerError("suffix source must contain one exact span")
    instructions = spans[0].instructions
    terminal_indexes = tuple(
        index
        for index, instruction in enumerate(instructions)
        if instruction.terminator != "none"
    )
    if not terminal_indexes:
        raise ToolRunnerError("suffix source has no bounded terminator")
    blocks: list[tuple[int, int]] = []
    block_start = 0
    for terminal_index in terminal_indexes:
        blocks.append((block_start, terminal_index))
        block_start = terminal_index + 1
    return instructions, tuple(blocks)


def _index_immutable_object_decode_suffixes(
    instructions: tuple[ExactDecodedInstruction, ...],
    blocks: tuple[tuple[int, int], ...],
    deadline_monotonic: float | None,
) -> tuple[ExactSpan, ...]:
    spans: list[ExactSpan] = []
    for block_start, terminal_index in blocks:
        terminal_end = instructions[terminal_index].end_rip
        for index in range(block_start, terminal_index + 1):
            if (
                deadline_monotonic is not None
                and time.monotonic() >= float(deadline_monotonic)
            ):
                raise ToolRunnerError("suffix derivation deadline expired")
            spans.append(ExactSpan(instructions[index].address, terminal_end))
    return tuple(spans)


def index_immutable_object_decode_suffixes(
    source: ImmutableObjectDecodeResult,
    *,
    deadline_monotonic: float | None = None,
) -> tuple[ExactSpan, ...]:
    """Index valid basic-block suffix spans without eagerly minting results."""

    instructions, blocks = _validated_immutable_object_suffix_layout(
        source,
        deadline_monotonic,
    )
    return _index_immutable_object_decode_suffixes(
        instructions,
        blocks,
        deadline_monotonic,
    )


def _mint_immutable_object_decode_suffix(
    source: ImmutableObjectDecodeResult,
    span: ExactSpan,
    selected: tuple[ExactDecodedInstruction, ...],
    deadline_monotonic: float | None,
) -> ImmutableObjectDecodeResult:
    raw = b"".join(instruction.raw_bytes for instruction in selected)
    decoded = ExactDecodedSpan(
        span,
        selected,
        hashlib.sha256(raw).hexdigest(),
    )
    request = ImmutableObjectDecodeRequest(
        source.request.object_index,
        source.request.canonical_path,
        source.request.elf_sha256,
        source.request.elf_type,
        (span,),
    )
    manifest = ExactSpanManifest(
        source.manifest.image_sha256,
        source.manifest.tool_versions,
        source.manifest.elf_sha256,
        source.manifest.elf_type,
        source.manifest.executable_segments,
        (decoded,),
        _validation_deadline_monotonic=deadline_monotonic,
    )
    return ImmutableObjectDecodeResult(
        _DECODE_RESULT_TOKEN,
        request,
        manifest,
        deadline_monotonic=deadline_monotonic,
        preamble=source.preamble,
    )


def derive_immutable_object_decode_suffix(
    source: ImmutableObjectDecodeResult,
    span: ExactSpan,
    *,
    deadline_monotonic: float | None = None,
) -> ImmutableObjectDecodeResult:
    """Mint one indexed suffix from an authenticated decoded span."""

    if type(span) is not ExactSpan:
        raise ToolRunnerError("suffix selection must be one exact span")
    instructions, blocks = _validated_immutable_object_suffix_layout(
        source,
        deadline_monotonic,
    )
    selected: tuple[ExactDecodedInstruction, ...] | None = None
    for block_start, terminal_index in blocks:
        if instructions[terminal_index].end_rip != span.end_virtual_address:
            continue
        for index in range(block_start, terminal_index + 1):
            if instructions[index].address == span.start_virtual_address:
                selected = instructions[index:terminal_index + 1]
                break
        if selected is not None:
            break
    if selected is None:
        raise ToolRunnerError("suffix selection is not an indexed basic block")
    return _mint_immutable_object_decode_suffix(
        source,
        span,
        selected,
        deadline_monotonic,
    )


def prepare_immutable_object_decode_suffixes(
    source: ImmutableObjectDecodeResult,
    *,
    deadline_monotonic: float | None = None,
) -> tuple[tuple[ExactSpan, ...], ImmutableObjectDecodeResult]:
    """Index suffixes and mint the first after one source validation."""

    instructions, blocks = _validated_immutable_object_suffix_layout(
        source,
        deadline_monotonic,
    )
    spans = _index_immutable_object_decode_suffixes(
        instructions,
        blocks,
        deadline_monotonic,
    )
    first_block_start, first_terminal_index = blocks[0]
    first = _mint_immutable_object_decode_suffix(
        source,
        spans[0],
        instructions[first_block_start:first_terminal_index + 1],
        deadline_monotonic,
    )
    return spans, first


def derive_immutable_object_decode_suffixes(
    source: ImmutableObjectDecodeResult,
    *,
    deadline_monotonic: float | None = None,
) -> tuple[ImmutableObjectDecodeResult, ...]:
    """Mint exact basic-block suffixes from one authenticated decoded span."""

    instructions, blocks = _validated_immutable_object_suffix_layout(
        source,
        deadline_monotonic,
    )
    results: list[ImmutableObjectDecodeResult] = []
    for block_start, terminal_index in blocks:
        terminal_end = instructions[terminal_index].end_rip
        for index in range(block_start, terminal_index + 1):
            if (
                deadline_monotonic is not None
                and time.monotonic() >= float(deadline_monotonic)
            ):
                raise ToolRunnerError("suffix derivation deadline expired")
            span = ExactSpan(instructions[index].address, terminal_end)
            results.append(_mint_immutable_object_decode_suffix(
                source,
                span,
                instructions[index:terminal_index + 1],
                deadline_monotonic,
            ))
    return tuple(results)
