"""Pure held-object decoder policy and runtime binding prerequisite.

This module consumes provenance-minted immutable-image exact-span decoder
results and an already validated :class:`RuntimeObjectSeal`.  It opens no
descriptor, reads no process, resumes no tracee, and grants no verifier or
rollout authority.  It replaces a global indirect-target union with exact
object-relative locations and independently pinned per-site rules, and can
bind those held results into a closed cross-object graph.  Live collection and
execution-history provenance remain separate requirements.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import deque
from dataclasses import dataclass, field
import hashlib
import json
import math
import posixpath
import re
import threading
import time
import weakref
from typing import NoReturn, cast

from .forward_edge_disassembly import (
    DecodedInstruction,
    DisassemblyManifest,
    ExactDecodedInstruction,
    ExactSpan,
    ExactSpanManifest,
    FunctionEntry,
)
from .forward_edge_object_closure import (
    ET_DYN,
    ET_EXEC,
    ObjectClosureManifest,
)
from .forward_edge_runtime_object_bijection import RuntimeObjectSeal
from .forward_edge_rsp_transform import (
    ExactDynamicRspTransform,
    ExactRegisterRspTransform,
    ExactRspTransform,
    ExactSspTransform,
)
from .forward_edge_tool_runner import ImmutableObjectDecodeResult


SCHEMA_VERSION = 1
BACKEND = "held-object-exact-span-live-decoder-x86_64-v1"
SEAL_SCHEMA_VERSION = 1
SEAL_BACKEND = "runtime-object-bound-live-decoder-x86_64-v1"

MAX_OBJECTS = 64
MAX_SPANS = 4_096
MAX_DECODED_INSTRUCTIONS = 100_000
MAX_INDIRECT_SITES = 4_096
MAX_TARGETS_PER_SITE = 256
MAX_TOTAL_INDIRECT_TARGETS = 65_536
MAX_POLICY_BYTES = 64 * 1024 * 1024
_UINT64_MAX = (1 << 64) - 1
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_TOKEN = object()
_SEAL_TOKEN = object()
_INVENTORY_TOKEN = object()
_ELF_TYPE_NAMES = {ET_EXEC: "ET_EXEC", ET_DYN: "ET_DYN"}
_AUTHORITY_KINDS = frozenset({
    "root_startup_singleton",
    "libc_main_call_singleton",
    "independent_candidate",
    "independent_trusted",
})
CANDIDATE_GRAPH_SCHEMA_VERSION = 1
CANDIDATE_GRAPH_BACKEND = "held-candidate-reachable-graph-x86_64-v1"
COMPLETE_GRAPH_SCHEMA_VERSION = 2
COMPLETE_GRAPH_BACKEND = "held-cross-object-closed-decoder-graph-x86_64-v2"
COMPLETE_GRAPH_DYNAMIC_SCHEMA_VERSION = 3
COMPLETE_GRAPH_DYNAMIC_BACKEND = (
    "held-cross-object-closed-decoder-graph-x86_64-v3"
)
COMPLETE_GRAPH_INPUT_INVENTORY_SCHEMA_VERSION = 1
COMPLETE_GRAPH_INPUT_INVENTORY_BACKEND = (
    "held-complete-decoder-graph-input-inventory-v1"
)
RUNTIME_GRAPH_SCHEMA_VERSION = 2
RUNTIME_GRAPH_BACKEND = "runtime-bound-complete-decoder-graph-x86_64-v2"
RUNTIME_GRAPH_DYNAMIC_SCHEMA_VERSION = 3
RUNTIME_GRAPH_DYNAMIC_BACKEND = (
    "runtime-bound-complete-decoder-graph-x86_64-v3"
)


class LiveDecoderError(RuntimeError):
    """Decoder evidence cannot support the requested policy or runtime seal."""


_MINT_REGISTRY_LOCK = threading.Lock()
_MINT_REGISTRY: dict[
    int,
    tuple[weakref.ReferenceType[object], str, str, object],
] = {}


def _release_mint(key: int, observed: weakref.ReferenceType[object]) -> None:
    with _MINT_REGISTRY_LOCK:
        retained = _MINT_REGISTRY.get(key)
        if retained is not None and retained[0] is observed:
            del _MINT_REGISTRY[key]


def _retain_mint(instance: object, kind: str, digest: str) -> object:
    witness = object()
    key = id(instance)
    observed = weakref.ref(
        instance,
        lambda reference, retained_key=key: _release_mint(
            retained_key,
            reference,
        ),
    )
    with _MINT_REGISTRY_LOCK:
        if key in _MINT_REGISTRY:
            raise LiveDecoderError("live decoder mint identity collided")
        _MINT_REGISTRY[key] = (observed, kind, digest, witness)
    return witness


def _mint_is_current(
    instance: object,
    kind: str,
    digest: object,
    witness: object,
) -> bool:
    with _MINT_REGISTRY_LOCK:
        retained = _MINT_REGISTRY.get(id(instance))
        return bool(
            retained is not None
            and retained[0]() is instance
            and retained[1] == kind
            and type(digest) is str
            and retained[2] == digest
            and retained[3] is witness
        )


def _uint64(value: object, label: str, *, positive: bool = False) -> int:
    if (
        type(value) is not int
        or value < (1 if positive else 0)
        or value > _UINT64_MAX
    ):
        raise ValueError(f"{label} must be {'positive ' if positive else ''}uint64")
    return value


def _digest(value: object, label: str) -> str:
    if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{label} must be lowercase SHA-256")
    return value


def _validated_deadline(deadline_monotonic: float | None) -> float | None:
    if deadline_monotonic is None:
        return None
    if (
        isinstance(deadline_monotonic, bool)
        or not isinstance(deadline_monotonic, (int, float))
        or not math.isfinite(float(deadline_monotonic))
    ):
        raise ValueError("live decoder deadline must be finite")
    return float(deadline_monotonic)


def _check_deadline(
    deadline_monotonic: float | None,
    stage: str,
) -> None:
    deadline = _validated_deadline(deadline_monotonic)
    if deadline is not None and time.monotonic() >= deadline:
        raise LiveDecoderError(f"live decoder deadline expired {stage}")


def _canonical_json_bytes(
    payload: object,
    *,
    label: str,
    deadline_monotonic: float | None,
) -> bytes:
    """Serialize one bounded payload while enforcing the caller's deadline."""
    deadline = _validated_deadline(deadline_monotonic)
    _check_deadline(deadline, f"before {label} serialization")
    if deadline is None:
        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
    else:
        chunks: list[bytes] = []
        encoded_size = 0
        encoder = json.JSONEncoder(
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )
        for index, chunk in enumerate(encoder.iterencode(payload)):
            if index % 256 == 0:
                _check_deadline(deadline, f"during {label} serialization")
            encoded_chunk = chunk.encode("ascii")
            encoded_size += len(encoded_chunk)
            if encoded_size > MAX_POLICY_BYTES:
                raise LiveDecoderError(f"{label} exceeds hard byte capacity")
            chunks.append(encoded_chunk)
        encoded = b"".join(chunks)
    if len(encoded) > MAX_POLICY_BYTES:
        raise LiveDecoderError(f"{label} exceeds hard byte capacity")
    _check_deadline(deadline, f"after {label} serialization")
    return encoded


@dataclass(frozen=True, order=True, slots=True)
class ObjectRelativeLocation:
    """One exact ASLR-independent executable location."""

    object_index: int
    virtual_address: int

    def __post_init__(self) -> None:
        if type(self.object_index) is not int or not 0 <= self.object_index < MAX_OBJECTS:
            raise ValueError("decoder object index exceeds hard capacity")
        _uint64(self.virtual_address, "decoder virtual address", positive=True)

    def canonical_payload(self) -> list[int]:
        return [self.object_index, self.virtual_address]


def derive_complete_graph_root_authority_pin(
    *,
    authority_source_sha256: str,
    root_entries: tuple[ObjectRelativeLocation, ...],
) -> str:
    """Bind one external authority source to exact complete-graph roots."""
    _digest(authority_source_sha256, "complete graph root authority source")
    if (
        type(root_entries) is not tuple
        or not 0 < len(root_entries) <= MAX_SPANS
        or any(type(item) is not ObjectRelativeLocation for item in root_entries)
        or root_entries != tuple(sorted(set(root_entries)))
    ):
        raise ValueError("complete graph roots must be canonical and bounded")
    payload = {
        "authority_source_sha256": authority_source_sha256,
        "root_entries": [item.canonical_payload() for item in root_entries],
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    return hashlib.sha256(
        b"c-models-complete-graph-root-authority-binding-v1\0" + encoded
    ).hexdigest()


def derive_indirect_site_authority_pin(
    *,
    authority_source_sha256: str,
    site: ObjectRelativeLocation,
    terminator: str,
    allowed_targets: tuple[ObjectRelativeLocation, ...],
    authority_kind: str,
) -> str:
    """Bind one external authority source to one exact canonical site rule."""
    _digest(authority_source_sha256, "indirect site authority source")
    if type(site) is not ObjectRelativeLocation:
        raise ValueError("indirect site has the wrong exact type")
    if terminator not in {"call_indirect", "jump_indirect"}:
        raise ValueError("indirect site terminator is unsupported")
    if (
        type(allowed_targets) is not tuple
        or not allowed_targets
        or len(allowed_targets) > MAX_TARGETS_PER_SITE
        or any(type(item) is not ObjectRelativeLocation for item in allowed_targets)
        or allowed_targets != tuple(sorted(set(allowed_targets)))
    ):
        raise ValueError("indirect site targets must be canonical and bounded")
    if type(authority_kind) is not str or authority_kind not in _AUTHORITY_KINDS:
        raise ValueError("indirect site authority kind is unsupported")
    payload = {
        "allowed_targets": [item.canonical_payload() for item in allowed_targets],
        "authority_kind": authority_kind,
        "authority_source_sha256": authority_source_sha256,
        "site": site.canonical_payload(),
        "terminator": terminator,
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    return hashlib.sha256(
        b"c-models-forward-edge-site-authority-binding-v1\0" + encoded
    ).hexdigest()


@dataclass(frozen=True, order=True, slots=True)
class DecoderSpan:
    """One canonical object-relative span from one exact decoder manifest."""

    location: ObjectRelativeLocation
    size: int
    raw_sha256: str
    decode_manifest_sha256: str

    def __post_init__(self) -> None:
        if type(self.location) is not ObjectRelativeLocation:
            raise ValueError("decoder span location has the wrong exact type")
        _uint64(self.size, "decoder span size", positive=True)
        if self.location.virtual_address > _UINT64_MAX - self.size:
            raise ValueError("decoder span exceeds uint64")
        _digest(self.raw_sha256, "decoder span raw digest")
        _digest(self.decode_manifest_sha256, "decoder manifest digest")

    @property
    def end_virtual_address(self) -> int:
        return self.location.virtual_address + self.size

    def canonical_payload(self) -> dict[str, object]:
        return {
            "decode_manifest_sha256": self.decode_manifest_sha256,
            "end_virtual_address": self.end_virtual_address,
            "location": self.location.canonical_payload(),
            "raw_sha256": self.raw_sha256,
        }


@dataclass(frozen=True, order=True, slots=True)
class DecoderGraphInstruction:
    """One exact cross-object control-flow node from held decoder evidence."""

    location: ObjectRelativeLocation
    size: int
    stack_delta: int | None
    terminator: str
    fallthrough: ObjectRelativeLocation | None
    direct_target: ObjectRelativeLocation | None
    byte_digest: str
    rsp_transform: (
        ExactRspTransform
        | ExactRegisterRspTransform
        | ExactDynamicRspTransform
        | None
    ) = None
    ssp_transform: ExactSspTransform | None = None

    def __post_init__(self) -> None:
        if type(self.location) is not ObjectRelativeLocation:
            raise ValueError("decoder graph location has the wrong exact type")
        if type(self.size) is not int or not 1 <= self.size <= 15:
            raise ValueError("decoder graph instruction size must be 1..15")
        if self.location.virtual_address > _UINT64_MAX - self.size:
            raise ValueError("decoder graph instruction exceeds uint64")
        if self.rsp_transform is not None and type(self.rsp_transform) not in {
            ExactRspTransform,
            ExactRegisterRspTransform,
            ExactDynamicRspTransform,
        }:
            raise ValueError("decoder graph RSP transform has wrong exact type")
        if (
            self.ssp_transform is not None
            and type(self.ssp_transform) is not ExactSspTransform
        ):
            raise ValueError("decoder graph SSP transform has wrong exact type")
        dynamic_count = int(self.rsp_transform is not None) + int(
            self.ssp_transform is not None
        )
        if dynamic_count:
            if dynamic_count != 1 or self.stack_delta is not None:
                raise ValueError(
                    "dynamic decoder graph effect must own one transform"
                )
        elif (
            type(self.stack_delta) is not int
            or not _INT64_MIN <= self.stack_delta <= _INT64_MAX
        ):
            raise ValueError("decoder graph stack delta must fit int64")
        if self.terminator not in {
            "none",
            "call_direct",
            "call_indirect",
            "jump_direct",
            "jump_indirect",
            "conditional",
            "ret",
            "syscall",
            "trap",
        }:
            raise ValueError("decoder graph terminator is unsupported")
        continuing = {
            "none",
            "call_direct",
            "call_indirect",
            "conditional",
            "syscall",
        }
        expected_fallthrough = ObjectRelativeLocation(
            self.location.object_index,
            self.location.virtual_address + self.size,
        )
        if self.terminator in continuing:
            if (
                type(self.fallthrough) is not ObjectRelativeLocation
                or self.fallthrough != expected_fallthrough
            ):
                raise ValueError(
                    "continuing decoder graph node needs exact fallthrough"
                )
        elif self.fallthrough is not None:
            raise ValueError(
                "terminating decoder graph node cannot define fallthrough"
            )
        if self.terminator in {"call_direct", "jump_direct", "conditional"}:
            if (
                type(self.direct_target) is not ObjectRelativeLocation
                or self.direct_target.object_index != self.location.object_index
            ):
                raise ValueError(
                    "direct decoder graph edge must stay object-relative"
                )
        elif self.direct_target is not None:
            raise ValueError(
                "non-direct decoder graph node cannot define a direct target"
            )
        _digest(self.byte_digest, "decoder graph instruction digest")

    @property
    def end_virtual_address(self) -> int:
        return self.location.virtual_address + self.size

    def canonical_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "byte_digest": self.byte_digest,
            "direct_target": (
                None
                if self.direct_target is None
                else self.direct_target.canonical_payload()
            ),
            "fallthrough": (
                None
                if self.fallthrough is None
                else self.fallthrough.canonical_payload()
            ),
            "location": self.location.canonical_payload(),
            "size": self.size,
            "stack_delta": self.stack_delta,
            "terminator": self.terminator,
        }
        if self.rsp_transform is not None:
            payload["rsp_transform"] = self.rsp_transform.canonical_payload()
        if self.ssp_transform is not None:
            payload["ssp_transform"] = self.ssp_transform.canonical_payload()
        return payload


@dataclass(frozen=True, order=True, slots=True)
class IndirectSiteRule:
    """One independently pinned allow rule for one indirect terminator site."""

    site: ObjectRelativeLocation
    terminator: str
    allowed_targets: tuple[ObjectRelativeLocation, ...]
    authority_kind: str
    authority_source_sha256: str
    authority_pin_sha256: str

    def __post_init__(self) -> None:
        if type(self.site) is not ObjectRelativeLocation:
            raise ValueError("indirect site has the wrong exact type")
        if self.terminator not in {"call_indirect", "jump_indirect"}:
            raise ValueError("indirect site terminator is unsupported")
        if (
            type(self.allowed_targets) is not tuple
            or not self.allowed_targets
            or len(self.allowed_targets) > MAX_TARGETS_PER_SITE
            or any(
                type(item) is not ObjectRelativeLocation
                for item in self.allowed_targets
            )
            or self.allowed_targets != tuple(sorted(set(self.allowed_targets)))
        ):
            raise ValueError("indirect site targets must be canonical and bounded")
        if type(self.authority_kind) is not str or self.authority_kind not in (
            _AUTHORITY_KINDS
        ):
            raise ValueError("indirect site authority kind is unsupported")
        _digest(self.authority_source_sha256, "indirect site authority source")
        _digest(self.authority_pin_sha256, "indirect site authority pin")
        expected_pin = derive_indirect_site_authority_pin(
            authority_source_sha256=self.authority_source_sha256,
            site=self.site,
            terminator=self.terminator,
            allowed_targets=self.allowed_targets,
            authority_kind=self.authority_kind,
        )
        if self.authority_pin_sha256 != expected_pin:
            raise ValueError(
                "indirect site authority pin does not bind its exact rule"
            )

    def canonical_payload(self) -> dict[str, object]:
        return {
            "allowed_targets": [item.canonical_payload() for item in self.allowed_targets],
            "authority_kind": self.authority_kind,
            "authority_pin_sha256": self.authority_pin_sha256,
            "authority_source_sha256": self.authority_source_sha256,
            "site": self.site.canonical_payload(),
            "terminator": self.terminator,
        }

    def digest(self) -> str:
        encoded = json.dumps(
            self.canonical_payload(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
        return hashlib.sha256(encoded).hexdigest()


def _candidate_graph_components(
    manifest: DisassemblyManifest,
    object_index: int,
    *,
    deadline_monotonic: float | None = None,
) -> tuple[
    tuple[ExactSpan, ...],
    tuple[DecodedInstruction, ...],
    tuple[ObjectRelativeLocation, ...],
    tuple[tuple[ObjectRelativeLocation, str], ...],
    tuple[ObjectRelativeLocation, ...],
    str,
]:
    """Extract exactly the candidate scopes used by the live trace model."""
    deadline = _validated_deadline(deadline_monotonic)
    _check_deadline(deadline, "before candidate-graph extraction")
    if type(manifest) is not DisassemblyManifest:
        raise LiveDecoderError("candidate graph manifest has the wrong exact type")
    if type(object_index) is not int or not 0 <= object_index < MAX_OBJECTS:
        raise LiveDecoderError("candidate graph object index is malformed")
    try:
        manifest_bytes = manifest.canonical_bytes_bounded(deadline)
    except (TypeError, ValueError) as exc:
        raise LiveDecoderError("candidate graph manifest is stale") from exc
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    functions = tuple(
        entry
        for entry in manifest.function_entries
        if entry.direct_scope or entry.indirect_allowed
    )
    if (
        not functions
        or any(type(entry) is not FunctionEntry for entry in functions)
        or any(entry.selected_root for entry in functions)
    ):
        raise LiveDecoderError("candidate graph lacks exact untrusted scopes")
    for index, entry in enumerate(functions):
        if index % 128 == 0:
            _check_deadline(deadline, "during candidate function validation")
        try:
            entry.__post_init__()
        except ValueError as exc:
            raise LiveDecoderError("candidate function entry is stale") from exc
    for left, right in zip(functions, functions[1:]):
        if right.address < left.end_rip:
            raise LiveDecoderError("candidate graph function scopes overlap")
    starts = tuple(entry.address for entry in functions)

    def owner(address: int, end_rip: int) -> FunctionEntry | None:
        index = bisect_right(starts, address) - 1
        if index < 0:
            return None
        entry = functions[index]
        return entry if entry.address <= address < end_rip <= entry.end_rip else None

    candidate_instructions: list[DecodedInstruction] = []
    instructions_by_function: dict[int, list[DecodedInstruction]] = {
        entry.address: [] for entry in functions
    }
    for index, instruction in enumerate(manifest.instructions):
        if index % 256 == 0:
            _check_deadline(deadline, "during candidate instruction extraction")
        if type(instruction) is not DecodedInstruction:
            raise LiveDecoderError("candidate instruction has the wrong exact type")
        try:
            instruction.__post_init__()
        except ValueError as exc:
            raise LiveDecoderError("candidate instruction is stale") from exc
        function = owner(instruction.address, instruction.end_rip)
        if function is not None:
            candidate_instructions.append(instruction)
            instructions_by_function[function.address].append(instruction)
    if not candidate_instructions:
        raise LiveDecoderError("candidate graph has no reachable instructions")

    spans: list[ExactSpan] = []

    def append_span(start: int, end: int) -> None:
        if len(spans) >= MAX_SPANS:
            raise LiveDecoderError("candidate decoder spans exceed hard capacity")
        spans.append(ExactSpan(start, end))

    for function_index, function in enumerate(functions):
        if function_index % 128 == 0:
            _check_deadline(deadline, "during candidate span extraction")
        rows = instructions_by_function[function.address]
        if not rows or rows[0].address != function.address:
            raise LiveDecoderError("candidate function entry is not decoded")
        span_start = rows[0].address
        span_end = rows[0].end_rip
        for instruction in rows[1:]:
            if instruction.address == span_end:
                span_end = instruction.end_rip
            else:
                append_span(span_start, span_end)
                span_start = instruction.address
                span_end = instruction.end_rip
        append_span(span_start, span_end)

    entries = tuple(
        ObjectRelativeLocation(object_index, entry.address)
        for entry in functions
    )
    indirect_site_rows: list[tuple[ObjectRelativeLocation, str]] = []
    for index, instruction in enumerate(candidate_instructions):
        if index % 256 == 0:
            _check_deadline(deadline, "during candidate indirect-site extraction")
        if instruction.terminator not in {"call_indirect", "jump_indirect"}:
            continue
        if len(indirect_site_rows) >= MAX_INDIRECT_SITES:
            raise LiveDecoderError("candidate indirect-site count exceeds capacity")
        indirect_site_rows.append((
            ObjectRelativeLocation(object_index, instruction.address),
            instruction.terminator,
        ))
    indirect_sites = tuple(indirect_site_rows)
    indirect_targets = tuple(
        ObjectRelativeLocation(object_index, address)
        for address in manifest.indirect_entry_rips
    )
    if (
        len(indirect_targets) > MAX_TOTAL_INDIRECT_TARGETS
        or not set(indirect_targets) <= set(entries)
    ):
        raise LiveDecoderError("candidate indirect graph exceeds exact scope")
    _check_deadline(deadline, "after candidate-graph extraction")
    return (
        tuple(spans),
        tuple(candidate_instructions),
        entries,
        indirect_sites,
        indirect_targets,
        manifest_sha256,
    )


def candidate_decoder_spans(
    manifest: DisassemblyManifest,
    *,
    deadline_monotonic: float | None = None,
) -> tuple[ExactSpan, ...]:
    """Return canonical exact spans for all reachable candidate instructions."""
    return _candidate_graph_components(
        manifest,
        0,
        deadline_monotonic=deadline_monotonic,
    )[0]


def _same_decoded_instruction(
    left: DecodedInstruction,
    right: ExactDecodedInstruction,
) -> bool:
    names = (
        "address",
        "raw_bytes",
        "mnemonic",
        "operands",
        "stack_delta",
        "terminator",
        "direct_target_rip",
        "target_scope",
        "byte_digest",
    )
    legacy_fallthrough = (
        left.end_rip if left.terminator == "none" else left.fallthrough_rip
    )
    return (
        type(legacy_fallthrough) is type(right.fallthrough_rip)
        and legacy_fallthrough == right.fallthrough_rip
        and all(
            type(getattr(left, name)) is type(getattr(right, name))
            and getattr(left, name) == getattr(right, name)
            for name in names
        )
    )


@dataclass(frozen=True, slots=True, init=False)
class CandidateDecoderGraph:
    """Held-manifest candidate graph independently matched to exact decoding."""

    object_index: int
    candidate_manifest_sha256: str
    graph_sha256: str
    decoder_result_sha256: str
    spans: tuple[ExactSpan, ...]
    entries: tuple[ObjectRelativeLocation, ...]
    indirect_sites: tuple[tuple[ObjectRelativeLocation, str], ...]
    indirect_targets: tuple[ObjectRelativeLocation, ...]
    instruction_count: int
    schema_version: int
    backend: str
    reachable_graph_complete: bool
    candidate_indirect_targets_bound: bool
    non_authoritative: bool
    _manifest: DisassemblyManifest = field(repr=False, compare=False)
    _decoded_result: ImmutableObjectDecodeResult = field(repr=False, compare=False)
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        manifest: DisassemblyManifest,
        decoded_result: ImmutableObjectDecodeResult,
        object_index: int,
        candidate_manifest_sha256: str,
        graph_sha256: str,
        decoder_result_sha256: str,
        spans: tuple[ExactSpan, ...],
        entries: tuple[ObjectRelativeLocation, ...],
        indirect_sites: tuple[tuple[ObjectRelativeLocation, str], ...],
        indirect_targets: tuple[ObjectRelativeLocation, ...],
        instruction_count: int,
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("CandidateDecoderGraph is minted by its builder")
        values = {
            "object_index": object_index,
            "candidate_manifest_sha256": candidate_manifest_sha256,
            "graph_sha256": graph_sha256,
            "decoder_result_sha256": decoder_result_sha256,
            "spans": spans,
            "entries": entries,
            "indirect_sites": indirect_sites,
            "indirect_targets": indirect_targets,
            "instruction_count": instruction_count,
        }
        for name, field_value in values.items():
            object.__setattr__(self, name, field_value)
        fixed = {
            "schema_version": CANDIDATE_GRAPH_SCHEMA_VERSION,
            "backend": CANDIDATE_GRAPH_BACKEND,
            "reachable_graph_complete": True,
            "candidate_indirect_targets_bound": True,
            "non_authoritative": True,
            "_manifest": manifest,
            "_decoded_result": decoded_result,
            "_provenance": token,
        }
        for name, value in fixed.items():
            object.__setattr__(self, name, value)

    def canonical_payload(
        self,
        deadline_monotonic: float | None = None,
    ) -> dict[str, object]:
        deadline = _validated_deadline(deadline_monotonic)
        _check_deadline(deadline, "before candidate graph validation")
        if (
            self._provenance is not _TOKEN
            or type(self._manifest) is not DisassemblyManifest
            or type(self._decoded_result) is not ImmutableObjectDecodeResult
            or type(self.object_index) is not int
            or not 0 <= self.object_index < MAX_OBJECTS
            or type(self.candidate_manifest_sha256) is not str
            or _SHA256_RE.fullmatch(self.candidate_manifest_sha256) is None
            or type(self.graph_sha256) is not str
            or _SHA256_RE.fullmatch(self.graph_sha256) is None
            or type(self.decoder_result_sha256) is not str
            or _SHA256_RE.fullmatch(self.decoder_result_sha256) is None
            or type(self.spans) is not tuple
            or not 0 < len(self.spans) <= MAX_SPANS
            or type(self.entries) is not tuple
            or not 0 < len(self.entries) <= MAX_SPANS
            or type(self.indirect_sites) is not tuple
            or len(self.indirect_sites) > MAX_INDIRECT_SITES
            or type(self.indirect_targets) is not tuple
            or len(self.indirect_targets) > MAX_TOTAL_INDIRECT_TARGETS
            or type(self.instruction_count) is not int
            or not 0 < self.instruction_count <= MAX_DECODED_INSTRUCTIONS
            or type(self.schema_version) is not int
            or self.schema_version != CANDIDATE_GRAPH_SCHEMA_VERSION
            or type(self.backend) is not str
            or self.backend != CANDIDATE_GRAPH_BACKEND
            or self.reachable_graph_complete is not True
            or self.candidate_indirect_targets_bound is not True
            or self.non_authoritative is not True
        ):
            raise LiveDecoderError("candidate graph provenance or flags are stale")
        try:
            for index, item in enumerate(self.spans):
                if index % 256 == 0:
                    _check_deadline(deadline, "during candidate span revalidation")
                if type(item) is not ExactSpan:
                    raise ValueError("candidate graph span has the wrong exact type")
                item.__post_init__()
            for index, item in enumerate(self.entries):
                if index % 256 == 0:
                    _check_deadline(deadline, "during candidate entry revalidation")
                if type(item) is not ObjectRelativeLocation:
                    raise ValueError("candidate graph entry has the wrong exact type")
                item.__post_init__()
            for index, row in enumerate(self.indirect_sites):
                if index % 256 == 0:
                    _check_deadline(deadline, "during candidate site revalidation")
                if (
                    type(row) is not tuple
                    or len(row) != 2
                    or type(row[0]) is not ObjectRelativeLocation
                    or type(row[1]) is not str
                    or row[1] not in {"call_indirect", "jump_indirect"}
                ):
                    raise ValueError("candidate graph site has the wrong exact shape")
                site = row[0]
                site.__post_init__()
            for index, item in enumerate(self.indirect_targets):
                if index % 256 == 0:
                    _check_deadline(deadline, "during candidate target revalidation")
                if type(item) is not ObjectRelativeLocation:
                    raise ValueError("candidate graph target has the wrong exact type")
                item.__post_init__()
        except ValueError as exc:
            raise LiveDecoderError("candidate graph public shape is stale") from exc
        result_bytes = self._decoded_result.canonical_bytes(deadline)
        components = _candidate_graph_components(
            self._manifest,
            self.object_index,
            deadline_monotonic=deadline,
        )
        (
            spans,
            instructions,
            entries,
            indirect_sites,
            indirect_targets,
            manifest_sha256,
        ) = components
        exact_manifest = self._decoded_result.manifest
        exact_by_address: dict[int, ExactDecodedInstruction] = {}
        for index, item in enumerate(exact_manifest.instructions):
            if index % 256 == 0:
                _check_deadline(deadline, "during exact instruction indexing")
            if item.address in exact_by_address:
                raise LiveDecoderError("exact candidate instruction is duplicated")
            exact_by_address[item.address] = item
        candidate_functions = tuple(
            entry
            for entry in self._manifest.function_entries
            if entry.direct_scope or entry.indirect_allowed
        )
        candidate_starts = tuple(entry.address for entry in candidate_functions)
        decoded_candidate_addresses: set[int] = set()
        for index, item in enumerate(exact_manifest.instructions):
            if index % 256 == 0:
                _check_deadline(deadline, "during exact candidate graph matching")
            owner_index = bisect_right(candidate_starts, item.address) - 1
            if owner_index < 0:
                continue
            owner = candidate_functions[owner_index]
            if owner.address <= item.address < item.end_rip <= owner.end_rip:
                decoded_candidate_addresses.add(item.address)
        expected_addresses: set[int] = set()
        instructions_match = True
        for index, instruction in enumerate(instructions):
            if index % 256 == 0:
                _check_deadline(deadline, "during candidate instruction matching")
            expected_addresses.add(instruction.address)
            exact = exact_by_address.get(instruction.address)
            if exact is None or not _same_decoded_instruction(instruction, exact):
                instructions_match = False
                break
        span_starts = {
            item.span.start_virtual_address for item in exact_manifest.decoded_spans
        }
        if (
            self._decoded_result.request.object_index != self.object_index
            or exact_manifest.image_sha256 != self._manifest.image_sha256
            or exact_manifest.elf_sha256 != self._manifest.elf_sha256
            or type(self._manifest.tool_versions)
            is not type(exact_manifest.tool_versions)
            or exact_manifest.tool_versions != self._manifest.tool_versions
            or not instructions_match
            or decoded_candidate_addresses != expected_addresses
            or not {item.virtual_address for item in entries} <= span_starts
        ):
            raise LiveDecoderError(
                "candidate graph differs from exact held-object decoding"
            )
        result_sha256 = hashlib.sha256(result_bytes).hexdigest()
        payload = {
            "backend": self.backend,
            "candidate_indirect_targets_bound": True,
            "candidate_manifest_sha256": manifest_sha256,
            "decoder_result_sha256": result_sha256,
            "entries": [item.canonical_payload() for item in entries],
            "indirect_sites": [
                [site.canonical_payload(), terminator]
                for site, terminator in indirect_sites
            ],
            "indirect_targets": [
                item.canonical_payload() for item in indirect_targets
            ],
            "instruction_count": len(instructions),
            "non_authoritative": True,
            "object_index": self.object_index,
            "reachable_graph_complete": True,
            "schema_version": self.schema_version,
            "spans": [
                [item.start_virtual_address, item.end_virtual_address]
                for item in spans
            ],
        }
        encoded = _canonical_json_bytes(
            payload,
            label="candidate decoder graph",
            deadline_monotonic=deadline,
        )
        if (
            self.candidate_manifest_sha256 != manifest_sha256
            or self.decoder_result_sha256 != result_sha256
            or self.spans != spans
            or self.entries != entries
            or self.indirect_sites != indirect_sites
            or self.indirect_targets != indirect_targets
            or self.instruction_count != len(instructions)
            or self.graph_sha256 != hashlib.sha256(encoded).hexdigest()
        ):
            raise LiveDecoderError("candidate graph binding is stale")
        _check_deadline(deadline, "after candidate graph validation")
        return payload

    def canonical_bytes(
        self,
        deadline_monotonic: float | None = None,
    ) -> bytes:
        return _canonical_json_bytes(
            self.canonical_payload(deadline_monotonic),
            label="candidate decoder graph",
            deadline_monotonic=deadline_monotonic,
        )

    def _validated_authority_components(
        self,
        deadline_monotonic: float | None = None,
    ) -> tuple[
        int,
        str,
        str,
        str,
        tuple[ObjectRelativeLocation, ...],
        tuple[tuple[ObjectRelativeLocation, str], ...],
        tuple[ObjectRelativeLocation, ...],
    ]:
        """Return only recomputed graph rows for downstream authority checks."""
        deadline = _validated_deadline(deadline_monotonic)
        payload = self.canonical_payload(deadline)
        encoded = _canonical_json_bytes(
            payload,
            label="candidate decoder graph authority",
            deadline_monotonic=deadline,
        )
        entry_payload = cast(list[list[int]], payload["entries"])
        site_payload = cast(list[list[object]], payload["indirect_sites"])
        target_payload = cast(list[list[int]], payload["indirect_targets"])
        entries_rows: list[ObjectRelativeLocation] = []
        for index, row in enumerate(entry_payload):
            if index % 256 == 0:
                _check_deadline(deadline, "during authority entry reconstruction")
            entries_rows.append(ObjectRelativeLocation(*row))
        site_rows: list[tuple[ObjectRelativeLocation, str]] = []
        for index, row in enumerate(site_payload):
            if index % 256 == 0:
                _check_deadline(deadline, "during authority site reconstruction")
            site_rows.append((
                ObjectRelativeLocation(*cast(list[int], row[0])),
                cast(str, row[1]),
            ))
        target_rows: list[ObjectRelativeLocation] = []
        for index, row in enumerate(target_payload):
            if index % 256 == 0:
                _check_deadline(deadline, "during authority target reconstruction")
            target_rows.append(ObjectRelativeLocation(*row))
        entries = tuple(entries_rows)
        indirect_sites = tuple(site_rows)
        indirect_targets = tuple(target_rows)
        return (
            self.object_index,
            hashlib.sha256(encoded).hexdigest(),
            cast(str, payload["candidate_manifest_sha256"]),
            cast(str, payload["decoder_result_sha256"]),
            entries,
            indirect_sites,
            indirect_targets,
        )


def build_candidate_decoder_graph(
    manifest: DisassemblyManifest,
    decoded_result: ImmutableObjectDecodeResult,
    *,
    object_index: int = 0,
    deadline_monotonic: float | None = None,
) -> CandidateDecoderGraph:
    """Bind one held recursive candidate manifest to exact held-byte decoding."""
    deadline = _validated_deadline(deadline_monotonic)
    if type(decoded_result) is not ImmutableObjectDecodeResult:
        raise LiveDecoderError("candidate decoder result has the wrong exact type")
    (
        spans,
        instructions,
        entries,
        indirect_sites,
        indirect_targets,
        manifest_sha256,
    ) = (
        _candidate_graph_components(
            manifest,
            object_index,
            deadline_monotonic=deadline,
        )
    )
    result_sha256 = hashlib.sha256(
        decoded_result.canonical_bytes(deadline)
    ).hexdigest()
    payload = {
        "backend": CANDIDATE_GRAPH_BACKEND,
        "candidate_indirect_targets_bound": True,
        "candidate_manifest_sha256": manifest_sha256,
        "decoder_result_sha256": result_sha256,
        "entries": [item.canonical_payload() for item in entries],
        "indirect_sites": [
            [site.canonical_payload(), terminator]
            for site, terminator in indirect_sites
        ],
        "indirect_targets": [item.canonical_payload() for item in indirect_targets],
        "instruction_count": len(instructions),
        "non_authoritative": True,
        "object_index": object_index,
        "reachable_graph_complete": True,
        "schema_version": CANDIDATE_GRAPH_SCHEMA_VERSION,
        "spans": [
            [item.start_virtual_address, item.end_virtual_address]
            for item in spans
        ],
    }
    encoded = _canonical_json_bytes(
        payload,
        label="candidate decoder graph",
        deadline_monotonic=deadline,
    )
    graph = CandidateDecoderGraph(
        _TOKEN,
        manifest=manifest,
        decoded_result=decoded_result,
        object_index=object_index,
        candidate_manifest_sha256=manifest_sha256,
        graph_sha256=hashlib.sha256(encoded).hexdigest(),
        decoder_result_sha256=result_sha256,
        spans=spans,
        entries=entries,
        indirect_sites=indirect_sites,
        indirect_targets=indirect_targets,
        instruction_count=len(instructions),
    )
    graph.canonical_bytes(deadline)
    return graph


def _object_tables(
    manifest: ObjectClosureManifest,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    return (
        tuple(item.canonical_path for item in manifest.objects),
        tuple(item.sha256 for item in manifest.objects),
        tuple(_ELF_TYPE_NAMES[item.elf_type] for item in manifest.objects),
    )


def _decoded_rows(
    manifest: ObjectClosureManifest,
    decoded_objects: tuple[ImmutableObjectDecodeResult, ...],
    *,
    include_graph: bool = False,
    deadline_monotonic: float | None = None,
) -> tuple[
    tuple[tuple[int, str], ...],
    tuple[DecoderSpan, ...],
    dict[ObjectRelativeLocation, str],
    frozenset[ObjectRelativeLocation],
    tuple[DecoderGraphInstruction, ...],
]:
    deadline = _validated_deadline(deadline_monotonic)
    _check_deadline(deadline, "before decoded-result validation")
    if type(include_graph) is not bool:
        raise LiveDecoderError("decoded graph selection must be exact bool")
    if (
        type(decoded_objects) is not tuple
        or not decoded_objects
        or len(decoded_objects) > len(manifest.objects)
        or any(type(item) is not ImmutableObjectDecodeResult for item in decoded_objects)
        or decoded_objects != tuple(
            sorted(decoded_objects, key=lambda item: item.request.object_index)
        )
        or len({item.request.object_index for item in decoded_objects})
        != len(decoded_objects)
    ):
        raise LiveDecoderError("decoded object results are not canonical and bounded")

    total_spans = 0
    total_instructions = 0
    total_indirect_sites = 0
    for result_index, result in enumerate(decoded_objects):
        if result_index % 8 == 0:
            _check_deadline(deadline, "during decoded-result preflight")
        decoded_manifest = result.manifest
        if (
            type(decoded_manifest) is not ExactSpanManifest
            or type(decoded_manifest.decoded_spans) is not tuple
        ):
            raise LiveDecoderError("decoded manifest shape is stale")
        total_spans += len(decoded_manifest.decoded_spans)
        if total_spans > MAX_SPANS:
            raise LiveDecoderError("decoder span count exceeds hard capacity")
        for span_index, decoded_span in enumerate(decoded_manifest.decoded_spans):
            if span_index % 64 == 0:
                _check_deadline(deadline, "during decoded-span preflight")
            if type(decoded_span.instructions) is not tuple:
                raise LiveDecoderError("decoded instruction table is stale")
            total_instructions += len(decoded_span.instructions)
            if total_instructions > MAX_DECODED_INSTRUCTIONS:
                raise LiveDecoderError(
                    "decoded instruction count exceeds hard capacity"
                )
            for instruction_index, instruction in enumerate(
                decoded_span.instructions
            ):
                if instruction_index % 256 == 0:
                    _check_deadline(
                        deadline, "during decoded-instruction preflight"
                    )
                if instruction.terminator in {"call_indirect", "jump_indirect"}:
                    total_indirect_sites += 1
                    if total_indirect_sites > MAX_INDIRECT_SITES:
                        raise LiveDecoderError(
                            "decoded indirect-site count exceeds hard capacity"
                        )

    result_digests: list[tuple[int, str]] = []
    spans: list[DecoderSpan] = []
    instructions: dict[ObjectRelativeLocation, str] = {}
    graph_instructions: list[DecoderGraphInstruction] = []
    entries: set[ObjectRelativeLocation] = set()
    materialized_spans = 0
    materialized_instructions = 0
    materialized_indirect_sites = 0
    for result_index, result in enumerate(decoded_objects):
        if result_index % 8 == 0:
            _check_deadline(deadline, "during decoded-result materialization")
        result_bytes = result.canonical_bytes(deadline)
        request = result.request
        if request.object_index >= len(manifest.objects):
            raise LiveDecoderError("decoded object index is outside closure")
        planned = manifest.objects[request.object_index]
        expected_type = _ELF_TYPE_NAMES.get(planned.elf_type)
        decoded_manifest = result.manifest
        if (
            request.canonical_path != planned.canonical_path
            or request.elf_sha256 != planned.sha256
            or request.elf_type != expected_type
            or decoded_manifest.image_sha256 != manifest.image_sha256
            or decoded_manifest.elf_sha256 != planned.sha256
            or decoded_manifest.elf_type != expected_type
        ):
            raise LiveDecoderError("decoded object identity differs from closure")
        decoded_segments = tuple(
            (
                item.virtual_address,
                item.memory_size,
                item.file_offset,
                item.file_size,
                item.alignment,
            )
            for item in decoded_manifest.executable_segments
        )
        planned_segments = tuple(
            (
                item.virtual_address,
                item.memory_size,
                item.file_offset,
                item.file_size,
                item.alignment,
            )
            for item in planned.executable_segments
        )
        if decoded_segments != planned_segments:
            raise LiveDecoderError("decoded executable segments differ from closure")
        manifest_sha256 = result.manifest_sha256
        result_digests.append(
            (request.object_index, hashlib.sha256(result_bytes).hexdigest())
        )
        for span_index, decoded_span in enumerate(decoded_manifest.decoded_spans):
            if span_index % 64 == 0:
                _check_deadline(deadline, "during decoded-span materialization")
            materialized_spans += 1
            if materialized_spans > MAX_SPANS:
                raise LiveDecoderError("decoder span count changed after preflight")
            location = ObjectRelativeLocation(
                request.object_index,
                decoded_span.span.start_virtual_address,
            )
            entries.add(location)
            spans.append(
                DecoderSpan(
                    location,
                    decoded_span.span.size,
                    decoded_span.raw_sha256,
                    manifest_sha256,
                )
            )
            for instruction_index, instruction in enumerate(
                decoded_span.instructions
            ):
                if instruction_index % 256 == 0:
                    _check_deadline(
                        deadline, "during decoded-instruction materialization"
                    )
                materialized_instructions += 1
                if materialized_instructions > MAX_DECODED_INSTRUCTIONS:
                    raise LiveDecoderError(
                        "decoded instruction count changed after preflight"
                    )
                if instruction.terminator in {"call_indirect", "jump_indirect"}:
                    materialized_indirect_sites += 1
                    if materialized_indirect_sites > MAX_INDIRECT_SITES:
                        raise LiveDecoderError(
                            "decoded indirect-site count changed after preflight"
                        )
                instruction_location = ObjectRelativeLocation(
                    request.object_index, instruction.address
                )
                if instruction_location in instructions:
                    raise LiveDecoderError("decoded instruction location is duplicated")
                instructions[instruction_location] = instruction.terminator
                if include_graph:
                    graph_instructions.append(
                        DecoderGraphInstruction(
                            instruction_location,
                            len(instruction.raw_bytes),
                            (
                                None
                                if instruction.rsp_transform is not None
                                or instruction.ssp_transform is not None
                                else instruction.stack_delta
                            ),
                            instruction.terminator,
                            (
                                None
                                if instruction.fallthrough_rip is None
                                else ObjectRelativeLocation(
                                    request.object_index,
                                    instruction.fallthrough_rip,
                                )
                            ),
                            (
                                None
                                if instruction.direct_target_rip is None
                                else ObjectRelativeLocation(
                                    request.object_index,
                                    instruction.direct_target_rip,
                                )
                            ),
                            instruction.byte_digest,
                            instruction.rsp_transform,
                            instruction.ssp_transform,
                        )
                    )
    canonical_spans = tuple(sorted(spans))
    if len(canonical_spans) > MAX_SPANS:
        raise LiveDecoderError("decoder span count exceeds hard capacity")
    for left, right in zip(canonical_spans, canonical_spans[1:]):
        if (
            left.location.object_index == right.location.object_index
            and right.location.virtual_address < left.end_virtual_address
        ):
            raise LiveDecoderError("object-relative decoder spans overlap")
    _check_deadline(deadline, "after decoded-result materialization")
    return (
        tuple(result_digests),
        canonical_spans,
        instructions,
        frozenset(entries),
        tuple(sorted(graph_instructions)),
    )


def _map_digest(
    *,
    object_paths: tuple[str, ...],
    object_sha256s: tuple[str, ...],
    object_elf_types: tuple[str, ...],
    decoded_object_result_sha256s: tuple[tuple[int, str], ...],
    decoder_spans: tuple[DecoderSpan, ...],
    deadline_monotonic: float | None = None,
) -> str:
    deadline = _validated_deadline(deadline_monotonic)
    _check_deadline(deadline, "before decoder-map payload construction")
    span_rows: list[dict[str, object]] = []
    for index, item in enumerate(decoder_spans):
        if index % 64 == 0:
            _check_deadline(deadline, "during decoder-map span construction")
        span_rows.append(item.canonical_payload())
    object_rows: list[dict[str, object]] = []
    for index, (path, sha256, elf_type) in enumerate(
        zip(object_paths, object_sha256s, object_elf_types, strict=True)
    ):
        if index % 8 == 0:
            _check_deadline(deadline, "during decoder-map object construction")
        object_rows.append(
            {
                "elf_type": elf_type,
                "index": index,
                "path": path,
                "sha256": sha256,
            }
        )
    payload = {
        "decoded_object_result_sha256s": [
            list(item) for item in decoded_object_result_sha256s
        ],
        "decoder_spans": span_rows,
        "objects": object_rows,
    }
    encoded = _canonical_json_bytes(
        payload,
        label="decoder map",
        deadline_monotonic=deadline,
    )
    _check_deadline(deadline, "before decoder-map digest")
    return hashlib.sha256(encoded).hexdigest()


def _complete_graph_components(
    object_manifest: ObjectClosureManifest,
    decoded_objects: tuple[ImmutableObjectDecodeResult, ...],
    indirect_site_rules: tuple[IndirectSiteRule, ...],
    root_entries: tuple[ObjectRelativeLocation, ...],
    *,
    root_authority_source_sha256: str,
    root_authority_sha256: str,
    candidate_graph: CandidateDecoderGraph | None,
    deadline_monotonic: float | None = None,
) -> tuple[
    dict[str, object],
    tuple[tuple[int, str], ...],
    tuple[DecoderSpan, ...],
    tuple[DecoderGraphInstruction, ...],
]:
    """Build one closed cross-object graph from exact held decoder results."""
    deadline = _validated_deadline(deadline_monotonic)
    _check_deadline(deadline, "before complete graph construction")
    if type(object_manifest) is not ObjectClosureManifest:
        raise LiveDecoderError("complete graph object manifest has wrong type")
    try:
        manifest_bytes = object_manifest.canonical_bytes()
    except (TypeError, ValueError) as exc:
        raise LiveDecoderError("complete graph object manifest is stale") from exc
    _check_deadline(deadline, "after complete graph object manifest")
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    if (
        type(root_entries) is not tuple
        or not 0 < len(root_entries) <= MAX_SPANS
        or any(type(item) is not ObjectRelativeLocation for item in root_entries)
        or root_entries != tuple(sorted(set(root_entries)))
    ):
        raise LiveDecoderError(
            "complete graph roots must be exact canonical locations"
        )
    root_authority_source_sha256 = _digest(
        root_authority_source_sha256,
        "complete graph root authority source",
    )
    root_authority_sha256 = _digest(
        root_authority_sha256,
        "complete graph root authority pin",
    )
    if root_authority_sha256 != derive_complete_graph_root_authority_pin(
        authority_source_sha256=root_authority_source_sha256,
        root_entries=root_entries,
    ):
        raise LiveDecoderError("complete graph root authority binding is stale")
    rules = _preflight_site_rule_capacity(
        indirect_site_rules,
        deadline_monotonic=deadline,
    )
    for index, rule in enumerate(rules):
        if index % 32 == 0:
            _check_deadline(deadline, "during complete graph rule validation")
        try:
            rule.__post_init__()
        except ValueError as exc:
            raise LiveDecoderError("complete graph site rule is stale") from exc
    if (
        rules != tuple(sorted(rules))
        or len({rule.site for rule in rules}) != len(rules)
    ):
        raise LiveDecoderError("complete graph site rules are not canonical")
    (
        result_rows,
        spans,
        _terminators,
        entries,
        graph_instructions,
    ) = _decoded_rows(
        object_manifest,
        decoded_objects,
        include_graph=True,
        deadline_monotonic=deadline,
    )
    expected_object_indexes = tuple(range(len(object_manifest.objects)))
    if tuple(index for index, _sha256 in result_rows) != expected_object_indexes:
        raise LiveDecoderError(
            "complete graph must decode every exact closure object"
        )
    object_paths, object_sha256s, object_elf_types = _object_tables(
        object_manifest
    )
    decoder_map_sha256 = _map_digest(
        object_paths=object_paths,
        object_sha256s=object_sha256s,
        object_elf_types=object_elf_types,
        decoded_object_result_sha256s=result_rows,
        decoder_spans=spans,
        deadline_monotonic=deadline,
    )
    node_by_location: dict[
        ObjectRelativeLocation,
        DecoderGraphInstruction,
    ] = {}
    for index, instruction in enumerate(graph_instructions):
        if index % 256 == 0:
            _check_deadline(deadline, "during complete graph node indexing")
        try:
            instruction.__post_init__()
        except ValueError as exc:
            raise LiveDecoderError("complete graph instruction is stale") from exc
        if instruction.location in node_by_location:
            raise LiveDecoderError("complete graph instruction is duplicated")
        node_by_location[instruction.location] = instruction
    if not set(root_entries) <= entries or not set(root_entries) <= set(
        node_by_location
    ):
        raise LiveDecoderError("complete graph root is not an exact span entry")
    rule_by_site = {rule.site: rule for rule in rules}
    indirect_nodes = {
        instruction.location: instruction.terminator
        for instruction in graph_instructions
        if instruction.terminator in {"call_indirect", "jump_indirect"}
    }
    if (
        set(rule_by_site) != set(indirect_nodes)
        or any(
            rule_by_site[site].terminator != terminator
            for site, terminator in indirect_nodes.items()
        )
    ):
        raise LiveDecoderError(
            "complete graph needs one exact rule per indirect node"
        )
    for index, rule in enumerate(rules):
        if index % 32 == 0:
            _check_deadline(deadline, "during complete graph target validation")
        if any(
            target not in entries or target not in node_by_location
            for target in rule.allowed_targets
        ):
            raise LiveDecoderError(
                "complete graph indirect target is not a decoded entry"
            )

    candidate_sha256: str | None = None
    candidate_manifest_sha256: str | None = None
    if candidate_graph is not None:
        if type(candidate_graph) is not CandidateDecoderGraph:
            raise LiveDecoderError("complete graph candidate binding has wrong type")
        candidate_payload = candidate_graph.canonical_payload(deadline)
        candidate_authority = candidate_graph._validated_authority_components(
            deadline
        )
        (
            candidate_object_index,
            candidate_sha256,
            candidate_manifest_sha256,
            candidate_result_sha256,
            candidate_entries,
            candidate_sites,
            candidate_targets,
        ) = candidate_authority
        if (
            (candidate_object_index, candidate_result_sha256) not in result_rows
            or not set(candidate_entries) <= set(node_by_location)
            or not set(candidate_targets) <= set(node_by_location)
            or any(
                site not in rule_by_site
                or rule_by_site[site].terminator != terminator
                for site, terminator in candidate_sites
            )
        ):
            raise LiveDecoderError(
                "complete graph does not contain the exact candidate graph"
            )
        candidate_target_set = set(candidate_targets)
        for site, _terminator in candidate_sites:
            rule = rule_by_site[site]
            if (
                rule.authority_kind != "independent_candidate"
                or not set(rule.allowed_targets) <= candidate_target_set
            ):
                raise LiveDecoderError(
                    "complete graph candidate site authority is not exact"
                )
        candidate_spans = tuple(
            ExactSpan(cast(list[int], row)[0], cast(list[int], row)[1])
            for row in cast(list[list[int]], candidate_payload["spans"])
        )
        full_candidate_spans = tuple(
            span
            for span in spans
            if span.location.object_index == candidate_object_index
        )
        full_index = 0
        for index, candidate_span in enumerate(candidate_spans):
            if index % 256 == 0:
                _check_deadline(deadline, "during candidate span containment")
            while (
                full_index < len(full_candidate_spans)
                and full_candidate_spans[full_index].end_virtual_address
                <= candidate_span.start_virtual_address
            ):
                full_index += 1
            if full_index >= len(full_candidate_spans):
                raise LiveDecoderError(
                    "complete graph omits an exact candidate decoder span"
                )
            full_span = full_candidate_spans[full_index]
            if not (
                full_span.location.virtual_address
                <= candidate_span.start_virtual_address
                < candidate_span.end_virtual_address
                <= full_span.end_virtual_address
            ):
                raise LiveDecoderError(
                    "complete graph omits an exact candidate decoder span"
                )
        candidate_node_count = 0
        candidate_span_index = 0
        for index, instruction in enumerate(graph_instructions):
            if index % 256 == 0:
                _check_deadline(deadline, "during candidate node counting")
            if instruction.location.object_index != candidate_object_index:
                continue
            while (
                candidate_span_index < len(candidate_spans)
                and candidate_spans[candidate_span_index].end_virtual_address
                <= instruction.location.virtual_address
            ):
                candidate_span_index += 1
            if candidate_span_index >= len(candidate_spans):
                break
            candidate_span = candidate_spans[candidate_span_index]
            if (
                candidate_span.start_virtual_address
                <= instruction.location.virtual_address
                < instruction.end_virtual_address
                <= candidate_span.end_virtual_address
            ):
                candidate_node_count += 1
        if candidate_node_count != candidate_graph.instruction_count:
            raise LiveDecoderError(
                "complete graph candidate instruction count is stale"
            )

    rule_sha256_rows: list[str] = []
    for index, rule in enumerate(rules):
        if index % 32 == 0:
            _check_deadline(deadline, "during complete graph rule hashing")
        rule_sha256_rows.append(rule.digest())
    rule_sha256s = tuple(rule_sha256_rows)
    forbidden_authority = {
        manifest_sha256,
        decoder_map_sha256,
        *object_sha256s,
        *(sha256 for _index, sha256 in result_rows),
        *(span.decode_manifest_sha256 for span in spans),
        *(span.raw_sha256 for span in spans),
        *rule_sha256s,
    }
    if candidate_sha256 is not None:
        forbidden_authority.add(candidate_sha256)
    if candidate_manifest_sha256 is not None:
        forbidden_authority.add(candidate_manifest_sha256)
    authority_pins = tuple(rule.authority_pin_sha256 for rule in rules)
    authority_sources = tuple(rule.authority_source_sha256 for rule in rules)
    if (
        root_authority_source_sha256 in forbidden_authority
        or root_authority_sha256 in forbidden_authority
        or root_authority_source_sha256 in authority_pins
        or root_authority_source_sha256 in authority_sources
        or root_authority_sha256 in authority_pins
        or root_authority_sha256 in authority_sources
        or len(set(authority_pins)) != len(authority_pins)
        or set(authority_pins) & forbidden_authority
        or set(authority_sources) & forbidden_authority
    ):
        raise LiveDecoderError(
            "complete graph authority is decoder-derived or reused"
        )

    pending = deque(root_entries)
    reached: set[ObjectRelativeLocation] = set()
    while pending:
        if len(reached) % 256 == 0:
            _check_deadline(deadline, "during complete graph traversal")
        location = pending.popleft()
        if location in reached:
            continue
        instruction = node_by_location.get(location)
        if instruction is None:
            raise LiveDecoderError("complete graph successor lacks exact decode")
        reached.add(location)
        successors: list[ObjectRelativeLocation] = []
        if instruction.fallthrough is not None:
            successors.append(instruction.fallthrough)
        if instruction.direct_target is not None:
            successors.append(instruction.direct_target)
        if instruction.terminator in {"call_indirect", "jump_indirect"}:
            successors.extend(rule_by_site[location].allowed_targets)
        for successor in successors:
            if successor not in node_by_location:
                raise LiveDecoderError(
                    "complete graph successor leaves decoded authority"
                )
            if successor not in reached:
                pending.append(successor)
    _check_deadline(deadline, "before complete graph reachability comparison")
    if reached != set(node_by_location):
        raise LiveDecoderError(
            "complete graph contains unreachable decoded authority"
        )

    instruction_rows: list[dict[str, object]] = []
    dynamic_stack_effect_count = sum(
        instruction.rsp_transform is not None
        or instruction.ssp_transform is not None
        for instruction in graph_instructions
    )
    schema_version = (
        COMPLETE_GRAPH_DYNAMIC_SCHEMA_VERSION
        if dynamic_stack_effect_count
        else COMPLETE_GRAPH_SCHEMA_VERSION
    )
    backend = (
        COMPLETE_GRAPH_DYNAMIC_BACKEND
        if dynamic_stack_effect_count
        else COMPLETE_GRAPH_BACKEND
    )
    for index, instruction in enumerate(graph_instructions):
        if index % 256 == 0:
            _check_deadline(deadline, "during complete graph payload construction")
        instruction_rows.append(instruction.canonical_payload())
    payload = {
        "backend": backend,
        "candidate_graph_sha256": candidate_sha256,
        "candidate_manifest_sha256": candidate_manifest_sha256,
        "complete_decoder_graph": True,
        "decoded_object_result_sha256s": [list(row) for row in result_rows],
        "decoder_map_sha256": decoder_map_sha256,
        "indirect_site_rule_sha256s": list(rule_sha256s),
        "indirect_site_count": len(rules),
        "instruction_count": len(graph_instructions),
        "instructions": instruction_rows,
        "live_collector_provenance_bound": False,
        "non_authoritative": True,
        "object_manifest_sha256": manifest_sha256,
        "root_authority_source_sha256": root_authority_source_sha256,
        "root_authority_sha256": root_authority_sha256,
        "root_entries": [entry.canonical_payload() for entry in root_entries],
        "rollout_authority": False,
        "schema_version": schema_version,
        "verifier_authority": False,
    }
    if dynamic_stack_effect_count:
        payload["dynamic_stack_effect_count"] = dynamic_stack_effect_count
    _check_deadline(deadline, "after complete graph construction")
    return payload, result_rows, spans, graph_instructions


@dataclass(frozen=True, slots=True, init=False)
class CompleteDecoderGraph:
    """Closed held-byte graph over every decoded closure object."""

    graph_sha256: str
    object_manifest_sha256: str
    decoder_map_sha256: str
    root_authority_source_sha256: str
    root_authority_sha256: str
    candidate_graph_sha256: str | None
    candidate_manifest_sha256: str | None
    root_entries: tuple[ObjectRelativeLocation, ...]
    instruction_count: int
    indirect_site_count: int
    dynamic_stack_effect_count: int
    schema_version: int
    backend: str
    complete_decoder_graph: bool
    live_collector_provenance_bound: bool
    non_authoritative: bool
    verifier_authority: bool
    rollout_authority: bool
    _object_manifest: ObjectClosureManifest = field(repr=False, compare=False)
    _decoded_objects: tuple[ImmutableObjectDecodeResult, ...] = field(
        repr=False,
        compare=False,
    )
    _indirect_site_rules: tuple[IndirectSiteRule, ...] = field(
        repr=False,
        compare=False,
    )
    _candidate_graph: CandidateDecoderGraph | None = field(
        repr=False,
        compare=False,
    )
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        object_manifest: ObjectClosureManifest,
        decoded_objects: tuple[ImmutableObjectDecodeResult, ...],
        indirect_site_rules: tuple[IndirectSiteRule, ...],
        candidate_graph: CandidateDecoderGraph | None,
        graph_sha256: str,
        object_manifest_sha256: str,
        decoder_map_sha256: str,
        root_authority_source_sha256: str,
        root_authority_sha256: str,
        candidate_graph_sha256: str | None,
        candidate_manifest_sha256: str | None,
        root_entries: tuple[ObjectRelativeLocation, ...],
        instruction_count: int,
        indirect_site_count: int,
        dynamic_stack_effect_count: int,
        schema_version: int,
        backend: str,
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("CompleteDecoderGraph is minted by its builder")
        values = {
            "graph_sha256": graph_sha256,
            "object_manifest_sha256": object_manifest_sha256,
            "decoder_map_sha256": decoder_map_sha256,
            "root_authority_source_sha256": root_authority_source_sha256,
            "root_authority_sha256": root_authority_sha256,
            "candidate_graph_sha256": candidate_graph_sha256,
            "candidate_manifest_sha256": candidate_manifest_sha256,
            "root_entries": root_entries,
            "instruction_count": instruction_count,
            "indirect_site_count": indirect_site_count,
            "dynamic_stack_effect_count": dynamic_stack_effect_count,
            "schema_version": schema_version,
            "backend": backend,
            "complete_decoder_graph": True,
            "live_collector_provenance_bound": False,
            "non_authoritative": True,
            "verifier_authority": False,
            "rollout_authority": False,
            "_object_manifest": object_manifest,
            "_decoded_objects": decoded_objects,
            "_indirect_site_rules": indirect_site_rules,
            "_candidate_graph": candidate_graph,
            "_provenance": token,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)

    def canonical_payload(
        self,
        deadline_monotonic: float | None = None,
    ) -> dict[str, object]:
        deadline = _validated_deadline(deadline_monotonic)
        _check_deadline(deadline, "before complete graph validation")
        if (
            self._provenance is not _TOKEN
            or type(self._object_manifest) is not ObjectClosureManifest
            or type(self._decoded_objects) is not tuple
            or type(self._indirect_site_rules) is not tuple
            or (
                self._candidate_graph is not None
                and type(self._candidate_graph) is not CandidateDecoderGraph
            )
            or type(self.graph_sha256) is not str
            or _SHA256_RE.fullmatch(self.graph_sha256) is None
            or type(self.object_manifest_sha256) is not str
            or _SHA256_RE.fullmatch(self.object_manifest_sha256) is None
            or type(self.decoder_map_sha256) is not str
            or _SHA256_RE.fullmatch(self.decoder_map_sha256) is None
            or type(self.root_authority_sha256) is not str
            or _SHA256_RE.fullmatch(self.root_authority_sha256) is None
            or type(self.root_authority_source_sha256) is not str
            or _SHA256_RE.fullmatch(self.root_authority_source_sha256) is None
            or type(self.root_entries) is not tuple
            or not 0 < len(self.root_entries) <= MAX_SPANS
            or any(
                type(item) is not ObjectRelativeLocation
                for item in self.root_entries
            )
            or type(self.instruction_count) is not int
            or not 0 < self.instruction_count <= MAX_DECODED_INSTRUCTIONS
            or type(self.indirect_site_count) is not int
            or not 0 <= self.indirect_site_count <= MAX_INDIRECT_SITES
            or type(self.dynamic_stack_effect_count) is not int
            or not 0 <= self.dynamic_stack_effect_count
            <= self.instruction_count
            or type(self.schema_version) is not int
            or type(self.backend) is not str
            or (self.schema_version, self.backend) not in {
                (COMPLETE_GRAPH_SCHEMA_VERSION, COMPLETE_GRAPH_BACKEND),
                (
                    COMPLETE_GRAPH_DYNAMIC_SCHEMA_VERSION,
                    COMPLETE_GRAPH_DYNAMIC_BACKEND,
                ),
            }
            or (self.schema_version == COMPLETE_GRAPH_SCHEMA_VERSION)
            is not (self.dynamic_stack_effect_count == 0)
            or self.complete_decoder_graph is not True
            or self.live_collector_provenance_bound is not False
            or self.non_authoritative is not True
            or self.verifier_authority is not False
            or self.rollout_authority is not False
        ):
            raise LiveDecoderError("complete graph provenance or flags are stale")
        payload, _result_rows, _spans, instructions = _complete_graph_components(
            self._object_manifest,
            self._decoded_objects,
            self._indirect_site_rules,
            self.root_entries,
            root_authority_source_sha256=(
                self.root_authority_source_sha256
            ),
            root_authority_sha256=self.root_authority_sha256,
            candidate_graph=self._candidate_graph,
            deadline_monotonic=deadline,
        )
        encoded = _canonical_json_bytes(
            payload,
            label="complete decoder graph",
            deadline_monotonic=deadline,
        )
        expected_candidate_sha = cast(str | None, payload["candidate_graph_sha256"])
        expected_candidate_manifest = cast(
            str | None,
            payload["candidate_manifest_sha256"],
        )
        if (
            self.object_manifest_sha256 != payload["object_manifest_sha256"]
            or self.decoder_map_sha256 != payload["decoder_map_sha256"]
            or self.candidate_graph_sha256 != expected_candidate_sha
            or self.candidate_manifest_sha256 != expected_candidate_manifest
            or self.instruction_count != len(instructions)
            or self.dynamic_stack_effect_count
            != cast(int, payload.get("dynamic_stack_effect_count", 0))
            or self.schema_version != payload["schema_version"]
            or self.backend != payload["backend"]
            or self.indirect_site_count
            != cast(int, payload["indirect_site_count"])
            or self.graph_sha256 != hashlib.sha256(encoded).hexdigest()
        ):
            raise LiveDecoderError("complete graph binding is stale")
        _check_deadline(deadline, "after complete graph validation")
        return payload

    def canonical_bytes(
        self,
        deadline_monotonic: float | None = None,
    ) -> bytes:
        return _canonical_json_bytes(
            self.canonical_payload(deadline_monotonic),
            label="complete decoder graph",
            deadline_monotonic=deadline_monotonic,
        )

    def _validated_instructions(
        self,
        deadline_monotonic: float | None = None,
    ) -> tuple[DecoderGraphInstruction, ...]:
        """Reconstruct only recomputed graph nodes for runtime binding."""
        deadline = _validated_deadline(deadline_monotonic)
        payload = self.canonical_payload(deadline)
        rows = payload.get("instructions")
        if type(rows) is not list or len(rows) != self.instruction_count:
            raise LiveDecoderError("complete graph instruction payload is stale")

        def location(value: object) -> ObjectRelativeLocation | None:
            if value is None:
                return None
            if (
                type(value) is not list
                or len(value) != 2
                or type(value[0]) is not int
                or type(value[1]) is not int
            ):
                raise LiveDecoderError(
                    "complete graph instruction location is stale"
                )
            return ObjectRelativeLocation(value[0], value[1])

        def rsp_transform(
            value: object,
        ) -> (
            ExactRspTransform
            | ExactRegisterRspTransform
            | ExactDynamicRspTransform
        ):
            if type(value) is not dict:
                raise ValueError("RSP transform payload must be one object")
            keys = set(value)
            if keys == {"alignment", "kind", "post_add", "pre_add"}:
                return ExactRspTransform(
                    cast(str, value["kind"]),
                    cast(int, value["pre_add"]),
                    cast(int, value["alignment"]),
                    cast(int, value["post_add"]),
                )
            if keys == {
                "alignment",
                "kind",
                "post_add",
                "pre_add",
                "source_register",
            }:
                transform = ExactRegisterRspTransform(
                    cast(str, value["source_register"]),
                    cast(int, value["pre_add"]),
                    cast(int, value["alignment"]),
                    cast(int, value["post_add"]),
                )
                if value["kind"] != transform.kind:
                    raise ValueError("register RSP transform kind is stale")
                return transform
            if keys == {"displacement", "kind", "source_register"}:
                return ExactDynamicRspTransform(
                    cast(str, value["kind"]),
                    cast(str, value["source_register"]),
                    cast(int, value["displacement"]),
                )
            raise ValueError("RSP transform payload is stale")

        def ssp_transform(value: object) -> ExactSspTransform:
            if type(value) is not dict or set(value) != {"kind", "register"}:
                raise ValueError("SSP transform payload is stale")
            return ExactSspTransform(
                cast(str, value["kind"]),
                cast(str, value["register"]),
            )

        instructions: list[DecoderGraphInstruction] = []
        dynamic_count = 0
        for index, row in enumerate(rows):
            if index % 256 == 0:
                _check_deadline(
                    deadline,
                    "during complete graph instruction reconstruction",
                )
            fixed_keys = {
                "byte_digest",
                "direct_target",
                "fallthrough",
                "location",
                "size",
                "stack_delta",
                "terminator",
            }
            if type(row) is not dict:
                raise LiveDecoderError(
                    "complete graph instruction payload is stale"
                )
            keys = set(row)
            transform_key = None
            if keys == fixed_keys:
                pass
            elif (
                self.schema_version == COMPLETE_GRAPH_DYNAMIC_SCHEMA_VERSION
                and keys == fixed_keys | {"rsp_transform"}
            ):
                transform_key = "rsp_transform"
            elif (
                self.schema_version == COMPLETE_GRAPH_DYNAMIC_SCHEMA_VERSION
                and keys == fixed_keys | {"ssp_transform"}
            ):
                transform_key = "ssp_transform"
            else:
                raise LiveDecoderError(
                    "complete graph instruction payload is stale"
                )

            exact_location = location(row["location"])
            if exact_location is None:
                raise LiveDecoderError(
                    "complete graph instruction location is absent"
                )
            try:
                exact_rsp_transform = (
                    rsp_transform(row["rsp_transform"])
                    if transform_key == "rsp_transform"
                    else None
                )
                exact_ssp_transform = (
                    ssp_transform(row["ssp_transform"])
                    if transform_key == "ssp_transform"
                    else None
                )
                instruction = DecoderGraphInstruction(
                    exact_location,
                    cast(int, row["size"]),
                    cast(int | None, row["stack_delta"]),
                    cast(str, row["terminator"]),
                    location(row["fallthrough"]),
                    location(row["direct_target"]),
                    cast(str, row["byte_digest"]),
                    exact_rsp_transform,
                    exact_ssp_transform,
                )
            except (TypeError, ValueError) as exc:
                raise LiveDecoderError(
                    "complete graph instruction payload is stale"
                ) from exc
            instructions.append(instruction)
            dynamic_count += int(transform_key is not None)
        if dynamic_count != self.dynamic_stack_effect_count:
            raise LiveDecoderError(
                "complete graph dynamic-effect count is stale"
            )
        canonical = tuple(instructions)
        _check_deadline(
            deadline,
            "before complete graph instruction order validation",
        )
        for index in range(1, len(canonical)):
            if index % 256 == 0:
                _check_deadline(
                    deadline,
                    "during complete graph instruction order validation",
                )
            if canonical[index] < canonical[index - 1]:
                raise LiveDecoderError(
                    "complete graph instruction payload is not canonical"
                )
        _check_deadline(deadline, "after complete graph instruction reconstruction")
        return canonical

    def _validated_authority_components(
        self,
        deadline_monotonic: float | None = None,
    ) -> tuple[
        str,
        str,
        str,
        str,
        str,
        str | None,
        tuple[ObjectRelativeLocation, ...],
        tuple[str, ...],
    ]:
        deadline = _validated_deadline(deadline_monotonic)
        payload = self.canonical_payload(deadline)
        encoded = _canonical_json_bytes(
            payload,
            label="complete decoder graph authority",
            deadline_monotonic=deadline,
        )
        roots = tuple(
            ObjectRelativeLocation(*row)
            for row in cast(list[list[int]], payload["root_entries"])
        )
        rule_digests = tuple(
            cast(list[str], payload["indirect_site_rule_sha256s"])
        )
        return (
            hashlib.sha256(encoded).hexdigest(),
            cast(str, payload["object_manifest_sha256"]),
            cast(str, payload["decoder_map_sha256"]),
            cast(str, payload["root_authority_source_sha256"]),
            cast(str, payload["root_authority_sha256"]),
            cast(str | None, payload["candidate_graph_sha256"]),
            roots,
            rule_digests,
        )

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("CompleteDecoderGraph cannot be serialized as authority")


def build_complete_decoder_graph(
    object_manifest: ObjectClosureManifest,
    decoded_objects: tuple[ImmutableObjectDecodeResult, ...],
    indirect_site_rules: tuple[IndirectSiteRule, ...],
    root_entries: tuple[ObjectRelativeLocation, ...],
    *,
    root_authority_source_sha256: str,
    root_authority_sha256: str,
    candidate_graph: CandidateDecoderGraph | None = None,
    deadline_monotonic: float | None = None,
) -> CompleteDecoderGraph:
    """Mint a closed cross-object graph; grants no live collector authority."""
    deadline = _validated_deadline(deadline_monotonic)
    payload, _result_rows, _spans, instructions = _complete_graph_components(
        object_manifest,
        decoded_objects,
        indirect_site_rules,
        root_entries,
        root_authority_source_sha256=root_authority_source_sha256,
        root_authority_sha256=root_authority_sha256,
        candidate_graph=candidate_graph,
        deadline_monotonic=deadline,
    )
    encoded = _canonical_json_bytes(
        payload,
        label="complete decoder graph",
        deadline_monotonic=deadline,
    )
    graph = CompleteDecoderGraph(
        _TOKEN,
        object_manifest=object_manifest,
        decoded_objects=decoded_objects,
        indirect_site_rules=indirect_site_rules,
        candidate_graph=candidate_graph,
        graph_sha256=hashlib.sha256(encoded).hexdigest(),
        object_manifest_sha256=cast(str, payload["object_manifest_sha256"]),
        decoder_map_sha256=cast(str, payload["decoder_map_sha256"]),
        root_authority_source_sha256=root_authority_source_sha256,
        root_authority_sha256=root_authority_sha256,
        candidate_graph_sha256=cast(
            str | None,
            payload["candidate_graph_sha256"],
        ),
        candidate_manifest_sha256=cast(
            str | None,
            payload["candidate_manifest_sha256"],
        ),
        root_entries=root_entries,
        instruction_count=len(instructions),
        indirect_site_count=cast(int, payload["indirect_site_count"]),
        dynamic_stack_effect_count=cast(
            int, payload.get("dynamic_stack_effect_count", 0)
        ),
        schema_version=cast(int, payload["schema_version"]),
        backend=cast(str, payload["backend"]),
    )
    graph.canonical_bytes(deadline)
    _check_deadline(deadline, "after complete graph mint")
    return graph


def _complete_graph_inventory_components(
    object_manifest: ObjectClosureManifest,
    decoded_objects: tuple[ImmutableObjectDecodeResult, ...],
    indirect_site_rules: tuple[IndirectSiteRule, ...],
    root_entries: tuple[ObjectRelativeLocation, ...],
    *,
    root_authority_source_sha256: str,
    root_authority_sha256: str,
    forbidden_authority_source_sha256s: tuple[str, ...],
    candidate_graph: CandidateDecoderGraph | None,
    deadline_monotonic: float | None,
    _bound_graph: CompleteDecoderGraph | None = None,
) -> tuple[dict[str, object], CompleteDecoderGraph | None]:
    """Inventory bounded held inputs without manufacturing closure authority."""
    deadline = _validated_deadline(deadline_monotonic)
    _check_deadline(deadline, "before complete graph input inventory")
    if type(object_manifest) is not ObjectClosureManifest:
        raise LiveDecoderError("complete graph inventory manifest has wrong type")
    try:
        manifest_sha256 = hashlib.sha256(
            object_manifest.canonical_bytes()
        ).hexdigest()
    except (TypeError, ValueError) as exc:
        raise LiveDecoderError("complete graph inventory manifest is stale") from exc
    if (
        type(root_entries) is not tuple
        or not 0 < len(root_entries) <= MAX_SPANS
        or any(type(item) is not ObjectRelativeLocation for item in root_entries)
        or root_entries != tuple(sorted(set(root_entries)))
    ):
        raise LiveDecoderError("complete graph inventory roots are not canonical")
    root_authority_source_sha256 = _digest(
        root_authority_source_sha256,
        "complete graph inventory root authority source",
    )
    root_authority_sha256 = _digest(
        root_authority_sha256,
        "complete graph inventory root authority pin",
    )
    if root_authority_sha256 != derive_complete_graph_root_authority_pin(
        authority_source_sha256=root_authority_source_sha256,
        root_entries=root_entries,
    ):
        raise LiveDecoderError(
            "complete graph inventory root authority binding is stale"
        )
    if (
        type(forbidden_authority_source_sha256s) is not tuple
        or not forbidden_authority_source_sha256s
        or len(forbidden_authority_source_sha256s) > MAX_SPANS
        or any(
            type(value) is not str
            for value in forbidden_authority_source_sha256s
        )
        or forbidden_authority_source_sha256s
        != tuple(sorted(set(forbidden_authority_source_sha256s)))
    ):
        raise LiveDecoderError(
            "complete graph inventory forbidden authority sources are not canonical"
        )
    forbidden_supplied_authority = {
        _digest(value, "complete graph inventory forbidden authority source")
        for value in forbidden_authority_source_sha256s
    }
    if type(indirect_site_rules) is not tuple:
        raise LiveDecoderError(
            "complete graph inventory site rules have wrong type"
        )
    if indirect_site_rules == ():
        rules: tuple[IndirectSiteRule, ...] = ()
    else:
        rules = _preflight_site_rule_capacity(
            indirect_site_rules, deadline_monotonic=deadline
        )
    for index, rule in enumerate(rules):
        if index % 32 == 0:
            _check_deadline(deadline, "during complete graph inventory rules")
        try:
            rule.__post_init__()
        except ValueError as exc:
            raise LiveDecoderError(
                "complete graph inventory site rule is stale"
            ) from exc
    if (
        rules != tuple(sorted(rules))
        or len({rule.site for rule in rules}) != len(rules)
    ):
        raise LiveDecoderError(
            "complete graph inventory site rules are not canonical"
        )
    if type(decoded_objects) is not tuple:
        raise LiveDecoderError(
            "complete graph inventory decoded objects have wrong type"
        )
    if decoded_objects == ():
        result_rows = ()
        spans = ()
        entries: frozenset[ObjectRelativeLocation] = frozenset()
        instructions = ()
    else:
        result_rows, spans, _terminators, entries, instructions = _decoded_rows(
            object_manifest,
            decoded_objects,
            include_graph=True,
            deadline_monotonic=deadline,
        )
    node_by_location = {row.location: row for row in instructions}
    if len(node_by_location) != len(instructions):  # pragma: no cover
        raise LiveDecoderError("complete graph inventory instruction is duplicated")
    rule_by_site = {rule.site: rule for rule in rules}
    indirect_nodes = {
        row.location: row.terminator
        for row in instructions
        if row.terminator in {"call_indirect", "jump_indirect"}
    }
    missing_objects = tuple(sorted(
        set(range(len(object_manifest.objects)))
        - {index for index, _sha256 in result_rows}
    ))
    missing_roots_set = {
        entry
        for entry in root_entries
        if entry not in entries or entry not in node_by_location
    }
    missing_rule_sites = tuple(sorted(set(indirect_nodes) - set(rule_by_site)))
    extra_rule_sites = tuple(sorted(set(rule_by_site) - set(indirect_nodes)))
    wrong_rule_sites = tuple(sorted(
        (site, rule_by_site[site].terminator, indirect_nodes[site])
        for site in set(rule_by_site) & set(indirect_nodes)
        if rule_by_site[site].terminator != indirect_nodes[site]
    ))
    bad_indirect_targets = tuple(sorted(
        (rule.site, target)
        for rule in rules
        for target in rule.allowed_targets
        if target not in entries or target not in node_by_location
    ))
    missing_direct = tuple(sorted(
        (row.location, row.direct_target)
        for row in instructions
        if row.direct_target is not None
        and row.direct_target not in node_by_location
    ))
    missing_fallthrough = tuple(sorted(
        (row.location, row.fallthrough)
        for row in instructions
        if row.fallthrough is not None
        and row.fallthrough not in node_by_location
    ))
    unreachable_instructions: tuple[ObjectRelativeLocation, ...] = ()
    if not (
        missing_objects
        or missing_rule_sites
        or extra_rule_sites
        or wrong_rule_sites
        or bad_indirect_targets
        or missing_direct
        or missing_fallthrough
    ):
        pending = deque(root_entries)
        reached: set[ObjectRelativeLocation] = set()
        while pending:
            if len(reached) % 256 == 0:
                _check_deadline(
                    deadline, "during complete graph inventory traversal"
                )
            location = pending.popleft()
            if location in reached or location not in node_by_location:
                continue
            reached.add(location)
            instruction = node_by_location[location]
            successors = tuple(
                successor
                for successor in (
                    instruction.fallthrough,
                    instruction.direct_target,
                )
                if successor is not None
            )
            if instruction.terminator in {"call_indirect", "jump_indirect"}:
                successors += rule_by_site[location].allowed_targets
            pending.extend(successor for successor in successors if successor not in reached)
        if reached != set(node_by_location):
            unreachable_instructions = tuple(
                sorted(set(node_by_location) - reached)
            )
    missing_roots = tuple(sorted(missing_roots_set))
    object_paths, object_sha256s, object_elf_types = _object_tables(
        object_manifest
    )
    decoder_map_sha256 = _map_digest(
        object_paths=object_paths,
        object_sha256s=object_sha256s,
        object_elf_types=object_elf_types,
        decoded_object_result_sha256s=result_rows,
        decoder_spans=spans,
        deadline_monotonic=deadline,
    )
    candidate_sha256: str | None = None
    if candidate_graph is not None:
        if type(candidate_graph) is not CandidateDecoderGraph:
            raise LiveDecoderError(
                "complete graph inventory candidate binding has wrong type"
            )
        candidate_payload = candidate_graph.canonical_payload(deadline)
        (
            candidate_object_index,
            candidate_sha256,
            candidate_manifest_sha256,
            candidate_result_sha256,
            candidate_entries,
            candidate_sites,
            candidate_targets,
        ) = candidate_graph._validated_authority_components(deadline)
        candidate_spans = tuple(
            ExactSpan(cast(list[int], row)[0], cast(list[int], row)[1])
            for row in cast(list[list[int]], candidate_payload["spans"])
        )
        full_candidate_spans = tuple(
            span
            for span in spans
            if span.location.object_index == candidate_object_index
        )
        full_index = 0
        candidate_spans_contained = True
        for index, candidate_span in enumerate(candidate_spans):
            if index % 256 == 0:
                _check_deadline(
                    deadline, "during inventory candidate span containment"
                )
            while (
                full_index < len(full_candidate_spans)
                and full_candidate_spans[full_index].end_virtual_address
                <= candidate_span.start_virtual_address
            ):
                full_index += 1
            if full_index >= len(full_candidate_spans):
                candidate_spans_contained = False
                break
            full_span = full_candidate_spans[full_index]
            if not (
                full_span.location.virtual_address
                <= candidate_span.start_virtual_address
                < candidate_span.end_virtual_address
                <= full_span.end_virtual_address
            ):
                candidate_spans_contained = False
                break
        candidate_node_count = 0
        candidate_span_index = 0
        for index, row in enumerate(instructions):
            if index % 256 == 0:
                _check_deadline(
                    deadline, "during inventory candidate node counting"
                )
            if row.location.object_index != candidate_object_index:
                continue
            while (
                candidate_span_index < len(candidate_spans)
                and candidate_spans[
                    candidate_span_index
                ].end_virtual_address <= row.location.virtual_address
            ):
                candidate_span_index += 1
            if candidate_span_index >= len(candidate_spans):
                break
            candidate_span = candidate_spans[candidate_span_index]
            if (
                candidate_span.start_virtual_address
                <= row.location.virtual_address
                < row.end_virtual_address
                <= candidate_span.end_virtual_address
            ):
                candidate_node_count += 1
        candidate_result_present = (
            candidate_object_index,
            candidate_result_sha256,
        ) in result_rows
        if candidate_result_present and (
            not set(candidate_entries) <= set(node_by_location)
            or not set(candidate_targets) <= set(node_by_location)
            or not candidate_spans_contained
            or candidate_node_count != candidate_graph.instruction_count
            or any(
                site not in indirect_nodes or indirect_nodes[site] != terminator
                for site, terminator in candidate_sites
            )
        ):
            raise LiveDecoderError(
                "complete graph inventory differs from exact candidate graph"
            )
        candidate_target_set = set(candidate_targets)
        if candidate_result_present:
            for site, terminator in candidate_sites:
                rule = rule_by_site.get(site)
                if rule is None or rule.terminator != terminator:
                    continue
                if (
                    rule.authority_kind != "independent_candidate"
                    or not set(rule.allowed_targets) <= candidate_target_set
                ):
                    raise LiveDecoderError(
                        "complete graph inventory candidate authority differs"
                    )
    rule_sha256s = tuple(rule.digest() for rule in rules)
    forbidden_authority = {
        manifest_sha256,
        decoder_map_sha256,
        *object_sha256s,
        *(sha256 for _index, sha256 in result_rows),
        *(span.decode_manifest_sha256 for span in spans),
        *(span.raw_sha256 for span in spans),
        *rule_sha256s,
    }
    if candidate_sha256 is not None:
        forbidden_authority.add(candidate_sha256)
        forbidden_authority.add(candidate_manifest_sha256)
    forbidden_authority.update(forbidden_supplied_authority)
    authority_pins = tuple(rule.authority_pin_sha256 for rule in rules)
    authority_sources = tuple(rule.authority_source_sha256 for rule in rules)
    if (
        root_authority_source_sha256 in forbidden_authority
        or root_authority_sha256 in forbidden_authority
        or root_authority_source_sha256 in authority_pins
        or root_authority_source_sha256 in authority_sources
        or root_authority_sha256 in authority_pins
        or root_authority_sha256 in authority_sources
        or len(set(authority_pins)) != len(authority_pins)
        or set(authority_pins) & forbidden_authority
        or set(authority_sources) & forbidden_authority
    ):
        raise LiveDecoderError(
            "complete graph inventory authority is decoder-derived or reused"
        )
    gaps = (
        missing_objects,
        missing_roots,
        missing_rule_sites,
        extra_rule_sites,
        wrong_rule_sites,
        bad_indirect_targets,
        missing_direct,
        missing_fallthrough,
        unreachable_instructions,
    )
    graph = None
    if not any(gaps):
        if _bound_graph is None:
            graph = build_complete_decoder_graph(
                object_manifest,
                decoded_objects,
                indirect_site_rules,
                root_entries,
                root_authority_source_sha256=root_authority_source_sha256,
                root_authority_sha256=root_authority_sha256,
                candidate_graph=candidate_graph,
                deadline_monotonic=deadline,
            )
        else:
            if type(_bound_graph) is not CompleteDecoderGraph:
                raise LiveDecoderError(
                    "complete graph inventory retained graph has wrong type"
                )
            _bound_graph.canonical_payload(deadline)
            if (
                _bound_graph.object_manifest_sha256 != manifest_sha256
                or _bound_graph.decoder_map_sha256 != decoder_map_sha256
                or _bound_graph.root_entries != root_entries
                or _bound_graph.root_authority_source_sha256
                != root_authority_source_sha256
                or _bound_graph.root_authority_sha256 != root_authority_sha256
                or _bound_graph.candidate_graph_sha256 != candidate_sha256
                or _bound_graph.instruction_count != len(instructions)
                or _bound_graph.indirect_site_count != len(rules)
            ):
                raise LiveDecoderError(
                    "complete graph inventory retained graph differs"
                )
            graph = _bound_graph

    def locations(values: tuple[ObjectRelativeLocation, ...]) -> list[list[int]]:
        return [value.canonical_payload() for value in values]

    def edges(
        values: tuple[tuple[ObjectRelativeLocation, ObjectRelativeLocation], ...]
    ) -> list[list[list[int]]]:
        return [[left.canonical_payload(), right.canonical_payload()] for left, right in values]

    payload: dict[str, object] = {
        "backend": COMPLETE_GRAPH_INPUT_INVENTORY_BACKEND,
        "complete_decoder_graph_bound": graph is not None,
        "complete_graph_sha256": None if graph is None else graph.graph_sha256,
        "candidate_graph_sha256": candidate_sha256,
        "confinement_complete": False,
        "decoded_object_result_sha256s": [list(row) for row in result_rows],
        "decoder_map_sha256": decoder_map_sha256,
        "execution_history_bound": False,
        "extra_indirect_rule_sites": locations(extra_rule_sites),
        "forbidden_authority_source_sha256s": list(
            forbidden_authority_source_sha256s
        ),
        "gap_free_history": False,
        "indirect_targets_not_decoded_entries": edges(bad_indirect_targets),
        "indirect_site_rule_sha256s": list(rule_sha256s),
        "live_collector_provenance_bound": False,
        "missing_closure_object_indexes": list(missing_objects),
        "missing_direct_successors": edges(missing_direct),
        "missing_fallthrough_successors": edges(missing_fallthrough),
        "missing_indirect_rule_sites": locations(missing_rule_sites),
        "missing_root_entries": locations(missing_roots),
        "non_authoritative": True,
        "object_manifest_sha256": manifest_sha256,
        "rollout_authority": False,
        "root_authority_sha256": root_authority_sha256,
        "root_authority_source_sha256": root_authority_source_sha256,
        "root_entries": locations(root_entries),
        "schema_version": COMPLETE_GRAPH_INPUT_INVENTORY_SCHEMA_VERSION,
        "test_evolution_authority": False,
        "unreachable_decoded_instructions": locations(
            unreachable_instructions
        ),
        "verifier_authority": False,
        "wrong_terminator_indirect_rule_sites": [
            [site.canonical_payload(), actual, expected]
            for site, actual, expected in wrong_rule_sites
        ],
    }
    _check_deadline(deadline, "after complete graph input inventory")
    return payload, graph


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class CompleteGraphInputInventory:
    """Builder-minted, non-authoritative inventory of complete-graph gaps."""

    inventory_sha256: str
    complete_graph_sha256: str | None
    candidate_graph_sha256: str | None
    complete_decoder_graph_bound: bool
    forbidden_authority_source_sha256s: tuple[str, ...]
    indirect_site_rule_sha256s: tuple[str, ...]
    missing_closure_object_indexes: tuple[int, ...]
    missing_root_entries: tuple[ObjectRelativeLocation, ...]
    missing_indirect_rule_sites: tuple[ObjectRelativeLocation, ...]
    extra_indirect_rule_sites: tuple[ObjectRelativeLocation, ...]
    wrong_terminator_indirect_rule_sites: tuple[
        tuple[ObjectRelativeLocation, str, str], ...
    ]
    indirect_targets_not_decoded_entries: tuple[
        tuple[ObjectRelativeLocation, ObjectRelativeLocation], ...
    ]
    missing_direct_successors: tuple[
        tuple[ObjectRelativeLocation, ObjectRelativeLocation], ...
    ]
    missing_fallthrough_successors: tuple[
        tuple[ObjectRelativeLocation, ObjectRelativeLocation], ...
    ]
    unreachable_decoded_instructions: tuple[ObjectRelativeLocation, ...]
    schema_version: int
    backend: str
    execution_history_bound: bool
    live_collector_provenance_bound: bool
    gap_free_history: bool
    confinement_complete: bool
    non_authoritative: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    _sources: tuple[object, ...] = field(repr=False, compare=False)
    _complete_graph: CompleteDecoderGraph | None = field(
        repr=False, compare=False
    )
    _provenance: object = field(repr=False, compare=False)
    _mint_witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        payload: dict[str, object],
        inventory_sha256: str,
        sources: tuple[object, ...],
        complete_graph: CompleteDecoderGraph | None,
    ) -> None:
        if token is not _INVENTORY_TOKEN:
            raise TypeError("CompleteGraphInputInventory is builder-minted")
        mint_witness = _retain_mint(
            self, "complete_graph_input_inventory", inventory_sha256
        )

        def decode_location(value: list[int]) -> ObjectRelativeLocation:
            return ObjectRelativeLocation(value[0], value[1])

        def decode_edges(
            value: object,
        ) -> tuple[
            tuple[ObjectRelativeLocation, ObjectRelativeLocation], ...
        ]:
            return tuple(
                (decode_location(left), decode_location(right))
                for left, right in cast(list[list[list[int]]], value)
            )

        values: dict[str, object] = {
            "inventory_sha256": inventory_sha256,
            "complete_graph_sha256": payload["complete_graph_sha256"],
            "candidate_graph_sha256": payload["candidate_graph_sha256"],
            "complete_decoder_graph_bound": payload["complete_decoder_graph_bound"],
            "forbidden_authority_source_sha256s": tuple(
                cast(list[str], payload["forbidden_authority_source_sha256s"])
            ),
            "indirect_site_rule_sha256s": tuple(
                cast(list[str], payload["indirect_site_rule_sha256s"])
            ),
            "missing_closure_object_indexes": tuple(
                cast(list[int], payload["missing_closure_object_indexes"])
            ),
            "missing_root_entries": tuple(
                decode_location(row)
                for row in cast(list[list[int]], payload["missing_root_entries"])
            ),
            "missing_indirect_rule_sites": tuple(
                decode_location(row)
                for row in cast(
                    list[list[int]], payload["missing_indirect_rule_sites"]
                )
            ),
            "extra_indirect_rule_sites": tuple(
                decode_location(row)
                for row in cast(
                    list[list[int]], payload["extra_indirect_rule_sites"]
                )
            ),
            "wrong_terminator_indirect_rule_sites": tuple(
                (decode_location(row[0]), cast(str, row[1]), cast(str, row[2]))
                for row in cast(
                    list[list[object]],
                    payload["wrong_terminator_indirect_rule_sites"],
                )
            ),
            "indirect_targets_not_decoded_entries": decode_edges(
                payload["indirect_targets_not_decoded_entries"]
            ),
            "missing_direct_successors": decode_edges(
                payload["missing_direct_successors"]
            ),
            "missing_fallthrough_successors": decode_edges(
                payload["missing_fallthrough_successors"]
            ),
            "unreachable_decoded_instructions": tuple(
                decode_location(row)
                for row in cast(
                    list[list[int]], payload["unreachable_decoded_instructions"]
                )
            ),
            "schema_version": payload["schema_version"],
            "backend": payload["backend"],
            "execution_history_bound": False,
            "live_collector_provenance_bound": False,
            "gap_free_history": False,
            "confinement_complete": False,
            "non_authoritative": True,
            "verifier_authority": False,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "_sources": sources,
            "_complete_graph": complete_graph,
            "_provenance": token,
            "_mint_witness": mint_witness,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)

    def canonical_payload(
        self, deadline_monotonic: float | None = None
    ) -> dict[str, object]:
        location_tuples = (
            self.missing_root_entries,
            self.missing_indirect_rule_sites,
            self.extra_indirect_rule_sites,
            self.unreachable_decoded_instructions,
        )
        edge_tuples = (
            self.indirect_targets_not_decoded_entries,
            self.missing_direct_successors,
            self.missing_fallthrough_successors,
        )
        if (
            self._provenance is not _INVENTORY_TOKEN
            or type(self._sources) is not tuple
            or len(self._sources) != 8
            or not _mint_is_current(
                self,
                "complete_graph_input_inventory",
                self.inventory_sha256,
                self._mint_witness,
            )
            or type(self.inventory_sha256) is not str
            or _SHA256_RE.fullmatch(self.inventory_sha256) is None
            or (
                self.complete_graph_sha256 is not None
                and (
                    type(self.complete_graph_sha256) is not str
                    or _SHA256_RE.fullmatch(self.complete_graph_sha256) is None
                )
            )
            or (
                self.candidate_graph_sha256 is not None
                and (
                    type(self.candidate_graph_sha256) is not str
                    or _SHA256_RE.fullmatch(self.candidate_graph_sha256) is None
                )
            )
            or type(self.complete_decoder_graph_bound) is not bool
            or type(self.forbidden_authority_source_sha256s) is not tuple
            or not self.forbidden_authority_source_sha256s
            or any(
                type(value) is not str or _SHA256_RE.fullmatch(value) is None
                for value in self.forbidden_authority_source_sha256s
            )
            or type(self.indirect_site_rule_sha256s) is not tuple
            or any(
                type(value) is not str or _SHA256_RE.fullmatch(value) is None
                for value in self.indirect_site_rule_sha256s
            )
            or type(self.missing_closure_object_indexes) is not tuple
            or any(
                type(value) is not int
                for value in self.missing_closure_object_indexes
            )
            or any(
                type(values) is not tuple
                or any(type(value) is not ObjectRelativeLocation for value in values)
                for values in location_tuples
            )
            or any(
                type(values) is not tuple
                or any(
                    type(edge) is not tuple
                    or len(edge) != 2
                    or any(
                        type(value) is not ObjectRelativeLocation for value in edge
                    )
                    for edge in values
                )
                for values in edge_tuples
            )
            or type(self.wrong_terminator_indirect_rule_sites) is not tuple
            or any(
                type(row) is not tuple
                or len(row) != 3
                or type(row[0]) is not ObjectRelativeLocation
                or type(row[1]) is not str
                or type(row[2]) is not str
                for row in self.wrong_terminator_indirect_rule_sites
            )
            or type(self.schema_version) is not int
            or type(self.backend) is not str
            or self.execution_history_bound is not False
            or self.live_collector_provenance_bound is not False
            or self.gap_free_history is not False
            or self.confinement_complete is not False
            or self.non_authoritative is not True
            or self.verifier_authority is not False
            or self.rollout_authority is not False
            or self.test_evolution_authority is not False
        ):
            raise LiveDecoderError("complete graph inventory provenance is stale")
        expected, graph = _complete_graph_inventory_components(
            cast(ObjectClosureManifest, self._sources[0]),
            cast(tuple[ImmutableObjectDecodeResult, ...], self._sources[1]),
            cast(tuple[IndirectSiteRule, ...], self._sources[2]),
            cast(tuple[ObjectRelativeLocation, ...], self._sources[3]),
            root_authority_source_sha256=cast(str, self._sources[4]),
            root_authority_sha256=cast(str, self._sources[5]),
            forbidden_authority_source_sha256s=cast(
                tuple[str, ...], self._sources[6]
            ),
            candidate_graph=cast(CandidateDecoderGraph | None, self._sources[7]),
            deadline_monotonic=deadline_monotonic,
            _bound_graph=self._complete_graph,
        )
        encoded = _canonical_json_bytes(
            expected,
            label="complete graph input inventory",
            deadline_monotonic=deadline_monotonic,
        )
        expected_sha256 = hashlib.sha256(encoded).hexdigest()
        observed = (
            self.complete_graph_sha256,
            self.candidate_graph_sha256,
            self.complete_decoder_graph_bound,
            self.forbidden_authority_source_sha256s,
            self.indirect_site_rule_sha256s,
            self.missing_closure_object_indexes,
            self.missing_root_entries,
            self.missing_indirect_rule_sites,
            self.extra_indirect_rule_sites,
            self.wrong_terminator_indirect_rule_sites,
            self.indirect_targets_not_decoded_entries,
            self.missing_direct_successors,
            self.missing_fallthrough_successors,
            self.unreachable_decoded_instructions,
            self.schema_version,
            self.backend,
            self.execution_history_bound,
            self.live_collector_provenance_bound,
            self.gap_free_history,
            self.confinement_complete,
            self.non_authoritative,
            self.verifier_authority,
            self.rollout_authority,
            self.test_evolution_authority,
            self.inventory_sha256,
        )
        expected_observed = (
            graph.graph_sha256 if graph is not None else None,
            expected["candidate_graph_sha256"],
            graph is not None,
            tuple(cast(list[str], expected["forbidden_authority_source_sha256s"])),
            tuple(cast(list[str], expected["indirect_site_rule_sha256s"])),
            tuple(expected["missing_closure_object_indexes"]),
            tuple(
                ObjectRelativeLocation(*row)
                for row in cast(list[list[int]], expected["missing_root_entries"])
            ),
            tuple(
                ObjectRelativeLocation(*row)
                for row in cast(
                    list[list[int]], expected["missing_indirect_rule_sites"]
                )
            ),
            tuple(
                ObjectRelativeLocation(*row)
                for row in cast(
                    list[list[int]], expected["extra_indirect_rule_sites"]
                )
            ),
            tuple(
                (
                    ObjectRelativeLocation(*cast(list[int], row[0])),
                    row[1],
                    row[2],
                )
                for row in cast(
                    list[list[object]],
                    expected["wrong_terminator_indirect_rule_sites"],
                )
            ),
            tuple(
                (ObjectRelativeLocation(*left), ObjectRelativeLocation(*right))
                for left, right in cast(
                    list[list[list[int]]],
                    expected["indirect_targets_not_decoded_entries"],
                )
            ),
            tuple(
                (ObjectRelativeLocation(*left), ObjectRelativeLocation(*right))
                for left, right in cast(
                    list[list[list[int]]], expected["missing_direct_successors"]
                )
            ),
            tuple(
                (ObjectRelativeLocation(*left), ObjectRelativeLocation(*right))
                for left, right in cast(
                    list[list[list[int]]],
                    expected["missing_fallthrough_successors"],
                )
            ),
            tuple(
                ObjectRelativeLocation(*row)
                for row in cast(
                    list[list[int]], expected["unreachable_decoded_instructions"]
                )
            ),
            COMPLETE_GRAPH_INPUT_INVENTORY_SCHEMA_VERSION,
            COMPLETE_GRAPH_INPUT_INVENTORY_BACKEND,
            False, False, False, False, True, False, False, False,
            expected_sha256,
        )
        if (
            observed != expected_observed
            or (graph is None) is not (self._complete_graph is None)
            or (
                graph is not None
                and (
                    type(self._complete_graph) is not CompleteDecoderGraph
                    or self._complete_graph.graph_sha256 != graph.graph_sha256
                )
            )
        ):
            raise LiveDecoderError("complete graph inventory binding is stale")
        return dict(expected)

    def canonical_bytes(
        self, deadline_monotonic: float | None = None
    ) -> bytes:
        return _canonical_json_bytes(
            self.canonical_payload(deadline_monotonic),
            label="complete graph input inventory",
            deadline_monotonic=deadline_monotonic,
        )

    def digest(self, deadline_monotonic: float | None = None) -> str:
        self.canonical_payload(deadline_monotonic)
        return self.inventory_sha256

    def require_complete_graph(
        self, deadline_monotonic: float | None = None
    ) -> CompleteDecoderGraph:
        """Return the revalidated builder graph, or reject a gapped inventory."""
        self.canonical_payload(deadline_monotonic)
        if (
            not self.complete_decoder_graph_bound
            or type(self._complete_graph) is not CompleteDecoderGraph
            or self.complete_graph_sha256 != self._complete_graph.graph_sha256
        ):
            raise LiveDecoderError(
                "complete graph input inventory has unresolved gaps"
            )
        return self._complete_graph

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("CompleteGraphInputInventory cannot be serialized")


def inventory_complete_decoder_graph_inputs(
    object_manifest: ObjectClosureManifest,
    decoded_objects: tuple[ImmutableObjectDecodeResult, ...],
    indirect_site_rules: tuple[IndirectSiteRule, ...],
    root_entries: tuple[ObjectRelativeLocation, ...],
    *,
    root_authority_source_sha256: str,
    root_authority_sha256: str,
    forbidden_authority_source_sha256s: tuple[str, ...],
    candidate_graph: CandidateDecoderGraph | None = None,
    deadline_monotonic: float | None = None,
) -> CompleteGraphInputInventory:
    """Inventory exact graph inputs; mint a graph only when every gap is absent."""
    deadline = _validated_deadline(deadline_monotonic)
    payload, graph = _complete_graph_inventory_components(
        object_manifest,
        decoded_objects,
        indirect_site_rules,
        root_entries,
        root_authority_source_sha256=root_authority_source_sha256,
        root_authority_sha256=root_authority_sha256,
        forbidden_authority_source_sha256s=forbidden_authority_source_sha256s,
        candidate_graph=candidate_graph,
        deadline_monotonic=deadline,
    )
    encoded = _canonical_json_bytes(
        payload,
        label="complete graph input inventory",
        deadline_monotonic=deadline,
    )
    inventory = CompleteGraphInputInventory(
        _INVENTORY_TOKEN,
        payload=payload,
        inventory_sha256=hashlib.sha256(encoded).hexdigest(),
        sources=(
            object_manifest,
            decoded_objects,
            indirect_site_rules,
            root_entries,
            root_authority_source_sha256,
            root_authority_sha256,
            forbidden_authority_source_sha256s,
            candidate_graph,
        ),
        complete_graph=graph,
    )
    return inventory


def _policy_payload(
    *,
    object_policy_sha256: str,
    object_manifest_sha256: str,
    image_sha256: str,
    object_paths: tuple[str, ...],
    object_sha256s: tuple[str, ...],
    object_elf_types: tuple[str, ...],
    decoded_object_result_sha256s: tuple[tuple[int, str], ...],
    decoder_spans: tuple[DecoderSpan, ...],
    indirect_site_rules: tuple[IndirectSiteRule, ...],
    root_startup_site: ObjectRelativeLocation,
    libc_start_main_target: ObjectRelativeLocation,
    libc_main_call_site: ObjectRelativeLocation,
    main_target: ObjectRelativeLocation,
    candidate_object_indexes: tuple[int, ...],
    candidate_graph: CandidateDecoderGraph | None,
    complete_graph: CompleteDecoderGraph | None,
    decoder_map_sha256: str,
    deadline_monotonic: float | None = None,
) -> bytes:
    deadline = _validated_deadline(deadline_monotonic)
    _check_deadline(deadline, "before decoder-policy payload construction")
    span_rows: list[dict[str, object]] = []
    for index, item in enumerate(decoder_spans):
        if index % 64 == 0:
            _check_deadline(deadline, "during decoder-policy span construction")
        span_rows.append(item.canonical_payload())
    rule_rows: list[dict[str, object]] = []
    total_targets = 0
    for rule_index, item in enumerate(indirect_site_rules):
        if rule_index % 32 == 0:
            _check_deadline(deadline, "during decoder-policy rule construction")
        target_rows: list[list[int]] = []
        for target_index, target in enumerate(item.allowed_targets):
            if target_index % 64 == 0:
                _check_deadline(
                    deadline, "during decoder-policy target construction"
                )
            total_targets += 1
            if total_targets > MAX_TOTAL_INDIRECT_TARGETS:
                raise LiveDecoderError(
                    "aggregate indirect-target count exceeds hard capacity"
                )
            target_rows.append(target.canonical_payload())
        rule_rows.append(
            {
                "allowed_targets": target_rows,
                "authority_kind": item.authority_kind,
                "authority_pin_sha256": item.authority_pin_sha256,
                "authority_source_sha256": item.authority_source_sha256,
                "site": item.site.canonical_payload(),
                "terminator": item.terminator,
            }
        )
    object_rows: list[dict[str, object]] = []
    for index, (path, sha256, elf_type) in enumerate(
        zip(object_paths, object_sha256s, object_elf_types, strict=True)
    ):
        if index % 8 == 0:
            _check_deadline(deadline, "during decoder-policy object construction")
        object_rows.append(
            {
                "elf_type": elf_type,
                "index": index,
                "path": path,
                "sha256": sha256,
            }
        )
    payload = {
        "backend": BACKEND,
        "candidate_object_indexes": list(candidate_object_indexes),
        "confinement_complete": False,
        "decoded_object_result_sha256s": [
            list(item) for item in decoded_object_result_sha256s
        ],
        "decoder_map_sha256": decoder_map_sha256,
        "decoder_spans": span_rows,
        "gap_free_history": False,
        "image_sha256": image_sha256,
        "immutable_tool_provenance_bound": True,
        "indirect_site_rules": rule_rows,
        "libc_main_call_site": libc_main_call_site.canonical_payload(),
        "libc_start_main_target": libc_start_main_target.canonical_payload(),
        "live_collector_provenance_bound": False,
        "main_target": main_target.canonical_payload(),
        "non_authoritative": True,
        "object_manifest_sha256": object_manifest_sha256,
        "object_policy_sha256": object_policy_sha256,
        "objects": object_rows,
        "root_startup_site": root_startup_site.canonical_payload(),
        "rollout_authority": False,
        "runtime_object_binding_required": True,
        "schema_version": SCHEMA_VERSION,
        "selected_spans_only": True,
        "verifier_authority": False,
    }
    if candidate_graph is not None:
        candidate_payload = candidate_graph.canonical_payload(deadline)
        payload.update({
            "candidate_graph": candidate_payload,
            "candidate_graph_complete": True,
            "candidate_graph_sha256": candidate_graph.graph_sha256,
            "candidate_indirect_targets_bound": True,
            "complete_decoder_graph": False,
        })
    if complete_graph is not None:
        complete_payload = complete_graph.canonical_payload(deadline)
        payload.update({
            "complete_decoder_graph": True,
            "complete_graph": complete_payload,
            "complete_graph_root_authority_sha256": (
                complete_graph.root_authority_sha256
            ),
            "complete_graph_sha256": complete_graph.graph_sha256,
        })
    return _canonical_json_bytes(
        payload,
        label="live decoder policy",
        deadline_monotonic=deadline,
    )


@dataclass(frozen=True, slots=True, weakref_slot=True, init=False)
class LiveDecoderPolicy:
    """Held-byte decoder map with per-site and optional closure evidence."""

    object_policy_sha256: str
    object_manifest_sha256: str
    image_sha256: str
    object_paths: tuple[str, ...]
    object_sha256s: tuple[str, ...]
    object_elf_types: tuple[str, ...]
    decoded_object_result_sha256s: tuple[tuple[int, str], ...]
    decoder_spans: tuple[DecoderSpan, ...]
    indirect_site_rules: tuple[IndirectSiteRule, ...]
    root_startup_site: ObjectRelativeLocation
    libc_start_main_target: ObjectRelativeLocation
    libc_main_call_site: ObjectRelativeLocation
    main_target: ObjectRelativeLocation
    candidate_object_indexes: tuple[int, ...]
    candidate_graph_sha256: str | None
    candidate_manifest_sha256: str | None
    candidate_graph_complete: bool
    candidate_indirect_targets_bound: bool
    complete_decoder_graph: bool
    complete_graph_sha256: str | None
    complete_graph_root_authority_sha256: str | None
    decoder_map_sha256: str
    policy_sha256: str
    schema_version: int
    backend: str
    immutable_tool_provenance_bound: bool
    selected_spans_only: bool
    runtime_object_binding_required: bool
    live_collector_provenance_bound: bool
    gap_free_history: bool
    confinement_complete: bool
    non_authoritative: bool
    verifier_authority: bool
    rollout_authority: bool
    _object_manifest: ObjectClosureManifest = field(repr=False, compare=False)
    _decoded_objects: tuple[ImmutableObjectDecodeResult, ...] = field(
        repr=False, compare=False
    )
    _candidate_graph: CandidateDecoderGraph | None = field(
        repr=False, compare=False
    )
    _complete_graph: CompleteDecoderGraph | None = field(
        repr=False, compare=False
    )
    _provenance: object = field(repr=False, compare=False)
    _minted_policy_sha256: str = field(repr=False, compare=False)
    _mint_witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        object_manifest: ObjectClosureManifest,
        decoded_objects: tuple[ImmutableObjectDecodeResult, ...],
        object_policy_sha256: str,
        object_manifest_sha256: str,
        image_sha256: str,
        object_paths: tuple[str, ...],
        object_sha256s: tuple[str, ...],
        object_elf_types: tuple[str, ...],
        decoded_object_result_sha256s: tuple[tuple[int, str], ...],
        decoder_spans: tuple[DecoderSpan, ...],
        indirect_site_rules: tuple[IndirectSiteRule, ...],
        root_startup_site: ObjectRelativeLocation,
        libc_start_main_target: ObjectRelativeLocation,
        libc_main_call_site: ObjectRelativeLocation,
        main_target: ObjectRelativeLocation,
        candidate_object_indexes: tuple[int, ...],
        candidate_graph: CandidateDecoderGraph | None,
        complete_graph: CompleteDecoderGraph | None,
        decoder_map_sha256: str,
        policy_sha256: str,
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("LiveDecoderPolicy is minted by its builder")
        mint_witness = _retain_mint(self, "policy", policy_sha256)
        arguments = locals()
        names = (
            "object_policy_sha256",
            "object_manifest_sha256",
            "image_sha256",
            "object_paths",
            "object_sha256s",
            "object_elf_types",
            "decoded_object_result_sha256s",
            "decoder_spans",
            "indirect_site_rules",
            "root_startup_site",
            "libc_start_main_target",
            "libc_main_call_site",
            "main_target",
            "candidate_object_indexes",
            "decoder_map_sha256",
            "policy_sha256",
        )
        for name in names:
            object.__setattr__(self, name, arguments[name])
        fixed = {
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "immutable_tool_provenance_bound": True,
            "selected_spans_only": True,
            "runtime_object_binding_required": True,
            "live_collector_provenance_bound": False,
            "gap_free_history": False,
            "confinement_complete": False,
            "non_authoritative": True,
            "verifier_authority": False,
            "rollout_authority": False,
            "candidate_graph_sha256": (
                None if candidate_graph is None else candidate_graph.graph_sha256
            ),
            "candidate_manifest_sha256": (
                None
                if candidate_graph is None
                else candidate_graph.candidate_manifest_sha256
            ),
            "candidate_graph_complete": candidate_graph is not None,
            "candidate_indirect_targets_bound": candidate_graph is not None,
            "complete_decoder_graph": complete_graph is not None,
            "complete_graph_sha256": (
                None if complete_graph is None else complete_graph.graph_sha256
            ),
            "complete_graph_root_authority_sha256": (
                None
                if complete_graph is None
                else complete_graph.root_authority_sha256
            ),
            "_object_manifest": object_manifest,
            "_decoded_objects": decoded_objects,
            "_candidate_graph": candidate_graph,
            "_complete_graph": complete_graph,
            "_provenance": token,
            "_minted_policy_sha256": policy_sha256,
            "_mint_witness": mint_witness,
        }
        for name, value in fixed.items():
            object.__setattr__(self, name, value)

    def canonical_bytes(
        self,
        deadline_monotonic: float | None = None,
    ) -> bytes:
        deadline = _validated_deadline(deadline_monotonic)
        _check_deadline(deadline, "before decoder-policy validation")
        if (
            self._provenance is not _TOKEN
            or self._minted_policy_sha256 != self.policy_sha256
            or not _mint_is_current(
                self,
                "policy",
                self._minted_policy_sha256,
                self._mint_witness,
            )
            or type(self.schema_version) is not int
            or self.schema_version != SCHEMA_VERSION
            or type(self.backend) is not str
            or self.backend != BACKEND
            or self.immutable_tool_provenance_bound is not True
            or self.selected_spans_only is not True
            or self.runtime_object_binding_required is not True
            or self.live_collector_provenance_bound is not False
            or self.gap_free_history is not False
            or self.confinement_complete is not False
            or self.non_authoritative is not True
            or self.verifier_authority is not False
            or self.rollout_authority is not False
            or type(self.candidate_graph_complete) is not bool
            or type(self.candidate_indirect_targets_bound) is not bool
            or type(self.complete_decoder_graph) is not bool
            or self.complete_decoder_graph
            is not (self._complete_graph is not None)
            or self.candidate_graph_complete
            is not (self._candidate_graph is not None)
            or self.candidate_indirect_targets_bound
            is not (self._candidate_graph is not None)
            or (
                self._candidate_graph is not None
                and type(self._candidate_graph) is not CandidateDecoderGraph
            )
            or (
                self._complete_graph is not None
                and type(self._complete_graph) is not CompleteDecoderGraph
            )
            or (
                self._complete_graph is not None
                and self._candidate_graph is None
            )
            or type(self._object_manifest) is not ObjectClosureManifest
            or type(self._decoded_objects) is not tuple
        ):
            raise LiveDecoderError("live decoder provenance or fixed flags are stale")
        object_manifest_bytes = self._object_manifest.canonical_bytes()
        _check_deadline(deadline, "after object-manifest canonicalization")
        _digest(self.object_policy_sha256, "object policy digest")
        _digest(self.object_manifest_sha256, "object manifest digest")
        _digest(self.decoder_map_sha256, "decoder map digest")
        _digest(self.policy_sha256, "decoder policy digest")
        if (
            hashlib.sha256(object_manifest_bytes).hexdigest()
            != self.object_manifest_sha256
            or self._object_manifest.image_sha256 != self.image_sha256
            or _object_tables(self._object_manifest)
            != (self.object_paths, self.object_sha256s, self.object_elf_types)
        ):
            raise LiveDecoderError("live decoder object dependency is stale")
        result_rows, spans, instructions, entries, _graph_instructions = _decoded_rows(
            self._object_manifest,
            self._decoded_objects,
            deadline_monotonic=deadline,
        )
        if (
            result_rows != self.decoded_object_result_sha256s
            or spans != self.decoder_spans
            or _map_digest(
                object_paths=self.object_paths,
                object_sha256s=self.object_sha256s,
                object_elf_types=self.object_elf_types,
                decoded_object_result_sha256s=result_rows,
                decoder_spans=spans,
                deadline_monotonic=deadline,
            )
            != self.decoder_map_sha256
        ):
            raise LiveDecoderError("live decoder map binding is stale")
        if self._candidate_graph is None:
            if (
                self.candidate_graph_sha256 is not None
                or self.candidate_manifest_sha256 is not None
            ):
                raise LiveDecoderError("candidate graph digest appeared without binding")
        else:
            _digest(self.candidate_graph_sha256, "candidate graph digest")
            _digest(self.candidate_manifest_sha256, "candidate manifest digest")
            candidate_authority = (
                self._candidate_graph._validated_authority_components(deadline)
            )
            if (
                self.candidate_graph_sha256
                != candidate_authority[1]
                or self.candidate_manifest_sha256
                != candidate_authority[2]
            ):
                raise LiveDecoderError("candidate graph digest binding is stale")
        if self._complete_graph is None:
            if (
                self.complete_graph_sha256 is not None
                or self.complete_graph_root_authority_sha256 is not None
            ):
                raise LiveDecoderError(
                    "complete graph digest appeared without binding"
                )
        else:
            _digest(self.complete_graph_sha256, "complete graph digest")
            _digest(
                self.complete_graph_root_authority_sha256,
                "complete graph root authority",
            )
            complete_authority = (
                self._complete_graph._validated_authority_components(deadline)
            )
            rule_digests = tuple(
                rule.digest() for rule in self.indirect_site_rules
            )
            if (
                self.complete_graph_sha256 != complete_authority[0]
                or self.object_manifest_sha256 != complete_authority[1]
                or self.decoder_map_sha256 != complete_authority[2]
                or self.complete_graph_root_authority_sha256
                != complete_authority[4]
                or self.candidate_graph_sha256 != complete_authority[5]
                or rule_digests != complete_authority[7]
            ):
                raise LiveDecoderError("complete graph policy binding is stale")
        _validate_site_rules(
            object_paths=self.object_paths,
            object_sha256s=self.object_sha256s,
            object_policy_sha256=self.object_policy_sha256,
            object_manifest_sha256=self.object_manifest_sha256,
            decoded_object_result_sha256s=self.decoded_object_result_sha256s,
            decoder_spans=self.decoder_spans,
            instructions=instructions,
            entries=entries,
            indirect_site_rules=self.indirect_site_rules,
            root_startup_site=self.root_startup_site,
            libc_start_main_target=self.libc_start_main_target,
            libc_main_call_site=self.libc_main_call_site,
            main_target=self.main_target,
            candidate_object_indexes=self.candidate_object_indexes,
            candidate_graph=self._candidate_graph,
            deadline_monotonic=deadline,
        )
        payload = _policy_payload(
            object_policy_sha256=self.object_policy_sha256,
            object_manifest_sha256=self.object_manifest_sha256,
            image_sha256=self.image_sha256,
            object_paths=self.object_paths,
            object_sha256s=self.object_sha256s,
            object_elf_types=self.object_elf_types,
            decoded_object_result_sha256s=self.decoded_object_result_sha256s,
            decoder_spans=self.decoder_spans,
            indirect_site_rules=self.indirect_site_rules,
            root_startup_site=self.root_startup_site,
            libc_start_main_target=self.libc_start_main_target,
            libc_main_call_site=self.libc_main_call_site,
            main_target=self.main_target,
            candidate_object_indexes=self.candidate_object_indexes,
            candidate_graph=self._candidate_graph,
            complete_graph=self._complete_graph,
            decoder_map_sha256=self.decoder_map_sha256,
            deadline_monotonic=deadline,
        )
        _check_deadline(deadline, "before decoder-policy digest validation")
        if hashlib.sha256(payload).hexdigest() != self.policy_sha256:
            raise LiveDecoderError("live decoder policy digest mismatch")
        _check_deadline(deadline, "after decoder-policy digest validation")
        return payload

    @property
    def expected_closure_sha256(self) -> str:
        """Compatibility name for the independently pinned closure digest."""
        return self.object_manifest_sha256

    def digest(self, deadline_monotonic: float | None = None) -> str:
        payload = self.canonical_bytes(deadline_monotonic)
        _check_deadline(deadline_monotonic, "before decoder-policy digest")
        return hashlib.sha256(payload).hexdigest()

    def rule_for_site(
        self, site: ObjectRelativeLocation
    ) -> IndirectSiteRule | None:
        if type(site) is not ObjectRelativeLocation:
            return None
        low = 0
        high = len(self.indirect_site_rules)
        while low < high:
            middle = (low + high) // 2
            if self.indirect_site_rules[middle].site < site:
                low = middle + 1
            else:
                high = middle
        if (
            low < len(self.indirect_site_rules)
            and self.indirect_site_rules[low].site == site
        ):
            return self.indirect_site_rules[low]
        return None

    def allows_object_relative_target(
        self,
        site: ObjectRelativeLocation,
        target: ObjectRelativeLocation,
    ) -> bool:
        rule = self.rule_for_site(site)
        return (
            rule is not None
            and type(target) is ObjectRelativeLocation
            and target in rule.allowed_targets
        )

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("LiveDecoderPolicy cannot be serialized as authority")


def _preflight_site_rule_capacity(
    indirect_site_rules: object,
    *,
    deadline_monotonic: float | None,
) -> tuple[IndirectSiteRule, ...]:
    """Reject hostile aggregate shape before derived tables are materialized."""
    deadline = _validated_deadline(deadline_monotonic)
    if (
        type(indirect_site_rules) is not tuple
        or not indirect_site_rules
        or len(indirect_site_rules) > MAX_INDIRECT_SITES
    ):
        raise LiveDecoderError("indirect-site count exceeds hard capacity")
    total_targets = 0
    for index, rule in enumerate(indirect_site_rules):
        if index % 32 == 0:
            _check_deadline(deadline, "during indirect-site rule preflight")
        if type(rule) is not IndirectSiteRule:
            raise LiveDecoderError("indirect site rule has the wrong exact type")
        if type(rule.allowed_targets) is not tuple:
            raise LiveDecoderError("indirect site targets have a stale shape")
        total_targets += len(rule.allowed_targets)
        if total_targets > MAX_TOTAL_INDIRECT_TARGETS:
            raise LiveDecoderError(
                "aggregate indirect-target count exceeds hard capacity"
            )
    _check_deadline(deadline, "after indirect-site rule preflight")
    return indirect_site_rules


def _validate_site_rules(
    *,
    object_paths: tuple[str, ...],
    object_sha256s: tuple[str, ...],
    object_policy_sha256: str,
    object_manifest_sha256: str,
    decoded_object_result_sha256s: tuple[tuple[int, str], ...],
    decoder_spans: tuple[DecoderSpan, ...],
    instructions: dict[ObjectRelativeLocation, str],
    entries: frozenset[ObjectRelativeLocation],
    indirect_site_rules: tuple[IndirectSiteRule, ...],
    root_startup_site: ObjectRelativeLocation,
    libc_start_main_target: ObjectRelativeLocation,
    libc_main_call_site: ObjectRelativeLocation,
    main_target: ObjectRelativeLocation,
    candidate_object_indexes: tuple[int, ...],
    candidate_graph: CandidateDecoderGraph | None,
    deadline_monotonic: float | None = None,
) -> None:
    deadline = _validated_deadline(deadline_monotonic)
    indirect_site_rules = _preflight_site_rule_capacity(
        indirect_site_rules,
        deadline_monotonic=deadline,
    )
    _digest(object_policy_sha256, "object policy digest")
    _digest(object_manifest_sha256, "object manifest digest")
    for index, span in enumerate(decoder_spans):
        if index % 64 == 0:
            _check_deadline(deadline, "during decoder-span validation")
        if type(span) is not DecoderSpan:
            raise LiveDecoderError("decoder span has the wrong exact type")
        span.__post_init__()
    for index, rule in enumerate(indirect_site_rules):
        if index % 32 == 0:
            _check_deadline(deadline, "during indirect-site rule validation")
        if type(rule) is not IndirectSiteRule:
            raise LiveDecoderError("indirect site rule has the wrong exact type")
        try:
            rule.__post_init__()
        except ValueError as exc:
            raise LiveDecoderError(
                f"indirect site authority binding is stale: {exc}"
            ) from exc
    locations = (
        root_startup_site,
        libc_start_main_target,
        libc_main_call_site,
        main_target,
    )
    if any(type(item) is not ObjectRelativeLocation for item in locations):
        raise LiveDecoderError("fixed decoder locations have the wrong exact type")
    if (
        root_startup_site.object_index != 0
        or main_target.object_index != 0
        or root_startup_site == main_target
        or libc_start_main_target == libc_main_call_site
        or libc_start_main_target.object_index != libc_main_call_site.object_index
        or libc_start_main_target.object_index >= len(object_paths)
        or posixpath.basename(object_paths[libc_start_main_target.object_index])
        != "libc.so.6"
    ):
        raise LiveDecoderError("fixed root/libc decoder locations are inconsistent")
    if (
        instructions.get(root_startup_site) != "call_indirect"
        or instructions.get(libc_main_call_site) != "call_indirect"
        or libc_start_main_target not in entries
        or main_target not in entries
    ):
        raise LiveDecoderError("fixed startup/main decoder sites or entries are absent")
    if (
        type(candidate_object_indexes) is not tuple
        or not candidate_object_indexes
        or candidate_object_indexes != tuple(sorted(set(candidate_object_indexes)))
        or any(
            type(index) is not int
            or not 0 <= index < len(object_paths)
            for index in candidate_object_indexes
        )
        or not set(candidate_object_indexes)
        <= {index for index, _digest_value in decoded_object_result_sha256s}
    ):
        raise LiveDecoderError("candidate decoder object indexes are malformed")
    candidate_authority = None
    if candidate_graph is not None:
        if type(candidate_graph) is not CandidateDecoderGraph:
            raise LiveDecoderError("candidate graph binding is outside candidate objects")
        candidate_authority = candidate_graph._validated_authority_components(
            deadline
        )
        graph_object_index, _graph_sha, _manifest_sha, graph_result_sha, *_ = (
            candidate_authority
        )
        if (
            graph_object_index not in candidate_object_indexes
            or (graph_object_index, graph_result_sha)
            not in decoded_object_result_sha256s
        ):
            raise LiveDecoderError("candidate graph binding is outside candidate objects")
    indirect_sites: dict[ObjectRelativeLocation, str] = {}
    for index, (location, terminator) in enumerate(instructions.items()):
        if index % 256 == 0:
            _check_deadline(deadline, "during indirect-site table construction")
        if terminator in {"call_indirect", "jump_indirect"}:
            indirect_sites[location] = terminator
    if (
        type(indirect_site_rules) is not tuple
        or not indirect_site_rules
        or len(indirect_site_rules) > MAX_INDIRECT_SITES
        or any(type(item) is not IndirectSiteRule for item in indirect_site_rules)
        or indirect_site_rules != tuple(sorted(indirect_site_rules))
        or len({item.site for item in indirect_site_rules}) != len(indirect_site_rules)
        or {item.site for item in indirect_site_rules} != set(indirect_sites)
        or any(indirect_sites[item.site] != item.terminator for item in indirect_site_rules)
    ):
        raise LiveDecoderError(
            "every decoded indirect terminator needs one exact canonical site rule"
        )
    authority_pins = tuple(item.authority_pin_sha256 for item in indirect_site_rules)
    authority_sources = tuple(
        item.authority_source_sha256 for item in indirect_site_rules
    )
    forbidden_pins = {
        object_policy_sha256,
        object_manifest_sha256,
        *object_sha256s,
        *(digest for _index, digest in decoded_object_result_sha256s),
        *(item.decode_manifest_sha256 for item in decoder_spans),
        *(item.raw_sha256 for item in decoder_spans),
    }
    if candidate_authority is not None:
        forbidden_pins.update(candidate_authority[1:4])
    if (
        len(set(authority_pins)) != len(authority_pins)
        or set(authority_pins) & forbidden_pins
        or set(authority_sources) & forbidden_pins
    ):
        raise LiveDecoderError(
            "per-site authority sources or pins are reused or decoder-derived"
        )
    for index, rule in enumerate(indirect_site_rules):
        if index % 32 == 0:
            _check_deadline(deadline, "during indirect-site authority validation")
        if any(target not in entries for target in rule.allowed_targets):
            raise LiveDecoderError("indirect target is not an exact decoded span entry")
        if rule.site == root_startup_site:
            if (
                rule.authority_kind != "root_startup_singleton"
                or rule.allowed_targets != (libc_start_main_target,)
            ):
                raise LiveDecoderError(
                    "root startup site must be singleton __libc_start_main"
                )
        elif rule.site == libc_main_call_site:
            if (
                rule.authority_kind != "libc_main_call_singleton"
                or rule.allowed_targets != (main_target,)
            ):
                raise LiveDecoderError("libc main-call site must be singleton main")
        elif rule.site.object_index in candidate_object_indexes:
            if rule.authority_kind != "independent_candidate":
                raise LiveDecoderError(
                    "candidate indirect site lacks independent per-site authority"
                )
        elif rule.authority_kind != "independent_trusted":
            raise LiveDecoderError("trusted indirect site lacks independent authority")
    if candidate_authority is not None:
        candidate_rules = tuple(
            rule
            for rule in indirect_site_rules
            if rule.authority_kind == "independent_candidate"
        )
        graph_sites = {
            site: terminator for site, terminator in candidate_authority[5]
        }
        graph_targets = set(candidate_authority[6])
        if (
            {rule.site for rule in candidate_rules} != set(graph_sites)
            or any(graph_sites[rule.site] != rule.terminator for rule in candidate_rules)
            or any(
                not set(rule.allowed_targets) <= graph_targets
                for rule in candidate_rules
            )
        ):
            raise LiveDecoderError(
                "candidate graph lacks complete independent per-site authority"
            )
    _check_deadline(deadline, "after indirect-site authority validation")


def build_live_decoder_policy(
    object_manifest: ObjectClosureManifest,
    decoded_objects: tuple[ImmutableObjectDecodeResult, ...],
    indirect_site_rules: tuple[IndirectSiteRule, ...],
    *,
    object_policy_sha256: str,
    expected_closure_sha256: str,
    root_startup_site: ObjectRelativeLocation,
    libc_start_main_target: ObjectRelativeLocation,
    libc_main_call_site: ObjectRelativeLocation,
    main_target: ObjectRelativeLocation,
    candidate_object_indexes: tuple[int, ...],
    candidate_graph: CandidateDecoderGraph | None = None,
    complete_graph: CompleteDecoderGraph | None = None,
    deadline_monotonic: float | None = None,
) -> LiveDecoderPolicy:
    """Mint a held-byte decoder policy with no global indirect allowlist."""
    deadline = _validated_deadline(deadline_monotonic)
    _check_deadline(deadline, "before decoder-policy mint")
    if type(object_manifest) is not ObjectClosureManifest:
        raise LiveDecoderError("object manifest has the wrong exact type")
    indirect_site_rules = _preflight_site_rule_capacity(
        indirect_site_rules,
        deadline_monotonic=deadline,
    )
    object_manifest_bytes = object_manifest.canonical_bytes()
    _check_deadline(deadline, "after object-manifest canonicalization")
    _digest(object_policy_sha256, "object policy digest")
    _digest(expected_closure_sha256, "expected closure digest")
    manifest_sha256 = hashlib.sha256(object_manifest_bytes).hexdigest()
    if manifest_sha256 != expected_closure_sha256:
        raise LiveDecoderError("object closure differs from independent digest pin")
    object_paths, object_sha256s, object_elf_types = _object_tables(object_manifest)
    result_rows, spans, instructions, entries, _graph_instructions = _decoded_rows(
        object_manifest,
        decoded_objects,
        deadline_monotonic=deadline,
    )
    _validate_site_rules(
        object_paths=object_paths,
        object_sha256s=object_sha256s,
        object_policy_sha256=object_policy_sha256,
        object_manifest_sha256=manifest_sha256,
        decoded_object_result_sha256s=result_rows,
        decoder_spans=spans,
        instructions=instructions,
        entries=entries,
        indirect_site_rules=indirect_site_rules,
        root_startup_site=root_startup_site,
        libc_start_main_target=libc_start_main_target,
        libc_main_call_site=libc_main_call_site,
        main_target=main_target,
        candidate_object_indexes=candidate_object_indexes,
        candidate_graph=candidate_graph,
        deadline_monotonic=deadline,
    )
    map_sha256 = _map_digest(
        object_paths=object_paths,
        object_sha256s=object_sha256s,
        object_elf_types=object_elf_types,
        decoded_object_result_sha256s=result_rows,
        decoder_spans=spans,
        deadline_monotonic=deadline,
    )
    if complete_graph is not None:
        if (
            type(complete_graph) is not CompleteDecoderGraph
            or candidate_graph is None
        ):
            raise LiveDecoderError(
                "complete graph policy binding needs the exact candidate graph"
            )
        complete_authority = complete_graph._validated_authority_components(
            deadline
        )
        if (
            complete_authority[1] != manifest_sha256
            or complete_authority[2] != map_sha256
            or complete_authority[5] != candidate_graph.graph_sha256
            or complete_authority[7]
            != tuple(rule.digest() for rule in indirect_site_rules)
        ):
            raise LiveDecoderError("complete graph differs from decoder policy")
    payload = _policy_payload(
        object_policy_sha256=object_policy_sha256,
        object_manifest_sha256=manifest_sha256,
        image_sha256=object_manifest.image_sha256,
        object_paths=object_paths,
        object_sha256s=object_sha256s,
        object_elf_types=object_elf_types,
        decoded_object_result_sha256s=result_rows,
        decoder_spans=spans,
        indirect_site_rules=indirect_site_rules,
        root_startup_site=root_startup_site,
        libc_start_main_target=libc_start_main_target,
        libc_main_call_site=libc_main_call_site,
        main_target=main_target,
        candidate_object_indexes=candidate_object_indexes,
        candidate_graph=candidate_graph,
        complete_graph=complete_graph,
        decoder_map_sha256=map_sha256,
        deadline_monotonic=deadline,
    )
    policy = LiveDecoderPolicy(
        _TOKEN,
        object_manifest=object_manifest,
        decoded_objects=decoded_objects,
        object_policy_sha256=object_policy_sha256,
        object_manifest_sha256=manifest_sha256,
        image_sha256=object_manifest.image_sha256,
        object_paths=object_paths,
        object_sha256s=object_sha256s,
        object_elf_types=object_elf_types,
        decoded_object_result_sha256s=result_rows,
        decoder_spans=spans,
        indirect_site_rules=indirect_site_rules,
        root_startup_site=root_startup_site,
        libc_start_main_target=libc_start_main_target,
        libc_main_call_site=libc_main_call_site,
        main_target=main_target,
        candidate_object_indexes=candidate_object_indexes,
        candidate_graph=candidate_graph,
        complete_graph=complete_graph,
        decoder_map_sha256=map_sha256,
        policy_sha256=hashlib.sha256(payload).hexdigest(),
    )
    policy.canonical_bytes(deadline)
    _check_deadline(deadline, "after decoder-policy mint")
    return policy


@dataclass(frozen=True, order=True, slots=True)
class RuntimeDecoderSpan:
    """One object-relative decoder span resolved through a bound load bias."""

    object_index: int
    start_virtual_address: int
    end_virtual_address: int
    load_bias: int
    runtime_start: int
    runtime_end: int
    raw_sha256: str
    decode_manifest_sha256: str

    def __post_init__(self) -> None:
        if type(self.object_index) is not int or not 0 <= self.object_index < MAX_OBJECTS:
            raise ValueError("runtime decoder object index exceeds hard capacity")
        for value, label in (
            (self.start_virtual_address, "runtime decoder virtual start"),
            (self.end_virtual_address, "runtime decoder virtual end"),
            (self.load_bias, "runtime decoder load bias"),
            (self.runtime_start, "runtime decoder absolute start"),
            (self.runtime_end, "runtime decoder absolute end"),
        ):
            _uint64(value, label, positive=label.endswith(("start", "end")))
        if (
            self.end_virtual_address <= self.start_virtual_address
            or self.runtime_end <= self.runtime_start
            or self.load_bias > _UINT64_MAX - self.start_virtual_address
            or self.load_bias > _UINT64_MAX - self.end_virtual_address
            or self.runtime_start != self.load_bias + self.start_virtual_address
            or self.runtime_end != self.load_bias + self.end_virtual_address
        ):
            raise ValueError("runtime decoder span arithmetic is inconsistent")
        _digest(self.raw_sha256, "runtime decoder raw digest")
        _digest(self.decode_manifest_sha256, "runtime decoder manifest digest")

    def canonical_payload(self) -> dict[str, object]:
        return {
            "decode_manifest_sha256": self.decode_manifest_sha256,
            "end_virtual_address": self.end_virtual_address,
            "load_bias": self.load_bias,
            "object_index": self.object_index,
            "raw_sha256": self.raw_sha256,
            "runtime_end": self.runtime_end,
            "runtime_start": self.runtime_start,
            "start_virtual_address": self.start_virtual_address,
        }


@dataclass(frozen=True, order=True, slots=True)
class RuntimeDecoderInstruction:
    """One complete-graph instruction resolved through exact load bias."""

    location: ObjectRelativeLocation
    size: int
    stack_delta: int | None
    load_bias: int
    runtime_address: int
    terminator: str
    fallthrough_rip: int | None
    direct_target_rip: int | None
    byte_digest: str
    rsp_transform: (
        ExactRspTransform
        | ExactRegisterRspTransform
        | ExactDynamicRspTransform
        | None
    ) = None
    ssp_transform: ExactSspTransform | None = None

    def __post_init__(self) -> None:
        if type(self.location) is not ObjectRelativeLocation:
            raise ValueError("runtime graph location has the wrong exact type")
        self.location.__post_init__()
        if type(self.size) is not int or not 1 <= self.size <= 15:
            raise ValueError("runtime graph instruction size must be 1..15")
        if self.rsp_transform is not None and type(self.rsp_transform) not in {
            ExactRspTransform,
            ExactRegisterRspTransform,
            ExactDynamicRspTransform,
        }:
            raise ValueError("runtime graph RSP transform has wrong exact type")
        if (
            self.ssp_transform is not None
            and type(self.ssp_transform) is not ExactSspTransform
        ):
            raise ValueError("runtime graph SSP transform has wrong exact type")
        dynamic_count = int(self.rsp_transform is not None) + int(
            self.ssp_transform is not None
        )
        if dynamic_count:
            if dynamic_count != 1 or self.stack_delta is not None:
                raise ValueError(
                    "dynamic runtime graph effect must own one transform"
                )
        elif (
            type(self.stack_delta) is not int
            or not _INT64_MIN <= self.stack_delta <= _INT64_MAX
        ):
            raise ValueError("runtime graph stack delta must fit int64")
        _uint64(self.load_bias, "runtime graph load bias")
        _uint64(
            self.runtime_address,
            "runtime graph instruction address",
            positive=True,
        )
        if (
            self.location.virtual_address > _UINT64_MAX - self.load_bias
            or self.runtime_address
            != self.load_bias + self.location.virtual_address
            or self.runtime_address > _UINT64_MAX - self.size
        ):
            raise ValueError("runtime graph instruction arithmetic is stale")
        if type(self.terminator) is not str:
            raise ValueError("runtime graph terminator has the wrong exact type")
        continuing = {
            "none",
            "call_direct",
            "call_indirect",
            "conditional",
            "syscall",
        }
        if self.terminator in continuing:
            _uint64(
                self.fallthrough_rip,
                "runtime graph fallthrough",
                positive=True,
            )
            if self.fallthrough_rip != self.runtime_address + self.size:
                raise ValueError(
                    "runtime graph continuing instruction lacks fallthrough"
                )
        elif self.terminator in {
            "jump_direct",
            "jump_indirect",
            "ret",
            "trap",
        }:
            if self.fallthrough_rip is not None:
                raise ValueError(
                    "runtime graph terminating instruction has fallthrough"
                )
        else:
            raise ValueError("runtime graph terminator is unsupported")
        if self.terminator in {"call_direct", "jump_direct", "conditional"}:
            _uint64(
                self.direct_target_rip,
                "runtime graph direct target",
                positive=True,
            )
        elif self.direct_target_rip is not None:
            raise ValueError("runtime graph non-direct node has direct target")
        _digest(self.byte_digest, "runtime graph instruction digest")

    @property
    def runtime_end(self) -> int:
        return self.runtime_address + self.size

    def canonical_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "byte_digest": self.byte_digest,
            "direct_target_rip": self.direct_target_rip,
            "fallthrough_rip": self.fallthrough_rip,
            "load_bias": self.load_bias,
            "location": self.location.canonical_payload(),
            "runtime_address": self.runtime_address,
            "runtime_end": self.runtime_end,
            "size": self.size,
            "stack_delta": self.stack_delta,
            "terminator": self.terminator,
        }
        if self.rsp_transform is not None:
            payload["rsp_transform"] = self.rsp_transform.canonical_payload()
        if self.ssp_transform is not None:
            payload["ssp_transform"] = self.ssp_transform.canonical_payload()
        return payload


def _runtime_spans(
    policy: LiveDecoderPolicy,
    object_seal: RuntimeObjectSeal,
    *,
    deadline_monotonic: float | None = None,
) -> tuple[RuntimeDecoderSpan, ...]:
    deadline = _validated_deadline(deadline_monotonic)
    load_biases = dict(object_seal.load_biases)
    held_by_index = {item.object_index: item for item in object_seal.held_objects}
    rows: list[RuntimeDecoderSpan] = []
    for span_index, span in enumerate(policy.decoder_spans):
        if span_index % 64 == 0:
            _check_deadline(deadline, "during runtime decoder-span binding")
        index = span.location.object_index
        bias = load_biases[index]
        start = span.location.virtual_address
        end = span.end_virtual_address
        if bias > _UINT64_MAX - end:
            raise LiveDecoderError("decoder runtime span overflows uint64")
        runtime_start = bias + start
        runtime_end = bias + end
        held = held_by_index[index]
        coverage_rows: list[tuple[int, int]] = []
        for map_index, item in enumerate(object_seal.maps):
            if map_index % 256 == 0:
                _check_deadline(deadline, "during runtime map coverage binding")
            if (
                item.executable
                and item.map_file_device == held.device
                and item.map_file_inode == held.inode
            ):
                coverage_rows.append((item.start, item.end))
        coverage = tuple(sorted(coverage_rows))
        cursor = runtime_start
        for coverage_index, (map_start, map_end) in enumerate(coverage):
            if coverage_index % 256 == 0:
                _check_deadline(deadline, "during runtime span coverage validation")
            if map_end <= cursor:
                continue
            if map_start > cursor:
                break
            cursor = min(runtime_end, map_end)
            if cursor == runtime_end:
                break
        if cursor != runtime_end:
            raise LiveDecoderError("decoder span lacks exact executable-map coverage")
        rows.append(
            RuntimeDecoderSpan(
                index,
                start,
                end,
                bias,
                runtime_start,
                runtime_end,
                span.raw_sha256,
                span.decode_manifest_sha256,
            )
        )
    _check_deadline(deadline, "after runtime decoder-span binding")
    return tuple(rows)


def _runtime_graph_instructions(
    policy: LiveDecoderPolicy,
    runtime_object_seal: RuntimeObjectSeal,
    runtime_spans: tuple[RuntimeDecoderSpan, ...],
    *,
    deadline_monotonic: float | None = None,
) -> tuple[RuntimeDecoderInstruction, ...]:
    """Resolve a complete held graph through one exact runtime object seal."""
    deadline = _validated_deadline(deadline_monotonic)
    graph = policy._complete_graph
    if graph is None:
        if policy.complete_decoder_graph is not False:
            raise LiveDecoderError("runtime graph policy completeness is stale")
        return ()
    if (
        type(graph) is not CompleteDecoderGraph
        or policy.complete_decoder_graph is not True
        or policy.complete_graph_sha256 != graph.graph_sha256
    ):
        raise LiveDecoderError("runtime graph complete policy is stale")
    exact_rows = graph._validated_instructions(deadline)
    biases = dict(runtime_object_seal.load_biases)
    _check_deadline(deadline, "before runtime graph span grouping")
    grouped_spans: dict[int, list[RuntimeDecoderSpan]] = {
        object_index: [] for object_index in range(len(policy.object_paths))
    }
    for span_index, span in enumerate(runtime_spans):
        if span_index % 64 == 0:
            _check_deadline(deadline, "during runtime graph span grouping")
        object_spans = grouped_spans.get(span.object_index)
        if object_spans is None:
            raise LiveDecoderError("runtime graph span has an unknown object")
        object_spans.append(span)
    spans_by_object = {
        object_index: tuple(object_spans)
        for object_index, object_spans in grouped_spans.items()
    }
    _check_deadline(deadline, "after runtime graph span grouping")
    span_indexes = {index: 0 for index in spans_by_object}
    rows: list[RuntimeDecoderInstruction] = []
    runtime_addresses: set[int] = set()

    def absolute(
        location: ObjectRelativeLocation | None,
        *,
        object_index: int,
        load_bias: int,
    ) -> int | None:
        if location is None:
            return None
        if location.object_index != object_index:
            raise LiveDecoderError("runtime graph local edge changed object")
        if location.virtual_address > _UINT64_MAX - load_bias:
            raise LiveDecoderError("runtime graph edge overflows uint64")
        return load_bias + location.virtual_address

    for index, instruction in enumerate(exact_rows):
        if index % 256 == 0:
            _check_deadline(deadline, "during runtime graph resolution")
        object_index = instruction.location.object_index
        if object_index not in biases:
            raise LiveDecoderError("runtime graph object lacks a load bias")
        object_spans = spans_by_object[object_index]
        span_index = span_indexes[object_index]
        while (
            span_index < len(object_spans)
            and object_spans[span_index].end_virtual_address
            <= instruction.location.virtual_address
        ):
            span_index += 1
        span_indexes[object_index] = span_index
        if span_index >= len(object_spans):
            raise LiveDecoderError("runtime graph instruction lacks bound span")
        span = object_spans[span_index]
        if not (
            span.start_virtual_address
            <= instruction.location.virtual_address
            < instruction.end_virtual_address
            <= span.end_virtual_address
        ):
            raise LiveDecoderError("runtime graph instruction leaves bound span")
        bias = biases[object_index]
        runtime_address = absolute(
            instruction.location,
            object_index=object_index,
            load_bias=bias,
        )
        if runtime_address is None or runtime_address in runtime_addresses:
            raise LiveDecoderError("runtime graph address is absent or duplicated")
        runtime_addresses.add(runtime_address)
        rows.append(
            RuntimeDecoderInstruction(
                instruction.location,
                instruction.size,
                instruction.stack_delta,
                bias,
                runtime_address,
                instruction.terminator,
                absolute(
                    instruction.fallthrough,
                    object_index=object_index,
                    load_bias=bias,
                ),
                absolute(
                    instruction.direct_target,
                    object_index=object_index,
                    load_bias=bias,
                ),
                instruction.byte_digest,
                instruction.rsp_transform,
                instruction.ssp_transform,
            )
        )
    canonical = tuple(rows)
    if len(canonical) != graph.instruction_count:
        raise LiveDecoderError("runtime graph instruction count is stale")
    _check_deadline(deadline, "after runtime graph resolution")
    return canonical


def _runtime_graph_contract(
    instructions: tuple[RuntimeDecoderInstruction, ...],
) -> tuple[int, str, bytes]:
    dynamic = any(
        instruction.rsp_transform is not None
        or instruction.ssp_transform is not None
        for instruction in instructions
    )
    if dynamic:
        return (
            RUNTIME_GRAPH_DYNAMIC_SCHEMA_VERSION,
            RUNTIME_GRAPH_DYNAMIC_BACKEND,
            b"c-models-runtime-complete-decoder-graph-v3\0",
        )
    return (
        RUNTIME_GRAPH_SCHEMA_VERSION,
        RUNTIME_GRAPH_BACKEND,
        b"c-models-runtime-complete-decoder-graph-v2\0",
    )


def _runtime_graph_digest(
    *,
    policy_sha256: str,
    runtime_object_seal_sha256: str,
    complete_graph_sha256: str,
    instructions: tuple[RuntimeDecoderInstruction, ...],
    deadline_monotonic: float | None = None,
) -> str:
    deadline = _validated_deadline(deadline_monotonic)
    _check_deadline(deadline, "before runtime graph digest construction")
    schema_version, backend, domain = _runtime_graph_contract(instructions)
    encoder = json.JSONEncoder(
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    hasher = hashlib.sha256(domain)
    encoded_size = 0

    def update(encoded: bytes) -> None:
        nonlocal encoded_size
        encoded_size += len(encoded)
        if encoded_size > MAX_POLICY_BYTES:
            raise LiveDecoderError(
                "runtime complete decoder graph exceeds hard byte capacity"
            )
        hasher.update(encoded)

    def encode(value: object) -> bytes:
        return encoder.encode(value).encode("ascii")

    update(b'{"backend":')
    update(encode(backend))
    update(b',"complete_graph_sha256":')
    update(encode(complete_graph_sha256))
    update(b',"instructions":[')
    for index, instruction in enumerate(instructions):
        if index % 32 == 0:
            _check_deadline(deadline, "during runtime graph digest construction")
        if index:
            update(b",")
        update(encode(instruction.canonical_payload()))
    update(b'],"policy_sha256":')
    update(encode(policy_sha256))
    update(b',"runtime_object_seal_sha256":')
    update(encode(runtime_object_seal_sha256))
    update(b',"schema_version":')
    update(encode(schema_version))
    update(b"}")
    _check_deadline(deadline, "after runtime graph digest construction")
    return hasher.hexdigest()


def _seal_payload(
    *,
    policy_sha256: str,
    runtime_object_seal_sha256: str,
    snapshot_pid: int,
    snapshot_start_time_ticks: int,
    snapshot_sha256: str,
    load_biases: tuple[tuple[int, int], ...],
    runtime_spans: tuple[RuntimeDecoderSpan, ...],
    complete_graph_sha256: str | None,
    runtime_graph_sha256: str | None,
    runtime_graph_instruction_count: int,
    runtime_graph_schema_version: int | None,
    runtime_graph_backend: str | None,
    deadline_monotonic: float | None = None,
) -> bytes:
    deadline = _validated_deadline(deadline_monotonic)
    span_rows: list[dict[str, object]] = []
    for index, item in enumerate(runtime_spans):
        if index % 64 == 0:
            _check_deadline(deadline, "during runtime-seal span construction")
        span_rows.append(item.canonical_payload())
    payload = {
        "backend": SEAL_BACKEND,
        "confinement_complete": False,
        "gap_free_history": False,
        "live_collector_provenance_bound": False,
        "load_biases": [list(item) for item in load_biases],
        "load_biases_bound": True,
        "non_authoritative": True,
        "policy_sha256": policy_sha256,
        "rollout_authority": False,
        "runtime_object_seal_bound": True,
        "runtime_object_seal_sha256": runtime_object_seal_sha256,
        "runtime_spans": span_rows,
        "schema_version": SEAL_SCHEMA_VERSION,
        "snapshot_pid": snapshot_pid,
        "snapshot_sha256": snapshot_sha256,
        "snapshot_start_time_ticks": snapshot_start_time_ticks,
        "verifier_authority": False,
    }
    if complete_graph_sha256 is not None:
        payload.update({
            "complete_decoder_graph": True,
            "complete_graph_sha256": complete_graph_sha256,
            "runtime_complete_graph_backend": runtime_graph_backend,
            "runtime_complete_graph_bound": True,
            "runtime_complete_graph_schema_version": (
                runtime_graph_schema_version
            ),
            "runtime_graph_instruction_count": (
                runtime_graph_instruction_count
            ),
            "runtime_graph_sha256": runtime_graph_sha256,
        })
    return _canonical_json_bytes(
        payload,
        label="live decoder runtime seal",
        deadline_monotonic=deadline,
    )


@dataclass(frozen=True, slots=True, weakref_slot=True, init=False)
class LiveDecoderSeal:
    """Pure binding of one decoder policy to one complete runtime object seal."""

    policy_sha256: str
    runtime_object_seal_sha256: str
    snapshot_pid: int
    snapshot_start_time_ticks: int
    snapshot_sha256: str
    load_biases: tuple[tuple[int, int], ...]
    runtime_spans: tuple[RuntimeDecoderSpan, ...]
    complete_graph_sha256: str | None
    runtime_graph_sha256: str | None
    runtime_graph_instruction_count: int
    runtime_complete_graph_schema_version: int | None
    runtime_complete_graph_backend: str | None
    seal_sha256: str
    schema_version: int
    backend: str
    runtime_object_seal_bound: bool
    load_biases_bound: bool
    complete_decoder_graph: bool
    runtime_complete_graph_bound: bool
    live_collector_provenance_bound: bool
    gap_free_history: bool
    confinement_complete: bool
    non_authoritative: bool
    verifier_authority: bool
    rollout_authority: bool
    _policy: LiveDecoderPolicy = field(repr=False, compare=False)
    _runtime_object_seal: RuntimeObjectSeal = field(repr=False, compare=False)
    _runtime_graph_instructions: tuple[RuntimeDecoderInstruction, ...] = field(
        repr=False,
        compare=False,
    )
    _provenance: object = field(repr=False, compare=False)
    _minted_seal_sha256: str = field(repr=False, compare=False)
    _mint_witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        policy: LiveDecoderPolicy,
        runtime_object_seal: RuntimeObjectSeal,
        runtime_spans: tuple[RuntimeDecoderSpan, ...],
        runtime_graph_instructions: tuple[RuntimeDecoderInstruction, ...],
        runtime_graph_sha256: str | None,
        seal_sha256: str,
    ) -> None:
        if token is not _SEAL_TOKEN:
            raise TypeError("LiveDecoderSeal is minted by runtime binding")
        mint_witness = _retain_mint(self, "seal", seal_sha256)
        values = {
            "policy_sha256": policy.policy_sha256,
            "runtime_object_seal_sha256": runtime_object_seal.seal_sha256,
            "snapshot_pid": runtime_object_seal.snapshot_pid,
            "snapshot_start_time_ticks": runtime_object_seal.snapshot_start_time_ticks,
            "snapshot_sha256": runtime_object_seal.snapshot_sha256,
            "load_biases": runtime_object_seal.load_biases,
            "runtime_spans": runtime_spans,
            "complete_graph_sha256": policy.complete_graph_sha256,
            "runtime_graph_sha256": runtime_graph_sha256,
            "runtime_graph_instruction_count": len(runtime_graph_instructions),
            "runtime_complete_graph_schema_version": (
                _runtime_graph_contract(runtime_graph_instructions)[0]
                if policy.complete_decoder_graph
                else None
            ),
            "runtime_complete_graph_backend": (
                _runtime_graph_contract(runtime_graph_instructions)[1]
                if policy.complete_decoder_graph
                else None
            ),
            "seal_sha256": seal_sha256,
            "schema_version": SEAL_SCHEMA_VERSION,
            "backend": SEAL_BACKEND,
            "runtime_object_seal_bound": True,
            "load_biases_bound": True,
            "complete_decoder_graph": policy.complete_decoder_graph,
            "runtime_complete_graph_bound": policy.complete_decoder_graph,
            "live_collector_provenance_bound": False,
            "gap_free_history": False,
            "confinement_complete": False,
            "non_authoritative": True,
            "verifier_authority": False,
            "rollout_authority": False,
            "_policy": policy,
            "_runtime_object_seal": runtime_object_seal,
            "_runtime_graph_instructions": runtime_graph_instructions,
            "_provenance": token,
            "_minted_seal_sha256": seal_sha256,
            "_mint_witness": mint_witness,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)

    def canonical_bytes(
        self,
        deadline_monotonic: float | None = None,
    ) -> bytes:
        deadline = _validated_deadline(deadline_monotonic)
        _check_deadline(deadline, "before decoder-seal validation")
        if (
            self._provenance is not _SEAL_TOKEN
            or self._minted_seal_sha256 != self.seal_sha256
            or not _mint_is_current(
                self,
                "seal",
                self._minted_seal_sha256,
                self._mint_witness,
            )
            or type(self._policy) is not LiveDecoderPolicy
            or type(self._runtime_object_seal) is not RuntimeObjectSeal
            or self.schema_version != SEAL_SCHEMA_VERSION
            or self.backend != SEAL_BACKEND
            or self.runtime_object_seal_bound is not True
            or self.load_biases_bound is not True
            or type(self.complete_decoder_graph) is not bool
            or self.complete_decoder_graph
            is not self._policy.complete_decoder_graph
            or type(self.runtime_complete_graph_bound) is not bool
            or self.runtime_complete_graph_bound
            is not self._policy.complete_decoder_graph
            or type(self.runtime_graph_instruction_count) is not int
            or self.live_collector_provenance_bound is not False
            or self.gap_free_history is not False
            or self.confinement_complete is not False
            or self.non_authoritative is not True
            or self.verifier_authority is not False
            or self.rollout_authority is not False
            or type(self._runtime_graph_instructions) is not tuple
        ):
            raise LiveDecoderError("live decoder seal provenance or flags are stale")
        private_runtime_graph_count = len(self._runtime_graph_instructions)
        if (
            private_runtime_graph_count != self.runtime_graph_instruction_count
            or private_runtime_graph_count > MAX_DECODED_INSTRUCTIONS
        ):
            raise LiveDecoderError(
                "live decoder private runtime graph exceeds its exact capacity"
            )
        for index, instruction in enumerate(self._runtime_graph_instructions):
            if index % 256 == 0:
                _check_deadline(
                    deadline,
                    "during private runtime graph revalidation",
                )
            if type(instruction) is not RuntimeDecoderInstruction:
                raise LiveDecoderError(
                    "live decoder private runtime graph has a wrong row type"
                )
            try:
                instruction.__post_init__()
            except (TypeError, ValueError) as exc:
                raise LiveDecoderError(
                    "live decoder private runtime graph is stale"
                ) from exc
        if self.complete_decoder_graph:
            if (
                type(self.complete_graph_sha256) is not str
                or _SHA256_RE.fullmatch(self.complete_graph_sha256) is None
                or self.complete_graph_sha256
                != self._policy.complete_graph_sha256
                or type(self.runtime_graph_sha256) is not str
                or _SHA256_RE.fullmatch(self.runtime_graph_sha256) is None
                or type(self.runtime_graph_instruction_count) is not int
                or not 0 < self.runtime_graph_instruction_count
                <= MAX_DECODED_INSTRUCTIONS
                or type(self.runtime_complete_graph_schema_version) is not int
                or type(self.runtime_complete_graph_backend) is not str
                or (
                    self.runtime_complete_graph_schema_version,
                    self.runtime_complete_graph_backend,
                )
                != _runtime_graph_contract(self._runtime_graph_instructions)[:2]
            ):
                raise LiveDecoderError(
                    "live decoder complete runtime graph is stale"
                )
        elif (
            self.complete_graph_sha256 is not None
            or self.runtime_graph_sha256 is not None
            or self.runtime_graph_instruction_count != 0
            or self.runtime_complete_graph_schema_version is not None
            or self.runtime_complete_graph_backend is not None
            or self._runtime_graph_instructions
        ):
            raise LiveDecoderError(
                "live decoder gained an unbound complete runtime graph"
            )
        self._policy.canonical_bytes(deadline)
        self._runtime_object_seal.canonical_bytes()
        _check_deadline(deadline, "after runtime object-seal canonicalization")
        _digest(self.policy_sha256, "runtime decoder policy digest")
        _digest(
            self.runtime_object_seal_sha256,
            "runtime decoder object-seal digest",
        )
        _digest(self.snapshot_sha256, "runtime decoder snapshot digest")
        _digest(self.seal_sha256, "runtime decoder seal digest")
        spans = _validate_runtime_binding(
            self._policy,
            self._runtime_object_seal,
            deadline_monotonic=deadline,
            dependencies_validated=True,
        )
        runtime_graph = _runtime_graph_instructions(
            self._policy,
            self._runtime_object_seal,
            spans,
            deadline_monotonic=deadline,
        )
        runtime_graph_sha256 = (
            None
            if not runtime_graph
            else _runtime_graph_digest(
                policy_sha256=self.policy_sha256,
                runtime_object_seal_sha256=self.runtime_object_seal_sha256,
                complete_graph_sha256=cast(str, self.complete_graph_sha256),
                instructions=runtime_graph,
                deadline_monotonic=deadline,
            )
        )
        binding_stale = (
            self.policy_sha256 != self._policy.policy_sha256
            or self.runtime_object_seal_sha256
            != self._runtime_object_seal.seal_sha256
            or self.snapshot_pid != self._runtime_object_seal.snapshot_pid
            or self.snapshot_start_time_ticks
            != self._runtime_object_seal.snapshot_start_time_ticks
            or self.snapshot_sha256 != self._runtime_object_seal.snapshot_sha256
            or self.load_biases != self._runtime_object_seal.load_biases
            or self.runtime_graph_instruction_count != len(runtime_graph)
            or self.runtime_graph_sha256 != runtime_graph_sha256
        )
        if not binding_stale:
            if deadline is None:
                binding_stale = self.runtime_spans != spans
            else:
                _check_deadline(deadline, "before runtime span equality validation")
                if len(self.runtime_spans) != len(spans):
                    binding_stale = True
                else:
                    for index, (held_span, rebuilt_span) in enumerate(
                        zip(self.runtime_spans, spans, strict=True)
                    ):
                        if index % 256 == 0:
                            _check_deadline(
                                deadline,
                                "during runtime span equality validation",
                            )
                        if held_span != rebuilt_span:
                            binding_stale = True
                            break
        if not binding_stale:
            if deadline is None:
                binding_stale = self._runtime_graph_instructions != runtime_graph
            else:
                _check_deadline(
                    deadline,
                    "before runtime graph equality validation",
                )
                if len(self._runtime_graph_instructions) != len(runtime_graph):
                    binding_stale = True
                else:
                    for index, (
                        held_instruction,
                        rebuilt_instruction,
                    ) in enumerate(
                        zip(
                            self._runtime_graph_instructions,
                            runtime_graph,
                            strict=True,
                        )
                    ):
                        if index % 256 == 0:
                            _check_deadline(
                                deadline,
                                "during runtime graph equality validation",
                            )
                        if held_instruction != rebuilt_instruction:
                            binding_stale = True
                            break
        if binding_stale:
            raise LiveDecoderError("live decoder runtime binding is stale")
        payload = _seal_payload(
            policy_sha256=self.policy_sha256,
            runtime_object_seal_sha256=self.runtime_object_seal_sha256,
            snapshot_pid=self.snapshot_pid,
            snapshot_start_time_ticks=self.snapshot_start_time_ticks,
            snapshot_sha256=self.snapshot_sha256,
            load_biases=self.load_biases,
            runtime_spans=self.runtime_spans,
            complete_graph_sha256=self.complete_graph_sha256,
            runtime_graph_sha256=self.runtime_graph_sha256,
            runtime_graph_instruction_count=(
                self.runtime_graph_instruction_count
            ),
            runtime_graph_schema_version=(
                self.runtime_complete_graph_schema_version
            ),
            runtime_graph_backend=self.runtime_complete_graph_backend,
            deadline_monotonic=deadline,
        )
        _check_deadline(deadline, "before decoder-seal digest validation")
        if hashlib.sha256(payload).hexdigest() != self.seal_sha256:
            raise LiveDecoderError("live decoder runtime seal digest mismatch")
        _check_deadline(deadline, "after decoder-seal digest validation")
        return payload

    def digest(self, deadline_monotonic: float | None = None) -> str:
        payload = self.canonical_bytes(deadline_monotonic)
        _check_deadline(deadline_monotonic, "before decoder-seal digest")
        return hashlib.sha256(payload).hexdigest()

    def absolute(self, location: ObjectRelativeLocation) -> int:
        if type(location) is not ObjectRelativeLocation:
            raise LiveDecoderError("absolute decoder location has the wrong type")
        biases = dict(self.load_biases)
        if location.object_index not in biases:
            raise LiveDecoderError("absolute decoder location is outside object set")
        bias = biases[location.object_index]
        if bias > _UINT64_MAX - location.virtual_address:
            raise LiveDecoderError("absolute decoder location overflows uint64")
        return bias + location.virtual_address

    def allows_indirect_target(self, site_rip: int, target_rip: int) -> bool:
        if type(site_rip) is not int or type(target_rip) is not int:
            return False
        for rule in self._policy.indirect_site_rules:
            if self.absolute(rule.site) == site_rip:
                return any(
                    self.absolute(target) == target_rip
                    for target in rule.allowed_targets
                )
        return False

    def candidate_indirect_site_targets(
        self,
        deadline_monotonic: float | None = None,
    ) -> tuple[tuple[int, tuple[int, ...]], ...]:
        """Resolve exact candidate-only site rules through the bound load biases."""
        deadline = _validated_deadline(deadline_monotonic)
        self.canonical_bytes(deadline)
        if (
            self._policy.candidate_graph_complete is not True
            or self._policy.candidate_indirect_targets_bound is not True
        ):
            raise LiveDecoderError("candidate graph authority is not bound")
        rows: list[tuple[int, tuple[int, ...]]] = []
        for index, rule in enumerate(self._policy.indirect_site_rules):
            if index % 32 == 0:
                _check_deadline(deadline, "during candidate site resolution")
            if rule.authority_kind != "independent_candidate":
                continue
            rows.append((
                self.absolute(rule.site),
                tuple(self.absolute(target) for target in rule.allowed_targets),
            ))
        canonical = tuple(sorted(rows))
        if len({site for site, _targets in canonical}) != len(canonical):
            raise LiveDecoderError("candidate runtime sites are duplicated")
        _check_deadline(deadline, "after candidate site resolution")
        return canonical

    def complete_runtime_graph(
        self,
        deadline_monotonic: float | None = None,
    ) -> tuple[RuntimeDecoderInstruction, ...]:
        """Return the revalidated ASLR-resolved complete graph."""
        deadline = _validated_deadline(deadline_monotonic)
        self.canonical_bytes(deadline)
        if (
            self.complete_decoder_graph is not True
            or self.runtime_complete_graph_bound is not True
        ):
            raise LiveDecoderError("complete runtime graph is not bound")
        return self._runtime_graph_instructions

    def complete_runtime_block_inputs(
        self,
        deadline_monotonic: float | None = None,
    ) -> tuple[
        tuple[RuntimeDecoderInstruction, ...],
        tuple[int, ...],
        tuple[tuple[int, tuple[int, ...]], ...],
    ]:
        """Return one revalidated primitive view for block-index derivation.

        The view contains only the sealed runtime nodes, independently bound
        root entries, and exact per-site indirect target sets.  It grants no
        observation or collector provenance; callers must derive and validate
        their own bounded immutable index before any resume.
        """
        deadline = _validated_deadline(deadline_monotonic)
        self.canonical_bytes(deadline)
        graph = self._policy._complete_graph
        if (
            self.complete_decoder_graph is not True
            or self.runtime_complete_graph_bound is not True
            or type(graph) is not CompleteDecoderGraph
        ):
            raise LiveDecoderError("complete runtime block inputs are not bound")
        biases = dict(self.load_biases)

        def absolute(location: ObjectRelativeLocation) -> int:
            bias = biases.get(location.object_index)
            if bias is None or location.virtual_address > _UINT64_MAX - bias:
                raise LiveDecoderError(
                    "runtime block input location lacks an exact load bias"
                )
            return bias + location.virtual_address

        roots = tuple(sorted(absolute(root) for root in graph.root_entries))
        site_rows: list[tuple[int, tuple[int, ...]]] = []
        for index, rule in enumerate(self._policy.indirect_site_rules):
            if index % 32 == 0:
                _check_deadline(deadline, "during runtime block-site binding")
            site_rows.append((
                absolute(rule.site),
                tuple(absolute(target) for target in rule.allowed_targets),
            ))
        sites = tuple(sorted(site_rows))
        if (
            len(set(roots)) != len(roots)
            or len({site for site, _targets in sites}) != len(sites)
        ):
            raise LiveDecoderError("runtime block inputs are duplicated")
        _check_deadline(deadline, "after runtime block-input binding")
        instructions = tuple(sorted(
            self._runtime_graph_instructions,
            key=lambda instruction: instruction.runtime_address,
        ))
        return instructions, roots, sites

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("LiveDecoderSeal cannot be serialized as authority")


def _validate_runtime_binding(
    policy: LiveDecoderPolicy,
    runtime_object_seal: RuntimeObjectSeal,
    *,
    deadline_monotonic: float | None = None,
    dependencies_validated: bool = False,
) -> tuple[RuntimeDecoderSpan, ...]:
    deadline = _validated_deadline(deadline_monotonic)
    _check_deadline(deadline, "before runtime decoder binding")
    if type(policy) is not LiveDecoderPolicy:
        raise LiveDecoderError("decoder policy has the wrong exact type")
    if type(runtime_object_seal) is not RuntimeObjectSeal:
        raise LiveDecoderError("runtime object seal has the wrong exact type")
    if not dependencies_validated:
        policy.canonical_bytes(deadline)
        runtime_object_seal.canonical_bytes()
        _check_deadline(deadline, "after runtime binding dependencies")
    if (
        runtime_object_seal.closure_sha256 != policy.object_manifest_sha256
        or runtime_object_seal.snapshot_pid is None
        or runtime_object_seal.snapshot_start_time_ticks is None
        or runtime_object_seal.snapshot_sha256 is None
    ):
        raise LiveDecoderError("runtime object seal lacks exact closure/snapshot binding")
    held = runtime_object_seal.held_objects
    if (
        len(held) != len(policy.object_paths)
        or any(
            item.object_index != index
            or item.canonical_path != policy.object_paths[index]
            or item.sha256 != policy.object_sha256s[index]
            for index, item in enumerate(held)
        )
    ):
        raise LiveDecoderError("runtime held objects differ from decoder object table")
    load_biases = runtime_object_seal.load_biases
    if (
        type(load_biases) is not tuple
        or any(
            type(item) is not tuple
            or len(item) != 2
            or type(item[0]) is not int
            or type(item[1]) is not int
            for item in load_biases
        )
        or load_biases != tuple(sorted(load_biases))
        or tuple(index for index, _bias in load_biases)
        != tuple(range(len(policy.object_paths)))
    ):
        raise LiveDecoderError("runtime decoder load biases are not exact and complete")
    for row_index, ((index, bias), elf_type) in enumerate(
        zip(load_biases, policy.object_elf_types, strict=True)
    ):
        if row_index % 16 == 0:
            _check_deadline(deadline, "during runtime load-bias validation")
        _uint64(bias, "runtime decoder load bias")
        if elf_type == "ET_EXEC" and bias != 0:
            raise LiveDecoderError("ET_EXEC decoder load bias must be zero")
        if elf_type == "ET_DYN" and bias % runtime_object_seal.kernel_policy.page_size:
            raise LiveDecoderError("ET_DYN decoder load bias must be page aligned")
        if index >= len(policy.object_paths):
            raise LiveDecoderError("runtime decoder load bias index is outside policy")
    return _runtime_spans(
        policy,
        runtime_object_seal,
        deadline_monotonic=deadline,
    )


def bind_live_decoder_runtime(
    policy: LiveDecoderPolicy,
    runtime_object_seal: RuntimeObjectSeal,
    *,
    deadline_monotonic: float | None = None,
) -> LiveDecoderSeal:
    """Bind exact decoder spans to one complete runtime object/load-bias seal."""
    deadline = _validated_deadline(deadline_monotonic)
    _check_deadline(deadline, "before decoder runtime mint")
    spans = _validate_runtime_binding(
        policy,
        runtime_object_seal,
        deadline_monotonic=deadline,
    )
    snapshot_pid = runtime_object_seal.snapshot_pid
    snapshot_start = runtime_object_seal.snapshot_start_time_ticks
    snapshot_sha256 = runtime_object_seal.snapshot_sha256
    if (
        type(snapshot_pid) is not int
        or type(snapshot_start) is not int
        or type(snapshot_sha256) is not str
    ):
        raise LiveDecoderError("runtime snapshot binding lost exact primitive types")
    runtime_graph = _runtime_graph_instructions(
        policy,
        runtime_object_seal,
        spans,
        deadline_monotonic=deadline,
    )
    runtime_graph_sha256 = (
        None
        if not runtime_graph
        else _runtime_graph_digest(
            policy_sha256=policy.policy_sha256,
            runtime_object_seal_sha256=runtime_object_seal.seal_sha256,
            complete_graph_sha256=cast(str, policy.complete_graph_sha256),
            instructions=runtime_graph,
            deadline_monotonic=deadline,
        )
    )
    runtime_graph_schema_version = (
        None if not runtime_graph else _runtime_graph_contract(runtime_graph)[0]
    )
    runtime_graph_backend = (
        None if not runtime_graph else _runtime_graph_contract(runtime_graph)[1]
    )
    payload = _seal_payload(
        policy_sha256=policy.policy_sha256,
        runtime_object_seal_sha256=runtime_object_seal.seal_sha256,
        snapshot_pid=snapshot_pid,
        snapshot_start_time_ticks=snapshot_start,
        snapshot_sha256=snapshot_sha256,
        load_biases=runtime_object_seal.load_biases,
        runtime_spans=spans,
        complete_graph_sha256=policy.complete_graph_sha256,
        runtime_graph_sha256=runtime_graph_sha256,
        runtime_graph_instruction_count=len(runtime_graph),
        runtime_graph_schema_version=runtime_graph_schema_version,
        runtime_graph_backend=runtime_graph_backend,
        deadline_monotonic=deadline,
    )
    seal = LiveDecoderSeal(
        _SEAL_TOKEN,
        policy=policy,
        runtime_object_seal=runtime_object_seal,
        runtime_spans=spans,
        runtime_graph_instructions=runtime_graph,
        runtime_graph_sha256=runtime_graph_sha256,
        seal_sha256=hashlib.sha256(payload).hexdigest(),
    )
    seal.canonical_bytes(deadline)
    _check_deadline(deadline, "after decoder runtime mint")
    return seal
