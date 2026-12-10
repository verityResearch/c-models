"""Root-stopped runtime relocation and reserved-PLTGOT binding.

Phase 1D5D8I3G consumes the exact held I3A disposition and one authenticated
runtime-object snapshot.  It reads every dynamic-relocation destination and
every ABI-reserved PLTGOT word twice without resuming the tracee, rejects any
morph, and derives code-pointer targets from the independently held executable
segments.  This remains non-authoritative: it does not claim a complete decoder
graph, history, confinement, verifier, or rollout authority.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
import math
import re
import threading
import time
from typing import Callable, NoReturn
import weakref

from .forward_edge_control_relocations import (
    ControlRelocationDispositionManifest,
    HeldRelocationDisposition,
    HeldReservedPltgotWord,
    _inventory_reserved_pltgot_words_from_validated_source,
)
from .forward_edge_runtime_object_bijection import RuntimeObjectSeal
from .forward_edge_startup_relocations import _STT_FUNC, _STT_GNU_IFUNC


SCHEMA_VERSION = 1
BACKEND = "root-stopped-runtime-relocations-x86_64-v1"
MAX_RELOCATION_WORDS = 16_384
MAX_RESERVED_PLTGOT_WORDS = 192
MAX_READ_BYTES = 4_096
MAX_CANONICAL_BYTES = 16 * 1024 * 1024
TARGET_WINDOW_BYTES = 16

_UINT64_MAX = (1 << 64) - 1
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_TOKEN = object()
_MINT_LOCK = threading.Lock()
_MINTS: dict[
    int,
    tuple[
        weakref.ReferenceType[object],
        object,
        tuple[object, ...],
        object,
    ],
] = {}

ReadMemory = Callable[[int, int], bytes]


class RuntimeRelocationError(ValueError):
    """Runtime relocation evidence is incomplete, stale, or contradictory."""


def _fail(message: str) -> NoReturn:
    raise RuntimeRelocationError(message)


def _uint64(value: object, label: str, *, positive: bool = False) -> int:
    if (
        type(value) is not int
        or value < (1 if positive else 0)
        or value > _UINT64_MAX
    ):
        _fail(f"{label} must be {'positive ' if positive else ''}uint64")
    return value


def _digest(value: object, label: str) -> str:
    if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
        _fail(f"{label} must be lowercase SHA-256")
    return value


def _canonical_bytes(payload: object) -> bytes:
    encoder = json.JSONEncoder(
        sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    result = bytearray()
    for part in encoder.iterencode(payload):
        raw = part.encode("ascii")
        if len(raw) > MAX_CANONICAL_BYTES - len(result):
            _fail("runtime relocation evidence exceeds hard byte capacity")
        result.extend(raw)
    return bytes(result)


def _check_deadline(deadline: float, label: str) -> None:
    if time.monotonic() >= deadline:
        _fail(f"runtime relocation deadline expired {label}")


def _release_mint(key: int, observed: weakref.ReferenceType[object]) -> None:
    with _MINT_LOCK:
        retained = _MINTS.get(key)
        if retained is not None and retained[0] is observed:
            _MINTS.pop(key, None)


def _retain_mint(
    instance: object,
    sources: tuple[object, ...],
    state: object,
) -> object:
    witness = object()
    key = id(instance)
    observed = weakref.ref(
        instance,
        lambda reference, retained_key=key: _release_mint(
            retained_key, reference
        ),
    )
    with _MINT_LOCK:
        retained = _MINTS.get(key)
        if retained is not None and retained[0]() is not None:
            _fail("runtime relocation mint identity collided")
        _MINTS[key] = (observed, witness, sources, state)
    return witness


def _mint_is_current(
    instance: object,
    witness: object,
    sources: tuple[object, ...],
    state: object,
) -> bool:
    with _MINT_LOCK:
        retained = _MINTS.get(id(instance))
        return bool(
            retained is not None
            and retained[0]() is instance
            and retained[1] is witness
            and len(retained[2]) == len(sources)
            and all(
                original is current
                for original, current in zip(retained[2], sources, strict=True)
            )
            and type(retained[3]) is bytes
            and type(state) is bytes
            and hmac.compare_digest(retained[3], state)
        )


def _source_digests(
    disposition: ControlRelocationDispositionManifest,
    runtime_seal: RuntimeObjectSeal,
    deadline: float | None = None,
) -> tuple[str, str]:
    """Validate each retained source once and hash those exact bytes."""

    if (
        type(disposition) is not ControlRelocationDispositionManifest
        or type(runtime_seal) is not RuntimeObjectSeal
    ):
        _fail("runtime relocation retained sources have inexact types")
    if deadline is not None:
        _check_deadline(deadline, "before disposition validation")
    disposition_raw = disposition.canonical_bytes()
    if deadline is not None:
        _check_deadline(deadline, "after disposition validation")
    runtime_seal_raw = runtime_seal.canonical_bytes()
    if deadline is not None:
        _check_deadline(deadline, "after runtime-object validation")
    return (
        hashlib.sha256(disposition_raw).hexdigest(),
        hashlib.sha256(runtime_seal_raw).hexdigest(),
    )


@dataclass(frozen=True, order=True, slots=True)
class RuntimeRelocationWord:
    """One exact stopped relocation word and any derived code target."""

    object_index: int
    destination: int
    runtime_address: int
    width: int
    relocation_sha256: str
    control_class: str
    symbol_kind: int | None
    runtime_value: int
    value_sha256: str
    control_target_required: bool
    target_object_index: int | None
    target_virtual_address: int | None
    target_file_offset: int | None
    target_window_size: int | None
    target_window_sha256: str | None

    def canonical_payload(self) -> list[object]:
        return [
            self.object_index,
            self.destination,
            self.runtime_address,
            self.width,
            self.relocation_sha256,
            self.control_class,
            self.symbol_kind,
            self.runtime_value,
            self.value_sha256,
            self.control_target_required,
            self.target_object_index,
            self.target_virtual_address,
            self.target_file_offset,
            self.target_window_size,
            self.target_window_sha256,
        ]


@dataclass(frozen=True, order=True, slots=True)
class RuntimeReservedPltgotWord:
    """One exact stopped ABI-reserved PLTGOT word."""

    object_index: int
    slot_index: int
    destination: int
    runtime_address: int
    held_value: int
    held_value_sha256: str
    runtime_value: int
    runtime_value_sha256: str

    def canonical_payload(self) -> list[object]:
        return [
            self.object_index,
            self.slot_index,
            self.destination,
            self.runtime_address,
            self.held_value,
            self.held_value_sha256,
            self.runtime_value,
            self.runtime_value_sha256,
        ]


@dataclass(frozen=True, order=True, slots=True)
class _ReadSpec:
    kind: str
    ordinal: int
    object_index: int
    destination: int
    runtime_address: int
    width: int


@dataclass(frozen=True, slots=True)
class _StaticInputs:
    disposition: ControlRelocationDispositionManifest
    runtime_seal: RuntimeObjectSeal
    reserved: tuple[HeldReservedPltgotWord, ...]
    specs: tuple[_ReadSpec, ...]
    held_bytes: tuple[bytes, ...]
    load_biases: tuple[tuple[int, int], ...]
    disposition_sha256: str
    runtime_seal_sha256: str


def _static_inputs(
    disposition: ControlRelocationDispositionManifest,
    runtime_seal: RuntimeObjectSeal,
    *,
    expected_disposition_sha256: str,
    expected_relocation_count: int,
    expected_reserved_pltgot_word_count: int,
    deadline: float,
) -> _StaticInputs:
    if type(disposition) is not ControlRelocationDispositionManifest:
        raise TypeError("disposition must have the exact I3A manifest type")
    if type(runtime_seal) is not RuntimeObjectSeal:
        raise TypeError("runtime_seal must have the exact runtime-object type")
    disposition_sha256, runtime_seal_sha256 = _source_digests(
        disposition, runtime_seal, deadline
    )
    if disposition_sha256 != _digest(
        expected_disposition_sha256, "expected I3A digest"
    ):
        _fail("runtime relocation disposition differs from its exact pin")
    if (
        type(expected_relocation_count) is not int
        or not 1 <= expected_relocation_count <= MAX_RELOCATION_WORDS
        or disposition.relocation_count != expected_relocation_count
    ):
        _fail("runtime relocation count differs from its exact pin")
    if (
        runtime_seal.snapshot_pid is None
        or runtime_seal.snapshot_start_time_ticks is None
        or runtime_seal.snapshot_sha256 is None
        or runtime_seal.closure_sha256 != disposition.object_closure_sha256
    ):
        _fail("runtime relocation capture lacks one exact stopped snapshot")

    startup = disposition._source._startup
    object_manifest = startup._object_manifest
    held_bytes = startup._held_elf_bytes
    if (
        type(held_bytes) is not tuple
        or len(held_bytes) != len(object_manifest.objects)
        or len(runtime_seal.held_objects) != len(object_manifest.objects)
        or len(runtime_seal.load_biases) != len(object_manifest.objects)
    ):
        _fail("runtime relocation closure cardinality is stale")
    held_by_index = {row.object_index: row for row in runtime_seal.held_objects}
    biases = dict(runtime_seal.load_biases)
    if (
        len(held_by_index) != len(object_manifest.objects)
        or len(biases) != len(object_manifest.objects)
    ):
        _fail("runtime relocation object indexes are absent or duplicated")
    for index, expected in enumerate(object_manifest.objects):
        _check_deadline(deadline, "during held-object validation")
        held = held_by_index.get(index)
        bias = biases.get(index)
        if (
            held is None
            or type(bias) is not int
            or not 0 <= bias <= _UINT64_MAX
            or held.canonical_path != expected.canonical_path
            or held.sha256 != expected.sha256
            or held.size != expected.size
            or len(held_bytes[index]) != expected.size
            or hashlib.sha256(held_bytes[index]).hexdigest() != expected.sha256
        ):
            _fail("runtime relocation held/runtime object lineage is stale")

    reserved = _inventory_reserved_pltgot_words_from_validated_source(
        disposition
    )
    if (
        type(expected_reserved_pltgot_word_count) is not int
        or not 0 <= expected_reserved_pltgot_word_count
        <= MAX_RESERVED_PLTGOT_WORDS
        or len(reserved) != expected_reserved_pltgot_word_count
    ):
        _fail("reserved PLTGOT word count differs from its exact pin")

    specs: list[_ReadSpec] = []
    for ordinal, row in enumerate(disposition.relocations):
        if ordinal % 64 == 0:
            _check_deadline(deadline, "during relocation planning")
        bias = biases[row.object_index]
        if row.destination > _UINT64_MAX - bias:
            _fail("runtime relocation address overflows uint64")
        specs.append(
            _ReadSpec(
                "relocation",
                ordinal,
                row.object_index,
                row.destination,
                bias + row.destination,
                row.width,
            )
        )
    for ordinal, row in enumerate(reserved):
        if ordinal % 64 == 0:
            _check_deadline(deadline, "during PLTGOT planning")
        bias = biases[row.object_index]
        if row.destination > _UINT64_MAX - bias:
            _fail("runtime PLTGOT address overflows uint64")
        specs.append(
            _ReadSpec(
                "pltgot",
                ordinal,
                row.object_index,
                row.destination,
                bias + row.destination,
                row.width,
            )
        )
    ordered = tuple(sorted(specs, key=lambda row: row.runtime_address))
    for left, right in zip(ordered, ordered[1:]):
        if left.runtime_address + left.width > right.runtime_address:
            _fail("runtime relocation and PLTGOT read spans overlap")
    return _StaticInputs(
        disposition,
        runtime_seal,
        reserved,
        ordered,
        held_bytes,
        tuple(sorted(biases.items())),
        disposition_sha256,
        runtime_seal_sha256,
    )


def _read_batches(
    specs: tuple[_ReadSpec, ...],
) -> tuple[tuple[int, int, int, int], ...]:
    batches: list[tuple[int, int, int, int]] = []
    index = 0
    while index < len(specs):
        start = specs[index].runtime_address
        end = start + specs[index].width
        group_end = index + 1
        while group_end < len(specs):
            row = specs[group_end]
            if (
                row.object_index != specs[index].object_index
                or row.runtime_address != end
                or row.runtime_address + row.width - start > MAX_READ_BYTES
            ):
                break
            end = row.runtime_address + row.width
            group_end += 1
        batches.append((index, group_end, start, end))
        index = group_end
    return tuple(batches)


def _read_observation(
    inputs: _StaticInputs,
    reader: ReadMemory,
    deadline: float,
    *,
    label: str,
) -> tuple[tuple[bytes, ...], int]:
    values: dict[tuple[str, int], bytes] = {}
    specs = inputs.specs
    batches = _read_batches(specs)
    for index, group_end, start, end in batches:
        _check_deadline(deadline, f"before {label} read")
        try:
            chunk = reader(start, end - start)
        except Exception as exc:
            raise RuntimeRelocationError(
                f"runtime relocation {label} read failed"
            ) from exc
        if type(chunk) is not bytes or len(chunk) != end - start:
            _fail(f"runtime relocation {label} read returned wrong bytes")
        for row in specs[index:group_end]:
            offset = row.runtime_address - start
            values[(row.kind, row.ordinal)] = chunk[offset:offset + row.width]
    _check_deadline(deadline, f"after {label} reads")
    ordered = tuple(values[(row.kind, row.ordinal)] for row in specs)
    if len(ordered) != len(specs):
        _fail("runtime relocation observation lost a read row")
    return ordered, len(batches)


def _expected_read_call_count(specs: tuple[_ReadSpec, ...]) -> int:
    return len(_read_batches(specs)) * 2


def _observation_sha256(
    specs: tuple[_ReadSpec, ...], values: tuple[bytes, ...]
) -> str:
    if len(specs) != len(values):
        _fail("runtime relocation observation cardinality is stale")
    return hashlib.sha256(
        b"c-models-root-stopped-runtime-relocation-observation-v1\0"
        + _canonical_bytes(
            [
                [
                    spec.kind,
                    spec.ordinal,
                    spec.object_index,
                    spec.destination,
                    spec.runtime_address,
                    spec.width,
                    value.hex(),
                ]
                for spec, value in zip(specs, values, strict=True)
            ]
        )
    ).hexdigest()


def _target_required(row: HeldRelocationDisposition) -> bool:
    return row.control_class in {
        "jump_slot",
        "irelative",
        "symbol_code_pointer",
    } or (
        row.control_class == "glob_dat"
        and row.symbol_kind in {_STT_FUNC, _STT_GNU_IFUNC}
    )


def _target_evidence(
    inputs: _StaticInputs,
    value: int,
) -> tuple[int, int, int, int, str]:
    source_manifest = inputs.disposition._source._startup._object_manifest
    biases = dict(inputs.load_biases)
    matches: list[tuple[int, int, int, int, str]] = []
    for object_index, expected in enumerate(source_manifest.objects):
        bias = biases[object_index]
        for segment in expected.executable_segments:
            if segment.virtual_address > _UINT64_MAX - bias:
                _fail("runtime target segment address overflows uint64")
            start = bias + segment.virtual_address
            if segment.file_size > _UINT64_MAX - start:
                _fail("runtime target segment end overflows uint64")
            end = start + segment.file_size
            if not start <= value < end:
                continue
            delta = value - start
            file_offset = segment.file_offset + delta
            window_size = min(TARGET_WINDOW_BYTES, end - value)
            raw = inputs.held_bytes[object_index][
                file_offset:file_offset + window_size
            ]
            if len(raw) != window_size or window_size <= 0:
                _fail("runtime control target lacks exact held bytes")
            matches.append(
                (
                    object_index,
                    segment.virtual_address + delta,
                    file_offset,
                    window_size,
                    hashlib.sha256(raw).hexdigest(),
                )
            )
    if len(matches) != 1:
        _fail("runtime control value lacks one exact held executable target")
    return matches[0]


def _build_rows(
    inputs: _StaticInputs,
    values: tuple[bytes, ...],
) -> tuple[
    tuple[RuntimeRelocationWord, ...],
    tuple[RuntimeReservedPltgotWord, ...],
]:
    if len(values) != len(inputs.specs):
        _fail("runtime relocation value count is stale")
    by_key = {
        (spec.kind, spec.ordinal): value
        for spec, value in zip(inputs.specs, values, strict=True)
    }
    relocations: list[RuntimeRelocationWord] = []
    for ordinal, row in enumerate(inputs.disposition.relocations):
        raw = by_key[("relocation", ordinal)]
        if len(raw) != row.width:
            _fail("runtime relocation word width is stale")
        value = int.from_bytes(raw, "little")
        control_candidate = _target_required(row)
        required = control_candidate and value != 0
        target: tuple[int, int, int, int, str] | None = None
        if required:
            if row.width != 8:
                _fail("runtime control target is not one uint64 word")
            try:
                target = _target_evidence(inputs, value)
            except RuntimeRelocationError as exc:
                raise RuntimeRelocationError(
                    "runtime control target rejected: "
                    f"object={row.object_index} destination={row.destination:#x} "
                    f"class={row.control_class} symbol={row.symbol_name!r} "
                    f"kind={row.symbol_kind!r} value={value:#x}: {exc}"
                ) from exc
        relocations.append(
            RuntimeRelocationWord(
                row.object_index,
                row.destination,
                dict(inputs.load_biases)[row.object_index] + row.destination,
                row.width,
                row.relocation_sha256,
                row.control_class,
                row.symbol_kind,
                value,
                hashlib.sha256(raw).hexdigest(),
                required,
                None if target is None else target[0],
                None if target is None else target[1],
                None if target is None else target[2],
                None if target is None else target[3],
                None if target is None else target[4],
            )
        )
    pltgot: list[RuntimeReservedPltgotWord] = []
    for ordinal, row in enumerate(inputs.reserved):
        raw = by_key[("pltgot", ordinal)]
        if len(raw) != 8:
            _fail("runtime reserved PLTGOT word width is stale")
        pltgot.append(
            RuntimeReservedPltgotWord(
                row.object_index,
                row.slot_index,
                row.destination,
                dict(inputs.load_biases)[row.object_index] + row.destination,
                row.held_value,
                row.held_value_sha256,
                int.from_bytes(raw, "little"),
                hashlib.sha256(raw).hexdigest(),
            )
        )
    return tuple(relocations), tuple(pltgot)


def _same_rows(left: tuple[object, ...], right: tuple[object, ...]) -> bool:
    return (
        type(left) is tuple
        and type(right) is tuple
        and len(left) == len(right)
        and all(
            type(a) is type(b)
            and a.canonical_payload() == b.canonical_payload()  # type: ignore[attr-defined]
            for a, b in zip(left, right, strict=True)
        )
    )


def _control_target_policy_sha256(
    sources: tuple[HeldRelocationDisposition, ...],
    rows: tuple[RuntimeRelocationWord, ...],
) -> str:
    if len(sources) != len(rows):
        _fail("runtime control-target policy cardinality is stale")
    payload: list[list[object]] = []
    for source, row in zip(sources, rows, strict=True):
        if not _target_required(source):
            continue
        resolution: list[object]
        if row.runtime_value == 0:
            if row.control_target_required or any(
                value is not None
                for value in (
                    row.target_object_index,
                    row.target_virtual_address,
                    row.target_file_offset,
                    row.target_window_size,
                    row.target_window_sha256,
                )
            ):
                _fail("zero runtime control value invented one target")
            resolution = ["zero"]
        else:
            if (
                row.control_target_required is not True
                or type(row.target_object_index) is not int
                or type(row.target_virtual_address) is not int
                or type(row.target_file_offset) is not int
                or type(row.target_window_size) is not int
                or type(row.target_window_sha256) is not str
            ):
                _fail("nonzero runtime control value lacks one target rule")
            resolution = [
                "target",
                row.target_object_index,
                row.target_virtual_address,
                row.target_file_offset,
                row.target_window_size,
                row.target_window_sha256,
            ]
        payload.append(
            [
                source.relocation_sha256,
                source.object_index,
                source.destination,
                source.control_class,
                source.symbol_name,
                source.symbol_kind,
                source.symbol_version_name,
                resolution,
            ]
        )
    return hashlib.sha256(
        b"c-models-runtime-control-target-policy-v1\0"
        + _canonical_bytes(payload)
    ).hexdigest()


def _reserved_pltgot_policy_sha256(
    rows: tuple[RuntimeReservedPltgotWord, ...],
) -> str:
    return hashlib.sha256(
        b"c-models-runtime-reserved-pltgot-policy-v1\0"
        + _canonical_bytes(
            [
                [
                    row.object_index,
                    row.slot_index,
                    row.destination,
                    row.held_value,
                    row.runtime_value,
                ]
                for row in rows
            ]
        )
    ).hexdigest()


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class RuntimeRelocationState:
    """Exact root-stopped state; never graph, history, or verdict authority."""

    disposition_sha256: str
    object_closure_sha256: str
    runtime_object_seal_sha256: str
    snapshot_pid: int
    snapshot_start_time_ticks: int
    snapshot_sha256: str
    load_biases: tuple[tuple[int, int], ...]
    relocations: tuple[RuntimeRelocationWord, ...]
    reserved_pltgot_words: tuple[RuntimeReservedPltgotWord, ...]
    relocation_count: int
    reserved_pltgot_word_count: int
    control_target_count: int
    zero_control_value_count: int
    control_target_policy_sha256: str
    reserved_pltgot_policy_sha256: str
    before_observation_sha256: str
    root_observation_sha256: str
    read_call_count: int
    observed_byte_count: int
    schema_version: int
    backend: str
    root_observations_equal: bool
    runtime_state_bound: bool
    global_relocations_complete: bool
    ifunc_results_bound: bool
    got_runtime_state_bound: bool
    reserved_pltgot_words_bound: bool
    runtime_control_targets_bound: bool
    complete_decoder_graph: bool
    runtime_history_bound: bool
    live_collector_provenance_bound: bool
    confinement_complete: bool
    verifier_authority: bool
    rollout_authority: bool
    non_authoritative: bool
    seal_sha256: str
    _inputs: _StaticInputs = field(repr=False, compare=False)
    _before_values: tuple[bytes, ...] = field(repr=False, compare=False)
    _root_values: tuple[bytes, ...] = field(repr=False, compare=False)
    _provenance: object = field(repr=False, compare=False)
    _mint_witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        inputs: _StaticInputs,
        before_values: tuple[bytes, ...],
        root_values: tuple[bytes, ...],
        read_call_count: int,
        source_digests: tuple[str, str] | None = None,
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("RuntimeRelocationState is binder-minted")
        if source_digests != (
            inputs.disposition_sha256,
            inputs.runtime_seal_sha256,
        ):
            _fail("runtime relocation source snapshot is stale")
        if before_values != root_values:
            _fail("root-stopped relocation or PLTGOT state morphed")
        relocations, pltgot = _build_rows(inputs, root_values)
        before_sha = _observation_sha256(inputs.specs, before_values)
        root_sha = _observation_sha256(inputs.specs, root_values)
        if before_sha != root_sha:
            _fail("root-stopped relocation observation digests differ")
        runtime_seal = inputs.runtime_seal
        control_target_count = sum(
            row.control_target_required for row in relocations
        )
        zero_control_value_count = sum(
            _target_required(source) and observed.runtime_value == 0
            for source, observed in zip(
                inputs.disposition.relocations, relocations, strict=True
            )
        )
        control_target_policy_sha256 = _control_target_policy_sha256(
            inputs.disposition.relocations, relocations
        )
        reserved_pltgot_policy_sha256 = _reserved_pltgot_policy_sha256(pltgot)
        observed_byte_count = sum(row.width for row in inputs.specs) * 2
        if read_call_count != _expected_read_call_count(inputs.specs):
            _fail("runtime relocation read-call count is stale")
        values = {
            "disposition_sha256": inputs.disposition_sha256,
            "object_closure_sha256": inputs.disposition.object_closure_sha256,
            "runtime_object_seal_sha256": inputs.runtime_seal_sha256,
            "snapshot_pid": runtime_seal.snapshot_pid,
            "snapshot_start_time_ticks": runtime_seal.snapshot_start_time_ticks,
            "snapshot_sha256": runtime_seal.snapshot_sha256,
            "load_biases": inputs.load_biases,
            "relocations": relocations,
            "reserved_pltgot_words": pltgot,
            "relocation_count": len(relocations),
            "reserved_pltgot_word_count": len(pltgot),
            "control_target_count": control_target_count,
            "zero_control_value_count": zero_control_value_count,
            "control_target_policy_sha256": control_target_policy_sha256,
            "reserved_pltgot_policy_sha256": reserved_pltgot_policy_sha256,
            "before_observation_sha256": before_sha,
            "root_observation_sha256": root_sha,
            "read_call_count": read_call_count,
            "observed_byte_count": observed_byte_count,
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "root_observations_equal": True,
            "runtime_state_bound": True,
            "global_relocations_complete": True,
            "ifunc_results_bound": True,
            "got_runtime_state_bound": True,
            "reserved_pltgot_words_bound": True,
            "runtime_control_targets_bound": True,
            "complete_decoder_graph": False,
            "runtime_history_bound": False,
            "live_collector_provenance_bound": False,
            "confinement_complete": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "non_authoritative": True,
            "_inputs": inputs,
            "_before_values": before_values,
            "_root_values": root_values,
            "_provenance": token,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "_mint_witness",
            _retain_mint(
                self,
                self._mint_sources(),
                self._mint_state(),
            ),
        )
        encoded = _canonical_bytes(self._validated_payload(source_digests))
        object.__setattr__(self, "seal_sha256", hashlib.sha256(encoded).hexdigest())

    def _mint_sources(self) -> tuple[object, ...]:
        """Return the exact retained object graph identities for this mint."""

        inputs = self._inputs
        if (
            type(inputs) is not _StaticInputs
            or type(inputs.disposition)
            is not ControlRelocationDispositionManifest
            or type(inputs.runtime_seal) is not RuntimeObjectSeal
            or type(inputs.reserved) is not tuple
            or type(inputs.specs) is not tuple
            or type(inputs.held_bytes) is not tuple
            or type(inputs.load_biases) is not tuple
            or type(self._before_values) is not tuple
            or type(self._root_values) is not tuple
            or type(self.relocations) is not tuple
            or type(self.reserved_pltgot_words) is not tuple
        ):
            return ()
        return (
            inputs,
            inputs.disposition,
            inputs.runtime_seal,
            inputs.reserved,
            inputs.specs,
            inputs.held_bytes,
            inputs.load_biases,
            self._before_values,
            self._root_values,
            self.load_biases,
            self.relocations,
            self.reserved_pltgot_words,
        )

    def _mint_state(self) -> bytes | None:
        """Snapshot mutable-via-object.__setattr__ descendants as primitives."""

        inputs = self._inputs
        if (
            type(inputs) is not _StaticInputs
            or type(inputs.disposition_sha256) is not str
            or type(inputs.runtime_seal_sha256) is not str
            or type(inputs.reserved) is not tuple
            or any(type(row) is not HeldReservedPltgotWord for row in inputs.reserved)
            or type(inputs.specs) is not tuple
            or any(type(row) is not _ReadSpec for row in inputs.specs)
            or type(inputs.held_bytes) is not tuple
            or any(type(row) is not bytes for row in inputs.held_bytes)
            or type(inputs.load_biases) is not tuple
            or any(
                type(row) is not tuple
                or len(row) != 2
                or any(type(value) is not int for value in row)
                for row in inputs.load_biases
            )
            or type(self._before_values) is not tuple
            or any(type(row) is not bytes for row in self._before_values)
            or type(self._root_values) is not tuple
            or any(type(row) is not bytes for row in self._root_values)
            or type(self.relocations) is not tuple
            or any(type(row) is not RuntimeRelocationWord for row in self.relocations)
            or type(self.reserved_pltgot_words) is not tuple
            or any(
                type(row) is not RuntimeReservedPltgotWord
                for row in self.reserved_pltgot_words
            )
        ):
            return None

        reserved = tuple(tuple(row.canonical_payload()) for row in inputs.reserved)
        specs = tuple(
            (
                row.kind,
                row.ordinal,
                row.object_index,
                row.destination,
                row.runtime_address,
                row.width,
            )
            for row in inputs.specs
        )
        relocations = tuple(
            tuple(row.canonical_payload()) for row in self.relocations
        )
        pltgot = tuple(
            tuple(row.canonical_payload()) for row in self.reserved_pltgot_words
        )
        primitive_rows = reserved + specs + relocations + pltgot
        if any(
            any(
                value is not None
                and type(value) not in {bool, int, str}
                for value in row
            )
            for row in primitive_rows
        ):
            return None

        excluded = {
            "load_biases",
            "relocations",
            "reserved_pltgot_words",
            "seal_sha256",
        }
        public_scalars: list[list[object]] = []
        for name in self.__dataclass_fields__:
            if name.startswith("_") or name in excluded:
                continue
            value = getattr(self, name)
            if value is not None and type(value) not in {bool, int, str}:
                return None
            public_scalars.append([name, value])
        payload = {
            "input_digests": [
                inputs.disposition_sha256,
                inputs.runtime_seal_sha256,
            ],
            "output_load_biases": [list(row) for row in self.load_biases],
            "pltgot": [list(row) for row in pltgot],
            "public_scalars": public_scalars,
            "relocations": [list(row) for row in relocations],
            "reserved": [list(row) for row in reserved],
            "specs": [list(row) for row in specs],
        }
        try:
            raw = _canonical_bytes(payload)
        except (RuntimeRelocationError, TypeError, ValueError, UnicodeError):
            return None
        return hashlib.sha256(
            b"c-models-runtime-relocation-mint-state-v1\0" + raw
        ).digest()

    def _require_current_mint(self) -> None:
        sources = self._mint_sources()
        state = self._mint_state()
        if (
            len(sources) != 12
            or state is None
            or not _mint_is_current(
                self,
                self._mint_witness,
                sources,
                state,
            )
        ):
            _fail("runtime relocation mint witness is stale")

    def _validated_payload(
        self,
        source_digests: tuple[str, str] | None = None,
    ) -> dict[str, object]:
        self._require_current_mint()
        if source_digests is None:
            source_digests = _source_digests(
                self._inputs.disposition,
                self._inputs.runtime_seal,
            )
        if (
            type(source_digests) is not tuple
            or len(source_digests) != 2
            or any(
                type(item) is not str or _SHA256_RE.fullmatch(item) is None
                for item in source_digests
            )
        ):
            _fail("runtime relocation source digests are malformed")
        disposition_sha256, runtime_seal_sha256 = source_digests
        if (
            self._provenance is not _TOKEN
            or type(self._inputs) is not _StaticInputs
            or type(self._inputs.disposition)
            is not ControlRelocationDispositionManifest
            or type(self._inputs.runtime_seal) is not RuntimeObjectSeal
            or type(self.schema_version) is not int
            or self.schema_version != SCHEMA_VERSION
            or self.backend != BACKEND
            or self.root_observations_equal is not True
            or self.runtime_state_bound is not True
            or self.global_relocations_complete is not True
            or self.ifunc_results_bound is not True
            or self.got_runtime_state_bound is not True
            or self.reserved_pltgot_words_bound is not True
            or self.runtime_control_targets_bound is not True
            or self.complete_decoder_graph is not False
            or self.runtime_history_bound is not False
            or self.live_collector_provenance_bound is not False
            or self.confinement_complete is not False
            or self.verifier_authority is not False
            or self.rollout_authority is not False
            or self.non_authoritative is not True
            or self._before_values != self._root_values
        ):
            _fail("runtime relocation provenance or authority flags are stale")
        disposition = self._inputs.disposition
        runtime_seal = self._inputs.runtime_seal
        rebuilt_relocations, rebuilt_pltgot = _build_rows(
            self._inputs, self._root_values
        )
        before_sha = _observation_sha256(
            self._inputs.specs, self._before_values
        )
        root_sha = _observation_sha256(self._inputs.specs, self._root_values)
        fixed = (
            self.disposition_sha256 == disposition_sha256
            and self.disposition_sha256 == self._inputs.disposition_sha256
            and self.object_closure_sha256 == disposition.object_closure_sha256
            and self.runtime_object_seal_sha256 == runtime_seal_sha256
            and self.runtime_object_seal_sha256
            == self._inputs.runtime_seal_sha256
            and self.snapshot_pid == runtime_seal.snapshot_pid
            and self.snapshot_start_time_ticks
            == runtime_seal.snapshot_start_time_ticks
            and self.snapshot_sha256 == runtime_seal.snapshot_sha256
            and self.load_biases == self._inputs.load_biases
            and _same_rows(self.relocations, rebuilt_relocations)
            and _same_rows(self.reserved_pltgot_words, rebuilt_pltgot)
            and self.relocation_count == len(rebuilt_relocations)
            and self.reserved_pltgot_word_count == len(rebuilt_pltgot)
            and self.control_target_count
            == sum(row.control_target_required for row in rebuilt_relocations)
            and self.zero_control_value_count
            == sum(
                _target_required(source) and observed.runtime_value == 0
                for source, observed in zip(
                    disposition.relocations,
                    rebuilt_relocations,
                    strict=True,
                )
            )
            and self.control_target_policy_sha256
            == _control_target_policy_sha256(
                disposition.relocations, rebuilt_relocations
            )
            and self.reserved_pltgot_policy_sha256
            == _reserved_pltgot_policy_sha256(rebuilt_pltgot)
            and self.before_observation_sha256 == before_sha
            and self.root_observation_sha256 == root_sha
            and before_sha == root_sha
            and type(self.read_call_count) is int
            and self.read_call_count
            == _expected_read_call_count(self._inputs.specs)
            and self.observed_byte_count
            == sum(row.width for row in self._inputs.specs) * 2
        )
        if not fixed:
            _fail("runtime relocation evidence differs from its live inputs")
        payload = {
            "backend": self.backend,
            "before_observation_sha256": self.before_observation_sha256,
            "complete_decoder_graph": self.complete_decoder_graph,
            "confinement_complete": self.confinement_complete,
            "control_target_count": self.control_target_count,
            "control_target_policy_sha256": (
                self.control_target_policy_sha256
            ),
            "disposition_sha256": self.disposition_sha256,
            "global_relocations_complete": self.global_relocations_complete,
            "got_runtime_state_bound": self.got_runtime_state_bound,
            "ifunc_results_bound": self.ifunc_results_bound,
            "live_collector_provenance_bound": (
                self.live_collector_provenance_bound
            ),
            "load_biases": [list(row) for row in self.load_biases],
            "non_authoritative": self.non_authoritative,
            "object_closure_sha256": self.object_closure_sha256,
            "observed_byte_count": self.observed_byte_count,
            "read_call_count": self.read_call_count,
            "relocation_count": self.relocation_count,
            "relocations": [row.canonical_payload() for row in self.relocations],
            "reserved_pltgot_word_count": self.reserved_pltgot_word_count,
            "reserved_pltgot_policy_sha256": (
                self.reserved_pltgot_policy_sha256
            ),
            "reserved_pltgot_words": [
                row.canonical_payload() for row in self.reserved_pltgot_words
            ],
            "reserved_pltgot_words_bound": self.reserved_pltgot_words_bound,
            "rollout_authority": self.rollout_authority,
            "root_observation_sha256": self.root_observation_sha256,
            "root_observations_equal": self.root_observations_equal,
            "runtime_control_targets_bound": (
                self.runtime_control_targets_bound
            ),
            "runtime_history_bound": self.runtime_history_bound,
            "runtime_object_seal_sha256": self.runtime_object_seal_sha256,
            "runtime_state_bound": self.runtime_state_bound,
            "schema_version": self.schema_version,
            "snapshot_pid": self.snapshot_pid,
            "snapshot_sha256": self.snapshot_sha256,
            "snapshot_start_time_ticks": self.snapshot_start_time_ticks,
            "verifier_authority": self.verifier_authority,
            "zero_control_value_count": self.zero_control_value_count,
        }
        return payload

    def _canonical_bytes_with_source_digests(
        self,
        source_digests: tuple[str, str],
    ) -> bytes:
        payload = self._validated_payload(source_digests)
        encoded = _canonical_bytes(payload)
        if (
            type(self.seal_sha256) is not str
            or _SHA256_RE.fullmatch(self.seal_sha256) is None
            or hashlib.sha256(encoded).hexdigest() != self.seal_sha256
        ):
            _fail("runtime relocation seal digest is stale")
        payload["seal_sha256"] = self.seal_sha256
        return _canonical_bytes(payload)

    def canonical_bytes(self) -> bytes:
        self._require_current_mint()
        source_digests = _source_digests(
            self._inputs.disposition,
            self._inputs.runtime_seal,
        )
        return self._canonical_bytes_with_source_digests(source_digests)

    def digest(self) -> str:
        self.canonical_bytes()
        return self.seal_sha256

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("RuntimeRelocationState cannot be serialized as authority")


def bind_runtime_relocation_state(
    disposition: ControlRelocationDispositionManifest,
    runtime_seal: RuntimeObjectSeal,
    read_memory: ReadMemory,
    *,
    expected_disposition_sha256: str,
    expected_relocation_count: int,
    expected_reserved_pltgot_word_count: int,
    deadline_monotonic: float,
) -> RuntimeRelocationState:
    """Read and bind two equal root-stopped relocation/PLTGOT observations."""

    if not callable(read_memory):
        raise TypeError("read_memory must be callable")
    if (
        isinstance(deadline_monotonic, bool)
        or not isinstance(deadline_monotonic, (int, float))
        or not math.isfinite(float(deadline_monotonic))
        or float(deadline_monotonic) <= time.monotonic()
    ):
        raise ValueError("deadline_monotonic must be one future finite deadline")
    deadline = float(deadline_monotonic)
    inputs = _static_inputs(
        disposition,
        runtime_seal,
        expected_disposition_sha256=expected_disposition_sha256,
        expected_relocation_count=expected_relocation_count,
        expected_reserved_pltgot_word_count=(
            expected_reserved_pltgot_word_count
        ),
        deadline=deadline,
    )
    _check_deadline(deadline, "after static input validation")
    before, before_calls = _read_observation(
        inputs, read_memory, deadline, label="before"
    )
    root, root_calls = _read_observation(
        inputs, read_memory, deadline, label="root"
    )
    result = RuntimeRelocationState(
        _TOKEN,
        inputs=inputs,
        before_values=before,
        root_values=root,
        read_call_count=before_calls + root_calls,
        source_digests=(
            inputs.disposition_sha256,
            inputs.runtime_seal_sha256,
        ),
    )
    _check_deadline(deadline, "after result construction")
    final_source_digests = _source_digests(
        disposition,
        runtime_seal,
        deadline,
    )
    if final_source_digests != (
        inputs.disposition_sha256,
        inputs.runtime_seal_sha256,
    ):
        _fail("runtime relocation sources changed during binding")
    result._canonical_bytes_with_source_digests(final_source_digests)
    _check_deadline(deadline, "after final result validation")
    return result
