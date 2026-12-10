"""Descriptor-bound static writer plan for G6I10S3 ASan interceptor slots.

The fixed application profile has eleven mutable interceptor-pointer slots.
This boundary authenticates their complete RIP-relative materialization
catalog, the eleven registrations, and the one shared writer function.  It
observes no live write or target and grants no rule or authority.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import threading
import weakref
from dataclasses import dataclass, field
from typing import NoReturn

from .forward_edge_live_decoder import ObjectRelativeLocation
from .forward_edge_relocation_absent_rip_census import (
    ASAN_WRITABLE_INTERCEPTOR,
    RelocationAbsentRipCensus,
    _current as _census_current,
    _elf_segments,
    _window,
)

SCHEMA_VERSION = 1
BACKEND = "asan-interceptor-writer-static-plan-x86_64-v1"
EXPECTED_SITE_COUNT = 17
EXPECTED_SLOT_COUNT = 11
EXPECTED_MATERIALIZATION_COUNT = 37
EXPECTED_WRITER_ENTRY_CALL_COUNT = 471
EXPECTED_DYNAMIC_WRITER_ENTRY_CALL_COUNT = 1
ASAN_WRITER_WRITE_TRAP_CODES = frozenset((2, 4))
WRITER_ENTRY_VIRTUAL_ADDRESS = 0x4F9940
WRITER_STORE_VIRTUAL_ADDRESSES = (0x4F9976, 0x4F99A2)
_APP_SHA256 = "358b1b4142438a65a8ec09d00c7d1a6a0d1d006f7710ac7ad69434abfee64265"
_DOMAIN = b"c-models/g6i10s3/asan-interceptor-writer-static-plan/v1\0"
_MONITOR_DOMAIN = (
    b"c-models/g6i10s3/asan-interceptor-writer-live-monitor-plan/v1\0"
)
_TOKEN = object()
_MINT_LOCK = threading.Lock()
_MINTS: dict[
    int,
    tuple[weakref.ReferenceType[object], object, tuple[object, ...], bytes],
] = {}

# Exact whole-application RIP-relative references to the eleven census slots.
# `registration` is the unique LEA into RSI immediately before a direct call
# to WRITER_ENTRY_VIRTUAL_ADDRESS. Other rows only read or transfer through
# the current slot value.
_MATERIALIZATIONS = (
    (0x429851, 0x55ABD8, "call"),
    (0x429AED, 0x55B358, "jump"),
    (0x429B2D, 0x55B350, "jump"),
    (0x42AAC1, 0x55B9E8, "registration"),
    (0x42AFA7, 0x55B940, "registration"),
    (0x42AFCB, 0x55B940, "compare_zero"),
    (0x42B663, 0x55B838, "registration"),
    (0x42C34D, 0x55B650, "registration"),
    (0x42D35A, 0x55B420, "registration"),
    (0x42D393, 0x55B418, "registration"),
    (0x42D8EB, 0x55B358, "registration"),
    (0x42D924, 0x55B350, "registration"),
    (0x42DF27, 0x55B278, "registration"),
    (0x430DA1, 0x55B940, "compare_zero"),
    (0x448296, 0x55B9E8, "call"),
    (0x44850D, 0x55B9E8, "jump"),
    (0x449C28, 0x55B650, "call"),
    (0x449EB0, 0x55B650, "jump"),
    (0x44B28E, 0x55B418, "call"),
    (0x44B500, 0x55B418, "jump"),
    (0x44C96E, 0x55B420, "call"),
    (0x44CBF0, 0x55B420, "jump"),
    (0x450C22, 0x55B940, "jump"),
    (0x45114A, 0x55B838, "call"),
    (0x4515E0, 0x55B838, "jump"),
    (0x45531B, 0x55B940, "call"),
    (0x45AF40, 0x55B278, "call"),
    (0x45B3D0, 0x55B278, "jump"),
    (0x463F6C, 0x55B940, "call"),
    (0x46439C, 0x55B940, "call"),
    (0x46D5D9, 0x55B940, "call"),
    (0x4A9CE1, 0x55B650, "jump"),
    (0x4A9D04, 0x55B278, "jump"),
    (0x4BB7F4, 0x55ABD8, "jump"),
    (0x4BB804, 0x55ABD0, "jump"),
    (0x4BBCB2, 0x55ABD8, "registration"),
    (0x4BBCE1, 0x55ABD0, "registration"),
)

_REGISTRATION_CALLS = {
    0x42AAC1: 0x42AACB,
    0x42AFA7: 0x42AFB1,
    0x42B663: 0x42B66D,
    0x42C34D: 0x42C357,
    0x42D35A: 0x42D364,
    0x42D393: 0x42D39D,
    0x42D8EB: 0x42D8F5,
    0x42D924: 0x42D92E,
    0x42DF27: 0x42DF31,
    0x4BBCB2: 0x4BBCB9,
    0x4BBCE1: 0x4BBCEB,
}


class AsanInterceptorWriterPlanError(RuntimeError):
    """The G6I10S3 static writer plan is stale, malformed, or spliced."""


def _fail(message: str) -> NoReturn:
    raise AsanInterceptorWriterPlanError(message)


def _canonical(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise AsanInterceptorWriterPlanError(
            "ASan writer plan is not canonical JSON"
        ) from exc


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _retain(owner: object, sources: tuple[object, ...], state: bytes) -> object:
    witness = object()
    key = id(owner)

    def release(reference: weakref.ReferenceType[object]) -> None:
        with _MINT_LOCK:
            retained = _MINTS.get(key)
            if retained is not None and retained[0] is reference:
                _MINTS.pop(key, None)

    reference = weakref.ref(owner, release)
    with _MINT_LOCK:
        if key in _MINTS:
            _fail("ASan writer-plan mint identity collided")
        _MINTS[key] = (reference, witness, sources, state)
    return witness


def _current(
    owner: object,
    witness: object,
    sources: tuple[object, ...],
    state: bytes,
) -> bool:
    with _MINT_LOCK:
        retained = _MINTS.get(id(owner))
    return bool(
        retained is not None
        and retained[0]() is owner
        and retained[1] is witness
        and len(retained[2]) == len(sources)
        and all(
            left is right
            for left, right in zip(retained[2], sources, strict=True)
        )
        and hmac.compare_digest(retained[3], state)
    )


def _rip_bytes(address: int, slot: int, kind: str) -> bytes:
    displacement = (slot - address).to_bytes(8, "little", signed=False)
    if kind == "registration":
        size, prefix = 7, b"\x48\x8d\x35"
    elif kind == "compare_zero":
        size, prefix = 8, b"\x48\x83\x3d"
    elif kind == "call":
        size, prefix = 6, b"\xff\x15"
    elif kind == "jump":
        size, prefix = 6, b"\xff\x25"
    else:
        _fail("ASan materialization kind is unsupported")
    relative = slot - address - size
    if not -(1 << 31) <= relative < 1 << 31:
        _fail("ASan materialization displacement is out of range")
    encoded = prefix + relative.to_bytes(4, "little", signed=True)
    if kind == "compare_zero":
        encoded += b"\x00"
    # Keep the full-width subtraction above checked against unsigned inputs.
    if int.from_bytes(displacement, "little") != slot - address:
        _fail("ASan materialization address arithmetic wrapped")
    return encoded


def _direct_call_bytes(address: int) -> bytes:
    relative = WRITER_ENTRY_VIRTUAL_ADDRESS - address - 5
    if not -(1 << 31) <= relative < 1 << 31:
        _fail("ASan writer call displacement is out of range")
    return b"\xe8" + relative.to_bytes(4, "little", signed=True)


@dataclass(frozen=True, order=True, slots=True)
class AsanSlotMaterialization:
    instruction_virtual_address: int
    slot_virtual_address: int
    kind: str
    instruction_file_offset: int
    instruction_hex: str
    instruction_sha256: str
    writer_call_virtual_address: int | None
    writer_call_file_offset: int | None
    writer_call_hex: str | None
    writer_call_sha256: str | None

    def canonical_payload(self) -> dict[str, object]:
        return {
            "instruction_file_offset": self.instruction_file_offset,
            "instruction_hex": self.instruction_hex,
            "instruction_sha256": self.instruction_sha256,
            "instruction_virtual_address": self.instruction_virtual_address,
            "kind": self.kind,
            "slot_virtual_address": self.slot_virtual_address,
            "writer_call_file_offset": self.writer_call_file_offset,
            "writer_call_hex": self.writer_call_hex,
            "writer_call_sha256": self.writer_call_sha256,
            "writer_call_virtual_address": self.writer_call_virtual_address,
        }


_TRUE_FLAGS = (
    "exact_census_retained",
    "descriptor_held_application_retained",
    "whole_application_materialization_catalog_bound",
    "one_registration_per_slot_bound",
    "shared_writer_entry_bound",
    "retained_rsi_writer_stores_bound",
)
_FALSE_FLAGS = (
    "runtime_writer_entry_observed",
    "runtime_writes_observed",
    "complete_write_history_bound",
    "terminal_targets_bound",
    "independent_rules_emitted",
    "target_inference_performed",
    "complete_decoder_graph",
    "confinement_complete",
    "verifier_authority",
    "rollout_authority",
    "test_evolution_authority",
)


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class AsanInterceptorWriterPlan:
    source_census_sha256: str
    application_sha256: str
    materializations: tuple[AsanSlotMaterialization, ...]
    site_count: int
    slot_count: int
    materialization_count: int
    writer_entry_virtual_address: int
    writer_store_virtual_addresses: tuple[int, int]
    writer_entry_sha256: str
    writer_store_sha256s: tuple[str, str]
    schema_version: int
    backend: str
    plan_sha256: str
    exact_census_retained: bool
    descriptor_held_application_retained: bool
    whole_application_materialization_catalog_bound: bool
    one_registration_per_slot_bound: bool
    shared_writer_entry_bound: bool
    retained_rsi_writer_stores_bound: bool
    runtime_writer_entry_observed: bool
    runtime_writes_observed: bool
    complete_write_history_bound: bool
    terminal_targets_bound: bool
    independent_rules_emitted: bool
    target_inference_performed: bool
    complete_decoder_graph: bool
    confinement_complete: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _census: RelocationAbsentRipCensus = field(repr=False)
    _source_state: bytes = field(repr=False)
    _state: bytes = field(repr=False)
    _witness: object = field(repr=False)

    def __init__(
        self,
        token: object,
        census: RelocationAbsentRipCensus,
        source_state: bytes,
        materializations: tuple[AsanSlotMaterialization, ...],
        writer_entry_sha256: str,
        writer_store_sha256s: tuple[str, str],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("AsanInterceptorWriterPlan is factory-minted")
        values: dict[str, object] = {
            "source_census_sha256": census.census_sha256,
            "application_sha256": census._held_objects[0].sha256,
            "materializations": materializations,
            "site_count": EXPECTED_SITE_COUNT,
            "slot_count": EXPECTED_SLOT_COUNT,
            "materialization_count": len(materializations),
            "writer_entry_virtual_address": WRITER_ENTRY_VIRTUAL_ADDRESS,
            "writer_store_virtual_addresses": WRITER_STORE_VIRTUAL_ADDRESSES,
            "writer_entry_sha256": writer_entry_sha256,
            "writer_store_sha256s": writer_store_sha256s,
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "plan_sha256": "",
            **{name: True for name in _TRUE_FLAGS},
            **{name: False for name in _FALSE_FLAGS},
            "non_authoritative": True,
            "_census": census,
            "_source_state": source_state,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "plan_sha256", _sha(_DOMAIN + self._unsigned_bytes()))
        state = _canonical(self.canonical_payload(validate=False))
        object.__setattr__(self, "_state", state)
        object.__setattr__(
            self, "_witness", _retain(self, self._sources(), state)
        )

    def _sources(self) -> tuple[object, ...]:
        return (
            self._census,
            self._source_state,
            self.materializations,
            self._state,
        )

    def _unsigned_bytes(self) -> bytes:
        return _canonical(
            self.canonical_payload(validate=False, include_digest=False)
        )

    def _fast_validate(self) -> bool:
        return bool(
            self._local_validate()
            and self._census._fast_validate()
        )

    def _local_validate(self) -> bool:
        try:
            census_state = self._census._state
            state = _canonical(self.canonical_payload(validate=False))
        except (AttributeError, TypeError, ValueError):
            return False
        return bool(
            type(self) is AsanInterceptorWriterPlan
            and self._source_state is census_state
            and _current(self, self._witness, self._sources(), state)
            and hmac.compare_digest(state, self._state)
            and self.plan_sha256 == _sha(_DOMAIN + self._unsigned_bytes())
        )

    def canonical_payload(
        self, *, validate: bool = True, include_digest: bool = True
    ) -> dict[str, object]:
        payload: dict[str, object] = {
            "application_sha256": self.application_sha256,
            "backend": self.backend,
            "flags": {
                **{name: getattr(self, name) for name in _TRUE_FLAGS},
                **{name: getattr(self, name) for name in _FALSE_FLAGS},
                "non_authoritative": self.non_authoritative,
            },
            "materialization_count": self.materialization_count,
            "materializations": [
                row.canonical_payload() for row in self.materializations
            ],
            "schema_version": self.schema_version,
            "site_count": self.site_count,
            "slot_count": self.slot_count,
            "source_census_sha256": self.source_census_sha256,
            "writer_entry_sha256": self.writer_entry_sha256,
            "writer_entry_virtual_address": self.writer_entry_virtual_address,
            "writer_store_sha256s": list(self.writer_store_sha256s),
            "writer_store_virtual_addresses": list(
                self.writer_store_virtual_addresses
            ),
        }
        if include_digest:
            payload["plan_sha256"] = self.plan_sha256
        if validate and not self._fast_validate():
            _fail("ASan writer plan is stale or forged")
        return payload

    def canonical_bytes(self) -> bytes:
        return _canonical(self.canonical_payload())

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("AsanInterceptorWriterPlan cannot be serialized")


@dataclass(frozen=True, order=True, slots=True)
class AsanWriterRegistration:
    slot: ObjectRelativeLocation
    registration_instruction_virtual_address: int
    registration_instruction_runtime_address: int
    writer_call_runtime_address: int
    writer_return_runtime_address: int
    runtime_slot_address: int

    def __post_init__(self) -> None:
        if (
            type(self.slot) is not ObjectRelativeLocation
            or self.slot.object_index != 0
            or type(self.registration_instruction_virtual_address) is not int
            or type(self.registration_instruction_runtime_address) is not int
            or self.registration_instruction_runtime_address
            != self.registration_instruction_virtual_address
            or type(self.writer_call_runtime_address) is not int
            or type(self.writer_return_runtime_address) is not int
            or self.writer_call_runtime_address <= 0
            or self.writer_return_runtime_address
            != self.writer_call_runtime_address + 5
            or type(self.runtime_slot_address) is not int
            or self.runtime_slot_address != self.slot.virtual_address
        ):
            raise ValueError("ASan writer registration is malformed")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "registration_instruction_runtime_address":
                self.registration_instruction_runtime_address,
            "registration_instruction_virtual_address":
                self.registration_instruction_virtual_address,
            "runtime_slot_address": self.runtime_slot_address,
            "slot": self.slot.canonical_payload(),
            "writer_call_runtime_address": self.writer_call_runtime_address,
            "writer_return_runtime_address": self.writer_return_runtime_address,
        }


@dataclass(frozen=True, order=True, slots=True)
class AsanWriterEntryCall:
    writer_call_runtime_address: int
    writer_return_runtime_address: int
    runtime_slot_address: int
    target_ordinal: int
    dynamic_slot: bool

    def __post_init__(self) -> None:
        if (
            type(self.writer_call_runtime_address) is not int
            or type(self.writer_return_runtime_address) is not int
            or self.writer_call_runtime_address <= 0
            or self.writer_return_runtime_address
            != self.writer_call_runtime_address + 5
            or type(self.runtime_slot_address) is not int
            or self.runtime_slot_address < 0
            or type(self.target_ordinal) is not int
            or not -1 <= self.target_ordinal < EXPECTED_SLOT_COUNT
            or type(self.dynamic_slot) is not bool
            or self.dynamic_slot != (self.runtime_slot_address == 0)
            or (self.dynamic_slot and self.target_ordinal != -1)
        ):
            raise ValueError("ASan writer entry call is malformed")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "dynamic_slot": self.dynamic_slot,
            "runtime_slot_address": self.runtime_slot_address,
            "target_ordinal": self.target_ordinal,
            "writer_call_runtime_address": self.writer_call_runtime_address,
            "writer_return_runtime_address": self.writer_return_runtime_address,
        }


_MONITOR_TRUE_FLAGS = (
    "exact_static_plan_retained",
    "non_pie_runtime_addresses_bound",
    "one_registration_per_slot_required",
    "complete_writer_entry_call_catalog_bound",
    "non_target_entry_passthrough_authenticated",
    "shared_writer_entry_breakpoint_required",
    "one_phase_armed_write_watchpoint_required",
    "exact_post_store_rips_required",
    "debug_register_restoration_required",
)
_MONITOR_FALSE_FLAGS = (
    "runtime_writer_entry_observed",
    "runtime_writes_observed",
    "complete_write_history_bound",
    "terminal_targets_bound",
    "independent_rules_emitted",
    "target_inference_performed",
    "complete_decoder_graph",
    "confinement_complete",
    "verifier_authority",
    "rollout_authority",
    "test_evolution_authority",
)


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class AsanInterceptorWriterMonitorPlan:
    source_static_plan_sha256: str
    application_sha256: str
    registrations: tuple[AsanWriterRegistration, ...]
    registration_count: int
    slot_count: int
    writer_entry_calls: tuple[AsanWriterEntryCall, ...]
    writer_entry_call_count: int
    writer_entry_runtime_address: int
    writer_post_store_rips: tuple[int, int]
    schema_version: int
    backend: str
    plan_sha256: str
    exact_static_plan_retained: bool
    non_pie_runtime_addresses_bound: bool
    one_registration_per_slot_required: bool
    complete_writer_entry_call_catalog_bound: bool
    non_target_entry_passthrough_authenticated: bool
    shared_writer_entry_breakpoint_required: bool
    one_phase_armed_write_watchpoint_required: bool
    exact_post_store_rips_required: bool
    debug_register_restoration_required: bool
    runtime_writer_entry_observed: bool
    runtime_writes_observed: bool
    complete_write_history_bound: bool
    terminal_targets_bound: bool
    independent_rules_emitted: bool
    target_inference_performed: bool
    complete_decoder_graph: bool
    confinement_complete: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _static_plan: AsanInterceptorWriterPlan = field(repr=False)
    _source_state: bytes = field(repr=False)
    _state: bytes = field(repr=False)
    _witness: object = field(repr=False)

    def __init__(
        self,
        token: object,
        static_plan: AsanInterceptorWriterPlan,
        source_state: bytes,
        registrations: tuple[AsanWriterRegistration, ...],
        writer_entry_calls: tuple[AsanWriterEntryCall, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError(
                "AsanInterceptorWriterMonitorPlan is factory-minted"
            )
        values: dict[str, object] = {
            "source_static_plan_sha256": static_plan.plan_sha256,
            "application_sha256": static_plan.application_sha256,
            "registrations": registrations,
            "registration_count": len(registrations),
            "slot_count": len(registrations),
            "writer_entry_calls": writer_entry_calls,
            "writer_entry_call_count": len(writer_entry_calls),
            "writer_entry_runtime_address": WRITER_ENTRY_VIRTUAL_ADDRESS,
            "writer_post_store_rips": tuple(
                address + 4 for address in WRITER_STORE_VIRTUAL_ADDRESSES
            ),
            "schema_version": SCHEMA_VERSION,
            "backend": "asan-interceptor-writer-live-monitor-plan-x86_64-v1",
            "plan_sha256": "",
            **{name: True for name in _MONITOR_TRUE_FLAGS},
            **{name: False for name in _MONITOR_FALSE_FLAGS},
            "non_authoritative": True,
            "_static_plan": static_plan,
            "_source_state": source_state,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "plan_sha256",
            _sha(_MONITOR_DOMAIN + self._unsigned_bytes()),
        )
        state = _canonical(self.canonical_payload(validate=False))
        object.__setattr__(self, "_state", state)
        object.__setattr__(
            self, "_witness", _retain(self, self._sources(), state)
        )

    def _sources(self) -> tuple[object, ...]:
        return (
            self._static_plan,
            self._source_state,
            self.registrations,
            self.writer_entry_calls,
            self._state,
        )

    def _unsigned_bytes(self) -> bytes:
        return _canonical(
            self.canonical_payload(validate=False, include_digest=False)
        )

    def _fast_validate(self) -> bool:
        return bool(
            self._local_validate()
            and self._static_plan._fast_validate()
        )

    def _local_validate(self) -> bool:
        try:
            source_state = self._static_plan._state
            state = _canonical(self.canonical_payload(validate=False))
        except (AttributeError, TypeError, ValueError):
            return False
        return bool(
            type(self) is AsanInterceptorWriterMonitorPlan
            and self._static_plan._local_validate()
            and self._source_state is source_state
            and _current(self, self._witness, self._sources(), state)
            and hmac.compare_digest(state, self._state)
            and self.plan_sha256
            == _sha(_MONITOR_DOMAIN + self._unsigned_bytes())
        )

    def canonical_payload(
        self, *, validate: bool = True, include_digest: bool = True
    ) -> dict[str, object]:
        payload: dict[str, object] = {
            "application_sha256": self.application_sha256,
            "backend": self.backend,
            "flags": {
                **{
                    name: getattr(self, name)
                    for name in _MONITOR_TRUE_FLAGS
                },
                **{
                    name: getattr(self, name)
                    for name in _MONITOR_FALSE_FLAGS
                },
                "non_authoritative": self.non_authoritative,
            },
            "registration_count": self.registration_count,
            "registrations": [
                row.canonical_payload() for row in self.registrations
            ],
            "schema_version": self.schema_version,
            "slot_count": self.slot_count,
            "source_static_plan_sha256": self.source_static_plan_sha256,
            "writer_entry_call_count": self.writer_entry_call_count,
            "writer_entry_calls": [
                row.canonical_payload() for row in self.writer_entry_calls
            ],
            "writer_entry_runtime_address":
                self.writer_entry_runtime_address,
            "writer_post_store_rips": list(self.writer_post_store_rips),
        }
        if include_digest:
            payload["plan_sha256"] = self.plan_sha256
        if validate and not self._fast_validate():
            _fail("ASan writer live monitor plan is stale or forged")
        return payload

    def canonical_bytes(self) -> bytes:
        return _canonical(self.canonical_payload())

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError(
            "AsanInterceptorWriterMonitorPlan cannot be serialized"
        )


def build_asan_interceptor_writer_plan(
    census: RelocationAbsentRipCensus,
) -> AsanInterceptorWriterPlan:
    """Bind the exact fixed-profile writer catalog to retained application bytes."""
    if type(census) is not RelocationAbsentRipCensus:
        raise TypeError("census must be one exact G6I10S result")
    source_state = census.canonical_bytes()
    if (
        not census._fast_validate()
        or not _census_current(
            census, census._witness, census._sources(), census._state
        )
        or source_state != census._state
        or census._held_objects[0].sha256 != _APP_SHA256
        or _sha(census._object_bytes[0]) != _APP_SHA256
    ):
        _fail("G6I10S3 census or retained application identity differs")
    result, _state = (
        _build_asan_interceptor_writer_plan_from_validated_census(
            census,
            census._state,
        )
    )
    return result


def _build_asan_interceptor_writer_plan_from_validated_census(
    census: RelocationAbsentRipCensus,
    source_state: bytes,
) -> tuple[AsanInterceptorWriterPlan, bytes]:
    """Mint from one exact G6I10S state already validated in this audit."""
    if (
        type(census) is not RelocationAbsentRipCensus
        or type(source_state) is not bytes
    ):
        raise TypeError("validated G6I10S census and state must have exact types")
    if source_state is not census._state:
        _fail("validated G6I10S3 census lacks its exact retained state")
    try:
        held_application_sha256 = census._held_objects[0].sha256
        raw = census._object_bytes[0]
    except (AttributeError, IndexError) as exc:
        raise AsanInterceptorWriterPlanError(
            "G6I10S3 retained application is unavailable"
        ) from exc
    if held_application_sha256 != _APP_SHA256 or _sha(raw) != _APP_SHA256:
        _fail("G6I10S3 retained application identity differs")
    rows = tuple(
        row for row in census.rows
        if row.classification == ASAN_WRITABLE_INTERCEPTOR
    )
    slots = {row.slot_virtual_address for row in rows}
    sites = {
        (row.site.virtual_address, row.slot_virtual_address, row.terminator)
        for row in rows
    }
    catalog_sites = {
        (
            address,
            slot,
            "call_indirect" if kind == "call" else "jump_indirect",
        )
        for address, slot, kind in _MATERIALIZATIONS
        if kind in {"call", "jump"}
    }
    if (
        len(rows) != EXPECTED_SITE_COUNT
        or len(slots) != EXPECTED_SLOT_COUNT
        or len(_MATERIALIZATIONS) != EXPECTED_MATERIALIZATION_COUNT
        or len(set(_MATERIALIZATIONS)) != EXPECTED_MATERIALIZATION_COUNT
        or sites - catalog_sites
        or {slot for _address, slot, _kind in _MATERIALIZATIONS} != slots
        or {
            slot for _address, slot, kind in _MATERIALIZATIONS
            if kind == "registration"
        } != slots
        or sum(
            kind == "registration"
            for _address, _slot, kind in _MATERIALIZATIONS
        ) != EXPECTED_SLOT_COUNT
        or set(_REGISTRATION_CALLS)
        != {
            address for address, _slot, kind in _MATERIALIZATIONS
            if kind == "registration"
        }
    ):
        _fail("ASan census or materialization catalog drifted")

    segments = _elf_segments(raw)
    materializations: list[AsanSlotMaterialization] = []
    for address, slot, kind in _MATERIALIZATIONS:
        expected = _rip_bytes(address, slot, kind)
        offset, observed = _window(
            raw, segments, address, len(expected), required_flags=0x01
        )
        if observed != expected:
            _fail("ASan materialization bytes differ")
        call_address = _REGISTRATION_CALLS.get(address)
        call_offset: int | None = None
        call_raw: bytes | None = None
        if call_address is not None:
            if call_address == address + 10:
                _middle_offset, middle = _window(
                    raw, segments, address + 7, 3, required_flags=0x01
                )
                if middle != b"\x4c\x89\xe7":
                    _fail("ASan registration lost its exact RDI handoff")
            elif call_address != address + 7:
                _fail("ASan registration call adjacency drifted")
            expected_call = _direct_call_bytes(call_address)
            call_offset, call_raw = _window(
                raw,
                segments,
                call_address,
                len(expected_call),
                required_flags=0x01,
            )
            if call_raw != expected_call:
                _fail("ASan registration call target differs")
        materializations.append(AsanSlotMaterialization(
            address,
            slot,
            kind,
            offset,
            observed.hex(),
            _sha(observed),
            call_address,
            call_offset,
            call_raw.hex() if call_raw is not None else None,
            _sha(call_raw) if call_raw is not None else None,
        ))

    _entry_offset, entry = _window(
        raw, segments, WRITER_ENTRY_VIRTUAL_ADDRESS, 4, required_flags=0x01
    )
    if entry != b"\xf3\x0f\x1e\xfa":
        _fail("ASan shared writer entry differs")
    _retain_offset, retain_rsi = _window(
        raw, segments, 0x4F9954, 3, required_flags=0x01
    )
    if retain_rsi != b"\x49\x89\xf4":
        _fail("ASan shared writer no longer retains RSI in R12")
    stores: list[bytes] = []
    for address in WRITER_STORE_VIRTUAL_ADDRESSES:
        _offset, store = _window(
            raw, segments, address, 4, required_flags=0x01
        )
        if store != b"\x49\x89\x04\x24":
            _fail("ASan shared writer store no longer uses retained RSI")
        stores.append(store)
    result = AsanInterceptorWriterPlan(
        _TOKEN,
        census,
        census._state,
        tuple(materializations),
        _sha(entry),
        (_sha(stores[0]), _sha(stores[1])),
    )
    if source_state is not census._state or not result._local_validate():
        _fail("ASan writer plan changed during mint")
    return result, result._state


def build_asan_interceptor_writer_monitor_plan(
    static_plan: AsanInterceptorWriterPlan,
) -> AsanInterceptorWriterMonitorPlan:
    """Derive the pre-root monitor contract from one exact static plan."""
    if type(static_plan) is not AsanInterceptorWriterPlan:
        raise TypeError(
            "static_plan must be one exact ASan interceptor writer plan"
        )
    source_state = static_plan.canonical_bytes()
    try:
        raw = static_plan._census._object_bytes[0]
    except (AttributeError, IndexError) as exc:
        raise AsanInterceptorWriterPlanError(
            "ASan static plan retained application is unavailable"
        ) from exc
    if (
        not static_plan._fast_validate()
        or source_state != static_plan._state
        or len(raw) < 18
        or int.from_bytes(raw[16:18], "little") != 2
    ):
        _fail("ASan monitor plan requires the exact non-PIE static plan")
    result, _state = (
        _build_asan_interceptor_writer_monitor_plan_from_validated_static_plan(
            static_plan,
            static_plan._state,
        )
    )
    return result


def _scan_writer_entry_calls(
    raw: bytes,
    registrations: tuple[AsanWriterRegistration, ...],
) -> tuple[AsanWriterEntryCall, ...]:
    """Decode every exact direct call to the shared writer in executable bytes."""
    segments = _elf_segments(raw)
    target_by_pair = {
        (
            row.writer_call_runtime_address,
            row.runtime_slot_address,
        ): ordinal
        for ordinal, row in enumerate(registrations)
    }
    rows: list[AsanWriterEntryCall] = []
    for kind, flags, virtual, offset, file_size, _memory_size in segments:
        if kind != 1 or flags & 0x01 == 0:
            continue
        segment = raw[offset : offset + file_size]
        for local in range(0, max(0, len(segment) - 4)):
            if segment[local] != 0xE8:
                continue
            call_address = virtual + local
            displacement = int.from_bytes(
                segment[local + 1 : local + 5],
                "little",
                signed=True,
            )
            if call_address + 5 + displacement != WRITER_ENTRY_VIRTUAL_ADDRESS:
                continue
            slot = 0
            dynamic_slot = False
            # Every fixed-slot call loads RSI with one RIP-relative LEA in
            # the preceding 24 bytes.  Select the nearest such definition;
            # the exact application digest and complete call count bind the
            # intervening instructions as well as this bounded decoder.
            for distance in range(7, 25):
                lea_address = call_address - distance
                _lea_offset, candidate = _window(
                    raw,
                    segments,
                    lea_address,
                    7,
                    required_flags=0x01,
                )
                if candidate[:3] == b"\x48\x8d\x35":
                    slot = (
                        lea_address
                        + 7
                        + int.from_bytes(
                            candidate[3:7], "little", signed=True
                        )
                    )
                    break
            if slot == 0 and call_address == 0x430D54:
                _dynamic_offset, dynamic = _window(
                    raw, segments, 0x430D4E, 6, required_flags=0x01
                )
                if dynamic != b"\x4c\x89\xe6\x48\x89\xdf":
                    _fail("ASan dynamic writer fallback differs")
                dynamic_slot = True
            if slot == 0 and not dynamic_slot:
                _fail("ASan writer entry call lacks an exact RSI source")
            rows.append(AsanWriterEntryCall(
                call_address,
                call_address + 5,
                slot,
                target_by_pair.get((call_address, slot), -1),
                dynamic_slot,
            ))
    result = tuple(rows)
    if (
        len(result) != EXPECTED_WRITER_ENTRY_CALL_COUNT
        or len({row.writer_call_runtime_address for row in result})
        != EXPECTED_WRITER_ENTRY_CALL_COUNT
        or {
            (row.writer_call_runtime_address, row.runtime_slot_address)
            for row in result
            if row.target_ordinal >= 0
        }
        != {
            (row.writer_call_runtime_address, row.runtime_slot_address)
            for row in registrations
        }
        or {
            row.target_ordinal for row in result if row.target_ordinal >= 0
        } != set(range(EXPECTED_SLOT_COUNT))
        or sum(row.dynamic_slot for row in result)
        != EXPECTED_DYNAMIC_WRITER_ENTRY_CALL_COUNT
    ):
        _fail("ASan complete writer entry-call catalog drifted")
    return result


def _build_asan_interceptor_writer_monitor_plan_from_validated_static_plan(
    static_plan: AsanInterceptorWriterPlan,
    source_state: bytes,
) -> tuple[AsanInterceptorWriterMonitorPlan, bytes]:
    """Mint from one exact static plan already validated in this audit."""
    if (
        type(static_plan) is not AsanInterceptorWriterPlan
        or type(source_state) is not bytes
    ):
        raise TypeError("validated ASan static plan and state need exact types")
    if source_state is not static_plan._state:
        _fail("validated ASan static plan lacks its exact retained state")
    try:
        raw = static_plan._census._object_bytes[0]
    except (AttributeError, IndexError) as exc:
        raise AsanInterceptorWriterPlanError(
            "ASan static plan retained application is unavailable"
        ) from exc
    if len(raw) < 18 or int.from_bytes(raw[16:18], "little") != 2:
        _fail("ASan monitor plan requires the exact non-PIE static plan")
    registrations = tuple(sorted(
        AsanWriterRegistration(
            ObjectRelativeLocation(0, row.slot_virtual_address),
            row.instruction_virtual_address,
            row.instruction_virtual_address,
            (
                row.writer_call_virtual_address
                if row.writer_call_virtual_address is not None
                else 0
            ),
            (
                row.writer_call_virtual_address + 5
                if row.writer_call_virtual_address is not None
                else 0
            ),
            row.slot_virtual_address,
        )
        for row in static_plan.materializations
        if row.kind == "registration"
    ))
    if (
        len(registrations) != EXPECTED_SLOT_COUNT
        or len({row.slot for row in registrations}) != EXPECTED_SLOT_COUNT
        or len({
            row.registration_instruction_virtual_address
            for row in registrations
        }) != EXPECTED_SLOT_COUNT
    ):
        _fail("ASan monitor registration inventory drifted")
    writer_entry_calls = _scan_writer_entry_calls(raw, registrations)
    result = AsanInterceptorWriterMonitorPlan(
        _TOKEN,
        static_plan,
        static_plan._state,
        registrations,
        writer_entry_calls,
    )
    if source_state is not static_plan._state or not result._local_validate():
        _fail("ASan monitor plan changed during mint")
    return result, result._state


def _validate_asan_interceptor_writer_monitor_plan_state(
    plan: object,
    retained_state: object | None = None,
) -> bytes:
    """Validate publicly, or reuse one exact locally validated retained state."""
    if type(plan) is not AsanInterceptorWriterMonitorPlan:
        raise TypeError("ASan writer monitor plan has the wrong exact type")
    if retained_state is None:
        return plan.canonical_bytes()
    if type(retained_state) is not bytes:
        raise TypeError("ASan writer monitor retained state must be exact bytes")
    if retained_state is not plan._state or not plan._local_validate():
        _fail("ASan writer monitor plan lacks its exact retained state")
    return retained_state
