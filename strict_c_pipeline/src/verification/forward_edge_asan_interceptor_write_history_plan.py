"""Planning-only whole-session write history for mutable ASan slots.

The eleven fixed-profile slots exceed x86-64's four data-watchpoint limit, and
the existing kill-all seccomp boundary forbids temporary ``mprotect`` windows.
The live parent may SINGLEBLOCK store-free blocks and write-capable blocks only
when every exact decoded write footprint is bound from stopped registers and
proved disjoint from all eleven slots. All other write-capable instructions
remain SINGLESTEP. Exact footprints identify overlap even when a store
preserves the prior value. This module binds that mechanism but observes no
step and grants no authority.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
import threading
import weakref
from typing import NoReturn

from .forward_edge_asan_interceptor_writer_plan import (
    AsanInterceptorWriterMonitorPlan,
    _validate_asan_interceptor_writer_monitor_plan_state,
)
from .forward_edge_live_decoder import ObjectRelativeLocation
from .forward_edge_asan_interceptor_write_block import (
    BACKEND as WRITE_BLOCK_CLASSIFICATION_BACKEND,
)
from .forward_edge_asan_interceptor_write_protocol import (
    BACKEND as WRITE_TRACE_PROTOCOL_BACKEND,
)
from .forward_edge_x86_memory_write_classification import (
    POLICY_SHA256 as WRITE_CLASSIFICATION_POLICY_SHA256,
)


SCHEMA_VERSION = 3
BACKEND = "asan-interceptor-selective-step-history-plan-x86_64-v3"
PAGE_SIZE = 4096
WORD_SIZE = 8
EXPECTED_PAGE_STARTS = (0x55A000, 0x55B000)
DEFAULT_RESUME_MODE = "single_block"
WRITE_BLOCK_RESUME_MODE = "single_step"
DISJOINT_WRITE_BLOCK_RESUME_MODE = "single_block"
_DOMAIN = b"c-models/g6i10s3/asan-selective-step-history-plan/v3\0"
_TOKEN = object()
_MINT_LOCK = threading.Lock()
_MINTS: dict[
    int,
    tuple[weakref.ReferenceType[object], object, tuple[object, ...], bytes],
] = {}

_TRUE_FLAGS = (
    "exact_monitor_plan_retained",
    "all_slots_page_partitioned",
    "gap_free_interval_required",
    "store_free_blocks_singleblock_required",
    "uncertified_write_capable_blocks_singlestep_required",
    "exact_disjoint_write_blocks_singleblock_required",
    "only_allowlisted_store_free_instructions_required",
    "unknown_instructions_singlestep_required",
    "single_owner_protocol_required",
    "resume_permit_before_ptrace_required",
    "pre_instruction_registers_required",
    "exact_instruction_bytes_required",
    "decoded_write_footprint_required",
    "same_value_write_detection_required",
    "implicit_string_atomic_vector_stores_rejected_unless_decoded",
    "single_thread_interval_required",
    "memory_permissions_unchanged_required",
    "post_filter_syscalls_forbidden",
)
_FALSE_FLAGS = (
    "runtime_steps_observed",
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


class AsanInterceptorWriteHistoryPlanError(RuntimeError):
    """The write-history plan is stale, malformed, or cross-spliced."""


def _fail(message: str) -> NoReturn:
    raise AsanInterceptorWriteHistoryPlanError(message)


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
        raise AsanInterceptorWriteHistoryPlanError(
            "ASan write-history plan is not canonical JSON"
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
            _fail("ASan write-history plan mint identity collided")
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


@dataclass(frozen=True, order=True, slots=True)
class AsanWriteHistoryPage:
    page_start: int
    page_size: int
    slots: tuple[ObjectRelativeLocation, ...]

    def __post_init__(self) -> None:
        if (
            type(self.page_start) is not int
            or self.page_start <= 0
            or self.page_start % PAGE_SIZE != 0
            or self.page_size != PAGE_SIZE
            or type(self.slots) is not tuple
            or not self.slots
            or tuple(sorted(self.slots)) != self.slots
            or len(set(self.slots)) != len(self.slots)
            or any(
                type(slot) is not ObjectRelativeLocation
                or slot.object_index != 0
                or slot.virtual_address % WORD_SIZE != 0
                or not (
                    self.page_start
                    <= slot.virtual_address
                    <= self.page_start + PAGE_SIZE - WORD_SIZE
                )
                for slot in self.slots
            )
        ):
            raise ValueError("ASan write-history page is malformed")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "page_size": self.page_size,
            "page_start": self.page_start,
            "slots": [slot.canonical_payload() for slot in self.slots],
        }


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class AsanInterceptorWriteHistoryPlan:
    source_monitor_plan_sha256: str
    application_sha256: str
    pages: tuple[AsanWriteHistoryPage, ...]
    page_count: int
    slot_count: int
    word_size: int
    default_resume_mode: str
    write_block_resume_mode: str
    disjoint_write_block_resume_mode: str
    write_block_classification_backend: str
    write_trace_protocol_backend: str
    write_classification_policy_sha256: str
    schema_version: int
    backend: str
    plan_sha256: str
    exact_monitor_plan_retained: bool
    all_slots_page_partitioned: bool
    gap_free_interval_required: bool
    store_free_blocks_singleblock_required: bool
    uncertified_write_capable_blocks_singlestep_required: bool
    exact_disjoint_write_blocks_singleblock_required: bool
    only_allowlisted_store_free_instructions_required: bool
    unknown_instructions_singlestep_required: bool
    single_owner_protocol_required: bool
    resume_permit_before_ptrace_required: bool
    pre_instruction_registers_required: bool
    exact_instruction_bytes_required: bool
    decoded_write_footprint_required: bool
    same_value_write_detection_required: bool
    implicit_string_atomic_vector_stores_rejected_unless_decoded: bool
    single_thread_interval_required: bool
    memory_permissions_unchanged_required: bool
    post_filter_syscalls_forbidden: bool
    runtime_steps_observed: bool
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
    _monitor: AsanInterceptorWriterMonitorPlan = field(repr=False)
    _source_state: bytes = field(repr=False)
    _state: bytes = field(repr=False)
    _witness: object = field(repr=False)

    def __init__(
        self,
        token: object,
        monitor: AsanInterceptorWriterMonitorPlan,
        source_state: bytes,
        pages: tuple[AsanWriteHistoryPage, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError(
                "AsanInterceptorWriteHistoryPlan is factory-minted"
            )
        values: dict[str, object] = {
            "source_monitor_plan_sha256": monitor.plan_sha256,
            "application_sha256": monitor.application_sha256,
            "pages": pages,
            "page_count": len(pages),
            "slot_count": sum(len(page.slots) for page in pages),
            "word_size": WORD_SIZE,
            "default_resume_mode": DEFAULT_RESUME_MODE,
            "write_block_resume_mode": WRITE_BLOCK_RESUME_MODE,
            "disjoint_write_block_resume_mode":
                DISJOINT_WRITE_BLOCK_RESUME_MODE,
            "write_block_classification_backend":
                WRITE_BLOCK_CLASSIFICATION_BACKEND,
            "write_trace_protocol_backend": WRITE_TRACE_PROTOCOL_BACKEND,
            "write_classification_policy_sha256":
                WRITE_CLASSIFICATION_POLICY_SHA256,
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "plan_sha256": "",
            **{name: True for name in _TRUE_FLAGS},
            **{name: False for name in _FALSE_FLAGS},
            "non_authoritative": True,
            "_monitor": monitor,
            "_source_state": source_state,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self, "plan_sha256", _sha(_DOMAIN + self._unsigned_bytes())
        )
        state = _canonical(self.canonical_payload(validate=False))
        object.__setattr__(self, "_state", state)
        object.__setattr__(
            self, "_witness", _retain(self, self._sources(), state)
        )

    def _sources(self) -> tuple[object, ...]:
        return (self._monitor, self._source_state, self.pages, self._state)

    def _unsigned_bytes(self) -> bytes:
        return _canonical(
            self.canonical_payload(validate=False, include_digest=False)
        )

    def _local_validate(self) -> bool:
        try:
            state = _canonical(self.canonical_payload(validate=False))
        except (AttributeError, TypeError, ValueError):
            return False
        return bool(
            type(self) is AsanInterceptorWriteHistoryPlan
            and self._source_state is self._monitor._state
            and _current(self, self._witness, self._sources(), state)
            and hmac.compare_digest(state, self._state)
            and self.plan_sha256 == _sha(_DOMAIN + self._unsigned_bytes())
        )

    def _fast_validate(self) -> bool:
        return bool(self._local_validate() and self._monitor._local_validate())

    def canonical_payload(
        self, *, validate: bool = True, include_digest: bool = True
    ) -> dict[str, object]:
        payload: dict[str, object] = {
            "application_sha256": self.application_sha256,
            "backend": self.backend,
            "default_resume_mode": self.default_resume_mode,
            "flags": {
                **{name: getattr(self, name) for name in _TRUE_FLAGS},
                **{name: getattr(self, name) for name in _FALSE_FLAGS},
                "non_authoritative": self.non_authoritative,
            },
            "page_count": self.page_count,
            "pages": [page.canonical_payload() for page in self.pages],
            "schema_version": self.schema_version,
            "slot_count": self.slot_count,
            "source_monitor_plan_sha256": self.source_monitor_plan_sha256,
            "word_size": self.word_size,
            "write_block_resume_mode": self.write_block_resume_mode,
            "disjoint_write_block_resume_mode":
                self.disjoint_write_block_resume_mode,
            "write_block_classification_backend":
                self.write_block_classification_backend,
            "write_trace_protocol_backend": self.write_trace_protocol_backend,
            "write_classification_policy_sha256":
                self.write_classification_policy_sha256,
        }
        if include_digest:
            payload["plan_sha256"] = self.plan_sha256
        if validate and not self._fast_validate():
            _fail("ASan write-history plan is stale or forged")
        return payload

    def canonical_bytes(self) -> bytes:
        return _canonical(self.canonical_payload())

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("AsanInterceptorWriteHistoryPlan cannot be serialized")


def build_asan_interceptor_write_history_plan(
    monitor: AsanInterceptorWriterMonitorPlan,
) -> AsanInterceptorWriteHistoryPlan:
    """Bind the exact two-page, selective-step history mechanism."""

    if type(monitor) is not AsanInterceptorWriterMonitorPlan:
        raise TypeError("monitor must be an exact ASan writer monitor plan")
    try:
        source_state = (
            _validate_asan_interceptor_writer_monitor_plan_state(
                monitor, monitor._state
            )
        )
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        raise AsanInterceptorWriteHistoryPlanError(
            "source monitor plan is stale or forged"
        ) from exc
    grouped: dict[int, list[ObjectRelativeLocation]] = {}
    for registration in monitor.registrations:
        slot = registration.slot
        grouped.setdefault(
            slot.virtual_address // PAGE_SIZE * PAGE_SIZE, []
        ).append(slot)
    if tuple(sorted(grouped)) != EXPECTED_PAGE_STARTS:
        _fail("ASan slot page partition drifted")
    pages = tuple(
        AsanWriteHistoryPage(
            page_start=page_start,
            page_size=PAGE_SIZE,
            slots=tuple(sorted(grouped[page_start])),
        )
        for page_start in EXPECTED_PAGE_STARTS
    )
    flattened = tuple(slot for page in pages for slot in page.slots)
    expected = tuple(sorted(row.slot for row in monitor.registrations))
    if (
        len(flattened) != monitor.slot_count
        or flattened != expected
        or len(set(flattened)) != monitor.slot_count
    ):
        _fail("ASan slot page coverage is incomplete")
    return AsanInterceptorWriteHistoryPlan(
        _TOKEN, monitor, source_state, pages
    )


__all__ = [
    "AsanInterceptorWriteHistoryPlan",
    "AsanInterceptorWriteHistoryPlanError",
    "AsanWriteHistoryPage",
    "BACKEND",
    "DEFAULT_RESUME_MODE",
    "EXPECTED_PAGE_STARTS",
    "PAGE_SIZE",
    "SCHEMA_VERSION",
    "WORD_SIZE",
    "WRITE_BLOCK_RESUME_MODE",
    "build_asan_interceptor_write_history_plan",
]
