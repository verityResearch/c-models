"""Bind live pre-root resolver and relocation-write causality for G6I10H.

The input boundary already proves that every selected word and prospective
software patch exists before relocation.  This module accepts only a complete
same-run trace: every IRELATIVE row must carry its resolver entry, bounded
single-block-traced return, returned value, and watched slot write; the two IFUNC rows retain their
exact static interposition selection and require watched writes.  It emits no
indirect rule and grants no verifier or rollout authority.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
import threading
from typing import NoReturn
import weakref

from .forward_edge_missing_rip_pre_relocation_boundary import (
    MissingRipPreRelocationBoundaryEvidence,
)
from .forward_edge_missing_rip_resolver_causality_plan import (
    EXPECTED_INTERPOSITION_COUNT,
    EXPECTED_IRELATIVE_COUNT,
    EXPECTED_MAX_RESOLVER_BRANCH_STEPS,
    EXPECTED_SLOT_COUNT,
)
from .forward_edge_runtime_object_bijection import RuntimeObjectMap
from .forward_edge_runtime_resolver_candidates import (
    RuntimeResolverCandidateInventory,
)


SCHEMA_VERSION = 1
BACKEND = "missing-rip-resolver-causality-trace-x86_64-v1"
_DOMAIN = b"c-models-missing-rip-resolver-causality-trace-v1\0"
_TOKEN = object()
_MINT_LOCK = threading.Lock()
_MINTS: dict[
    int,
    tuple[weakref.ReferenceType[object], object, tuple[object, ...], bytes],
] = {}
_SOFTWARE_TRAP_CODES = {1, 128}
_WRITE_TRAP_CODES = {2, 4}
_TRUE_FLAGS = (
    "pre_relocation_boundary_retained",
    "all_irelative_resolver_entries_observed",
    "all_irelative_returns_singleblock_traced",
    "all_irelative_return_values_bound",
    "all_selected_slot_writes_observed",
    "ifunc_interposition_selection_retained",
    "all_patch_bytes_restored",
    "root_process_bytes_reattested",
    "single_task_topology_bound",
    "resolver_causality_bound",
    "non_authoritative",
)
_FALSE_FLAGS = (
    "independent_rules_emitted",
    "target_inference_performed",
    "natural_history_bound",
    "global_history_bound",
    "gap_free_history",
    "complete_decoder_graph",
    "confinement_complete",
    "verifier_authority",
    "rollout_authority",
    "test_evolution_authority",
)


class MissingRipResolverCausalityTraceError(RuntimeError):
    """The live resolver-causality evidence failed closed."""


def _fail(message: str) -> NoReturn:
    raise MissingRipResolverCausalityTraceError(message)


def _release(key: int, reference: weakref.ReferenceType[object]) -> None:
    with _MINT_LOCK:
        current = _MINTS.get(key)
        if current is not None and current[0] is reference:
            _MINTS.pop(key, None)


def _retain(owner: object, sources: tuple[object, ...], state: bytes) -> object:
    witness = object()
    key = id(owner)
    reference = weakref.ref(
        owner,
        lambda observed, retained_key=key: _release(retained_key, observed),
    )
    with _MINT_LOCK:
        if key in _MINTS:
            _fail("resolver causality evidence mint identity collided")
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


def _canonical(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise MissingRipResolverCausalityTraceError(
            "resolver causality trace is not canonical JSON"
        ) from exc


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True, order=True, slots=True)
class IrelativeResolverCausalityObservation:
    ordinal: int
    resolver_runtime_address: int
    entry_rsp: int
    return_address: int
    return_rsp: int
    returned_value: int
    branch_step_count: int
    slot_runtime_address: int
    post_write_rip: int
    written_value: int
    hardware_slot: int
    entry_trap_code: int
    return_trap_code: int
    write_trap_code: int

    def canonical_payload(self) -> list[int]:
        values = (
            self.ordinal,
            self.resolver_runtime_address,
            self.entry_rsp,
            self.return_address,
            self.return_rsp,
            self.returned_value,
            self.branch_step_count,
            self.slot_runtime_address,
            self.post_write_rip,
            self.written_value,
            self.hardware_slot,
            self.entry_trap_code,
            self.return_trap_code,
            self.write_trap_code,
        )
        if (
            any(type(value) is not int or value < 0 for value in values)
            or self.ordinal >= EXPECTED_SLOT_COUNT
            or min(
                self.resolver_runtime_address,
                self.entry_rsp,
                self.return_address,
                self.return_rsp,
                self.returned_value,
                self.slot_runtime_address,
                self.post_write_rip,
                self.written_value,
            ) <= 0
            or self.hardware_slot not in {0, 1, 2, 3}
            or self.entry_trap_code not in _SOFTWARE_TRAP_CODES
            or self.return_trap_code != 2
            or self.write_trap_code not in _WRITE_TRAP_CODES
            or self.entry_rsp > (1 << 64) - 9
            or self.return_rsp != self.entry_rsp + 8
            or not 1 <= self.branch_step_count
            <= EXPECTED_MAX_RESOLVER_BRANCH_STEPS
        ):
            _fail("IRELATIVE causality observation is malformed")
        return list(values)


@dataclass(frozen=True, order=True, slots=True)
class IfuncInterpositionWriteObservation:
    ordinal: int
    symbol_name: str
    symbol_version: str
    slot_runtime_address: int
    post_write_rip: int
    written_value: int
    hardware_slot: int
    write_trap_code: int

    def canonical_payload(self) -> list[object]:
        if (
            type(self.ordinal) is not int
            or not 0 <= self.ordinal < EXPECTED_SLOT_COUNT
            or type(self.symbol_name) is not str
            or not self.symbol_name
            or type(self.symbol_version) is not str
            or not self.symbol_version
            or type(self.slot_runtime_address) is not int
            or self.slot_runtime_address <= 0
            or type(self.post_write_rip) is not int
            or self.post_write_rip <= 0
            or type(self.written_value) is not int
            or self.written_value <= 0
            or self.hardware_slot not in {0, 1}
            or self.write_trap_code not in _WRITE_TRAP_CODES
        ):
            _fail("IFUNC interposition-write observation is malformed")
        return [
            self.ordinal,
            self.symbol_name,
            self.symbol_version,
            self.slot_runtime_address,
            self.post_write_rip,
            self.written_value,
            self.hardware_slot,
            self.write_trap_code,
        ]


def _in_executable_object(
    boundary: MissingRipPreRelocationBoundaryEvidence,
    address: int,
    object_index: int,
) -> bool:
    try:
        held = boundary._root_seal.held_objects[object_index]
    except (AttributeError, IndexError, TypeError):
        return False
    matches = tuple(
        row
        for row in boundary._root_seal.maps
        if type(row) is RuntimeObjectMap
        and row.permissions == "r-xp"
        and row.device == held.device
        and row.inode == held.inode
        and row.start <= address < row.end
    )
    return len(matches) == 1


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class MissingRipResolverCausalityTraceEvidence:
    boundary_evidence_sha256: str
    causality_plan_sha256: str
    runtime_object_seal_sha256: str
    tracee_pid: int
    root_entry_runtime_address: int
    root_rsp: int
    root_ssp: int
    root_trap_code: int
    resolver_entry_count: int
    resolver_return_count: int
    irelative: tuple[IrelativeResolverCausalityObservation, ...]
    interposition: tuple[IfuncInterpositionWriteObservation, ...]
    result_sha256: str
    schema_version: int
    backend: str
    pre_relocation_boundary_retained: bool
    all_irelative_resolver_entries_observed: bool
    all_irelative_returns_singleblock_traced: bool
    all_irelative_return_values_bound: bool
    all_selected_slot_writes_observed: bool
    ifunc_interposition_selection_retained: bool
    all_patch_bytes_restored: bool
    root_process_bytes_reattested: bool
    single_task_topology_bound: bool
    resolver_causality_bound: bool
    non_authoritative: bool
    independent_rules_emitted: bool
    target_inference_performed: bool
    natural_history_bound: bool
    global_history_bound: bool
    gap_free_history: bool
    complete_decoder_graph: bool
    confinement_complete: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    _boundary: MissingRipPreRelocationBoundaryEvidence = field(
        repr=False, compare=False
    )
    _runtime_resolver_inventory: RuntimeResolverCandidateInventory | None = field(
        repr=False, compare=False
    )
    _boundary_state: bytes = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        boundary: MissingRipPreRelocationBoundaryEvidence,
        *,
        root_entry_runtime_address: int,
        root_rsp: int,
        root_ssp: int,
        root_trap_code: int,
        resolver_entry_count: int,
        resolver_return_count: int,
        irelative: tuple[IrelativeResolverCausalityObservation, ...],
        interposition: tuple[IfuncInterpositionWriteObservation, ...],
        runtime_resolver_inventory: RuntimeResolverCandidateInventory | None = None,
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("resolver causality evidence is binder-minted")
        values: dict[str, object] = {
            "boundary_evidence_sha256": boundary.result_sha256,
            "causality_plan_sha256": boundary.causality_plan_sha256,
            "runtime_object_seal_sha256": boundary.runtime_object_seal_sha256,
            "tracee_pid": boundary.tracee_pid,
            "root_entry_runtime_address": root_entry_runtime_address,
            "root_rsp": root_rsp,
            "root_ssp": root_ssp,
            "root_trap_code": root_trap_code,
            "resolver_entry_count": resolver_entry_count,
            "resolver_return_count": resolver_return_count,
            "irelative": irelative,
            "interposition": interposition,
            "result_sha256": "",
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            **{name: True for name in _TRUE_FLAGS},
            **{name: False for name in _FALSE_FLAGS},
            "_boundary": boundary,
            "_runtime_resolver_inventory": runtime_resolver_inventory,
            "_boundary_state": boundary._state_bytes(),
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "result_sha256", _sha(
            _DOMAIN + self._unsigned_bytes()
        ))
        state = self._state_bytes()
        object.__setattr__(
            self,
            "_witness",
            _retain(self, self._sources(), state),
        )

    def _payload(self, *, include_digest: bool) -> dict[str, object]:
        payload: dict[str, object] = {
            "backend": self.backend,
            "boundary_evidence_sha256": self.boundary_evidence_sha256,
            "causality_plan_sha256": self.causality_plan_sha256,
            "counts": [
                len(self.irelative),
                len(self.interposition),
                self.resolver_entry_count,
                self.resolver_return_count,
            ],
            "flags": {
                name: getattr(self, name)
                for name in (*_TRUE_FLAGS, *_FALSE_FLAGS)
            },
            "interposition": [row.canonical_payload() for row in self.interposition],
            "irelative": [row.canonical_payload() for row in self.irelative],
            "root": [
                self.tracee_pid,
                self.root_entry_runtime_address,
                self.root_rsp,
                self.root_ssp,
                self.root_trap_code,
            ],
            "runtime_object_seal_sha256": self.runtime_object_seal_sha256,
            "schema_version": self.schema_version,
        }
        if include_digest:
            payload["result_sha256"] = self.result_sha256
        return payload

    def _unsigned_bytes(self) -> bytes:
        return _canonical(self._payload(include_digest=False))

    def _state_bytes(self) -> bytes:
        return _canonical(self._payload(include_digest=True))

    def _sources(self) -> tuple[object, ...]:
        return (
            self._boundary,
            self._runtime_resolver_inventory,
            self._boundary_state,
            self.irelative,
            self.interposition,
            self.result_sha256,
        )

    def _fast_validate(self) -> bool:
        try:
            plan = self._boundary._plan._source
            biases = dict(self._boundary._root_seal.load_biases)
            rows = plan.rows
            slots = self._boundary.slots
            root_entry = (
                plan._source._plan._inventory._plan
                .ordered_startup_policy.root_entry_rip
            )
            irelative_by_ordinal = {row.ordinal: row for row in self.irelative}
            interposition_by_ordinal = {
                row.ordinal: row for row in self.interposition
            }
            runtime_inventory = self._runtime_resolver_inventory
            if runtime_inventory is not None:
                runtime_inventory.canonical_bytes()
        except (AttributeError, TypeError, ValueError, RuntimeError):
            return False
        if (
            len(rows) != len(slots)
            or len(irelative_by_ordinal) != len(self.irelative)
            or len(interposition_by_ordinal) != len(self.interposition)
        ):
            return False
        for ordinal, (plan_row, slot) in enumerate(zip(rows, slots, strict=True)):
            selector = plan_row.word.selector
            expected = slot.expected_final_value
            if plan_row.method.startswith("observe_irelative"):
                observed = irelative_by_ordinal.get(ordinal)
                if (
                    observed is None
                    or ordinal in interposition_by_ordinal
                    or observed.resolver_runtime_address
                    != biases[selector.resolver.object_index]
                    + selector.resolver.virtual_address
                    or observed.slot_runtime_address != slot.runtime_address
                    or observed.returned_value != expected
                    or observed.written_value != expected
                    or not _in_executable_object(
                        self._boundary,
                        observed.resolver_runtime_address,
                        selector.resolver.object_index,
                    )
                    or not _in_executable_object(
                        self._boundary,
                        observed.return_address,
                        self._boundary._plan.loader_object_index,
                    )
                    or not _in_executable_object(
                        self._boundary,
                        observed.post_write_rip,
                        self._boundary._plan.loader_object_index,
                    )
                ):
                    return False
            else:
                observed = interposition_by_ordinal.get(ordinal)
                if (
                    observed is None
                    or ordinal in irelative_by_ordinal
                    or observed.symbol_name != plan_row.symbol_name
                    or observed.symbol_version != plan_row.symbol_version
                    or observed.slot_runtime_address != slot.runtime_address
                    or observed.written_value != expected
                    or not _in_executable_object(
                        self._boundary,
                        observed.post_write_rip,
                        self._boundary._plan.loader_object_index,
                    )
                ):
                    return False
        return bool(
            type(self) is MissingRipResolverCausalityTraceEvidence
            and _current(
                self,
                self._witness,
                self._sources(),
                self._state_bytes(),
            )
            and self._boundary._fast_validate()
            and hmac.compare_digest(
                self._boundary._state_bytes(), self._boundary_state
            )
            and self.boundary_evidence_sha256 == self._boundary.result_sha256
            and self.causality_plan_sha256 == self._boundary.causality_plan_sha256
            and self.runtime_object_seal_sha256
            == self._boundary.runtime_object_seal_sha256
            and (
                runtime_inventory is None
                or (
                    type(runtime_inventory) is RuntimeResolverCandidateInventory
                    and runtime_inventory._root_seal is self._boundary._root_seal
                )
            )
            and self.tracee_pid == self._boundary.tracee_pid
            and self.root_entry_runtime_address == biases[0] + root_entry
            and type(self.root_rsp) is int and self.root_rsp > 0
            and type(self.root_ssp) is int and self.root_ssp > 0
            and self.root_trap_code in _SOFTWARE_TRAP_CODES
            and plan.unique_irelative_resolver_count
            <= self.resolver_entry_count <= EXPECTED_IRELATIVE_COUNT
            and self.resolver_return_count == self.resolver_entry_count
            and len(self.irelative) == EXPECTED_IRELATIVE_COUNT
            and len(self.interposition) == EXPECTED_INTERPOSITION_COUNT
            and len(irelative_by_ordinal) + len(interposition_by_ordinal)
            == EXPECTED_SLOT_COUNT
            and {row.hardware_slot for row in self.interposition} == {0, 1}
            and self.result_sha256 == _sha(_DOMAIN + self._unsigned_bytes())
            and self.schema_version == SCHEMA_VERSION
            and self.backend == BACKEND
            and all(getattr(self, name) is True for name in _TRUE_FLAGS)
            and all(getattr(self, name) is False for name in _FALSE_FLAGS)
        )

    def canonical_bytes(self) -> bytes:
        if not self._fast_validate():
            _fail("resolver causality evidence is stale or forged")
        return self._state_bytes()

    def digest(self) -> str:
        return _sha(self.canonical_bytes())

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("MissingRipResolverCausalityTraceEvidence cannot be serialized")


def bind_missing_rip_resolver_causality_trace(
    boundary: MissingRipPreRelocationBoundaryEvidence,
    *,
    root_entry_runtime_address: int,
    root_rsp: int,
    root_ssp: int,
    root_trap_code: int,
    resolver_entry_count: int,
    resolver_return_count: int,
    irelative: tuple[IrelativeResolverCausalityObservation, ...],
    interposition: tuple[IfuncInterpositionWriteObservation, ...],
    runtime_resolver_inventory: RuntimeResolverCandidateInventory | None = None,
) -> MissingRipResolverCausalityTraceEvidence:
    """Bind one complete same-run causality trace without emitting rules."""

    if type(boundary) is not MissingRipPreRelocationBoundaryEvidence:
        raise TypeError("boundary must be exact pre-relocation evidence")
    boundary.canonical_bytes()
    result = MissingRipResolverCausalityTraceEvidence(
        _TOKEN,
        boundary,
        root_entry_runtime_address=root_entry_runtime_address,
        root_rsp=root_rsp,
        root_ssp=root_ssp,
        root_trap_code=root_trap_code,
        resolver_entry_count=resolver_entry_count,
        resolver_return_count=resolver_return_count,
        irelative=irelative,
        interposition=interposition,
        runtime_resolver_inventory=runtime_resolver_inventory,
    )
    result.canonical_bytes()
    return result


__all__ = [
    "BACKEND",
    "IfuncInterpositionWriteObservation",
    "IrelativeResolverCausalityObservation",
    "MissingRipResolverCausalityTraceError",
    "MissingRipResolverCausalityTraceEvidence",
    "SCHEMA_VERSION",
    "bind_missing_rip_resolver_causality_trace",
]
