"""Authenticated pre-relocation boundary plan for resolver causality.

G6I10G describes the events that a later live trace must observe, but its
terminal source is necessarily post-root.  This module converts only the
object-relative selectors into a second-run plan and pins the exact loader
entry at which that run must stop before applying relocations.  It deliberately
does not claim that the boundary was reached or that any resolver caused a
slot value.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
from typing import NoReturn

from .forward_edge_missing_rip_resolver_causality_plan import (
    EXPECTED_INTERPOSITION_COUNT,
    EXPECTED_IRELATIVE_COUNT,
    EXPECTED_SLOT_COUNT,
    MissingRipResolverCausalityTracePlan,
)
from .forward_edge_runtime_object_bijection import RuntimeObjectSeal


SCHEMA_VERSION = 1
BACKEND = "missing-rip-pre-relocation-boundary-plan-x86_64-v1"
LOADER_OBJECT_INDEX = 1
LOADER_PATH = "/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2"
LOADER_SHA256 = "1cd555ac46b7887edeaf3c42aac5408c8135e52f6b37870da2cf82d5fe14e829"
LOADER_RELOCATE_OBJECT_VIRTUAL_ADDRESS = 0xF240
LOADER_RELOCATE_OBJECT_ENTRY_BYTES = bytes.fromhex(
    "f30f1efa554889e54157415641554154"
)
LOADER_RELOCATE_OBJECT_ENTRY_SHA256 = (
    "9a10b9a3eef196134ced0830d6f61c1b6a4fb642dfdc855f3bfeee8727d8683b"
)
EXPECTED_OBJECT_COUNT = 5
EXPECTED_SOFTWARE_PATCH_COUNT = 32
_DOMAIN = b"c-models-missing-rip-pre-relocation-boundary-plan-v1\0"
_TOKEN = object()

_TRUE_FLAGS = (
    "two_run_lineage_required",
    "object_relative_selectors_only",
    "loader_entry_bytes_bound",
    "pre_relocation_stop_required",
    "all_object_load_biases_required",
    "all_selected_slot_prevalues_required",
    "all_software_patch_bytes_required",
    "software_patch_word_overlap_rejection_required",
    "single_task_topology_required",
    "non_authoritative",
)
_FALSE_FLAGS = (
    "boundary_live_observed",
    "resolver_causality_bound",
    "independent_rules_emitted",
    "target_inference_performed",
    "complete_decoder_graph",
    "confinement_complete",
    "verifier_authority",
    "rollout_authority",
    "test_evolution_authority",
)


class MissingRipPreRelocationBoundaryError(RuntimeError):
    """The pre-relocation boundary plan failed closed."""


def _fail(message: str) -> NoReturn:
    raise MissingRipPreRelocationBoundaryError(message)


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
        raise MissingRipPreRelocationBoundaryError(
            "pre-relocation boundary plan is not canonical JSON"
        ) from exc


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True, order=True, slots=True)
class PreRelocationSlotSelector:
    site_object_index: int
    site_virtual_address: int
    slot_virtual_address: int
    resolver_object_index: int
    resolver_virtual_address: int
    target_object_index: int
    target_virtual_address: int
    method: str
    symbol_name: str | None
    symbol_version: str | None

    def canonical_payload(self) -> list[object]:
        integers = (
            self.site_object_index,
            self.site_virtual_address,
            self.slot_virtual_address,
            self.resolver_object_index,
            self.resolver_virtual_address,
            self.target_object_index,
            self.target_virtual_address,
        )
        if (
            any(type(value) is not int or value < 0 for value in integers)
            or self.slot_virtual_address & 7
            or self.method not in {
                "observe_irelative_resolver_return_and_slot_write",
                "bind_ifunc_interposition_selection_and_slot_write",
            }
            or (self.method.startswith("observe_irelative"))
            != (self.symbol_name is None and self.symbol_version is None)
            or (
                self.method.startswith("bind_ifunc")
                and (
                    type(self.symbol_name) is not str
                    or not self.symbol_name
                    or type(self.symbol_version) is not str
                    or not self.symbol_version
                )
            )
        ):
            _fail("pre-relocation slot selector is malformed")
        return [*integers, self.method, self.symbol_name, self.symbol_version]


@dataclass(frozen=True, order=True, slots=True)
class ObjectLoadBiasAnchor:
    object_index: int
    file_offset: int
    virtual_address: int
    span_size: int
    permissions: str

    def canonical_payload(self) -> list[object]:
        if (
            type(self.object_index) is not int
            or not 0 <= self.object_index < EXPECTED_OBJECT_COUNT
            or type(self.file_offset) is not int
            or self.file_offset < 0
            or type(self.virtual_address) is not int
            or self.virtual_address < 0
            or type(self.span_size) is not int
            or self.span_size <= 0
            or self.permissions != "r-xp"
            or self.file_offset & 0xFFF
            or self.virtual_address & 0xFFF
        ):
            _fail("pre-relocation load-bias anchor is malformed")
        return [
            self.object_index,
            self.file_offset,
            self.virtual_address,
            self.span_size,
            self.permissions,
        ]


def _derive_selectors(
    source: MissingRipResolverCausalityTracePlan,
) -> tuple[PreRelocationSlotSelector, ...]:
    if (
        type(source) is not MissingRipResolverCausalityTracePlan
        or not source._fast_validate()
        or source.slot_count != EXPECTED_SLOT_COUNT
        or source.resolver_causality_bound is not False
    ):
        _fail("pre-relocation source crossed causality-plan lineage")
    selectors = tuple(sorted(
        PreRelocationSlotSelector(
            row.word.selector.site.object_index,
            row.word.selector.site.virtual_address,
            row.word.selector.slot_virtual_address,
            row.word.selector.resolver.object_index,
            row.word.selector.resolver.virtual_address,
            row.word.selector.target.object_index,
            row.word.selector.target.virtual_address,
            row.method,
            row.symbol_name,
            row.symbol_version,
        )
        for row in source.rows
    ))
    irelative = tuple(
        row for row in selectors if row.method.startswith("observe_irelative")
    )
    software_locations = {
        (0, source._source._plan._inventory._plan.ordered_startup_policy.root_entry_rip),
        *((row.resolver_object_index, row.resolver_virtual_address) for row in irelative),
    }
    if (
        len(selectors) != EXPECTED_SLOT_COUNT
        or len(set(selectors)) != EXPECTED_SLOT_COUNT
        or len(irelative) != EXPECTED_IRELATIVE_COUNT
        or len(selectors) - len(irelative) != EXPECTED_INTERPOSITION_COUNT
        or len(software_locations) != EXPECTED_SOFTWARE_PATCH_COUNT
    ):
        _fail("pre-relocation selector census differs")
    return selectors


def _held_objects(
    source: MissingRipResolverCausalityTracePlan,
) -> tuple[tuple[int, str, str, int], ...]:
    root_seal = source._source._plan._inventory._root_seal
    objects = tuple(
        (row.object_index, row.canonical_path, row.sha256, row.size)
        for row in root_seal.held_objects
    )
    if (
        len(objects) != EXPECTED_OBJECT_COUNT
        or tuple(row[0] for row in objects) != tuple(range(EXPECTED_OBJECT_COUNT))
        or objects[LOADER_OBJECT_INDEX][1] != LOADER_PATH
        or objects[LOADER_OBJECT_INDEX][2] != LOADER_SHA256
    ):
        _fail("pre-relocation held-object profile differs")
    return objects


def _load_bias_anchors(
    source: MissingRipResolverCausalityTracePlan,
) -> tuple[ObjectLoadBiasAnchor, ...]:
    root_seal = source._source._plan._inventory._root_seal
    held = {row.object_index: row for row in root_seal.held_objects}
    biases = dict(root_seal.load_biases)
    anchors: list[ObjectLoadBiasAnchor] = []
    for object_index in range(EXPECTED_OBJECT_COUNT):
        item = held.get(object_index)
        bias = biases.get(object_index)
        if item is None or type(bias) is not int or bias < 0:
            _fail("pre-relocation load-bias source is incomplete")
        matches = tuple(
            row
            for row in root_seal.maps
            if row.permissions == "r-xp"
            and row.device == item.device
            and row.inode == item.inode
        )
        if (
            len(matches) != 1
            or matches[0].start < bias
            or matches[0].end <= matches[0].start
        ):
            _fail("pre-relocation executable-map anchor differs")
        row = matches[0]
        anchors.append(ObjectLoadBiasAnchor(
            object_index,
            row.file_offset,
            row.start - bias,
            row.end - row.start,
            row.permissions,
        ))
    result = tuple(anchors)
    if tuple(row.object_index for row in result) != tuple(range(EXPECTED_OBJECT_COUNT)):
        _fail("pre-relocation load-bias anchor order differs")
    return result


@dataclass(frozen=True, slots=True, init=False)
class MissingRipPreRelocationBoundaryPlan:
    causality_plan_sha256: str
    held_objects: tuple[tuple[int, str, str, int], ...]
    load_bias_anchors: tuple[ObjectLoadBiasAnchor, ...]
    selectors: tuple[PreRelocationSlotSelector, ...]
    loader_object_index: int
    loader_path: str
    loader_sha256: str
    loader_relocate_object_virtual_address: int
    loader_relocate_object_entry_bytes_hex: str
    loader_relocate_object_entry_sha256: str
    object_count: int
    slot_count: int
    software_patch_count: int
    plan_sha256: str
    schema_version: int
    backend: str
    two_run_lineage_required: bool
    object_relative_selectors_only: bool
    loader_entry_bytes_bound: bool
    pre_relocation_stop_required: bool
    all_object_load_biases_required: bool
    all_selected_slot_prevalues_required: bool
    all_software_patch_bytes_required: bool
    software_patch_word_overlap_rejection_required: bool
    single_task_topology_required: bool
    boundary_live_observed: bool
    resolver_causality_bound: bool
    independent_rules_emitted: bool
    target_inference_performed: bool
    complete_decoder_graph: bool
    confinement_complete: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _source: MissingRipResolverCausalityTracePlan = field(
        repr=False, compare=False
    )
    _source_state: bytes = field(repr=False, compare=False)

    def __init__(self, token: object, source: MissingRipResolverCausalityTracePlan) -> None:
        if token is not _TOKEN:
            raise TypeError("pre-relocation boundary plan is factory-minted")
        values: dict[str, object] = {
            "causality_plan_sha256": source.plan_sha256,
            "held_objects": _held_objects(source),
            "load_bias_anchors": _load_bias_anchors(source),
            "selectors": _derive_selectors(source),
            "loader_object_index": LOADER_OBJECT_INDEX,
            "loader_path": LOADER_PATH,
            "loader_sha256": LOADER_SHA256,
            "loader_relocate_object_virtual_address": (
                LOADER_RELOCATE_OBJECT_VIRTUAL_ADDRESS
            ),
            "loader_relocate_object_entry_bytes_hex": (
                LOADER_RELOCATE_OBJECT_ENTRY_BYTES.hex()
            ),
            "loader_relocate_object_entry_sha256": (
                LOADER_RELOCATE_OBJECT_ENTRY_SHA256
            ),
            "object_count": EXPECTED_OBJECT_COUNT,
            "slot_count": EXPECTED_SLOT_COUNT,
            "software_patch_count": EXPECTED_SOFTWARE_PATCH_COUNT,
            "plan_sha256": "",
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            **{name: True for name in _TRUE_FLAGS},
            **{name: False for name in _FALSE_FLAGS},
            "_source": source,
            "_source_state": source._state_bytes(),
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "plan_sha256", _sha(_DOMAIN + self._unsigned_bytes()))

    def _payload(self, *, include_digest: bool) -> dict[str, object]:
        payload: dict[str, object] = {
            "backend": self.backend,
            "causality_plan_sha256": self.causality_plan_sha256,
            "counts": [self.object_count, self.slot_count, self.software_patch_count],
            "flags": {name: getattr(self, name) for name in (*_TRUE_FLAGS, *_FALSE_FLAGS)},
            "held_objects": [list(row) for row in self.held_objects],
            "load_bias_anchors": [
                row.canonical_payload() for row in self.load_bias_anchors
            ],
            "loader": [
                self.loader_object_index,
                self.loader_path,
                self.loader_sha256,
                self.loader_relocate_object_virtual_address,
                self.loader_relocate_object_entry_bytes_hex,
                self.loader_relocate_object_entry_sha256,
            ],
            "schema_version": self.schema_version,
            "selectors": [row.canonical_payload() for row in self.selectors],
        }
        if include_digest:
            payload["plan_sha256"] = self.plan_sha256
        return payload

    def _unsigned_bytes(self) -> bytes:
        return _canonical(self._payload(include_digest=False))

    def _state_bytes(self) -> bytes:
        return _canonical(self._payload(include_digest=True))

    def _fast_validate(self) -> bool:
        try:
            selectors = _derive_selectors(self._source)
            objects = _held_objects(self._source)
            anchors = _load_bias_anchors(self._source)
        except (MissingRipPreRelocationBoundaryError, AttributeError, TypeError):
            return False
        return bool(
            type(self) is MissingRipPreRelocationBoundaryPlan
            and self._source._fast_validate()
            and hmac.compare_digest(self._source._state_bytes(), self._source_state)
            and self.causality_plan_sha256 == self._source.plan_sha256
            and self.held_objects == objects
            and self.load_bias_anchors == anchors
            and self.selectors == selectors
            and self.loader_object_index == LOADER_OBJECT_INDEX
            and self.loader_path == LOADER_PATH
            and self.loader_sha256 == LOADER_SHA256
            and self.loader_relocate_object_virtual_address
            == LOADER_RELOCATE_OBJECT_VIRTUAL_ADDRESS
            and self.loader_relocate_object_entry_bytes_hex
            == LOADER_RELOCATE_OBJECT_ENTRY_BYTES.hex()
            and self.loader_relocate_object_entry_sha256
            == LOADER_RELOCATE_OBJECT_ENTRY_SHA256
            and self.object_count == EXPECTED_OBJECT_COUNT
            and self.slot_count == EXPECTED_SLOT_COUNT
            and self.software_patch_count == EXPECTED_SOFTWARE_PATCH_COUNT
            and self.plan_sha256 == _sha(_DOMAIN + self._unsigned_bytes())
            and self.schema_version == SCHEMA_VERSION
            and self.backend == BACKEND
            and all(getattr(self, name) is True for name in _TRUE_FLAGS)
            and all(getattr(self, name) is False for name in _FALSE_FLAGS)
        )

    def canonical_bytes(self) -> bytes:
        if not self._fast_validate():
            _fail("pre-relocation boundary plan is stale or forged")
        return self._state_bytes()

    def digest(self) -> str:
        return _sha(self.canonical_bytes())

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("MissingRipPreRelocationBoundaryPlan cannot be serialized")


def bind_missing_rip_pre_relocation_boundary_plan(
    source: MissingRipResolverCausalityTracePlan,
) -> MissingRipPreRelocationBoundaryPlan:
    """Bind a second-run, object-relative plan without claiming observation."""

    if type(source) is not MissingRipResolverCausalityTracePlan:
        raise TypeError("source must be exact resolver causality trace plan")
    source.canonical_bytes()
    result = MissingRipPreRelocationBoundaryPlan(_TOKEN, source)
    result.canonical_bytes()
    return result


@dataclass(frozen=True, order=True, slots=True)
class PreRelocationLoadBiasObservation:
    object_index: int
    load_bias: int
    file_offset: int
    virtual_address: int
    span_size: int

    def canonical_payload(self) -> list[int]:
        values = (
            self.object_index,
            self.load_bias,
            self.file_offset,
            self.virtual_address,
            self.span_size,
        )
        if (
            any(type(value) is not int or value < 0 for value in values)
            or not 0 <= self.object_index < EXPECTED_OBJECT_COUNT
            or self.load_bias & 0xFFF
            or self.span_size <= 0
        ):
            _fail("pre-relocation load-bias observation is malformed")
        return list(values)


@dataclass(frozen=True, order=True, slots=True)
class PreRelocationSlotObservation:
    ordinal: int
    site_object_index: int
    site_virtual_address: int
    slot_virtual_address: int
    runtime_address: int
    pre_value: int
    expected_final_value: int
    permissions: str

    def canonical_payload(self) -> list[object]:
        values = (
            self.ordinal,
            self.site_object_index,
            self.site_virtual_address,
            self.slot_virtual_address,
            self.runtime_address,
            self.pre_value,
            self.expected_final_value,
        )
        if (
            any(type(value) is not int or value < 0 for value in values)
            or self.runtime_address & 7
            or self.permissions != "rw-p"
        ):
            _fail("pre-relocation slot observation is malformed")
        return [*values, self.permissions]


@dataclass(frozen=True, order=True, slots=True)
class PreRelocationPatchObservation:
    ordinal: int
    object_index: int
    virtual_address: int
    runtime_address: int
    word_address: int
    original_byte: int
    role: int

    def canonical_payload(self) -> list[int]:
        values = (
            self.ordinal,
            self.object_index,
            self.virtual_address,
            self.runtime_address,
            self.word_address,
            self.original_byte,
            self.role,
        )
        if (
            any(type(value) is not int or value < 0 for value in values)
            or self.word_address != self.runtime_address & ~7
            or self.original_byte > 0xFF
            or self.role not in {0, 1}
        ):
            _fail("pre-relocation patch observation is malformed")
        return list(values)


_EVIDENCE_DOMAIN = b"c-models-missing-rip-pre-relocation-boundary-evidence-v1\0"
_EVIDENCE_TOKEN = object()


@dataclass(frozen=True, slots=True, init=False)
class MissingRipPreRelocationBoundaryEvidence:
    boundary_plan_sha256: str
    causality_plan_sha256: str
    runtime_object_seal_sha256: str
    tracee_pid: int
    loader_runtime_address: int
    boundary_rsp: int
    trap_code: int
    load_biases: tuple[PreRelocationLoadBiasObservation, ...]
    slots: tuple[PreRelocationSlotObservation, ...]
    patches: tuple[PreRelocationPatchObservation, ...]
    result_sha256: str
    schema_version: int
    backend: str
    two_run_lineage_bound: bool
    pre_relocation_boundary_live_observed: bool
    exact_loader_entry_restored: bool
    all_object_load_biases_bound: bool
    all_selected_slot_prevalues_bound: bool
    all_software_patch_bytes_bound: bool
    software_patch_words_nonoverlapping: bool
    single_task_topology_bound: bool
    resolver_causality_bound: bool
    independent_rules_emitted: bool
    complete_decoder_graph: bool
    confinement_complete: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _plan: MissingRipPreRelocationBoundaryPlan = field(
        repr=False, compare=False
    )
    _root_seal: RuntimeObjectSeal = field(repr=False, compare=False)
    _plan_state: bytes = field(repr=False, compare=False)
    _root_state: bytes = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        plan: MissingRipPreRelocationBoundaryPlan,
        root_seal: RuntimeObjectSeal,
        *,
        tracee_pid: int,
        loader_runtime_address: int,
        boundary_rsp: int,
        trap_code: int,
        load_biases: tuple[PreRelocationLoadBiasObservation, ...],
        slots: tuple[PreRelocationSlotObservation, ...],
        patches: tuple[PreRelocationPatchObservation, ...],
    ) -> None:
        if token is not _EVIDENCE_TOKEN:
            raise TypeError("pre-relocation boundary evidence is binder-minted")
        values: dict[str, object] = {
            "boundary_plan_sha256": plan.plan_sha256,
            "causality_plan_sha256": plan.causality_plan_sha256,
            "runtime_object_seal_sha256": root_seal.digest(),
            "tracee_pid": tracee_pid,
            "loader_runtime_address": loader_runtime_address,
            "boundary_rsp": boundary_rsp,
            "trap_code": trap_code,
            "load_biases": load_biases,
            "slots": slots,
            "patches": patches,
            "result_sha256": "",
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND.replace("-plan-", "-evidence-"),
            "two_run_lineage_bound": True,
            "pre_relocation_boundary_live_observed": True,
            "exact_loader_entry_restored": True,
            "all_object_load_biases_bound": True,
            "all_selected_slot_prevalues_bound": True,
            "all_software_patch_bytes_bound": True,
            "software_patch_words_nonoverlapping": True,
            "single_task_topology_bound": True,
            "resolver_causality_bound": False,
            "independent_rules_emitted": False,
            "complete_decoder_graph": False,
            "confinement_complete": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "non_authoritative": True,
            "_plan": plan,
            "_root_seal": root_seal,
            "_plan_state": plan._state_bytes(),
            "_root_state": root_seal.canonical_bytes(),
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "result_sha256", _sha(
            _EVIDENCE_DOMAIN + self._unsigned_bytes()
        ))

    def _payload(self, *, include_digest: bool) -> dict[str, object]:
        payload: dict[str, object] = {
            "backend": self.backend,
            "boundary": [
                self.tracee_pid,
                self.loader_runtime_address,
                self.boundary_rsp,
                self.trap_code,
            ],
            "boundary_plan_sha256": self.boundary_plan_sha256,
            "causality_plan_sha256": self.causality_plan_sha256,
            "flags": {
                name: getattr(self, name)
                for name in (
                    "two_run_lineage_bound",
                    "pre_relocation_boundary_live_observed",
                    "exact_loader_entry_restored",
                    "all_object_load_biases_bound",
                    "all_selected_slot_prevalues_bound",
                    "all_software_patch_bytes_bound",
                    "software_patch_words_nonoverlapping",
                    "single_task_topology_bound",
                    "resolver_causality_bound",
                    "independent_rules_emitted",
                    "complete_decoder_graph",
                    "confinement_complete",
                    "verifier_authority",
                    "rollout_authority",
                    "test_evolution_authority",
                    "non_authoritative",
                )
            },
            "load_biases": [row.canonical_payload() for row in self.load_biases],
            "patches": [row.canonical_payload() for row in self.patches],
            "runtime_object_seal_sha256": self.runtime_object_seal_sha256,
            "schema_version": self.schema_version,
            "slots": [row.canonical_payload() for row in self.slots],
        }
        if include_digest:
            payload["result_sha256"] = self.result_sha256
        return payload

    def _unsigned_bytes(self) -> bytes:
        return _canonical(self._payload(include_digest=False))

    def _state_bytes(self) -> bytes:
        return _canonical(self._payload(include_digest=True))

    def _fast_validate(self) -> bool:
        try:
            biases = {row.object_index: row.load_bias for row in self.load_biases}
            expected_patches = {(0, self._plan._source._source._plan._inventory._plan.ordered_startup_policy.root_entry_rip, 0)}
            expected_patches.update(
                (row.resolver_object_index, row.resolver_virtual_address, 1)
                for row in self._plan.selectors
                if row.method.startswith("observe_irelative")
            )
            root_biases = dict(self._root_seal.load_biases)
        except (AttributeError, TypeError, ValueError):
            return False
        return bool(
            type(self) is MissingRipPreRelocationBoundaryEvidence
            and self._plan._fast_validate()
            and hmac.compare_digest(self._plan._state_bytes(), self._plan_state)
            and hmac.compare_digest(self._root_seal.canonical_bytes(), self._root_state)
            and self.boundary_plan_sha256 == self._plan.plan_sha256
            and self.causality_plan_sha256 == self._plan.causality_plan_sha256
            and self.runtime_object_seal_sha256 == self._root_seal.digest()
            and self.tracee_pid == self._root_seal.snapshot_pid
            and type(self.tracee_pid) is int and self.tracee_pid > 0
            and type(self.boundary_rsp) is int and self.boundary_rsp > 0
            and self.trap_code in {1, 128}
            and len(self.load_biases) == EXPECTED_OBJECT_COUNT
            and tuple(row.object_index for row in self.load_biases)
            == tuple(range(EXPECTED_OBJECT_COUNT))
            and biases == root_biases
            and all(
                row.file_offset == anchor.file_offset
                and row.virtual_address == anchor.virtual_address
                and row.span_size == anchor.span_size
                for row, anchor in zip(
                    self.load_biases, self._plan.load_bias_anchors, strict=True
                )
            )
            and self.loader_runtime_address
            == biases[LOADER_OBJECT_INDEX] + LOADER_RELOCATE_OBJECT_VIRTUAL_ADDRESS
            and len(self.slots) == EXPECTED_SLOT_COUNT
            and all(
                observation.ordinal == ordinal
                and observation.site_object_index == selector.site_object_index
                and observation.site_virtual_address == selector.site_virtual_address
                and observation.slot_virtual_address == selector.slot_virtual_address
                and observation.runtime_address
                == biases[selector.site_object_index] + selector.slot_virtual_address
                and observation.expected_final_value
                == biases[selector.target_object_index] + selector.target_virtual_address
                and observation.permissions == "rw-p"
                for ordinal, (observation, selector) in enumerate(zip(
                    self.slots, self._plan.selectors, strict=True
                ))
            )
            and len(self.patches) == EXPECTED_SOFTWARE_PATCH_COUNT
            and {
                (row.object_index, row.virtual_address, row.role)
                for row in self.patches
            } == expected_patches
            and all(
                row.ordinal == ordinal
                and row.runtime_address
                == biases[row.object_index] + row.virtual_address
                for ordinal, row in enumerate(self.patches)
            )
            and len({row.word_address for row in self.patches})
            == EXPECTED_SOFTWARE_PATCH_COUNT
            and self.result_sha256 == _sha(_EVIDENCE_DOMAIN + self._unsigned_bytes())
            and self.schema_version == SCHEMA_VERSION
            and self.backend == BACKEND.replace("-plan-", "-evidence-")
            and self.two_run_lineage_bound is True
            and self.pre_relocation_boundary_live_observed is True
            and self.exact_loader_entry_restored is True
            and self.all_object_load_biases_bound is True
            and self.all_selected_slot_prevalues_bound is True
            and self.all_software_patch_bytes_bound is True
            and self.software_patch_words_nonoverlapping is True
            and self.single_task_topology_bound is True
            and self.resolver_causality_bound is False
            and self.independent_rules_emitted is False
            and self.complete_decoder_graph is False
            and self.confinement_complete is False
            and self.verifier_authority is False
            and self.rollout_authority is False
            and self.test_evolution_authority is False
            and self.non_authoritative is True
        )

    def canonical_bytes(self) -> bytes:
        if not self._fast_validate():
            _fail("pre-relocation boundary evidence is stale or forged")
        return self._state_bytes()

    def digest(self) -> str:
        return _sha(self.canonical_bytes())


def bind_missing_rip_pre_relocation_boundary_evidence(
    plan: MissingRipPreRelocationBoundaryPlan,
    root_seal: RuntimeObjectSeal,
    *,
    tracee_pid: int,
    loader_runtime_address: int,
    boundary_rsp: int,
    trap_code: int,
    load_biases: tuple[PreRelocationLoadBiasObservation, ...],
    slots: tuple[PreRelocationSlotObservation, ...],
    patches: tuple[PreRelocationPatchObservation, ...],
) -> MissingRipPreRelocationBoundaryEvidence:
    """Bind one second-run boundary transcript to its exact root snapshot."""

    if type(plan) is not MissingRipPreRelocationBoundaryPlan:
        raise TypeError("plan must be exact pre-relocation boundary plan")
    if type(root_seal) is not RuntimeObjectSeal:
        raise TypeError("root_seal must be exact RuntimeObjectSeal")
    result = MissingRipPreRelocationBoundaryEvidence(
        _EVIDENCE_TOKEN,
        plan,
        root_seal,
        tracee_pid=tracee_pid,
        loader_runtime_address=loader_runtime_address,
        boundary_rsp=boundary_rsp,
        trap_code=trap_code,
        load_biases=load_biases,
        slots=slots,
        patches=patches,
    )
    result.canonical_bytes()
    return result


__all__ = [
    "BACKEND",
    "MissingRipPreRelocationBoundaryError",
    "MissingRipPreRelocationBoundaryPlan",
    "MissingRipPreRelocationBoundaryEvidence",
    "ObjectLoadBiasAnchor",
    "PreRelocationSlotSelector",
    "PreRelocationLoadBiasObservation",
    "PreRelocationPatchObservation",
    "PreRelocationSlotObservation",
    "SCHEMA_VERSION",
    "bind_missing_rip_pre_relocation_boundary_plan",
    "bind_missing_rip_pre_relocation_boundary_evidence",
]
