"""Ordinary eager-PLT slot census from one exact stopped-root lineage.

This binder promotes only G6F's strong ordinary-function candidates whose
exact JUMP_SLOT values agree with the independently reconstructed held-ELF
definition at the G6G decoder-root snapshot.  The binder inventories every
strong candidate and records read-only, writable, or target-mismatched slots as
explicit outcomes.  It deliberately emits no ``IndirectSiteRule``: one stopped
snapshot cannot prove post-root immutability.  Weak, IFUNC, IRELATIVE,
register-derived, and other dynamic families remain outside this capability.

The result is graph-input evidence only.  It does not prove post-root slot
immutability, execution history, confinement, verifier, rollout, or
test-evolution authority.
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
from typing import NoReturn
import weakref

from .forward_edge_control_relocations import HeldRelocationDisposition
from .forward_edge_eager_plt_candidates import (
    EagerPltCandidate,
    EagerPltCandidateInventory,
    PINNED_INVENTORY_SHA256 as G6F_INVENTORY_SHA256,
)
from .forward_edge_live_decoder import ObjectRelativeLocation
from .forward_edge_runtime_object_bijection import RuntimeObjectMap
from .forward_edge_runtime_relocations import RuntimeRelocationWord
from .forward_edge_runtime_resolver_candidates import (
    RuntimeResolverCandidateInventory,
)
from .forward_edge_startup_relocations import ResolvedSymbol


SCHEMA_VERSION = 1
BACKEND = "root-bound-ordinary-eager-plt-slot-census-x86_64-v1"
EXPECTED_SOURCE_CANDIDATE_COUNT = 63
MAX_RULES = 4_096
MAX_CANONICAL_BYTES = 8 * 1024 * 1024
_R_X86_64_JUMP_SLOT = 7
_STT_FUNC = 2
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
        bytes,
        bytes,
    ],
] = {}


class OrdinaryPltSlotCensusError(RuntimeError):
    """Ordinary eager-PLT census provenance or semantics failed closed."""


def _fail(message: str) -> NoReturn:
    raise OrdinaryPltSlotCensusError(message)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _digest(value: object, label: str) -> str:
    if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
        _fail(f"{label} is malformed")
    return value


def _deadline(value: float | None) -> float | None:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError("deadline_monotonic must be finite")
    result = float(value)
    if time.monotonic() >= result:
        _fail("ordinary PLT slot census deadline expired")
    return result


def _check(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        _fail("ordinary PLT slot census deadline expired")


def _canonical_bytes(value: object, deadline: float | None = None) -> bytes:
    encoder = json.JSONEncoder(
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    result = bytearray()
    try:
        for ordinal, chunk in enumerate(encoder.iterencode(value)):
            if ordinal % 256 == 0:
                _check(deadline)
            raw = chunk.encode("ascii")
            if len(raw) > MAX_CANONICAL_BYTES - len(result):
                _fail("ordinary PLT census evidence exceeds hard byte capacity")
            result.extend(raw)
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise OrdinaryPltSlotCensusError(
            "ordinary PLT census evidence is not canonical JSON"
        ) from exc
    _check(deadline)
    return bytes(result)


def _retain_mint(
    owner: object,
    sources: tuple[object, ...],
    state: bytes,
    wire: bytes,
) -> object:
    witness = object()
    key = id(owner)

    def remove(reference: weakref.ReferenceType[object]) -> None:
        with _MINT_LOCK:
            current = _MINTS.get(key)
            if current is not None and current[0] is reference:
                _MINTS.pop(key, None)

    reference = weakref.ref(owner, remove)
    with _MINT_LOCK:
        previous = _MINTS.get(key)
        if previous is not None and previous[0]() is not None:
            _fail("ordinary PLT census mint identity collided")
        _MINTS[key] = (reference, witness, sources, state, wire)
    return witness


def _mint_is_current(
    owner: object,
    witness: object,
    sources: tuple[object, ...],
    state: bytes,
    wire: bytes,
) -> bool:
    with _MINT_LOCK:
        current = _MINTS.get(id(owner))
    return bool(
        current is not None
        and current[0]() is owner
        and current[1] is witness
        and len(current[2]) == len(sources)
        and all(
            left is right
            for left, right in zip(current[2], sources, strict=True)
        )
        and type(current[3]) is bytes
        and type(state) is bytes
        and hmac.compare_digest(current[3], state)
        and type(current[4]) is bytes
        and type(wire) is bytes
        and hmac.compare_digest(current[4], wire)
    )


def _symbol_payload(symbol: ResolvedSymbol) -> list[object]:
    if (
        type(symbol) is not ResolvedSymbol
        or type(symbol.requester_object_index) is not int
        or symbol.requester_object_index < 0
        or type(symbol.reference_symbol_index) is not int
        or symbol.reference_symbol_index <= 0
        or type(symbol.name) is not str
        or not symbol.name
        or (
            symbol.version_name is not None
            and (type(symbol.version_name) is not str or not symbol.version_name)
        )
        or (
            symbol.version_hash is not None
            and (type(symbol.version_hash) is not int or symbol.version_hash < 0)
        )
        or type(symbol.version_hidden) is not bool
        or type(symbol.definition_object_index) is not int
        or symbol.definition_object_index < 0
        or type(symbol.definition_symbol_index) is not int
        or symbol.definition_symbol_index <= 0
        or type(symbol.definition_virtual_address) is not int
        or not 0 < symbol.definition_virtual_address <= _UINT64_MAX
    ):
        _fail("ordinary PLT resolved symbol is malformed")
    _digest(symbol.definition_record_sha256, "ordinary PLT definition record")
    return symbol.canonical_payload()


def _runtime_word_payload(word: RuntimeRelocationWord) -> list[object]:
    if (
        type(word) is not RuntimeRelocationWord
        or type(word.object_index) is not int
        or word.object_index < 0
        or type(word.destination) is not int
        or not 0 <= word.destination <= _UINT64_MAX
        or type(word.runtime_address) is not int
        or not 0 < word.runtime_address <= _UINT64_MAX
        or type(word.width) is not int
        or word.width != 8
        or type(word.control_class) is not str
        or word.control_class != "jump_slot"
        or type(word.symbol_kind) is not int
        or word.symbol_kind != _STT_FUNC
        or type(word.runtime_value) is not int
        or not 0 < word.runtime_value <= _UINT64_MAX
        or type(word.control_target_required) is not bool
        or word.control_target_required is not True
        or type(word.target_object_index) is not int
        or word.target_object_index < 0
        or type(word.target_virtual_address) is not int
        or not 0 < word.target_virtual_address <= _UINT64_MAX
        or type(word.target_file_offset) is not int
        or word.target_file_offset < 0
        or type(word.target_window_size) is not int
        or word.target_window_size <= 0
    ):
        _fail("ordinary PLT runtime word is malformed")
    _digest(word.relocation_sha256, "ordinary PLT runtime relocation")
    _digest(word.value_sha256, "ordinary PLT runtime value")
    _digest(word.target_window_sha256, "ordinary PLT target window")
    return word.canonical_payload()


@dataclass(frozen=True, order=True, slots=True)
class OrdinaryPltSlotEvidence:
    """One held resolution, stopped slot value, and map-permission join."""

    site: ObjectRelativeLocation
    terminator: str
    slot_virtual_address: int
    relocation_sha256: str
    symbol: ResolvedSymbol
    target: ObjectRelativeLocation
    observed_target: ObjectRelativeLocation
    runtime_address: int
    runtime_value: int
    runtime_value_sha256: str
    target_window_sha256: str
    slot_map_start: int
    slot_map_end: int
    slot_map_permissions: str
    outcome: str

    def __post_init__(self) -> None:
        if (
            type(self.site) is not ObjectRelativeLocation
            or type(self.terminator) is not str
            or self.terminator not in {"call_indirect", "jump_indirect"}
            or type(self.slot_virtual_address) is not int
            or not 0 <= self.slot_virtual_address <= _UINT64_MAX
            or type(self.target) is not ObjectRelativeLocation
            or type(self.observed_target) is not ObjectRelativeLocation
            or type(self.runtime_address) is not int
            or not 0 < self.runtime_address <= _UINT64_MAX - 7
            or type(self.runtime_value) is not int
            or not 0 < self.runtime_value <= _UINT64_MAX
            or type(self.slot_map_start) is not int
            or type(self.slot_map_end) is not int
            or not 0 < self.slot_map_start <= self.runtime_address
            or self.runtime_address + 8 > self.slot_map_end
            or type(self.slot_map_permissions) is not str
            or self.slot_map_permissions not in {"r--p", "rw-p"}
            or type(self.outcome) is not str
            or self.outcome not in {
                "bound_read_only",
                "writable_slot",
                "runtime_target_mismatch",
            }
            or (self.outcome == "bound_read_only")
            is not (
                self.slot_map_permissions == "r--p"
                and self.target == self.observed_target
            )
            or (self.outcome == "writable_slot")
            is not (
                self.slot_map_permissions == "rw-p"
                and self.target == self.observed_target
            )
            or (self.outcome == "runtime_target_mismatch")
            is not (self.target != self.observed_target)
        ):
            raise ValueError("ordinary PLT slot evidence is malformed")
        _digest(self.relocation_sha256, "ordinary PLT evidence relocation")
        _digest(self.runtime_value_sha256, "ordinary PLT evidence runtime value")
        _digest(self.target_window_sha256, "ordinary PLT evidence target window")
        _symbol_payload(self.symbol)
        if (
            self.site.object_index != self.symbol.requester_object_index
            or self.target.object_index != self.symbol.definition_object_index
            or self.target.virtual_address
            != self.symbol.definition_virtual_address
        ):
            raise ValueError("ordinary PLT evidence symbol join differs")

    def canonical_payload(self) -> list[object]:
        self.__post_init__()
        return [
            self.site.canonical_payload(),
            self.terminator,
            self.slot_virtual_address,
            self.relocation_sha256,
            _symbol_payload(self.symbol),
            self.target.canonical_payload(),
            self.observed_target.canonical_payload(),
            self.runtime_address,
            self.runtime_value,
            self.runtime_value_sha256,
            self.target_window_sha256,
            self.slot_map_start,
            self.slot_map_end,
            self.slot_map_permissions,
            self.outcome,
        ]


def _collect(
    source: RuntimeResolverCandidateInventory,
    source_sha256: str,
    deadline: float | None,
) -> tuple[
    tuple[OrdinaryPltSlotEvidence, ...],
    str,
]:
    """Reconstruct exact ordinary targets and census their stopped slots."""

    _digest(source_sha256, "ordinary PLT source inventory")
    g6f = source._source
    runtime = source._runtime
    root_seal = source._root_seal
    if (
        type(g6f) is not EagerPltCandidateInventory
        or type(g6f.candidates) is not tuple
        or len(g6f.candidates) != EXPECTED_SOURCE_CANDIDATE_COUNT
        or len(g6f.candidates) > MAX_RULES
        or any(type(item) is not EagerPltCandidate for item in g6f.candidates)
        or g6f.candidates != tuple(sorted(g6f.candidates))
        or len({item.site for item in g6f.candidates}) != len(g6f.candidates)
        or g6f.digest(deadline) != G6F_INVENTORY_SHA256
        or runtime._inputs.runtime_seal is not root_seal
        or runtime.root_observations_equal is not True
        or runtime.runtime_state_bound is not True
        or runtime.runtime_control_targets_bound is not True
        or root_seal.snapshot_only is not True
    ):
        _fail("ordinary PLT retained G6F/root lineage differs")
    held_rows = g6f._source._relocations.relocations
    runtime_rows = runtime.relocations
    if type(held_rows) is not tuple or type(runtime_rows) is not tuple:
        _fail("ordinary PLT relocation containers are inexact")
    held_by_key = {
        (row.object_index, row.destination, row.relocation_sha256): row
        for row in held_rows
    }
    runtime_by_key = {
        (row.object_index, row.destination, row.relocation_sha256): row
        for row in runtime_rows
    }
    if (
        len(held_by_key) != len(held_rows)
        or len(runtime_by_key) != len(runtime_rows)
    ):
        _fail("ordinary PLT relocation keys are duplicated")
    biases = dict(runtime.load_biases)
    if len(biases) != len(runtime.load_biases):
        _fail("ordinary PLT runtime load biases are duplicated")
    maps = root_seal.maps
    if (
        type(maps) is not tuple
        or any(type(item) is not RuntimeObjectMap for item in maps)
        or maps != tuple(sorted(maps))
    ):
        _fail("ordinary PLT runtime maps are not exact canonical inputs")

    evidence: list[OrdinaryPltSlotEvidence] = []
    for ordinal, candidate in enumerate(g6f.candidates):
        if ordinal % 32 == 0:
            _check(deadline)
        try:
            candidate.__post_init__()
        except ValueError as exc:
            raise OrdinaryPltSlotCensusError(
                "ordinary PLT candidate is stale"
            ) from exc
        _symbol_payload(candidate.symbol)
        key = (
            candidate.site.object_index,
            candidate.slot_virtual_address,
            candidate.relocation_sha256,
        )
        held = held_by_key.get(key)
        observed = runtime_by_key.get(key)
        if type(held) is not HeldRelocationDisposition or observed is None:
            _fail("ordinary PLT site lacks one exact held/runtime relocation")
        held_checks = (
            (held.kind == _R_X86_64_JUMP_SLOT, "kind"),
            (held.width == 8, "width"),
            (held.encoding == "rela", "encoding"),
            (held.source_table == "jmprel", "source_table"),
            (held.addend == 0, "addend"),
            (
                held.symbol_index == candidate.symbol.reference_symbol_index,
                "symbol_index",
            ),
            (held.symbol_name == candidate.symbol.name, "symbol_name"),
            (held.symbol_kind == _STT_FUNC, "symbol_kind"),
            (held.symbol_bind == 1, "symbol_bind"),
            (held.object_bind_now is False, "object_bind_now"),
            (held.control_class == "jump_slot", "control_class"),
        )
        failed_held_checks = tuple(
            label for passed, label in held_checks if not passed
        )
        if failed_held_checks:
            _fail(
                "ordinary PLT held relocation semantics differ: "
                + ",".join(failed_held_checks)
            )
        _runtime_word_payload(observed)
        source_bias = biases.get(observed.object_index)
        target_bias = biases.get(observed.target_object_index)
        if (
            type(source_bias) is not int
            or type(target_bias) is not int
            or observed.object_index != held.object_index
            or observed.destination != held.destination
            or observed.relocation_sha256 != held.relocation_sha256
            or source_bias > _UINT64_MAX - held.destination
            or observed.runtime_address != source_bias + held.destination
            or target_bias > _UINT64_MAX - observed.target_virtual_address
            or observed.runtime_value
            != target_bias + observed.target_virtual_address
        ):
            _fail("ordinary PLT stopped value has invalid runtime geometry")
        observed_target = ObjectRelativeLocation(
            observed.target_object_index,
            observed.target_virtual_address,
        )
        object_indexes = g6f._source._index.object_indexes
        held_bytes = runtime._inputs.held_bytes
        if (
            type(object_indexes) is not tuple
            or type(held_bytes) is not tuple
            or not 0 <= observed_target.object_index < len(object_indexes)
            or len(held_bytes) != len(object_indexes)
            or any(type(raw) is not bytes for raw in held_bytes)
        ):
            _fail("ordinary PLT target object inputs are malformed")
        decoded = object_indexes[
            observed_target.object_index
        ].row_at(observed_target.virtual_address)
        if (
            decoded is None
            or decoded.virtual_address != observed_target.virtual_address
            or decoded.file_offset != observed.target_file_offset
        ):
            _fail("ordinary PLT target is not one exact G6C instruction start")
        start = observed.target_file_offset
        size = observed.target_window_size
        assert type(start) is int and type(size) is int
        raw = held_bytes[observed_target.object_index][
            start:start + size
        ]
        if len(raw) != size or _sha(raw) != observed.target_window_sha256:
            _fail("ordinary PLT target bytes differ from root evidence")
        slot_maps = tuple(
            item
            for item in maps
            if item.start <= observed.runtime_address
            and observed.runtime_address + 8 <= item.end
        )
        if len(slot_maps) != 1:
            _fail("ordinary PLT slot lacks one exact runtime mapping")
        slot_map = slot_maps[0]
        try:
            slot_map.__post_init__()
        except ValueError as exc:
            raise OrdinaryPltSlotCensusError(
                "ordinary PLT slot map is stale"
            ) from exc
        if slot_map.permissions not in {"r--p", "rw-p"}:
            _fail("ordinary PLT slot mapping has unsupported permissions")
        outcome = (
            "runtime_target_mismatch"
            if observed_target != candidate.target
            else "bound_read_only"
            if slot_map.permissions == "r--p"
            else "writable_slot"
        )
        evidence.append(OrdinaryPltSlotEvidence(
            candidate.site,
            candidate.terminator,
            candidate.slot_virtual_address,
            candidate.relocation_sha256,
            candidate.symbol,
            candidate.target,
            observed_target,
            observed.runtime_address,
            observed.runtime_value,
            observed.value_sha256,
            observed.target_window_sha256,
            slot_map.start,
            slot_map.end,
            slot_map.permissions,
            outcome,
        ))
    exact_evidence = tuple(sorted(evidence))
    if (
        len(exact_evidence) != EXPECTED_SOURCE_CANDIDATE_COUNT
        or len({item.site for item in exact_evidence}) != len(exact_evidence)
    ):
        _fail("ordinary PLT evidence census is incomplete or duplicated")
    component_sha256 = _sha(_canonical_bytes({
        "backend": BACKEND,
        "evidence": [item.canonical_payload() for item in exact_evidence],
        "g6f_inventory_sha256": G6F_INVENTORY_SHA256,
        "source_inventory_sha256": source_sha256,
    }, deadline))
    return exact_evidence, component_sha256


_TRUE_FLAGS = (
    "exact_g6h_lineage_retained",
    "ordinary_site_scan_complete",
    "held_strong_ordinary_resolution_retained",
    "root_slot_values_censused",
    "slot_mapping_permissions_censused",
)
_FALSE_FLAGS = (
    "weak_definitions_bound",
    "ifunc_results_bound",
    "irelative_results_bound",
    "post_root_slot_immutability_bound",
    "runtime_history_bound",
    "independent_indirect_rules_complete",
    "complete_decoder_graph",
    "confinement_bound",
    "verifier_authority",
    "rollout_authority",
    "test_evolution_authority",
)


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class OrdinaryPltSlotCensus:
    source_inventory_sha256: str
    g6f_inventory_sha256: str
    runtime_relocation_state_sha256: str
    runtime_object_seal_sha256: str
    runtime_environment_seal_sha256: str
    boundary_index_sha256: str
    component_sha256: str
    evidence: tuple[OrdinaryPltSlotEvidence, ...]
    source_candidate_count: int
    read_only_matching_slot_count: int
    writable_slot_count: int
    runtime_target_mismatch_count: int
    schema_version: int
    backend: str
    exact_g6h_lineage_retained: bool
    ordinary_site_scan_complete: bool
    held_strong_ordinary_resolution_retained: bool
    root_slot_values_censused: bool
    slot_mapping_permissions_censused: bool
    weak_definitions_bound: bool
    ifunc_results_bound: bool
    irelative_results_bound: bool
    post_root_slot_immutability_bound: bool
    runtime_history_bound: bool
    independent_indirect_rules_complete: bool
    complete_decoder_graph: bool
    confinement_bound: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _source: RuntimeResolverCandidateInventory = field(repr=False, compare=False)
    _state: bytes = field(repr=False, compare=False)
    _wire: bytes = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        source: RuntimeResolverCandidateInventory,
        source_sha256: str,
        evidence: tuple[OrdinaryPltSlotEvidence, ...],
        component_sha256: str,
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("OrdinaryPltSlotCensus is builder-minted")
        values: dict[str, object] = {
            "source_inventory_sha256": source_sha256,
            "g6f_inventory_sha256": G6F_INVENTORY_SHA256,
            "runtime_relocation_state_sha256": source.runtime_relocation_state_sha256,
            "runtime_object_seal_sha256": source.runtime_object_seal_sha256,
            "runtime_environment_seal_sha256": source.runtime_environment_seal_sha256,
            "boundary_index_sha256": source.boundary_index_sha256,
            "component_sha256": component_sha256,
            "evidence": evidence,
            "source_candidate_count": len(evidence),
            "read_only_matching_slot_count": sum(
                item.outcome == "bound_read_only" for item in evidence
            ),
            "writable_slot_count": sum(
                item.outcome == "writable_slot" for item in evidence
            ),
            "runtime_target_mismatch_count": sum(
                item.outcome == "runtime_target_mismatch" for item in evidence
            ),
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "exact_g6h_lineage_retained": True,
            "ordinary_site_scan_complete": True,
            "held_strong_ordinary_resolution_retained": True,
            "root_slot_values_censused": True,
            "slot_mapping_permissions_censused": True,
            "weak_definitions_bound": False,
            "ifunc_results_bound": False,
            "irelative_results_bound": False,
            "post_root_slot_immutability_bound": False,
            "runtime_history_bound": False,
            "independent_indirect_rules_complete": False,
            "complete_decoder_graph": False,
            "confinement_bound": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "non_authoritative": True,
            "_source": source,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        state = self._state_bytes()
        wire = self._wire_bytes(None)
        object.__setattr__(self, "_state", state)
        object.__setattr__(self, "_wire", wire)
        sources = (source, evidence, state, wire)
        object.__setattr__(
            self,
            "_witness",
            _retain_mint(self, sources, state, wire),
        )

    def _state_bytes(self, deadline: float | None = None) -> bytes:
        for name in (
            "source_inventory_sha256",
            "g6f_inventory_sha256",
            "runtime_relocation_state_sha256",
            "runtime_object_seal_sha256",
            "runtime_environment_seal_sha256",
            "boundary_index_sha256",
            "component_sha256",
        ):
            _digest(getattr(self, name), f"ordinary PLT {name}")
        if (
            type(self.evidence) is not tuple
            or any(
                type(item) is not OrdinaryPltSlotEvidence
                for item in self.evidence
            )
            or type(self.read_only_matching_slot_count) is not int
            or type(self.source_candidate_count) is not int
            or type(self.writable_slot_count) is not int
            or type(self.runtime_target_mismatch_count) is not int
            or type(self.schema_version) is not int
            or type(self.backend) is not str
            or type(self.non_authoritative) is not bool
            or any(
                type(getattr(self, name)) is not bool
                for name in (*_TRUE_FLAGS, *_FALSE_FLAGS)
            )
        ):
            _fail("ordinary PLT slot census retained state has inexact types")
        return _canonical_bytes({
            "backend": self.backend,
            "bools": [
                [name, getattr(self, name)]
                for name in (
                    *_TRUE_FLAGS,
                    *_FALSE_FLAGS,
                    "non_authoritative",
                )
            ],
            "digests": [
                [name, getattr(self, name)]
                for name in (
                    "source_inventory_sha256",
                    "g6f_inventory_sha256",
                    "runtime_relocation_state_sha256",
                    "runtime_object_seal_sha256",
                    "runtime_environment_seal_sha256",
                    "boundary_index_sha256",
                    "component_sha256",
                )
            ],
            "evidence": [item.canonical_payload() for item in self.evidence],
            "read_only_matching_slot_count": (
                self.read_only_matching_slot_count
            ),
            "source_candidate_count": self.source_candidate_count,
            "writable_slot_count": self.writable_slot_count,
            "runtime_target_mismatch_count": self.runtime_target_mismatch_count,
            "schema_version": self.schema_version,
        }, deadline)

    def _wire_bytes(self, deadline: float | None) -> bytes:
        return self._state_bytes(deadline)

    def canonical_bytes(self, deadline_monotonic: float | None = None) -> bytes:
        deadline = _deadline(deadline_monotonic)
        _check(deadline)
        source_raw = self._source.canonical_bytes(deadline)
        source_sha256 = _sha(source_raw)
        expected_evidence, expected_component = _collect(
            self._source,
            source_sha256,
            deadline,
        )
        state = self._state_bytes(deadline)
        wire = self._wire_bytes(deadline)
        sources = (
            self._source,
            self.evidence,
            self._state,
            self._wire,
        )
        if (
            type(self) is not OrdinaryPltSlotCensus
            or not _mint_is_current(self, self._witness, sources, state, wire)
            or not hmac.compare_digest(state, self._state)
            or not hmac.compare_digest(wire, self._wire)
            or expected_evidence != self.evidence
            or expected_component != self.component_sha256
            or self.source_inventory_sha256 != source_sha256
            or self.g6f_inventory_sha256 != G6F_INVENTORY_SHA256
            or self.runtime_relocation_state_sha256
            != self._source.runtime_relocation_state_sha256
            or self.runtime_object_seal_sha256
            != self._source.runtime_object_seal_sha256
            or self.runtime_environment_seal_sha256
            != self._source.runtime_environment_seal_sha256
            or self.boundary_index_sha256 != self._source.boundary_index_sha256
            or self.read_only_matching_slot_count
            != sum(
                item.outcome == "bound_read_only" for item in self.evidence
            )
            or self.source_candidate_count != EXPECTED_SOURCE_CANDIDATE_COUNT
            or self.source_candidate_count != len(self.evidence)
            or self.writable_slot_count != sum(
                item.outcome == "writable_slot" for item in self.evidence
            )
            or self.runtime_target_mismatch_count != sum(
                item.outcome == "runtime_target_mismatch"
                for item in self.evidence
            )
            or self.read_only_matching_slot_count
            + self.writable_slot_count
            + self.runtime_target_mismatch_count
            != self.source_candidate_count
            or self.schema_version != SCHEMA_VERSION
            or self.backend != BACKEND
            or any(getattr(self, name) is not True for name in _TRUE_FLAGS)
            or any(getattr(self, name) is not False for name in _FALSE_FLAGS)
            or self.non_authoritative is not True
        ):
            _fail("ordinary PLT slot census is stale or forged")
        return wire

    def digest(self, deadline_monotonic: float | None = None) -> str:
        return _sha(self.canonical_bytes(deadline_monotonic))

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("OrdinaryPltSlotCensus cannot be serialized")


def census_ordinary_plt_slots(
    source: RuntimeResolverCandidateInventory,
    *,
    deadline_monotonic: float | None = None,
) -> OrdinaryPltSlotCensus:
    """Census 63 ordinary eager-PLT sites without minting graph rules."""

    deadline = _deadline(deadline_monotonic)
    if type(source) is not RuntimeResolverCandidateInventory:
        raise TypeError("source must be one exact G6H inventory")
    source_raw = source.canonical_bytes(deadline)
    source_sha256 = _sha(source_raw)
    _check(deadline)
    evidence, component_sha256 = _collect(
        source,
        source_sha256,
        deadline,
    )
    _check(deadline)
    result = OrdinaryPltSlotCensus(
        _TOKEN,
        source,
        source_sha256,
        evidence,
        component_sha256,
    )
    _check(deadline)
    if source.canonical_bytes(deadline) != source_raw:
        _fail("ordinary PLT source changed during binding")
    _check(deadline)
    return result
