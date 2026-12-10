"""Exact terminal-monitor plan for unresolved nonzero-addend RIP slots.

G6I10M retains the exact G6I10L frontier and its in-process G6H
root-relocation lineage.  It classifies every unresolved RIP-relative site as
one supported nonzero-addend ``R_X86_64_JUMP_SLOT``, an exact but unsupported
relocation, or a slot with no relocation row.  Supported rows retain their
root-observed target and read-only GNU_RELRO map, but this planning carrier
neither observes terminal continuity nor emits an indirect-site rule.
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
from .forward_edge_live_decoder import ObjectRelativeLocation
from .forward_edge_resolver_rip_frontier_provenance import (
    NEWLY_REACHED,
    RETAINED_ABSENT,
    ResolverRipFrontierDisposition,
    ResolverRipFrontierProvenanceInventory,
    ResolverRipSlotGroup,
)
from .forward_edge_runtime_object_bijection import (
    RuntimeHeldObject,
    RuntimeObjectMap,
)
from .forward_edge_runtime_relocations import (
    RuntimeRelocationState,
    RuntimeRelocationWord,
)
from .forward_edge_runtime_resolver_candidates import (
    RuntimeResolverCandidateInventory,
)


SCHEMA_VERSION = 1
BACKEND = "nonzero-addend-rip-slot-terminal-plan-x86_64-v1"
MAX_CANONICAL_BYTES = 2 * 1024 * 1024
EXPECTED_UNRESOLVED_SITE_COUNT = 50
EXPECTED_SELECTED_SITE_COUNT = 8
EXPECTED_UNSELECTED_SITE_COUNT = 42
EXPECTED_UNRESOLVED_UNIQUE_SLOT_COUNT = 42
EXPECTED_SELECTED_UNIQUE_SLOT_COUNT = 8
EXPECTED_UNRESOLVED_SHARED_GROUP_COUNT = 6
EXPECTED_FRONTIER_SLOT_COUNT = 55
EXPECTED_FRONTIER_SHARED_SLOT_COUNT = 8
EXPECTED_FRONTIER_MIXED_SLOT_COUNT = 1

SUPPORTED_NONZERO_ADDEND_JUMP_SLOT = "supported_nonzero_addend_jump_slot"
RELOCATION_PRESENT_UNSUPPORTED = "relocation_present_unsupported"
RELOCATION_ABSENT = "relocation_absent"
_OUTCOMES = (
    RELOCATION_ABSENT,
    RELOCATION_PRESENT_UNSUPPORTED,
    SUPPORTED_NONZERO_ADDEND_JUMP_SLOT,
)
_R_X86_64_JUMP_SLOT = 7
_STT_FUNC = 2
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_TOKEN = object()
_MINT_LOCK = threading.Lock()
_MINTS: dict[
    int,
    tuple[weakref.ReferenceType[object], object, tuple[object, ...], bytes],
] = {}


class NonzeroAddendRipSlotPlanError(RuntimeError):
    """The exact G6I10L/G6H terminal-slot join failed closed."""


def _fail(message: str) -> NoReturn:
    raise NonzeroAddendRipSlotPlanError(message)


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
        _fail("nonzero-addend RIP slot plan deadline expired")
    return result


def _check(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        _fail("nonzero-addend RIP slot plan deadline expired")


def _canonical(value: object, deadline: float | None = None) -> bytes:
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
                _fail("nonzero-addend RIP slot plan exceeds byte capacity")
            result.extend(raw)
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise NonzeroAddendRipSlotPlanError(
            "nonzero-addend RIP slot plan is not canonical JSON"
        ) from exc
    _check(deadline)
    return bytes(result)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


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
            _fail("nonzero-addend RIP slot plan mint identity collided")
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
class NonzeroAddendRipSlotDisposition:
    site: ObjectRelativeLocation
    terminator: str
    slot_virtual_address: int
    provenance_kind: str
    outcome: str
    frontier_group_site_count: int
    frontier_group_provenance_kinds: tuple[str, ...]
    frontier_group_mixed_provenance: bool
    relocation_sha256: str | None
    relocation_kind: int | None
    relocation_addend: int | None
    relocation_control_class: str | None
    relocation_disposition: str | None

    def __post_init__(self) -> None:
        relocation_present = self.outcome != RELOCATION_ABSENT
        relocation_fields = (
            self.relocation_sha256,
            self.relocation_kind,
            self.relocation_addend,
            self.relocation_control_class,
            self.relocation_disposition,
        )
        if (
            type(self.site) is not ObjectRelativeLocation
            or self.terminator not in {"call_indirect", "jump_indirect"}
            or type(self.slot_virtual_address) is not int
            or not 0 <= self.slot_virtual_address < 1 << 64
            or self.provenance_kind not in {RETAINED_ABSENT, NEWLY_REACHED}
            or self.outcome not in _OUTCOMES
            or type(self.frontier_group_site_count) is not int
            or self.frontier_group_site_count < 1
            or type(self.frontier_group_provenance_kinds) is not tuple
            or not self.frontier_group_provenance_kinds
            or self.provenance_kind not in self.frontier_group_provenance_kinds
            or self.frontier_group_mixed_provenance
            is not (len(self.frontier_group_provenance_kinds) > 1)
            or relocation_present
            != all(value is not None for value in relocation_fields)
            or relocation_present
            != (
                type(self.relocation_sha256) is str
                and _SHA256_RE.fullmatch(self.relocation_sha256) is not None
            )
            or (
                relocation_present
                and (
                    type(self.relocation_kind) is not int
                    or self.relocation_kind < 0
                    or type(self.relocation_addend) is not int
                    or type(self.relocation_control_class) is not str
                    or not self.relocation_control_class
                    or type(self.relocation_disposition) is not str
                    or not self.relocation_disposition
                )
            )
        ):
            raise ValueError("nonzero-addend RIP slot disposition is malformed")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "frontier_group_mixed_provenance": (
                self.frontier_group_mixed_provenance
            ),
            "frontier_group_provenance_kinds": list(
                self.frontier_group_provenance_kinds
            ),
            "frontier_group_site_count": self.frontier_group_site_count,
            "outcome": self.outcome,
            "provenance_kind": self.provenance_kind,
            "relocation": (
                None
                if self.relocation_sha256 is None
                else {
                    "addend": self.relocation_addend,
                    "control_class": self.relocation_control_class,
                    "disposition": self.relocation_disposition,
                    "kind": self.relocation_kind,
                    "sha256": self.relocation_sha256,
                }
            ),
            "site": self.site.canonical_payload(),
            "slot_virtual_address": self.slot_virtual_address,
            "terminator": self.terminator,
        }


@dataclass(frozen=True, order=True, slots=True)
class NonzeroAddendRipSlotMonitorWord:
    site: ObjectRelativeLocation
    terminator: str
    slot_virtual_address: int
    slot_runtime_address: int
    relocation_sha256: str
    relocation_record_sha256: str
    relocation_addend: int
    symbol_name: str
    symbol_version_name: str | None
    runtime_value: int
    runtime_value_sha256: str
    target: ObjectRelativeLocation
    target_file_offset: int
    target_window_size: int
    target_window_sha256: str
    root_map_start: int
    root_map_end: int
    root_map_permissions: str
    declared_relro_start: int
    declared_relro_end: int

    def __post_init__(self) -> None:
        if (
            type(self.site) is not ObjectRelativeLocation
            or self.terminator not in {"call_indirect", "jump_indirect"}
            or type(self.slot_virtual_address) is not int
            or type(self.slot_runtime_address) is not int
            or not 0 < self.slot_runtime_address < 1 << 64
            or type(self.relocation_sha256) is not str
            or _SHA256_RE.fullmatch(self.relocation_sha256) is None
            or type(self.relocation_record_sha256) is not str
            or _SHA256_RE.fullmatch(self.relocation_record_sha256) is None
            or type(self.relocation_addend) is not int
            or self.relocation_addend == 0
            or type(self.symbol_name) is not str
            or not self.symbol_name
            or "\n" in self.symbol_name
            or "\r" in self.symbol_name
            or (
                self.symbol_version_name is not None
                and (
                    type(self.symbol_version_name) is not str
                    or not self.symbol_version_name
                    or "\n" in self.symbol_version_name
                    or "\r" in self.symbol_version_name
                )
            )
            or type(self.runtime_value) is not int
            or not 0 < self.runtime_value < 1 << 64
            or type(self.runtime_value_sha256) is not str
            or _SHA256_RE.fullmatch(self.runtime_value_sha256) is None
            or type(self.target) is not ObjectRelativeLocation
            or type(self.target_file_offset) is not int
            or self.target_file_offset < 0
            or type(self.target_window_size) is not int
            or self.target_window_size <= 0
            or type(self.target_window_sha256) is not str
            or _SHA256_RE.fullmatch(self.target_window_sha256) is None
            or type(self.root_map_start) is not int
            or type(self.root_map_end) is not int
            or not self.root_map_start
            <= self.slot_runtime_address
            < self.root_map_end
            or self.root_map_permissions != "r--p"
            or type(self.declared_relro_start) is not int
            or type(self.declared_relro_end) is not int
            or not self.declared_relro_start
            <= self.slot_virtual_address
            < self.slot_virtual_address + 8
            <= self.declared_relro_end
        ):
            raise ValueError("nonzero-addend RIP monitor word is malformed")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "declared_relro_span": [
                self.declared_relro_start,
                self.declared_relro_end,
            ],
            "relocation": {
                "addend": self.relocation_addend,
                "record_sha256": self.relocation_record_sha256,
                "sha256": self.relocation_sha256,
            },
            "root_map": [
                self.root_map_start,
                self.root_map_end,
                self.root_map_permissions,
            ],
            "runtime_value": self.runtime_value,
            "runtime_value_sha256": self.runtime_value_sha256,
            "site": self.site.canonical_payload(),
            "slot_runtime_address": self.slot_runtime_address,
            "slot_virtual_address": self.slot_virtual_address,
            "symbol_name": self.symbol_name,
            "symbol_version_name": self.symbol_version_name,
            "target": self.target.canonical_payload(),
            "target_file_offset": self.target_file_offset,
            "target_window_sha256": self.target_window_sha256,
            "target_window_size": self.target_window_size,
            "terminator": self.terminator,
        }


def _retained_inventory(
    frontier: ResolverRipFrontierProvenanceInventory,
) -> object:
    try:
        resolver = frontier._current_census._source._inventory
        terminal = resolver._binding._source._boundary._plan._source._source
        return terminal._plan._inventory
    except AttributeError:
        _fail("nonzero-addend RIP slot lineage is incomplete")


def _root_map(
    runtime_address: int,
    held: RuntimeHeldObject,
    maps: tuple[RuntimeObjectMap, ...],
) -> RuntimeObjectMap:
    matches = tuple(
        row
        for row in maps
        if row.start <= runtime_address < runtime_address + 8 <= row.end
        and row.path == held.canonical_path
        and row.device == held.device
        and row.inode == held.inode
    )
    if len(matches) != 1 or matches[0].permissions != "r--p":
        _fail("selected nonzero-addend RIP slot is not in one root read-only map")
    return matches[0]


def _derive(
    frontier: ResolverRipFrontierProvenanceInventory,
    inventory: RuntimeResolverCandidateInventory,
    *,
    validate_sources: bool,
    deadline: float | None,
    require_retained_inventory: bool = True,
) -> tuple[
    bytes,
    bytes,
    tuple[NonzeroAddendRipSlotDisposition, ...],
    tuple[NonzeroAddendRipSlotMonitorWord, ...],
]:
    if type(frontier) is not ResolverRipFrontierProvenanceInventory:
        raise TypeError("frontier must be one exact G6I10L inventory")
    if type(inventory) is not RuntimeResolverCandidateInventory:
        raise TypeError("inventory must be one exact retained G6H inventory")
    if require_retained_inventory and _retained_inventory(frontier) is not inventory:
        _fail("G6I10L does not retain this exact G6H inventory")
    frontier_state = (
        frontier.canonical_bytes(deadline)
        if validate_sources
        else frontier._state_bytes(deadline)
    )
    inventory_state = (
        inventory.canonical_bytes(deadline)
        if validate_sources
        else inventory._canonical_bytes_without_source_revalidation(deadline)
    )
    runtime = inventory._runtime
    root = inventory._root_seal
    if (
        type(runtime) is not RuntimeRelocationState
        or runtime._inputs.runtime_seal is not root
        or runtime.runtime_state_bound is not True
        or runtime.runtime_control_targets_bound is not True
        or runtime.root_observations_equal is not True
        or runtime.complete_decoder_graph is not False
        or inventory.root_stopped_control_values_bound is not True
        or inventory.resolver_causality_bound is not False
        or inventory.slot_immutability_bound is not False
        or inventory.non_authoritative is not True
    ):
        _fail("retained G6H root-relocation lineage differs")
    manifest = runtime._inputs.disposition
    held_by_index = {row.object_index: row for row in root.held_objects}
    relocations = {
        (row.object_index, row.destination): row
        for row in manifest.relocations
    }
    observed = {
        (row.object_index, row.destination): row
        for row in runtime.relocations
    }
    summaries = {row.object_index: row for row in manifest.objects}
    biases = dict(runtime.load_biases)
    groups = {
        (row.object_index, row.slot_virtual_address): row
        for row in frontier.slot_groups
    }
    unresolved = tuple(
        row
        for row in frontier.dispositions
        if row.provenance_kind in {RETAINED_ABSENT, NEWLY_REACHED}
    )
    if (
        len(unresolved) != EXPECTED_UNRESOLVED_SITE_COUNT
        or len(frontier.slot_groups) != EXPECTED_FRONTIER_SLOT_COUNT
        or frontier.shared_slot_count != EXPECTED_FRONTIER_SHARED_SLOT_COUNT
        or frontier.mixed_provenance_slot_count
        != EXPECTED_FRONTIER_MIXED_SLOT_COUNT
    ):
        _fail("G6I10L unresolved RIP frontier counts differ")

    dispositions: list[NonzeroAddendRipSlotDisposition] = []
    words: list[NonzeroAddendRipSlotMonitorWord] = []
    for ordinal, row in enumerate(unresolved):
        if ordinal % 16 == 0:
            _check(deadline)
        key = (row.site.object_index, row.slot_virtual_address)
        group = groups.get(key)
        relocation = relocations.get(key)
        if type(group) is not ResolverRipSlotGroup or row.site not in group.sites:
            _fail("unresolved RIP site lost its exact frontier slot group")
        if relocation is None:
            outcome = RELOCATION_ABSENT
            relocation_sha256 = None
            relocation_kind = None
            relocation_addend = None
            relocation_control_class = None
            relocation_disposition = None
        else:
            if type(relocation) is not HeldRelocationDisposition:
                _fail("unresolved RIP slot has an inexact relocation row")
            supported = bool(
                relocation.kind == _R_X86_64_JUMP_SLOT
                and relocation.width == 8
                and relocation.encoding == "rela"
                and relocation.source_table == "jmprel"
                and relocation.symbol_index > 0
                and relocation.addend != 0
                and type(relocation.symbol_name) is str
                and bool(relocation.symbol_name)
                and relocation.symbol_kind == _STT_FUNC
                and relocation.in_declared_gnu_relro is True
                and relocation.control_class == "jump_slot"
            )
            relocation_sha256 = relocation.relocation_sha256
            relocation_kind = relocation.kind
            relocation_addend = relocation.addend
            relocation_control_class = relocation.control_class
            relocation_disposition = relocation.disposition
            if not supported:
                outcome = RELOCATION_PRESENT_UNSUPPORTED
                dispositions.append(NonzeroAddendRipSlotDisposition(
                    row.site,
                    row.terminator,
                    row.slot_virtual_address,
                    row.provenance_kind,
                    outcome,
                    group.site_count,
                    group.provenance_kinds,
                    group.mixed_provenance,
                    relocation_sha256,
                    relocation_kind,
                    relocation_addend,
                    relocation_control_class,
                    relocation_disposition,
                ))
                continue
            runtime_row = observed.get(key)
            held = held_by_index.get(row.site.object_index)
            summary = summaries.get(row.site.object_index)
            source_bias = biases.get(row.site.object_index)
            if (
                type(runtime_row) is not RuntimeRelocationWord
                or type(held) is not RuntimeHeldObject
                or summary is None
                or runtime_row.relocation_sha256 != relocation.relocation_sha256
                or runtime_row.width != relocation.width
                or runtime_row.control_class != relocation.control_class
                or runtime_row.symbol_kind != relocation.symbol_kind
                or runtime_row.control_target_required is not True
                or type(runtime_row.target_object_index) is not int
                or type(runtime_row.target_virtual_address) is not int
                or type(runtime_row.target_file_offset) is not int
                or type(runtime_row.target_window_size) is not int
                or type(runtime_row.target_window_sha256) is not str
                or type(source_bias) is not int
                or source_bias > (1 << 64) - 1 - relocation.destination
                or runtime_row.runtime_address
                != source_bias + relocation.destination
                or runtime_row.value_sha256
                != _sha(runtime_row.runtime_value.to_bytes(8, "little"))
                or summary.declared_relro_start is None
                or summary.declared_relro_end is None
                or not summary.declared_relro_start
                <= relocation.destination
                < relocation.destination + relocation.width
                <= summary.declared_relro_end
            ):
                _fail("selected RIP relocation lacks exact root target evidence")
            root_map = _root_map(runtime_row.runtime_address, held, root.maps)
            target = ObjectRelativeLocation(
                runtime_row.target_object_index,
                runtime_row.target_virtual_address,
            )
            target_bias = biases.get(target.object_index)
            if (
                type(target_bias) is not int
                or target_bias > (1 << 64) - 1 - target.virtual_address
                or runtime_row.runtime_value
                != target_bias + target.virtual_address
            ):
                _fail("selected RIP target differs from exact load biases")
            words.append(NonzeroAddendRipSlotMonitorWord(
                row.site,
                row.terminator,
                row.slot_virtual_address,
                runtime_row.runtime_address,
                relocation.relocation_sha256,
                relocation.record_sha256,
                relocation.addend,
                relocation.symbol_name,
                relocation.symbol_version_name,
                runtime_row.runtime_value,
                runtime_row.value_sha256,
                target,
                runtime_row.target_file_offset,
                runtime_row.target_window_size,
                runtime_row.target_window_sha256,
                root_map.start,
                root_map.end,
                root_map.permissions,
                summary.declared_relro_start,
                summary.declared_relro_end,
            ))
            outcome = SUPPORTED_NONZERO_ADDEND_JUMP_SLOT
        dispositions.append(NonzeroAddendRipSlotDisposition(
            row.site,
            row.terminator,
            row.slot_virtual_address,
            row.provenance_kind,
            outcome,
            group.site_count,
            group.provenance_kinds,
            group.mixed_provenance,
            relocation_sha256,
            relocation_kind,
            relocation_addend,
            relocation_control_class,
            relocation_disposition,
        ))
    exact_dispositions = tuple(sorted(dispositions))
    exact_words = tuple(sorted(words))
    unresolved_slots = {
        (row.site.object_index, row.slot_virtual_address)
        for row in exact_dispositions
    }
    selected_slots = {
        (row.site.object_index, row.slot_virtual_address)
        for row in exact_dispositions
        if row.outcome == SUPPORTED_NONZERO_ADDEND_JUMP_SLOT
    }
    unresolved_groups = {
        (row.site.object_index, row.slot_virtual_address): groups[
            (row.site.object_index, row.slot_virtual_address)
        ]
        for row in unresolved
    }
    if (
        len(exact_dispositions) != EXPECTED_UNRESOLVED_SITE_COUNT
        or len(exact_words) != EXPECTED_SELECTED_SITE_COUNT
        or sum(
            row.outcome != SUPPORTED_NONZERO_ADDEND_JUMP_SLOT
            for row in exact_dispositions
        ) != EXPECTED_UNSELECTED_SITE_COUNT
        or len(unresolved_slots) != EXPECTED_UNRESOLVED_UNIQUE_SLOT_COUNT
        or len(selected_slots) != EXPECTED_SELECTED_UNIQUE_SLOT_COUNT
        or sum(group.site_count > 1 for group in unresolved_groups.values())
        != EXPECTED_UNRESOLVED_SHARED_GROUP_COUNT
        or len({row.relocation_sha256 for row in exact_words})
        != len(exact_words)
    ):
        _fail("nonzero-addend RIP slot partition counts differ")
    return frontier_state, inventory_state, exact_dispositions, exact_words


_TRUE_FLAGS = (
    "exact_g6i10l_frontier_retained",
    "exact_g6h_root_lineage_retained",
    "every_unresolved_site_classified",
    "frontier_slot_alias_groups_retained",
    "selected_relocation_rows_exact",
    "selected_root_values_bound",
    "selected_exact_targets_bound",
    "selected_slots_root_read_only",
    "selected_slots_declared_gnu_relro",
    "terminal_pre_revalidation_required",
    "terminal_post_revalidation_required",
)
_FALSE_FLAGS = (
    "terminal_pre_revalidation_observed",
    "terminal_post_revalidation_observed",
    "post_root_slot_immutability_bound",
    "per_site_reachability_predecessor_bound",
    "independent_rules_emitted",
    "target_inference_performed",
    "registry_coverage_complete",
    "natural_history_bound",
    "global_history_bound",
    "gap_free_history",
    "independent_indirect_rules_complete",
    "boundary_reachability_complete",
    "exact_span_parity_bound",
    "complete_decoder_graph",
    "confinement_complete",
    "verifier_authority",
    "rollout_authority",
    "test_evolution_authority",
)


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class NonzeroAddendRipSlotMonitorPlan:
    frontier_inventory_sha256: str
    runtime_resolver_inventory_sha256: str
    runtime_relocation_state_sha256: str
    runtime_object_seal_sha256: str
    dispositions: tuple[NonzeroAddendRipSlotDisposition, ...]
    words: tuple[NonzeroAddendRipSlotMonitorWord, ...]
    unresolved_site_count: int
    selected_site_count: int
    relocation_present_unsupported_site_count: int
    relocation_absent_site_count: int
    unresolved_unique_slot_count: int
    selected_unique_slot_count: int
    unresolved_shared_group_count: int
    schema_version: int
    backend: str
    plan_sha256: str
    exact_g6i10l_frontier_retained: bool
    exact_g6h_root_lineage_retained: bool
    every_unresolved_site_classified: bool
    frontier_slot_alias_groups_retained: bool
    selected_relocation_rows_exact: bool
    selected_root_values_bound: bool
    selected_exact_targets_bound: bool
    selected_slots_root_read_only: bool
    selected_slots_declared_gnu_relro: bool
    terminal_pre_revalidation_required: bool
    terminal_post_revalidation_required: bool
    terminal_pre_revalidation_observed: bool
    terminal_post_revalidation_observed: bool
    post_root_slot_immutability_bound: bool
    per_site_reachability_predecessor_bound: bool
    independent_rules_emitted: bool
    target_inference_performed: bool
    registry_coverage_complete: bool
    natural_history_bound: bool
    global_history_bound: bool
    gap_free_history: bool
    independent_indirect_rules_complete: bool
    boundary_reachability_complete: bool
    exact_span_parity_bound: bool
    complete_decoder_graph: bool
    confinement_complete: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _frontier: ResolverRipFrontierProvenanceInventory = field(
        repr=False, compare=False
    )
    _inventory: RuntimeResolverCandidateInventory = field(
        repr=False, compare=False
    )
    _source_states: tuple[bytes, bytes] = field(repr=False, compare=False)
    _session_bridge: object | None = field(repr=False, compare=False)
    _state: bytes = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        frontier: ResolverRipFrontierProvenanceInventory,
        inventory: RuntimeResolverCandidateInventory,
        components: tuple[object, ...],
        session_bridge: object | None = None,
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("NonzeroAddendRipSlotMonitorPlan is builder-minted")
        frontier_state, inventory_state, dispositions, words = components
        unresolved_slots = {
            (row.site.object_index, row.slot_virtual_address)
            for row in dispositions
        }
        selected_slots = {
            (row.site.object_index, row.slot_virtual_address)
            for row in dispositions
            if row.outcome == SUPPORTED_NONZERO_ADDEND_JUMP_SLOT
        }
        unresolved_groups = {
            (row.site.object_index, row.slot_virtual_address)
            for row in dispositions
            if row.frontier_group_site_count > 1
        }
        values: dict[str, object] = {
            "frontier_inventory_sha256": frontier.inventory_sha256,
            "runtime_resolver_inventory_sha256": _sha(inventory_state),
            "runtime_relocation_state_sha256": (
                inventory.runtime_relocation_state_sha256
            ),
            "runtime_object_seal_sha256": inventory.runtime_object_seal_sha256,
            "dispositions": dispositions,
            "words": words,
            "unresolved_site_count": len(dispositions),
            "selected_site_count": len(words),
            "relocation_present_unsupported_site_count": sum(
                row.outcome == RELOCATION_PRESENT_UNSUPPORTED
                for row in dispositions
            ),
            "relocation_absent_site_count": sum(
                row.outcome == RELOCATION_ABSENT for row in dispositions
            ),
            "unresolved_unique_slot_count": len(unresolved_slots),
            "selected_unique_slot_count": len(selected_slots),
            "unresolved_shared_group_count": len(unresolved_groups),
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "plan_sha256": "",
            **{name: True for name in _TRUE_FLAGS},
            **{name: False for name in _FALSE_FLAGS},
            "non_authoritative": True,
            "_frontier": frontier,
            "_inventory": inventory,
            "_source_states": (frontier_state, inventory_state),
            "_session_bridge": session_bridge,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "plan_sha256", _sha(self._unsigned_bytes()))
        state = self._state_bytes()
        object.__setattr__(self, "_state", state)
        object.__setattr__(self, "_witness", _retain(
            self,
            self._sources(),
            state,
        ))

    def _payload(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "counts": {
                "relocation_absent_sites": self.relocation_absent_site_count,
                "relocation_present_unsupported_sites": (
                    self.relocation_present_unsupported_site_count
                ),
                "selected_sites": self.selected_site_count,
                "selected_unique_slots": self.selected_unique_slot_count,
                "unresolved_shared_groups": self.unresolved_shared_group_count,
                "unresolved_sites": self.unresolved_site_count,
                "unresolved_unique_slots": self.unresolved_unique_slot_count,
            },
            "dispositions": [row.canonical_payload() for row in self.dispositions],
            "flags": {
                **{name: getattr(self, name) for name in _TRUE_FLAGS},
                **{name: getattr(self, name) for name in _FALSE_FLAGS},
                "non_authoritative": self.non_authoritative,
            },
            "frontier_inventory_sha256": self.frontier_inventory_sha256,
            "plan_sha256": self.plan_sha256,
            "runtime_object_seal_sha256": self.runtime_object_seal_sha256,
            "runtime_relocation_state_sha256": (
                self.runtime_relocation_state_sha256
            ),
            "runtime_resolver_inventory_sha256": (
                self.runtime_resolver_inventory_sha256
            ),
            "schema_version": self.schema_version,
            "words": [row.canonical_payload() for row in self.words],
        }

    def _unsigned_bytes(self, deadline: float | None = None) -> bytes:
        payload = self._payload()
        payload["plan_sha256"] = ""
        return _canonical(payload, deadline)

    def _state_bytes(self, deadline: float | None = None) -> bytes:
        return _canonical(self._payload(), deadline)

    def _sources(self) -> tuple[object, ...]:
        return (
            self._frontier,
            self._inventory,
            self._session_bridge,
            self._source_states,
            self.dispositions,
            self.words,
            self.plan_sha256,
            self._state,
        )

    def _fast_validate(self) -> bool:
        try:
            state = self._state_bytes()
        except (AttributeError, TypeError, ValueError):
            return False
        return bool(
            type(self) is NonzeroAddendRipSlotMonitorPlan
            and _current(self, self._witness, self._sources(), state)
            and hmac.compare_digest(state, self._state)
            and self.plan_sha256 == _sha(self._unsigned_bytes())
            and self.unresolved_site_count == EXPECTED_UNRESOLVED_SITE_COUNT
            and self.selected_site_count == EXPECTED_SELECTED_SITE_COUNT
            and self.relocation_present_unsupported_site_count
            + self.relocation_absent_site_count
            == EXPECTED_UNSELECTED_SITE_COUNT
            and self.unresolved_unique_slot_count
            == EXPECTED_UNRESOLVED_UNIQUE_SLOT_COUNT
            and self.selected_unique_slot_count
            == EXPECTED_SELECTED_UNIQUE_SLOT_COUNT
            and self.unresolved_shared_group_count
            == EXPECTED_UNRESOLVED_SHARED_GROUP_COUNT
            and all(getattr(self, name) is True for name in _TRUE_FLAGS)
            and all(getattr(self, name) is False for name in _FALSE_FLAGS)
            and self.non_authoritative is True
            and self.schema_version == SCHEMA_VERSION
            and self.backend == BACKEND
        )

    def canonical_bytes(self, deadline_monotonic: float | None = None) -> bytes:
        deadline = _deadline(deadline_monotonic)
        components = (
            _derive_from_session_bridge(
                self._session_bridge,
                validate_sources=True,
                deadline=deadline,
            )
            if self._session_bridge is not None
            else _derive(
                self._frontier,
                self._inventory,
                validate_sources=True,
                deadline=deadline,
            )
        )
        state = self._state_bytes(deadline)
        counts = (
            self.unresolved_site_count,
            self.selected_site_count,
            self.relocation_present_unsupported_site_count,
            self.relocation_absent_site_count,
            self.unresolved_unique_slot_count,
            self.selected_unique_slot_count,
            self.unresolved_shared_group_count,
        )
        expected_counts = (
            EXPECTED_UNRESOLVED_SITE_COUNT,
            EXPECTED_SELECTED_SITE_COUNT,
            self.relocation_present_unsupported_site_count,
            EXPECTED_UNSELECTED_SITE_COUNT
            - self.relocation_present_unsupported_site_count,
            EXPECTED_UNRESOLVED_UNIQUE_SLOT_COUNT,
            EXPECTED_SELECTED_UNIQUE_SLOT_COUNT,
            EXPECTED_UNRESOLVED_SHARED_GROUP_COUNT,
        )
        if (
            type(self) is not NonzeroAddendRipSlotMonitorPlan
            or not _current(self, self._witness, self._sources(), state)
            or not hmac.compare_digest(state, self._state)
            or components[:2] != self._source_states
            or components[2] != self.dispositions
            or components[3] != self.words
            or counts != expected_counts
            or self.frontier_inventory_sha256
            != self._frontier.inventory_sha256
            or self.runtime_resolver_inventory_sha256
            != _sha(components[1])
            or self.runtime_relocation_state_sha256
            != self._inventory.runtime_relocation_state_sha256
            or self.runtime_object_seal_sha256
            != self._inventory.runtime_object_seal_sha256
            or self.plan_sha256 != _sha(self._unsigned_bytes(deadline))
            or any(getattr(self, name) is not True for name in _TRUE_FLAGS)
            or any(getattr(self, name) is not False for name in _FALSE_FLAGS)
            or self.non_authoritative is not True
            or self.schema_version != SCHEMA_VERSION
            or self.backend != BACKEND
        ):
            _fail("nonzero-addend RIP slot plan is stale or forged")
        return state

    def digest(self, deadline_monotonic: float | None = None) -> str:
        return _sha(self.canonical_bytes(deadline_monotonic))

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("NonzeroAddendRipSlotMonitorPlan cannot be serialized")


def bind_nonzero_addend_rip_slot_monitor_plan(
    frontier: ResolverRipFrontierProvenanceInventory,
    inventory: RuntimeResolverCandidateInventory,
    *,
    deadline_monotonic: float | None = None,
) -> NonzeroAddendRipSlotMonitorPlan:
    """Classify unresolved RIP slots and retain exact terminal-monitor inputs."""

    deadline = _deadline(deadline_monotonic)
    components = _derive(
        frontier,
        inventory,
        validate_sources=True,
        deadline=deadline,
    )
    result = NonzeroAddendRipSlotMonitorPlan(
        _TOKEN,
        frontier,
        inventory,
        components,
    )
    if not result._fast_validate():
        _fail("nonzero-addend RIP slot plan failed local mint validation")
    return result


def _derive_from_session_bridge(
    bridge: object,
    *,
    validate_sources: bool,
    deadline: float | None,
) -> tuple[
    bytes,
    bytes,
    tuple[NonzeroAddendRipSlotDisposition, ...],
    tuple[NonzeroAddendRipSlotMonitorWord, ...],
]:
    from .forward_edge_nonzero_addend_session_bridge import (
        NonzeroAddendFrontierSessionBridge,
    )
    from .forward_edge_glob_dat_terminal import (
        GlobDatFrontierSessionBridge,
    )
    from .forward_edge_startup_singleton_rule import (
        StartupSingletonFrontierSessionBridge,
    )

    if type(bridge) not in (
        NonzeroAddendFrontierSessionBridge,
        GlobDatFrontierSessionBridge,
        StartupSingletonFrontierSessionBridge,
    ):
        raise TypeError("bridge must be one exact frontier session bridge")
    bridge_state = bridge.canonical_bytes(deadline)
    frontier = bridge._frontier
    terminal = bridge._terminal
    inventory = terminal._inventory
    retained = _retained_inventory(frontier)
    source_components = _derive(
        frontier,
        retained,
        validate_sources=validate_sources,
        deadline=deadline,
    )
    target_components = _derive(
        frontier,
        inventory,
        validate_sources=validate_sources,
        deadline=deadline,
        require_retained_inventory=False,
    )
    source_words = _aslr_normalized_monitor_words(
        source_components[3],
        retained,
    )
    target_words = _aslr_normalized_monitor_words(
        target_components[3],
        inventory,
    )
    if (
        frontier._current_census is not terminal._census
        or terminal._monitor._inventory is not inventory
        or terminal._ordinary._plan is not terminal._monitor._ordinary_plan
        or terminal._ordinary.session_sha256 != terminal.session_sha256
        or (
            terminal._ordinary.root_tid,
            terminal._ordinary.root_rip,
            terminal._ordinary.root_rsp,
            terminal._ordinary.root_ssp,
        )
        != terminal.root_identity
        or source_components[2] != target_components[2]
        or source_words != target_words
        or not hmac.compare_digest(
            bridge.canonical_bytes(deadline),
            bridge_state,
        )
    ):
        _fail("frontier session bridge source/target derivations differ")
    return target_components


def _aslr_normalized_monitor_words(
    words: tuple[NonzeroAddendRipSlotMonitorWord, ...],
    inventory: RuntimeResolverCandidateInventory,
) -> tuple[tuple[object, ...], ...]:
    """Project exact run-local words into their cross-ASLR semantic identity."""

    if type(inventory) is not RuntimeResolverCandidateInventory:
        raise TypeError("inventory must be one exact G6H inventory")
    biases = dict(inventory._runtime.load_biases)
    result: list[tuple[object, ...]] = []
    for word in words:
        if type(word) is not NonzeroAddendRipSlotMonitorWord:
            _fail("nonzero-addend monitor word has inexact type")
        source_bias = biases.get(word.site.object_index)
        target_bias = biases.get(word.target.object_index)
        if (
            type(source_bias) is not int
            or type(target_bias) is not int
            or source_bias > word.slot_runtime_address
            or source_bias > word.root_map_start
            or source_bias > word.root_map_end
            or target_bias > word.runtime_value
        ):
            _fail("nonzero-addend monitor word lacks exact load-bias geometry")
        result.append((
            word.site,
            word.terminator,
            word.slot_virtual_address,
            word.slot_runtime_address - source_bias,
            word.relocation_sha256,
            word.relocation_record_sha256,
            word.relocation_addend,
            word.symbol_name,
            word.symbol_version_name,
            word.runtime_value - target_bias,
            word.target,
            word.target_file_offset,
            word.target_window_size,
            word.target_window_sha256,
            word.root_map_start - source_bias,
            word.root_map_end - source_bias,
            word.root_map_permissions,
            word.declared_relro_start,
            word.declared_relro_end,
        ))
    return tuple(result)


def bind_nonzero_addend_rip_slot_monitor_plan_from_session_bridge(
    bridge: object,
    *,
    deadline_monotonic: float | None = None,
) -> NonzeroAddendRipSlotMonitorPlan:
    """Derive G6I10M only from one exact G6I10L terminal-session bridge."""

    from .forward_edge_nonzero_addend_session_bridge import (
        NonzeroAddendFrontierSessionBridge,
    )
    from .forward_edge_glob_dat_terminal import (
        GlobDatFrontierSessionBridge,
    )
    from .forward_edge_startup_singleton_rule import (
        StartupSingletonFrontierSessionBridge,
    )

    deadline = _deadline(deadline_monotonic)
    if type(bridge) not in (
        NonzeroAddendFrontierSessionBridge,
        GlobDatFrontierSessionBridge,
        StartupSingletonFrontierSessionBridge,
    ):
        raise TypeError("bridge must be one exact frontier session bridge")
    components = _derive_from_session_bridge(
        bridge,
        validate_sources=True,
        deadline=deadline,
    )
    result = NonzeroAddendRipSlotMonitorPlan(
        _TOKEN,
        bridge._frontier,
        bridge._terminal._inventory,
        components,
        session_bridge=bridge,
    )
    if not result._fast_validate():
        _fail("bridged nonzero-addend RIP slot plan failed local mint validation")
    return result


def _bind_nonzero_addend_rip_slot_monitor_plan_from_validated_session_bridge(
    bridge: object,
    bridge_state: bytes,
    *,
    deadline_monotonic: float | None = None,
) -> NonzeroAddendRipSlotMonitorPlan:
    """Transport-mint after an immediately preceding full bridge validation.

    This path rechecks both bridge mint registries and every local state and
    identity used by G6I10M.  It then performs the complete A/B semantic
    derivation without recursively rewalking their already validated sources.
    No callback may run between the caller's full validation and this call.
    """

    from . import forward_edge_glob_dat_terminal as glob_session
    from . import forward_edge_nonzero_addend_session_bridge as nonzero_session
    from . import forward_edge_ordinary_plt_slot_immutability as ordinary_module
    from . import forward_edge_startup_singleton_rule as startup_session

    deadline = _deadline(deadline_monotonic)
    bridge_type = type(bridge)
    if bridge_type is nonzero_session.NonzeroAddendFrontierSessionBridge:
        session_module = nonzero_session
        terminal_type = nonzero_session.NonzeroAddendTerminalSessionBridge
        inventory_from_census = nonzero_session._session_inventory
        root_from_census = nonzero_session._session_root
        identity_from_census = nonzero_session._session_root_identity
    elif bridge_type is glob_session.GlobDatFrontierSessionBridge:
        session_module = glob_session
        terminal_type = glob_session.GlobDatTerminalSessionBridge
        inventory_from_census = glob_session._census_inventory
        root_from_census = glob_session._census_root
        identity_from_census = glob_session._census_root_identity
    elif bridge_type is startup_session.StartupSingletonFrontierSessionBridge:
        session_module = startup_session
        terminal_type = startup_session.StartupSingletonSessionBridge
        inventory_from_census = startup_session._census_inventory
        root_from_census = startup_session._census_root
        identity_from_census = startup_session._census_root_identity
    else:
        raise TypeError("validated bridge has an unsupported exact type")
    if type(bridge_state) is not bytes:
        raise TypeError("validated bridge and state must have exact types")
    terminal = bridge._terminal
    if type(terminal) is not terminal_type:
        raise TypeError("validated bridge retained an inexact terminal bridge")
    bridge_local = bridge._state_bytes()
    terminal_local = terminal._state_bytes()
    frontier_local = bridge._frontier._state_bytes(deadline)
    census_local = terminal._census._state_bytes(deadline)
    monitor_local = terminal._monitor._state_bytes()
    pre_local = session_module._observation_state(
        terminal._pre,
        phase="pre",
        session_sha256=terminal.session_sha256,
    )
    post_local = session_module._observation_state(
        terminal._post,
        phase="post_kill_all",
        session_sha256=terminal.session_sha256,
    )
    ordinary = terminal._ordinary
    ordinary_local = ordinary_module._canonical(
        ordinary._payload(include_digest=True)
    )
    inventory = terminal._inventory
    if (
        not hmac.compare_digest(bridge_state, bridge_local)
        or not hmac.compare_digest(bridge_state, bridge._state)
        or not session_module._current(
            bridge,
            bridge._witness,
            bridge._sources(),
            bridge_local,
        )
        or not hmac.compare_digest(terminal_local, terminal._state)
        or not session_module._current(
            terminal,
            terminal._witness,
            terminal._sources(),
            terminal_local,
        )
        or not hmac.compare_digest(
            terminal._source_states[0], census_local
        )
        or not hmac.compare_digest(
            terminal._source_states[1], monitor_local
        )
        or not hmac.compare_digest(terminal._source_states[3], pre_local)
        or not hmac.compare_digest(terminal._source_states[4], post_local)
        or not hmac.compare_digest(
            terminal._source_states[2], ordinary_local
        )
        or not hmac.compare_digest(bridge._source_states[0], terminal_local)
        or not hmac.compare_digest(bridge._source_states[1], frontier_local)
        or bridge._frontier._current_census is not terminal._census
        or inventory_from_census(terminal._census) is not inventory
        or terminal._monitor._inventory is not inventory
        or ordinary._plan is not terminal._monitor._ordinary_plan
        or inventory._root_seal
        is not root_from_census(terminal._census)
        or terminal.root_identity
        != identity_from_census(terminal._census)
        or bridge.session_sha256 != terminal.session_sha256
        or bridge.root_identity != terminal.root_identity
        or ordinary.session_sha256 != terminal.session_sha256
        or (
            ordinary.root_tid,
            ordinary.root_rip,
            ordinary.root_rsp,
            ordinary.root_ssp,
        )
        != terminal.root_identity
        or not terminal._monitor._fast_validate()
        or not bridge._frontier._fast_validate()
        or any(
            value is not False
            for value in (
                terminal.verifier_authority,
                terminal.rollout_authority,
                terminal.test_evolution_authority,
                bridge.verifier_authority,
                bridge.rollout_authority,
                bridge.test_evolution_authority,
            )
        )
        or terminal.non_authoritative is not True
        or bridge.non_authoritative is not True
        or (
            bridge_type is glob_session.GlobDatFrontierSessionBridge
            and terminal.executable_zero_unmapped is not True
        )
    ):
        _fail("validated frontier session bridge is stale or cross-spliced")
    components = _derive_from_session_bridge_prevalidated(
        bridge,
        bridge_state,
        deadline=deadline,
    )
    result = NonzeroAddendRipSlotMonitorPlan(
        _TOKEN,
        bridge._frontier,
        inventory,
        components,
        session_bridge=bridge,
    )
    if (
        not result._fast_validate()
        or not hmac.compare_digest(bridge._state_bytes(), bridge_state)
    ):
        _fail("validated bridge changed during G6I10M mint")
    return result


def _derive_from_session_bridge_prevalidated(
    bridge: object,
    bridge_state: bytes,
    *,
    deadline: float | None,
) -> tuple[
    bytes,
    bytes,
    tuple[NonzeroAddendRipSlotDisposition, ...],
    tuple[NonzeroAddendRipSlotMonitorWord, ...],
]:
    frontier = bridge._frontier
    inventory = bridge._terminal._inventory
    retained = _retained_inventory(frontier)
    source = _derive(
        frontier,
        retained,
        validate_sources=False,
        deadline=deadline,
    )
    target = _derive(
        frontier,
        inventory,
        validate_sources=False,
        deadline=deadline,
        require_retained_inventory=False,
    )
    if (
        source[2] != target[2]
        or _aslr_normalized_monitor_words(source[3], retained)
        != _aslr_normalized_monitor_words(target[3], inventory)
        or not hmac.compare_digest(bridge._state_bytes(), bridge_state)
    ):
        _fail("validated bridge source/target derivations differ")
    return target


__all__ = [
    "BACKEND",
    "NonzeroAddendRipSlotDisposition",
    "NonzeroAddendRipSlotMonitorPlan",
    "NonzeroAddendRipSlotMonitorWord",
    "NonzeroAddendRipSlotPlanError",
    "RELOCATION_ABSENT",
    "RELOCATION_PRESENT_UNSUPPORTED",
    "SCHEMA_VERSION",
    "SUPPORTED_NONZERO_ADDEND_JUMP_SLOT",
    "bind_nonzero_addend_rip_slot_monitor_plan",
    "bind_nonzero_addend_rip_slot_monitor_plan_from_session_bridge",
]
