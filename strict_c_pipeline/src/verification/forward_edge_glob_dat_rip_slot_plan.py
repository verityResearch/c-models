"""Exact G6E classification for the five unresolved GLOB_DAT RIP slots."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
import math
import threading
import time
from typing import NoReturn
import weakref

from . import forward_edge_static_indirect_rules as g6e_module
from .forward_edge_control_relocations import HeldRelocationDisposition
from .forward_edge_live_decoder import ObjectRelativeLocation
from .forward_edge_nonzero_addend_rip_slot_plan import (
    NonzeroAddendRipSlotMonitorPlan,
    RELOCATION_PRESENT_UNSUPPORTED,
    _retained_inventory,
    _root_map,
)
from .forward_edge_nonzero_addend_session_bridge import (
    NonzeroAddendFrontierSessionBridge,
)
from .forward_edge_runtime_object_bijection import RuntimeHeldObject
from .forward_edge_runtime_relocations import RuntimeRelocationWord
from .forward_edge_runtime_resolver_candidates import (
    RuntimeResolverCandidateInventory,
)
from .forward_edge_static_indirect_rules import (
    StaticBoundIndirectCandidate,
    StaticIndirectRuleInventory,
    StaticIndirectSiteDisposition,
)


SCHEMA_VERSION = 1
BACKEND = "glob-dat-rip-slot-family-plan-x86_64-v1"
SUPPORTED_G6E_ORDINARY_TARGET = "supported_g6e_ordinary_target"
G6E_UNSUPPORTED = "g6e_unsupported"
EXPECTED_FAMILY_COUNT = 5
EXPECTED_SUPPORTED_COUNT = 1
EXPECTED_UNSUPPORTED_COUNT = 4
EXPECTED_LAZY_SIBLING_COUNT = 10
SUPPORTED_SITE = ObjectRelativeLocation(0, 4_220_303)
SUPPORTED_SLOT = 5_545_912
SUPPORTED_TARGET = ObjectRelativeLocation(3, 172_544)
_GLOB_DAT = 6
_STT_FUNC = 2
_STT_NOTYPE = 0
_STB_GLOBAL = 1
_STB_WEAK = 2
_DEAD_ZERO_SYMBOLS = frozenset({
    "__cxa_demangle",
    "__lsan_default_suppressions",
    "__sanitizer_symbolize_set_demangle",
    "__sanitizer_symbolize_set_inline_frames",
})
_UINT64_MAX = (1 << 64) - 1
_TOKEN = object()
_LOCK = threading.Lock()
_MINTS: dict[
    int, tuple[weakref.ReferenceType[object], object, tuple[object, ...], bytes]
] = {}


class GlobDatRipSlotPlanError(RuntimeError):
    """The exact five-row GLOB_DAT family failed closed."""


def _fail(message: str) -> NoReturn:
    raise GlobDatRipSlotPlanError(message)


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
        _fail("GLOB_DAT RIP-slot plan deadline expired")
    return result


def _canonical(value: object, deadline: float | None = None) -> bytes:
    if deadline is not None and time.monotonic() >= deadline:
        _fail("GLOB_DAT RIP-slot plan deadline expired")
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise GlobDatRipSlotPlanError(
            "GLOB_DAT RIP-slot plan is not canonical JSON"
        ) from exc


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _retain(owner: object, sources: tuple[object, ...], state: bytes) -> object:
    witness = object()
    key = id(owner)

    def remove(reference: weakref.ReferenceType[object]) -> None:
        with _LOCK:
            current = _MINTS.get(key)
            if current is not None and current[0] is reference:
                _MINTS.pop(key, None)

    reference = weakref.ref(owner, remove)
    with _LOCK:
        if key in _MINTS and _MINTS[key][0]() is not None:
            _fail("GLOB_DAT RIP-slot mint identity collided")
        _MINTS[key] = (reference, witness, sources, state)
    return witness


def _current(
    owner: object,
    witness: object,
    sources: tuple[object, ...],
    state: bytes,
) -> bool:
    with _LOCK:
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
class GlobDatRipSlotDisposition:
    site: ObjectRelativeLocation
    terminator: str
    slot_virtual_address: int
    relocation_sha256: str
    g6e_outcome: str
    outcome: str
    target: ObjectRelativeLocation | None

    def __post_init__(self) -> None:
        if (
            type(self.site) is not ObjectRelativeLocation
            or self.terminator not in {"call_indirect", "jump_indirect"}
            or type(self.slot_virtual_address) is not int
            or not 0 <= self.slot_virtual_address <= _UINT64_MAX
            or type(self.relocation_sha256) is not str
            or len(self.relocation_sha256) != 64
            or self.outcome
            not in {SUPPORTED_G6E_ORDINARY_TARGET, G6E_UNSUPPORTED}
            or (self.outcome == SUPPORTED_G6E_ORDINARY_TARGET)
            != (type(self.target) is ObjectRelativeLocation)
            or (self.outcome == SUPPORTED_G6E_ORDINARY_TARGET)
            != (self.g6e_outcome == "bound_ordinary_relocation")
        ):
            raise ValueError("GLOB_DAT family disposition is malformed")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "g6e_outcome": self.g6e_outcome,
            "outcome": self.outcome,
            "relocation_sha256": self.relocation_sha256,
            "site": self.site.canonical_payload(),
            "slot_virtual_address": self.slot_virtual_address,
            "target": None if self.target is None else self.target.canonical_payload(),
            "terminator": self.terminator,
        }


@dataclass(frozen=True, order=True, slots=True)
class GlobDatRootWord:
    site: ObjectRelativeLocation
    terminator: str
    slot_virtual_address: int
    slot_runtime_address: int
    relocation_sha256: str
    relocation_record_sha256: str
    symbol_name: str
    symbol_kind: int
    symbol_bind: int
    runtime_value: int
    runtime_value_sha256: str
    control_target_required: bool
    target: ObjectRelativeLocation | None
    target_file_offset: int | None
    target_window_size: int | None
    target_window_sha256: str | None
    root_map_start: int
    root_map_end: int
    root_map_permissions: str
    declared_relro_start: int
    declared_relro_end: int

    def __post_init__(self) -> None:
        targeted = self.target is not None
        if (
            type(self.site) is not ObjectRelativeLocation
            or self.terminator not in {"call_indirect", "jump_indirect"}
            or any(
                type(value) is not int or value < 0 or value > _UINT64_MAX
                for value in (
                    self.slot_virtual_address, self.slot_runtime_address,
                    self.runtime_value, self.root_map_start, self.root_map_end,
                    self.declared_relro_start, self.declared_relro_end,
                )
            )
            or type(self.symbol_name) is not str
            or not self.symbol_name
            or self.runtime_value_sha256
            != _sha(self.runtime_value.to_bytes(8, "little"))
            or self.root_map_permissions != "r--p"
            or not self.root_map_start <= self.slot_runtime_address
            < self.slot_runtime_address + 8 <= self.root_map_end
            or not self.declared_relro_start <= self.slot_virtual_address
            < self.slot_virtual_address + 8 <= self.declared_relro_end
            or self.control_target_required is not targeted
            or targeted != all(value is not None for value in (
                self.target_file_offset, self.target_window_size,
                self.target_window_sha256,
            ))
            or (not targeted and self.runtime_value != 0)
        ):
            raise ValueError("GLOB_DAT root word is malformed")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "control_target_required": self.control_target_required,
            "declared_relro_span": [self.declared_relro_start, self.declared_relro_end],
            "relocation_record_sha256": self.relocation_record_sha256,
            "relocation_sha256": self.relocation_sha256,
            "root_map": [self.root_map_start, self.root_map_end, self.root_map_permissions],
            "runtime_value": self.runtime_value,
            "runtime_value_sha256": self.runtime_value_sha256,
            "site": self.site.canonical_payload(),
            "slot_runtime_address": self.slot_runtime_address,
            "slot_virtual_address": self.slot_virtual_address,
            "symbol": [self.symbol_name, self.symbol_kind, self.symbol_bind],
            "target": None if self.target is None else self.target.canonical_payload(),
            "target_file_offset": self.target_file_offset,
            "target_window_sha256": self.target_window_sha256,
            "target_window_size": self.target_window_size,
            "terminator": self.terminator,
        }


def _normalized_words(
    words: tuple[GlobDatRootWord, ...],
    inventory: RuntimeResolverCandidateInventory,
) -> tuple[tuple[object, ...], ...]:
    biases = dict(inventory._runtime.load_biases)
    result: list[tuple[object, ...]] = []
    for word in words:
        source_bias = biases.get(word.site.object_index)
        target_bias = (
            None if word.target is None else biases.get(word.target.object_index)
        )
        if (
            type(source_bias) is not int
            or (word.target is not None and type(target_bias) is not int)
        ):
            _fail("GLOB_DAT word lacks exact load-bias geometry")
        result.append((
            word.site, word.terminator, word.slot_virtual_address,
            word.slot_runtime_address - source_bias, word.relocation_sha256,
            word.relocation_record_sha256, word.symbol_name, word.symbol_kind,
            word.symbol_bind,
            word.runtime_value if word.target is None else word.runtime_value - target_bias,
            word.control_target_required, word.target, word.target_file_offset,
            word.target_window_size, word.target_window_sha256,
            word.root_map_start - source_bias, word.root_map_end - source_bias,
            word.root_map_permissions, word.declared_relro_start,
            word.declared_relro_end,
        ))
    return tuple(result)


def _g6e_local_state(source: StaticIndirectRuleInventory) -> bytes:
    if type(source) is not StaticIndirectRuleInventory:
        raise TypeError("G6E source must be one exact static inventory")
    names = (
        "boundary_index_sha256", "relocation_manifest_sha256",
        "startup_relocation_sha256", "object_closure_sha256", "policy_sha256",
        "dispositions", "candidates", "resolved_symbols", "indirect_site_count",
        "bound_candidate_count", "schema_version", "backend",
        "whole_index_scanned", "supported_policy_family_scan_complete",
        "independent_indirect_rules_complete", "runtime_slot_values_bound",
        "global_relocations_complete", "ifunc_results_bound",
        "irelative_results_bound", "live_history_bound", "confinement_bound",
        "complete_decoder_graph", "verifier_authority", "rollout_authority",
        "test_evolution_authority", "non_authoritative",
    )
    current = tuple(getattr(source, name) for name in names)
    sources = (
        source._index, source._relocations, source._policy,
        source._index.object_indexes, source.dispositions, source.candidates,
        source.resolved_symbols, source._component_sha256, source._state,
    )
    if (
        current != source._state
        or not g6e_module._mint_is_current(source, source._witness, sources)
    ):
        _fail("retained G6E inventory is stale or forged")
    return _canonical({
        "backend": source.backend,
        "boundary_index_sha256": source.boundary_index_sha256,
        "bound_candidate_count": source.bound_candidate_count,
        "component_sha256": source._component_sha256,
        "indirect_site_count": source.indirect_site_count,
        "object_closure_sha256": source.object_closure_sha256,
        "policy_sha256": source.policy_sha256,
        "relocation_manifest_sha256": source.relocation_manifest_sha256,
        "schema_version": source.schema_version,
        "startup_relocation_sha256": source.startup_relocation_sha256,
    })


def _derive(
    source: NonzeroAddendRipSlotMonitorPlan,
    inventory: RuntimeResolverCandidateInventory,
    g6e: StaticIndirectRuleInventory,
) -> tuple[
    tuple[GlobDatRipSlotDisposition, ...],
    tuple[GlobDatRootWord, ...],
]:
    manifest = inventory._runtime._inputs.disposition
    relocations = {
        (row.object_index, row.destination): row for row in manifest.relocations
    }
    observed = {
        (row.object_index, row.destination): row
        for row in inventory._runtime.relocations
    }
    summaries = {row.object_index: row for row in manifest.objects}
    held = {row.object_index: row for row in inventory._root_seal.held_objects}
    biases = dict(inventory._runtime.load_biases)
    g6e_rows = {row.site: row for row in g6e.dispositions}
    candidates = {row.site: row for row in g6e.candidates}
    family = tuple(
        row
        for row in source.dispositions
        if row.outcome == RELOCATION_PRESENT_UNSUPPORTED
        and row.relocation_control_class == "glob_dat"
    )
    lazy_siblings = tuple(
        row
        for row in source.dispositions
        if row.outcome == RELOCATION_PRESENT_UNSUPPORTED
        and row.relocation_control_class == "jump_slot"
        and row.relocation_disposition == "object_lazy_writable"
    )
    if len(family) != EXPECTED_FAMILY_COUNT or len(lazy_siblings) != EXPECTED_LAZY_SIBLING_COUNT:
        _fail("GLOB_DAT family or lazy sibling count differs")
    dispositions: list[GlobDatRipSlotDisposition] = []
    words: list[GlobDatRootWord] = []
    for row in family:
        key = (row.site.object_index, row.slot_virtual_address)
        relocation = relocations.get(key)
        g6e_row = g6e_rows.get(row.site)
        candidate = candidates.get(row.site)
        if (
            type(relocation) is not HeldRelocationDisposition
            or type(g6e_row) is not StaticIndirectSiteDisposition
            or relocation.kind != _GLOB_DAT
            or relocation.width != 8
            or relocation.encoding != "rela"
            or relocation.source_table != "rela"
            or relocation.symbol_index <= 0
            or relocation.addend != 0
            or relocation.control_class != "glob_dat"
            or relocation.disposition != "object_eager_declared_relro"
            or relocation.in_declared_gnu_relro is not True
            or relocation.relocation_sha256 != row.relocation_sha256
            or g6e_row.terminator != row.terminator
            or g6e_row.slot_virtual_address != row.slot_virtual_address
            or g6e_row.relocation_sha256 != row.relocation_sha256
        ):
            _fail("GLOB_DAT row differs from exact G6E/G6I10M lineage")
        supported = g6e_row.outcome == "bound_ordinary_relocation"
        runtime = observed.get(key)
        source_held = held.get(row.site.object_index)
        summary = summaries.get(row.site.object_index)
        source_bias = biases.get(row.site.object_index)
        if (
            type(runtime) is not RuntimeRelocationWord
            or type(source_held) is not RuntimeHeldObject
            or summary is None
            or type(source_bias) is not int
            or runtime.relocation_sha256 != relocation.relocation_sha256
            or runtime.runtime_address != source_bias + relocation.destination
            or runtime.value_sha256
            != _sha(runtime.runtime_value.to_bytes(8, "little"))
            or summary.declared_relro_start is None
            or summary.declared_relro_end is None
            or not summary.declared_relro_start <= relocation.destination
            < relocation.destination + 8 <= summary.declared_relro_end
        ):
            _fail("GLOB_DAT row lacks exact current-root word evidence")
        mapping = _root_map(
            runtime.runtime_address, source_held, inventory._root_seal.maps
        )
        if supported:
            if (
                type(candidate) is not StaticBoundIndirectCandidate
                or row.site != SUPPORTED_SITE
                or row.terminator != "call_indirect"
                or row.slot_virtual_address != SUPPORTED_SLOT
                or candidate.target != SUPPORTED_TARGET
                or g6e_row.target != candidate.target
            ):
                _fail("supported GLOB_DAT row differs from pinned G6E target")
            target_bias = biases.get(candidate.target.object_index)
            if (
                type(target_bias) is not int
                or runtime.control_target_required is not True
                or relocation.symbol_kind != _STT_FUNC
                or relocation.symbol_bind != _STB_GLOBAL
                or relocation.symbol_name != "__libc_start_main"
                or runtime.symbol_kind != _STT_FUNC
                or runtime.target_object_index != candidate.target.object_index
                or runtime.target_virtual_address != candidate.target.virtual_address
                or runtime.runtime_address != source_bias + relocation.destination
                or runtime.runtime_value != target_bias + candidate.target.virtual_address
            ):
                _fail("supported GLOB_DAT lacks exact runtime target evidence")
            target = candidate.target
        else:
            if (
                candidate is not None
                or g6e_row.target is not None
                or g6e_row.outcome != "relocation_symbol_not_ordinary_function"
                or row.terminator != "jump_indirect"
                or relocation.symbol_name not in _DEAD_ZERO_SYMBOLS
                or relocation.symbol_kind != _STT_NOTYPE
                or relocation.symbol_bind != _STB_WEAK
                or runtime.symbol_kind != _STT_NOTYPE
                or runtime.runtime_value != 0
                or runtime.control_target_required is not False
                or any(value is not None for value in (
                    runtime.target_object_index, runtime.target_virtual_address,
                    runtime.target_file_offset, runtime.target_window_size,
                    runtime.target_window_sha256,
                ))
            ):
                _fail("unsupported GLOB_DAT is not one exact weak dead-zero row")
            target = None
        words.append(GlobDatRootWord(
            row.site, row.terminator, row.slot_virtual_address,
            runtime.runtime_address, relocation.relocation_sha256,
            relocation.record_sha256, relocation.symbol_name,
            relocation.symbol_kind, relocation.symbol_bind,
            runtime.runtime_value, runtime.value_sha256,
            runtime.control_target_required, target,
            runtime.target_file_offset, runtime.target_window_size,
            runtime.target_window_sha256, mapping.start, mapping.end,
            mapping.permissions, summary.declared_relro_start,
            summary.declared_relro_end,
        ))
        dispositions.append(GlobDatRipSlotDisposition(
            row.site, row.terminator, row.slot_virtual_address,
            row.relocation_sha256, g6e_row.outcome,
            SUPPORTED_G6E_ORDINARY_TARGET if supported else G6E_UNSUPPORTED,
            g6e_row.target,
        ))
    result = tuple(sorted(dispositions)), tuple(sorted(words))
    if (
        len(result[0]) != EXPECTED_FAMILY_COUNT
        or len(result[1]) != EXPECTED_FAMILY_COUNT
        or len({row.site for row in result[0]}) != EXPECTED_FAMILY_COUNT
        or len({row.slot_virtual_address for row in result[0]})
        != EXPECTED_FAMILY_COUNT
        or len({row.symbol_name for row in result[1]})
        != EXPECTED_FAMILY_COUNT
        or sum(row.outcome == G6E_UNSUPPORTED for row in result[0])
        != EXPECTED_UNSUPPORTED_COUNT
    ):
        _fail("GLOB_DAT family partition differs")
    return result


_TRUE_FLAGS = (
    "exact_validated_session_bridge_retained",
    "exact_g6i10m_plan_retained",
    "exact_g6e_inventory_retained",
    "full_glob_dat_family_classified",
    "supported_g6e_target_retained",
    "every_family_root_word_bound",
    "every_family_slot_root_read_only",
    "every_family_slot_declared_gnu_relro",
    "weak_undefined_zero_words_bound",
    "selected_runtime_target_bound",
    "selected_slot_root_read_only",
    "selected_slot_declared_gnu_relro",
)
_FALSE_FLAGS = (
    "terminal_pre_revalidation_observed", "terminal_post_revalidation_observed",
    "post_root_slot_immutability_bound", "per_site_reachability_predecessor_bound",
    "independent_rules_emitted", "target_inference_performed",
    "registry_coverage_complete", "natural_history_bound", "global_history_bound",
    "runtime_history_bound", "live_history_bound", "gap_free_history",
    "global_relocations_complete", "ifunc_results_bound",
    "irelative_results_bound", "independent_indirect_rules_complete",
    "boundary_reachability_complete", "exact_span_parity_bound",
    "complete_decoder_graph", "confinement_complete", "verifier_authority",
    "rollout_authority", "test_evolution_authority",
)


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class GlobDatRipSlotPlan:
    dispositions: tuple[GlobDatRipSlotDisposition, ...]
    words: tuple[GlobDatRootWord, ...]
    family_count: int
    supported_count: int
    unsupported_count: int
    lazy_sibling_count: int
    plan_sha256: str
    schema_version: int
    backend: str
    exact_validated_session_bridge_retained: bool
    exact_g6i10m_plan_retained: bool
    exact_g6e_inventory_retained: bool
    full_glob_dat_family_classified: bool
    supported_g6e_target_retained: bool
    every_family_root_word_bound: bool
    every_family_slot_root_read_only: bool
    every_family_slot_declared_gnu_relro: bool
    weak_undefined_zero_words_bound: bool
    selected_runtime_target_bound: bool
    selected_slot_root_read_only: bool
    selected_slot_declared_gnu_relro: bool
    terminal_pre_revalidation_observed: bool
    terminal_post_revalidation_observed: bool
    post_root_slot_immutability_bound: bool
    per_site_reachability_predecessor_bound: bool
    independent_rules_emitted: bool
    target_inference_performed: bool
    registry_coverage_complete: bool
    natural_history_bound: bool
    global_history_bound: bool
    runtime_history_bound: bool
    live_history_bound: bool
    gap_free_history: bool
    global_relocations_complete: bool
    ifunc_results_bound: bool
    irelative_results_bound: bool
    independent_indirect_rules_complete: bool
    boundary_reachability_complete: bool
    exact_span_parity_bound: bool
    complete_decoder_graph: bool
    confinement_complete: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _source: NonzeroAddendRipSlotMonitorPlan = field(repr=False, compare=False)
    _g6e: StaticIndirectRuleInventory = field(repr=False, compare=False)
    _source_states: tuple[bytes, bytes] = field(repr=False, compare=False)
    _state: bytes = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(self, token: object, source: NonzeroAddendRipSlotMonitorPlan,
                 g6e: StaticIndirectRuleInventory, components: tuple[object, ...],
                 states: tuple[bytes, bytes]) -> None:
        if token is not _TOKEN:
            raise TypeError("GlobDatRipSlotPlan is factory-minted")
        dispositions, words = components
        values: dict[str, object] = {
            "dispositions": dispositions, "words": words,
            "family_count": len(dispositions),
            "supported_count": sum(
                row.outcome == SUPPORTED_G6E_ORDINARY_TARGET
                for row in dispositions
            ),
            "unsupported_count": sum(row.outcome == G6E_UNSUPPORTED for row in dispositions),
            "lazy_sibling_count": EXPECTED_LAZY_SIBLING_COUNT,
            "plan_sha256": "", "schema_version": SCHEMA_VERSION,
            "backend": BACKEND, "non_authoritative": True,
            "_source": source, "_g6e": g6e, "_source_states": states,
        }
        for name in _TRUE_FLAGS:
            values[name] = True
        for name in _FALSE_FLAGS:
            values[name] = False
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "plan_sha256", _sha(self._unsigned_bytes()))
        state = self._state_bytes()
        object.__setattr__(self, "_state", state)
        object.__setattr__(self, "_witness", _retain(self, self._sources(), state))

    def _payload(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "counts": [self.family_count, self.supported_count,
                       self.unsupported_count, self.lazy_sibling_count],
            "dispositions": [row.canonical_payload() for row in self.dispositions],
            "flags": {name: getattr(self, name) for name in (*_TRUE_FLAGS, *_FALSE_FLAGS, "non_authoritative")},
            "plan_sha256": self.plan_sha256,
            "schema_version": self.schema_version,
            "words": [row.canonical_payload() for row in self.words],
        }

    def _unsigned_bytes(self) -> bytes:
        payload = self._payload()
        payload["plan_sha256"] = ""
        return _canonical(payload)

    def _state_bytes(self) -> bytes:
        return _canonical(self._payload())

    def _sources(self) -> tuple[object, ...]:
        return (self._source, self._g6e, self._source_states,
                self.dispositions, self.words, self.plan_sha256, self._state)

    def _fast_validate(self) -> bool:
        try:
            state = self._state_bytes()
        except (AttributeError, TypeError, ValueError):
            return False
        return bool(
            type(self) is GlobDatRipSlotPlan
            and _current(self, self._witness, self._sources(), state)
            and hmac.compare_digest(state, self._state)
            and self.plan_sha256 == _sha(self._unsigned_bytes())
            and (self.family_count, self.supported_count, self.unsupported_count,
                 self.lazy_sibling_count) == (5, 1, 4, 10)
            and all(getattr(self, name) is True for name in _TRUE_FLAGS)
            and all(getattr(self, name) is False for name in _FALSE_FLAGS)
            and self.non_authoritative is True
        )

    def canonical_bytes(self, deadline_monotonic: float | None = None) -> bytes:
        deadline = _deadline(deadline_monotonic)
        source_state = self._source.canonical_bytes(deadline)
        g6e_canonical_state = self._g6e.canonical_bytes(deadline)
        g6e_local_state = _g6e_local_state(self._g6e)
        retained = _retained_inventory(self._source._frontier)
        left = _derive(self._source, retained, self._g6e)
        right = _derive(self._source, self._source._inventory, self._g6e)
        state = self._state_bytes()
        if (
            source_state != self._source_states[0]
            or not (
                hmac.compare_digest(
                    g6e_canonical_state, self._source_states[1]
                )
                or hmac.compare_digest(
                    g6e_local_state, self._source_states[1]
                )
            )
            or left[0] != right[0]
            or _normalized_words(left[1], retained)
            != _normalized_words(right[1], self._source._inventory)
            or right != (self.dispositions, self.words)
            or not self._fast_validate()
        ):
            _fail("GLOB_DAT RIP-slot plan is stale or cross-spliced")
        return state

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("GlobDatRipSlotPlan cannot be serialized")


def _bind_glob_dat_rip_slot_plan_from_validated_g6i10m(
    source: NonzeroAddendRipSlotMonitorPlan,
    source_state: bytes,
    *,
    deadline_monotonic: float | None = None,
) -> GlobDatRipSlotPlan:
    """Mint immediately after the exact session bridge/G6I10M fast binder."""

    from .forward_edge_glob_dat_terminal import (
        GlobDatFrontierSessionBridge,
    )
    from .forward_edge_startup_singleton_rule import (
        StartupSingletonFrontierSessionBridge,
    )

    _deadline(deadline_monotonic)
    if type(source) is not NonzeroAddendRipSlotMonitorPlan or type(source_state) is not bytes:
        raise TypeError("validated G6I10M plan and state must have exact types")
    if (
        type(source._session_bridge) not in (
            NonzeroAddendFrontierSessionBridge,
            GlobDatFrontierSessionBridge,
            StartupSingletonFrontierSessionBridge,
        )
        or not source._fast_validate()
        or not hmac.compare_digest(source_state, source._state_bytes())
    ):
        _fail("validated G6I10M plan is stale or lacks its exact session bridge")
    retained = _retained_inventory(source._frontier)
    current = source._inventory
    if (
        type(retained) is not RuntimeResolverCandidateInventory
        or type(current) is not RuntimeResolverCandidateInventory
        or retained._source._source is not current._source._source
        or source._session_bridge._frontier is not source._frontier
        or source._session_bridge._terminal._inventory is not current
    ):
        _fail("G6I10M/G6E session identities differ")
    g6e = current._source._source
    g6e_state = _g6e_local_state(g6e)
    left = _derive(source, retained, g6e)
    right = _derive(source, current, g6e)
    if (
        left[0] != right[0]
        or _normalized_words(left[1], retained)
        != _normalized_words(right[1], current)
    ):
        _fail("GLOB_DAT run-A/run-B semantics differ")
    result = GlobDatRipSlotPlan(
        _TOKEN, source, g6e, right, (source_state, g6e_state)
    )
    if not result._fast_validate() or source._state_bytes() != source_state:
        _fail("GLOB_DAT plan source changed during immediate mint")
    return result


def bind_glob_dat_rip_slot_plan_with_canonical_bytes(
    source: NonzeroAddendRipSlotMonitorPlan,
    *,
    deadline_monotonic: float | None = None,
) -> tuple[GlobDatRipSlotPlan, bytes]:
    """Deep-bind G6I10O and return its final public publication snapshot."""

    from .forward_edge_glob_dat_terminal import (
        GlobDatFrontierSessionBridge,
    )
    from .forward_edge_startup_singleton_rule import (
        StartupSingletonFrontierSessionBridge,
    )

    deadline = _deadline(deadline_monotonic)
    if type(source) is not NonzeroAddendRipSlotMonitorPlan:
        raise TypeError("source must be one exact G6I10M plan")
    source_state = source.canonical_bytes(deadline)
    bridge = source._session_bridge
    if type(bridge) not in (
        NonzeroAddendFrontierSessionBridge,
        GlobDatFrontierSessionBridge,
        StartupSingletonFrontierSessionBridge,
    ):
        _fail("G6I10M plan lacks one exact validated session bridge")
    retained = _retained_inventory(source._frontier)
    current = source._inventory
    if (
        type(retained) is not RuntimeResolverCandidateInventory
        or type(current) is not RuntimeResolverCandidateInventory
        or type(retained._source._source) is not StaticIndirectRuleInventory
        or retained._source._source is not current._source._source
        or bridge._frontier is not source._frontier
        or bridge._terminal._inventory is not current
    ):
        _fail("G6I10M/G6E session identities differ")
    retained.canonical_bytes(deadline)
    current.canonical_bytes(deadline)
    g6e = current._source._source
    g6e_state = g6e.canonical_bytes(deadline)
    left = _derive(source, retained, g6e)
    right = _derive(source, current, g6e)
    if (
        left[0] != right[0]
        or _normalized_words(left[1], retained)
        != _normalized_words(right[1], current)
    ):
        _fail("GLOB_DAT run-A/run-B semantics differ")
    result = GlobDatRipSlotPlan(
        _TOKEN, source, g6e, right, (source_state, g6e_state)
    )
    publication = result.canonical_bytes(deadline)
    return result, publication


def bind_glob_dat_rip_slot_plan(
    source: NonzeroAddendRipSlotMonitorPlan,
    *,
    deadline_monotonic: float | None = None,
) -> GlobDatRipSlotPlan:
    """Deep-validate G6I10M and classify the exact GLOB_DAT RIP-slot family."""

    result, _publication = bind_glob_dat_rip_slot_plan_with_canonical_bytes(
        source,
        deadline_monotonic=deadline_monotonic,
    )
    return result


__all__ = [
    "BACKEND", "EXPECTED_FAMILY_COUNT", "EXPECTED_LAZY_SIBLING_COUNT",
    "EXPECTED_SUPPORTED_COUNT", "EXPECTED_UNSUPPORTED_COUNT", "G6E_UNSUPPORTED",
    "GlobDatRipSlotDisposition", "GlobDatRipSlotPlan", "GlobDatRipSlotPlanError",
    "GlobDatRootWord",
    "SCHEMA_VERSION", "SUPPORTED_G6E_ORDINARY_TARGET", "SUPPORTED_SITE",
    "SUPPORTED_SLOT", "SUPPORTED_TARGET", "bind_glob_dat_rip_slot_plan",
    "bind_glob_dat_rip_slot_plan_with_canonical_bytes",
]
