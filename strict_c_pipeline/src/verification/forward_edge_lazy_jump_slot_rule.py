"""Current-root monitor plan for the ten G6I10R lazy JUMP_SLOT sites.

This planning layer joins the descriptor-held selector to the exact G6I10M
frontier and current runtime relocation state.  It proves that every selected
addend-zero application slot already lies on one G6I9A protection page and
therefore requires no additional ``mprotect`` call.  It does not observe the
transition or emit rules; those require later same-session terminal evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
import threading
from typing import NoReturn
import weakref

from .forward_edge_control_relocations import HeldRelocationDisposition
from .forward_edge_lazy_jump_slot_selector import (
    EXPECTED_PAGE_END,
    EXPECTED_PAGE_START,
    EXPECTED_SLOT_COUNT,
    LazyJumpSlotSelector,
    LazyJumpSlotSelectorPolicy,
)
from .forward_edge_live_decoder import ObjectRelativeLocation
from .forward_edge_nonzero_addend_rip_slot_plan import (
    NonzeroAddendRipSlotDisposition,
    NonzeroAddendRipSlotMonitorPlan,
    RELOCATION_PRESENT_UNSUPPORTED,
)
from .forward_edge_ordinary_plt_slot_protection import (
    OrdinaryPltSlotProtectionPlan,
)
from .forward_edge_runtime_object_bijection import (
    RuntimeHeldObject,
    RuntimeObjectMap,
    RuntimeObjectSeal,
)
from .forward_edge_runtime_relocations import (
    RuntimeRelocationState,
    RuntimeRelocationWord,
)
from .forward_edge_runtime_resolver_candidates import (
    RuntimeResolverCandidateInventory,
)


SCHEMA_VERSION = 1
PLAN_BACKEND = "lazy-jump-slot-current-root-terminal-monitor-x86_64-v1"
LIVE_PLAN_BACKEND = "lazy-jump-slot-live-terminal-monitor-x86_64-v1"
_PLAN_DOMAIN = b"c-models-lazy-jump-slot-terminal-plan-v1\0"
_LIVE_PLAN_DOMAIN = b"c-models-lazy-jump-slot-live-terminal-plan-v1\0"
_UINT64_MAX = (1 << 64) - 1
_TOKEN = object()
_MINT_LOCK = threading.Lock()
_MINTS: dict[
    int, tuple[weakref.ReferenceType[object], object, tuple[object, ...], bytes]
] = {}


class LazyJumpSlotRuleError(RuntimeError):
    """The G6I10R current-root monitor plan failed closed."""


def _fail(message: str) -> NoReturn:
    raise LazyJumpSlotRuleError(message)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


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
        raise LazyJumpSlotRuleError(
            "lazy JUMP_SLOT monitor plan is not canonical JSON"
        ) from exc


def _uint(value: object, label: str, *, positive: bool = False) -> int:
    if (
        type(value) is not int
        or value < (1 if positive else 0)
        or value > _UINT64_MAX
    ):
        _fail(f"{label} is not uint64")
    return value


def _digest(value: object, label: str) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        _fail(f"{label} is malformed")
    return value


def _retain(owner: object, sources: tuple[object, ...], state: bytes) -> object:
    witness = object()
    key = id(owner)

    def remove(reference: weakref.ReferenceType[object]) -> None:
        with _MINT_LOCK:
            current = _MINTS.get(key)
            if current is not None and current[0] is reference:
                _MINTS.pop(key, None)

    reference = weakref.ref(owner, remove)
    with _MINT_LOCK:
        prior = _MINTS.get(key)
        if prior is not None and prior[0]() is not None:
            _fail("lazy JUMP_SLOT monitor-plan mint identity collided")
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


def _containing_map(
    address: int,
    held: RuntimeHeldObject,
    maps: tuple[RuntimeObjectMap, ...],
    permissions: str,
) -> RuntimeObjectMap:
    matches = tuple(
        row
        for row in maps
        if row.start <= address < address + 8 <= row.end
        and row.path == held.canonical_path
        and row.device == held.device
        and row.inode == held.inode
    )
    if len(matches) != 1 or matches[0].permissions != permissions:
        _fail(
            "lazy JUMP_SLOT word lacks one exact current "
            + permissions
            + " map"
        )
    return matches[0]


def _target_is_executable(root: RuntimeObjectSeal, address: int) -> bool:
    if type(root) is not RuntimeObjectSeal:
        return False
    maps = root.maps
    return bool(
        type(maps) is tuple
        and bool(maps)
        and all(type(row) is RuntimeObjectMap for row in maps)
        and all(
            left.end <= right.start
            for left, right in zip(maps, maps[1:], strict=False)
        )
        and sum(
            row.executable and row.start <= address < row.end for row in maps
        )
        == 1
    )


@dataclass(frozen=True, order=True, slots=True)
class LazyJumpSlotMonitorWord:
    selector: LazyJumpSlotSelector
    runtime_address: int
    expected_value: int
    expected_value_sha256: str
    relocation_record_sha256: str
    target: ObjectRelativeLocation
    target_file_offset: int
    target_window_size: int
    target_window_sha256: str
    mapping_start: int
    mapping_end: int
    pre_permissions: str
    protection_start: int
    protection_end: int

    def canonical_payload(self) -> list[object]:
        selector = self.selector.canonical_payload()
        address = _uint(
            self.runtime_address,
            "lazy JUMP_SLOT monitor address",
            positive=True,
        )
        value = _uint(
            self.expected_value,
            "lazy JUMP_SLOT monitor expected value",
            positive=True,
        )
        if (
            address > _UINT64_MAX - 7
            or self.expected_value_sha256
            != _sha(value.to_bytes(8, "little"))
            or type(self.target) is not ObjectRelativeLocation
            or _uint(
                self.target_file_offset,
                "lazy JUMP_SLOT target file offset",
            )
            > _UINT64_MAX
            or not 0 < _uint(
                self.target_window_size,
                "lazy JUMP_SLOT target window size",
            )
            <= 64
            or _uint(
                self.mapping_start,
                "lazy JUMP_SLOT map start",
                positive=True,
            )
            > address
            or _uint(
                self.mapping_end,
                "lazy JUMP_SLOT map end",
                positive=True,
            )
            < address + 8
            or self.pre_permissions != "rw-p"
            or _uint(
                self.protection_start,
                "lazy JUMP_SLOT protection start",
                positive=True,
            )
            > address
            or _uint(
                self.protection_end,
                "lazy JUMP_SLOT protection end",
                positive=True,
            )
            < address + 8
        ):
            _fail("lazy JUMP_SLOT monitor word is malformed")
        return [
            selector,
            address,
            value,
            _digest(
                self.expected_value_sha256,
                "lazy JUMP_SLOT value digest",
            ),
            _digest(
                self.relocation_record_sha256,
                "lazy JUMP_SLOT relocation record",
            ),
            self.target.canonical_payload(),
            self.target_file_offset,
            self.target_window_size,
            _digest(
                self.target_window_sha256,
                "lazy JUMP_SLOT target window",
            ),
            self.mapping_start,
            self.mapping_end,
            self.pre_permissions,
            self.protection_start,
            self.protection_end,
        ]


def _derive_words(
    policy: LazyJumpSlotSelectorPolicy,
    g6i10m_plan: NonzeroAddendRipSlotMonitorPlan,
    ordinary_plan: OrdinaryPltSlotProtectionPlan,
    *,
    validate_sources: bool,
) -> tuple[
    bytes,
    bytes,
    bytes,
    tuple[LazyJumpSlotMonitorWord, ...],
]:
    if type(policy) is not LazyJumpSlotSelectorPolicy:
        raise TypeError("selector must be one exact lazy JUMP_SLOT policy")
    if type(g6i10m_plan) is not NonzeroAddendRipSlotMonitorPlan:
        raise TypeError("g6i10m_plan must be one exact G6I10M plan")
    if type(ordinary_plan) is not OrdinaryPltSlotProtectionPlan:
        raise TypeError("ordinary_plan must be one exact G6I9A plan")
    policy_state = policy.canonical_bytes()
    g6i10m_state = (
        g6i10m_plan.canonical_bytes()
        if validate_sources
        else g6i10m_plan._state_bytes()
    )
    ordinary_state = (
        ordinary_plan.canonical_bytes()
        if validate_sources
        else ordinary_plan._state_bytes()
    )
    inventory = g6i10m_plan._inventory
    if type(inventory) is not RuntimeResolverCandidateInventory:
        _fail("G6I10M lost its exact runtime resolver inventory")
    runtime = inventory._runtime
    root = inventory._root_seal
    if (
        type(runtime) is not RuntimeRelocationState
        or type(root) is not RuntimeObjectSeal
        or runtime._inputs.runtime_seal is not root
        or ordinary_plan._source._source._source is not inventory
        or g6i10m_plan.every_unresolved_site_classified is not True
        or g6i10m_plan.independent_rules_emitted is not False
        or g6i10m_plan.target_inference_performed is not False
        or ordinary_plan.live_page_protection_observed is not False
        or ordinary_plan.post_root_slot_immutability_bound is not False
    ):
        _fail("lazy JUMP_SLOT monitor crossed current-root lineage")
    manifest = runtime._inputs.disposition
    relocations = {
        (row.object_index, row.destination): row
        for row in manifest.relocations
    }
    observed = {
        (row.object_index, row.destination): row
        for row in runtime.relocations
    }
    dispositions = {
        (row.site, row.slot_virtual_address): row
        for row in g6i10m_plan.dispositions
    }
    held = {row.object_index: row for row in root.held_objects}
    biases = dict(runtime.load_biases)
    source_bias = biases.get(0)
    if type(source_bias) is not int:
        _fail("lazy JUMP_SLOT source load bias is absent")
    expected_page_start = source_bias + EXPECTED_PAGE_START
    expected_page_end = source_bias + EXPECTED_PAGE_END
    pages = tuple(
        page
        for page in ordinary_plan.pages
        if page.start == expected_page_start and page.end == expected_page_end
    )
    spans = tuple(
        span
        for span in ordinary_plan.spans
        if span.start <= expected_page_start
        and expected_page_end <= span.end
    )
    if len(pages) != 1 or len(spans) != 1:
        _fail(
            "lazy JUMP_SLOT page is not covered by one existing protection span"
        )
    protection = spans[0]
    source = held.get(0)
    if type(source) is not RuntimeHeldObject:
        _fail("lazy JUMP_SLOT source object is absent")
    rows: list[LazyJumpSlotMonitorWord] = []
    for selected in policy.selectors:
        key = (selected.site.object_index, selected.slot_virtual_address)
        relocation = relocations.get(key)
        runtime_row = observed.get(key)
        disposition = dispositions.get(
            (selected.site, selected.slot_virtual_address)
        )
        if (
            type(relocation) is not HeldRelocationDisposition
            or type(runtime_row) is not RuntimeRelocationWord
            or type(disposition) is not NonzeroAddendRipSlotDisposition
            or disposition.outcome != RELOCATION_PRESENT_UNSUPPORTED
            or disposition.terminator != "jump_indirect"
            or disposition.relocation_sha256 != selected.relocation_sha256
            or disposition.relocation_kind != 7
            or disposition.relocation_addend != 0
            or disposition.relocation_control_class != "jump_slot"
            or disposition.relocation_disposition != "object_lazy_writable"
            or relocation.relocation_sha256 != selected.relocation_sha256
            or relocation.kind != 7
            or relocation.width != 8
            or relocation.encoding != "rela"
            or relocation.source_table != "jmprel"
            or relocation.addend != 0
            or relocation.symbol_index <= 0
            or relocation.symbol_kind != 2
            or relocation.control_class != "jump_slot"
            or relocation.disposition != "object_lazy_writable"
            or relocation.in_declared_gnu_relro is not False
            or relocation.object_bind_now is not False
            or runtime_row.relocation_sha256 != selected.relocation_sha256
            or runtime_row.width != 8
            or runtime_row.control_class != "jump_slot"
            or runtime_row.symbol_kind != 2
            or runtime_row.control_target_required is not True
            or runtime_row.runtime_value <= 0
            or runtime_row.value_sha256
            != _sha(runtime_row.runtime_value.to_bytes(8, "little"))
            or type(runtime_row.target_object_index) is not int
            or type(runtime_row.target_virtual_address) is not int
            or type(runtime_row.target_file_offset) is not int
            or type(runtime_row.target_window_size) is not int
            or runtime_row.target_window_size <= 0
            or type(runtime_row.target_window_sha256) is not str
        ):
            _fail("lazy JUMP_SLOT selector differs from current relocation")
        address = source_bias + selected.slot_virtual_address
        target = ObjectRelativeLocation(
            runtime_row.target_object_index,
            runtime_row.target_virtual_address,
        )
        target_bias = biases.get(target.object_index)
        if (
            runtime_row.runtime_address != address
            or type(target_bias) is not int
            or target_bias > _UINT64_MAX - target.virtual_address
            or runtime_row.runtime_value
            != target_bias + target.virtual_address
            or not _target_is_executable(root, runtime_row.runtime_value)
        ):
            _fail("lazy JUMP_SLOT current runtime target differs")
        mapping = _containing_map(address, source, root.maps, "rw-p")
        if not (
            protection.start <= address
            < address + 8
            <= protection.end
            and protection.mapping_start <= address
            < address + 8
            <= protection.mapping_end
            and mapping.start == protection.mapping_start
            and mapping.end == protection.mapping_end
        ):
            _fail(
                "lazy JUMP_SLOT does not share the existing protection mapping"
            )
        rows.append(LazyJumpSlotMonitorWord(
            selected,
            address,
            runtime_row.runtime_value,
            runtime_row.value_sha256,
            relocation.record_sha256,
            target,
            runtime_row.target_file_offset,
            runtime_row.target_window_size,
            runtime_row.target_window_sha256,
            mapping.start,
            mapping.end,
            mapping.permissions,
            protection.start,
            protection.end,
        ))
    exact = tuple(sorted(rows))
    if (
        len(exact) != EXPECTED_SLOT_COUNT
        or len({row.selector.site for row in exact}) != EXPECTED_SLOT_COUNT
        or len({row.runtime_address for row in exact}) != EXPECTED_SLOT_COUNT
        or len({row.selector.relocation_sha256 for row in exact})
        != EXPECTED_SLOT_COUNT
        or any(row.expected_value <= 0 for row in exact)
    ):
        _fail("lazy JUMP_SLOT monitor-plan count differs")
    if validate_sources:
        post_policy_state = policy.canonical_bytes()
        post_g6i10m_state = g6i10m_plan.canonical_bytes()
        post_ordinary_state = ordinary_plan.canonical_bytes()
        if (
            not hmac.compare_digest(post_policy_state, policy_state)
            or not hmac.compare_digest(post_g6i10m_state, g6i10m_state)
            or not hmac.compare_digest(post_ordinary_state, ordinary_state)
        ):
            _fail("lazy JUMP_SLOT sources changed during derivation")
    return policy_state, g6i10m_state, ordinary_state, exact


def _derive_live_words(
    policy: LazyJumpSlotSelectorPolicy,
    inventory: RuntimeResolverCandidateInventory,
    ordinary_plan: OrdinaryPltSlotProtectionPlan,
    *,
    validate_sources: bool,
) -> tuple[
    bytes,
    bytes,
    bytes,
    tuple[LazyJumpSlotMonitorWord, ...],
]:
    """Derive the live sidecar without requiring the post-run G6I10M join."""

    if type(policy) is not LazyJumpSlotSelectorPolicy:
        raise TypeError("selector must be one exact lazy JUMP_SLOT policy")
    if type(inventory) is not RuntimeResolverCandidateInventory:
        raise TypeError("inventory must be one exact current G6H inventory")
    if type(ordinary_plan) is not OrdinaryPltSlotProtectionPlan:
        raise TypeError("ordinary_plan must be one exact G6I9A plan")
    policy_state = policy.canonical_bytes()
    inventory_state = (
        inventory.canonical_bytes()
        if validate_sources
        else inventory._canonical_bytes_without_source_revalidation(None)
    )
    ordinary_state = ordinary_plan.canonical_bytes()
    runtime = inventory._runtime
    root = inventory._root_seal
    if (
        type(runtime) is not RuntimeRelocationState
        or type(root) is not RuntimeObjectSeal
        or runtime._inputs.runtime_seal is not root
        or ordinary_plan._source._source._source is not inventory
        or ordinary_plan.live_page_protection_observed is not False
        or ordinary_plan.post_root_slot_immutability_bound is not False
    ):
        _fail("lazy JUMP_SLOT live monitor crossed current-root lineage")
    manifest = runtime._inputs.disposition
    relocations = {
        (row.object_index, row.destination): row
        for row in manifest.relocations
    }
    observed = {
        (row.object_index, row.destination): row
        for row in runtime.relocations
    }
    held = {row.object_index: row for row in root.held_objects}
    biases = dict(runtime.load_biases)
    source_bias = biases.get(0)
    if type(source_bias) is not int:
        _fail("lazy JUMP_SLOT live source load bias is absent")
    expected_page_start = source_bias + EXPECTED_PAGE_START
    expected_page_end = source_bias + EXPECTED_PAGE_END
    pages = tuple(
        page
        for page in ordinary_plan.pages
        if page.start == expected_page_start and page.end == expected_page_end
    )
    spans = tuple(
        span
        for span in ordinary_plan.spans
        if span.start <= expected_page_start
        and expected_page_end <= span.end
    )
    if len(pages) != 1 or len(spans) != 1:
        _fail("lazy JUMP_SLOT live page lacks one existing protection span")
    protection = spans[0]
    source = held.get(0)
    if type(source) is not RuntimeHeldObject:
        _fail("lazy JUMP_SLOT live source object is absent")
    rows: list[LazyJumpSlotMonitorWord] = []
    for selected in policy.selectors:
        key = (selected.site.object_index, selected.slot_virtual_address)
        relocation = relocations.get(key)
        runtime_row = observed.get(key)
        if (
            type(relocation) is not HeldRelocationDisposition
            or type(runtime_row) is not RuntimeRelocationWord
            or relocation.relocation_sha256 != selected.relocation_sha256
            or relocation.kind != 7
            or relocation.width != 8
            or relocation.encoding != "rela"
            or relocation.source_table != "jmprel"
            or relocation.addend != 0
            or relocation.symbol_index <= 0
            or relocation.symbol_kind != 2
            or relocation.control_class != "jump_slot"
            or relocation.disposition != "object_lazy_writable"
            or relocation.in_declared_gnu_relro is not False
            or relocation.object_bind_now is not False
            or runtime_row.relocation_sha256 != selected.relocation_sha256
            or runtime_row.width != 8
            or runtime_row.control_class != "jump_slot"
            or runtime_row.symbol_kind != 2
            or runtime_row.control_target_required is not True
            or runtime_row.runtime_value <= 0
            or runtime_row.value_sha256
            != _sha(runtime_row.runtime_value.to_bytes(8, "little"))
            or type(runtime_row.target_object_index) is not int
            or type(runtime_row.target_virtual_address) is not int
            or type(runtime_row.target_file_offset) is not int
            or type(runtime_row.target_window_size) is not int
            or runtime_row.target_window_size <= 0
            or type(runtime_row.target_window_sha256) is not str
        ):
            _fail("lazy JUMP_SLOT live selector differs from relocation")
        address = source_bias + selected.slot_virtual_address
        target = ObjectRelativeLocation(
            runtime_row.target_object_index,
            runtime_row.target_virtual_address,
        )
        target_bias = biases.get(target.object_index)
        if (
            runtime_row.runtime_address != address
            or type(target_bias) is not int
            or target_bias > _UINT64_MAX - target.virtual_address
            or runtime_row.runtime_value != target_bias + target.virtual_address
            or not _target_is_executable(root, runtime_row.runtime_value)
        ):
            _fail("lazy JUMP_SLOT live runtime target differs")
        mapping = _containing_map(address, source, root.maps, "rw-p")
        if not (
            protection.start <= address < address + 8 <= protection.end
            and protection.mapping_start <= address
            < address + 8
            <= protection.mapping_end
            and mapping.start == protection.mapping_start
            and mapping.end == protection.mapping_end
        ):
            _fail("lazy JUMP_SLOT live word lacks existing protection")
        rows.append(
            LazyJumpSlotMonitorWord(
                selected,
                address,
                runtime_row.runtime_value,
                runtime_row.value_sha256,
                relocation.record_sha256,
                target,
                runtime_row.target_file_offset,
                runtime_row.target_window_size,
                runtime_row.target_window_sha256,
                mapping.start,
                mapping.end,
                mapping.permissions,
                protection.start,
                protection.end,
            )
        )
    exact = tuple(sorted(rows))
    if (
        len(exact) != EXPECTED_SLOT_COUNT
        or len({row.selector.site for row in exact}) != EXPECTED_SLOT_COUNT
        or len({row.runtime_address for row in exact}) != EXPECTED_SLOT_COUNT
        or len({row.selector.relocation_sha256 for row in exact})
        != EXPECTED_SLOT_COUNT
    ):
        _fail("lazy JUMP_SLOT live monitor count differs")
    if validate_sources:
        if (
            not hmac.compare_digest(policy.canonical_bytes(), policy_state)
            or not hmac.compare_digest(
                inventory.canonical_bytes(), inventory_state
            )
            or not hmac.compare_digest(
                ordinary_plan.canonical_bytes(), ordinary_state
            )
        ):
            _fail("lazy JUMP_SLOT live sources changed during derivation")
    return policy_state, inventory_state, ordinary_state, exact


_TRUE_FLAGS = (
    "exact_g6i10m_lineage_retained",
    "every_selector_bound",
    "selected_addend_zero_jump_slots",
    "selected_object_lazy_writable",
    "selected_current_targets_bound",
    "selected_target_executable_mapped",
    "selected_page_in_existing_protection_plan",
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
    "runtime_history_bound",
    "live_history_bound",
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
class LazyJumpSlotMonitorPlan:
    selector_policy_sha256: str
    g6i10m_plan_sha256: str
    ordinary_protection_plan_sha256: str
    words: tuple[LazyJumpSlotMonitorWord, ...]
    slot_count: int
    existing_mprotect_call_count: int
    extra_mprotect_call_count: int
    plan_sha256: str
    schema_version: int
    backend: str
    exact_g6i10m_lineage_retained: bool
    every_selector_bound: bool
    selected_addend_zero_jump_slots: bool
    selected_object_lazy_writable: bool
    selected_current_targets_bound: bool
    selected_target_executable_mapped: bool
    selected_page_in_existing_protection_plan: bool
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
    runtime_history_bound: bool
    live_history_bound: bool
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
    _policy: LazyJumpSlotSelectorPolicy = field(repr=False, compare=False)
    _g6i10m_plan: NonzeroAddendRipSlotMonitorPlan = field(
        repr=False,
        compare=False,
    )
    _ordinary_plan: OrdinaryPltSlotProtectionPlan = field(
        repr=False,
        compare=False,
    )
    _source_states: tuple[bytes, bytes, bytes] = field(
        repr=False,
        compare=False,
    )
    _state: bytes = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        policy: LazyJumpSlotSelectorPolicy,
        g6i10m_plan: NonzeroAddendRipSlotMonitorPlan,
        ordinary_plan: OrdinaryPltSlotProtectionPlan,
        components: tuple[
            bytes,
            bytes,
            bytes,
            tuple[LazyJumpSlotMonitorWord, ...],
        ],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("LazyJumpSlotMonitorPlan is factory-minted")
        policy_state, g6i10m_state, ordinary_state, words = components
        values: dict[str, object] = {
            "selector_policy_sha256": policy.policy_sha256,
            "g6i10m_plan_sha256": g6i10m_plan.plan_sha256,
            "ordinary_protection_plan_sha256": ordinary_plan.plan_sha256,
            "words": words,
            "slot_count": len(words),
            "existing_mprotect_call_count": ordinary_plan.mprotect_call_count,
            "extra_mprotect_call_count": 0,
            "plan_sha256": "",
            "schema_version": SCHEMA_VERSION,
            "backend": PLAN_BACKEND,
            **{name: True for name in _TRUE_FLAGS},
            **{name: False for name in _FALSE_FLAGS},
            "non_authoritative": True,
            "_policy": policy,
            "_g6i10m_plan": g6i10m_plan,
            "_ordinary_plan": ordinary_plan,
            "_source_states": (
                policy_state,
                g6i10m_state,
                ordinary_state,
            ),
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "plan_sha256",
            _sha(_PLAN_DOMAIN + self._unsigned_bytes()),
        )
        state = self._state_bytes()
        object.__setattr__(self, "_state", state)
        object.__setattr__(
            self,
            "_witness",
            _retain(self, self._sources(), state),
        )

    def _payload(self, *, include_digest: bool) -> dict[str, object]:
        payload: dict[str, object] = {
            "backend": self.backend,
            "existing_mprotect_call_count": self.existing_mprotect_call_count,
            "extra_mprotect_call_count": self.extra_mprotect_call_count,
            "flags": {
                name: getattr(self, name)
                for name in (*_TRUE_FLAGS, *_FALSE_FLAGS, "non_authoritative")
            },
            "g6i10m_plan_sha256": self.g6i10m_plan_sha256,
            "ordinary_protection_plan_sha256": (
                self.ordinary_protection_plan_sha256
            ),
            "schema_version": self.schema_version,
            "selector_policy_sha256": self.selector_policy_sha256,
            "slot_count": self.slot_count,
            "words": [row.canonical_payload() for row in self.words],
        }
        if include_digest:
            payload["plan_sha256"] = self.plan_sha256
        return payload

    def _unsigned_bytes(self) -> bytes:
        return _canonical(self._payload(include_digest=False))

    def _state_bytes(self) -> bytes:
        return _canonical(self._payload(include_digest=True))

    def _sources(self) -> tuple[object, ...]:
        return (
            self._policy,
            self._g6i10m_plan,
            self._ordinary_plan,
            self.words,
            self._source_states,
            self.plan_sha256,
            self._state,
        )

    def _fast_validate(self) -> bool:
        try:
            state = self._state_bytes()
        except (AttributeError, TypeError, ValueError):
            return False
        return bool(
            type(self) is LazyJumpSlotMonitorPlan
            and _current(self, self._witness, self._sources(), state)
            and hmac.compare_digest(state, self._state)
            and self.plan_sha256
            == _sha(_PLAN_DOMAIN + self._unsigned_bytes())
            and self.slot_count == EXPECTED_SLOT_COUNT
            and self.existing_mprotect_call_count
            == self._ordinary_plan.mprotect_call_count
            and self.extra_mprotect_call_count == 0
            and all(getattr(self, name) is True for name in _TRUE_FLAGS)
            and all(getattr(self, name) is False for name in _FALSE_FLAGS)
            and self.non_authoritative is True
        )

    def canonical_bytes(self) -> bytes:
        components = _derive_words(
            self._policy,
            self._g6i10m_plan,
            self._ordinary_plan,
            validate_sources=True,
        )
        if (
            not self._fast_validate()
            or components[:3] != self._source_states
            or components[3] != self.words
        ):
            _fail("lazy JUMP_SLOT monitor plan is stale or forged")
        return self._state_bytes()

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("LazyJumpSlotMonitorPlan cannot be serialized")


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class LazyJumpSlotLiveMonitorPlan:
    """Current-session monitor input, later joined to exact post-run G6I10M."""

    selector_policy_sha256: str
    runtime_resolver_inventory_sha256: str
    ordinary_protection_plan_sha256: str
    words: tuple[LazyJumpSlotMonitorWord, ...]
    slot_count: int
    existing_mprotect_call_count: int
    extra_mprotect_call_count: int
    plan_sha256: str
    schema_version: int
    backend: str
    current_runtime_targets_bound: bool
    selected_page_in_existing_protection_plan: bool
    terminal_evidence_bound: bool
    independent_rules_emitted: bool
    target_inference_performed: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _policy: LazyJumpSlotSelectorPolicy = field(repr=False, compare=False)
    _inventory: RuntimeResolverCandidateInventory = field(
        repr=False, compare=False
    )
    _ordinary_plan: OrdinaryPltSlotProtectionPlan = field(
        repr=False, compare=False
    )
    _source_states: tuple[bytes, bytes, bytes] = field(
        repr=False, compare=False
    )
    _state: bytes = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        policy: LazyJumpSlotSelectorPolicy,
        inventory: RuntimeResolverCandidateInventory,
        ordinary_plan: OrdinaryPltSlotProtectionPlan,
        components: tuple[
            bytes,
            bytes,
            bytes,
            tuple[LazyJumpSlotMonitorWord, ...],
        ],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("LazyJumpSlotLiveMonitorPlan is factory-minted")
        policy_state, inventory_state, ordinary_state, words = components
        values: dict[str, object] = {
            "selector_policy_sha256": policy.policy_sha256,
            "runtime_resolver_inventory_sha256": (
                _sha(inventory_state)
            ),
            "ordinary_protection_plan_sha256": ordinary_plan.plan_sha256,
            "words": words,
            "slot_count": len(words),
            "existing_mprotect_call_count": ordinary_plan.mprotect_call_count,
            "extra_mprotect_call_count": 0,
            "plan_sha256": "",
            "schema_version": SCHEMA_VERSION,
            "backend": LIVE_PLAN_BACKEND,
            "current_runtime_targets_bound": True,
            "selected_page_in_existing_protection_plan": True,
            "terminal_evidence_bound": False,
            "independent_rules_emitted": False,
            "target_inference_performed": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "non_authoritative": True,
            "_policy": policy,
            "_inventory": inventory,
            "_ordinary_plan": ordinary_plan,
            "_source_states": (
                policy_state,
                inventory_state,
                ordinary_state,
            ),
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "plan_sha256",
            _sha(_LIVE_PLAN_DOMAIN + self._unsigned_bytes()),
        )
        state = self._state_bytes()
        object.__setattr__(self, "_state", state)
        object.__setattr__(
            self, "_witness", _retain(self, self._sources(), state)
        )

    def _payload(self, *, include_digest: bool) -> dict[str, object]:
        payload: dict[str, object] = {
            "backend": self.backend,
            "existing_mprotect_call_count": self.existing_mprotect_call_count,
            "extra_mprotect_call_count": self.extra_mprotect_call_count,
            "flags": {
                "current_runtime_targets_bound": (
                    self.current_runtime_targets_bound
                ),
                "selected_page_in_existing_protection_plan": (
                    self.selected_page_in_existing_protection_plan
                ),
                "terminal_evidence_bound": self.terminal_evidence_bound,
                "independent_rules_emitted": self.independent_rules_emitted,
                "target_inference_performed": self.target_inference_performed,
                "verifier_authority": self.verifier_authority,
                "rollout_authority": self.rollout_authority,
                "test_evolution_authority": self.test_evolution_authority,
                "non_authoritative": self.non_authoritative,
            },
            "ordinary_protection_plan_sha256": (
                self.ordinary_protection_plan_sha256
            ),
            "runtime_resolver_inventory_sha256": (
                self.runtime_resolver_inventory_sha256
            ),
            "schema_version": self.schema_version,
            "selector_policy_sha256": self.selector_policy_sha256,
            "slot_count": self.slot_count,
            "words": [row.canonical_payload() for row in self.words],
        }
        if include_digest:
            payload["plan_sha256"] = self.plan_sha256
        return payload

    def _unsigned_bytes(self) -> bytes:
        return _canonical(self._payload(include_digest=False))

    def _state_bytes(self) -> bytes:
        return _canonical(self._payload(include_digest=True))

    def _sources(self) -> tuple[object, ...]:
        return (
            self._policy,
            self._inventory,
            self._ordinary_plan,
            self.words,
            self._source_states,
            self.plan_sha256,
            self._state,
        )

    def _fast_validate(self) -> bool:
        try:
            state = self._state_bytes()
        except (AttributeError, TypeError, ValueError):
            return False
        return bool(
            type(self) is LazyJumpSlotLiveMonitorPlan
            and _current(self, self._witness, self._sources(), state)
            and hmac.compare_digest(state, self._state)
            and self.plan_sha256
            == _sha(_LIVE_PLAN_DOMAIN + self._unsigned_bytes())
            and self.slot_count == EXPECTED_SLOT_COUNT
            and self.existing_mprotect_call_count
            == self._ordinary_plan.mprotect_call_count
            and self.extra_mprotect_call_count == 0
            and self.current_runtime_targets_bound is True
            and self.selected_page_in_existing_protection_plan is True
            and self.terminal_evidence_bound is False
            and self.independent_rules_emitted is False
            and self.target_inference_performed is False
            and self.verifier_authority is False
            and self.rollout_authority is False
            and self.test_evolution_authority is False
            and self.non_authoritative is True
        )

    def canonical_bytes(self) -> bytes:
        components = _derive_live_words(
            self._policy,
            self._inventory,
            self._ordinary_plan,
            validate_sources=True,
        )
        if (
            not self._fast_validate()
            or components[:3] != self._source_states
            or components[3] != self.words
        ):
            _fail("lazy JUMP_SLOT live monitor plan is stale or forged")
        return self._state_bytes()

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("LazyJumpSlotLiveMonitorPlan cannot be serialized")


def bind_lazy_jump_slot_monitor_plan(
    selector: LazyJumpSlotSelectorPolicy,
    g6i10m_plan: NonzeroAddendRipSlotMonitorPlan,
    ordinary_protection_plan: OrdinaryPltSlotProtectionPlan,
) -> LazyJumpSlotMonitorPlan:
    components = _derive_words(
        selector,
        g6i10m_plan,
        ordinary_protection_plan,
        validate_sources=True,
    )
    result = LazyJumpSlotMonitorPlan(
        _TOKEN,
        selector,
        g6i10m_plan,
        ordinary_protection_plan,
        components,
    )
    if not result._fast_validate():
        _fail("lazy JUMP_SLOT monitor-plan mint failed")
    return result


def _bind_lazy_jump_slot_monitor_plan_from_validated_sources(
    selector: LazyJumpSlotSelectorPolicy,
    g6i10m_plan: NonzeroAddendRipSlotMonitorPlan,
    ordinary_protection_plan: OrdinaryPltSlotProtectionPlan,
    *,
    g6i10m_state: bytes,
    ordinary_protection_state: bytes,
) -> tuple[LazyJumpSlotMonitorPlan, bytes]:
    """Mint immediately from exact source snapshots validated by one audit."""

    if (
        type(selector) is not LazyJumpSlotSelectorPolicy
        or type(g6i10m_plan) is not NonzeroAddendRipSlotMonitorPlan
        or type(ordinary_protection_plan) is not OrdinaryPltSlotProtectionPlan
        or type(g6i10m_state) is not bytes
        or type(ordinary_protection_state) is not bytes
    ):
        raise TypeError(
            "validated lazy JUMP_SLOT planning sources have wrong exact types"
        )
    if (
        not selector._fast_validate()
        or not g6i10m_plan._fast_validate()
        or not hmac.compare_digest(
            g6i10m_state,
            g6i10m_plan._state_bytes(),
        )
        or not hmac.compare_digest(
            ordinary_protection_state,
            ordinary_protection_plan._state_bytes(),
        )
    ):
        _fail("validated lazy JUMP_SLOT planning source bytes differ")
    components = _derive_words(
        selector,
        g6i10m_plan,
        ordinary_protection_plan,
        validate_sources=False,
    )
    if (
        not hmac.compare_digest(components[1], g6i10m_state)
        or not hmac.compare_digest(
            components[2],
            ordinary_protection_state,
        )
    ):
        _fail("validated lazy JUMP_SLOT planning states changed")
    result = LazyJumpSlotMonitorPlan(
        _TOKEN,
        selector,
        g6i10m_plan,
        ordinary_protection_plan,
        components,
    )
    publication = result._state_bytes()
    if (
        not result._fast_validate()
        or not hmac.compare_digest(publication, result._state)
        or not hmac.compare_digest(
            g6i10m_state,
            g6i10m_plan._state_bytes(),
        )
        or not hmac.compare_digest(
            ordinary_protection_state,
            ordinary_protection_plan._state_bytes(),
        )
    ):
        _fail("validated lazy JUMP_SLOT monitor-plan mint failed")
    return result, publication


def bind_lazy_jump_slot_live_monitor_plan(
    selector: LazyJumpSlotSelectorPolicy,
    inventory: RuntimeResolverCandidateInventory,
    ordinary_protection_plan: OrdinaryPltSlotProtectionPlan,
) -> LazyJumpSlotLiveMonitorPlan:
    components = _derive_live_words(
        selector,
        inventory,
        ordinary_protection_plan,
        validate_sources=True,
    )
    result = LazyJumpSlotLiveMonitorPlan(
        _TOKEN,
        selector,
        inventory,
        ordinary_protection_plan,
        components,
    )
    if not result._fast_validate():
        _fail("lazy JUMP_SLOT live monitor-plan mint failed")
    return result


__all__ = [
    "LIVE_PLAN_BACKEND",
    "LazyJumpSlotLiveMonitorPlan",
    "LazyJumpSlotMonitorPlan",
    "LazyJumpSlotMonitorWord",
    "LazyJumpSlotRuleError",
    "PLAN_BACKEND",
    "SCHEMA_VERSION",
    "bind_lazy_jump_slot_live_monitor_plan",
    "bind_lazy_jump_slot_monitor_plan",
]
