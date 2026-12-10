"""Terminal zero dispositions for the four weak GLOB_DAT jump slots.

The descriptor contains object-relative identities only.  A monitor plan is
minted against one current G6H root before the terminal run.  Evidence is
minted only after the same session supplies pre/post-kill-all reads and a
fresh G6I10O classification.  A zero word is a terminal disposition, never an
indirect rule and never evidence that its instruction is unreachable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import stat
import threading
import time
from typing import NoReturn
import weakref

from .forward_edge_control_relocations import HeldRelocationDisposition
from .forward_edge_glob_dat_rip_slot_plan import (
    G6E_UNSUPPORTED,
    GlobDatRipSlotPlan,
    GlobDatRootWord,
)
from .forward_edge_live_decoder import ObjectRelativeLocation
from .forward_edge_missing_operand_census import MissingOperandCensus
from .forward_edge_resolver_rip_frontier_provenance import (
    ResolverRipFrontierProvenanceInventory,
)
from .forward_edge_ordinary_plt_slot_immutability import (
    OrdinaryPltSlotImmutabilityEvidence,
)
from .forward_edge_ordinary_plt_slot_protection import OrdinaryPltSlotProtectionPlan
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
POLICY_BACKEND = "glob-dat-terminal-selector-x86_64-v1"
PLAN_BACKEND = "glob-dat-current-root-terminal-monitor-x86_64-v1"
EVIDENCE_BACKEND = "glob-dat-post-root-terminal-zero-x86_64-v1"
SESSION_BACKEND = "glob-dat-terminal-session-bridge-x86_64-v1"
FRONTIER_SESSION_BACKEND = "glob-dat-frontier-session-bridge-x86_64-v1"
POLICY_SHA256 = "5eb4ac77eb33c42c546c4c5c24beede6417a84ff41dff4960ffeeb907627abc3"
BOUND_TERMINAL_ZERO = "bound_terminal_zero"
EXPECTED_SLOT_COUNT = 4
MAX_POLICY_BYTES = 65_536
_UINT64_MAX = (1 << 64) - 1
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_POLICY_PATH = Path(__file__).with_name(
    "forward_edge_glob_dat_terminal_selector.json"
)
_PLAN_DOMAIN = b"c-models-glob-dat-terminal-plan-v1\0"
_EVIDENCE_DOMAIN = b"c-models-glob-dat-terminal-evidence-v1\0"
_POLICY_TOKEN = object()
_PLAN_TOKEN = object()
_EVIDENCE_TOKEN = object()
_SESSION_TOKEN = object()
_FRONTIER_SESSION_TOKEN = object()
_MINT_LOCK = threading.Lock()
_MINTS: dict[
    int, tuple[weakref.ReferenceType[object], object, tuple[object, ...], bytes]
] = {}


class GlobDatTerminalError(RuntimeError):
    """The exact weak-zero terminal contract failed closed."""


def _fail(message: str) -> NoReturn:
    raise GlobDatTerminalError(message)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _digest(value: object, label: str) -> str:
    if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
        _fail(f"{label} is malformed")
    return value


def _uint(value: object, label: str, *, positive: bool = False) -> int:
    if (
        type(value) is not int
        or value < (1 if positive else 0)
        or value > _UINT64_MAX
    ):
        _fail(f"{label} is not uint64")
    return value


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
        raise GlobDatTerminalError(
            "GLOB_DAT terminal state is not canonical JSON"
        ) from exc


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
        _fail("GLOB_DAT terminal deadline expired")
    return result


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
            _fail("GLOB_DAT terminal mint identity collided")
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


def _reject_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            _fail(f"GLOB_DAT selector has duplicate key {key!r}")
        result[key] = value
    return result


def _read_policy() -> tuple[bytes, tuple[int, ...]]:
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    if type(nofollow) is not int or nofollow == 0:
        _fail("GLOB_DAT selector no-follow support is unavailable")
    descriptor = -1
    try:
        descriptor = os.open(
            _POLICY_PATH,
            os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK | nofollow,
        )
        before = os.fstat(descriptor)
        identity = (
            before.st_dev, before.st_ino, before.st_mode, before.st_nlink,
            before.st_uid, before.st_gid, before.st_size, before.st_mtime_ns,
            before.st_ctime_ns,
        )
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1
            or not 0 < before.st_size <= MAX_POLICY_BYTES
        ):
            _fail("GLOB_DAT selector is not one bounded regular file")
        chunks: list[bytes] = []
        remaining = before.st_size
        while remaining:
            chunk = os.read(descriptor, min(remaining, 65_536))
            if not chunk:
                _fail("GLOB_DAT selector read ended early")
            chunks.append(chunk)
            remaining -= len(chunk)
        if os.read(descriptor, 1):
            _fail("GLOB_DAT selector grew during read")
        after = os.fstat(descriptor)
        after_identity = (
            after.st_dev, after.st_ino, after.st_mode, after.st_nlink,
            after.st_uid, after.st_gid, after.st_size, after.st_mtime_ns,
            after.st_ctime_ns,
        )
        if after_identity != identity:
            _fail("GLOB_DAT selector changed during descriptor read")
        return b"".join(chunks), identity
    except OSError as exc:
        raise GlobDatTerminalError(
            "GLOB_DAT selector cannot be opened safely"
        ) from exc
    finally:
        if descriptor >= 0:
            os.close(descriptor)


@dataclass(frozen=True, order=True, slots=True)
class GlobDatTerminalSelector:
    site: ObjectRelativeLocation
    slot_virtual_address: int
    relocation_sha256: str
    symbol_name: str

    def canonical_payload(self) -> dict[str, object]:
        if (
            type(self.site) is not ObjectRelativeLocation
            or _uint(self.slot_virtual_address, "selector slot", positive=True) <= 0
            or type(self.symbol_name) is not str
            or not self.symbol_name
        ):
            _fail("GLOB_DAT selector row is malformed")
        _digest(self.relocation_sha256, "selector relocation")
        return {
            "relocation_sha256": self.relocation_sha256,
            "site": self.site.canonical_payload(),
            "slot_virtual_address": self.slot_virtual_address,
            "symbol_name": self.symbol_name,
        }


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class GlobDatTerminalSelectorPolicy:
    selectors: tuple[GlobDatTerminalSelector, ...]
    policy_sha256: str
    schema_version: int
    backend: str
    _raw: bytes = field(repr=False, compare=False)
    _descriptor_identity: tuple[int, ...] = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        raw: bytes,
        descriptor_identity: tuple[int, ...],
        selectors: tuple[GlobDatTerminalSelector, ...],
    ) -> None:
        if token is not _POLICY_TOKEN:
            raise TypeError("GlobDatTerminalSelectorPolicy is loader-minted")
        object.__setattr__(self, "selectors", selectors)
        object.__setattr__(self, "policy_sha256", _sha(raw))
        object.__setattr__(self, "schema_version", SCHEMA_VERSION)
        object.__setattr__(self, "backend", POLICY_BACKEND)
        object.__setattr__(self, "_raw", raw)
        object.__setattr__(self, "_descriptor_identity", descriptor_identity)
        state = self._state_bytes()
        object.__setattr__(self, "_witness", _retain(self, self._sources(), state))

    def _sources(self) -> tuple[object, ...]:
        return (self.selectors, self._raw, self._descriptor_identity)

    def _state_bytes(self) -> bytes:
        return _canonical({
            "backend": self.backend,
            "policy_sha256": self.policy_sha256,
            "schema_version": self.schema_version,
            "selectors": [row.canonical_payload() for row in self.selectors],
        })

    def _fast_validate(self) -> bool:
        try:
            state = self._state_bytes()
        except (AttributeError, TypeError, ValueError):
            return False
        return bool(
            type(self) is GlobDatTerminalSelectorPolicy
            and _current(self, self._witness, self._sources(), state)
            and self.policy_sha256 == POLICY_SHA256 == _sha(self._raw)
            and self.schema_version == SCHEMA_VERSION
            and self.backend == POLICY_BACKEND
            and len(self.selectors) == EXPECTED_SLOT_COUNT
        )

    def canonical_bytes(self) -> bytes:
        raw, identity = _read_policy()
        if (
            not self._fast_validate()
            or not hmac.compare_digest(raw, self._raw)
            or identity != self._descriptor_identity
        ):
            _fail("GLOB_DAT selector policy is stale or replaced")
        return self._raw

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("GlobDatTerminalSelectorPolicy cannot be serialized")


def load_glob_dat_terminal_selector() -> GlobDatTerminalSelectorPolicy:
    raw, identity = _read_policy()
    if _sha(raw) != POLICY_SHA256:
        _fail("GLOB_DAT selector digest differs")
    try:
        payload = json.loads(
            raw.decode("ascii"), object_pairs_hook=_reject_pairs
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GlobDatTerminalError("GLOB_DAT selector is invalid JSON") from exc
    if (
        type(payload) is not dict
        or set(payload) != {"backend", "schema_version", "selectors"}
        or payload["backend"] != POLICY_BACKEND
        or payload["schema_version"] != SCHEMA_VERSION
        or type(payload["selectors"]) is not list
        or len(payload["selectors"]) != EXPECTED_SLOT_COUNT
    ):
        _fail("GLOB_DAT selector envelope differs")
    selectors: list[GlobDatTerminalSelector] = []
    for item in payload["selectors"]:
        if type(item) is not dict or set(item) != {
            "site", "slot_virtual_address", "relocation_sha256", "symbol_name"
        }:
            _fail("GLOB_DAT selector row shape differs")
        site = item["site"]
        if (
            type(site) is not list
            or len(site) != 2
            or any(type(value) is not int or value < 0 for value in site)
        ):
            _fail("GLOB_DAT selector site is malformed")
        selector = GlobDatTerminalSelector(
            ObjectRelativeLocation(site[0], site[1]),
            item["slot_virtual_address"],
            item["relocation_sha256"],
            item["symbol_name"],
        )
        selector.canonical_payload()
        selectors.append(selector)
    result = GlobDatTerminalSelectorPolicy(
        _POLICY_TOKEN, raw, identity, tuple(sorted(selectors))
    )
    if not result._fast_validate():
        _fail("GLOB_DAT selector policy mint failed")
    return result


@dataclass(frozen=True, order=True, slots=True)
class GlobDatTerminalMonitorWord:
    selector: GlobDatTerminalSelector
    runtime_address: int
    expected_value: int
    expected_value_sha256: str
    relocation_record_sha256: str
    mapping_start: int
    mapping_end: int
    pre_permissions: str
    declared_relro_start: int
    declared_relro_end: int

    def canonical_payload(self) -> list[object]:
        self.selector.canonical_payload()
        if (
            _uint(self.runtime_address, "monitor address", positive=True)
            > _UINT64_MAX - 7
            or self.expected_value != 0
            or self.expected_value_sha256 != _sha(bytes(8))
            or _uint(self.mapping_start, "monitor map start", positive=True)
            > self.runtime_address
            or _uint(self.mapping_end, "monitor map end", positive=True)
            < self.runtime_address + 8
            or self.pre_permissions != "r--p"
            or _uint(self.declared_relro_start, "RELRO start")
            > self.selector.slot_virtual_address
            or _uint(self.declared_relro_end, "RELRO end", positive=True)
            < self.selector.slot_virtual_address + 8
        ):
            _fail("GLOB_DAT terminal monitor word is malformed")
        _digest(self.relocation_record_sha256, "monitor relocation record")
        return [
            self.selector.canonical_payload(), self.runtime_address,
            self.expected_value, self.expected_value_sha256,
            self.relocation_record_sha256, self.mapping_start,
            self.mapping_end, self.pre_permissions,
            self.declared_relro_start, self.declared_relro_end,
        ]


def _root_map(
    address: int,
    held: RuntimeHeldObject,
    maps: tuple[RuntimeObjectMap, ...],
) -> RuntimeObjectMap:
    matches = tuple(
        row for row in maps
        if row.start <= address < address + 8 <= row.end
        and row.path == held.canonical_path
        and row.device == held.device
        and row.inode == held.inode
    )
    if len(matches) != 1 or matches[0].permissions != "r--p":
        _fail("GLOB_DAT zero word lacks one current read-only map")
    return matches[0]


def _complete_maps_prove_zero_unmapped(root: RuntimeObjectSeal) -> bool:
    """Derive the zero-address fact from the authenticated complete map census."""

    if type(root) is not RuntimeObjectSeal:
        return False
    root.canonical_bytes()
    maps = root.maps
    return bool(
        type(maps) is tuple
        and bool(maps)
        and all(type(row) is RuntimeObjectMap for row in maps)
        and all(
            left.end <= right.start
            for left, right in zip(maps, maps[1:])
        )
        and all(
            not (row.executable and row.start <= 0 < row.end)
            for row in maps
        )
    )


def _derive_words(
    policy: GlobDatTerminalSelectorPolicy,
    inventory: RuntimeResolverCandidateInventory,
    ordinary_plan: OrdinaryPltSlotProtectionPlan,
    *,
    validate_sources: bool,
) -> tuple[bytes, bytes, bytes, tuple[GlobDatTerminalMonitorWord, ...]]:
    if type(policy) is not GlobDatTerminalSelectorPolicy:
        raise TypeError("selector must be one exact GLOB_DAT policy")
    if type(inventory) is not RuntimeResolverCandidateInventory:
        raise TypeError("inventory must be one exact current G6H inventory")
    if type(ordinary_plan) is not OrdinaryPltSlotProtectionPlan:
        raise TypeError("ordinary_plan must be one exact terminal plan")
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
        or inventory.root_stopped_control_values_bound is not True
        or inventory.resolver_causality_bound is not False
        or inventory.slot_immutability_bound is not False
        or ordinary_plan.live_page_protection_observed is not False
        or ordinary_plan.post_root_slot_immutability_bound is not False
    ):
        _fail("GLOB_DAT monitor crossed current-root lineage")
    manifest = runtime._inputs.disposition
    relocations = {
        (row.object_index, row.destination): row for row in manifest.relocations
    }
    observed = {
        (row.object_index, row.destination): row for row in runtime.relocations
    }
    summaries = {row.object_index: row for row in manifest.objects}
    held = {row.object_index: row for row in root.held_objects}
    biases = dict(runtime.load_biases)
    rows: list[GlobDatTerminalMonitorWord] = []
    for selector in policy.selectors:
        key = (selector.site.object_index, selector.slot_virtual_address)
        relocation = relocations.get(key)
        runtime_row = observed.get(key)
        summary = summaries.get(selector.site.object_index)
        source = held.get(selector.site.object_index)
        source_bias = biases.get(selector.site.object_index)
        if (
            type(relocation) is not HeldRelocationDisposition
            or type(runtime_row) is not RuntimeRelocationWord
            or type(source) is not RuntimeHeldObject
            or summary is None
            or type(source_bias) is not int
            or relocation.relocation_sha256 != selector.relocation_sha256
            or relocation.symbol_name != selector.symbol_name
            or relocation.kind != 6
            or relocation.width != 8
            or relocation.encoding != "rela"
            or relocation.source_table != "rela"
            or relocation.addend != 0
            or relocation.symbol_kind != 0
            or relocation.symbol_bind != 2
            or relocation.symbol_version_name is not None
            or relocation.in_declared_gnu_relro is not True
            or relocation.control_class != "glob_dat"
            or relocation.disposition != "object_eager_declared_relro"
            or runtime_row.relocation_sha256 != selector.relocation_sha256
            or runtime_row.symbol_kind != 0
            or runtime_row.runtime_value != 0
            or runtime_row.value_sha256 != _sha(bytes(8))
            or runtime_row.control_target_required is not False
            or any(value is not None for value in (
                runtime_row.target_object_index,
                runtime_row.target_virtual_address,
                runtime_row.target_file_offset,
                runtime_row.target_window_size,
                runtime_row.target_window_sha256,
            ))
            or summary.declared_relro_start is None
            or summary.declared_relro_end is None
            or not summary.declared_relro_start <= selector.slot_virtual_address
            < selector.slot_virtual_address + 8 <= summary.declared_relro_end
            or source_bias > _UINT64_MAX - selector.slot_virtual_address
        ):
            _fail(
                "GLOB_DAT selector differs from current weak-zero root: "
                + _canonical({
                    "selector": selector.canonical_payload(),
                    "relocation": None if relocation is None else {
                        "addend": relocation.addend,
                        "bind": relocation.symbol_bind,
                        "bind_now": relocation.object_bind_now,
                        "class": relocation.control_class,
                        "disposition": relocation.disposition,
                        "encoding": relocation.encoding,
                        "kind": relocation.kind,
                        "relro": relocation.in_declared_gnu_relro,
                        "sha256": relocation.relocation_sha256,
                        "source_table": relocation.source_table,
                        "symbol": relocation.symbol_name,
                        "symbol_kind": relocation.symbol_kind,
                        "version": relocation.symbol_version_name,
                        "width": relocation.width,
                    },
                    "runtime": None if runtime_row is None else {
                        "address": runtime_row.runtime_address,
                        "control_target_required": (
                            runtime_row.control_target_required
                        ),
                        "sha256": runtime_row.relocation_sha256,
                        "symbol_kind": runtime_row.symbol_kind,
                        "target": [
                            runtime_row.target_object_index,
                            runtime_row.target_virtual_address,
                            runtime_row.target_file_offset,
                            runtime_row.target_window_size,
                            runtime_row.target_window_sha256,
                        ],
                        "value": runtime_row.runtime_value,
                        "value_sha256": runtime_row.value_sha256,
                    },
                }).decode("ascii")
            )
        address = source_bias + selector.slot_virtual_address
        if runtime_row.runtime_address != address:
            _fail("GLOB_DAT zero slot runtime address differs")
        mapping = _root_map(address, source, root.maps)
        if any(
            span.start <= address < address + 8 <= span.end
            for span in ordinary_plan.spans
        ):
            _fail("read-only GLOB_DAT zero word overlaps an mprotect span")
        rows.append(GlobDatTerminalMonitorWord(
            selector, address, 0, runtime_row.value_sha256,
            relocation.record_sha256, mapping.start, mapping.end,
            mapping.permissions, summary.declared_relro_start,
            summary.declared_relro_end,
        ))
    result = tuple(sorted(rows))
    if (
        len(result) != EXPECTED_SLOT_COUNT
        or len({row.selector.site for row in result}) != EXPECTED_SLOT_COUNT
        or len({row.runtime_address for row in result}) != EXPECTED_SLOT_COUNT
        or any(row.expected_value != 0 for row in result)
    ):
        _fail("GLOB_DAT terminal monitor count differs")
    return policy_state, inventory_state, ordinary_state, result


_PLAN_TRUE_FLAGS = (
    "current_root_lineage_bound", "every_selector_bound",
    "selected_weak_undefined_notype", "selected_slots_root_read_only",
    "selected_slots_declared_gnu_relro", "terminal_pre_revalidation_required",
    "terminal_post_revalidation_required",
    "complete_executable_map_inventory_bound", "address_zero_executable_absent",
)
_BROAD_FALSE_FLAGS = (
    "terminal_pre_revalidation_observed", "terminal_post_revalidation_observed",
    "post_root_slot_immutability_bound", "per_site_reachability_predecessor_bound",
    "independent_rules_emitted", "target_inference_performed",
    "registry_coverage_complete", "natural_history_bound",
    "global_history_bound", "runtime_history_bound", "live_history_bound",
    "gap_free_history", "global_relocations_complete", "ifunc_results_bound",
    "irelative_results_bound", "independent_indirect_rules_complete",
    "boundary_reachability_complete", "exact_span_parity_bound",
    "complete_decoder_graph", "confinement_complete", "verifier_authority",
    "rollout_authority", "test_evolution_authority",
)


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class GlobDatTerminalMonitorPlan:
    selector_policy_sha256: str
    resolver_inventory_sha256: str
    ordinary_protection_plan_sha256: str
    words: tuple[GlobDatTerminalMonitorWord, ...]
    slot_count: int
    extra_mprotect_call_count: int
    plan_sha256: str
    schema_version: int
    backend: str
    current_root_lineage_bound: bool
    every_selector_bound: bool
    selected_weak_undefined_notype: bool
    selected_slots_root_read_only: bool
    selected_slots_declared_gnu_relro: bool
    terminal_pre_revalidation_required: bool
    terminal_post_revalidation_required: bool
    complete_executable_map_inventory_bound: bool
    address_zero_executable_absent: bool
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
    _policy: GlobDatTerminalSelectorPolicy = field(repr=False, compare=False)
    _inventory: RuntimeResolverCandidateInventory = field(repr=False, compare=False)
    _ordinary_plan: OrdinaryPltSlotProtectionPlan = field(repr=False, compare=False)
    _source_states: tuple[bytes, bytes, bytes] = field(repr=False, compare=False)
    _state: bytes = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(self, token: object, policy: GlobDatTerminalSelectorPolicy,
                 inventory: RuntimeResolverCandidateInventory,
                 ordinary_plan: OrdinaryPltSlotProtectionPlan,
                 components: tuple[bytes, bytes, bytes,
                                   tuple[GlobDatTerminalMonitorWord, ...]]) -> None:
        if token is not _PLAN_TOKEN:
            raise TypeError("GlobDatTerminalMonitorPlan is factory-minted")
        policy_state, inventory_state, ordinary_state, words = components
        values: dict[str, object] = {
            "selector_policy_sha256": policy.policy_sha256,
            "resolver_inventory_sha256": _sha(inventory_state),
            "ordinary_protection_plan_sha256": ordinary_plan.plan_sha256,
            "words": words, "slot_count": len(words),
            "extra_mprotect_call_count": 0, "plan_sha256": "",
            "schema_version": SCHEMA_VERSION, "backend": PLAN_BACKEND,
            **{name: True for name in _PLAN_TRUE_FLAGS},
            **{name: False for name in _BROAD_FALSE_FLAGS},
            "non_authoritative": True, "_policy": policy,
            "_inventory": inventory, "_ordinary_plan": ordinary_plan,
            "_source_states": (policy_state, inventory_state, ordinary_state),
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self, "plan_sha256", _sha(_PLAN_DOMAIN + self._unsigned_bytes())
        )
        state = self._state_bytes()
        object.__setattr__(self, "_state", state)
        object.__setattr__(self, "_witness", _retain(self, self._sources(), state))

    def _payload(self, *, include_digest: bool) -> dict[str, object]:
        payload: dict[str, object] = {
            "backend": self.backend,
            "extra_mprotect_call_count": self.extra_mprotect_call_count,
            "flags": {name: getattr(self, name) for name in (
                *_PLAN_TRUE_FLAGS, *_BROAD_FALSE_FLAGS, "non_authoritative"
            )},
            "ordinary_protection_plan_sha256": self.ordinary_protection_plan_sha256,
            "resolver_inventory_sha256": self.resolver_inventory_sha256,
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
        return (self._policy, self._inventory, self._ordinary_plan, self.words,
                self._source_states, self.plan_sha256, self._state)

    def _fast_validate(self) -> bool:
        try:
            state = self._state_bytes()
        except (AttributeError, TypeError, ValueError):
            return False
        return bool(
            type(self) is GlobDatTerminalMonitorPlan
            and _current(self, self._witness, self._sources(), state)
            and hmac.compare_digest(state, self._state)
            and self.plan_sha256 == _sha(_PLAN_DOMAIN + self._unsigned_bytes())
            and self.slot_count == EXPECTED_SLOT_COUNT
            and self.extra_mprotect_call_count == 0
            and all(getattr(self, name) is True for name in _PLAN_TRUE_FLAGS)
            and all(getattr(self, name) is False for name in _BROAD_FALSE_FLAGS)
            and self.non_authoritative is True
        )

    def canonical_bytes(self) -> bytes:
        components = _derive_words(
            self._policy, self._inventory, self._ordinary_plan,
            validate_sources=True,
        )
        if (
            not self._fast_validate()
            or components[:3] != self._source_states
            or components[3] != self.words
            or not _complete_maps_prove_zero_unmapped(self._inventory._root_seal)
        ):
            _fail("GLOB_DAT terminal monitor plan is stale or forged")
        return self._state_bytes()

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("GlobDatTerminalMonitorPlan cannot be serialized")


def bind_glob_dat_terminal_monitor_plan(
    selector: GlobDatTerminalSelectorPolicy,
    runtime_resolver_inventory: RuntimeResolverCandidateInventory,
    ordinary_protection_plan: OrdinaryPltSlotProtectionPlan,
) -> GlobDatTerminalMonitorPlan:
    if not _complete_maps_prove_zero_unmapped(
        runtime_resolver_inventory._root_seal
    ):
        _fail("authenticated complete maps do not prove address zero unmapped")
    components = _derive_words(
        selector, runtime_resolver_inventory, ordinary_protection_plan,
        validate_sources=True,
    )
    result = GlobDatTerminalMonitorPlan(
        _PLAN_TOKEN, selector, runtime_resolver_inventory,
        ordinary_protection_plan, components,
    )
    if not result._fast_validate():
        _fail("GLOB_DAT terminal monitor plan mint failed")
    return result


@dataclass(frozen=True, order=True, slots=True)
class GlobDatTerminalObservation:
    """Zero read bound to a required pre-protection read-only map span.

    Later reads require one current ``r--p`` map to contain this entire span.
    Exact proc-map geometry may coalesce after attested adjacent ``mprotect``
    calls; shrinking or losing the original span fails closed.
    """

    ordinal: int
    runtime_address: int
    expected_value: int
    mapping_start: int
    mapping_end: int
    permissions: str
    session_sha256: str
    phase: str

    def canonical_payload(self) -> list[object]:
        if (
            _uint(self.ordinal, "terminal ordinal") < 0
            or _uint(self.runtime_address, "terminal address", positive=True)
            > _UINT64_MAX - 7
            or self.expected_value != 0
            or _uint(self.mapping_start, "terminal map start", positive=True)
            > self.runtime_address
            or _uint(self.mapping_end, "terminal map end", positive=True)
            < self.runtime_address + 8
            or self.permissions != "r--p"
            or self.phase not in {"pre", "post_kill_all"}
        ):
            _fail("GLOB_DAT terminal observation is malformed")
        _digest(self.session_sha256, "terminal session")
        return [
            self.ordinal, self.runtime_address, self.expected_value,
            self.mapping_start, self.mapping_end, self.permissions,
            self.session_sha256, self.phase,
        ]


@dataclass(frozen=True, order=True, slots=True)
class GlobDatTerminalDisposition:
    site: ObjectRelativeLocation
    slot_virtual_address: int
    outcome: str
    instruction_reachability_status: str
    instruction_reachable: bool
    executable_successor_count: int
    instruction_unreachable: bool
    indirect_rule_emitted: bool

    def canonical_payload(self) -> dict[str, object]:
        if (
            type(self.site) is not ObjectRelativeLocation
            or _uint(self.slot_virtual_address, "terminal disposition slot", positive=True) <= 0
            or self.outcome != BOUND_TERMINAL_ZERO
            or self.instruction_reachability_status != "unknown"
            or self.instruction_reachable is not False
            or self.executable_successor_count != 0
            or self.instruction_unreachable is not False
            or self.indirect_rule_emitted is not False
        ):
            _fail("GLOB_DAT terminal disposition is malformed")
        return {
            "executable_successor_count": self.executable_successor_count,
            "indirect_rule_emitted": self.indirect_rule_emitted,
            "instruction_reachability_status": self.instruction_reachability_status,
            "instruction_reachable": self.instruction_reachable,
            "instruction_unreachable": self.instruction_unreachable,
            "outcome": self.outcome,
            "site": self.site.canonical_payload(),
            "slot_virtual_address": self.slot_virtual_address,
        }


def _validate_observations(
    plan: GlobDatTerminalMonitorPlan,
    observations: tuple[GlobDatTerminalObservation, ...],
    *, phase: str, session_sha256: str,
) -> None:
    if (
        type(observations) is not tuple
        or len(observations) != EXPECTED_SLOT_COUNT
        or any(type(row) is not GlobDatTerminalObservation for row in observations)
        or tuple(row.ordinal for row in observations)
        != tuple(range(EXPECTED_SLOT_COUNT))
    ):
        _fail("GLOB_DAT terminal transcript is incomplete")
    for ordinal, (word, row) in enumerate(zip(plan.words, observations, strict=True)):
        row.canonical_payload()
        if (
            row.ordinal != ordinal
            or row.runtime_address != word.runtime_address
            or row.expected_value != word.expected_value
            or row.mapping_start != word.mapping_start
            or row.mapping_end != word.mapping_end
            or row.permissions != word.pre_permissions
            or row.session_sha256 != session_sha256
            or row.phase != phase
        ):
            _fail("GLOB_DAT terminal observation differs from its plan")


def _observation_state(
    rows: tuple[GlobDatTerminalObservation, ...],
    *,
    phase: str,
    session_sha256: str,
) -> bytes:
    if (
        type(rows) is not tuple
        or len(rows) != EXPECTED_SLOT_COUNT
        or any(type(row) is not GlobDatTerminalObservation for row in rows)
    ):
        _fail("GLOB_DAT session observations are incomplete")
    payload = []
    for ordinal, row in enumerate(rows):
        item = row.canonical_payload()
        if (
            row.ordinal != ordinal
            or row.phase != phase
            or row.session_sha256 != session_sha256
        ):
            _fail("GLOB_DAT session observation lineage differs")
        payload.append(item)
    return _canonical(payload)


def _census_inventory(census: MissingOperandCensus) -> RuntimeResolverCandidateInventory:
    try:
        inventory = (
            census._source._inventory._binding._source
            ._runtime_resolver_inventory
        )
    except AttributeError as exc:
        raise GlobDatTerminalError(
            "G6I10K census lacks its exact run-B G6H capability"
        ) from exc
    if type(inventory) is not RuntimeResolverCandidateInventory:
        _fail("G6I10K census retained an inexact run-B G6H capability")
    return inventory


def _census_root(census: MissingOperandCensus) -> object:
    try:
        return census._source._inventory._binding._source._boundary._root_seal
    except AttributeError as exc:
        raise GlobDatTerminalError(
            "G6I10K census lacks the held-session root seal"
        ) from exc


def _census_root_identity(census: MissingOperandCensus) -> tuple[int, int, int, int]:
    try:
        causality = census._source._inventory._binding._source
        result = (
            causality.tracee_pid,
            causality.root_entry_runtime_address,
            causality.root_rsp,
            causality.root_ssp,
        )
    except AttributeError as exc:
        raise GlobDatTerminalError(
            "G6I10K census lacks held-session root geometry"
        ) from exc
    if any(type(value) is not int or value <= 0 for value in result):
        _fail("G6I10K census retained malformed root geometry")
    return result


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class GlobDatTerminalSessionBridge:
    backend: str
    schema_version: int
    census_sha256: str
    monitor_sha256: str
    ordinary_sha256: str
    pre_observations_sha256: str
    post_observations_sha256: str
    session_sha256: str
    root_identity: tuple[int, int, int, int]
    executable_zero_unmapped: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _census: MissingOperandCensus = field(repr=False, compare=False)
    _inventory: RuntimeResolverCandidateInventory = field(repr=False, compare=False)
    _monitor: GlobDatTerminalMonitorPlan = field(repr=False, compare=False)
    _ordinary: OrdinaryPltSlotImmutabilityEvidence = field(repr=False, compare=False)
    _pre: tuple[GlobDatTerminalObservation, ...] = field(repr=False, compare=False)
    _post: tuple[GlobDatTerminalObservation, ...] = field(repr=False, compare=False)
    _source_states: tuple[bytes, bytes, bytes, bytes, bytes] = field(
        repr=False, compare=False
    )
    _state: bytes = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        census: MissingOperandCensus,
        inventory: RuntimeResolverCandidateInventory,
        monitor: GlobDatTerminalMonitorPlan,
        ordinary: OrdinaryPltSlotImmutabilityEvidence,
        pre: tuple[GlobDatTerminalObservation, ...],
        post: tuple[GlobDatTerminalObservation, ...],
        states: tuple[bytes, bytes, bytes, bytes, bytes],
    ) -> None:
        if token is not _SESSION_TOKEN:
            raise TypeError("GlobDatTerminalSessionBridge is factory-minted")
        values: dict[str, object] = {
            "backend": SESSION_BACKEND, "schema_version": SCHEMA_VERSION,
            "census_sha256": _sha(states[0]),
            "monitor_sha256": _sha(states[1]),
            "ordinary_sha256": _sha(states[2]),
            "pre_observations_sha256": _sha(states[3]),
            "post_observations_sha256": _sha(states[4]),
            "session_sha256": ordinary.session_sha256,
            "root_identity": (
                ordinary.root_tid, ordinary.root_rip,
                ordinary.root_rsp, ordinary.root_ssp,
            ),
            "executable_zero_unmapped": _complete_maps_prove_zero_unmapped(
                inventory._root_seal
            ),
            "verifier_authority": False, "rollout_authority": False,
            "test_evolution_authority": False, "non_authoritative": True,
            "_census": census, "_inventory": inventory,
            "_monitor": monitor, "_ordinary": ordinary,
            "_pre": pre, "_post": post, "_source_states": states,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        state = self._state_bytes()
        object.__setattr__(self, "_state", state)
        object.__setattr__(self, "_witness", _retain(self, self._sources(), state))

    def _payload(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "census_sha256": self.census_sha256,
            "executable_zero_unmapped": self.executable_zero_unmapped,
            "flags": {
                "non_authoritative": self.non_authoritative,
                "rollout_authority": self.rollout_authority,
                "test_evolution_authority": self.test_evolution_authority,
                "verifier_authority": self.verifier_authority,
            },
            "monitor_sha256": self.monitor_sha256,
            "ordinary_sha256": self.ordinary_sha256,
            "post_observations_sha256": self.post_observations_sha256,
            "pre_observations_sha256": self.pre_observations_sha256,
            "root_identity": list(self.root_identity),
            "schema_version": self.schema_version,
            "session_sha256": self.session_sha256,
        }

    def _state_bytes(self) -> bytes:
        return _canonical(self._payload())

    def _sources(self) -> tuple[object, ...]:
        return (
            self._census, self._inventory, self._monitor, self._ordinary,
            self._pre, self._post, self._source_states, self._state,
        )

    def _fast_validate(self) -> bool:
        try:
            state = self._state_bytes()
        except (AttributeError, TypeError, ValueError, GlobDatTerminalError):
            return False
        return bool(
            type(self) is GlobDatTerminalSessionBridge
            and _census_inventory(self._census) is self._inventory
            and self._monitor._inventory is self._inventory
            and self._ordinary._plan is self._monitor._ordinary_plan
            and self._inventory._root_seal is _census_root(self._census)
            and self.root_identity == _census_root_identity(self._census)
            and self.session_sha256 == self._ordinary.session_sha256
            and self.executable_zero_unmapped is True
            and _complete_maps_prove_zero_unmapped(self._inventory._root_seal)
            and _current(self, self._witness, self._sources(), state)
            and hmac.compare_digest(state, self._state)
            and self.verifier_authority is False
            and self.rollout_authority is False
            and self.test_evolution_authority is False
            and self.non_authoritative is True
        )

    def canonical_bytes(self, deadline_monotonic: float | None = None) -> bytes:
        deadline = _deadline(deadline_monotonic)
        states = (
            self._census.canonical_bytes(deadline),
            self._monitor.canonical_bytes(), self._ordinary.canonical_bytes(),
            _observation_state(
                self._pre, phase="pre", session_sha256=self.session_sha256
            ),
            _observation_state(
                self._post, phase="post_kill_all",
                session_sha256=self.session_sha256,
            ),
        )
        if (
            not self._fast_validate()
            or states != self._source_states
            or self._ordinary.root_state_restored is not True
            or self._ordinary.kill_all_filter_installed_last is not True
            or self._ordinary.post_root_slot_immutability_bound is not True
        ):
            _fail("GLOB_DAT terminal session bridge is stale or cross-spliced")
        return self._state_bytes()

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("GlobDatTerminalSessionBridge cannot be serialized")


def bind_glob_dat_terminal_session_bridge(
    census: MissingOperandCensus,
    monitor: GlobDatTerminalMonitorPlan,
    ordinary: OrdinaryPltSlotImmutabilityEvidence,
    pre_observations: tuple[GlobDatTerminalObservation, ...],
    post_observations: tuple[GlobDatTerminalObservation, ...],
    *,
    deadline_monotonic: float | None = None,
) -> GlobDatTerminalSessionBridge:
    deadline = _deadline(deadline_monotonic)
    if (
        type(census) is not MissingOperandCensus
        or type(monitor) is not GlobDatTerminalMonitorPlan
        or type(ordinary) is not OrdinaryPltSlotImmutabilityEvidence
    ):
        raise TypeError("GLOB_DAT session bridge requires exact source types")
    inventory = monitor._inventory
    if (
        inventory is not _census_inventory(census)
        or inventory._root_seal is not _census_root(census)
        or ordinary._plan is not monitor._ordinary_plan
        or (
            ordinary.root_tid, ordinary.root_rip,
            ordinary.root_rsp, ordinary.root_ssp,
        ) != _census_root_identity(census)
        or ordinary.root_state_restored is not True
        or ordinary.kill_all_filter_installed_last is not True
        or ordinary.post_root_slot_immutability_bound is not True
        or not _complete_maps_prove_zero_unmapped(inventory._root_seal)
    ):
        _fail("GLOB_DAT session bridge crossed held-session identity")
    _validate_observations(
        monitor, pre_observations, phase="pre",
        session_sha256=ordinary.session_sha256,
    )
    _validate_observations(
        monitor, post_observations, phase="post_kill_all",
        session_sha256=ordinary.session_sha256,
    )
    states = (
        census.canonical_bytes(deadline), monitor.canonical_bytes(),
        ordinary.canonical_bytes(),
        _observation_state(
            pre_observations, phase="pre",
            session_sha256=ordinary.session_sha256,
        ),
        _observation_state(
            post_observations, phase="post_kill_all",
            session_sha256=ordinary.session_sha256,
        ),
    )
    result = GlobDatTerminalSessionBridge(
        _SESSION_TOKEN, census, inventory, monitor, ordinary,
        pre_observations, post_observations, states,
    )
    if not result._fast_validate():
        _fail("GLOB_DAT terminal session bridge mint failed")
    return result


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class GlobDatFrontierSessionBridge:
    """Bind one G6I10L frontier to its exact GLOB terminal session."""

    backend: str
    schema_version: int
    terminal_bridge_sha256: str
    frontier_sha256: str
    session_sha256: str
    root_identity: tuple[int, int, int, int]
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _terminal: GlobDatTerminalSessionBridge = field(repr=False, compare=False)
    _frontier: ResolverRipFrontierProvenanceInventory = field(
        repr=False, compare=False
    )
    _source_states: tuple[bytes, bytes] = field(repr=False, compare=False)
    _state: bytes = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        terminal: GlobDatTerminalSessionBridge,
        frontier: ResolverRipFrontierProvenanceInventory,
        states: tuple[bytes, bytes],
    ) -> None:
        if token is not _FRONTIER_SESSION_TOKEN:
            raise TypeError("GLOB_DAT frontier session bridge is factory-minted")
        values: dict[str, object] = {
            "backend": FRONTIER_SESSION_BACKEND,
            "schema_version": SCHEMA_VERSION,
            "terminal_bridge_sha256": _sha(states[0]),
            "frontier_sha256": _sha(states[1]),
            "session_sha256": terminal.session_sha256,
            "root_identity": terminal.root_identity,
            "verifier_authority": False,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "non_authoritative": True,
            "_terminal": terminal,
            "_frontier": frontier,
            "_source_states": states,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        state = self._state_bytes()
        object.__setattr__(self, "_state", state)
        object.__setattr__(
            self, "_witness", _retain(self, self._sources(), state)
        )

    def _payload(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "flags": {
                "non_authoritative": self.non_authoritative,
                "rollout_authority": self.rollout_authority,
                "test_evolution_authority": self.test_evolution_authority,
                "verifier_authority": self.verifier_authority,
            },
            "frontier_sha256": self.frontier_sha256,
            "root_identity": list(self.root_identity),
            "schema_version": self.schema_version,
            "session_sha256": self.session_sha256,
            "terminal_bridge_sha256": self.terminal_bridge_sha256,
        }

    def _state_bytes(self) -> bytes:
        return _canonical(self._payload())

    def _sources(self) -> tuple[object, ...]:
        return self._terminal, self._frontier, self._source_states, self._state

    def _fast_validate(self) -> bool:
        try:
            state = self._state_bytes()
        except (AttributeError, TypeError, ValueError, GlobDatTerminalError):
            return False
        return bool(
            type(self) is GlobDatFrontierSessionBridge
            and self._frontier._current_census is self._terminal._census
            and self.session_sha256 == self._terminal.session_sha256
            and self.root_identity == self._terminal.root_identity
            and type(self._source_states) is tuple
            and len(self._source_states) == 2
            and all(type(item) is bytes and item for item in self._source_states)
            and self.terminal_bridge_sha256 == _sha(self._source_states[0])
            and self.frontier_sha256 == _sha(self._source_states[1])
            and _current(self, self._witness, self._sources(), state)
            and hmac.compare_digest(state, self._state)
            and self.verifier_authority is False
            and self.rollout_authority is False
            and self.test_evolution_authority is False
            and self.non_authoritative is True
            and self.schema_version == SCHEMA_VERSION
            and self.backend == FRONTIER_SESSION_BACKEND
        )

    def canonical_bytes(self, deadline_monotonic: float | None = None) -> bytes:
        deadline = _deadline(deadline_monotonic)
        states = (
            self._terminal.canonical_bytes(deadline),
            self._frontier.canonical_bytes(deadline),
        )
        state = self._state_bytes()
        if (
            not self._fast_validate()
            or not hmac.compare_digest(states[0], self._source_states[0])
            or not hmac.compare_digest(states[1], self._source_states[1])
        ):
            _fail("GLOB_DAT frontier session bridge is stale or cross-spliced")
        return state

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("GlobDatFrontierSessionBridge cannot be serialized")


def bind_glob_dat_frontier_session_bridge(
    terminal: GlobDatTerminalSessionBridge,
    frontier: ResolverRipFrontierProvenanceInventory,
    *,
    deadline_monotonic: float | None = None,
) -> GlobDatFrontierSessionBridge:
    """Bind the live GLOB terminal bridge to its exact G6I10L frontier."""

    deadline = _deadline(deadline_monotonic)
    if (
        type(terminal) is not GlobDatTerminalSessionBridge
        or type(frontier) is not ResolverRipFrontierProvenanceInventory
    ):
        raise TypeError("GLOB_DAT frontier bridge requires exact source types")
    if frontier._current_census is not terminal._census:
        _fail("GLOB_DAT frontier bridge crossed G6I10K identity")
    states = (
        terminal.canonical_bytes(deadline),
        frontier.canonical_bytes(deadline),
    )
    result = GlobDatFrontierSessionBridge(
        _FRONTIER_SESSION_TOKEN, terminal, frontier, states
    )
    if not result._fast_validate():
        _fail("GLOB_DAT frontier bridge mint failed")
    return result


def _join_glob_source(
    plan: GlobDatTerminalMonitorPlan,
    source: GlobDatRipSlotPlan,
) -> tuple[GlobDatTerminalDisposition, ...]:
    if (
        type(source) is not GlobDatRipSlotPlan
        or source._source._inventory is not plan._inventory
        or (source.family_count, source.supported_count, source.unsupported_count)
        != (5, 1, 4)
        or source.independent_rules_emitted is not False
        or source.target_inference_performed is not False
    ):
        _fail("GLOB_DAT terminal evidence crossed G6I10O lineage")
    dispositions = {row.site: row for row in source.dispositions}
    words = {row.site: row for row in source.words}
    results: list[GlobDatTerminalDisposition] = []
    for monitor in plan.words:
        selector = monitor.selector
        disposition = dispositions.get(selector.site)
        word = words.get(selector.site)
        if (
            disposition is None
            or type(word) is not GlobDatRootWord
            or disposition.outcome != G6E_UNSUPPORTED
            or disposition.terminator != "jump_indirect"
            or disposition.slot_virtual_address != selector.slot_virtual_address
            or disposition.relocation_sha256 != selector.relocation_sha256
            or disposition.target is not None
            or word.terminator != "jump_indirect"
            or word.slot_virtual_address != selector.slot_virtual_address
            or word.slot_runtime_address != monitor.runtime_address
            or word.relocation_sha256 != selector.relocation_sha256
            or word.relocation_record_sha256 != monitor.relocation_record_sha256
            or word.symbol_name != selector.symbol_name
            or word.symbol_kind != 0
            or word.symbol_bind != 2
            or word.runtime_value != 0
            or word.runtime_value_sha256 != monitor.expected_value_sha256
            or word.control_target_required is not False
            or word.target is not None
            or word.root_map_start != monitor.mapping_start
            or word.root_map_end != monitor.mapping_end
            or word.root_map_permissions != monitor.pre_permissions
            or word.declared_relro_start != monitor.declared_relro_start
            or word.declared_relro_end != monitor.declared_relro_end
        ):
            _fail("G6I10O weak-zero word differs from terminal monitor")
        results.append(GlobDatTerminalDisposition(
            selector.site, selector.slot_virtual_address, BOUND_TERMINAL_ZERO,
            "unknown", False, 0, False, False,
        ))
    result = tuple(sorted(results))
    if len(result) != EXPECTED_SLOT_COUNT:
        _fail("GLOB_DAT terminal disposition count differs")
    return result


_EVIDENCE_TRUE_FLAGS = (
    "exact_g6i10o_plan_retained", "terminal_pre_revalidation_observed",
    "terminal_post_revalidation_observed", "post_root_slot_immutability_bound",
    "complete_executable_map_inventory_bound", "address_zero_executable_absent",
    "kill_all_filter_installed_last", "terminal_zero_dispositions_bound",
    "post_root_read_only_map_contains_pre_span",
    "selected_executable_successor_count_zero",
)
_EVIDENCE_FALSE_FLAGS = tuple(
    name for name in _BROAD_FALSE_FLAGS
    if name not in {
        "terminal_pre_revalidation_observed",
        "terminal_post_revalidation_observed",
        "post_root_slot_immutability_bound",
    }
) + ("selected_instructions_reachable", "selected_instructions_unreachable")


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class GlobDatTerminalEvidence:
    monitor_plan_sha256: str
    source_g6i10o_plan_sha256: str
    ordinary_immutability_sha256: str
    session_sha256: str
    monitored_slot_count: int
    pre_observations: tuple[GlobDatTerminalObservation, ...]
    post_observations: tuple[GlobDatTerminalObservation, ...]
    dispositions: tuple[GlobDatTerminalDisposition, ...]
    result_sha256: str
    schema_version: int
    backend: str
    exact_g6i10o_plan_retained: bool
    terminal_pre_revalidation_observed: bool
    terminal_post_revalidation_observed: bool
    post_root_slot_immutability_bound: bool
    complete_executable_map_inventory_bound: bool
    address_zero_executable_absent: bool
    kill_all_filter_installed_last: bool
    terminal_zero_dispositions_bound: bool
    post_root_read_only_map_contains_pre_span: bool
    selected_instructions_reachable: bool
    selected_executable_successor_count_zero: bool
    selected_instructions_unreachable: bool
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
    _plan: GlobDatTerminalMonitorPlan = field(repr=False, compare=False)
    _source: GlobDatRipSlotPlan = field(repr=False, compare=False)
    _ordinary: OrdinaryPltSlotImmutabilityEvidence = field(repr=False, compare=False)
    _source_states: tuple[bytes, bytes, bytes] = field(repr=False, compare=False)
    _state: bytes = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(self, token: object, plan: GlobDatTerminalMonitorPlan,
                 source: GlobDatRipSlotPlan,
                 ordinary: OrdinaryPltSlotImmutabilityEvidence, *,
                 monitored_slot_count: int,
                 pre_observations: tuple[GlobDatTerminalObservation, ...],
                 post_observations: tuple[GlobDatTerminalObservation, ...],
                 dispositions: tuple[GlobDatTerminalDisposition, ...],
                 source_states: tuple[bytes, bytes, bytes]) -> None:
        if token is not _EVIDENCE_TOKEN:
            raise TypeError("GlobDatTerminalEvidence is factory-minted")
        values: dict[str, object] = {
            "monitor_plan_sha256": plan.plan_sha256,
            "source_g6i10o_plan_sha256": source.plan_sha256,
            "ordinary_immutability_sha256": ordinary.result_sha256,
            "session_sha256": ordinary.session_sha256,
            "monitored_slot_count": monitored_slot_count,
            "pre_observations": pre_observations,
            "post_observations": post_observations,
            "dispositions": dispositions, "result_sha256": "",
            "schema_version": SCHEMA_VERSION, "backend": EVIDENCE_BACKEND,
            **{name: True for name in _EVIDENCE_TRUE_FLAGS},
            **{name: False for name in _EVIDENCE_FALSE_FLAGS},
            "non_authoritative": True, "_plan": plan, "_source": source,
            "_ordinary": ordinary, "_source_states": source_states,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self, "result_sha256", _sha(_EVIDENCE_DOMAIN + self._unsigned_bytes())
        )
        state = self._state_bytes()
        object.__setattr__(self, "_state", state)
        object.__setattr__(self, "_witness", _retain(self, self._sources(), state))

    def _payload(self, *, include_digest: bool) -> dict[str, object]:
        payload: dict[str, object] = {
            "backend": self.backend,
            "dispositions": [row.canonical_payload() for row in self.dispositions],
            "flags": {name: getattr(self, name) for name in (
                *_EVIDENCE_TRUE_FLAGS, *_EVIDENCE_FALSE_FLAGS, "non_authoritative"
            )},
            "monitor_plan_sha256": self.monitor_plan_sha256,
            "monitored_slot_count": self.monitored_slot_count,
            "ordinary_immutability_sha256": self.ordinary_immutability_sha256,
            "post_observations": [row.canonical_payload() for row in self.post_observations],
            "pre_observations": [row.canonical_payload() for row in self.pre_observations],
            "schema_version": self.schema_version,
            "session_sha256": self.session_sha256,
            "source_g6i10o_plan_sha256": self.source_g6i10o_plan_sha256,
        }
        if include_digest:
            payload["result_sha256"] = self.result_sha256
        return payload

    def _unsigned_bytes(self) -> bytes:
        return _canonical(self._payload(include_digest=False))

    def _state_bytes(self) -> bytes:
        return _canonical(self._payload(include_digest=True))

    def _sources(self) -> tuple[object, ...]:
        return (self._plan, self._source, self._ordinary, self.pre_observations,
                self.post_observations, self.dispositions, self._source_states,
                self.result_sha256, self._state)

    def _fast_validate(self) -> bool:
        try:
            state = self._state_bytes()
        except (AttributeError, TypeError, ValueError):
            return False
        return bool(
            type(self) is GlobDatTerminalEvidence
            and _current(self, self._witness, self._sources(), state)
            and hmac.compare_digest(state, self._state)
            and self._plan._fast_validate()
            and self.monitored_slot_count == EXPECTED_SLOT_COUNT
            and self.result_sha256 == _sha(_EVIDENCE_DOMAIN + self._unsigned_bytes())
            and all(getattr(self, name) is True for name in _EVIDENCE_TRUE_FLAGS)
            and all(getattr(self, name) is False for name in _EVIDENCE_FALSE_FLAGS)
            and self.non_authoritative is True
        )

    def canonical_bytes(self) -> bytes:
        plan_state = self._plan.canonical_bytes()
        source_state = self._source.canonical_bytes()
        ordinary_state = self._ordinary.canonical_bytes()
        _validate_observations(
            self._plan, self.pre_observations, phase="pre",
            session_sha256=self.session_sha256,
        )
        _validate_observations(
            self._plan, self.post_observations, phase="post_kill_all",
            session_sha256=self.session_sha256,
        )
        if (
            _join_glob_source(self._plan, self._source) != self.dispositions
            or not self._fast_validate()
            or (plan_state, source_state, ordinary_state) != self._source_states
            or self._plan._ordinary_plan is not self._ordinary._plan
            or self._ordinary.root_state_restored is not True
            or self._ordinary.kill_all_filter_installed_last is not True
            or self._ordinary.post_root_slot_immutability_bound is not True
        ):
            _fail("GLOB_DAT terminal evidence is stale or forged")
        return self._state_bytes()

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("GlobDatTerminalEvidence cannot be serialized")


def _bind_validated(
    plan: GlobDatTerminalMonitorPlan,
    source: GlobDatRipSlotPlan,
    ordinary: OrdinaryPltSlotImmutabilityEvidence,
    *, monitored_slot_count: int,
    pre_observations: tuple[GlobDatTerminalObservation, ...],
    post_observations: tuple[GlobDatTerminalObservation, ...],
    source_states: tuple[bytes, bytes, bytes],
) -> GlobDatTerminalEvidence:
    if (
        type(plan) is not GlobDatTerminalMonitorPlan
        or type(source) is not GlobDatRipSlotPlan
        or type(ordinary) is not OrdinaryPltSlotImmutabilityEvidence
        or monitored_slot_count != EXPECTED_SLOT_COUNT
        or not plan._fast_validate()
        or not _complete_maps_prove_zero_unmapped(plan._inventory._root_seal)
    ):
        _fail("GLOB_DAT terminal binding inputs differ")
    _validate_observations(
        plan, pre_observations, phase="pre",
        session_sha256=ordinary.session_sha256,
    )
    _validate_observations(
        plan, post_observations, phase="post_kill_all",
        session_sha256=ordinary.session_sha256,
    )
    dispositions = _join_glob_source(plan, source)
    if (
        plan._ordinary_plan is not ordinary._plan
        or ordinary.root_state_restored is not True
        or ordinary.kill_all_filter_installed_last is not True
        or ordinary.post_root_slot_immutability_bound is not True
    ):
        _fail("GLOB_DAT terminal session lineage differs")
    result = GlobDatTerminalEvidence(
        _EVIDENCE_TOKEN, plan, source, ordinary,
        monitored_slot_count=monitored_slot_count,
        pre_observations=pre_observations,
        post_observations=post_observations,
        dispositions=dispositions, source_states=source_states,
    )
    if not result._fast_validate():
        _fail("GLOB_DAT terminal evidence mint failed")
    return result


def bind_glob_dat_terminal_evidence(
    plan: GlobDatTerminalMonitorPlan,
    source: GlobDatRipSlotPlan,
    ordinary: OrdinaryPltSlotImmutabilityEvidence,
    *, monitored_slot_count: int,
    pre_observations: tuple[GlobDatTerminalObservation, ...],
    post_observations: tuple[GlobDatTerminalObservation, ...],
) -> GlobDatTerminalEvidence:
    states = (
        plan.canonical_bytes(), source.canonical_bytes(), ordinary.canonical_bytes()
    )
    return _bind_validated(
        plan, source, ordinary, monitored_slot_count=monitored_slot_count,
        pre_observations=pre_observations, post_observations=post_observations,
        source_states=states,
    )


def _bind_from_validated_sources(
    plan: GlobDatTerminalMonitorPlan,
    source: GlobDatRipSlotPlan,
    ordinary: OrdinaryPltSlotImmutabilityEvidence,
    *, monitored_slot_count: int,
    pre_observations: tuple[GlobDatTerminalObservation, ...],
    post_observations: tuple[GlobDatTerminalObservation, ...],
    plan_state: bytes, glob_state: bytes, ordinary_state: bytes,
) -> GlobDatTerminalEvidence:
    if (
        type(plan_state) is not bytes
        or not hmac.compare_digest(plan_state, plan._state_bytes())
        or type(glob_state) is not bytes
        or not hmac.compare_digest(glob_state, source._state_bytes())
        or type(ordinary_state) is not bytes
        or not hmac.compare_digest(ordinary_state, ordinary.canonical_bytes())
    ):
        _fail("GLOB_DAT validated source bytes differ")
    return _bind_validated(
        plan, source, ordinary, monitored_slot_count=monitored_slot_count,
        pre_observations=pre_observations, post_observations=post_observations,
        source_states=(plan_state, glob_state, ordinary_state),
    )


__all__ = [
    "BOUND_TERMINAL_ZERO", "EVIDENCE_BACKEND", "EXPECTED_SLOT_COUNT",
    "FRONTIER_SESSION_BACKEND", "GlobDatFrontierSessionBridge",
    "GlobDatTerminalDisposition", "GlobDatTerminalError",
    "GlobDatTerminalEvidence", "GlobDatTerminalMonitorPlan",
    "GlobDatTerminalMonitorWord", "GlobDatTerminalObservation",
    "GlobDatTerminalSelector", "GlobDatTerminalSelectorPolicy",
    "PLAN_BACKEND", "POLICY_BACKEND", "POLICY_SHA256", "SCHEMA_VERSION",
    "bind_glob_dat_frontier_session_bridge",
    "bind_glob_dat_terminal_evidence", "bind_glob_dat_terminal_monitor_plan",
    "load_glob_dat_terminal_selector",
]
