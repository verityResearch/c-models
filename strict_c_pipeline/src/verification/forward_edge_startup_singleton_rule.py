"""Exact one-slot terminal evidence and rule for the startup singleton.

The descriptor contains object-relative identities only.  A monitor plan is
minted against one current G6H root before the terminal run.  Evidence is
minted only after the same session supplies pre/post-kill-all reads.  A fresh
G6I10O join may then emit exactly one local startup singleton rule.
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
    GlobDatRipSlotPlan,
    GlobDatRootWord,
    SUPPORTED_G6E_ORDINARY_TARGET,
    SUPPORTED_SITE,
    SUPPORTED_SLOT,
    SUPPORTED_TARGET,
)
from .forward_edge_live_decoder import (
    IndirectSiteRule,
    ObjectRelativeLocation,
    derive_indirect_site_authority_pin,
)
from .forward_edge_missing_operand_census import MissingOperandCensus
from .forward_edge_ordered_startup import (
    OrderedStartupPolicy,
    PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_POLICY_SHA256,
    PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_PROFILE_NAME,
)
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
POLICY_BACKEND = "startup-singleton-terminal-selector-x86_64-v1"
PLAN_BACKEND = "startup-singleton-current-root-terminal-monitor-x86_64-v1"
EVIDENCE_BACKEND = "startup-singleton-post-root-rule-x86_64-v1"
SESSION_BACKEND = "startup-singleton-terminal-session-bridge-x86_64-v1"
FRONTIER_SESSION_BACKEND = "startup-singleton-frontier-session-bridge-x86_64-v1"
POLICY_SHA256 = "9a7136170297bab7f3793e8ac9525dbd02532f12d81241aea96c73de1a8c6f44"
BOUND_STARTUP_SINGLETON = "bound_startup_singleton"
EXPECTED_SLOT_COUNT = 1
MAX_POLICY_BYTES = 65_536
_UINT64_MAX = (1 << 64) - 1
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_POLICY_PATH = Path(__file__).with_name(
    "forward_edge_startup_singleton_selector.json"
)
_PLAN_DOMAIN = b"c-models-startup-singleton-terminal-plan-v1\0"
_EVIDENCE_DOMAIN = b"c-models-startup-singleton-terminal-evidence-v1\0"
_POLICY_TOKEN = object()
_PLAN_TOKEN = object()
_EVIDENCE_TOKEN = object()
_SESSION_TOKEN = object()
_FRONTIER_SESSION_TOKEN = object()
_MINT_LOCK = threading.Lock()
_MINTS: dict[
    int, tuple[weakref.ReferenceType[object], object, tuple[object, ...], bytes]
] = {}


class StartupSingletonError(RuntimeError):
    """The exact startup-singleton terminal contract failed closed."""


def _fail(message: str) -> NoReturn:
    raise StartupSingletonError(message)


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
        raise StartupSingletonError(
            "startup singleton terminal state is not canonical JSON"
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
        _fail("startup singleton terminal deadline expired")
    return result


def _check(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        _fail("startup singleton terminal deadline expired")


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
            _fail("startup singleton terminal mint identity collided")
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
            _fail(f"startup singleton selector has duplicate key {key!r}")
        result[key] = value
    return result


def _read_policy() -> tuple[bytes, tuple[int, ...]]:
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    if type(nofollow) is not int or nofollow == 0:
        _fail("startup singleton selector no-follow support is unavailable")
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
            _fail("startup singleton selector is not one bounded regular file")
        chunks: list[bytes] = []
        remaining = before.st_size
        while remaining:
            chunk = os.read(descriptor, min(remaining, 65_536))
            if not chunk:
                _fail("startup singleton selector read ended early")
            chunks.append(chunk)
            remaining -= len(chunk)
        if os.read(descriptor, 1):
            _fail("startup singleton selector grew during read")
        after = os.fstat(descriptor)
        after_identity = (
            after.st_dev, after.st_ino, after.st_mode, after.st_nlink,
            after.st_uid, after.st_gid, after.st_size, after.st_mtime_ns,
            after.st_ctime_ns,
        )
        if after_identity != identity:
            _fail("startup singleton selector changed during descriptor read")
        return b"".join(chunks), identity
    except OSError as exc:
        raise StartupSingletonError(
            "startup singleton selector cannot be opened safely"
        ) from exc
    finally:
        if descriptor >= 0:
            os.close(descriptor)


@dataclass(frozen=True, order=True, slots=True)
class StartupSingletonSelector:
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
            _fail("startup singleton selector row is malformed")
        _digest(self.relocation_sha256, "selector relocation")
        return {
            "relocation_sha256": self.relocation_sha256,
            "site": self.site.canonical_payload(),
            "slot_virtual_address": self.slot_virtual_address,
            "symbol_name": self.symbol_name,
        }


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class StartupSingletonSelectorPolicy:
    selectors: tuple[StartupSingletonSelector, ...]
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
        selectors: tuple[StartupSingletonSelector, ...],
    ) -> None:
        if token is not _POLICY_TOKEN:
            raise TypeError("StartupSingletonSelectorPolicy is loader-minted")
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
            type(self) is StartupSingletonSelectorPolicy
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
            _fail("startup singleton selector policy is stale or replaced")
        return self._raw

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("StartupSingletonSelectorPolicy cannot be serialized")


def load_startup_singleton_selector() -> StartupSingletonSelectorPolicy:
    raw, identity = _read_policy()
    if _sha(raw) != POLICY_SHA256:
        _fail("startup singleton selector digest differs")
    try:
        payload = json.loads(
            raw.decode("ascii"), object_pairs_hook=_reject_pairs
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise StartupSingletonError("startup singleton selector is invalid JSON") from exc
    if (
        type(payload) is not dict
        or set(payload) != {"backend", "schema_version", "selectors"}
        or payload["backend"] != POLICY_BACKEND
        or payload["schema_version"] != SCHEMA_VERSION
        or type(payload["selectors"]) is not list
        or len(payload["selectors"]) != EXPECTED_SLOT_COUNT
    ):
        _fail("startup singleton selector envelope differs")
    selectors: list[StartupSingletonSelector] = []
    for item in payload["selectors"]:
        if type(item) is not dict or set(item) != {
            "site", "slot_virtual_address", "relocation_sha256", "symbol_name"
        }:
            _fail("startup singleton selector row shape differs")
        site = item["site"]
        if (
            type(site) is not list
            or len(site) != 2
            or any(type(value) is not int or value < 0 for value in site)
        ):
            _fail("startup singleton selector site is malformed")
        selector = StartupSingletonSelector(
            ObjectRelativeLocation(site[0], site[1]),
            item["slot_virtual_address"],
            item["relocation_sha256"],
            item["symbol_name"],
        )
        selector.canonical_payload()
        selectors.append(selector)
    result = StartupSingletonSelectorPolicy(
        _POLICY_TOKEN, raw, identity, tuple(sorted(selectors))
    )
    if not result._fast_validate():
        _fail("startup singleton selector policy mint failed")
    return result


@dataclass(frozen=True, order=True, slots=True)
class StartupSingletonMonitorWord:
    selector: StartupSingletonSelector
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
            or _uint(self.expected_value, "monitor expected value", positive=True) <= 0
            or self.expected_value_sha256
            != _sha(self.expected_value.to_bytes(8, "little"))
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
            _fail("startup singleton terminal monitor word is malformed")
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
        _fail("startup singleton word lacks one current read-only map")
    return matches[0]


def _target_is_executable(root: RuntimeObjectSeal, address: int) -> bool:
    """Require the observed target in one authenticated executable map."""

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
        and sum(row.executable and row.start <= address < row.end for row in maps) == 1
    )


def _derive_words(
    policy: StartupSingletonSelectorPolicy,
    inventory: RuntimeResolverCandidateInventory,
    ordinary_plan: OrdinaryPltSlotProtectionPlan,
    *,
    validate_sources: bool,
) -> tuple[bytes, bytes, bytes, tuple[StartupSingletonMonitorWord, ...]]:
    if type(policy) is not StartupSingletonSelectorPolicy:
        raise TypeError("selector must be one exact startup singleton policy")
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
        _fail("startup singleton monitor crossed current-root lineage")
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
    rows: list[StartupSingletonMonitorWord] = []
    for selector in policy.selectors:
        key = (selector.site.object_index, selector.slot_virtual_address)
        relocation = relocations.get(key)
        runtime_row = observed.get(key)
        summary = summaries.get(selector.site.object_index)
        source = held.get(selector.site.object_index)
        source_bias = biases.get(selector.site.object_index)
        target_bias = biases.get(SUPPORTED_TARGET.object_index)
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
            or selector.site != SUPPORTED_SITE
            or selector.slot_virtual_address != SUPPORTED_SLOT
            or relocation.symbol_kind != 2
            or relocation.symbol_bind != 1
            or relocation.symbol_version_name != "GLIBC_2.34"
            or relocation.in_declared_gnu_relro is not True
            or relocation.control_class != "glob_dat"
            or relocation.disposition != "object_eager_declared_relro"
            or runtime_row.relocation_sha256 != selector.relocation_sha256
            or runtime_row.symbol_kind != 2
            or runtime_row.runtime_value <= 0
            or runtime_row.value_sha256
            != _sha(runtime_row.runtime_value.to_bytes(8, "little"))
            or runtime_row.control_target_required is not True
            or runtime_row.target_object_index != SUPPORTED_TARGET.object_index
            or runtime_row.target_virtual_address != SUPPORTED_TARGET.virtual_address
            or type(runtime_row.target_file_offset) is not int
            or type(runtime_row.target_window_size) is not int
            or runtime_row.target_window_size <= 0
            or type(runtime_row.target_window_sha256) is not str
            or summary.declared_relro_start is None
            or summary.declared_relro_end is None
            or not summary.declared_relro_start <= selector.slot_virtual_address
            < selector.slot_virtual_address + 8 <= summary.declared_relro_end
            or source_bias > _UINT64_MAX - selector.slot_virtual_address
            or type(target_bias) is not int
            or target_bias > _UINT64_MAX - SUPPORTED_TARGET.virtual_address
            or runtime_row.runtime_value
            != target_bias + SUPPORTED_TARGET.virtual_address
            or not _target_is_executable(root, runtime_row.runtime_value)
        ):
            _fail(
                "startup singleton selector differs from current root target: "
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
            _fail("startup singleton slot runtime address differs")
        mapping = _root_map(address, source, root.maps)
        if any(
            span.start <= address < address + 8 <= span.end
            for span in ordinary_plan.spans
        ):
            _fail("read-only startup singleton word overlaps an mprotect span")
        rows.append(StartupSingletonMonitorWord(
            selector, address, runtime_row.runtime_value, runtime_row.value_sha256,
            relocation.record_sha256, mapping.start, mapping.end,
            mapping.permissions, summary.declared_relro_start,
            summary.declared_relro_end,
        ))
    result = tuple(sorted(rows))
    if (
        len(result) != EXPECTED_SLOT_COUNT
        or len({row.selector.site for row in result}) != EXPECTED_SLOT_COUNT
        or len({row.runtime_address for row in result}) != EXPECTED_SLOT_COUNT
        or any(row.expected_value <= 0 for row in result)
    ):
        _fail("startup singleton terminal monitor count differs")
    return policy_state, inventory_state, ordinary_state, result


_PLAN_TRUE_FLAGS = (
    "current_root_lineage_bound", "every_selector_bound",
    "selected_strong_ordinary_function", "selected_slots_root_read_only",
    "selected_slots_declared_gnu_relro", "terminal_pre_revalidation_required",
    "terminal_post_revalidation_required", "selected_target_executable_mapped",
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
class StartupSingletonMonitorPlan:
    selector_policy_sha256: str
    resolver_inventory_sha256: str
    ordinary_protection_plan_sha256: str
    words: tuple[StartupSingletonMonitorWord, ...]
    slot_count: int
    extra_mprotect_call_count: int
    plan_sha256: str
    schema_version: int
    backend: str
    current_root_lineage_bound: bool
    every_selector_bound: bool
    selected_strong_ordinary_function: bool
    selected_slots_root_read_only: bool
    selected_slots_declared_gnu_relro: bool
    terminal_pre_revalidation_required: bool
    terminal_post_revalidation_required: bool
    selected_target_executable_mapped: bool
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
    _policy: StartupSingletonSelectorPolicy = field(repr=False, compare=False)
    _inventory: RuntimeResolverCandidateInventory = field(repr=False, compare=False)
    _ordinary_plan: OrdinaryPltSlotProtectionPlan = field(repr=False, compare=False)
    _source_states: tuple[bytes, bytes, bytes] = field(repr=False, compare=False)
    _state: bytes = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(self, token: object, policy: StartupSingletonSelectorPolicy,
                 inventory: RuntimeResolverCandidateInventory,
                 ordinary_plan: OrdinaryPltSlotProtectionPlan,
                 components: tuple[bytes, bytes, bytes,
                                   tuple[StartupSingletonMonitorWord, ...]]) -> None:
        if token is not _PLAN_TOKEN:
            raise TypeError("StartupSingletonMonitorPlan is factory-minted")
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
            type(self) is StartupSingletonMonitorPlan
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
            or not _target_is_executable(
                self._inventory._root_seal, self.words[0].expected_value
            )
        ):
            _fail("startup singleton terminal monitor plan is stale or forged")
        return self._state_bytes()

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("StartupSingletonMonitorPlan cannot be serialized")


def bind_startup_singleton_monitor_plan(
    selector: StartupSingletonSelectorPolicy,
    runtime_resolver_inventory: RuntimeResolverCandidateInventory,
    ordinary_protection_plan: OrdinaryPltSlotProtectionPlan,
) -> StartupSingletonMonitorPlan:
    components = _derive_words(
        selector, runtime_resolver_inventory, ordinary_protection_plan,
        validate_sources=True,
    )
    result = StartupSingletonMonitorPlan(
        _PLAN_TOKEN, selector, runtime_resolver_inventory,
        ordinary_protection_plan, components,
    )
    if not result._fast_validate():
        _fail("startup singleton terminal monitor plan mint failed")
    return result


@dataclass(frozen=True, order=True, slots=True)
class StartupSingletonObservation:
    """Target read bound to a required pre-protection read-only map span.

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
            or _uint(self.expected_value, "terminal expected value", positive=True) <= 0
            or _uint(self.mapping_start, "terminal map start", positive=True)
            > self.runtime_address
            or _uint(self.mapping_end, "terminal map end", positive=True)
            < self.runtime_address + 8
            or self.permissions != "r--p"
            or self.phase not in {"pre", "post_kill_all"}
        ):
            _fail("startup singleton terminal observation is malformed")
        _digest(self.session_sha256, "terminal session")
        return [
            self.ordinal, self.runtime_address, self.expected_value,
            self.mapping_start, self.mapping_end, self.permissions,
            self.session_sha256, self.phase,
        ]


def _validate_observations(
    plan: StartupSingletonMonitorPlan,
    observations: tuple[StartupSingletonObservation, ...],
    *, phase: str, session_sha256: str,
) -> None:
    if (
        type(observations) is not tuple
        or len(observations) != EXPECTED_SLOT_COUNT
        or any(type(row) is not StartupSingletonObservation for row in observations)
        or tuple(row.ordinal for row in observations)
        != tuple(range(EXPECTED_SLOT_COUNT))
    ):
        _fail("startup singleton terminal transcript is incomplete")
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
            _fail("startup singleton terminal observation differs from its plan")


def _observation_state(
    rows: tuple[StartupSingletonObservation, ...],
    *,
    phase: str,
    session_sha256: str,
) -> bytes:
    if (
        type(rows) is not tuple
        or len(rows) != EXPECTED_SLOT_COUNT
        or any(type(row) is not StartupSingletonObservation for row in rows)
    ):
        _fail("startup singleton session observations are incomplete")
    payload = []
    for ordinal, row in enumerate(rows):
        item = row.canonical_payload()
        if (
            row.ordinal != ordinal
            or row.phase != phase
            or row.session_sha256 != session_sha256
        ):
            _fail("startup singleton session observation lineage differs")
        payload.append(item)
    return _canonical(payload)


def _census_inventory(census: MissingOperandCensus) -> RuntimeResolverCandidateInventory:
    try:
        inventory = (
            census._source._inventory._binding._source
            ._runtime_resolver_inventory
        )
    except AttributeError as exc:
        raise StartupSingletonError(
            "G6I10K census lacks its exact run-B G6H capability"
        ) from exc
    if type(inventory) is not RuntimeResolverCandidateInventory:
        _fail("G6I10K census retained an inexact run-B G6H capability")
    return inventory


def _census_root(census: MissingOperandCensus) -> object:
    try:
        return census._source._inventory._binding._source._boundary._root_seal
    except AttributeError as exc:
        raise StartupSingletonError(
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
        raise StartupSingletonError(
            "G6I10K census lacks held-session root geometry"
        ) from exc
    if any(type(value) is not int or value <= 0 for value in result):
        _fail("G6I10K census retained malformed root geometry")
    return result


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class StartupSingletonSessionBridge:
    backend: str
    schema_version: int
    census_sha256: str
    monitor_sha256: str
    ordinary_sha256: str
    pre_observations_sha256: str
    post_observations_sha256: str
    session_sha256: str
    root_identity: tuple[int, int, int, int]
    startup_target_executable_mapped: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _census: MissingOperandCensus = field(repr=False, compare=False)
    _inventory: RuntimeResolverCandidateInventory = field(repr=False, compare=False)
    _monitor: StartupSingletonMonitorPlan = field(repr=False, compare=False)
    _ordinary: OrdinaryPltSlotImmutabilityEvidence = field(repr=False, compare=False)
    _pre: tuple[StartupSingletonObservation, ...] = field(repr=False, compare=False)
    _post: tuple[StartupSingletonObservation, ...] = field(repr=False, compare=False)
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
        monitor: StartupSingletonMonitorPlan,
        ordinary: OrdinaryPltSlotImmutabilityEvidence,
        pre: tuple[StartupSingletonObservation, ...],
        post: tuple[StartupSingletonObservation, ...],
        states: tuple[bytes, bytes, bytes, bytes, bytes],
    ) -> None:
        if token is not _SESSION_TOKEN:
            raise TypeError("StartupSingletonSessionBridge is factory-minted")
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
            "startup_target_executable_mapped": _target_is_executable(
                inventory._root_seal, monitor.words[0].expected_value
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
            "startup_target_executable_mapped": self.startup_target_executable_mapped,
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
        except (AttributeError, TypeError, ValueError, StartupSingletonError):
            return False
        return bool(
            type(self) is StartupSingletonSessionBridge
            and _census_inventory(self._census) is self._inventory
            and self._monitor._inventory is self._inventory
            and self._ordinary._plan is self._monitor._ordinary_plan
            and self._inventory._root_seal is _census_root(self._census)
            and self.root_identity == _census_root_identity(self._census)
            and self.session_sha256 == self._ordinary.session_sha256
            and self.startup_target_executable_mapped is True
            and _target_is_executable(
                self._inventory._root_seal, self._monitor.words[0].expected_value
            )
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
            _fail("startup singleton terminal session bridge is stale or cross-spliced")
        return self._state_bytes()

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("StartupSingletonSessionBridge cannot be serialized")


def bind_startup_singleton_session_bridge(
    census: MissingOperandCensus,
    monitor: StartupSingletonMonitorPlan,
    ordinary: OrdinaryPltSlotImmutabilityEvidence,
    pre_observations: tuple[StartupSingletonObservation, ...],
    post_observations: tuple[StartupSingletonObservation, ...],
    *,
    deadline_monotonic: float | None = None,
) -> StartupSingletonSessionBridge:
    deadline = _deadline(deadline_monotonic)
    if (
        type(census) is not MissingOperandCensus
        or type(monitor) is not StartupSingletonMonitorPlan
        or type(ordinary) is not OrdinaryPltSlotImmutabilityEvidence
    ):
        raise TypeError("startup singleton session bridge requires exact source types")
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
        or not _target_is_executable(
            inventory._root_seal, monitor.words[0].expected_value
        )
    ):
        _fail("startup singleton session bridge crossed held-session identity")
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
    result = StartupSingletonSessionBridge(
        _SESSION_TOKEN, census, inventory, monitor, ordinary,
        pre_observations, post_observations, states,
    )
    if not result._fast_validate():
        _fail("startup singleton terminal session bridge mint failed")
    return result


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class StartupSingletonFrontierSessionBridge:
    """Bind one G6I10L frontier to its exact startup terminal session."""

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
    _terminal: StartupSingletonSessionBridge = field(repr=False, compare=False)
    _frontier: ResolverRipFrontierProvenanceInventory = field(
        repr=False, compare=False
    )
    _source_states: tuple[bytes, bytes] = field(repr=False, compare=False)
    _state: bytes = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        terminal: StartupSingletonSessionBridge,
        frontier: ResolverRipFrontierProvenanceInventory,
        states: tuple[bytes, bytes],
    ) -> None:
        if token is not _FRONTIER_SESSION_TOKEN:
            raise TypeError("startup singleton frontier session bridge is factory-minted")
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
        except (AttributeError, TypeError, ValueError, StartupSingletonError):
            return False
        return bool(
            type(self) is StartupSingletonFrontierSessionBridge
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
            _fail("startup singleton frontier session bridge is stale or cross-spliced")
        return state

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("StartupSingletonFrontierSessionBridge cannot be serialized")


def bind_startup_singleton_frontier_session_bridge(
    terminal: StartupSingletonSessionBridge,
    frontier: ResolverRipFrontierProvenanceInventory,
    *,
    deadline_monotonic: float | None = None,
) -> StartupSingletonFrontierSessionBridge:
    """Bind the live startup terminal bridge to its exact G6I10L frontier."""

    deadline = _deadline(deadline_monotonic)
    if (
        type(terminal) is not StartupSingletonSessionBridge
        or type(frontier) is not ResolverRipFrontierProvenanceInventory
    ):
        raise TypeError("startup singleton frontier bridge requires exact source types")
    if frontier._current_census is not terminal._census:
        _fail("startup singleton frontier bridge crossed G6I10K identity")
    states = (
        terminal.canonical_bytes(deadline),
        frontier.canonical_bytes(deadline),
    )
    result = StartupSingletonFrontierSessionBridge(
        _FRONTIER_SESSION_TOKEN, terminal, frontier, states
    )
    if not result._fast_validate():
        _fail("startup singleton frontier bridge mint failed")
    return result


_RULE_TOKEN = object()
_RULE_DOMAIN = b"c-models-g6i10q-startup-singleton-rule-v1\0"
_RULE_TRUE_FLAGS = (
    "exact_frontier_session_retained",
    "exact_g6i10o_plan_retained",
    "confined_eager_startup_policy_retained",
    "startup_slot_target_bound",
    "startup_terminal_immutability_bound",
    "selected_site_missing_family_retained",
    "one_startup_singleton_rule_emitted",
    "independent_rules_emitted",
)
_RULE_FALSE_FLAGS = (
    "natural_startup_transition_bound",
    "target_inference_performed",
    "registry_coverage_complete",
    "natural_history_bound",
    "global_history_bound",
    "runtime_history_bound",
    "live_history_bound",
    "execution_history_bound",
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


def _rule_state(rule: IndirectSiteRule) -> tuple[object, ...]:
    try:
        rule.__post_init__()
    except ValueError as exc:
        raise StartupSingletonError("startup singleton rule is stale") from exc
    return (
        rule.site, rule.terminator, rule.allowed_targets,
        rule.authority_kind, rule.authority_source_sha256,
        rule.authority_pin_sha256,
    )


def _rule_components(
    frontier: StartupSingletonFrontierSessionBridge,
    glob: GlobDatRipSlotPlan,
    *,
    validate_sources: bool = True,
    deadline_monotonic: float | None = None,
) -> tuple[dict[str, object], tuple[IndirectSiteRule, ...]]:
    deadline = _deadline(deadline_monotonic)
    if type(frontier) is not StartupSingletonFrontierSessionBridge:
        raise TypeError("frontier must be one exact startup session bridge")
    if type(glob) is not GlobDatRipSlotPlan:
        raise TypeError("glob must be one exact reminted G6I10O plan")
    if validate_sources:
        frontier.canonical_bytes(deadline)
        glob.canonical_bytes(deadline)
    _check(deadline)
    terminal = frontier._terminal
    inventory = terminal._inventory
    monitor = terminal._monitor
    root = inventory._root_seal
    policy = inventory._plan.ordered_startup_policy
    source = glob._source
    words = tuple(row for row in glob.words if row.site == SUPPORTED_SITE)
    dispositions = tuple(
        row for row in glob.dispositions if row.site == SUPPORTED_SITE
    )
    missing = tuple(
        row for row in frontier._frontier._current_census.dispositions
        if row.site == SUPPORTED_SITE
    )
    held = {row.object_index: row for row in root.held_objects}
    biases = dict(root.load_biases)
    source_object = held.get(SUPPORTED_SITE.object_index)
    target_object = held.get(SUPPORTED_TARGET.object_index)
    source_bias = biases.get(SUPPORTED_SITE.object_index)
    target_bias = biases.get(SUPPORTED_TARGET.object_index)
    if (
        source._frontier is not frontier._frontier
        or source._inventory is not inventory
        or type(policy) is not OrderedStartupPolicy
        or policy.profile_name
        != PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_PROFILE_NAME
        or policy.policy_sha256
        != PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_POLICY_SHA256
        or policy.root_call_rip != SUPPORTED_SITE.virtual_address
        or policy.libc_start_main_offset != SUPPORTED_TARGET.virtual_address
        or policy.canonical_bytes() == b""
        or root.closure_sha256 != policy.closure_sha256
        or type(source_object) is not RuntimeHeldObject
        or type(target_object) is not RuntimeHeldObject
        or source_object.canonical_path != policy.root_path
        or source_object.sha256 != policy.root_sha256
        or target_object.canonical_path != policy.libc_path
        or target_object.sha256 != policy.libc_sha256
        or type(source_bias) is not int
        or type(target_bias) is not int
        or len(words) != 1
        or len(dispositions) != 1
        or len(missing) != 1
        or monitor.slot_count != 1
        or len(monitor.words) != 1
    ):
        _fail("startup singleton crossed exact session or object lineage")
    word = words[0]
    disposition = dispositions[0]
    gap = missing[0]
    monitored = monitor.words[0]
    target_runtime = target_bias + SUPPORTED_TARGET.virtual_address
    target_maps = tuple(
        row for row in root.maps
        if row.executable
        and row.path == target_object.canonical_path
        and row.device == target_object.device
        and row.inode == target_object.inode
        and row.start <= target_runtime < row.end
    )
    if (
        disposition.outcome != SUPPORTED_G6E_ORDINARY_TARGET
        or disposition.terminator != "call_indirect"
        or disposition.slot_virtual_address != SUPPORTED_SLOT
        or disposition.target != SUPPORTED_TARGET
        or type(word) is not GlobDatRootWord
        or word.terminator != "call_indirect"
        or word.slot_virtual_address != SUPPORTED_SLOT
        or word.symbol_name != "__libc_start_main"
        or word.symbol_kind != 2
        or word.symbol_bind != 1
        or word.control_target_required is not True
        or word.target != SUPPORTED_TARGET
        or word.slot_runtime_address != source_bias + SUPPORTED_SLOT
        or word.runtime_value != target_runtime
        or word.runtime_value != monitored.expected_value
        or word.runtime_value_sha256 != monitored.expected_value_sha256
        or word.relocation_sha256 != monitored.selector.relocation_sha256
        or word.relocation_record_sha256 != monitored.relocation_record_sha256
        or word.root_map_start != monitored.mapping_start
        or word.root_map_end != monitored.mapping_end
        or word.root_map_permissions != monitored.pre_permissions
        or word.declared_relro_start != monitored.declared_relro_start
        or word.declared_relro_end != monitored.declared_relro_end
        or gap.terminator != "call_indirect"
        or gap.family != "rip_relative_memory_operand"
        or gap.operand.operand_kind != "memory"
        or gap.operand.rip_relative is not True
        or SUPPORTED_SITE.virtual_address
        + gap.operand.instruction_size
        + gap.operand.displacement
        != SUPPORTED_SLOT
        or len(target_maps) != 1
        or terminal._ordinary.root_state_restored is not True
        or terminal._ordinary.kill_all_filter_installed_last is not True
        or terminal._ordinary.post_root_slot_immutability_bound is not True
        or terminal._pre[0].expected_value != target_runtime
        or terminal._post[0].expected_value != target_runtime
    ):
        _fail("startup singleton differs from exact slot, target, or terminal reads")
    evidence = {
        "frontier_sha256": frontier.frontier_sha256,
        "g6i10o_plan_sha256": glob.plan_sha256,
        "monitor_plan_sha256": monitor.plan_sha256,
        "ordered_startup_policy_sha256": policy.policy_sha256,
        "post_observations_sha256": terminal.post_observations_sha256,
        "pre_observations_sha256": terminal.pre_observations_sha256,
        "root_identity": list(frontier.root_identity),
        "session_sha256": frontier.session_sha256,
        "supported_word": word.canonical_payload(),
    }
    source_sha256 = _sha(_RULE_DOMAIN + _canonical(evidence))
    targets = (SUPPORTED_TARGET,)
    pin = derive_indirect_site_authority_pin(
        authority_source_sha256=source_sha256,
        site=SUPPORTED_SITE,
        terminator="call_indirect",
        allowed_targets=targets,
        authority_kind="root_startup_singleton",
    )
    return evidence, (IndirectSiteRule(
        SUPPORTED_SITE, "call_indirect", targets, "root_startup_singleton",
        source_sha256, pin,
    ),)


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class StartupSingletonRuleBinding:
    source_evidence_sha256: str
    indirect_site_rules: tuple[IndirectSiteRule, ...]
    rule_sha256s: tuple[str, ...]
    rule_count: int
    binding_sha256: str
    schema_version: int
    backend: str
    exact_frontier_session_retained: bool
    exact_g6i10o_plan_retained: bool
    confined_eager_startup_policy_retained: bool
    startup_slot_target_bound: bool
    startup_terminal_immutability_bound: bool
    selected_site_missing_family_retained: bool
    one_startup_singleton_rule_emitted: bool
    independent_rules_emitted: bool
    natural_startup_transition_bound: bool
    target_inference_performed: bool
    registry_coverage_complete: bool
    natural_history_bound: bool
    global_history_bound: bool
    runtime_history_bound: bool
    live_history_bound: bool
    execution_history_bound: bool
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
    _frontier: StartupSingletonFrontierSessionBridge = field(repr=False, compare=False)
    _glob: GlobDatRipSlotPlan = field(repr=False, compare=False)
    _source_payload: dict[str, object] = field(repr=False, compare=False)
    _source_states: tuple[bytes, bytes] = field(repr=False, compare=False)
    _rule_states: tuple[tuple[object, ...], ...] = field(repr=False, compare=False)
    _state: bytes = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(self, token: object,
                 frontier: StartupSingletonFrontierSessionBridge,
                 glob: GlobDatRipSlotPlan, source_payload: dict[str, object],
                 rules: tuple[IndirectSiteRule, ...],
                 states: tuple[bytes, bytes]) -> None:
        if token is not _RULE_TOKEN:
            raise TypeError("StartupSingletonRuleBinding is factory-minted")
        source_sha256 = _sha(_RULE_DOMAIN + _canonical(source_payload))
        if (
            len(rules) != 1
            or rules[0].authority_source_sha256 != source_sha256
            or rules[0].authority_kind != "root_startup_singleton"
        ):
            _fail("startup singleton rule differs from its binding evidence")
        values: dict[str, object] = {
            "source_evidence_sha256": source_sha256,
            "indirect_site_rules": rules,
            "rule_sha256s": tuple(rule.digest() for rule in rules),
            "rule_count": len(rules), "binding_sha256": "",
            "schema_version": SCHEMA_VERSION,
            "backend": EVIDENCE_BACKEND,
            **{name: True for name in _RULE_TRUE_FLAGS},
            **{name: False for name in _RULE_FALSE_FLAGS},
            "non_authoritative": True, "_frontier": frontier, "_glob": glob,
            "_source_payload": source_payload, "_source_states": states,
            "_rule_states": tuple(_rule_state(rule) for rule in rules),
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "binding_sha256", _sha(self._unsigned_bytes()))
        state = self._state_bytes()
        object.__setattr__(self, "_state", state)
        object.__setattr__(self, "_witness", _retain(self, self._sources(), state))

    def _payload(self, *, include_digest: bool) -> dict[str, object]:
        payload: dict[str, object] = {
            "backend": self.backend,
            "flags": {name: getattr(self, name) for name in (
                *_RULE_TRUE_FLAGS, *_RULE_FALSE_FLAGS, "non_authoritative"
            )},
            "rule_count": self.rule_count,
            "rule_sha256s": list(self.rule_sha256s),
            "rules": [rule.canonical_payload() for rule in self.indirect_site_rules],
            "schema_version": self.schema_version,
            "source_evidence": self._source_payload,
            "source_evidence_sha256": self.source_evidence_sha256,
        }
        if include_digest:
            payload["binding_sha256"] = self.binding_sha256
        return payload

    def _unsigned_bytes(self) -> bytes:
        return _canonical(self._payload(include_digest=False))

    def _state_bytes(self) -> bytes:
        return _canonical(self._payload(include_digest=True))

    def _sources(self) -> tuple[object, ...]:
        return (
            self._frontier, self._glob, self._source_payload,
            self._source_states, self.indirect_site_rules, self.rule_sha256s,
            self._rule_states, self.binding_sha256, self._state,
        )

    def _fast_validate(self) -> bool:
        try:
            state = self._state_bytes()
            rules = tuple(_rule_state(rule) for rule in self.indirect_site_rules)
        except (AttributeError, TypeError, ValueError, StartupSingletonError):
            return False
        return bool(
            type(self) is StartupSingletonRuleBinding
            and _current(self, self._witness, self._sources(), state)
            and hmac.compare_digest(state, self._state)
            and self.source_evidence_sha256
            == _sha(_RULE_DOMAIN + _canonical(self._source_payload))
            and self._rule_states == rules
            and self.rule_sha256s
            == tuple(rule.digest() for rule in self.indirect_site_rules)
            and self.rule_count == 1
            and len(self.indirect_site_rules) == 1
            and all(getattr(self, name) is True for name in _RULE_TRUE_FLAGS)
            and all(getattr(self, name) is False for name in _RULE_FALSE_FLAGS)
            and self.non_authoritative is True
            and self.schema_version == SCHEMA_VERSION
            and self.backend == EVIDENCE_BACKEND
            and self.binding_sha256 == _sha(self._unsigned_bytes())
        )

    def canonical_bytes(self, deadline_monotonic: float | None = None) -> bytes:
        deadline = _deadline(deadline_monotonic)
        states = (
            self._frontier.canonical_bytes(deadline),
            self._glob.canonical_bytes(deadline),
        )
        payload, rules = _rule_components(
            self._frontier,
            self._glob,
            deadline_monotonic=deadline,
        )
        _check(deadline)
        state = self._state_bytes()
        if (
            not self._fast_validate()
            or states != self._source_states
            or payload != self._source_payload
            or self.source_evidence_sha256 != _sha(_RULE_DOMAIN + _canonical(payload))
            or rules != self.indirect_site_rules
            or self._rule_states != tuple(_rule_state(rule) for rule in rules)
            or self.rule_sha256s != tuple(rule.digest() for rule in rules)
        ):
            _fail("startup singleton rule binding is stale or cross-spliced")
        return state

    def digest(self, deadline_monotonic: float | None = None) -> str:
        return _sha(self.canonical_bytes(deadline_monotonic))

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("StartupSingletonRuleBinding cannot be serialized")


def bind_startup_singleton_rule_with_canonical_bytes(
    frontier: StartupSingletonFrontierSessionBridge,
    glob: GlobDatRipSlotPlan,
    *,
    deadline_monotonic: float | None = None,
) -> tuple[StartupSingletonRuleBinding, bytes]:
    """Deep-bind the startup rule and return its final publication snapshot."""

    deadline = _deadline(deadline_monotonic)
    payload, rules = _rule_components(
        frontier,
        glob,
        deadline_monotonic=deadline,
    )
    states = (
        frontier.canonical_bytes(deadline),
        glob.canonical_bytes(deadline),
    )
    _check(deadline)
    result = StartupSingletonRuleBinding(
        _RULE_TOKEN, frontier, glob, payload, rules, states
    )
    publication = result.canonical_bytes(deadline)
    return result, publication


def _bind_startup_singleton_rule_from_validated_sources(
    frontier: StartupSingletonFrontierSessionBridge,
    glob: GlobDatRipSlotPlan,
    *,
    frontier_state: bytes,
    glob_state: bytes,
    deadline_monotonic: float | None = None,
) -> tuple[StartupSingletonRuleBinding, bytes]:
    """Bind exact startup sources already deep-validated by this audit."""

    deadline = _deadline(deadline_monotonic)
    if (
        type(frontier) is not StartupSingletonFrontierSessionBridge
        or type(glob) is not GlobDatRipSlotPlan
        or type(frontier_state) is not bytes
        or type(glob_state) is not bytes
    ):
        raise TypeError("validated startup sources and states need exact types")
    if (
        not frontier._fast_validate()
        or not glob._fast_validate()
        or not hmac.compare_digest(frontier_state, frontier._state)
        or not hmac.compare_digest(glob_state, glob._state)
    ):
        _fail("validated startup source snapshot is stale or cross-spliced")
    payload, rules = _rule_components(
        frontier,
        glob,
        validate_sources=False,
        deadline_monotonic=deadline,
    )
    _check(deadline)
    result = StartupSingletonRuleBinding(
        _RULE_TOKEN,
        frontier,
        glob,
        payload,
        rules,
        (frontier_state, glob_state),
    )
    publication = result._state_bytes()
    if (
        not result._fast_validate()
        or not frontier._fast_validate()
        or not glob._fast_validate()
        or not hmac.compare_digest(frontier_state, frontier._state)
        or not hmac.compare_digest(glob_state, glob._state)
        or not hmac.compare_digest(publication, result._state)
    ):
        _fail("validated startup rule mint changed its exact sources")
    return result, publication


def bind_startup_singleton_rule(
    frontier: StartupSingletonFrontierSessionBridge,
    glob: GlobDatRipSlotPlan,
    *,
    deadline_monotonic: float | None = None,
) -> StartupSingletonRuleBinding:
    result, _publication = bind_startup_singleton_rule_with_canonical_bytes(
        frontier,
        glob,
        deadline_monotonic=deadline_monotonic,
    )
    return result


__all__ = [
    "BOUND_STARTUP_SINGLETON", "EVIDENCE_BACKEND", "EXPECTED_SLOT_COUNT",
    "FRONTIER_SESSION_BACKEND", "PLAN_BACKEND", "POLICY_BACKEND",
    "POLICY_SHA256", "SCHEMA_VERSION", "SESSION_BACKEND",
    "StartupSingletonError", "StartupSingletonFrontierSessionBridge",
    "StartupSingletonMonitorPlan", "StartupSingletonMonitorWord",
    "StartupSingletonObservation", "StartupSingletonRuleBinding",
    "StartupSingletonSelector", "StartupSingletonSelectorPolicy",
    "StartupSingletonSessionBridge", "bind_startup_singleton_frontier_session_bridge",
    "bind_startup_singleton_monitor_plan", "bind_startup_singleton_rule",
    "bind_startup_singleton_rule_with_canonical_bytes",
    "bind_startup_singleton_session_bridge", "load_startup_singleton_selector",
]
