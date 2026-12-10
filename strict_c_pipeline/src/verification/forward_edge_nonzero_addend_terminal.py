"""Descriptor-held selector and current-root monitor for G6I10M slots.

The committed selector contains only object-relative semantics.  Loading it
cannot import a prior process address.  A monitor plan is reminted against one
exact current G6H inventory and the ordinary terminal protection session, but
does not itself claim that either terminal read occurred.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import stat
import threading
from typing import NoReturn
import weakref

from .forward_edge_control_relocations import HeldRelocationDisposition
from .forward_edge_live_decoder import ObjectRelativeLocation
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
from .forward_edge_runtime_resolver_candidates import RuntimeResolverCandidateInventory


SCHEMA_VERSION = 1
POLICY_BACKEND = "nonzero-addend-terminal-selector-x86_64-v1"
PLAN_BACKEND = "nonzero-addend-current-root-terminal-monitor-x86_64-v1"
POLICY_SHA256 = "df3691ec2faeda8e03bdcfa11b162cadbf2589717dacdb736e615bb6d9581b5b"
SOURCE_PLAN_SHA256 = "cd9335df55099aae447db4d1efb9ee1bbf95bc209b247a518da26ebcfcadc4bc"
SOURCE_EVIDENCE_SHA256 = (
    "8b27d585db5bcefdfa3f4d75fbf1ba9752bd59e5c0f919f44bda3bbbe8b7a71c"
)
EXPECTED_SLOT_COUNT = 8
MAX_POLICY_BYTES = 65_536
_UINT64_MAX = (1 << 64) - 1
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_POLICY_PATH = Path(__file__).with_name(
    "forward_edge_nonzero_addend_terminal_selector.json"
)
_PLAN_DOMAIN = b"c-models-nonzero-addend-current-root-terminal-v1\0"
_POLICY_TOKEN = object()
_PLAN_TOKEN = object()
_MINT_LOCK = threading.Lock()
_MINTS: dict[
    int,
    tuple[weakref.ReferenceType[object], object, tuple[object, ...], bytes],
] = {}


class NonzeroAddendTerminalError(RuntimeError):
    """The selector or current-root remint failed closed."""


def _fail(message: str) -> NoReturn:
    raise NonzeroAddendTerminalError(message)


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
        raise NonzeroAddendTerminalError(
            "nonzero-addend terminal state is not canonical JSON"
        ) from exc


def _reject_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            _fail(f"nonzero-addend selector has duplicate key {key!r}")
        result[key] = value
    return result


def _read_policy() -> tuple[bytes, tuple[int, ...]]:
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    if type(nofollow) is not int or nofollow == 0:
        _fail("nonzero-addend selector no-follow support is unavailable")
    descriptor = -1
    try:
        descriptor = os.open(
            _POLICY_PATH,
            os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK | nofollow,
        )
        before = os.fstat(descriptor)
        identity = (
            before.st_dev,
            before.st_ino,
            before.st_mode,
            before.st_nlink,
            before.st_uid,
            before.st_gid,
            before.st_size,
            before.st_mtime_ns,
            before.st_ctime_ns,
        )
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1
            or not 0 < before.st_size <= MAX_POLICY_BYTES
        ):
            _fail("nonzero-addend selector is not one bounded regular file")
        chunks: list[bytes] = []
        remaining = before.st_size
        while remaining:
            chunk = os.read(descriptor, min(remaining, 65_536))
            if not chunk:
                _fail("nonzero-addend selector read ended early")
            chunks.append(chunk)
            remaining -= len(chunk)
        if os.read(descriptor, 1):
            _fail("nonzero-addend selector grew during read")
        after = os.fstat(descriptor)
        after_identity = (
            after.st_dev,
            after.st_ino,
            after.st_mode,
            after.st_nlink,
            after.st_uid,
            after.st_gid,
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        )
        if after_identity != identity:
            _fail("nonzero-addend selector changed during descriptor read")
        return b"".join(chunks), identity
    except OSError as exc:
        raise NonzeroAddendTerminalError(
            "nonzero-addend selector cannot be opened safely"
        ) from exc
    finally:
        if descriptor >= 0:
            os.close(descriptor)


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
            _fail("nonzero-addend terminal mint identity collided")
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


def _location(value: object, label: str) -> ObjectRelativeLocation:
    if (
        type(value) is not list
        or len(value) != 2
        or any(type(item) is not int or item < 0 for item in value)
    ):
        _fail(f"{label} is malformed")
    try:
        return ObjectRelativeLocation(value[0], value[1])
    except ValueError as exc:
        raise NonzeroAddendTerminalError(f"{label} is malformed") from exc


@dataclass(frozen=True, order=True, slots=True)
class NonzeroAddendTerminalSelector:
    site: ObjectRelativeLocation
    terminator: str
    slot_virtual_address: int
    relocation_sha256: str
    relocation_record_sha256: str
    relocation_addend: int
    symbol_name: str
    symbol_version_name: str | None
    target: ObjectRelativeLocation
    target_file_offset: int
    target_window_size: int
    target_window_sha256: str
    declared_relro_start: int
    declared_relro_end: int

    def canonical_payload(self) -> dict[str, object]:
        if (
            type(self.site) is not ObjectRelativeLocation
            or self.terminator != "jump_indirect"
            or _uint(self.slot_virtual_address, "selector slot", positive=True) <= 0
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
            or type(self.target) is not ObjectRelativeLocation
            or _uint(self.target_file_offset, "selector target offset") < 0
            or _uint(
                self.target_window_size,
                "selector target window",
                positive=True,
            )
            <= 0
            or _uint(
                self.declared_relro_start,
                "selector RELRO start",
                positive=True,
            )
            > self.slot_virtual_address
            or _uint(
                self.declared_relro_end,
                "selector RELRO end",
                positive=True,
            )
            < self.slot_virtual_address + 8
        ):
            _fail("nonzero-addend terminal selector row is malformed")
        _digest(self.relocation_sha256, "selector relocation digest")
        _digest(self.relocation_record_sha256, "selector relocation record")
        _digest(self.target_window_sha256, "selector target window digest")
        return {
            "declared_relro_span": [
                self.declared_relro_start,
                self.declared_relro_end,
            ],
            "relocation_addend": self.relocation_addend,
            "relocation_record_sha256": self.relocation_record_sha256,
            "relocation_sha256": self.relocation_sha256,
            "site": self.site.canonical_payload(),
            "slot_virtual_address": self.slot_virtual_address,
            "symbol_name": self.symbol_name,
            "symbol_version_name": self.symbol_version_name,
            "target": self.target.canonical_payload(),
            "target_file_offset": self.target_file_offset,
            "target_window_sha256": self.target_window_sha256,
            "target_window_size": self.target_window_size,
            "terminator": self.terminator,
        }


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class NonzeroAddendTerminalSelectorPolicy:
    policy_sha256: str
    source_plan_sha256: str
    source_evidence_sha256: str
    selectors: tuple[NonzeroAddendTerminalSelector, ...]
    schema_version: int
    backend: str
    _raw: bytes = field(repr=False, compare=False)
    _identity: tuple[int, ...] = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(self, token: object, raw: bytes, identity: tuple[int, ...]) -> None:
        if token is not _POLICY_TOKEN:
            raise TypeError("nonzero-addend selector is loader-minted")
        try:
            payload = json.loads(raw, object_pairs_hook=_reject_pairs)
        except (json.JSONDecodeError, UnicodeDecodeError, RecursionError) as exc:
            raise NonzeroAddendTerminalError(
                "nonzero-addend selector is not strict JSON"
            ) from exc
        if type(payload) is not dict or set(payload) != {
            "backend",
            "schema_version",
            "selectors",
            "source_evidence_sha256",
            "source_plan_sha256",
        }:
            _fail("nonzero-addend selector fields differ")
        raw_rows = payload["selectors"]
        if (
            payload["backend"] != POLICY_BACKEND
            or payload["schema_version"] != SCHEMA_VERSION
            or payload["source_plan_sha256"] != SOURCE_PLAN_SHA256
            or payload["source_evidence_sha256"] != SOURCE_EVIDENCE_SHA256
            or type(raw_rows) is not list
            or len(raw_rows) != EXPECTED_SLOT_COUNT
        ):
            _fail("nonzero-addend selector header differs")
        rows: list[NonzeroAddendTerminalSelector] = []
        fields = {
            "declared_relro_span",
            "relocation_addend",
            "relocation_record_sha256",
            "relocation_sha256",
            "site",
            "slot_virtual_address",
            "symbol_name",
            "symbol_version_name",
            "target",
            "target_file_offset",
            "target_window_sha256",
            "target_window_size",
            "terminator",
        }
        for ordinal, item in enumerate(raw_rows):
            if (
                type(item) is not dict
                or set(item) != fields
                or type(item["declared_relro_span"]) is not list
                or len(item["declared_relro_span"]) != 2
            ):
                _fail("nonzero-addend selector row fields differ")
            rows.append(NonzeroAddendTerminalSelector(
                _location(item["site"], f"selector {ordinal} site"),
                item["terminator"],
                item["slot_virtual_address"],
                item["relocation_sha256"],
                item["relocation_record_sha256"],
                item["relocation_addend"],
                item["symbol_name"],
                item["symbol_version_name"],
                _location(item["target"], f"selector {ordinal} target"),
                item["target_file_offset"],
                item["target_window_size"],
                item["target_window_sha256"],
                item["declared_relro_span"][0],
                item["declared_relro_span"][1],
            ))
        selectors = tuple(rows)
        if (
            selectors != tuple(sorted(selectors))
            or len({row.site for row in selectors}) != EXPECTED_SLOT_COUNT
            or len({row.slot_virtual_address for row in selectors})
            != EXPECTED_SLOT_COUNT
        ):
            _fail("nonzero-addend selector ordering or counts differ")
        for row in selectors:
            row.canonical_payload()
        values = {
            "policy_sha256": _sha(raw),
            "source_plan_sha256": payload["source_plan_sha256"],
            "source_evidence_sha256": payload["source_evidence_sha256"],
            "selectors": selectors,
            "schema_version": payload["schema_version"],
            "backend": payload["backend"],
            "_raw": raw,
            "_identity": identity,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        sources = (raw, identity, selectors)
        object.__setattr__(self, "_witness", _retain(self, sources, raw))

    def canonical_bytes(self) -> bytes:
        sources = (self._raw, self._identity, self.selectors)
        if (
            type(self) is not NonzeroAddendTerminalSelectorPolicy
            or not _current(self, self._witness, sources, self._raw)
            or self.policy_sha256 != POLICY_SHA256
            or _sha(self._raw) != POLICY_SHA256
            or self.source_plan_sha256 != SOURCE_PLAN_SHA256
            or self.source_evidence_sha256 != SOURCE_EVIDENCE_SHA256
            or self.schema_version != SCHEMA_VERSION
            or self.backend != POLICY_BACKEND
            or len(self.selectors) != EXPECTED_SLOT_COUNT
        ):
            _fail("nonzero-addend selector is stale or forged")
        return self._raw

    def digest(self) -> str:
        return _sha(self.canonical_bytes())

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("NonzeroAddendTerminalSelectorPolicy cannot be serialized")


def load_nonzero_addend_terminal_selector() -> NonzeroAddendTerminalSelectorPolicy:
    raw, identity = _read_policy()
    if _sha(raw) != POLICY_SHA256:
        _fail("nonzero-addend selector digest differs")
    result = NonzeroAddendTerminalSelectorPolicy(_POLICY_TOKEN, raw, identity)
    result.canonical_bytes()
    return result


@dataclass(frozen=True, order=True, slots=True)
class NonzeroAddendTerminalMonitorWord:
    selector: NonzeroAddendTerminalSelector
    runtime_address: int
    expected_value: int
    expected_value_sha256: str
    mapping_start: int
    mapping_end: int
    pre_permissions: str

    def canonical_payload(self) -> list[object]:
        self.selector.canonical_payload()
        if (
            _uint(self.runtime_address, "monitor address", positive=True)
            > _UINT64_MAX - 7
            or _uint(self.expected_value, "monitor value", positive=True) <= 0
            or _sha(self.expected_value.to_bytes(8, "little"))
            != _digest(self.expected_value_sha256, "monitor value digest")
            or _uint(self.mapping_start, "monitor map start", positive=True)
            > self.runtime_address
            or _uint(self.mapping_end, "monitor map end", positive=True)
            < self.runtime_address + 8
            or self.pre_permissions != "r--p"
        ):
            _fail("nonzero-addend terminal monitor word is malformed")
        return [
            self.selector.canonical_payload(),
            self.runtime_address,
            self.expected_value,
            self.expected_value_sha256,
            self.mapping_start,
            self.mapping_end,
            self.pre_permissions,
        ]


def _root_map(
    address: int,
    held: RuntimeHeldObject,
    maps: tuple[RuntimeObjectMap, ...],
) -> RuntimeObjectMap:
    matches = tuple(
        row
        for row in maps
        if row.start <= address < address + 8 <= row.end
        and row.path == held.canonical_path
        and row.device == held.device
        and row.inode == held.inode
    )
    if len(matches) != 1 or matches[0].permissions != "r--p":
        _fail("nonzero-addend word lacks one current read-only map")
    return matches[0]


def _derive_words(
    policy: NonzeroAddendTerminalSelectorPolicy,
    inventory: RuntimeResolverCandidateInventory,
    ordinary_plan: OrdinaryPltSlotProtectionPlan,
    *,
    validate_sources: bool,
) -> tuple[bytes, bytes, bytes, tuple[NonzeroAddendTerminalMonitorWord, ...]]:
    if type(policy) is not NonzeroAddendTerminalSelectorPolicy:
        raise TypeError("selector must be one exact nonzero-addend policy")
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
        _fail("nonzero-addend monitor crossed current-root lineage")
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
    rows: list[NonzeroAddendTerminalMonitorWord] = []
    for selector in policy.selectors:
        key = (selector.site.object_index, selector.slot_virtual_address)
        relocation = relocations.get(key)
        runtime_row = observed.get(key)
        summary = summaries.get(selector.site.object_index)
        source = held.get(selector.site.object_index)
        source_bias = biases.get(selector.site.object_index)
        target_bias = biases.get(selector.target.object_index)
        if (
            type(relocation) is not HeldRelocationDisposition
            or type(runtime_row) is not RuntimeRelocationWord
            or type(source) is not RuntimeHeldObject
            or summary is None
            or relocation.relocation_sha256 != selector.relocation_sha256
            or relocation.record_sha256 != selector.relocation_record_sha256
            or relocation.addend != selector.relocation_addend
            or relocation.symbol_name != selector.symbol_name
            or relocation.symbol_version_name != selector.symbol_version_name
            or runtime_row.relocation_sha256 != selector.relocation_sha256
            or runtime_row.target_object_index != selector.target.object_index
            or runtime_row.target_virtual_address != selector.target.virtual_address
            or runtime_row.target_file_offset != selector.target_file_offset
            or runtime_row.target_window_size != selector.target_window_size
            or runtime_row.target_window_sha256 != selector.target_window_sha256
            or summary.declared_relro_start != selector.declared_relro_start
            or summary.declared_relro_end != selector.declared_relro_end
            or type(source_bias) is not int
            or type(target_bias) is not int
            or source_bias > _UINT64_MAX - selector.slot_virtual_address
            or target_bias > _UINT64_MAX - selector.target.virtual_address
        ):
            _fail("nonzero-addend selector differs from current G6H")
        address = source_bias + selector.slot_virtual_address
        value = target_bias + selector.target.virtual_address
        if (
            runtime_row.runtime_address != address
            or runtime_row.runtime_value != value
            or runtime_row.value_sha256 != _sha(value.to_bytes(8, "little"))
        ):
            _fail("nonzero-addend current-root value differs")
        mapping = _root_map(address, source, root.maps)
        if any(
            span.start <= address < address + 8 <= span.end
            for span in ordinary_plan.spans
        ):
            _fail("read-only nonzero-addend word overlaps an mprotect span")
        rows.append(NonzeroAddendTerminalMonitorWord(
            selector,
            address,
            value,
            runtime_row.value_sha256,
            mapping.start,
            mapping.end,
            mapping.permissions,
        ))
    result = tuple(sorted(rows))
    if (
        len(result) != EXPECTED_SLOT_COUNT
        or len({row.runtime_address for row in result}) != EXPECTED_SLOT_COUNT
        or any(row.pre_permissions != "r--p" for row in result)
    ):
        _fail("nonzero-addend current-root monitor counts differ")
    return policy_state, inventory_state, ordinary_state, result


_TRUE_FLAGS = (
    "current_root_lineage_bound",
    "every_selector_bound",
    "selected_slots_root_read_only",
    "terminal_pre_revalidation_required",
    "terminal_post_revalidation_required",
)
_FALSE_FLAGS = (
    "terminal_pre_revalidation_observed",
    "terminal_post_revalidation_observed",
    "post_root_slot_immutability_bound",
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


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class NonzeroAddendTerminalMonitorPlan:
    selector_policy_sha256: str
    source_plan_sha256: str
    resolver_inventory_sha256: str
    ordinary_protection_plan_sha256: str
    words: tuple[NonzeroAddendTerminalMonitorWord, ...]
    slot_count: int
    extra_mprotect_call_count: int
    plan_sha256: str
    schema_version: int
    backend: str
    current_root_lineage_bound: bool
    every_selector_bound: bool
    selected_slots_root_read_only: bool
    terminal_pre_revalidation_required: bool
    terminal_post_revalidation_required: bool
    terminal_pre_revalidation_observed: bool
    terminal_post_revalidation_observed: bool
    post_root_slot_immutability_bound: bool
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
    non_authoritative: bool
    _policy: NonzeroAddendTerminalSelectorPolicy = field(repr=False, compare=False)
    _inventory: RuntimeResolverCandidateInventory = field(repr=False, compare=False)
    _ordinary_plan: OrdinaryPltSlotProtectionPlan = field(repr=False, compare=False)
    _source_states: tuple[bytes, bytes, bytes] = field(repr=False, compare=False)
    _state: bytes = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        policy: NonzeroAddendTerminalSelectorPolicy,
        inventory: RuntimeResolverCandidateInventory,
        ordinary_plan: OrdinaryPltSlotProtectionPlan,
        components: tuple[
            bytes,
            bytes,
            bytes,
            tuple[NonzeroAddendTerminalMonitorWord, ...],
        ],
    ) -> None:
        if token is not _PLAN_TOKEN:
            raise TypeError("nonzero-addend monitor plan is factory-minted")
        policy_state, inventory_state, ordinary_state, words = components
        values: dict[str, object] = {
            "selector_policy_sha256": policy.policy_sha256,
            "source_plan_sha256": policy.source_plan_sha256,
            "resolver_inventory_sha256": _sha(inventory_state),
            "ordinary_protection_plan_sha256": ordinary_plan.plan_sha256,
            "words": words,
            "slot_count": len(words),
            "extra_mprotect_call_count": 0,
            "plan_sha256": "",
            "schema_version": SCHEMA_VERSION,
            "backend": PLAN_BACKEND,
            **{name: True for name in _TRUE_FLAGS},
            **{name: False for name in _FALSE_FLAGS},
            "non_authoritative": True,
            "_policy": policy,
            "_inventory": inventory,
            "_ordinary_plan": ordinary_plan,
            "_source_states": (policy_state, inventory_state, ordinary_state),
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
        object.__setattr__(self, "_witness", _retain(self, self._sources(), state))

    def _payload(self, *, include_digest: bool) -> dict[str, object]:
        payload: dict[str, object] = {
            "backend": self.backend,
            "extra_mprotect_call_count": self.extra_mprotect_call_count,
            "flags": {
                name: getattr(self, name)
                for name in (*_TRUE_FLAGS, *_FALSE_FLAGS, "non_authoritative")
            },
            "ordinary_protection_plan_sha256": self.ordinary_protection_plan_sha256,
            "resolver_inventory_sha256": self.resolver_inventory_sha256,
            "schema_version": self.schema_version,
            "selector_policy_sha256": self.selector_policy_sha256,
            "slot_count": self.slot_count,
            "source_plan_sha256": self.source_plan_sha256,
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
            type(self) is NonzeroAddendTerminalMonitorPlan
            and _current(self, self._witness, self._sources(), state)
            and hmac.compare_digest(state, self._state)
            and self.plan_sha256 == _sha(_PLAN_DOMAIN + self._unsigned_bytes())
            and self.slot_count == EXPECTED_SLOT_COUNT
            and self.extra_mprotect_call_count == 0
            and all(getattr(self, name) is True for name in _TRUE_FLAGS)
            and all(getattr(self, name) is False for name in _FALSE_FLAGS)
            and self.non_authoritative is True
            and self.schema_version == SCHEMA_VERSION
            and self.backend == PLAN_BACKEND
        )

    def canonical_bytes(self) -> bytes:
        components = _derive_words(
            self._policy,
            self._inventory,
            self._ordinary_plan,
            validate_sources=True,
        )
        state = self._state_bytes()
        if (
            not self._fast_validate()
            or components[:3] != self._source_states
            or components[3] != self.words
            or self.selector_policy_sha256 != self._policy.policy_sha256
            or self.source_plan_sha256 != self._policy.source_plan_sha256
            or self.resolver_inventory_sha256 != _sha(components[1])
            or self.ordinary_protection_plan_sha256
            != self._ordinary_plan.plan_sha256
            or not hmac.compare_digest(state, self._state)
        ):
            _fail("nonzero-addend terminal monitor plan is stale or forged")
        return state

    def digest(self) -> str:
        return _sha(self.canonical_bytes())

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("NonzeroAddendTerminalMonitorPlan cannot be serialized")


def bind_nonzero_addend_terminal_monitor_plan(
    selector: NonzeroAddendTerminalSelectorPolicy,
    runtime_resolver_inventory: RuntimeResolverCandidateInventory,
    ordinary_protection_plan: OrdinaryPltSlotProtectionPlan,
) -> NonzeroAddendTerminalMonitorPlan:
    """Remint the eight stable selectors at one exact current decoder root."""

    components = _derive_words(
        selector,
        runtime_resolver_inventory,
        ordinary_protection_plan,
        validate_sources=True,
    )
    result = NonzeroAddendTerminalMonitorPlan(
        _PLAN_TOKEN,
        selector,
        runtime_resolver_inventory,
        ordinary_protection_plan,
        components,
    )
    if not result._fast_validate():
        _fail("nonzero-addend terminal monitor mint failed")
    return result


__all__ = [
    "EXPECTED_SLOT_COUNT",
    "NonzeroAddendTerminalError",
    "NonzeroAddendTerminalMonitorPlan",
    "NonzeroAddendTerminalMonitorWord",
    "NonzeroAddendTerminalSelector",
    "NonzeroAddendTerminalSelectorPolicy",
    "PLAN_BACKEND",
    "POLICY_BACKEND",
    "POLICY_SHA256",
    "SCHEMA_VERSION",
    "SOURCE_EVIDENCE_SHA256",
    "SOURCE_PLAN_SHA256",
    "bind_nonzero_addend_terminal_monitor_plan",
    "load_nonzero_addend_terminal_selector",
]
