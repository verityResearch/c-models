"""Current-root terminal monitoring plan for selected resolver slots.

The committed selector contains no process address.  This module loads it
through one bounded no-follow descriptor, joins every selector to the exact
current G6H inventory, and proves that each writable resolver word is already
covered by the current ordinary-PLT protection plan.  The resulting plan adds
monitoring work only: it never adds an ``mprotect`` span or claims causality,
immutability, graph completeness, confinement, or authority.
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

from .forward_edge_live_decoder import ObjectRelativeLocation
from .forward_edge_ordinary_plt_slot_protection import (
    OrdinaryPltSlotProtectionPlan,
    PAGE_SIZE,
)
from .forward_edge_runtime_object_bijection import RuntimeObjectMap, RuntimeObjectSeal
from .forward_edge_runtime_resolver_candidates import (
    RuntimeResolverCandidate,
    RuntimeResolverCandidateInventory,
)


SCHEMA_VERSION = 1
POLICY_BACKEND = "missing-rip-resolver-terminal-selector-x86_64-v1"
PLAN_BACKEND = "missing-rip-resolver-current-root-monitor-plan-x86_64-v1"
POLICY_SHA256 = "c6688036166eeb018710886e2bb6aba6b09f2d892ca4a7282f0943ad9c9253e3"
SOURCE_ARTIFACT_SHA256 = (
    "ba085f1e9c4764a69b25e9d1d3c3a92a0c4866a4cab2ab2af588f9c5eee0066a"
)
EXPECTED_SLOT_COUNT = 34
EXPECTED_READ_ONLY_COUNT = 32
EXPECTED_WRITABLE_COUNT = 2
MAX_POLICY_BYTES = 65_536
MAX_SLOTS = 4_096
_UINT64_MAX = (1 << 64) - 1
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_POLICY_PATH = Path(__file__).with_name(
    "forward_edge_missing_rip_resolver_terminal_selector.json"
)
_PLAN_DOMAIN = b"c-models-missing-rip-resolver-current-root-monitor-plan-v1\0"
_POLICY_TOKEN = object()
_PLAN_TOKEN = object()
_MINT_LOCK = threading.Lock()
_MINTS: dict[
    int,
    tuple[weakref.ReferenceType[object], object, tuple[object, ...], bytes],
] = {}


class MissingRipResolverTerminalError(RuntimeError):
    """The resolver terminal selector or current-root binding failed closed."""


def _fail(message: str) -> NoReturn:
    raise MissingRipResolverTerminalError(message)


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
        raise MissingRipResolverTerminalError(
            "resolver terminal state is not canonical JSON"
        ) from exc


def _reject_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            _fail(f"resolver terminal selector has duplicate key {key!r}")
        result[key] = value
    return result


def _read_policy() -> tuple[bytes, tuple[int, ...]]:
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    if type(nofollow) is not int or nofollow == 0:
        _fail("resolver selector no-follow support is unavailable")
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
            _fail("resolver selector is not one bounded regular file")
        chunks: list[bytes] = []
        remaining = before.st_size
        while remaining:
            chunk = os.read(descriptor, min(remaining, 65_536))
            if not chunk:
                _fail("resolver selector read ended early")
            chunks.append(chunk)
            remaining -= len(chunk)
        if os.read(descriptor, 1):
            _fail("resolver selector grew during read")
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
            _fail("resolver selector changed during descriptor read")
        return b"".join(chunks), identity
    except OSError as exc:
        raise MissingRipResolverTerminalError(
            "resolver selector cannot be opened safely"
        ) from exc
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _retain_mint(
    owner: object, sources: tuple[object, ...], state: bytes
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
        prior = _MINTS.get(key)
        if prior is not None and prior[0]() is not None:
            _fail("resolver terminal mint identity collided")
        _MINTS[key] = (reference, witness, sources, state)
    return witness


def _mint_is_current(
    owner: object,
    witness: object,
    sources: tuple[object, ...],
    state: bytes,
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
        and hmac.compare_digest(current[3], state)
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
        raise MissingRipResolverTerminalError(f"{label} is malformed") from exc


@dataclass(frozen=True, order=True, slots=True)
class ResolverTerminalSelector:
    site: ObjectRelativeLocation
    terminator: str
    slot_virtual_address: int
    expected_pre_permissions: str
    resolver_family: str
    relocation_sha256: str
    resolver: ObjectRelativeLocation
    target: ObjectRelativeLocation

    def canonical_payload(self) -> dict[str, object]:
        if (
            type(self.site) is not ObjectRelativeLocation
            or self.terminator not in {"call_indirect", "jump_indirect"}
            or _uint(self.slot_virtual_address, "selector slot") < 0
            or self.expected_pre_permissions not in {"r--p", "rw-p"}
            or self.resolver_family
            not in {"ifunc_definition", "irelative_addend"}
            or type(self.resolver) is not ObjectRelativeLocation
            or type(self.target) is not ObjectRelativeLocation
        ):
            _fail("resolver terminal selector row is malformed")
        _digest(self.relocation_sha256, "selector relocation digest")
        return {
            "expected_pre_permissions": self.expected_pre_permissions,
            "relocation_sha256": self.relocation_sha256,
            "resolver": self.resolver.canonical_payload(),
            "resolver_family": self.resolver_family,
            "site": self.site.canonical_payload(),
            "slot_virtual_address": self.slot_virtual_address,
            "target": self.target.canonical_payload(),
            "terminator": self.terminator,
        }


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class ResolverTerminalSelectorPolicy:
    policy_sha256: str
    source_artifact_sha256: str
    selectors: tuple[ResolverTerminalSelector, ...]
    schema_version: int
    backend: str
    _raw: bytes = field(repr=False, compare=False)
    _identity: tuple[int, ...] = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(self, token: object, raw: bytes, identity: tuple[int, ...]) -> None:
        if token is not _POLICY_TOKEN:
            raise TypeError("resolver terminal selector is loader-minted")
        if type(raw) is not bytes or type(identity) is not tuple:
            _fail("resolver terminal selector loader inputs are malformed")
        try:
            payload = json.loads(raw, object_pairs_hook=_reject_pairs)
        except (json.JSONDecodeError, UnicodeDecodeError, RecursionError) as exc:
            raise MissingRipResolverTerminalError(
                "resolver terminal selector is not strict JSON"
            ) from exc
        if type(payload) is not dict or set(payload) != {
            "backend",
            "schema_version",
            "source_artifact_sha256",
            "selectors",
        }:
            _fail("resolver terminal selector fields differ")
        raw_rows = payload["selectors"]
        if (
            payload["backend"] != POLICY_BACKEND
            or type(payload["schema_version"]) is not int
            or payload["schema_version"] != SCHEMA_VERSION
            or payload["source_artifact_sha256"] != SOURCE_ARTIFACT_SHA256
            or type(raw_rows) is not list
            or len(raw_rows) != EXPECTED_SLOT_COUNT
        ):
            _fail("resolver terminal selector header differs")
        rows: list[ResolverTerminalSelector] = []
        for ordinal, item in enumerate(raw_rows):
            if type(item) is not dict or set(item) != {
                "expected_pre_permissions",
                "relocation_sha256",
                "resolver",
                "resolver_family",
                "site",
                "slot_virtual_address",
                "target",
                "terminator",
            }:
                _fail("resolver terminal selector row fields differ")
            rows.append(ResolverTerminalSelector(
                _location(item["site"], f"selector {ordinal} site"),
                item["terminator"],
                item["slot_virtual_address"],
                item["expected_pre_permissions"],
                item["resolver_family"],
                item["relocation_sha256"],
                _location(item["resolver"], f"selector {ordinal} resolver"),
                _location(item["target"], f"selector {ordinal} target"),
            ))
        selectors = tuple(rows)
        if (
            selectors != tuple(sorted(selectors))
            or len({row.site for row in selectors}) != len(selectors)
            or sum(row.expected_pre_permissions == "r--p" for row in selectors)
            != EXPECTED_READ_ONLY_COUNT
            or sum(row.expected_pre_permissions == "rw-p" for row in selectors)
            != EXPECTED_WRITABLE_COUNT
        ):
            _fail("resolver terminal selector ordering or counts differ")
        values = {
            "policy_sha256": _sha(raw),
            "source_artifact_sha256": payload["source_artifact_sha256"],
            "selectors": selectors,
            "schema_version": payload["schema_version"],
            "backend": payload["backend"],
            "_raw": raw,
            "_identity": identity,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        sources = (raw, identity, selectors)
        object.__setattr__(self, "_witness", _retain_mint(self, sources, raw))

    def canonical_bytes(self) -> bytes:
        sources = (self._raw, self._identity, self.selectors)
        if (
            type(self) is not ResolverTerminalSelectorPolicy
            or not _mint_is_current(self, self._witness, sources, self._raw)
            or self.policy_sha256 != POLICY_SHA256
            or _sha(self._raw) != POLICY_SHA256
            or self.source_artifact_sha256 != SOURCE_ARTIFACT_SHA256
            or self.schema_version != SCHEMA_VERSION
            or self.backend != POLICY_BACKEND
            or len(self.selectors) != EXPECTED_SLOT_COUNT
        ):
            _fail("resolver terminal selector is stale or forged")
        return self._raw

    def digest(self) -> str:
        return _sha(self.canonical_bytes())

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("ResolverTerminalSelectorPolicy cannot be serialized")


def load_missing_rip_resolver_terminal_selector() -> ResolverTerminalSelectorPolicy:
    raw, identity = _read_policy()
    if _sha(raw) != POLICY_SHA256:
        _fail("resolver terminal selector digest differs")
    result = ResolverTerminalSelectorPolicy(_POLICY_TOKEN, raw, identity)
    result.canonical_bytes()
    return result


@dataclass(frozen=True, order=True, slots=True)
class ResolverTerminalMonitorWord:
    selector: ResolverTerminalSelector
    runtime_address: int
    expected_value: int
    expected_value_sha256: str
    mapping_start: int
    mapping_end: int
    pre_permissions: str
    covered_by_ordinary_span: bool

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
            or self.pre_permissions != self.selector.expected_pre_permissions
            or type(self.covered_by_ordinary_span) is not bool
            or self.covered_by_ordinary_span
            is not (self.pre_permissions == "rw-p")
        ):
            _fail("resolver terminal monitor word is malformed")
        return [
            self.selector.canonical_payload(),
            self.runtime_address,
            self.expected_value,
            self.expected_value_sha256,
            self.mapping_start,
            self.mapping_end,
            self.pre_permissions,
            self.covered_by_ordinary_span,
        ]


def _derive_words(
    policy: ResolverTerminalSelectorPolicy,
    inventory: RuntimeResolverCandidateInventory,
    ordinary_plan: OrdinaryPltSlotProtectionPlan,
    *,
    validate_sources: bool = True,
) -> tuple[ResolverTerminalMonitorWord, ...]:
    if validate_sources:
        policy.canonical_bytes()
        ordinary_plan.canonical_bytes()
    root = inventory._root_seal
    if (
        type(root) is not RuntimeObjectSeal
        or root.snapshot_only is not True
        or ordinary_plan._source._source._source is not inventory
        or inventory.root_stopped_control_values_bound is not True
        or inventory.resolver_causality_bound is not False
        or inventory.slot_immutability_bound is not False
        or ordinary_plan.live_page_protection_observed is not False
        or ordinary_plan.post_root_slot_immutability_bound is not False
    ):
        _fail("resolver terminal sources crossed current-root lineage")
    candidates = {row.site: row for row in inventory.candidates}
    if (
        len(candidates) != len(inventory.candidates)
        or any(type(row) is not RuntimeResolverCandidate for row in candidates.values())
    ):
        _fail("current-root resolver candidates are duplicated or malformed")
    biases = dict(root.load_biases)
    if len(biases) != len(root.load_biases):
        _fail("current-root load biases are duplicated")
    maps = root.maps
    if type(maps) is not tuple or any(type(row) is not RuntimeObjectMap for row in maps):
        _fail("current-root resolver maps are malformed")
    spans = ordinary_plan.spans
    rows: list[ResolverTerminalMonitorWord] = []
    for selector in policy.selectors:
        candidate = candidates.get(selector.site)
        if type(candidate) is not RuntimeResolverCandidate:
            _fail("resolver terminal selector is absent from current G6H")
        candidate.__post_init__()
        if (
            candidate.terminator != selector.terminator
            or candidate.slot_virtual_address != selector.slot_virtual_address
            or candidate.family != selector.resolver_family
            or candidate.relocation_sha256 != selector.relocation_sha256
            or candidate.resolver != selector.resolver
            or candidate.target != selector.target
        ):
            _fail("resolver terminal selector differs from current G6H")
        source_bias = biases.get(selector.site.object_index)
        target_bias = biases.get(selector.target.object_index)
        if (
            type(source_bias) is not int
            or type(target_bias) is not int
            or source_bias > _UINT64_MAX - selector.slot_virtual_address
            or target_bias > _UINT64_MAX - selector.target.virtual_address
        ):
            _fail("resolver terminal current-root geometry overflows")
        address = source_bias + selector.slot_virtual_address
        value = target_bias + selector.target.virtual_address
        if (
            value != candidate.runtime_value
            or _sha(value.to_bytes(8, "little")) != candidate.runtime_value_sha256
        ):
            _fail("resolver terminal current-root value differs")
        containing = tuple(
            row for row in maps if row.start <= address and address + 8 <= row.end
        )
        if len(containing) != 1:
            _fail("resolver terminal word lacks one current-root map")
        mapping = containing[0]
        mapping.__post_init__()
        if mapping.permissions != selector.expected_pre_permissions:
            _fail("resolver terminal current-root permissions differ")
        page_start = address & ~(PAGE_SIZE - 1)
        covering = tuple(
            span
            for span in spans
            if span.start <= page_start
            and page_start + PAGE_SIZE <= span.end
            and span.mapping_start == mapping.start
            and span.mapping_end == mapping.end
        )
        must_cover = selector.expected_pre_permissions == "rw-p"
        if (len(covering) == 1) is not must_cover:
            _fail("resolver terminal ordinary-span overlap differs")
        rows.append(ResolverTerminalMonitorWord(
            selector,
            address,
            value,
            candidate.runtime_value_sha256,
            mapping.start,
            mapping.end,
            mapping.permissions,
            must_cover,
        ))
    result = tuple(sorted(rows))
    writable_pages = {
        row.runtime_address & ~(PAGE_SIZE - 1)
        for row in result
        if row.pre_permissions == "rw-p"
    }
    if (
        len(result) != EXPECTED_SLOT_COUNT
        or len({row.runtime_address for row in result}) != len(result)
        or sum(row.pre_permissions == "r--p" for row in result)
        != EXPECTED_READ_ONLY_COUNT
        or sum(row.pre_permissions == "rw-p" for row in result)
        != EXPECTED_WRITABLE_COUNT
        or len(writable_pages) != 1
    ):
        _fail("resolver terminal current-root coverage differs")
    return result


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class MissingRipResolverTerminalMonitorPlan:
    selector_policy_sha256: str
    source_artifact_sha256: str
    resolver_inventory_sha256: str
    ordinary_protection_plan_sha256: str
    words: tuple[ResolverTerminalMonitorWord, ...]
    slot_count: int
    read_only_count: int
    writable_count: int
    covered_page_count: int
    extra_mprotect_call_count: int
    plan_sha256: str
    schema_version: int
    backend: str
    current_root_lineage_bound: bool
    every_selector_bound: bool
    writable_slots_covered_by_ordinary_plan: bool
    terminal_pre_revalidation_required: bool
    terminal_post_revalidation_required: bool
    resolver_causality_bound: bool
    live_page_protection_observed: bool
    slot_immutability_bound: bool
    independent_rules_emitted: bool
    complete_decoder_graph: bool
    confinement_complete: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _policy: ResolverTerminalSelectorPolicy = field(repr=False, compare=False)
    _inventory: RuntimeResolverCandidateInventory = field(repr=False, compare=False)
    _ordinary_plan: OrdinaryPltSlotProtectionPlan = field(repr=False, compare=False)
    _source_states: tuple[bytes, bytes, bytes] = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        policy: ResolverTerminalSelectorPolicy,
        inventory: RuntimeResolverCandidateInventory,
        ordinary_plan: OrdinaryPltSlotProtectionPlan,
        words: tuple[ResolverTerminalMonitorWord, ...],
        source_states: tuple[bytes, bytes, bytes],
    ) -> None:
        if token is not _PLAN_TOKEN:
            raise TypeError("resolver terminal monitor plan is factory-minted")
        values: dict[str, object] = {
            "selector_policy_sha256": policy.policy_sha256,
            "source_artifact_sha256": policy.source_artifact_sha256,
            "resolver_inventory_sha256": inventory.digest(),
            "ordinary_protection_plan_sha256": ordinary_plan.plan_sha256,
            "words": words,
            "slot_count": len(words),
            "read_only_count": sum(row.pre_permissions == "r--p" for row in words),
            "writable_count": sum(row.pre_permissions == "rw-p" for row in words),
            "covered_page_count": len({
                row.runtime_address & ~(PAGE_SIZE - 1)
                for row in words
                if row.pre_permissions == "rw-p"
            }),
            "extra_mprotect_call_count": 0,
            "plan_sha256": "",
            "schema_version": SCHEMA_VERSION,
            "backend": PLAN_BACKEND,
            "current_root_lineage_bound": True,
            "every_selector_bound": True,
            "writable_slots_covered_by_ordinary_plan": True,
            "terminal_pre_revalidation_required": True,
            "terminal_post_revalidation_required": True,
            "resolver_causality_bound": False,
            "live_page_protection_observed": False,
            "slot_immutability_bound": False,
            "independent_rules_emitted": False,
            "complete_decoder_graph": False,
            "confinement_complete": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "non_authoritative": True,
            "_policy": policy,
            "_inventory": inventory,
            "_ordinary_plan": ordinary_plan,
            "_source_states": source_states,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "plan_sha256", _sha(_PLAN_DOMAIN + self._unsigned_bytes()))
        state = self._state_bytes()
        sources = (policy, inventory, ordinary_plan, words, source_states)
        object.__setattr__(self, "_witness", _retain_mint(self, sources, state))

    def _payload(self, *, include_digest: bool) -> dict[str, object]:
        payload: dict[str, object] = {
            "backend": self.backend,
            "counts": [
                self.slot_count,
                self.read_only_count,
                self.writable_count,
                self.covered_page_count,
                self.extra_mprotect_call_count,
            ],
            "flags": {
                name: getattr(self, name)
                for name in (
                    "current_root_lineage_bound",
                    "every_selector_bound",
                    "writable_slots_covered_by_ordinary_plan",
                    "terminal_pre_revalidation_required",
                    "terminal_post_revalidation_required",
                    "resolver_causality_bound",
                    "live_page_protection_observed",
                    "slot_immutability_bound",
                    "independent_rules_emitted",
                    "complete_decoder_graph",
                    "confinement_complete",
                    "verifier_authority",
                    "rollout_authority",
                    "test_evolution_authority",
                    "non_authoritative",
                )
            },
            "ordinary_protection_plan_sha256": self.ordinary_protection_plan_sha256,
            "resolver_inventory_sha256": self.resolver_inventory_sha256,
            "schema_version": self.schema_version,
            "selector_policy_sha256": self.selector_policy_sha256,
            "source_artifact_sha256": self.source_artifact_sha256,
            "words": [row.canonical_payload() for row in self.words],
        }
        if include_digest:
            payload["plan_sha256"] = self.plan_sha256
        return payload

    def _unsigned_bytes(self) -> bytes:
        return _canonical(self._payload(include_digest=False))

    def _state_bytes(self) -> bytes:
        return _canonical(self._payload(include_digest=True))

    def canonical_bytes(self) -> bytes:
        policy_state = self._policy.canonical_bytes()
        ordinary_state = self._ordinary_plan.canonical_bytes()
        inventory_state = self._inventory._canonical_bytes_without_source_revalidation(
            None
        )
        words = _derive_words(
            self._policy,
            self._inventory,
            self._ordinary_plan,
            validate_sources=False,
        )
        state = self._state_bytes()
        sources = (
            self._policy,
            self._inventory,
            self._ordinary_plan,
            self.words,
            self._source_states,
        )
        true_flags = (
            "current_root_lineage_bound",
            "every_selector_bound",
            "writable_slots_covered_by_ordinary_plan",
            "terminal_pre_revalidation_required",
            "terminal_post_revalidation_required",
            "non_authoritative",
        )
        false_flags = (
            "resolver_causality_bound",
            "live_page_protection_observed",
            "slot_immutability_bound",
            "independent_rules_emitted",
            "complete_decoder_graph",
            "confinement_complete",
            "verifier_authority",
            "rollout_authority",
            "test_evolution_authority",
        )
        if (
            not self._fast_validate(sources=sources, state=state)
            or not hmac.compare_digest(policy_state, self._source_states[0])
            or not hmac.compare_digest(inventory_state, self._source_states[1])
            or not hmac.compare_digest(ordinary_state, self._source_states[2])
            or words != self.words
            or self.slot_count != EXPECTED_SLOT_COUNT
            or self.read_only_count != EXPECTED_READ_ONLY_COUNT
            or self.writable_count != EXPECTED_WRITABLE_COUNT
            or self.covered_page_count != 1
            or self.extra_mprotect_call_count != 0
            or self.plan_sha256 != _sha(_PLAN_DOMAIN + self._unsigned_bytes())
            or self.schema_version != SCHEMA_VERSION
            or self.backend != PLAN_BACKEND
            or any(getattr(self, name) is not True for name in true_flags)
            or any(getattr(self, name) is not False for name in false_flags)
        ):
            _fail("resolver terminal monitor plan is stale or forged")
        return state

    def _fast_validate(
        self,
        *,
        sources: tuple[object, ...] | None = None,
        state: bytes | None = None,
    ) -> bool:
        """Check this process-local mint without recursively walking sources."""

        if state is None:
            state = self._state_bytes()
        if sources is None:
            sources = (
                self._policy,
                self._inventory,
                self._ordinary_plan,
                self.words,
                self._source_states,
            )
        return bool(
            type(self) is MissingRipResolverTerminalMonitorPlan
            and _mint_is_current(self, self._witness, sources, state)
            and self.plan_sha256 == _sha(_PLAN_DOMAIN + self._unsigned_bytes())
        )

    def digest(self) -> str:
        return _sha(self.canonical_bytes())

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("MissingRipResolverTerminalMonitorPlan cannot be serialized")


def bind_missing_rip_resolver_terminal_monitor_plan(
    policy: ResolverTerminalSelectorPolicy,
    inventory: RuntimeResolverCandidateInventory,
    ordinary_plan: OrdinaryPltSlotProtectionPlan,
) -> MissingRipResolverTerminalMonitorPlan:
    """Remint all selected words from the exact current decoder root."""

    if type(policy) is not ResolverTerminalSelectorPolicy:
        raise TypeError("policy must be one exact resolver terminal selector")
    if type(inventory) is not RuntimeResolverCandidateInventory:
        raise TypeError("inventory must be one exact current G6H inventory")
    if type(ordinary_plan) is not OrdinaryPltSlotProtectionPlan:
        raise TypeError("ordinary_plan must be one exact current protection plan")
    policy_state = policy.canonical_bytes()
    ordinary_state = ordinary_plan.canonical_bytes()
    inventory_state = inventory._canonical_bytes_without_source_revalidation(None)
    source_states = (policy_state, inventory_state, ordinary_state)
    words = _derive_words(
        policy,
        inventory,
        ordinary_plan,
        validate_sources=False,
    )
    result = MissingRipResolverTerminalMonitorPlan(
        _PLAN_TOKEN,
        policy,
        inventory,
        ordinary_plan,
        words,
        source_states,
    )
    if not result._fast_validate():
        _fail("resolver terminal monitor plan failed local mint validation")
    return result


__all__ = [
    "EXPECTED_READ_ONLY_COUNT",
    "EXPECTED_SLOT_COUNT",
    "EXPECTED_WRITABLE_COUNT",
    "MissingRipResolverTerminalError",
    "MissingRipResolverTerminalMonitorPlan",
    "PLAN_BACKEND",
    "POLICY_BACKEND",
    "POLICY_SHA256",
    "ResolverTerminalMonitorWord",
    "ResolverTerminalSelector",
    "ResolverTerminalSelectorPolicy",
    "SCHEMA_VERSION",
    "bind_missing_rip_resolver_terminal_monitor_plan",
    "load_missing_rip_resolver_terminal_selector",
]
