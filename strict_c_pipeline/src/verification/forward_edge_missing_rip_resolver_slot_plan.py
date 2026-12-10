"""Exact stopped-root protection plan for G6I10D resolver slots.

This diagnostic classifies every exact-site G6I10D resolver opportunity by
the mapping that contains its eight-byte slot.  Slots already in ``r--p``
mappings require only terminal revalidation; slots in ``rw-p`` mappings are
grouped into exact pages and minimal same-mapping ``mprotect(PROT_READ)``
spans.

The result is a plan, not live evidence.  It proves neither resolver causality
nor post-root immutability and emits no indirect-site rule.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
import re
import threading
from typing import NoReturn
import weakref

from .forward_edge_live_decoder import ObjectRelativeLocation
from .forward_edge_missing_rip_resolver_provenance import (
    MissingRipResolverProvenanceDisposition,
    MissingRipResolverProvenanceInventory,
)
from .forward_edge_runtime_object_bijection import (
    RuntimeObjectMap,
    RuntimeObjectSeal,
)
from .forward_edge_runtime_resolver_candidates import RuntimeResolverCandidate


SCHEMA_VERSION = 1
BACKEND = "missing-rip-resolver-slot-protection-plan-x86_64-v1"
PAGE_SIZE = 4_096
PROTECTION = "r--p"
MAX_SLOTS = 4_096
MAX_PAGES = 4_096
_UINT64_MAX = (1 << 64) - 1
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_DOMAIN = b"c-models-missing-rip-resolver-slot-protection-plan-v1\0"
_TOKEN = object()
_MINT_LOCK = threading.Lock()
_MINTS: dict[
    int,
    tuple[weakref.ReferenceType[object], object, tuple[object, ...], bytes],
] = {}
_ACTIONS = ("already_read_only", "requires_mprotect_read")
_FALSE_FLAGS = (
    "resolver_causality_bound",
    "live_page_protection_observed",
    "slot_immutability_bound",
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


class MissingRipResolverSlotPlanError(RuntimeError):
    """Resolver-slot protection planning failed closed."""


def _fail(message: str) -> NoReturn:
    raise MissingRipResolverSlotPlanError(message)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _digest(value: object, label: str) -> str:
    if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
        _fail(f"{label} is malformed")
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
        raise MissingRipResolverSlotPlanError(
            "resolver slot plan is not canonical JSON"
        ) from exc


def _retain_mint(
    owner: object,
    sources: tuple[object, ...],
    state: bytes,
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
            _fail("resolver slot protection mint identity collided")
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


def _location(value: ObjectRelativeLocation) -> list[int]:
    if type(value) is not ObjectRelativeLocation:
        _fail("resolver slot plan location has the wrong exact type")
    return value.canonical_payload()


@dataclass(frozen=True, order=True, slots=True)
class ResolverSlotProtectionDisposition:
    """One exact resolver slot and its stopped-root protection action."""

    site: ObjectRelativeLocation
    terminator: str
    slot_virtual_address: int
    runtime_address: int
    expected_value: int
    expected_value_sha256: str
    resolver_family: str
    relocation_sha256: str
    resolver: ObjectRelativeLocation
    target: ObjectRelativeLocation
    mapping_start: int
    mapping_end: int
    mapping_permissions: str
    action: str

    def __post_init__(self) -> None:
        if (
            type(self.site) is not ObjectRelativeLocation
            or self.terminator not in {"call_indirect", "jump_indirect"}
            or type(self.slot_virtual_address) is not int
            or not 0 <= self.slot_virtual_address <= _UINT64_MAX
            or type(self.runtime_address) is not int
            or not 0 < self.runtime_address <= _UINT64_MAX - 7
            or type(self.expected_value) is not int
            or not 0 < self.expected_value <= _UINT64_MAX
            or self.resolver_family
            not in {"ifunc_definition", "irelative_addend"}
            or type(self.resolver) is not ObjectRelativeLocation
            or type(self.target) is not ObjectRelativeLocation
            or type(self.mapping_start) is not int
            or type(self.mapping_end) is not int
            or not 0 < self.mapping_start <= self.runtime_address
            or self.runtime_address + 8 > self.mapping_end
            or self.mapping_permissions not in {"r--p", "rw-p"}
            or self.action not in _ACTIONS
            or (self.mapping_permissions == "r--p")
            != (self.action == "already_read_only")
        ):
            raise ValueError("resolver slot protection disposition is malformed")
        _digest(self.expected_value_sha256, "resolver slot value digest")
        _digest(self.relocation_sha256, "resolver slot relocation digest")
        if (
            _sha(self.expected_value.to_bytes(8, "little"))
            != self.expected_value_sha256
        ):
            raise ValueError("resolver slot value digest differs")

    def canonical_payload(self) -> list[object]:
        self.__post_init__()
        return [
            _location(self.site),
            self.terminator,
            self.slot_virtual_address,
            self.runtime_address,
            self.expected_value,
            self.expected_value_sha256,
            self.resolver_family,
            self.relocation_sha256,
            _location(self.resolver),
            _location(self.target),
            self.mapping_start,
            self.mapping_end,
            self.mapping_permissions,
            self.action,
        ]


@dataclass(frozen=True, order=True, slots=True)
class ResolverSlotProtectionPage:
    """One writable page containing resolver slots that must become read-only."""

    start: int
    end: int
    mapping_start: int
    mapping_end: int
    slots: tuple[ResolverSlotProtectionDisposition, ...]

    def __post_init__(self) -> None:
        if (
            type(self.start) is not int
            or self.start <= 0
            or self.start % PAGE_SIZE != 0
            or type(self.end) is not int
            or self.end != self.start + PAGE_SIZE
            or type(self.mapping_start) is not int
            or type(self.mapping_end) is not int
            or not 0 < self.mapping_start <= self.start
            or self.end > self.mapping_end
            or type(self.slots) is not tuple
            or not self.slots
            or any(
                type(row) is not ResolverSlotProtectionDisposition
                or row.action != "requires_mprotect_read"
                or row.mapping_start != self.mapping_start
                or row.mapping_end != self.mapping_end
                or row.runtime_address < self.start
                or row.runtime_address + 8 > self.end
                for row in self.slots
            )
            or self.slots != tuple(sorted(self.slots))
            or len({row.runtime_address for row in self.slots}) != len(self.slots)
        ):
            raise ValueError("resolver slot protection page is malformed")

    def canonical_payload(self) -> list[object]:
        self.__post_init__()
        return [
            self.start,
            self.end,
            self.mapping_start,
            self.mapping_end,
            [row.canonical_payload() for row in self.slots],
        ]


@dataclass(frozen=True, order=True, slots=True)
class ResolverSlotProtectionSpan:
    """One minimal same-mapping mprotect span."""

    start: int
    end: int
    mapping_start: int
    mapping_end: int
    page_count: int
    protection: str

    def __post_init__(self) -> None:
        if (
            type(self.start) is not int
            or self.start <= 0
            or self.start % PAGE_SIZE != 0
            or type(self.end) is not int
            or self.end <= self.start
            or self.end % PAGE_SIZE != 0
            or type(self.mapping_start) is not int
            or type(self.mapping_end) is not int
            or not 0 < self.mapping_start <= self.start
            or self.end > self.mapping_end
            or type(self.page_count) is not int
            or self.page_count != (self.end - self.start) // PAGE_SIZE
            or self.protection != PROTECTION
        ):
            raise ValueError("resolver slot protection span is malformed")

    def canonical_payload(self) -> list[object]:
        self.__post_init__()
        return [
            self.start,
            self.end,
            self.mapping_start,
            self.mapping_end,
            self.page_count,
            self.protection,
        ]


def _coalesce(
    pages: tuple[ResolverSlotProtectionPage, ...],
) -> tuple[ResolverSlotProtectionSpan, ...]:
    spans: list[ResolverSlotProtectionSpan] = []
    for page in pages:
        page.__post_init__()
        if (
            spans
            and spans[-1].end == page.start
            and spans[-1].mapping_start == page.mapping_start
            and spans[-1].mapping_end == page.mapping_end
        ):
            previous = spans.pop()
            spans.append(ResolverSlotProtectionSpan(
                previous.start,
                page.end,
                previous.mapping_start,
                previous.mapping_end,
                previous.page_count + 1,
                PROTECTION,
            ))
        else:
            spans.append(ResolverSlotProtectionSpan(
                page.start,
                page.end,
                page.mapping_start,
                page.mapping_end,
                1,
                PROTECTION,
            ))
    result = tuple(spans)
    if sum(row.page_count for row in result) != len(pages):
        _fail("resolver slot page coalescing lost a page")
    return result


def _derive(
    source: MissingRipResolverProvenanceInventory,
    *,
    source_bytes: bytes | None = None,
) -> tuple[
    bytes,
    tuple[ResolverSlotProtectionDisposition, ...],
    tuple[ResolverSlotProtectionPage, ...],
    tuple[ResolverSlotProtectionSpan, ...],
]:
    if type(source) is not MissingRipResolverProvenanceInventory:
        raise TypeError("source must be one exact G6I10D inventory")
    if source_bytes is None:
        source_bytes = source.canonical_bytes()
    elif type(source_bytes) is not bytes:
        raise TypeError("source_bytes must be exact validated bytes")
    resolver_inventory = source._resolver_inventory
    root_seal = resolver_inventory._root_seal
    if (
        type(root_seal) is not RuntimeObjectSeal
        or root_seal.snapshot_only is not True
        or source.root_resolver_provenance_bound is not True
        or source.resolver_causality_bound is not False
        or source.slot_immutability_bound is not False
        or source.independent_rules_emitted is not False
        or source.target_inference_performed is not False
        or type(source.exact_site_candidate_count) is not int
        or source.exact_site_candidate_count <= 0
        or source.exact_site_candidate_count > MAX_SLOTS
    ):
        _fail("resolver slot plan source lineage or authority boundary differs")
    maps = root_seal.maps
    load_biases = root_seal.load_biases
    candidate_rows = resolver_inventory.candidates
    if (
        type(maps) is not tuple
        or any(type(row) is not RuntimeObjectMap for row in maps)
        or maps != tuple(sorted(maps))
        or type(load_biases) is not tuple
        or any(
            type(row) is not tuple
            or len(row) != 2
            or type(row[0]) is not int
            or type(row[1]) is not int
            for row in load_biases
        )
        or type(candidate_rows) is not tuple
        or any(type(row) is not RuntimeResolverCandidate for row in candidate_rows)
    ):
        _fail("resolver slot stopped-root inputs are malformed")
    biases = dict(load_biases)
    if len(biases) != len(load_biases):
        _fail("resolver slot stopped-root load biases are duplicated")
    candidates = {row.site: row for row in candidate_rows}
    if len(candidates) != len(candidate_rows):
        _fail("resolver slot stopped-root candidates are duplicated")

    rows: list[ResolverSlotProtectionDisposition] = []
    grouped: dict[tuple[int, int, int], list[ResolverSlotProtectionDisposition]] = {}
    for disposition in source.dispositions:
        disposition.__post_init__()
        if disposition.match_kind != "exact_site_candidate":
            continue
        candidate = candidates.get(disposition.site)
        if type(candidate) is not RuntimeResolverCandidate:
            _fail("exact resolver opportunity lacks its G6H candidate")
        candidate.__post_init__()
        if (
            disposition.source_site != candidate.site
            or disposition.terminator != candidate.terminator
            or disposition.slot_virtual_address != candidate.slot_virtual_address
            or disposition.resolver_family != candidate.family
            or disposition.relocation_sha256 != candidate.relocation_sha256
            or disposition.resolver != candidate.resolver
            or disposition.target != candidate.target
        ):
            _fail("exact resolver opportunity differs from its G6H candidate")
        source_bias = biases.get(candidate.site.object_index)
        target_bias = biases.get(candidate.target.object_index)
        if (
            type(source_bias) is not int
            or type(target_bias) is not int
            or source_bias > _UINT64_MAX - candidate.slot_virtual_address
            or target_bias > _UINT64_MAX - candidate.target.virtual_address
        ):
            _fail("resolver slot load-bias geometry is malformed")
        runtime_address = source_bias + candidate.slot_virtual_address
        expected_value = target_bias + candidate.target.virtual_address
        if (
            expected_value != candidate.runtime_value
            or _sha(expected_value.to_bytes(8, "little"))
            != candidate.runtime_value_sha256
        ):
            _fail("resolver slot stopped value differs from exact target geometry")
        slot_maps = tuple(
            row for row in maps
            if row.start <= runtime_address and runtime_address + 8 <= row.end
        )
        if len(slot_maps) != 1:
            _fail("resolver slot lacks one exact stopped-root mapping")
        slot_map = slot_maps[0]
        try:
            slot_map.__post_init__()
        except ValueError as exc:
            raise MissingRipResolverSlotPlanError(
                "resolver slot stopped-root mapping is stale"
            ) from exc
        if slot_map.permissions not in {"r--p", "rw-p"}:
            _fail("resolver slot mapping has unsupported permissions")
        row = ResolverSlotProtectionDisposition(
            candidate.site,
            candidate.terminator,
            candidate.slot_virtual_address,
            runtime_address,
            expected_value,
            candidate.runtime_value_sha256,
            candidate.family,
            candidate.relocation_sha256,
            candidate.resolver,
            candidate.target,
            slot_map.start,
            slot_map.end,
            slot_map.permissions,
            (
                "already_read_only"
                if slot_map.permissions == "r--p"
                else "requires_mprotect_read"
            ),
        )
        rows.append(row)
        if row.action == "requires_mprotect_read":
            page_start = runtime_address & ~(PAGE_SIZE - 1)
            page_end = page_start + PAGE_SIZE
            if (
                page_start <= 0
                or page_end > _UINT64_MAX
                or runtime_address + 8 > page_end
                or slot_map.start > page_start
                or page_end > slot_map.end
            ):
                _fail("writable resolver slot is not contained by one exact page")
            grouped.setdefault(
                (page_start, slot_map.start, slot_map.end), []
            ).append(row)

    dispositions = tuple(sorted(rows))
    if (
        len(dispositions) != source.exact_site_candidate_count
        or len({row.site for row in dispositions}) != len(dispositions)
        or len({row.runtime_address for row in dispositions}) != len(dispositions)
    ):
        _fail("resolver slot plan coverage is incomplete or duplicated")
    pages = tuple(sorted(
        ResolverSlotProtectionPage(
            page_start,
            page_start + PAGE_SIZE,
            mapping_start,
            mapping_end,
            tuple(sorted(page_rows)),
        )
        for (page_start, mapping_start, mapping_end), page_rows in grouped.items()
    ))
    if (
        len(pages) > MAX_PAGES
        or sum(len(page.slots) for page in pages)
        != sum(row.action == "requires_mprotect_read" for row in dispositions)
    ):
        _fail("resolver slot protection pages are incomplete")
    return source_bytes, dispositions, pages, _coalesce(pages)


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class MissingRipResolverSlotProtectionPlan:
    """Factory-minted plan that retains the exact G6I10D stopped-root lineage."""

    source_inventory_sha256: str
    dispositions: tuple[ResolverSlotProtectionDisposition, ...]
    pages: tuple[ResolverSlotProtectionPage, ...]
    spans: tuple[ResolverSlotProtectionSpan, ...]
    slot_count: int
    already_read_only_count: int
    writable_slot_count: int
    page_count: int
    mprotect_call_count: int
    page_size: int
    plan_sha256: str
    schema_version: int
    backend: str
    exact_g6i10d_g6h_lineage_retained: bool
    every_exact_candidate_covered: bool
    stopped_root_mapping_permissions_bound: bool
    stopped_root_values_bound: bool
    page_geometry_bound: bool
    coalesced_mprotect_spans_bound: bool
    terminal_slot_revalidation_required: bool
    terminal_map_revalidation_required: bool
    read_only_mprotect_required: bool
    root_state_restoration_required: bool
    kill_all_filter_required_after_protection: bool
    non_authoritative: bool
    resolver_causality_bound: bool
    live_page_protection_observed: bool
    slot_immutability_bound: bool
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
    _source: MissingRipResolverProvenanceInventory = field(
        repr=False, compare=False
    )
    _source_bytes: bytes = field(repr=False, compare=False)
    _state: bytes = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        source: MissingRipResolverProvenanceInventory,
        components: tuple[object, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("MissingRipResolverSlotProtectionPlan is factory-minted")
        source_bytes, dispositions, pages, spans = components
        writable_count = sum(
            row.action == "requires_mprotect_read" for row in dispositions
        )
        values: dict[str, object] = {
            "source_inventory_sha256": _sha(source_bytes),
            "dispositions": dispositions,
            "pages": pages,
            "spans": spans,
            "slot_count": len(dispositions),
            "already_read_only_count": len(dispositions) - writable_count,
            "writable_slot_count": writable_count,
            "page_count": len(pages),
            "mprotect_call_count": len(spans),
            "page_size": PAGE_SIZE,
            "plan_sha256": "",
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "exact_g6i10d_g6h_lineage_retained": True,
            "every_exact_candidate_covered": True,
            "stopped_root_mapping_permissions_bound": True,
            "stopped_root_values_bound": True,
            "page_geometry_bound": True,
            "coalesced_mprotect_spans_bound": True,
            "terminal_slot_revalidation_required": True,
            "terminal_map_revalidation_required": True,
            "read_only_mprotect_required": writable_count > 0,
            "root_state_restoration_required": True,
            "kill_all_filter_required_after_protection": True,
            "non_authoritative": True,
            **{name: False for name in _FALSE_FLAGS},
            "_source": source,
            "_source_bytes": source_bytes,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "plan_sha256",
            _sha(_DOMAIN + self._unsigned_bytes()),
        )
        state = _canonical(self._payload(include_digest=True))
        object.__setattr__(self, "_state", state)
        sources = (
            source,
            source_bytes,
            dispositions,
            pages,
            spans,
            state,
        )
        object.__setattr__(
            self,
            "_witness",
            _retain_mint(self, sources, state),
        )

    def _payload(self, *, include_digest: bool) -> dict[str, object]:
        payload: dict[str, object] = {
            "backend": self.backend,
            "counts": {
                "already_read_only": self.already_read_only_count,
                "mprotect_calls": self.mprotect_call_count,
                "pages": self.page_count,
                "slots": self.slot_count,
                "writable_slots": self.writable_slot_count,
            },
            "dispositions": [
                row.canonical_payload() for row in self.dispositions
            ],
            "flags": {
                "exact_g6i10d_g6h_lineage_retained": (
                    self.exact_g6i10d_g6h_lineage_retained
                ),
                "every_exact_candidate_covered": (
                    self.every_exact_candidate_covered
                ),
                "stopped_root_mapping_permissions_bound": (
                    self.stopped_root_mapping_permissions_bound
                ),
                "stopped_root_values_bound": self.stopped_root_values_bound,
                "page_geometry_bound": self.page_geometry_bound,
                "coalesced_mprotect_spans_bound": (
                    self.coalesced_mprotect_spans_bound
                ),
                "terminal_slot_revalidation_required": (
                    self.terminal_slot_revalidation_required
                ),
                "terminal_map_revalidation_required": (
                    self.terminal_map_revalidation_required
                ),
                "read_only_mprotect_required": (
                    self.read_only_mprotect_required
                ),
                "root_state_restoration_required": (
                    self.root_state_restoration_required
                ),
                "kill_all_filter_required_after_protection": (
                    self.kill_all_filter_required_after_protection
                ),
                "non_authoritative": self.non_authoritative,
                **{name: getattr(self, name) for name in _FALSE_FLAGS},
            },
            "page_size": self.page_size,
            "pages": [row.canonical_payload() for row in self.pages],
            "schema_version": self.schema_version,
            "source_inventory_sha256": self.source_inventory_sha256,
            "spans": [row.canonical_payload() for row in self.spans],
        }
        if include_digest:
            payload["plan_sha256"] = self.plan_sha256
        return payload

    def _unsigned_bytes(self) -> bytes:
        return _canonical(self._payload(include_digest=False))

    def canonical_bytes(self) -> bytes:
        current = _derive(self._source)
        state = _canonical(self._payload(include_digest=True))
        sources = (
            self._source,
            self._source_bytes,
            self.dispositions,
            self.pages,
            self.spans,
            self._state,
        )
        expected_true = (
            "exact_g6i10d_g6h_lineage_retained",
            "every_exact_candidate_covered",
            "stopped_root_mapping_permissions_bound",
            "stopped_root_values_bound",
            "page_geometry_bound",
            "coalesced_mprotect_spans_bound",
            "terminal_slot_revalidation_required",
            "terminal_map_revalidation_required",
            "root_state_restoration_required",
            "kill_all_filter_required_after_protection",
        )
        if (
            type(self) is not MissingRipResolverSlotProtectionPlan
            or not _mint_is_current(self, self._witness, sources, state)
            or not hmac.compare_digest(state, self._state)
            or current[0] != self._source_bytes
            or current[1] != self.dispositions
            or current[2] != self.pages
            or current[3] != self.spans
            or self.source_inventory_sha256 != _sha(current[0])
            or self.slot_count != len(self.dispositions)
            or self.already_read_only_count
            != sum(row.action == "already_read_only" for row in self.dispositions)
            or self.writable_slot_count
            != sum(row.action == "requires_mprotect_read" for row in self.dispositions)
            or self.page_count != len(self.pages)
            or self.mprotect_call_count != len(self.spans)
            or self.page_size != PAGE_SIZE
            or self.schema_version != SCHEMA_VERSION
            or self.backend != BACKEND
            or any(getattr(self, name) is not True for name in expected_true)
            or self.read_only_mprotect_required is not (self.writable_slot_count > 0)
            or self.non_authoritative is not True
            or any(getattr(self, name) is not False for name in _FALSE_FLAGS)
            or self.plan_sha256 != _sha(_DOMAIN + self._unsigned_bytes())
        ):
            _fail("resolver slot protection plan is stale or forged")
        return self._state

    def digest(self) -> str:
        return _sha(self.canonical_bytes())

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("MissingRipResolverSlotProtectionPlan cannot be serialized")


def plan_missing_rip_resolver_slot_protection(
    source: MissingRipResolverProvenanceInventory,
) -> MissingRipResolverSlotProtectionPlan:
    """Classify exact G6I10D slots and bind required terminal work."""

    if type(source) is not MissingRipResolverProvenanceInventory:
        raise TypeError("source must be one exact G6I10D inventory")
    source_bytes = source.canonical_bytes()
    components = _derive(source, source_bytes=source_bytes)
    result = MissingRipResolverSlotProtectionPlan(_TOKEN, source, components)
    state = _canonical(result._payload(include_digest=True))
    sources = (
        source,
        result._source_bytes,
        result.dispositions,
        result.pages,
        result.spans,
        result._state,
    )
    if (
        not _mint_is_current(result, result._witness, sources, state)
        or not hmac.compare_digest(state, result._state)
        or result.plan_sha256 != _sha(_DOMAIN + result._unsigned_bytes())
    ):
        _fail("resolver slot protection plan failed local mint validation")
    return result


__all__ = [
    "BACKEND",
    "MAX_PAGES",
    "MAX_SLOTS",
    "MissingRipResolverSlotPlanError",
    "MissingRipResolverSlotProtectionPlan",
    "PAGE_SIZE",
    "PROTECTION",
    "ResolverSlotProtectionDisposition",
    "ResolverSlotProtectionPage",
    "ResolverSlotProtectionSpan",
    "SCHEMA_VERSION",
    "plan_missing_rip_resolver_slot_protection",
]
