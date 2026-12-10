"""Exact page-protection plan for authenticated ordinary-PLT slots.

G6I4 authenticates one diagnostic excursion through every ordinary-PLT slot,
but the stopped mappings are still writable.  This module derives the exact
``mprotect(PROT_READ)`` work needed before a later live parent may claim those
slot values are immutable.  It covers every eligible slot exactly once,
retains its stopped value and mapping, and coalesces adjacent pages only within
one mapping.

The result is a plan, not an observation.  It emits no indirect-site rule and
does not claim post-root immutability, history, confinement, or authority.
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

from .forward_edge_dynamic_plt_slot_trace import (
    DynamicPltSlotPlanInventory,
)
from .forward_edge_live_decoder import ObjectRelativeLocation
from .forward_edge_ordinary_plt_slot_census import OrdinaryPltSlotEvidence


SCHEMA_VERSION = 1
BACKEND = "ordinary-plt-post-root-page-protection-plan-x86_64-v1"
PAGE_SIZE = 4_096
PROTECTION = "r--p"
MAX_SLOTS = 4_096
MAX_PAGES = 4_096
_UINT64_MAX = (1 << 64) - 1
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_DOMAIN = b"c-models-ordinary-plt-slot-protection-plan-v1\0"
_TOKEN = object()
_MINT_LOCK = threading.Lock()
_MINTS: dict[
    int,
    tuple[weakref.ReferenceType[object], object, tuple[object, ...], bytes],
] = {}


class OrdinaryPltSlotProtectionError(RuntimeError):
    """Ordinary-PLT page-protection planning failed closed."""


def _fail(message: str) -> NoReturn:
    raise OrdinaryPltSlotProtectionError(message)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _digest(value: object, label: str) -> str:
    if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
        _fail(f"{label} is malformed")
    return value


def _canonical_bytes(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise OrdinaryPltSlotProtectionError(
            "ordinary PLT protection evidence is not canonical JSON"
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
            _fail("ordinary PLT protection mint identity collided")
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


def _location_payload(value: ObjectRelativeLocation) -> list[int]:
    if type(value) is not ObjectRelativeLocation:
        _fail("ordinary PLT protection location has the wrong exact type")
    return value.canonical_payload()


@dataclass(frozen=True, order=True, slots=True)
class ProtectedSlotWord:
    """One exact eight-byte slot retained by a protection page."""

    runtime_address: int
    expected_value: int
    expected_value_sha256: str
    site: ObjectRelativeLocation
    relocation_sha256: str

    def __post_init__(self) -> None:
        if (
            type(self.runtime_address) is not int
            or not 0 < self.runtime_address <= _UINT64_MAX - 7
            or type(self.expected_value) is not int
            or not 0 < self.expected_value <= _UINT64_MAX
            or type(self.site) is not ObjectRelativeLocation
        ):
            raise ValueError("protected ordinary PLT slot word is malformed")
        _digest(self.expected_value_sha256, "protected slot value")
        _digest(self.relocation_sha256, "protected slot relocation")
        if (
            _sha(self.expected_value.to_bytes(8, "little"))
            != self.expected_value_sha256
        ):
            raise ValueError("protected ordinary PLT slot value digest differs")

    def canonical_payload(self) -> list[object]:
        self.__post_init__()
        return [
            self.runtime_address,
            self.expected_value,
            self.expected_value_sha256,
            _location_payload(self.site),
            self.relocation_sha256,
        ]


@dataclass(frozen=True, order=True, slots=True)
class SlotProtectionPage:
    """One exact writable runtime page that must become read-only."""

    start: int
    end: int
    mapping_start: int
    mapping_end: int
    mapping_permissions: str
    slots: tuple[ProtectedSlotWord, ...]

    def __post_init__(self) -> None:
        if (
            type(self.start) is not int
            or self.start <= 0
            or self.start % PAGE_SIZE != 0
            or type(self.end) is not int
            or self.end != self.start + PAGE_SIZE
            or self.end > _UINT64_MAX
            or type(self.mapping_start) is not int
            or type(self.mapping_end) is not int
            or not 0 < self.mapping_start <= self.start
            or self.end > self.mapping_end
            or self.mapping_permissions != "rw-p"
            or type(self.slots) is not tuple
            or not self.slots
            or any(type(item) is not ProtectedSlotWord for item in self.slots)
            or self.slots != tuple(sorted(self.slots))
            or len({item.runtime_address for item in self.slots})
            != len(self.slots)
            or any(
                item.runtime_address < self.start
                or item.runtime_address + 8 > self.end
                for item in self.slots
            )
        ):
            raise ValueError("ordinary PLT protection page is malformed")

    def canonical_payload(self) -> list[object]:
        self.__post_init__()
        return [
            self.start,
            self.end,
            self.mapping_start,
            self.mapping_end,
            self.mapping_permissions,
            [item.canonical_payload() for item in self.slots],
        ]


@dataclass(frozen=True, order=True, slots=True)
class SlotProtectionSpan:
    """Minimal contiguous mprotect range within one original mapping."""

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
            raise ValueError("ordinary PLT protection span is malformed")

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


def _derive(
    source: DynamicPltSlotPlanInventory,
    *,
    validate_source: bool = True,
) -> tuple[tuple[SlotProtectionPage, ...], tuple[SlotProtectionSpan, ...]]:
    if validate_source:
        source.canonical_bytes()
    census = source._source
    evidence_by_site = {item.site: item for item in census.evidence}
    if (
        source.blocked
        or source.read_only_snapshot_count != 0
        or source.causality_blocked_count != 0
        or source.matching_writable_plan_count != census.source_candidate_count
        or len(source.plans) != census.source_candidate_count
        or len(source.plans) > MAX_SLOTS
        or len(evidence_by_site) != len(census.evidence)
    ):
        _fail("ordinary PLT protection source does not cover every slot")

    grouped: dict[
        tuple[int, int, int],
        list[ProtectedSlotWord],
    ] = {}
    for plan in source.plans:
        evidence = evidence_by_site.get(plan.site)
        if (
            type(evidence) is not OrdinaryPltSlotEvidence
            or evidence.runtime_address != plan.slot_runtime_address
            or evidence.runtime_value != plan.expected_runtime_target
            or evidence.runtime_value_sha256 != plan.expected_slot_value_sha256
            or evidence.relocation_sha256 != plan.relocation_sha256
            or evidence.slot_map_permissions != "rw-p"
            or evidence.outcome
            not in {"writable_slot", "runtime_target_mismatch"}
        ):
            _fail("ordinary PLT protection plan differs from stopped slot evidence")
        page_start = plan.slot_runtime_address & ~(PAGE_SIZE - 1)
        page_end = page_start + PAGE_SIZE
        if (
            page_start <= 0
            or page_end > _UINT64_MAX
            or plan.slot_runtime_address + 8 > page_end
            or evidence.slot_map_start > page_start
            or page_end > evidence.slot_map_end
        ):
            _fail("ordinary PLT slot is not contained by one exact mapped page")
        key = (page_start, evidence.slot_map_start, evidence.slot_map_end)
        grouped.setdefault(key, []).append(ProtectedSlotWord(
            plan.slot_runtime_address,
            plan.expected_runtime_target,
            plan.expected_slot_value_sha256,
            plan.site,
            plan.relocation_sha256,
        ))

    pages = tuple(sorted(
        SlotProtectionPage(
            page_start,
            page_start + PAGE_SIZE,
            mapping_start,
            mapping_end,
            "rw-p",
            tuple(sorted(slots)),
        )
        for (page_start, mapping_start, mapping_end), slots in grouped.items()
    ))
    if (
        not pages
        or len(pages) > MAX_PAGES
        or sum(len(page.slots) for page in pages) != len(source.plans)
        or len({slot.runtime_address for page in pages for slot in page.slots})
        != len(source.plans)
    ):
        _fail("ordinary PLT protection pages are incomplete or duplicated")

    return pages, _coalesce_pages(pages)


def _coalesce_pages(
    pages: tuple[SlotProtectionPage, ...],
) -> tuple[SlotProtectionSpan, ...]:
    """Coalesce adjacent pages without crossing an original map boundary."""

    if (
        type(pages) is not tuple
        or not pages
        or len(pages) > MAX_PAGES
        or any(type(page) is not SlotProtectionPage for page in pages)
        or pages != tuple(sorted(pages))
        or len({page.start for page in pages}) != len(pages)
    ):
        _fail("ordinary PLT protection pages cannot be coalesced")
    for page in pages:
        try:
            page.__post_init__()
        except ValueError as exc:
            raise OrdinaryPltSlotProtectionError(
                "ordinary PLT protection page is stale"
            ) from exc

    spans: list[SlotProtectionSpan] = []
    for page in pages:
        if (
            spans
            and spans[-1].end == page.start
            and spans[-1].mapping_start == page.mapping_start
            and spans[-1].mapping_end == page.mapping_end
        ):
            previous = spans.pop()
            spans.append(SlotProtectionSpan(
                previous.start,
                page.end,
                previous.mapping_start,
                previous.mapping_end,
                previous.page_count + 1,
                PROTECTION,
            ))
        else:
            spans.append(SlotProtectionSpan(
                page.start,
                page.end,
                page.mapping_start,
                page.mapping_end,
                1,
                PROTECTION,
            ))
    exact_spans = tuple(spans)
    if sum(item.page_count for item in exact_spans) != len(pages):
        _fail("ordinary PLT protection span coalescing lost a page")
    return exact_spans


_TRUE_FLAGS = (
    "exact_dynamic_plt_lineage_retained",
    "every_eligible_slot_covered",
    "page_geometry_bound",
    "coalesced_mprotect_spans_bound",
    "pre_protection_slot_revalidation_required",
    "read_only_mprotect_required",
    "post_protection_map_revalidation_required",
    "post_protection_slot_revalidation_required",
    "root_state_restoration_required",
    "kill_all_filter_required_after_protection",
)
_FALSE_FLAGS = (
    "live_page_protection_observed",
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
class OrdinaryPltSlotProtectionPlan:
    """Builder-minted page plan with no live immutability claim."""

    source_inventory_sha256: str
    pages: tuple[SlotProtectionPage, ...]
    spans: tuple[SlotProtectionSpan, ...]
    slot_count: int
    page_count: int
    mprotect_call_count: int
    page_size: int
    plan_sha256: str
    schema_version: int
    backend: str
    exact_dynamic_plt_lineage_retained: bool
    every_eligible_slot_covered: bool
    page_geometry_bound: bool
    coalesced_mprotect_spans_bound: bool
    pre_protection_slot_revalidation_required: bool
    read_only_mprotect_required: bool
    post_protection_map_revalidation_required: bool
    post_protection_slot_revalidation_required: bool
    root_state_restoration_required: bool
    kill_all_filter_required_after_protection: bool
    live_page_protection_observed: bool
    post_root_slot_immutability_bound: bool
    runtime_history_bound: bool
    independent_indirect_rules_complete: bool
    complete_decoder_graph: bool
    confinement_bound: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _source: DynamicPltSlotPlanInventory = field(repr=False, compare=False)
    _source_state: bytes = field(repr=False, compare=False)
    _state: bytes = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        source: DynamicPltSlotPlanInventory,
        source_sha256: str,
        source_state: bytes,
        pages: tuple[SlotProtectionPage, ...],
        spans: tuple[SlotProtectionSpan, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("OrdinaryPltSlotProtectionPlan is builder-minted")
        values: dict[str, object] = {
            "source_inventory_sha256": source_sha256,
            "pages": pages,
            "spans": spans,
            "slot_count": sum(len(page.slots) for page in pages),
            "page_count": len(pages),
            "mprotect_call_count": len(spans),
            "page_size": PAGE_SIZE,
            "plan_sha256": "",
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            **{name: True for name in _TRUE_FLAGS},
            **{name: False for name in _FALSE_FLAGS},
            "non_authoritative": True,
            "_source": source,
            "_source_state": source_state,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "plan_sha256", _sha(
            _DOMAIN + self._unsigned_state_bytes()
        ))
        state = self._state_bytes()
        object.__setattr__(self, "_state", state)
        sources = (source, source_state, pages, spans, state)
        object.__setattr__(
            self,
            "_witness",
            _retain_mint(self, sources, state),
        )

    def _payload(self, *, include_digest: bool) -> dict[str, object]:
        payload: dict[str, object] = {
            "backend": self.backend,
            "flags": {
                name: getattr(self, name)
                for name in (*_TRUE_FLAGS, *_FALSE_FLAGS, "non_authoritative")
            },
            "mprotect_call_count": self.mprotect_call_count,
            "page_count": self.page_count,
            "page_size": self.page_size,
            "pages": [item.canonical_payload() for item in self.pages],
            "schema_version": self.schema_version,
            "slot_count": self.slot_count,
            "source_inventory_sha256": self.source_inventory_sha256,
            "spans": [item.canonical_payload() for item in self.spans],
        }
        if include_digest:
            payload["plan_sha256"] = self.plan_sha256
        return payload

    def _unsigned_state_bytes(self) -> bytes:
        return _canonical_bytes(self._payload(include_digest=False))

    def _state_bytes(self) -> bytes:
        return _canonical_bytes(self._payload(include_digest=True))

    def canonical_bytes(self) -> bytes:
        source_state = self._source.canonical_bytes()
        source_sha256 = _sha(source_state)
        pages, spans = _derive(self._source, validate_source=False)
        state = self._state_bytes()
        sources = (
            self._source,
            self._source_state,
            self.pages,
            self.spans,
            self._state,
        )
        if (
            type(self) is not OrdinaryPltSlotProtectionPlan
            or not _mint_is_current(self, self._witness, sources, state)
            or not hmac.compare_digest(state, self._state)
            or source_sha256 != self.source_inventory_sha256
            or not hmac.compare_digest(source_state, self._source_state)
            or pages != self.pages
            or spans != self.spans
            or self.slot_count != len(self._source.plans)
            or self.page_count != len(self.pages)
            or self.mprotect_call_count != len(self.spans)
            or self.page_size != PAGE_SIZE
            or self.schema_version != SCHEMA_VERSION
            or self.backend != BACKEND
            or self.plan_sha256 != _sha(
                _DOMAIN + self._unsigned_state_bytes()
            )
            or any(getattr(self, name) is not True for name in _TRUE_FLAGS)
            or any(getattr(self, name) is not False for name in _FALSE_FLAGS)
            or self.non_authoritative is not True
        ):
            _fail("ordinary PLT protection plan is stale or forged")
        return self._state

    def digest(self) -> str:
        return _sha(self.canonical_bytes())

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("OrdinaryPltSlotProtectionPlan cannot be serialized")


def plan_ordinary_plt_slot_protection(
    source: DynamicPltSlotPlanInventory,
) -> OrdinaryPltSlotProtectionPlan:
    """Bind complete page protection work for one exact dynamic inventory."""

    if type(source) is not DynamicPltSlotPlanInventory:
        raise TypeError("source must be one exact dynamic PLT inventory")
    source_state = source.canonical_bytes()
    source_sha256 = _sha(source_state)
    pages, spans = _derive(source, validate_source=False)
    result = OrdinaryPltSlotProtectionPlan(
        _TOKEN,
        source,
        source_sha256,
        source_state,
        pages,
        spans,
    )
    state = result._state_bytes()
    sources = (
        source,
        result._source_state,
        result.pages,
        result.spans,
        result._state,
    )
    if (
        not _mint_is_current(result, result._witness, sources, state)
        or not hmac.compare_digest(state, result._state)
        or result.plan_sha256 != _sha(
            _DOMAIN + result._unsigned_state_bytes()
        )
    ):
        _fail("ordinary PLT protection plan failed local mint validation")
    return result


__all__ = [
    "BACKEND",
    "MAX_PAGES",
    "MAX_SLOTS",
    "OrdinaryPltSlotProtectionError",
    "OrdinaryPltSlotProtectionPlan",
    "PAGE_SIZE",
    "PROTECTION",
    "ProtectedSlotWord",
    "SCHEMA_VERSION",
    "SlotProtectionPage",
    "SlotProtectionSpan",
    "plan_ordinary_plt_slot_protection",
]
