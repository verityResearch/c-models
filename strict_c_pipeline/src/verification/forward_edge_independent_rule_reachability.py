"""Descriptor-held independent-rule reachability over the G6C index.

G6I consumes the exact confined G6C/G3 lineage and the existing held-byte
libgcc jump-table capability.  It inventories the indirect frontier without
accepting caller-created rules.  Exact decoder spans are exposed only when
every encountered indirect site has one retained independent rule.

The result remains a graph-input prerequisite.  It grants no decoder parity,
graph, runtime-history, confinement, verifier, rollout, or test-evolution
authority.
"""

from __future__ import annotations

from array import array
from bisect import bisect_left
from collections.abc import Iterator
from collections import deque
from dataclasses import dataclass, field
import hashlib
import json
import math
import struct
import threading
import time
from typing import NoReturn
import weakref

from .forward_edge_confined_root_authority import ConfinedRootAuthority
from .forward_edge_i4d1f_forbidden_authority import (
    I4D1FForbiddenAuthoritySources,
    load_phase1d5_i4d1f_forbidden_authority_sources,
)
from .forward_edge_libgcc_jump_tables import LibgccJumpTableBinding
from .forward_edge_live_decoder import (
    IndirectSiteRule,
    MAX_DECODED_INSTRUCTIONS,
    MAX_INDIRECT_SITES,
    MAX_SPANS,
    MAX_TOTAL_INDIRECT_TARGETS,
    ObjectRelativeLocation,
)
from .forward_edge_object_closure import ET_DYN, ET_EXEC
from .forward_edge_reachable_spans import _index_inputs
from .forward_edge_streaming_index import (
    HeldClosureBoundaryIndex,
    PackedBoundarySnapshot,
    _ROW,
    _unpack_control_flow_row,
)
from .forward_edge_tool_runner import ExactSpan, ImmutableObjectDecodeRequest


SCHEMA_VERSION = 1
BACKEND = "held-independent-rule-reachability-x86_64-v1"
SPAN_BACKEND = "held-authoritative-reachable-exact-spans-x86_64-v1"
MAX_CANONICAL_BYTES = 2 * 1024 * 1024
MAX_DIAGNOSTIC_DECODED_INSTRUCTIONS = 250_000
_POPCOUNT_CHUNK_BYTES = 1 << 20
_CONTINUING = frozenset({
    "none", "call_direct", "call_indirect", "conditional", "syscall",
})
_DIRECT = frozenset({"call_direct", "jump_direct", "conditional"})
_INDIRECT = frozenset({"call_indirect", "jump_indirect"})
_DEFAULT_RULE_AUTHORITY_KINDS = frozenset({"independent_trusted"})
_SUPPORTED_RULE_AUTHORITY_KINDS = frozenset({
    "independent_trusted",
    "root_startup_singleton",
})
_TOKEN = object()
_MINT_LOCK = threading.Lock()
_MINTS: dict[
    int,
    tuple[weakref.ReferenceType[object], object, tuple[object, ...]],
] = {}


class IndependentRuleReachabilityError(RuntimeError):
    """Independent rule provenance or bounded reachability failed closed."""


def _fail(message: str) -> NoReturn:
    raise IndependentRuleReachabilityError(message)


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
        _fail("independent-rule reachability deadline expired")
    return result


def _check(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        _fail("independent-rule reachability deadline expired")


def _release_mint(key: int, observed: weakref.ReferenceType[object]) -> None:
    with _MINT_LOCK:
        retained = _MINTS.get(key)
        if retained is not None and retained[0] is observed:
            del _MINTS[key]


def _retain_mint(instance: object, sources: tuple[object, ...]) -> object:
    witness = object()
    key = id(instance)
    observed = weakref.ref(
        instance,
        lambda reference, retained_key=key: _release_mint(retained_key, reference),
    )
    with _MINT_LOCK:
        if key in _MINTS:
            _fail("independent reachability mint identity collided")
        _MINTS[key] = (observed, witness, sources)
    return witness


def _mint_is_current(
    instance: object, witness: object, sources: tuple[object, ...]
) -> bool:
    with _MINT_LOCK:
        retained = _MINTS.get(id(instance))
        return bool(
            retained is not None
            and retained[0]() is instance
            and retained[1] is witness
            and len(retained[2]) == len(sources)
            and all(left is right for left, right in zip(retained[2], sources))
        )


def _update_mint_sources(
    instance: object,
    witness: object,
    previous: tuple[object, ...],
    current: tuple[object, ...],
) -> None:
    with _MINT_LOCK:
        retained = _MINTS.get(id(instance))
        if (
            retained is None
            or retained[0]() is not instance
            or retained[1] is not witness
            or len(retained[2]) != len(previous)
            or any(left is not right for left, right in zip(retained[2], previous))
        ):
            _fail("independent reachability mint update lost source identity")
        _MINTS[id(instance)] = (retained[0], witness, current)


@dataclass(frozen=True, order=True, slots=True)
class IndirectSiteDisposition:
    """Canonical outcome for one indirect site encountered by the walk."""

    site: ObjectRelativeLocation
    terminator: str
    status: str
    rule_sha256: str | None

    def __post_init__(self) -> None:
        if type(self.site) is not ObjectRelativeLocation:
            raise ValueError("indirect disposition site has the wrong exact type")
        if self.terminator not in _INDIRECT:
            raise ValueError("indirect disposition terminator is unsupported")
        if self.status not in {"bound", "missing_family"}:
            raise ValueError("indirect disposition status is unsupported")
        if (self.status == "bound") != (type(self.rule_sha256) is str):
            raise ValueError("indirect disposition rule digest disagrees with status")
        if self.rule_sha256 is not None and (
            len(self.rule_sha256) != 64
            or any(character not in "0123456789abcdef" for character in self.rule_sha256)
        ):
            raise ValueError("indirect disposition rule digest is malformed")

    def canonical_payload(self) -> dict[str, object]:
        return {
            "rule_sha256": self.rule_sha256,
            "site": self.site.canonical_payload(),
            "status": self.status,
            "terminator": self.terminator,
        }


@dataclass(frozen=True, slots=True)
class _RetainedSourceSnapshot:
    snapshots: tuple[PackedBoundarySnapshot, ...]
    snapshot_states: tuple[tuple[object, ...], ...]
    roots: tuple[ObjectRelativeLocation, ...]
    original_roots: tuple[ObjectRelativeLocation, ...]
    root_states: tuple[tuple[int, int], ...]
    rules: tuple[IndirectSiteRule, ...]
    original_rules: tuple[IndirectSiteRule, ...]
    rule_states: tuple[tuple[object, ...], ...]
    combined_forbidden: frozenset[str]
    indexes: tuple[object, ...]
    index_sha256: str
    closure_sha256: str
    startup_sha256: str
    root_authority_sha256: str
    binding_bytes: bytes
    root_bytes: bytes
    forbidden_bytes: bytes


def _snapshot_state(snapshot: PackedBoundarySnapshot) -> tuple[object, ...]:
    return (
        snapshot.object_index,
        snapshot.canonical_path,
        snapshot.elf_type,
        snapshot.elf_sha256,
        snapshot.row_count,
        snapshot.packed_rows,
        snapshot.packed_rows_sha256,
    )


def _rule_state(rule: IndirectSiteRule) -> tuple[object, ...]:
    return (
        rule.site.object_index,
        rule.site.virtual_address,
        rule.terminator,
        tuple((target.object_index, target.virtual_address) for target in rule.allowed_targets),
        rule.authority_kind,
        rule.authority_source_sha256,
        rule.authority_pin_sha256,
    )


def _freeze_rules(
    rules: object,
    forbidden: frozenset[str],
    deadline: float | None,
) -> tuple[
    tuple[IndirectSiteRule, ...],
    tuple[IndirectSiteRule, ...],
    tuple[tuple[object, ...], ...],
]:
    original, states = _validate_rules(rules, forbidden, deadline)
    frozen: list[IndirectSiteRule] = []
    for ordinal, state in enumerate(states):
        if ordinal % 32 == 0:
            _check(deadline)
        object_index, address, terminator, targets, kind, source, pin = state
        assert type(object_index) is int and type(address) is int
        assert type(terminator) is str and type(targets) is tuple
        assert type(kind) is str and type(source) is str and type(pin) is str
        frozen.append(IndirectSiteRule(
            site=ObjectRelativeLocation(object_index, address),
            terminator=terminator,
            allowed_targets=tuple(
                ObjectRelativeLocation(target_object, target_address)
                for target_object, target_address in targets
            ),
            authority_kind=kind,
            authority_source_sha256=source,
            authority_pin_sha256=pin,
        ))
    result, frozen_states = _validate_rules(tuple(frozen), forbidden, deadline)
    if frozen_states != states or tuple(_rule_state(item) for item in original) != states:
        _fail("independent rule source changed during deep snapshot")
    return result, original, states


def _validate_rules(
    rules: object,
    forbidden: frozenset[str],
    deadline: float | None,
    *,
    allowed_authority_kinds: frozenset[str] = _DEFAULT_RULE_AUTHORITY_KINDS,
) -> tuple[tuple[IndirectSiteRule, ...], tuple[tuple[object, ...], ...]]:
    if (
        type(rules) is not tuple
        or len(rules) > MAX_INDIRECT_SITES
        or any(type(rule) is not IndirectSiteRule for rule in rules)
        or type(allowed_authority_kinds) is not frozenset
        or not allowed_authority_kinds
        or any(type(kind) is not str for kind in allowed_authority_kinds)
        or not allowed_authority_kinds <= _SUPPORTED_RULE_AUTHORITY_KINDS
        or "independent_trusted" not in allowed_authority_kinds
    ):
        _fail("independent rules are not exact canonical bounded inputs")
    exact = rules
    if exact != tuple(sorted(exact)) or len({rule.site for rule in exact}) != len(exact):
        _fail("independent rules are not exact canonical bounded inputs")
    total_targets = 0
    pins: set[str] = set()
    states: list[tuple[object, ...]] = []
    for ordinal, rule in enumerate(exact):
        if ordinal % 32 == 0:
            _check(deadline)
        try:
            rule.__post_init__()
        except ValueError as exc:
            raise IndependentRuleReachabilityError("independent rule is stale") from exc
        _check(deadline)
        for target_ordinal, target in enumerate(rule.allowed_targets):
            if target_ordinal % 32 == 0:
                _check(deadline)
            try:
                target.__post_init__()
            except ValueError as exc:
                raise IndependentRuleReachabilityError(
                    "independent rule target is stale"
                ) from exc
        total_targets += len(rule.allowed_targets)
        if total_targets > MAX_TOTAL_INDIRECT_TARGETS:
            _fail("independent target count exceeds graph capacity")
        if rule.authority_kind not in allowed_authority_kinds:
            _fail("indirect rule is not independently trusted")
        if (
            rule.authority_source_sha256 in forbidden
            or rule.authority_pin_sha256 in forbidden
            or rule.authority_pin_sha256 in pins
        ):
            _fail("indirect rule authority collides with forbidden evidence")
        pins.add(rule.authority_pin_sha256)
        states.append(_rule_state(rule))
    return exact, tuple(states)


def _component_state(
    dispositions: tuple[IndirectSiteDisposition, ...],
    requests: tuple[ImmutableObjectDecodeRequest, ...],
    row_counts: tuple[int, ...],
    span_counts: tuple[int, ...],
    used_rule_sha256s: tuple[str, ...],
    unused_rule_sha256s: tuple[str, ...],
    deadline: float | None,
) -> tuple[object, ...]:
    if (
        type(dispositions) is not tuple
        or type(requests) is not tuple
        or type(row_counts) is not tuple
        or type(span_counts) is not tuple
        or type(used_rule_sha256s) is not tuple
        or type(unused_rule_sha256s) is not tuple
    ):
        _fail("independent reachability retained component shape differs")
    disposition_states: list[tuple[object, ...]] = []
    for ordinal, item in enumerate(dispositions):
        if ordinal % 32 == 0:
            _check(deadline)
        if type(item) is not IndirectSiteDisposition:
            _fail("independent reachability disposition type differs")
        try:
            item.__post_init__()
        except ValueError as exc:
            raise IndependentRuleReachabilityError(
                "independent reachability disposition is stale"
            ) from exc
        disposition_states.append((
            item.site.object_index,
            item.site.virtual_address,
            item.terminator,
            item.status,
            item.rule_sha256,
        ))
    if tuple(dispositions) != tuple(sorted(dispositions)):
        _fail("independent reachability dispositions are not canonical")
    request_bytes: list[bytes] = []
    for ordinal, item in enumerate(requests):
        _check(deadline)
        if type(item) is not ImmutableObjectDecodeRequest:
            _fail("independent reachability decoder request type differs")
        try:
            request_bytes.append(item.canonical_bytes())
        except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
            raise IndependentRuleReachabilityError(
                "independent reachability decoder request is stale"
            ) from exc
        _check(deadline)
    if (
        any(type(value) is not int or value <= 0 for value in row_counts)
        or any(type(value) is not int or value <= 0 for value in span_counts)
        or (requests and (len(requests) != len(row_counts) or len(requests) != len(span_counts)))
        or (not requests and span_counts)
        or any(
            type(value) is not str
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
            for value in (*used_rule_sha256s, *unused_rule_sha256s)
        )
    ):
        _fail("independent reachability retained component values differ")
    return (
        tuple(disposition_states),
        tuple(request_bytes),
        row_counts,
        span_counts,
        used_rule_sha256s,
        unused_rule_sha256s,
    )


def _rule_digests(
    rules: tuple[IndirectSiteRule, ...], deadline: float | None
) -> tuple[str, ...]:
    result: list[str] = []
    for ordinal, rule in enumerate(rules):
        if ordinal % 32 == 0:
            _check(deadline)
        result.append(rule.digest())
        _check(deadline)
    return tuple(result)


def _request_bytes(
    requests: tuple[ImmutableObjectDecodeRequest, ...], deadline: float | None
) -> tuple[bytes, ...]:
    result: list[bytes] = []
    for request in requests:
        _check(deadline)
        result.append(request.canonical_bytes())
        _check(deadline)
    return tuple(result)


def _new_packed_flags(row_count: int) -> bytearray:
    """Allocate one zeroed bit per retained row."""
    if type(row_count) is not int or row_count < 0:
        _fail("packed flag row count is malformed")
    return bytearray((row_count + 7) // 8)


def _flag_is_set(flags: bytearray, ordinal: int) -> bool:
    return bool(flags[ordinal >> 3] & (1 << (ordinal & 7)))


def _set_flag(flags: bytearray, ordinal: int) -> None:
    flags[ordinal >> 3] |= 1 << (ordinal & 7)


def _count_flags(
    flags: bytearray,
    deadline: float | None = None,
) -> int:
    """Count packed bits in bounded C-level chunks."""
    if type(flags) is not bytearray:
        raise TypeError("packed flags must be one exact bytearray")
    total = 0
    view = memoryview(flags)
    for offset in range(0, len(flags), _POPCOUNT_CHUNK_BYTES):
        _check(deadline)
        chunk = view[offset : offset + _POPCOUNT_CHUNK_BYTES]
        total += int.from_bytes(chunk, "little").bit_count()
    _check(deadline)
    return total


def _iter_flag_ordinals(
    flags: bytearray,
    row_count: int,
) -> Iterator[int]:
    """Yield set row ordinals in strict ascending order."""
    for byte_ordinal, raw_value in enumerate(flags):
        value = raw_value
        while value:
            lowest = value & -value
            ordinal = (byte_ordinal << 3) + (lowest.bit_length() - 1)
            if ordinal >= row_count:
                _fail("packed flag tail exceeds retained row count")
            yield ordinal
            value ^= lowest


def _derive_components_with_capacity(
    snapshots: tuple[PackedBoundarySnapshot, ...],
    roots: tuple[ObjectRelativeLocation, ...],
    rules: tuple[IndirectSiteRule, ...],
    *,
    forbidden_authority_sha256s: frozenset[str],
    deadline_monotonic: float | None,
    max_decoded_instructions: int,
    allowed_authority_kinds: frozenset[str] = _DEFAULT_RULE_AUTHORITY_KINDS,
) -> tuple[
    tuple[IndirectSiteDisposition, ...],
    tuple[ImmutableObjectDecodeRequest, ...],
    tuple[int, ...],
    tuple[int, ...],
    tuple[str, ...],
    tuple[str, ...],
]:
    """Walk exact starts under one of the two fixed retained capacities."""
    deadline = _deadline(deadline_monotonic)
    if (
        type(max_decoded_instructions) is not int
        or max_decoded_instructions not in {
            MAX_DECODED_INSTRUCTIONS,
            MAX_DIAGNOSTIC_DECODED_INSTRUCTIONS,
        }
        or type(snapshots) is not tuple
        or not snapshots
        or any(type(item) is not PackedBoundarySnapshot for item in snapshots)
        or tuple(item.object_index for item in snapshots) != tuple(range(len(snapshots)))
        or type(roots) is not tuple
        or not roots
        or any(type(root) is not ObjectRelativeLocation for root in roots)
        or roots != tuple(sorted(set(roots)))
    ):
        _fail("independent reachability index or roots are malformed")
    exact_rules, rule_states = _validate_rules(
        rules,
        forbidden_authority_sha256s,
        deadline,
        allowed_authority_kinds=allowed_authority_kinds,
    )
    rule_by_site = {rule.site: rule for rule in exact_rules}
    snapshot_states = tuple(
        (
            snapshot.object_index,
            snapshot.canonical_path,
            snapshot.elf_type,
            snapshot.elf_sha256,
            snapshot.row_count,
            snapshot.packed_rows,
            snapshot.packed_rows_sha256,
        )
        for snapshot in snapshots
    )
    packed_rows_by_object = tuple(snapshot.packed_rows for snapshot in snapshots)

    def sources_are_current() -> bool:
        return (
            tuple(_rule_state(rule) for rule in exact_rules) == rule_states
            and tuple(
                (
                    snapshot.object_index,
                    snapshot.canonical_path,
                    snapshot.elf_type,
                    snapshot.elf_sha256,
                    snapshot.row_count,
                    snapshot.packed_rows,
                    snapshot.packed_rows_sha256,
                )
                for snapshot in snapshots
            )
            == snapshot_states
        )

    address_indexes: list[array] = []
    address_row = struct.Struct(f">Q{_ROW.size - 8}x")
    for packed_rows in packed_rows_by_object:
        addresses = array("Q")
        previous_address: int | None = None
        for ordinal, (address,) in enumerate(
            address_row.iter_unpack(packed_rows)
        ):
            if ordinal % 256 == 0:
                _check(deadline)
            if previous_address is not None and address <= previous_address:
                _fail("linear-sweep instruction starts are not strictly ordered")
            addresses.append(address)
            previous_address = address
        if addresses.itemsize != 8:
            _fail("packed address index is not exact uint64 storage")
        address_indexes.append(addresses)
    _check(deadline)

    def ordinal_at(object_index: int, address: int) -> int:
        if not 0 <= object_index < len(snapshots):
            _fail("reachable successor leaves the held closure")
        addresses = address_indexes[object_index]
        ordinal = bisect_left(addresses, address)
        if ordinal >= len(addresses) or addresses[ordinal] != address:
            _fail("reachable successor is not a linear-sweep instruction start")
        return ordinal

    required_starts = [_new_packed_flags(item.row_count) for item in snapshots]
    reached = [_new_packed_flags(item.row_count) for item in snapshots]
    enqueued = [_new_packed_flags(item.row_count) for item in snapshots]
    pending: deque[tuple[int, int]] = deque()

    def enqueue(object_index: int, ordinal: int) -> None:
        if not _flag_is_set(enqueued[object_index], ordinal):
            _set_flag(enqueued[object_index], ordinal)
            pending.append((object_index, ordinal))

    for root in roots:
        ordinal = ordinal_at(root.object_index, root.virtual_address)
        _set_flag(required_starts[root.object_index], ordinal)
        enqueue(root.object_index, ordinal)

    dispositions: dict[ObjectRelativeLocation, IndirectSiteDisposition] = {}
    used_rules: set[ObjectRelativeLocation] = set()
    work = 0
    while pending:
        # Check every dequeue, including entries already reached through
        # another predecessor.  Tying polling to ``work`` can leave the
        # deadline unobserved while the queue drains without incrementing it.
        _check(deadline)
        object_index, ordinal = pending.popleft()
        if _flag_is_set(reached[object_index], ordinal):
            continue
        snapshot = snapshots[object_index]
        packed_rows = packed_rows_by_object[object_index]
        address, end_address, terminator, direct_target = (
            _unpack_control_flow_row(packed_rows, ordinal)
        )
        location = ObjectRelativeLocation(object_index, address)
        _set_flag(reached[object_index], ordinal)
        work += 1
        if work > max_decoded_instructions:
            _fail("reachable boundary count exceeds complete-graph capacity")
        if terminator in _CONTINUING:
            next_ordinal = ordinal + 1
            addresses = address_indexes[object_index]
            if (
                next_ordinal >= len(addresses)
                or addresses[next_ordinal] != end_address
            ):
                _fail("reachable fallthrough is not a linear-sweep instruction start")
            enqueue(object_index, next_ordinal)
        if terminator in _DIRECT:
            assert direct_target is not None
            target_ordinal = ordinal_at(object_index, direct_target)
            enqueue(object_index, target_ordinal)
        if terminator in _INDIRECT:
            rule = rule_by_site.get(location)
            if rule is None:
                dispositions[location] = IndirectSiteDisposition(
                    location, terminator, "missing_family", None
                )
            elif rule.terminator != terminator:
                _fail("independent rule terminator differs from held instruction")
            else:
                used_rules.add(location)
                dispositions[location] = IndirectSiteDisposition(
                    location, terminator, "bound", rule.digest()
                )
                for target_index, target in enumerate(rule.allowed_targets):
                    if target_index % 32 == 0:
                        _check(deadline)
                    target_ordinal = ordinal_at(
                        target.object_index, target.virtual_address
                    )
                    _set_flag(
                        required_starts[target.object_index],
                        target_ordinal,
                    )
                    enqueue(target.object_index, target_ordinal)
            if len(dispositions) > MAX_INDIRECT_SITES:
                _fail("reachable indirect-site count exceeds graph capacity")

    canonical_dispositions = tuple(sorted(dispositions.values()))
    rule_sha256s = _rule_digests(exact_rules, deadline)
    used_rule_sha256s = tuple(
        digest
        for rule, digest in zip(exact_rules, rule_sha256s, strict=True)
        if rule.site in used_rules
    )
    unused_rule_sha256s = tuple(
        digest
        for rule, digest in zip(exact_rules, rule_sha256s, strict=True)
        if rule.site not in used_rules
    )
    if any(item.status != "bound" for item in canonical_dispositions):
        if not sources_are_current():
            _fail("independent reachability source changed during walk")
        return (
            canonical_dispositions,
            (),
            tuple(_count_flags(row, deadline) for row in reached),
            (),
            used_rule_sha256s,
            unused_rule_sha256s,
        )

    requests: list[ImmutableObjectDecodeRequest] = []
    row_counts: list[int] = []
    span_counts: list[int] = []
    for object_index, (snapshot, reached_flags) in enumerate(zip(snapshots, reached)):
        _check(deadline)
        if not any(reached_flags):
            _fail("reachable closure omits one exact held object")
        addresses = address_indexes[object_index]
        packed_rows = packed_rows_by_object[object_index]
        spans: list[ExactSpan] = []
        start: int | None = None
        end: int | None = None
        count = 0
        for reached_ordinal, ordinal in enumerate(
            _iter_flag_ordinals(reached_flags, snapshot.row_count)
        ):
            if reached_ordinal % 256 == 0:
                _check(deadline)
            current_address = addresses[ordinal]
            current_length = packed_rows[ordinal * _ROW.size + 16]
            if not 1 <= current_length <= 15:
                _fail("reachable instruction length changed after validation")
            current_end = current_address + current_length
            count += 1
            if start is None:
                start = current_address
                end = current_end
                continue
            assert end is not None
            if (
                current_address != end
                or _flag_is_set(required_starts[object_index], ordinal)
            ):
                spans.append(ExactSpan(start, end))
                if len(spans) >= MAX_SPANS:
                    _fail("reachable exact-span count exceeds decoder capacity")
                start = current_address
            end = current_end
        assert start is not None and end is not None
        spans.append(ExactSpan(start, end))
        if sum(span_counts) + len(spans) > MAX_SPANS:
            _fail("aggregate reachable exact-span count exceeds graph capacity")
        if snapshot.elf_type not in {ET_EXEC, ET_DYN}:
            _fail("reachable object ELF type is unsupported")
        requests.append(ImmutableObjectDecodeRequest(
            object_index=object_index,
            canonical_path=snapshot.canonical_path,
            elf_sha256=snapshot.elf_sha256,
            elf_type="ET_EXEC" if snapshot.elf_type == ET_EXEC else "ET_DYN",
            spans=tuple(spans),
        ))
        row_counts.append(count)
        span_counts.append(len(spans))
    if not sources_are_current():
        _fail("independent reachability source changed during walk")
    return (
        canonical_dispositions,
        tuple(requests),
        tuple(row_counts),
        tuple(span_counts),
        used_rule_sha256s,
        unused_rule_sha256s,
    )


def _derive_components(
    snapshots: tuple[PackedBoundarySnapshot, ...],
    roots: tuple[ObjectRelativeLocation, ...],
    rules: tuple[IndirectSiteRule, ...],
    *,
    forbidden_authority_sha256s: frozenset[str],
    deadline_monotonic: float | None,
) -> tuple[
    tuple[IndirectSiteDisposition, ...],
    tuple[ImmutableObjectDecodeRequest, ...],
    tuple[int, ...],
    tuple[int, ...],
    tuple[str, ...],
    tuple[str, ...],
]:
    """Preserve the historical G6I walk and exact 100,000-row cap."""

    return _derive_components_with_capacity(
        snapshots,
        roots,
        rules,
        forbidden_authority_sha256s=forbidden_authority_sha256s,
        deadline_monotonic=deadline_monotonic,
        max_decoded_instructions=MAX_DECODED_INSTRUCTIONS,
    )


def _canonical_bytes(payload: object, deadline: float | None) -> bytes:
    encoded = bytearray()
    encoder = json.JSONEncoder(sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    for part in encoder.iterencode(payload):
        _check(deadline)
        raw = part.encode("ascii")
        if len(raw) > MAX_CANONICAL_BYTES - len(encoded):
            _fail("independent reachability inventory exceeds canonical byte capacity")
        encoded.extend(raw)
    return bytes(encoded)


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class AuthoritativeReachableSpans:
    """Complete graph-input spans under retained independent rules."""

    decode_requests: tuple[ImmutableObjectDecodeRequest, ...]
    reachable_row_counts: tuple[int, ...]
    reachable_row_count: int
    exact_span_counts: tuple[int, ...]
    exact_span_count: int
    boundary_reachability_complete: bool
    independent_indirect_rules_complete: bool
    provisional_boundary_reachability_complete: bool
    provisional_rule_set_bound: bool
    exact_span_parity_bound: bool
    complete_decoder_graph: bool
    execution_history_bound: bool
    gap_free_history: bool
    live_collector_provenance_bound: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    backend: str
    _inventory: IndependentRuleReachabilityInventory = field(repr=False, compare=False)
    _mint_witness: object = field(repr=False, compare=False)

    def __init__(self, token: object, inventory: IndependentRuleReachabilityInventory) -> None:
        if token is not _TOKEN:
            raise TypeError("AuthoritativeReachableSpans is builder-minted")
        values = {
            "decode_requests": inventory._decode_requests,
            "reachable_row_counts": inventory.reachable_row_counts,
            "reachable_row_count": inventory.reachable_row_count,
            "exact_span_counts": inventory.exact_span_counts,
            "exact_span_count": inventory.exact_span_count,
            "boundary_reachability_complete": True,
            "independent_indirect_rules_complete": True,
            "provisional_boundary_reachability_complete": False,
            "provisional_rule_set_bound": False,
            "exact_span_parity_bound": False,
            "complete_decoder_graph": False,
            "execution_history_bound": False,
            "gap_free_history": False,
            "live_collector_provenance_bound": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "non_authoritative": True,
            "backend": SPAN_BACKEND,
            "_inventory": inventory,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "_mint_witness", _retain_mint(self, (inventory,)))

    def _public_state(self) -> tuple[object, ...]:
        return (
            self.decode_requests,
            self.reachable_row_counts,
            self.reachable_row_count,
            self.exact_span_counts,
            self.exact_span_count,
            self.boundary_reachability_complete,
            self.independent_indirect_rules_complete,
            self.provisional_boundary_reachability_complete,
            self.provisional_rule_set_bound,
            self.exact_span_parity_bound,
            self.complete_decoder_graph,
            self.execution_history_bound,
            self.gap_free_history,
            self.live_collector_provenance_bound,
            self.verifier_authority,
            self.rollout_authority,
            self.test_evolution_authority,
            self.non_authoritative,
            self.backend,
            self._inventory,
        )

    def canonical_bytes(self, deadline_monotonic: float | None = None) -> bytes:
        deadline = _deadline(deadline_monotonic)
        initial_state = self._public_state()
        if (
            not _mint_is_current(self, self._mint_witness, (self._inventory,))
            or self._inventory.require_authoritative_spans(deadline) is not self
            or self.decode_requests is not self._inventory._decode_requests
            or self.reachable_row_counts is not self._inventory.reachable_row_counts
            or type(self.reachable_row_count) is not int
            or self.reachable_row_count != self._inventory.reachable_row_count
            or self.exact_span_counts is not self._inventory.exact_span_counts
            or type(self.exact_span_count) is not int
            or self.exact_span_count != self._inventory.exact_span_count
            or any(
                actual is not expected
                for actual, expected in zip(
                    (
                        self.boundary_reachability_complete,
                        self.independent_indirect_rules_complete,
                        self.provisional_boundary_reachability_complete,
                        self.provisional_rule_set_bound,
                        self.exact_span_parity_bound,
                        self.complete_decoder_graph,
                        self.execution_history_bound,
                        self.gap_free_history,
                        self.live_collector_provenance_bound,
                        self.verifier_authority,
                        self.rollout_authority,
                        self.test_evolution_authority,
                        self.non_authoritative,
                    ),
                    (
                        True, True, False, False, False, False, False,
                        False, False, False, False, False, True,
                    ),
                    strict=True,
                )
            )
            or type(self.backend) is not str
            or self.backend != SPAN_BACKEND
        ):
            _fail("authoritative reachable spans lost retained inventory identity")
        request_bytes = _request_bytes(self.decode_requests, deadline)
        raw = _canonical_bytes({
            "backend": self.backend,
            "boundary_reachability_complete": True,
            "complete_decoder_graph": False,
            "decode_requests": [json.loads(item) for item in request_bytes],
            "exact_span_counts": list(self.exact_span_counts),
            "exact_span_count": self.exact_span_count,
            "exact_span_parity_bound": False,
            "execution_history_bound": False,
            "gap_free_history": False,
            "independent_indirect_rules_complete": True,
            "live_collector_provenance_bound": False,
            "non_authoritative": True,
            "provisional_boundary_reachability_complete": False,
            "provisional_rule_set_bound": False,
            "reachable_row_counts": list(self.reachable_row_counts),
            "reachable_row_count": self.reachable_row_count,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "verifier_authority": False,
        }, deadline)
        final_state = self._public_state()
        if (
            len(final_state) != len(initial_state)
            or any(left is not right for left, right in zip(final_state, initial_state))
            or not _mint_is_current(self, self._mint_witness, (self._inventory,))
            or _request_bytes(self.decode_requests, deadline) != request_bytes
        ):
            _fail("authoritative reachable spans changed during canonicalization")
        return raw

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("AuthoritativeReachableSpans cannot be serialized")


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class IndependentRuleReachabilityInventory:
    """Builder-minted independent-rule frontier and optional complete spans."""

    boundary_index_sha256: str
    root_authority_sha256: str
    libgcc_binding_sha256: str
    forbidden_authority_sha256: str
    rule_sha256s: tuple[str, ...]
    used_rule_sha256s: tuple[str, ...]
    unused_rule_sha256s: tuple[str, ...]
    dispositions: tuple[IndirectSiteDisposition, ...]
    reachable_row_counts: tuple[int, ...]
    reachable_row_count: int
    reachable_row_capacity: int
    reachable_row_capacity_headroom: int
    reachable_indirect_site_count: int
    bound_indirect_site_count: int
    missing_independent_rule_count: int
    exact_span_counts: tuple[int, ...]
    exact_span_count: int
    boundary_reachability_complete: bool
    independent_indirect_rules_complete: bool
    provisional_boundary_reachability_complete: bool
    provisional_rule_set_bound: bool
    exact_span_parity_bound: bool
    complete_decoder_graph: bool
    execution_history_bound: bool
    gap_free_history: bool
    live_collector_provenance_bound: bool
    runtime_history_bound: bool
    confinement_complete: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    inventory_sha256: str
    schema_version: int
    backend: str
    _index: HeldClosureBoundaryIndex = field(repr=False, compare=False)
    _roots: ConfinedRootAuthority = field(repr=False, compare=False)
    _binding: LibgccJumpTableBinding = field(repr=False, compare=False)
    _forbidden: I4D1FForbiddenAuthoritySources = field(repr=False, compare=False)
    _source: _RetainedSourceSnapshot = field(repr=False, compare=False)
    _decode_requests: tuple[ImmutableObjectDecodeRequest, ...] = field(repr=False, compare=False)
    _retained_component_state: tuple[object, ...] = field(repr=False, compare=False)
    _spans: AuthoritativeReachableSpans | None = field(repr=False, compare=False)
    _mint_witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        index: HeldClosureBoundaryIndex,
        roots: ConfinedRootAuthority,
        binding: LibgccJumpTableBinding,
        forbidden: I4D1FForbiddenAuthoritySources,
        source: _RetainedSourceSnapshot,
        dispositions: tuple[IndirectSiteDisposition, ...],
        requests: tuple[ImmutableObjectDecodeRequest, ...],
        row_counts: tuple[int, ...],
        span_counts: tuple[int, ...],
        used_rule_sha256s: tuple[str, ...],
        unused_rule_sha256s: tuple[str, ...],
        deadline_monotonic: float | None,
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("IndependentRuleReachabilityInventory is builder-minted")
        complete = bool(requests) and all(item.status == "bound" for item in dispositions)
        reachable_row_count = sum(row_counts)
        bound_site_count = sum(item.status == "bound" for item in dispositions)
        component_state = _component_state(
            dispositions,
            requests,
            row_counts,
            span_counts,
            used_rule_sha256s,
            unused_rule_sha256s,
            deadline_monotonic,
        )
        values: dict[str, object] = {
            "boundary_index_sha256": source.index_sha256,
            "root_authority_sha256": source.root_authority_sha256,
            "libgcc_binding_sha256": hashlib.sha256(source.binding_bytes).hexdigest(),
            "forbidden_authority_sha256": forbidden.artifact_sha256,
            "rule_sha256s": _rule_digests(source.rules, deadline_monotonic),
            "used_rule_sha256s": used_rule_sha256s,
            "unused_rule_sha256s": unused_rule_sha256s,
            "dispositions": dispositions,
            "reachable_row_counts": row_counts,
            "reachable_row_count": reachable_row_count,
            "reachable_row_capacity": MAX_DECODED_INSTRUCTIONS,
            "reachable_row_capacity_headroom": (
                MAX_DECODED_INSTRUCTIONS - reachable_row_count
            ),
            "reachable_indirect_site_count": len(dispositions),
            "bound_indirect_site_count": bound_site_count,
            "missing_independent_rule_count": len(dispositions) - bound_site_count,
            "exact_span_counts": span_counts,
            "exact_span_count": sum(span_counts),
            "boundary_reachability_complete": complete,
            "independent_indirect_rules_complete": complete,
            "provisional_boundary_reachability_complete": False,
            "provisional_rule_set_bound": False,
            "exact_span_parity_bound": False,
            "complete_decoder_graph": False,
            "execution_history_bound": False,
            "gap_free_history": False,
            "live_collector_provenance_bound": False,
            "runtime_history_bound": False,
            "confinement_complete": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "non_authoritative": True,
            "inventory_sha256": "",
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "_index": index,
            "_roots": roots,
            "_binding": binding,
            "_forbidden": forbidden,
            "_source": source,
            "_decode_requests": requests,
            "_retained_component_state": component_state,
            "_spans": None,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        raw = self._unsigned_bytes(_deadline(deadline_monotonic))
        object.__setattr__(self, "inventory_sha256", hashlib.sha256(raw).hexdigest())
        initial_sources = self._mint_sources()
        witness = _retain_mint(self, initial_sources)
        object.__setattr__(self, "_mint_witness", witness)
        if complete:
            object.__setattr__(self, "_spans", AuthoritativeReachableSpans(_TOKEN, self))
            _update_mint_sources(
                self, witness, initial_sources, self._mint_sources()
            )

    def _mint_sources(self) -> tuple[object, ...]:
        source = self._source
        return (
            self._index, self._roots, self._binding, self._forbidden, source,
            source.snapshots, source.snapshot_states, source.roots,
            source.original_roots, source.root_states, source.rules,
            source.original_rules, source.rule_states, source.combined_forbidden,
            source.indexes, source.binding_bytes, source.root_bytes,
            source.forbidden_bytes, self._binding.indirect_site_rules,
            self.rule_sha256s, self.inventory_sha256, self.dispositions,
            self._decode_requests, self.reachable_row_counts,
            self.exact_span_counts, self.used_rule_sha256s,
            self.unused_rule_sha256s, self._retained_component_state, self._spans,
        )

    def _payload(self, deadline: float | None) -> dict[str, object]:
        disposition_payloads: list[dict[str, object]] = []
        for ordinal, item in enumerate(self.dispositions):
            if ordinal % 32 == 0:
                _check(deadline)
            disposition_payloads.append(item.canonical_payload())
        return {
            "backend": self.backend,
            "boundary_index_sha256": self.boundary_index_sha256,
            "boundary_reachability_complete": self.boundary_reachability_complete,
            "bound_indirect_site_count": self.bound_indirect_site_count,
            "complete_decoder_graph": self.complete_decoder_graph,
            "confinement_complete": self.confinement_complete,
            "dispositions": disposition_payloads,
            "exact_span_count": self.exact_span_count,
            "exact_span_counts": list(self.exact_span_counts),
            "exact_span_parity_bound": self.exact_span_parity_bound,
            "execution_history_bound": self.execution_history_bound,
            "forbidden_authority_sha256": self.forbidden_authority_sha256,
            "gap_free_history": self.gap_free_history,
            "independent_indirect_rules_complete": self.independent_indirect_rules_complete,
            "libgcc_binding_sha256": self.libgcc_binding_sha256,
            "live_collector_provenance_bound": self.live_collector_provenance_bound,
            "non_authoritative": self.non_authoritative,
            "missing_independent_rule_count": self.missing_independent_rule_count,
            "provisional_boundary_reachability_complete": self.provisional_boundary_reachability_complete,
            "provisional_rule_set_bound": self.provisional_rule_set_bound,
            "reachable_row_counts": list(self.reachable_row_counts),
            "reachable_row_count": self.reachable_row_count,
            "reachable_row_capacity": self.reachable_row_capacity,
            "reachable_row_capacity_headroom": self.reachable_row_capacity_headroom,
            "reachable_indirect_site_count": self.reachable_indirect_site_count,
            "root_authority_sha256": self.root_authority_sha256,
            "rollout_authority": self.rollout_authority,
            "rule_sha256s": list(self.rule_sha256s),
            "used_rule_sha256s": list(self.used_rule_sha256s),
            "unused_rule_sha256s": list(self.unused_rule_sha256s),
            "runtime_history_bound": self.runtime_history_bound,
            "schema_version": self.schema_version,
            "test_evolution_authority": self.test_evolution_authority,
            "verifier_authority": self.verifier_authority,
        }

    def _unsigned_bytes(self, deadline: float | None) -> bytes:
        return _canonical_bytes(self._payload(deadline), deadline)

    def canonical_bytes(self, deadline_monotonic: float | None = None) -> bytes:
        deadline = _deadline(deadline_monotonic)
        retained_sources = self._mint_sources()
        if not _mint_is_current(self, self._mint_witness, retained_sources):
            _fail("independent reachability retained source identity differs")
        _validate_source_snapshot(
            self._index,
            self._roots,
            self._binding,
            self._forbidden,
            self._source,
            deadline,
        )
        current_component_state = _component_state(
            self.dispositions,
            self._decode_requests,
            self.reachable_row_counts,
            self.exact_span_counts,
            self.used_rule_sha256s,
            self.unused_rule_sha256s,
            deadline,
        )
        complete = bool(self._decode_requests) and all(
            item.status == "bound" for item in self.dispositions
        )
        if (
            any(
                type(value) is not str
                for value in (
                    self.boundary_index_sha256,
                    self.root_authority_sha256,
                    self.libgcc_binding_sha256,
                    self.forbidden_authority_sha256,
                    self.inventory_sha256,
                )
            )
            or any(
                type(value) is not int
                for value in (
                    self.reachable_row_count,
                    self.reachable_row_capacity,
                    self.reachable_row_capacity_headroom,
                    self.reachable_indirect_site_count,
                    self.bound_indirect_site_count,
                    self.missing_independent_rule_count,
                    self.exact_span_count,
                    self.schema_version,
                )
            )
            or type(self.rule_sha256s) is not tuple
            or any(
                type(value) is not str
                or len(value) != 64
                or any(
                    character not in "0123456789abcdef" for character in value
                )
                for value in self.rule_sha256s
            )
            or self._source.index_sha256 != self.boundary_index_sha256
            or self._source.root_authority_sha256 != self.root_authority_sha256
            or self.libgcc_binding_sha256 != hashlib.sha256(
                self._source.binding_bytes
            ).hexdigest()
            or self.forbidden_authority_sha256 != self._forbidden.artifact_sha256
            or self.rule_sha256s != _rule_digests(
                self._source.rules, deadline
            )
            or current_component_state != self._retained_component_state
            or self.reachable_row_count != sum(self.reachable_row_counts)
            or self.reachable_row_capacity != MAX_DECODED_INSTRUCTIONS
            or self.reachable_row_capacity_headroom != (
                MAX_DECODED_INSTRUCTIONS - self.reachable_row_count
            )
            or self.reachable_indirect_site_count != len(self.dispositions)
            or self.bound_indirect_site_count != sum(
                item.status == "bound" for item in self.dispositions
            )
            or self.missing_independent_rule_count != (
                len(self.dispositions) - self.bound_indirect_site_count
            )
            or self.exact_span_count != sum(self.exact_span_counts)
            or self.boundary_reachability_complete is not complete
            or self.independent_indirect_rules_complete is not complete
            or (self._spans is not None) is not complete
            or any(
                actual is not expected
                for actual, expected in zip(
                    (
                        self.exact_span_parity_bound, self.complete_decoder_graph,
                        self.provisional_boundary_reachability_complete,
                        self.provisional_rule_set_bound,
                        self.execution_history_bound, self.gap_free_history,
                        self.live_collector_provenance_bound,
                        self.runtime_history_bound, self.confinement_complete,
                        self.verifier_authority, self.rollout_authority,
                        self.test_evolution_authority, self.non_authoritative,
                    ),
                    (
                        False, False, False, False, False, False, False,
                        False, False, False, False, False, True,
                    ),
                    strict=True,
                )
            )
            or self.schema_version != SCHEMA_VERSION
            or type(self.backend) is not str
            or self.backend != BACKEND
        ):
            _fail("independent reachability inventory retained inputs differ")
        raw = self._unsigned_bytes(deadline)
        if (
            self.inventory_sha256 != hashlib.sha256(raw).hexdigest()
            or _component_state(
                self.dispositions,
                self._decode_requests,
                self.reachable_row_counts,
                self.exact_span_counts,
                self.used_rule_sha256s,
                self.unused_rule_sha256s,
                deadline,
            ) != self._retained_component_state
            or self._unsigned_bytes(deadline) != raw
            or not _mint_is_current(
                self, self._mint_witness, retained_sources
            )
        ):
            _fail("independent reachability inventory digest is stale")
        return raw

    def require_authoritative_spans(
        self, deadline_monotonic: float | None = None
    ) -> AuthoritativeReachableSpans:
        if deadline_monotonic is None:
            _fail("authoritative reachable spans require one finite future deadline")
        self.canonical_bytes(deadline_monotonic)
        if (
            not self.boundary_reachability_complete
            or not self.independent_indirect_rules_complete
            or type(self._spans) is not AuthoritativeReachableSpans
            or self._spans._inventory is not self
            or not _mint_is_current(
                self._spans, self._spans._mint_witness, (self,)
            )
        ):
            _fail("independent indirect-rule frontier has unresolved gaps")
        return self._spans

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("IndependentRuleReachabilityInventory cannot be serialized")


def _source_snapshot(
    index: HeldClosureBoundaryIndex,
    roots: ConfinedRootAuthority,
    binding: LibgccJumpTableBinding,
    forbidden: I4D1FForbiddenAuthoritySources,
    deadline: float | None,
) -> _RetainedSourceSnapshot:
    if type(index) is not HeldClosureBoundaryIndex:
        raise TypeError("index must be one exact HeldClosureBoundaryIndex")
    if type(roots) is not ConfinedRootAuthority:
        raise TypeError("roots must be one exact ConfinedRootAuthority")
    if type(binding) is not LibgccJumpTableBinding:
        raise TypeError("libgcc binding must be one exact LibgccJumpTableBinding")
    if type(forbidden) is not I4D1FForbiddenAuthoritySources:
        raise TypeError("forbidden sources must be exact I4D1F authority sources")
    _check(deadline)
    try:
        binding_bytes = binding.canonical_bytes()
        _check(deadline)
        forbidden_bytes = _canonical_bytes(forbidden.canonical_payload(), deadline)
        root_bytes = _canonical_bytes(roots.canonical_payload(), deadline)
        indexes, index_sha256, closure_sha256, startup_sha256, index_forbidden = _index_inputs(index, deadline)
    except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
        raise IndependentRuleReachabilityError("independent reachability source validation failed") from exc
    if (
        binding._manifest is not index._startup
        or index.immutable_tool_provenance_bound is not True
        or roots.object_closure_sha256 != closure_sha256
        or roots.d8i1_sha256 != startup_sha256
        or binding.d8i1_manifest_sha256 != startup_sha256
    ):
        _fail(
            "independent reachability source identities, immutable-tool provenance, "
            "or lineage differ"
        )
    original_roots = roots.root_entries
    root_states = tuple(
        (item.object_index, item.virtual_address) for item in original_roots
    )
    root_entries = tuple(
        ObjectRelativeLocation(object_index, virtual_address)
        for object_index, virtual_address in root_states
    )
    if (
        type(original_roots) is not tuple
        or any(type(item) is not ObjectRelativeLocation for item in original_roots)
        or root_entries != tuple(sorted(set(root_entries)))
        or not root_entries
    ):
        _fail("confined root entries are not exact canonical inputs")
    snapshots = tuple(item.require_packed_snapshot(deadline) for item in indexes)
    snapshot_states = tuple(_snapshot_state(item) for item in snapshots)
    combined_forbidden = frozenset({
        *index_forbidden,
        *forbidden.forbidden_authority_source_sha256s,
        forbidden.artifact_sha256,
        forbidden.source_report_raw_sha256,
    })
    rules, original_rules, states = _freeze_rules(
        binding.indirect_site_rules, combined_forbidden, deadline
    )
    _check(deadline)
    binding_after = binding.canonical_bytes()
    _check(deadline)
    if (
        binding_after != binding_bytes
        or _canonical_bytes(roots.canonical_payload(), deadline) != root_bytes
        or _canonical_bytes(forbidden.canonical_payload(), deadline) != forbidden_bytes
        or roots.root_entries is not original_roots
        or tuple(
            (item.object_index, item.virtual_address) for item in original_roots
        ) != root_states
        or binding.indirect_site_rules is not original_rules
        or tuple(_rule_state(rule) for rule in original_rules) != states
    ):
        _fail("independent reachability source changed during snapshot")
    _check(deadline)
    return _RetainedSourceSnapshot(
        snapshots=snapshots,
        snapshot_states=snapshot_states,
        roots=root_entries,
        original_roots=original_roots,
        root_states=root_states,
        rules=rules,
        original_rules=original_rules,
        rule_states=states,
        combined_forbidden=combined_forbidden,
        indexes=indexes,
        index_sha256=index_sha256,
        closure_sha256=closure_sha256,
        startup_sha256=startup_sha256,
        root_authority_sha256=roots.root_authority_sha256,
        binding_bytes=binding_bytes,
        root_bytes=root_bytes,
        forbidden_bytes=forbidden_bytes,
    )


def _validate_source_snapshot(
    index: HeldClosureBoundaryIndex,
    roots: ConfinedRootAuthority,
    binding: LibgccJumpTableBinding,
    forbidden: I4D1FForbiddenAuthoritySources,
    source: _RetainedSourceSnapshot,
    deadline: float | None,
) -> None:
    """Reauthenticate retained inputs without rerunning graph reachability."""
    if type(source) is not _RetainedSourceSnapshot:
        _fail("independent reachability retained source type differs")
    _check(deadline)
    try:
        binding_bytes = binding.canonical_bytes()
        _check(deadline)
        forbidden_bytes = _canonical_bytes(forbidden.canonical_payload(), deadline)
        root_bytes = _canonical_bytes(roots.canonical_payload(), deadline)
        indexes, index_sha256, closure_sha256, startup_sha256, index_forbidden = _index_inputs(index, deadline)
    except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
        raise IndependentRuleReachabilityError(
            "independent reachability source final validation failed"
        ) from exc
    combined_forbidden = frozenset({
        *index_forbidden,
        *forbidden.forbidden_authority_source_sha256s,
        forbidden.artifact_sha256,
        forbidden.source_report_raw_sha256,
    })
    original_rules, states = _validate_rules(
        binding.indirect_site_rules, combined_forbidden, deadline
    )
    frozen_rules, frozen_states = _validate_rules(
        source.rules, combined_forbidden, deadline
    )
    original_roots = roots.root_entries
    root_states = tuple(
        (item.object_index, item.virtual_address) for item in original_roots
    )
    frozen_root_states = tuple(
        (item.object_index, item.virtual_address) for item in source.roots
    )
    snapshots_match = (
        len(source.snapshots) == len(indexes)
        and source.snapshot_states == tuple(
            _snapshot_state(item) for item in source.snapshots
        )
        and all(
            snapshot.object_index == item.object_index
            and snapshot.canonical_path == item.canonical_path
            and snapshot.elf_type == item.elf_type
            and snapshot.elf_sha256 == item.elf_sha256
            and snapshot.row_count == item.row_count
            and snapshot.packed_rows is item.packed_rows
            and snapshot.packed_rows_sha256 == item.packed_rows_sha256
            for snapshot, item in zip(source.snapshots, indexes, strict=True)
        )
    )
    if (
        indexes is not source.indexes
        or index_sha256 != source.index_sha256
        or closure_sha256 != source.closure_sha256
        or startup_sha256 != source.startup_sha256
        or binding._manifest is not index._startup
        or index.immutable_tool_provenance_bound is not True
        or roots.object_closure_sha256 != closure_sha256
        or roots.d8i1_sha256 != startup_sha256
        or roots.root_authority_sha256 != source.root_authority_sha256
        or binding.d8i1_manifest_sha256 != startup_sha256
        or binding_bytes != source.binding_bytes
        or forbidden_bytes != source.forbidden_bytes
        or root_bytes != source.root_bytes
        or original_roots is not source.original_roots
        or root_states != source.root_states
        or frozen_root_states != source.root_states
        or binding.indirect_site_rules is not source.original_rules
        or original_rules is not source.original_rules
        or states != source.rule_states
        or frozen_rules is not source.rules
        or frozen_states != source.rule_states
        or combined_forbidden != source.combined_forbidden
        or not snapshots_match
    ):
        _fail("independent reachability retained source changed")
    _check(deadline)


def inventory_independent_rule_reachability(
    index: HeldClosureBoundaryIndex,
    roots: ConfinedRootAuthority,
    libgcc_binding: LibgccJumpTableBinding,
    *,
    deadline_monotonic: float | None = None,
) -> IndependentRuleReachabilityInventory:
    """Inventory G6C/G3 reachability using only retained libgcc authority."""
    deadline = _deadline(deadline_monotonic)
    if type(index) is not HeldClosureBoundaryIndex:
        raise TypeError("index must be one exact HeldClosureBoundaryIndex")
    if type(roots) is not ConfinedRootAuthority:
        raise TypeError("roots must be one exact ConfinedRootAuthority")
    if type(libgcc_binding) is not LibgccJumpTableBinding:
        raise TypeError("libgcc binding must be one exact LibgccJumpTableBinding")
    forbidden = load_phase1d5_i4d1f_forbidden_authority_sources()
    source = _source_snapshot(index, roots, libgcc_binding, forbidden, deadline)
    dispositions, requests, rows, spans, used_rules, unused_rules = _derive_components(
        source.snapshots, source.roots, source.rules,
        forbidden_authority_sha256s=source.combined_forbidden,
        deadline_monotonic=deadline,
    )
    _validate_source_snapshot(
        index, roots, libgcc_binding, forbidden, source, deadline
    )
    result = IndependentRuleReachabilityInventory(
        _TOKEN,
        index=index,
        roots=roots,
        binding=libgcc_binding,
        forbidden=forbidden,
        source=source,
        dispositions=dispositions,
        requests=requests,
        row_counts=rows,
        span_counts=spans,
        used_rule_sha256s=used_rules,
        unused_rule_sha256s=unused_rules,
        deadline_monotonic=deadline,
    )
    return result
