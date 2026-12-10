"""Bounded reachable-span planning over the held five-object boundary index.

The G6C index contains raw-byte-corroborated linear instruction starts.  This
module inventories the graph-planning layer: it walks exact starts from the
independently pinned lifecycle roots under a provisional per-site rule set,
then emits maximal exact spans suitable for diagnostic decoder work.  Raw
caller rules are never promoted to independent authority.  A later phase must
bind a descriptor-held static policy before exact-span parity or a
``CompleteDecoderGraph`` can be minted.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import hashlib
import json
import math
import struct
import time
from typing import NoReturn

from .forward_edge_confined_root_authority import ConfinedRootAuthority
from .forward_edge_live_decoder import (
    IndirectSiteRule,
    MAX_DECODED_INSTRUCTIONS,
    MAX_INDIRECT_SITES,
    MAX_SPANS,
    MAX_TOTAL_INDIRECT_TARGETS,
    ObjectRelativeLocation,
)
from .forward_edge_object_closure import ET_DYN, ET_EXEC
from .forward_edge_streaming_index import (
    HeldClosureBoundaryIndex,
    PackedBoundarySnapshot,
    PackedBoundaryRow,
    PackedObjectBoundaryIndex,
)
from .forward_edge_tool_runner import ExactSpan, ImmutableObjectDecodeRequest


SCHEMA_VERSION = 1
BACKEND = "held-boundary-reachable-exact-span-plan-x86_64-v1"
MAX_CANONICAL_BYTES = 2 * 1024 * 1024
_ROW = struct.Struct(">QQBBQ15s")
_TERMINATORS = (
    "none", "call_direct", "call_indirect", "jump_direct",
    "jump_indirect", "conditional", "ret", "syscall", "trap",
)
_DIRECT = frozenset({"call_direct", "jump_direct", "conditional"})
_CONTINUING = frozenset({
    "none", "call_direct", "call_indirect", "conditional", "syscall",
})
_TOKEN = object()


class ReachableSpanPlanError(RuntimeError):
    """Reachable boundary closure or its independent inputs failed closed."""


def _fail(message: str) -> NoReturn:
    raise ReachableSpanPlanError(message)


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
        _fail("reachable-span deadline expired")
    return result


def _check(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        _fail("reachable-span deadline expired")


def _row_at(packed: bytes, row_count: int, address: int) -> PackedBoundaryRow | None:
    """Binary-search one already validated G6C packed snapshot."""
    low = 0
    high = row_count
    while low < high:
        middle = (low + high) // 2
        row_address = struct.unpack_from(">Q", packed, middle * _ROW.size)[0]
        if row_address < address:
            low = middle + 1
        else:
            high = middle
    if low >= row_count:
        return None
    virtual_address, file_offset, length, kind, target, padded = _ROW.unpack_from(
        packed, low * _ROW.size
    )
    if virtual_address != address:
        return None
    if kind >= len(_TERMINATORS) or not 1 <= length <= 15 or any(padded[length:]):
        _fail("validated packed boundary snapshot became malformed")
    terminator = _TERMINATORS[kind]
    if terminator not in _DIRECT and target != 0:
        _fail("validated packed boundary snapshot invented a direct target")
    return PackedBoundaryRow(
        virtual_address,
        file_offset,
        length,
        padded[:length],
        terminator,
        target if terminator in _DIRECT else None,
    )


def _snapshot_rules(
    rules: object,
    forbidden: frozenset[str],
    deadline: float | None,
) -> tuple[
    tuple[IndirectSiteRule, ...],
    tuple[tuple[object, ...], ...],
]:
    if type(rules) is not tuple or len(rules) > MAX_INDIRECT_SITES:
        _fail("indirect-site rules are not exact canonical bounded inputs")
    if any(type(rule) is not IndirectSiteRule for rule in rules):
        _fail("indirect-site rules are not exact canonical bounded inputs")
    exact_rules = rules
    total_targets = 0
    previous: IndirectSiteRule | None = None
    sites: set[ObjectRelativeLocation] = set()
    for ordinal, rule in enumerate(exact_rules):
        if ordinal % 32 == 0:
            _check(deadline)
        total_targets += len(rule.allowed_targets)
        if (
            total_targets > MAX_TOTAL_INDIRECT_TARGETS
            or (previous is not None and not previous < rule)
            or rule.site in sites
        ):
            _fail("indirect-site rules are not exact canonical bounded inputs")
        sites.add(rule.site)
        previous = rule
    pins: set[str] = set()
    snapshots: list[IndirectSiteRule] = []
    states: list[tuple[object, ...]] = []
    for ordinal, rule in enumerate(exact_rules):
        if ordinal % 32 == 0:
            _check(deadline)
        try:
            rule.__post_init__()
        except ValueError as exc:
            raise ReachableSpanPlanError("indirect-site rule is stale") from exc
        if (
            rule.authority_source_sha256 in forbidden
            or rule.authority_pin_sha256 in forbidden
            or rule.authority_pin_sha256 in pins
        ):
            _fail("provisional rule binding collides with index evidence")
        pins.add(rule.authority_pin_sha256)
        state = (
            rule.site.object_index,
            rule.site.virtual_address,
            rule.terminator,
            tuple(
                (target.object_index, target.virtual_address)
                for target in rule.allowed_targets
            ),
            rule.authority_kind,
            rule.authority_source_sha256,
            rule.authority_pin_sha256,
        )
        states.append(state)
        snapshots.append(IndirectSiteRule(
            ObjectRelativeLocation(state[0], state[1]),
            state[2],
            tuple(ObjectRelativeLocation(*target) for target in state[3]),
            state[4],
            state[5],
            state[6],
        ))
        current = (
            rule.site.object_index,
            rule.site.virtual_address,
            rule.terminator,
            tuple(
                (target.object_index, target.virtual_address)
                for target in rule.allowed_targets
            ),
            rule.authority_kind,
            rule.authority_source_sha256,
            rule.authority_pin_sha256,
        )
        if current != state:
            _fail("provisional rule changed during snapshot")
    _check(deadline)
    return tuple(snapshots), tuple(states)


def _rule_state(rule: IndirectSiteRule) -> tuple[object, ...]:
    return (
        rule.site.object_index,
        rule.site.virtual_address,
        rule.terminator,
        tuple(
            (target.object_index, target.virtual_address)
            for target in rule.allowed_targets
        ),
        rule.authority_kind,
        rule.authority_source_sha256,
        rule.authority_pin_sha256,
    )


def _root_state(roots: ConfinedRootAuthority) -> tuple[object, ...]:
    return (
        roots.object_closure_sha256,
        roots.d8i1_sha256,
        roots.root_authority_source_sha256,
        roots.root_authority_sha256,
        tuple(
            (entry.object_index, entry.virtual_address)
            for entry in roots.root_entries
        ),
    )


def _snapshot_root_state(roots: ConfinedRootAuthority) -> tuple[object, ...]:
    try:
        state = _root_state(roots)
        roots.canonical_payload()
        if _root_state(roots) != state:
            _fail("confined root source changed during validation")
        return state
    except ReachableSpanPlanError:
        raise
    except (AttributeError, TypeError, ValueError) as exc:
        raise ReachableSpanPlanError("confined root source is malformed") from exc


def _derive_components(
    indexes: tuple[PackedObjectBoundaryIndex, ...],
    roots: tuple[ObjectRelativeLocation, ...],
    rules: tuple[IndirectSiteRule, ...],
    *,
    forbidden_authority_sha256s: frozenset[str],
    deadline_monotonic: float | None,
) -> tuple[
    tuple[ImmutableObjectDecodeRequest, ...],
    tuple[int, ...],
    tuple[int, ...],
]:
    deadline = _deadline(deadline_monotonic)
    if (
        type(indexes) is not tuple
        or not indexes
        or any(type(item) is not PackedObjectBoundaryIndex for item in indexes)
        or tuple(item.object_index for item in indexes) != tuple(range(len(indexes)))
        or type(roots) is not tuple
        or not roots
        or any(type(item) is not ObjectRelativeLocation for item in roots)
    ):
        _fail("reachable-span index or root inputs are malformed")
    if roots != tuple(sorted(set(roots))):
        _fail("reachable-span roots are not exact canonical inputs")
    snapshots = tuple(item.require_packed_snapshot(deadline) for item in indexes)
    if tuple(item.object_index for item in snapshots) != tuple(range(len(indexes))):
        _fail("packed boundary snapshots changed object order")
    frozen_rules, original_rule_states = _snapshot_rules(
        rules, forbidden_authority_sha256s, deadline
    )
    packed = tuple(item.packed_rows for item in snapshots)
    counts = tuple(item.row_count for item in snapshots)
    rule_by_site = {rule.site: rule for rule in frozen_rules}
    required_span_starts: list[set[int]] = [set() for _ in indexes]
    for root in roots:
        if root.object_index >= len(indexes):
            _fail("reachable root leaves the held closure")
        required_span_starts[root.object_index].add(root.virtual_address)
    for rule in frozen_rules:
        for target in rule.allowed_targets:
            if target.object_index >= len(indexes):
                _fail("indirect target leaves the held closure")
            required_span_starts[target.object_index].add(target.virtual_address)
    pending = deque(roots)
    reached: list[set[int]] = [set() for _ in indexes]
    used_rules: set[ObjectRelativeLocation] = set()
    work = 0
    while pending:
        if work % 256 == 0:
            _check(deadline)
        location = pending.popleft()
        if (
            location.object_index >= len(indexes)
            or location.virtual_address in reached[location.object_index]
        ):
            if location.object_index >= len(indexes):
                _fail("reachable successor leaves the held closure")
            continue
        row = _row_at(
            packed[location.object_index],
            counts[location.object_index],
            location.virtual_address,
        )
        if row is None:
            _fail("reachable successor is not a linear-sweep instruction start")
        reached[location.object_index].add(location.virtual_address)
        work += 1
        if work > MAX_DECODED_INSTRUCTIONS:
            _fail("reachable boundary count exceeds complete-graph capacity")
        successors: list[ObjectRelativeLocation] = []
        if row.terminator in _CONTINUING:
            successors.append(ObjectRelativeLocation(
                location.object_index, row.end_virtual_address
            ))
        if row.terminator in _DIRECT:
            assert row.direct_target_rip is not None
            successors.append(ObjectRelativeLocation(
                location.object_index, row.direct_target_rip
            ))
        if row.terminator in {"call_indirect", "jump_indirect"}:
            rule = rule_by_site.get(location)
            if rule is None or rule.terminator != row.terminator:
                _fail("reachable indirect instruction lacks one exact rule")
            used_rules.add(location)
            successors.extend(rule.allowed_targets)
        pending.extend(successors)
    if used_rules != set(rule_by_site):
        _fail("indirect-site rules include unreachable authority")

    requests: list[ImmutableObjectDecodeRequest] = []
    row_counts: list[int] = []
    span_counts: list[int] = []
    for object_index, (item, addresses) in enumerate(zip(snapshots, reached)):
        _check(deadline)
        if not addresses:
            _fail("reachable closure omits one exact held object")
        ordered = sorted(addresses)
        spans: list[ExactSpan] = []
        start = ordered[0]
        previous = _row_at(packed[object_index], counts[object_index], start)
        assert previous is not None
        end = previous.end_virtual_address
        for ordinal, address in enumerate(ordered[1:], start=1):
            if ordinal % 256 == 0:
                _check(deadline)
            current = _row_at(packed[object_index], counts[object_index], address)
            assert current is not None
            if address != end or address in required_span_starts[object_index]:
                spans.append(ExactSpan(start, end))
                if len(spans) >= MAX_SPANS:
                    _fail("reachable exact-span count exceeds decoder capacity")
                start = address
            end = current.end_virtual_address
        spans.append(ExactSpan(start, end))
        if len(spans) > MAX_SPANS:
            _fail("reachable exact-span count exceeds decoder capacity")
        elf_type = "ET_EXEC" if item.elf_type == ET_EXEC else "ET_DYN"
        if item.elf_type not in {ET_EXEC, ET_DYN}:
            _fail("reachable object ELF type is unsupported")
        requests.append(ImmutableObjectDecodeRequest(
            object_index=object_index,
            canonical_path=item.canonical_path,
            elf_sha256=item.elf_sha256,
            elf_type=elf_type,
            spans=tuple(spans),
        ))
        row_counts.append(len(ordered))
        span_counts.append(len(spans))
        if sum(span_counts) > MAX_SPANS:
            _fail("aggregate reachable exact-span count exceeds graph capacity")
    for original, expected in zip(rules, original_rule_states, strict=True):
        if _rule_state(original) != expected:
            _fail("provisional rule source changed during reachability")
    for original, snapshot in zip(indexes, snapshots, strict=True):
        original.require_packed_snapshot(deadline)
        if (
            original.object_index != snapshot.object_index
            or original.canonical_path != snapshot.canonical_path
            or original.elf_type != snapshot.elf_type
            or original.elf_sha256 != snapshot.elf_sha256
            or original.row_count != snapshot.row_count
            or original.packed_rows is not snapshot.packed_rows
            or original.packed_rows_sha256 != snapshot.packed_rows_sha256
        ):
            _fail("packed boundary source changed during reachability")
    _check(deadline)
    return tuple(requests), tuple(row_counts), tuple(span_counts)


@dataclass(frozen=True, slots=True, init=False)
class ReachableSpanPlanningInventory:
    """Provisional G6C reachability inventory awaiting static rule authority."""

    boundary_index_sha256: str
    root_authority_sha256: str
    provisional_rule_sha256s: tuple[str, ...]
    decode_requests: tuple[ImmutableObjectDecodeRequest, ...]
    reachable_row_counts: tuple[int, ...]
    exact_span_counts: tuple[int, ...]
    reachable_row_count: int
    exact_span_count: int
    boundary_reachability_complete: bool
    provisional_boundary_reachability_complete: bool
    provisional_rule_set_bound: bool
    independent_indirect_rules_complete: bool
    exact_span_parity_bound: bool
    complete_decoder_graph: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    inventory_sha256: str
    schema_version: int
    backend: str
    _index: HeldClosureBoundaryIndex = field(repr=False, compare=False)
    _roots: ConfinedRootAuthority = field(repr=False, compare=False)
    _rules: tuple[IndirectSiteRule, ...] = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        index: HeldClosureBoundaryIndex,
        roots: ConfinedRootAuthority,
        rules: tuple[IndirectSiteRule, ...],
        requests: tuple[ImmutableObjectDecodeRequest, ...],
        row_counts: tuple[int, ...],
        span_counts: tuple[int, ...],
        boundary_index_sha256: str,
        root_authority_sha256: str,
        deadline_monotonic: float | None,
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("reachable span planning inventory is builder-minted")
        values: dict[str, object] = {
            "boundary_index_sha256": boundary_index_sha256,
            "root_authority_sha256": root_authority_sha256,
            "provisional_rule_sha256s": tuple(rule.digest() for rule in rules),
            "decode_requests": requests,
            "reachable_row_counts": row_counts,
            "exact_span_counts": span_counts,
            "reachable_row_count": sum(row_counts),
            "exact_span_count": sum(span_counts),
            "boundary_reachability_complete": False,
            "provisional_boundary_reachability_complete": True,
            "provisional_rule_set_bound": True,
            "independent_indirect_rules_complete": False,
            "exact_span_parity_bound": False,
            "complete_decoder_graph": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "non_authoritative": True,
            "inventory_sha256": "",
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "_index": index,
            "_roots": roots,
            "_rules": rules,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "inventory_sha256",
            hashlib.sha256(self._unsigned_bytes(deadline_monotonic)).hexdigest(),
        )

    def _unsigned_bytes(self, deadline_monotonic: float | None = None) -> bytes:
        deadline = _deadline(deadline_monotonic)
        request_rows: list[object] = []
        for request in self.decode_requests:
            _check(deadline)
            request_rows.append(json.loads(request.canonical_bytes()))
        payload = {
            "backend": self.backend,
            "boundary_index_sha256": self.boundary_index_sha256,
            "boundary_reachability_complete": self.boundary_reachability_complete,
            "complete_decoder_graph": self.complete_decoder_graph,
            "decode_requests": request_rows,
            "exact_span_count": self.exact_span_count,
            "exact_span_counts": list(self.exact_span_counts),
            "exact_span_parity_bound": self.exact_span_parity_bound,
            "independent_indirect_rules_complete": self.independent_indirect_rules_complete,
            "provisional_rule_set_bound": self.provisional_rule_set_bound,
            "provisional_boundary_reachability_complete": (
                self.provisional_boundary_reachability_complete
            ),
            "provisional_rule_sha256s": list(self.provisional_rule_sha256s),
            "non_authoritative": self.non_authoritative,
            "reachable_row_count": self.reachable_row_count,
            "reachable_row_counts": list(self.reachable_row_counts),
            "root_authority_sha256": self.root_authority_sha256,
            "rollout_authority": self.rollout_authority,
            "schema_version": self.schema_version,
            "test_evolution_authority": self.test_evolution_authority,
            "verifier_authority": self.verifier_authority,
        }
        encoded = bytearray()
        encoder = json.JSONEncoder(
            sort_keys=True, separators=(",", ":"), ensure_ascii=True
        )
        for part in encoder.iterencode(payload):
            _check(deadline)
            raw = part.encode("ascii")
            if len(raw) > MAX_CANONICAL_BYTES - len(encoded):
                _fail("reachable span inventory exceeds canonical byte capacity")
            encoded.extend(raw)
        _check(deadline)
        return bytes(encoded)

    def canonical_bytes(self, deadline_monotonic: float | None = None) -> bytes:
        deadline = _deadline(deadline_monotonic)
        if (
            type(self._index) is not HeldClosureBoundaryIndex
            or type(self._roots) is not ConfinedRootAuthority
            or type(self._rules) is not tuple
            or self.schema_version != SCHEMA_VERSION
            or self.backend != BACKEND
            or (
                self.boundary_reachability_complete,
                self.provisional_boundary_reachability_complete,
                self.provisional_rule_set_bound,
                self.independent_indirect_rules_complete,
                self.exact_span_parity_bound,
                self.complete_decoder_graph,
                self.verifier_authority,
                self.rollout_authority,
                self.test_evolution_authority,
                self.non_authoritative,
            ) != (False, True, True, False, False, False, False, False, False, True)
        ):
            _fail("reachable span planning inventory provenance or flags are stale")
        root_state = _snapshot_root_state(self._roots)
        frozen_root_entries = tuple(
            ObjectRelativeLocation(object_index, virtual_address)
            for object_index, virtual_address in root_state[4]
        )
        (
            indexes,
            index_digest,
            index_closure_sha256,
            index_startup_sha256,
            forbidden,
        ) = _index_inputs(self._index, deadline)
        if root_state[:2] != (index_closure_sha256, index_startup_sha256):
            _fail("confined roots differ from the retained G6C closure")
        requests, rows, spans = _derive_components(
            indexes,
            frozen_root_entries,
            self._rules,
            forbidden_authority_sha256s=forbidden,
            deadline_monotonic=deadline,
        )
        if _snapshot_root_state(self._roots) != root_state:
            _fail("confined root source changed during inventory validation")
        if (
            self.boundary_index_sha256 != index_digest
            or self.root_authority_sha256 != root_state[3]
            or self.provisional_rule_sha256s
            != tuple(rule.digest() for rule in self._rules)
            or self.decode_requests != requests
            or self.reachable_row_counts != rows
            or self.exact_span_counts != spans
            or self.reachable_row_count != sum(rows)
            or self.exact_span_count != sum(spans)
        ):
            _fail("reachable span planning inventory retained inputs differ")
        raw = self._unsigned_bytes(deadline)
        if self.inventory_sha256 != hashlib.sha256(raw).hexdigest():
            _fail("reachable span planning inventory digest is stale")
        _check(deadline)
        return raw

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("reachable span planning inventories cannot be serialized")


def _index_inputs(
    index: HeldClosureBoundaryIndex,
    deadline_monotonic: float | None = None,
) -> tuple[
    tuple[PackedObjectBoundaryIndex, ...],
    str,
    str,
    str,
    frozenset[str],
]:
    indexes = index.object_indexes
    mint_state = index._mint_state
    canonical = index.canonical_bytes(deadline_monotonic)
    if index.object_indexes is not indexes or index._mint_state is not mint_state:
        _fail("held closure index tuple changed during validation")
    index_digest = hashlib.sha256(canonical).hexdigest()
    startup_sha256 = mint_state[0]
    closure_sha256 = mint_state[1]
    if type(startup_sha256) is not str or type(closure_sha256) is not str:
        _fail("held closure index lineage snapshot is malformed")
    forbidden = frozenset({
        index_digest,
        index.index_sha256,
        closure_sha256,
        startup_sha256,
        *(item.elf_sha256 for item in indexes),
        *(item.packed_rows_sha256 for item in indexes),
        *(item.spool_sha256 for item in indexes),
    })
    if index.object_indexes is not indexes or index._mint_state is not mint_state:
        _fail("held closure index tuple changed during digest capture")
    return indexes, index_digest, closure_sha256, startup_sha256, forbidden


def inventory_reachable_exact_spans(
    index: HeldClosureBoundaryIndex,
    roots: ConfinedRootAuthority,
    indirect_site_rules: tuple[IndirectSiteRule, ...],
    *,
    deadline_monotonic: float | None = None,
) -> ReachableSpanPlanningInventory:
    """Inventory closure under provisional rules; grants no rule authority."""
    deadline = _deadline(deadline_monotonic)
    if type(index) is not HeldClosureBoundaryIndex:
        raise TypeError("index must be one exact HeldClosureBoundaryIndex")
    if type(roots) is not ConfinedRootAuthority:
        raise TypeError("roots must be one exact ConfinedRootAuthority")
    (
        indexes,
        _index_digest,
        index_closure_sha256,
        index_startup_sha256,
        forbidden,
    ) = _index_inputs(index, deadline)
    root_state = _snapshot_root_state(roots)
    frozen_root_entries = tuple(
        ObjectRelativeLocation(object_index, virtual_address)
        for object_index, virtual_address in root_state[4]
    )
    if (
        root_state[:2] != (index_closure_sha256, index_startup_sha256)
    ):
        _fail("confined roots differ from the retained G6C closure")
    frozen_rules, original_rule_states = _snapshot_rules(
        indirect_site_rules, forbidden, deadline
    )
    requests, rows, spans = _derive_components(
        indexes,
        frozen_root_entries,
        frozen_rules,
        forbidden_authority_sha256s=forbidden,
        deadline_monotonic=deadline,
    )
    if any(
        _rule_state(original) != expected
        for original, expected in zip(
            indirect_site_rules, original_rule_states, strict=True
        )
    ):
        _fail("provisional rule source changed during inventory mint")
    (
        indexes_after,
        index_digest_after,
        closure_after,
        startup_after,
        _forbidden_after,
    ) = _index_inputs(index, deadline)
    if (
        indexes_after is not indexes
        or index_digest_after != _index_digest
        or closure_after != index_closure_sha256
        or startup_after != index_startup_sha256
    ):
        _fail("held closure index tuple changed during inventory mint")
    if _snapshot_root_state(roots) != root_state:
        _fail("confined root source changed during reachability")
    result = ReachableSpanPlanningInventory(
        _TOKEN,
        index=index,
        roots=roots,
        rules=frozen_rules,
        requests=requests,
        row_counts=rows,
        span_counts=spans,
        boundary_index_sha256=_index_digest,
        root_authority_sha256=root_state[3],
        deadline_monotonic=deadline,
    )
    result.canonical_bytes(deadline)
    return result
