"""G6I6 capacity-audit reachability for locally guarded table rules.

The historical G6I and G6I5 inventories retain their exact 100,000-row cap
and bytes.  This non-authoritative extension reruns the same fixed point under
one fixed 250,000-row diagnostic ceiling so the real capacity contradiction is
measured rather than hidden by selecting a convenient subset of valid rules.
It exposes no decoder spans and grants no graph or verifier authority.
"""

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

from .forward_edge_guarded_rule_reachability import (
    GuardedRuleReachabilityInventory,
)
from .forward_edge_independent_rule_reachability import (
    IndirectSiteDisposition,
    MAX_DIAGNOSTIC_DECODED_INSTRUCTIONS,
    _derive_components_with_capacity,
)
from .forward_edge_live_decoder import IndirectSiteRule, MAX_DECODED_INSTRUCTIONS
from .forward_edge_local_guarded_jump_tables import (
    LocalGuardedJumpTableBinding,
)


SCHEMA_VERSION = 1
BACKEND = "held-local-guarded-capacity-audit-x86_64-v1"
MAX_CANONICAL_BYTES = 8 * 1024 * 1024
_TOKEN = object()
_MINT_LOCK = threading.Lock()
_MINTS: dict[
    int,
    tuple[weakref.ReferenceType[object], object, tuple[object, ...], bytes],
] = {}


class LocalGuardedReachabilityError(RuntimeError):
    """Local guarded-table capacity evidence failed closed."""


def _fail(message: str) -> NoReturn:
    raise LocalGuardedReachabilityError(message)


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
        _fail("local guarded reachability deadline expired")
    return result


def _check(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        _fail("local guarded reachability deadline expired")


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _canonical_bytes(value: object, deadline: float | None = None) -> bytes:
    encoder = json.JSONEncoder(
        sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )
    result = bytearray()
    try:
        for ordinal, chunk in enumerate(encoder.iterencode(value)):
            if ordinal % 256 == 0:
                _check(deadline)
            raw = chunk.encode("ascii")
            if len(raw) > MAX_CANONICAL_BYTES - len(result):
                _fail("local guarded reachability exceeds byte capacity")
            result.extend(raw)
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise LocalGuardedReachabilityError(
            "local guarded reachability is not canonical JSON"
        ) from exc
    _check(deadline)
    return bytes(result)


def _canonical_state(
    inventory_sha256: str,
    unsigned: bytes,
    deadline: float | None = None,
) -> bytes:
    digest = _canonical_bytes(inventory_sha256, deadline)
    prefix = b'{"inventory_sha256":' + digest + b',"payload":'
    if len(unsigned) > MAX_CANONICAL_BYTES - len(prefix) - 1:
        _fail("local guarded reachability exceeds byte capacity")
    result = prefix + unsigned + b"}"
    _check(deadline)
    return result


def _release(key: int, reference: weakref.ReferenceType[object]) -> None:
    with _MINT_LOCK:
        current = _MINTS.get(key)
        if current is not None and current[0] is reference:
            _MINTS.pop(key, None)


def _retain(owner: object, sources: tuple[object, ...], state: bytes) -> object:
    witness = object()
    key = id(owner)
    reference = weakref.ref(
        owner, lambda observed, retained_key=key: _release(retained_key, observed)
    )
    with _MINT_LOCK:
        if key in _MINTS:
            _fail("local guarded reachability mint identity collided")
        _MINTS[key] = (reference, witness, sources, state)
    return witness


def _current(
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
        and all(left is right for left, right in zip(current[2], sources, strict=True))
        and hmac.compare_digest(current[3], state)
    )


def _rule_state(rule: IndirectSiteRule) -> tuple[object, ...]:
    rule.__post_init__()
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


def _components(
    previous: GuardedRuleReachabilityInventory,
    local: LocalGuardedJumpTableBinding,
    deadline: float | None,
) -> tuple[
    tuple[IndirectSiteRule, ...],
    tuple[IndirectSiteDisposition, ...],
    tuple[int, ...],
    tuple[str, ...],
    tuple[str, ...],
    bytes,
    bytes,
]:
    if type(previous) is not GuardedRuleReachabilityInventory:
        raise TypeError("previous must be one exact G6I5 inventory")
    if type(local) is not LocalGuardedJumpTableBinding:
        raise TypeError("local must be one exact LocalGuardedJumpTableBinding")
    _check(deadline)
    previous_bytes = previous.canonical_bytes(deadline)
    local_bytes = local.canonical_bytes(deadline)
    original = previous._previous
    source = original._source
    if (
        local._guarded is not previous._guarded
        or local._manifest is not previous._guarded._manifest
        or previous.reachable_row_capacity != MAX_DECODED_INSTRUCTIONS
        or previous.missing_independent_rule_count <= 0
        or previous.boundary_reachability_complete is not False
        or previous.non_authoritative is not True
    ):
        _fail("local guarded reachability source identities or boundary differ")
    combined = tuple(sorted((
        *previous._rules,
        *local.indirect_site_rules,
    )))
    if (
        len(combined) != len(previous._rules) + len(local.indirect_site_rules)
        or len({rule.site for rule in combined}) != len(combined)
        or any(type(rule) is not IndirectSiteRule for rule in combined)
    ):
        _fail("local guarded reachability rule union collides or is malformed")
    for rule in combined:
        _check(deadline)
        rule.__post_init__()
        if (
            rule.authority_source_sha256 in source.combined_forbidden
            or rule.authority_pin_sha256 in source.combined_forbidden
        ):
            _fail("local guarded rule collides with forbidden evidence")
    rule_states = tuple(_rule_state(rule) for rule in combined)
    (
        dispositions,
        requests,
        row_counts,
        span_counts,
        used_rule_sha256s,
        unused_rule_sha256s,
    ) = _derive_components_with_capacity(
        source.snapshots,
        source.roots,
        combined,
        forbidden_authority_sha256s=source.combined_forbidden,
        deadline_monotonic=deadline,
        max_decoded_instructions=MAX_DIAGNOSTIC_DECODED_INSTRUCTIONS,
    )
    if (
        requests
        or span_counts
        or all(row.status == "bound" for row in dispositions)
        or sum(row_counts) <= MAX_DECODED_INSTRUCTIONS
    ):
        _fail("local guarded capacity audit did not preserve the open over-cap frontier")
    if (
        previous.canonical_bytes(deadline) != previous_bytes
        or local.canonical_bytes(deadline) != local_bytes
        or local._guarded is not previous._guarded
        or tuple(_rule_state(rule) for rule in combined) != rule_states
    ):
        _fail("local guarded reachability source changed during walk")
    return (
        combined,
        dispositions,
        row_counts,
        used_rule_sha256s,
        unused_rule_sha256s,
        previous_bytes,
        local_bytes,
    )


_FALSE_FLAGS = (
    "production_capacity_satisfied",
    "boundary_reachability_complete",
    "independent_indirect_rules_complete",
    "exact_span_parity_bound",
    "complete_decoder_graph",
    "execution_history_bound",
    "gap_free_history",
    "runtime_history_bound",
    "confinement_complete",
    "verifier_authority",
    "rollout_authority",
    "test_evolution_authority",
)


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class LocalGuardedReachabilityInventory:
    previous_inventory_sha256: str
    local_binding_sha256: str
    rule_sha256s: tuple[str, ...]
    used_rule_sha256s: tuple[str, ...]
    unused_rule_sha256s: tuple[str, ...]
    dispositions: tuple[IndirectSiteDisposition, ...]
    reachable_row_counts: tuple[int, ...]
    reachable_row_count: int
    production_row_capacity: int
    production_capacity_excess: int
    diagnostic_row_capacity: int
    diagnostic_row_capacity_headroom: int
    reachable_indirect_site_count: int
    bound_indirect_site_count: int
    missing_independent_rule_count: int
    newly_bound_indirect_site_count: int
    newly_reached_row_count: int
    schema_version: int
    backend: str
    production_capacity_satisfied: bool
    boundary_reachability_complete: bool
    independent_indirect_rules_complete: bool
    exact_span_parity_bound: bool
    complete_decoder_graph: bool
    execution_history_bound: bool
    gap_free_history: bool
    runtime_history_bound: bool
    confinement_complete: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    inventory_sha256: str
    _previous: GuardedRuleReachabilityInventory = field(repr=False, compare=False)
    _local: LocalGuardedJumpTableBinding = field(repr=False, compare=False)
    _rules: tuple[IndirectSiteRule, ...] = field(repr=False, compare=False)
    _previous_bytes: bytes = field(repr=False, compare=False)
    _local_bytes: bytes = field(repr=False, compare=False)
    _state: bytes = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        previous: GuardedRuleReachabilityInventory,
        local: LocalGuardedJumpTableBinding,
        components: tuple[object, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("LocalGuardedReachabilityInventory is builder-minted")
        rules, dispositions, rows, used, unused, previous_bytes, local_bytes = components
        reachable_count = sum(rows)
        bound_count = sum(row.status == "bound" for row in dispositions)
        values: dict[str, object] = {
            "previous_inventory_sha256": previous.inventory_sha256,
            "local_binding_sha256": _sha(local_bytes),
            "rule_sha256s": tuple(rule.digest() for rule in rules),
            "used_rule_sha256s": used,
            "unused_rule_sha256s": unused,
            "dispositions": dispositions,
            "reachable_row_counts": rows,
            "reachable_row_count": reachable_count,
            "production_row_capacity": MAX_DECODED_INSTRUCTIONS,
            "production_capacity_excess": reachable_count - MAX_DECODED_INSTRUCTIONS,
            "diagnostic_row_capacity": MAX_DIAGNOSTIC_DECODED_INSTRUCTIONS,
            "diagnostic_row_capacity_headroom": (
                MAX_DIAGNOSTIC_DECODED_INSTRUCTIONS - reachable_count
            ),
            "reachable_indirect_site_count": len(dispositions),
            "bound_indirect_site_count": bound_count,
            "missing_independent_rule_count": len(dispositions) - bound_count,
            "newly_bound_indirect_site_count": (
                bound_count - previous.bound_indirect_site_count
            ),
            "newly_reached_row_count": (
                reachable_count - previous.reachable_row_count
            ),
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            **{name: False for name in _FALSE_FLAGS},
            "non_authoritative": True,
            "inventory_sha256": "",
            "_previous": previous,
            "_local": local,
            "_rules": rules,
            "_previous_bytes": previous_bytes,
            "_local_bytes": local_bytes,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        unsigned = self._unsigned_bytes()
        object.__setattr__(self, "inventory_sha256", _sha(unsigned))
        state = _canonical_state(self.inventory_sha256, unsigned)
        object.__setattr__(self, "_state", state)
        object.__setattr__(self, "_witness", _retain(self, self._sources(), state))

    def _sources(self) -> tuple[object, ...]:
        return (
            self._previous,
            self._local,
            self._rules,
            self.dispositions,
            self.reachable_row_counts,
            self.rule_sha256s,
            self.used_rule_sha256s,
            self.unused_rule_sha256s,
            self._previous_bytes,
            self._local_bytes,
            self.inventory_sha256,
            self._state,
        )

    def _payload(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "bound_indirect_site_count": self.bound_indirect_site_count,
            "diagnostic_row_capacity": self.diagnostic_row_capacity,
            "diagnostic_row_capacity_headroom": self.diagnostic_row_capacity_headroom,
            "dispositions": [row.canonical_payload() for row in self.dispositions],
            "flags": {
                name: getattr(self, name)
                for name in (*_FALSE_FLAGS, "non_authoritative")
            },
            "local_binding_sha256": self.local_binding_sha256,
            "missing_independent_rule_count": self.missing_independent_rule_count,
            "newly_bound_indirect_site_count": self.newly_bound_indirect_site_count,
            "newly_reached_row_count": self.newly_reached_row_count,
            "previous_inventory_sha256": self.previous_inventory_sha256,
            "production_capacity_excess": self.production_capacity_excess,
            "production_row_capacity": self.production_row_capacity,
            "reachable_indirect_site_count": self.reachable_indirect_site_count,
            "reachable_row_count": self.reachable_row_count,
            "reachable_row_counts": list(self.reachable_row_counts),
            "rule_sha256s": list(self.rule_sha256s),
            "schema_version": self.schema_version,
            "unused_rule_sha256s": list(self.unused_rule_sha256s),
            "used_rule_sha256s": list(self.used_rule_sha256s),
        }

    def _unsigned_bytes(self, deadline: float | None = None) -> bytes:
        return _canonical_bytes(self._payload(), deadline)

    def _state_bytes(self, deadline: float | None = None) -> bytes:
        return _canonical_state(
            self.inventory_sha256,
            self._unsigned_bytes(deadline),
            deadline,
        )

    def canonical_bytes(self, deadline_monotonic: float | None = None) -> bytes:
        deadline = _deadline(deadline_monotonic)
        previous_bytes = self._previous.canonical_bytes(deadline)
        local_bytes = self._local.canonical_bytes(deadline)
        combined_rules = tuple(sorted((
            *self._previous._rules,
            *self._local.indirect_site_rules,
        )))
        unsigned = self._unsigned_bytes(deadline)
        state = _canonical_state(self.inventory_sha256, unsigned, deadline)
        if (
            type(self) is not LocalGuardedReachabilityInventory
            or not _current(self, self._witness, self._sources(), state)
            or not hmac.compare_digest(state, self._state)
            or self._local._guarded is not self._previous._guarded
            or combined_rules != self._rules
            or tuple(_rule_state(rule) for rule in self._rules)
            != tuple(_rule_state(rule) for rule in combined_rules)
            or previous_bytes != self._previous_bytes
            or local_bytes != self._local_bytes
            or self.previous_inventory_sha256 != self._previous.inventory_sha256
            or self.local_binding_sha256 != _sha(local_bytes)
            or self.rule_sha256s != tuple(rule.digest() for rule in self._rules)
            or self.reachable_row_count != sum(self.reachable_row_counts)
            or self.production_row_capacity != MAX_DECODED_INSTRUCTIONS
            or self.production_capacity_excess
            != self.reachable_row_count - self.production_row_capacity
            or self.diagnostic_row_capacity != MAX_DIAGNOSTIC_DECODED_INSTRUCTIONS
            or self.diagnostic_row_capacity_headroom
            != self.diagnostic_row_capacity - self.reachable_row_count
            or self.reachable_indirect_site_count != len(self.dispositions)
            or self.bound_indirect_site_count
            != sum(row.status == "bound" for row in self.dispositions)
            or self.missing_independent_rule_count
            != self.reachable_indirect_site_count - self.bound_indirect_site_count
            or self.newly_bound_indirect_site_count
            != self.bound_indirect_site_count - self._previous.bound_indirect_site_count
            or self.newly_reached_row_count
            != self.reachable_row_count - self._previous.reachable_row_count
            or self.inventory_sha256 != _sha(unsigned)
            or self.schema_version != SCHEMA_VERSION
            or self.backend != BACKEND
            or any(getattr(self, name) is not False for name in _FALSE_FLAGS)
            or self.non_authoritative is not True
        ):
            _fail("local guarded reachability inventory is stale or forged")
        return unsigned

    def digest(self, deadline_monotonic: float | None = None) -> str:
        return _sha(self.canonical_bytes(deadline_monotonic))

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("LocalGuardedReachabilityInventory cannot be serialized")


def audit_local_guarded_reachability(
    previous: GuardedRuleReachabilityInventory,
    local: LocalGuardedJumpTableBinding,
    *,
    deadline_monotonic: float | None = None,
) -> LocalGuardedReachabilityInventory:
    """Measure the full local-table closure without altering production G6I."""

    deadline = _deadline(deadline_monotonic)
    components = _components(previous, local, deadline)
    return LocalGuardedReachabilityInventory(
        _TOKEN, previous, local, components
    )


__all__ = [
    "BACKEND",
    "LocalGuardedReachabilityError",
    "LocalGuardedReachabilityInventory",
    "SCHEMA_VERSION",
    "audit_local_guarded_reachability",
]
