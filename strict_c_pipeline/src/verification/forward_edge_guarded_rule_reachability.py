"""G6I5 reachability extension for held guarded jump-table rules.

Historical G6I v1 inventory bytes remain unchanged. This layer consumes one
exact G6I inventory and the independently derived guarded-table binding,
reruns the bounded fixed-point walk over the retained packed snapshots, and
records the new frontier. It exposes no spans while any rule gap remains and
grants no graph, history, confinement, verifier, rollout, or test-evolution
authority.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
import math
import re
import threading
import time
from typing import NoReturn
import weakref

from .forward_edge_guarded_jump_tables import GuardedJumpTableBinding
from .forward_edge_independent_rule_reachability import (
    IndependentRuleReachabilityInventory,
    IndirectSiteDisposition,
    _component_state,
    _derive_components,
)
from .forward_edge_live_decoder import IndirectSiteRule


SCHEMA_VERSION = 1
BACKEND = "held-guarded-rule-reachability-x86_64-v1"
MAX_CANONICAL_BYTES = 4 * 1024 * 1024
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_TOKEN = object()
_MINT_LOCK = threading.Lock()
_MINTS: dict[
    int,
    tuple[weakref.ReferenceType[object], object, tuple[object, ...], bytes],
] = {}


class GuardedRuleReachabilityError(RuntimeError):
    """The G6I source, guarded rules, or extended walk failed closed."""


def _fail(message: str) -> NoReturn:
    raise GuardedRuleReachabilityError(message)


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
        _fail("guarded reachability deadline expired")
    return result


def _check(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        _fail("guarded reachability deadline expired")


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _canonical_bytes(value: object, deadline: float | None = None) -> bytes:
    encoder = json.JSONEncoder(
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    result = bytearray()
    try:
        for ordinal, chunk in enumerate(encoder.iterencode(value)):
            if ordinal % 256 == 0:
                _check(deadline)
            raw = chunk.encode("ascii")
            if len(raw) > MAX_CANONICAL_BYTES - len(result):
                _fail("guarded reachability evidence exceeds byte capacity")
            result.extend(raw)
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise GuardedRuleReachabilityError(
            "guarded reachability evidence is not canonical JSON"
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
        _fail("guarded reachability evidence exceeds byte capacity")
    result = prefix + unsigned + b"}"
    _check(deadline)
    return result


def _release(key: int, reference: weakref.ReferenceType[object]) -> None:
    with _MINT_LOCK:
        current = _MINTS.get(key)
        if current is not None and current[0] is reference:
            _MINTS.pop(key, None)


def _retain(
    owner: object,
    sources: tuple[object, ...],
    state: bytes,
) -> object:
    witness = object()
    key = id(owner)
    reference = weakref.ref(
        owner,
        lambda observed, retained_key=key: _release(retained_key, observed),
    )
    with _MINT_LOCK:
        if key in _MINTS:
            _fail("guarded reachability mint identity collided")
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
    previous: IndependentRuleReachabilityInventory,
    guarded: GuardedJumpTableBinding,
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
    if type(previous) is not IndependentRuleReachabilityInventory:
        raise TypeError("previous must be one exact G6I inventory")
    if type(guarded) is not GuardedJumpTableBinding:
        raise TypeError("guarded must be one exact GuardedJumpTableBinding")
    _check(deadline)
    previous_bytes = previous.canonical_bytes(deadline)
    guarded_bytes = guarded.canonical_bytes(deadline)
    source = previous._source
    if (
        guarded._manifest is not previous._index._startup
        or guarded._libgcc is not previous._binding
        or previous.missing_independent_rule_count <= 0
        or previous.boundary_reachability_complete is not False
        or previous.independent_indirect_rules_complete is not False
        or previous.non_authoritative is not True
    ):
        _fail("guarded reachability source identities or boundary differ")
    combined = tuple(sorted((
        *source.rules,
        *guarded.indirect_site_rules,
    )))
    if (
        len(combined) != len(source.rules) + len(guarded.indirect_site_rules)
        or len({rule.site for rule in combined}) != len(combined)
        or any(type(rule) is not IndirectSiteRule for rule in combined)
    ):
        _fail("guarded reachability rule union collides or is malformed")
    for rule in combined:
        _check(deadline)
        rule.__post_init__()
        if (
            rule.authority_source_sha256 in source.combined_forbidden
            or rule.authority_pin_sha256 in source.combined_forbidden
        ):
            _fail("guarded reachability rule collides with forbidden evidence")
    rule_states = tuple(_rule_state(rule) for rule in combined)
    (
        dispositions,
        requests,
        row_counts,
        span_counts,
        used_rule_sha256s,
        unused_rule_sha256s,
    ) = _derive_components(
        source.snapshots,
        source.roots,
        combined,
        forbidden_authority_sha256s=source.combined_forbidden,
        deadline_monotonic=deadline,
    )
    if requests or span_counts or all(row.status == "bound" for row in dispositions):
        _fail("guarded reachability unexpectedly closed the complete frontier")
    if (
        previous.canonical_bytes(deadline) != previous_bytes
        or guarded.canonical_bytes(deadline) != guarded_bytes
        or guarded._manifest is not previous._index._startup
        or guarded._libgcc is not previous._binding
        or tuple(_rule_state(rule) for rule in combined) != rule_states
    ):
        _fail("guarded reachability source changed during walk")
    return (
        combined,
        dispositions,
        row_counts,
        used_rule_sha256s,
        unused_rule_sha256s,
        previous_bytes,
        guarded_bytes,
    )


def _validate_retained_sources(
    inventory: GuardedRuleReachabilityInventory,
    deadline: float | None,
) -> tuple[bytes, bytes]:
    """Revalidate exact retained inputs without repeating the fixed-point walk."""

    if type(inventory) is not GuardedRuleReachabilityInventory:
        _fail("guarded reachability retained inventory type differs")
    previous = inventory._previous
    guarded = inventory._guarded
    previous_bytes = previous.canonical_bytes(deadline)
    guarded_bytes = guarded.canonical_bytes(deadline)
    source = previous._source
    combined = tuple(sorted((
        *source.rules,
        *guarded.indirect_site_rules,
    )))
    if (
        guarded._manifest is not previous._index._startup
        or guarded._libgcc is not previous._binding
        or combined != inventory._rules
        or len(combined) != len(source.rules) + len(guarded.indirect_site_rules)
        or len({rule.site for rule in combined}) != len(combined)
        or tuple(_rule_state(rule) for rule in combined)
        != tuple(_rule_state(rule) for rule in inventory._rules)
        or previous_bytes != inventory._previous_bytes
        or guarded_bytes != inventory._guarded_bytes
    ):
        _fail("guarded reachability retained source identity differs")
    for ordinal, rule in enumerate(combined):
        if ordinal % 32 == 0:
            _check(deadline)
        if (
            rule.authority_source_sha256 in source.combined_forbidden
            or rule.authority_pin_sha256 in source.combined_forbidden
        ):
            _fail("guarded reachability retained rule became forbidden")
    _component_state(
        inventory.dispositions,
        (),
        inventory.reachable_row_counts,
        (),
        inventory.used_rule_sha256s,
        inventory.unused_rule_sha256s,
        deadline,
    )
    _check(deadline)
    return previous_bytes, guarded_bytes


_FALSE_FLAGS = (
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
class GuardedRuleReachabilityInventory:
    previous_inventory_sha256: str
    guarded_binding_sha256: str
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
    newly_bound_indirect_site_count: int
    newly_reached_row_count: int
    schema_version: int
    backend: str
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
    _previous: IndependentRuleReachabilityInventory = field(repr=False, compare=False)
    _guarded: GuardedJumpTableBinding = field(repr=False, compare=False)
    _rules: tuple[IndirectSiteRule, ...] = field(repr=False, compare=False)
    _previous_bytes: bytes = field(repr=False, compare=False)
    _guarded_bytes: bytes = field(repr=False, compare=False)
    _state: bytes = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        previous: IndependentRuleReachabilityInventory,
        guarded: GuardedJumpTableBinding,
        components: tuple[object, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("GuardedRuleReachabilityInventory is builder-minted")
        rules, dispositions, rows, used, unused, previous_bytes, guarded_bytes = components
        reachable_count = sum(rows)
        bound_count = sum(row.status == "bound" for row in dispositions)
        values: dict[str, object] = {
            "previous_inventory_sha256": previous.inventory_sha256,
            "guarded_binding_sha256": guarded.digest(),
            "rule_sha256s": tuple(rule.digest() for rule in rules),
            "used_rule_sha256s": used,
            "unused_rule_sha256s": unused,
            "dispositions": dispositions,
            "reachable_row_counts": rows,
            "reachable_row_count": reachable_count,
            "reachable_row_capacity": previous.reachable_row_capacity,
            "reachable_row_capacity_headroom": (
                previous.reachable_row_capacity - reachable_count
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
            "_guarded": guarded,
            "_rules": rules,
            "_previous_bytes": previous_bytes,
            "_guarded_bytes": guarded_bytes,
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
            self._guarded,
            self._rules,
            self.dispositions,
            self.reachable_row_counts,
            self.rule_sha256s,
            self.used_rule_sha256s,
            self.unused_rule_sha256s,
            self._previous_bytes,
            self._guarded_bytes,
            self.inventory_sha256,
            self._state,
        )

    def _payload(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "bound_indirect_site_count": self.bound_indirect_site_count,
            "dispositions": [row.canonical_payload() for row in self.dispositions],
            "flags": {
                name: getattr(self, name)
                for name in (*_FALSE_FLAGS, "non_authoritative")
            },
            "guarded_binding_sha256": self.guarded_binding_sha256,
            "missing_independent_rule_count": self.missing_independent_rule_count,
            "newly_bound_indirect_site_count": self.newly_bound_indirect_site_count,
            "newly_reached_row_count": self.newly_reached_row_count,
            "previous_inventory_sha256": self.previous_inventory_sha256,
            "reachable_indirect_site_count": self.reachable_indirect_site_count,
            "reachable_row_capacity": self.reachable_row_capacity,
            "reachable_row_capacity_headroom": self.reachable_row_capacity_headroom,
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
        previous_bytes, guarded_bytes = _validate_retained_sources(self, deadline)
        unsigned = self._unsigned_bytes(deadline)
        state = _canonical_state(self.inventory_sha256, unsigned, deadline)
        if (
            type(self) is not GuardedRuleReachabilityInventory
            or not _current(self, self._witness, self._sources(), state)
            or not hmac.compare_digest(state, self._state)
            or previous_bytes != self._previous_bytes
            or guarded_bytes != self._guarded_bytes
            or self.previous_inventory_sha256 != self._previous.inventory_sha256
            or self.guarded_binding_sha256 != self._guarded.digest(deadline)
            or self.rule_sha256s != tuple(rule.digest() for rule in self._rules)
            or self.reachable_row_count != sum(self.reachable_row_counts)
            or self.reachable_row_capacity != self._previous.reachable_row_capacity
            or self.reachable_row_capacity_headroom
            != self.reachable_row_capacity - self.reachable_row_count
            or self.reachable_indirect_site_count != len(self.dispositions)
            or self.bound_indirect_site_count
            != sum(row.status == "bound" for row in self.dispositions)
            or self.missing_independent_rule_count
            != self.reachable_indirect_site_count - self.bound_indirect_site_count
            or self.newly_bound_indirect_site_count
            != self.bound_indirect_site_count
            - self._previous.bound_indirect_site_count
            or self.newly_reached_row_count
            != self.reachable_row_count - self._previous.reachable_row_count
            or self.inventory_sha256 != _sha(unsigned)
            or self.schema_version != SCHEMA_VERSION
            or self.backend != BACKEND
            or any(getattr(self, name) is not False for name in _FALSE_FLAGS)
            or self.non_authoritative is not True
        ):
            _fail("guarded reachability inventory is stale or forged")
        return unsigned

    def digest(self, deadline_monotonic: float | None = None) -> str:
        return _sha(self.canonical_bytes(deadline_monotonic))

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("GuardedRuleReachabilityInventory cannot be serialized")


def extend_guarded_rule_reachability(
    previous: IndependentRuleReachabilityInventory,
    guarded: GuardedJumpTableBinding,
    *,
    deadline_monotonic: float | None = None,
) -> GuardedRuleReachabilityInventory:
    """Rerun the exact G6I walk with the retained guarded-table rule family."""

    deadline = _deadline(deadline_monotonic)
    components = _components(previous, guarded, deadline)
    result = GuardedRuleReachabilityInventory(
        _TOKEN, previous, guarded, components
    )
    result.canonical_bytes(deadline)
    return result


__all__ = [
    "BACKEND",
    "GuardedRuleReachabilityError",
    "GuardedRuleReachabilityInventory",
    "SCHEMA_VERSION",
    "extend_guarded_rule_reachability",
]
