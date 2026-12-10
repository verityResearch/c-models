"""G6I10J fixed point after exact resolver-causal rule promotion."""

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

from .forward_edge_independent_rule_reachability import (
    IndirectSiteDisposition,
    MAX_DIAGNOSTIC_DECODED_INSTRUCTIONS,
    _derive_components_with_capacity,
)
from .forward_edge_live_decoder import IndirectSiteRule, MAX_DECODED_INSTRUCTIONS
from .forward_edge_missing_rip_resolver_independent_rules import (
    MissingRipResolverIndependentRuleBinding,
)
from .forward_edge_ordinary_plt_rule_reachability import (
    OrdinaryPltRuleReachabilityInventory,
)


SCHEMA_VERSION = 1
BACKEND = "held-missing-rip-resolver-rule-reachability-x86_64-v1"
MAX_CANONICAL_BYTES = 8 * 1024 * 1024
_TOKEN = object()
_MINT_LOCK = threading.Lock()
_MINTS: dict[
    int,
    tuple[weakref.ReferenceType[object], object, tuple[object, ...], bytes],
] = {}


class MissingRipResolverRuleReachabilityError(RuntimeError):
    """Resolver rule union or fixed-point evidence failed closed."""


def _fail(message: str) -> NoReturn:
    raise MissingRipResolverRuleReachabilityError(message)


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
        _fail("resolver rule reachability deadline expired")
    return result


def _check(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        _fail("resolver rule reachability deadline expired")


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _canonical(value: object, deadline: float | None = None) -> bytes:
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
                _fail("resolver rule reachability exceeds byte capacity")
            result.extend(raw)
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise MissingRipResolverRuleReachabilityError(
            "resolver rule reachability is not canonical JSON"
        ) from exc
    _check(deadline)
    return bytes(result)


def _canonical_state(
    inventory_sha256: str,
    unsigned: bytes,
    deadline: float | None = None,
) -> bytes:
    digest = _canonical(inventory_sha256, deadline)
    prefix = b'{"inventory_sha256":' + digest + b',"payload":'
    if len(unsigned) > MAX_CANONICAL_BYTES - len(prefix) - 1:
        _fail("resolver rule reachability exceeds byte capacity")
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
        owner,
        lambda observed, retained_key=key: _release(retained_key, observed),
    )
    with _MINT_LOCK:
        if key in _MINTS:
            _fail("resolver rule reachability mint identity collided")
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
        and all(
            left is right
            for left, right in zip(current[2], sources, strict=True)
        )
        and hmac.compare_digest(current[3], state)
    )


def _rule_state(rule: IndirectSiteRule) -> tuple[object, ...]:
    try:
        rule.__post_init__()
    except ValueError as exc:
        raise MissingRipResolverRuleReachabilityError(
            "resolver reachability rule is stale"
        ) from exc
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
    previous: OrdinaryPltRuleReachabilityInventory,
    binding: MissingRipResolverIndependentRuleBinding,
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
    if type(previous) is not OrdinaryPltRuleReachabilityInventory:
        raise TypeError("previous must be one exact G6I9C inventory")
    if type(binding) is not MissingRipResolverIndependentRuleBinding:
        raise TypeError("binding must be one exact G6I10J rule binding")
    previous_bytes = previous.canonical_bytes(deadline)
    binding_bytes = binding.canonical_bytes()
    independent = previous._previous._previous._previous
    source = independent._source
    terminal = binding._source._boundary._plan._source._source
    missing_sites = {
        row.site
        for row in previous.dispositions
        if row.status == "missing_family"
    }
    binding_sites = {rule.site for rule in binding.indirect_site_rules}
    if (
        terminal._ordinary is not previous._binding._source
        or binding.resolver_causality_bound is not True
        or binding.independent_rules_emitted is not True
        or binding.target_inference_performed is not False
        or binding.independent_indirect_rules_complete is not False
        or previous.post_root_slot_immutability_bound is not True
        or previous.independent_indirect_rules_complete is not False
        or previous.non_authoritative is not True
        or len(binding_sites) != binding.rule_count
        or not binding_sites <= missing_sites
    ):
        _fail("resolver reachability source boundary differs")
    combined = tuple(sorted((
        *previous._rules,
        *binding.indirect_site_rules,
    )))
    if (
        len(combined)
        != len(previous._rules) + len(binding.indirect_site_rules)
        or len({rule.site for rule in combined}) != len(combined)
        or any(type(rule) is not IndirectSiteRule for rule in combined)
    ):
        _fail("resolver reachability rule union collides")
    for rule in combined:
        _check(deadline)
        rule.__post_init__()
        if (
            rule.authority_source_sha256 in source.combined_forbidden
            or rule.authority_pin_sha256 in source.combined_forbidden
        ):
            _fail("resolver rule collides with forbidden evidence")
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
    used = set(used_rule_sha256s)
    if (
        requests
        or span_counts
        or all(row.status == "bound" for row in dispositions)
        or sum(row_counts) <= previous.reachable_row_count
        or not set(binding.rule_sha256s) <= used
    ):
        _fail("resolver reachability lost its expected open frontier")
    if (
        previous.canonical_bytes(deadline) != previous_bytes
        or binding.canonical_bytes() != binding_bytes
        or tuple(_rule_state(rule) for rule in combined) != rule_states
    ):
        _fail("resolver reachability source changed during walk")
    return (
        combined,
        dispositions,
        row_counts,
        used_rule_sha256s,
        unused_rule_sha256s,
        previous_bytes,
        binding_bytes,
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
class MissingRipResolverRuleReachabilityInventory:
    """Additive G6I9C+34-rule fixed point with no global authority."""

    previous_inventory_sha256: str
    resolver_rule_binding_sha256: str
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
    resolver_rule_count: int
    post_root_slot_immutability_bound: bool
    resolver_causality_bound: bool
    every_resolver_rule_retained: bool
    target_inference_performed: bool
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
    schema_version: int
    backend: str
    inventory_sha256: str
    _previous: OrdinaryPltRuleReachabilityInventory = field(
        repr=False,
        compare=False,
    )
    _binding: MissingRipResolverIndependentRuleBinding = field(
        repr=False,
        compare=False,
    )
    _rules: tuple[IndirectSiteRule, ...] = field(repr=False, compare=False)
    _previous_bytes: bytes = field(repr=False, compare=False)
    _binding_bytes: bytes = field(repr=False, compare=False)
    _rule_states: tuple[tuple[object, ...], ...] = field(
        repr=False,
        compare=False,
    )
    _state: bytes = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        previous: OrdinaryPltRuleReachabilityInventory,
        binding: MissingRipResolverIndependentRuleBinding,
        components: tuple[object, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError(
                "MissingRipResolverRuleReachabilityInventory is factory-minted"
            )
        rules, dispositions, rows, used, unused, previous_bytes, binding_bytes = (
            components
        )
        reachable_count = sum(rows)
        bound_count = sum(row.status == "bound" for row in dispositions)
        rule_states = tuple(_rule_state(rule) for rule in rules)
        values: dict[str, object] = {
            "previous_inventory_sha256": previous.inventory_sha256,
            "resolver_rule_binding_sha256": binding.binding_sha256,
            "rule_sha256s": tuple(rule.digest() for rule in rules),
            "used_rule_sha256s": used,
            "unused_rule_sha256s": unused,
            "dispositions": dispositions,
            "reachable_row_counts": rows,
            "reachable_row_count": reachable_count,
            "production_row_capacity": MAX_DECODED_INSTRUCTIONS,
            "production_capacity_excess": (
                reachable_count - MAX_DECODED_INSTRUCTIONS
            ),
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
            "resolver_rule_count": binding.rule_count,
            "post_root_slot_immutability_bound": True,
            "resolver_causality_bound": True,
            "every_resolver_rule_retained": True,
            "target_inference_performed": False,
            **{name: False for name in _FALSE_FLAGS},
            "non_authoritative": True,
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "inventory_sha256": "",
            "_previous": previous,
            "_binding": binding,
            "_rules": rules,
            "_previous_bytes": previous_bytes,
            "_binding_bytes": binding_bytes,
            "_rule_states": rule_states,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        unsigned = self._unsigned_bytes()
        object.__setattr__(self, "inventory_sha256", _sha(unsigned))
        state = _canonical_state(self.inventory_sha256, unsigned)
        object.__setattr__(self, "_state", state)
        object.__setattr__(self, "_witness", _retain(
            self,
            self._sources(),
            state,
        ))

    def _payload(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "bound_indirect_site_count": self.bound_indirect_site_count,
            "diagnostic_row_capacity": self.diagnostic_row_capacity,
            "diagnostic_row_capacity_headroom": (
                self.diagnostic_row_capacity_headroom
            ),
            "dispositions": [row.canonical_payload() for row in self.dispositions],
            "flags": {
                "every_resolver_rule_retained": self.every_resolver_rule_retained,
                "non_authoritative": self.non_authoritative,
                "post_root_slot_immutability_bound": (
                    self.post_root_slot_immutability_bound
                ),
                "resolver_causality_bound": self.resolver_causality_bound,
                "target_inference_performed": self.target_inference_performed,
                **{name: getattr(self, name) for name in _FALSE_FLAGS},
            },
            "missing_independent_rule_count": self.missing_independent_rule_count,
            "newly_bound_indirect_site_count": (
                self.newly_bound_indirect_site_count
            ),
            "newly_reached_row_count": self.newly_reached_row_count,
            "previous_inventory_sha256": self.previous_inventory_sha256,
            "production_capacity_excess": self.production_capacity_excess,
            "production_row_capacity": self.production_row_capacity,
            "reachable_indirect_site_count": self.reachable_indirect_site_count,
            "reachable_row_count": self.reachable_row_count,
            "reachable_row_counts": list(self.reachable_row_counts),
            "resolver_rule_binding_sha256": self.resolver_rule_binding_sha256,
            "resolver_rule_count": self.resolver_rule_count,
            "rule_sha256s": list(self.rule_sha256s),
            "schema_version": self.schema_version,
            "unused_rule_sha256s": list(self.unused_rule_sha256s),
            "used_rule_sha256s": list(self.used_rule_sha256s),
        }

    def _unsigned_bytes(self, deadline: float | None = None) -> bytes:
        return _canonical(self._payload(), deadline)

    def _state_bytes(self, deadline: float | None = None) -> bytes:
        return _canonical_state(
            self.inventory_sha256,
            self._unsigned_bytes(deadline),
            deadline,
        )

    def _sources(self) -> tuple[object, ...]:
        return (
            self._previous,
            self._binding,
            self._rules,
            self.dispositions,
            self.reachable_row_counts,
            self.rule_sha256s,
            self.used_rule_sha256s,
            self.unused_rule_sha256s,
            self._previous_bytes,
            self._binding_bytes,
            self._rule_states,
            self.inventory_sha256,
            self._state,
        )

    def canonical_bytes(self, deadline_monotonic: float | None = None) -> bytes:
        deadline = _deadline(deadline_monotonic)
        previous_bytes = self._previous.canonical_bytes(deadline)
        binding_bytes = self._binding.canonical_bytes()
        combined = tuple(sorted((
            *self._previous._rules,
            *self._binding.indirect_site_rules,
        )))
        rule_states = tuple(_rule_state(rule) for rule in combined)
        unsigned = self._unsigned_bytes(deadline)
        state = _canonical_state(self.inventory_sha256, unsigned, deadline)
        if (
            type(self) is not MissingRipResolverRuleReachabilityInventory
            or not _current(self, self._witness, self._sources(), state)
            or not hmac.compare_digest(state, self._state)
            or previous_bytes != self._previous_bytes
            or binding_bytes != self._binding_bytes
            or combined != self._rules
            or rule_states != self._rule_states
            or self.previous_inventory_sha256 != self._previous.inventory_sha256
            or self.resolver_rule_binding_sha256 != self._binding.binding_sha256
            or self.rule_sha256s != tuple(rule.digest() for rule in self._rules)
            or self.reachable_row_count != sum(self.reachable_row_counts)
            or self.production_row_capacity != MAX_DECODED_INSTRUCTIONS
            or self.production_capacity_excess
            != self.reachable_row_count - self.production_row_capacity
            or self.diagnostic_row_capacity
            != MAX_DIAGNOSTIC_DECODED_INSTRUCTIONS
            or self.diagnostic_row_capacity_headroom
            != self.diagnostic_row_capacity - self.reachable_row_count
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
            or self.resolver_rule_count != self._binding.rule_count
            or self.post_root_slot_immutability_bound is not True
            or self.resolver_causality_bound is not True
            or self.every_resolver_rule_retained is not True
            or self.target_inference_performed is not False
            or any(getattr(self, name) is not False for name in _FALSE_FLAGS)
            or self.non_authoritative is not True
            or self.schema_version != SCHEMA_VERSION
            or self.backend != BACKEND
            or self.inventory_sha256 != _sha(unsigned)
        ):
            _fail("resolver rule reachability inventory is stale or forged")
        return unsigned

    def digest(self, deadline_monotonic: float | None = None) -> str:
        return _sha(self.canonical_bytes(deadline_monotonic))

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError(
            "MissingRipResolverRuleReachabilityInventory cannot be serialized"
        )


def extend_missing_rip_resolver_rule_reachability(
    previous: OrdinaryPltRuleReachabilityInventory,
    binding: MissingRipResolverIndependentRuleBinding,
    *,
    deadline_monotonic: float | None = None,
) -> MissingRipResolverRuleReachabilityInventory:
    """Rerun the G6I9C fixed point after exact resolver-rule promotion."""

    if type(previous) is not OrdinaryPltRuleReachabilityInventory:
        raise TypeError("previous must be one exact G6I9C inventory")
    if type(binding) is not MissingRipResolverIndependentRuleBinding:
        raise TypeError("binding must be one exact G6I10J rule binding")
    deadline = _deadline(deadline_monotonic)
    components = _components(previous, binding, deadline)
    result = MissingRipResolverRuleReachabilityInventory(
        _TOKEN,
        previous,
        binding,
        components,
    )
    result.canonical_bytes(deadline)
    return result


__all__ = [
    "BACKEND",
    "MissingRipResolverRuleReachabilityError",
    "MissingRipResolverRuleReachabilityInventory",
    "SCHEMA_VERSION",
    "extend_missing_rip_resolver_rule_reachability",
]
