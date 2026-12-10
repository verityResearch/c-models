"""G6I10Q fixed point after exact startup-singleton rule promotion."""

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
from .forward_edge_live_decoder import (
    IndirectSiteRule,
    MAX_DECODED_INSTRUCTIONS,
)
from .forward_edge_missing_rip_resolver_rule_reachability import (
    MissingRipResolverRuleReachabilityInventory,
)
from .forward_edge_missing_operand_census import MissingOperandCensus
from .forward_edge_resolver_rip_frontier_provenance import (
    ResolverRipFrontierProvenanceInventory,
)
from .forward_edge_startup_singleton_rule import (
    StartupSingletonFrontierSessionBridge,
    StartupSingletonRuleBinding,
)

SCHEMA_VERSION = 1
BACKEND = "held-startup-singleton-rule-reachability-x86_64-v1"
MAX_CANONICAL_BYTES = 8 * 1024 * 1024
EXPECTED_PREVIOUS_RULE_COUNT = 167
EXPECTED_COMBINED_RULE_COUNT = 168
EXPECTED_PREVIOUS_BOUND_SITE_COUNT = 85
EXPECTED_COMBINED_BOUND_SITE_COUNT = 86
_STARTUP_RULE_AUTHORITY_KINDS = frozenset({
    "independent_trusted",
    "root_startup_singleton",
})
_TOKEN = object()
_MINT_LOCK = threading.Lock()
_MINTS: dict[
    int, tuple[weakref.ReferenceType[object], object, tuple[object, ...], bytes]
] = {}


class StartupSingletonRuleReachabilityError(RuntimeError):
    """Startup rule union or fixed-point evidence failed closed."""


def _fail(message: str) -> NoReturn:
    raise StartupSingletonRuleReachabilityError(message)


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
        _fail("startup singleton reachability deadline expired")
    return result


def _check(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        _fail("startup singleton reachability deadline expired")


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _canonical(value: object, deadline: float | None = None) -> bytes:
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
                _fail("startup singleton reachability exceeds byte capacity")
            result.extend(raw)
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise StartupSingletonRuleReachabilityError(
            "startup singleton reachability is not canonical JSON"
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
        _fail("startup singleton reachability exceeds byte capacity")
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
            _fail("startup singleton reachability mint identity collided")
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
        raise StartupSingletonRuleReachabilityError(
            "startup singleton reachability rule is stale"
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
    previous: MissingRipResolverRuleReachabilityInventory,
    binding: StartupSingletonRuleBinding,
    deadline: float | None,
    *,
    validated_source_states: tuple[bytes, bytes] | None = None,
) -> tuple[
    tuple[IndirectSiteRule, ...],
    tuple[IndirectSiteDisposition, ...],
    tuple[int, ...],
    tuple[str, ...],
    tuple[str, ...],
    bytes,
    bytes,
]:
    if type(previous) is not MissingRipResolverRuleReachabilityInventory:
        raise TypeError("previous must be one exact G6I10J inventory")
    if type(binding) is not StartupSingletonRuleBinding:
        raise TypeError("binding must be one exact G6I10Q startup binding")
    if validated_source_states is None:
        previous_bytes = previous.canonical_bytes(deadline)
        binding_bytes = binding.canonical_bytes(deadline)
    else:
        if (
            type(validated_source_states) is not tuple
            or len(validated_source_states) != 2
            or any(type(state) is not bytes for state in validated_source_states)
        ):
            raise TypeError(
                "validated startup reachability states have wrong exact types"
            )
        previous_bytes, binding_bytes = validated_source_states
        if (
            not hmac.compare_digest(
                previous_bytes,
                previous._unsigned_bytes(deadline),
            )
            or not binding._fast_validate()
            or not hmac.compare_digest(
                binding_bytes,
                binding._state_bytes(),
            )
        ):
            _fail("validated startup reachability source bytes differ")
    independent = previous._previous._previous._previous._previous
    source = independent._source
    current_census = binding._frontier._frontier._current_census
    current_partition = current_census._source
    missing_sites = {
        row.site for row in previous.dispositions if row.status == "missing_family"
    }
    binding_sites = {rule.site for rule in binding.indirect_site_rules}
    if (
        getattr(current_partition, "_inventory", None) is not previous
        or binding.rule_count != 1
        or len(binding.indirect_site_rules) != 1
        or len(binding.rule_sha256s) != 1
        or binding.startup_slot_target_bound is not True
        or binding.startup_terminal_immutability_bound is not True
        or binding.natural_startup_transition_bound is not False
        or binding.one_startup_singleton_rule_emitted is not True
        or binding.independent_rules_emitted is not True
        or binding.target_inference_performed is not False
        or previous.resolver_causality_bound is not True
        or previous.every_resolver_rule_retained is not True
        or previous.post_root_slot_immutability_bound is not True
        or previous.independent_indirect_rules_complete is not False
        or previous.non_authoritative is not True
        or previous.resolver_rule_count != 34
        or len(previous._rules) != EXPECTED_PREVIOUS_RULE_COUNT
        or len(previous.rule_sha256s) != EXPECTED_PREVIOUS_RULE_COUNT
        or previous.bound_indirect_site_count
        != EXPECTED_PREVIOUS_BOUND_SITE_COUNT
        or len(binding_sites) != 1
        or not binding_sites <= missing_sites
    ):
        _fail("startup singleton reachability source boundary differs")
    combined = tuple(sorted((*previous._rules, *binding.indirect_site_rules)))
    if (
        len(combined) != EXPECTED_COMBINED_RULE_COUNT
        or len(combined) != len(previous._rules) + binding.rule_count
        or len({rule.site for rule in combined}) != len(combined)
        or any(type(rule) is not IndirectSiteRule for rule in combined)
    ):
        _fail("startup singleton reachability rule union collides")
    for rule in combined:
        _check(deadline)
        rule.__post_init__()
        if (
            rule.authority_source_sha256 in source.combined_forbidden
            or rule.authority_pin_sha256 in source.combined_forbidden
        ):
            _fail("startup singleton rule collides with forbidden evidence")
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
        allowed_authority_kinds=_STARTUP_RULE_AUTHORITY_KINDS,
    )
    used = set(used_rule_sha256s)
    if (
        requests
        or span_counts
        or all(row.status == "bound" for row in dispositions)
        or sum(row.status == "bound" for row in dispositions)
        != EXPECTED_COMBINED_BOUND_SITE_COUNT
        or sum(row_counts) <= previous.reachable_row_count
        or not set(binding.rule_sha256s) <= used
    ):
        _fail("startup singleton reachability lost its expected open frontier")
    if (
        tuple(_rule_state(rule) for rule in combined) != rule_states
        or getattr(current_census._source, "_inventory", None) is not previous
    ):
        _fail("startup singleton reachability source changed during walk")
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
class StartupSingletonRuleReachabilityInventory:
    """Additive G6I10J plus one startup singleton, with no global authority."""

    previous_inventory_sha256: str
    startup_rule_binding_sha256: str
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
    startup_rule_count: int
    resolver_rule_count: int
    post_root_slot_immutability_bound: bool
    resolver_causality_bound: bool
    every_resolver_rule_retained: bool
    startup_slot_target_bound: bool
    startup_terminal_immutability_bound: bool
    natural_startup_transition_bound: bool
    startup_singleton_bound: bool
    every_startup_rule_retained: bool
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
    _previous: MissingRipResolverRuleReachabilityInventory = field(
        repr=False, compare=False
    )
    _binding: StartupSingletonRuleBinding = field(repr=False, compare=False)
    _rules: tuple[IndirectSiteRule, ...] = field(repr=False, compare=False)
    _previous_bytes: bytes = field(repr=False, compare=False)
    _binding_bytes: bytes = field(repr=False, compare=False)
    _rule_states: tuple[tuple[object, ...], ...] = field(
        repr=False, compare=False
    )
    _state: bytes = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        previous: MissingRipResolverRuleReachabilityInventory,
        binding: StartupSingletonRuleBinding,
        components: tuple[object, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError(
                "StartupSingletonRuleReachabilityInventory is factory-minted"
            )
        rules, dispositions, rows, used, unused, previous_bytes, binding_bytes = (
            components
        )
        reachable_count = sum(rows)
        bound_count = sum(row.status == "bound" for row in dispositions)
        rule_states = tuple(_rule_state(rule) for rule in rules)
        values: dict[str, object] = {
            "previous_inventory_sha256": previous.inventory_sha256,
            "startup_rule_binding_sha256": binding.binding_sha256,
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
            "newly_reached_row_count": reachable_count - previous.reachable_row_count,
            "startup_rule_count": binding.rule_count,
            "resolver_rule_count": previous.resolver_rule_count,
            "post_root_slot_immutability_bound": True,
            "resolver_causality_bound": True,
            "every_resolver_rule_retained": True,
            "startup_slot_target_bound": True,
            "startup_terminal_immutability_bound": True,
            "natural_startup_transition_bound": False,
            "startup_singleton_bound": True,
            "every_startup_rule_retained": True,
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
        object.__setattr__(self, "_witness", _retain(self, self._sources(), state))

    def _payload(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "bound_indirect_site_count": self.bound_indirect_site_count,
            "diagnostic_row_capacity": self.diagnostic_row_capacity,
            "diagnostic_row_capacity_headroom": self.diagnostic_row_capacity_headroom,
            "dispositions": [row.canonical_payload() for row in self.dispositions],
            "flags": {
                "every_resolver_rule_retained": self.every_resolver_rule_retained,
                "every_startup_rule_retained": self.every_startup_rule_retained,
                "non_authoritative": self.non_authoritative,
                "post_root_slot_immutability_bound": self.post_root_slot_immutability_bound,
                "resolver_causality_bound": self.resolver_causality_bound,
                "startup_singleton_bound": self.startup_singleton_bound,
                "startup_slot_target_bound": self.startup_slot_target_bound,
                "startup_terminal_immutability_bound": (
                    self.startup_terminal_immutability_bound
                ),
                "natural_startup_transition_bound": (
                    self.natural_startup_transition_bound
                ),
                "target_inference_performed": self.target_inference_performed,
                **{name: getattr(self, name) for name in _FALSE_FLAGS},
            },
            "missing_independent_rule_count": self.missing_independent_rule_count,
            "newly_bound_indirect_site_count": self.newly_bound_indirect_site_count,
            "newly_reached_row_count": self.newly_reached_row_count,
            "previous_inventory_sha256": self.previous_inventory_sha256,
            "production_capacity_excess": self.production_capacity_excess,
            "production_row_capacity": self.production_row_capacity,
            "reachable_indirect_site_count": self.reachable_indirect_site_count,
            "reachable_row_count": self.reachable_row_count,
            "reachable_row_counts": list(self.reachable_row_counts),
            "resolver_rule_count": self.resolver_rule_count,
            "rule_sha256s": list(self.rule_sha256s),
            "schema_version": self.schema_version,
            "startup_rule_binding_sha256": self.startup_rule_binding_sha256,
            "startup_rule_count": self.startup_rule_count,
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

    def _fast_validate(self, deadline: float | None = None) -> bool:
        try:
            combined = tuple(sorted((
                *self._previous._rules,
                *self._binding.indirect_site_rules,
            )))
            rule_states = tuple(_rule_state(rule) for rule in combined)
            unsigned = self._unsigned_bytes(deadline)
            state = _canonical_state(self.inventory_sha256, unsigned, deadline)
        except (
            AttributeError,
            TypeError,
            ValueError,
            StartupSingletonRuleReachabilityError,
        ):
            return False
        return bool(
            type(self) is StartupSingletonRuleReachabilityInventory
            and _current(self, self._witness, self._sources(), state)
            and hmac.compare_digest(state, self._state)
            and len(self._rules) == EXPECTED_COMBINED_RULE_COUNT
            and self.rule_sha256s
            == tuple(rule.digest() for rule in self._rules)
            and self.reachable_row_count == sum(self.reachable_row_counts)
            and self.production_row_capacity == MAX_DECODED_INSTRUCTIONS
            and self.production_capacity_excess
            == self.reachable_row_count - self.production_row_capacity
            and self.diagnostic_row_capacity
            == MAX_DIAGNOSTIC_DECODED_INSTRUCTIONS
            and self.diagnostic_row_capacity_headroom
            == self.diagnostic_row_capacity - self.reachable_row_count
            and self.reachable_indirect_site_count == len(self.dispositions)
            and self.bound_indirect_site_count
            == sum(row.status == "bound" for row in self.dispositions)
            and self.bound_indirect_site_count
            == EXPECTED_COMBINED_BOUND_SITE_COUNT
            and self.missing_independent_rule_count
            == self.reachable_indirect_site_count - self.bound_indirect_site_count
            and self.newly_bound_indirect_site_count
            == self.bound_indirect_site_count
            - self._previous.bound_indirect_site_count
            and self.newly_reached_row_count
            == self.reachable_row_count - self._previous.reachable_row_count
            and self.startup_rule_count == 1
            and self.resolver_rule_count == self._previous.resolver_rule_count
            and all(
                getattr(self, name) is True
                for name in (
                    "post_root_slot_immutability_bound",
                    "resolver_causality_bound",
                    "every_resolver_rule_retained",
                    "startup_slot_target_bound",
                    "startup_terminal_immutability_bound",
                    "startup_singleton_bound",
                    "every_startup_rule_retained",
                )
            )
            and self.natural_startup_transition_bound is False
            and self.target_inference_performed is False
            and all(getattr(self, name) is False for name in _FALSE_FLAGS)
            and self.non_authoritative is True
            and self.schema_version == SCHEMA_VERSION
            and self.backend == BACKEND
            and self.inventory_sha256 == _sha(unsigned)
            and combined == self._rules
            and rule_states == self._rule_states
            and self.previous_inventory_sha256
            == self._previous.inventory_sha256
            and self.startup_rule_binding_sha256
            == self._binding.binding_sha256
        )

    def canonical_bytes(self, deadline_monotonic: float | None = None) -> bytes:
        deadline = _deadline(deadline_monotonic)
        previous_bytes = self._previous.canonical_bytes(deadline)
        binding_bytes = self._binding.canonical_bytes(deadline)
        unsigned = self._unsigned_bytes(deadline)
        if (
            not self._fast_validate(deadline)
            or previous_bytes != self._previous_bytes
            or binding_bytes != self._binding_bytes
        ):
            _fail("startup singleton reachability inventory is stale or forged")
        return unsigned

    def digest(self, deadline_monotonic: float | None = None) -> str:
        return _sha(self.canonical_bytes(deadline_monotonic))

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("StartupSingletonRuleReachabilityInventory cannot be serialized")


def _extend_startup_singleton_rule_reachability_with_canonical_bytes(
    previous: MissingRipResolverRuleReachabilityInventory,
    binding: StartupSingletonRuleBinding,
    *,
    deadline_monotonic: float | None = None,
) -> tuple[StartupSingletonRuleReachabilityInventory, bytes]:

    if type(previous) is not MissingRipResolverRuleReachabilityInventory:
        raise TypeError("previous must be one exact G6I10J inventory")
    if type(binding) is not StartupSingletonRuleBinding:
        raise TypeError("binding must be one exact G6I10Q startup binding")
    deadline = _deadline(deadline_monotonic)
    components = _components(previous, binding, deadline)
    result = StartupSingletonRuleReachabilityInventory(
        _TOKEN, previous, binding, components
    )
    publication = result.canonical_bytes(deadline)
    return result, publication


def extend_startup_singleton_rule_reachability(
    previous: MissingRipResolverRuleReachabilityInventory,
    binding: StartupSingletonRuleBinding,
    *,
    deadline_monotonic: float | None = None,
) -> StartupSingletonRuleReachabilityInventory:
    """Rerun the diagnostic fixed point after exact startup-rule promotion."""

    result, _publication = (
        _extend_startup_singleton_rule_reachability_with_canonical_bytes(
            previous,
            binding,
            deadline_monotonic=deadline_monotonic,
        )
    )
    return result


def _retained_previous_from_binding(
    binding: StartupSingletonRuleBinding,
) -> MissingRipResolverRuleReachabilityInventory:
    bridge = getattr(binding, "_frontier", None)
    if type(bridge) is not StartupSingletonFrontierSessionBridge:
        _fail("startup singleton reachability binding lineage is cross-spliced")
    frontier = getattr(bridge, "_frontier", None)
    if type(frontier) is not ResolverRipFrontierProvenanceInventory:
        _fail("startup singleton reachability binding lineage is cross-spliced")
    current_census = getattr(frontier, "_current_census", None)
    if type(current_census) is not MissingOperandCensus:
        _fail("startup singleton reachability binding lineage is cross-spliced")
    source = getattr(current_census, "_source", None)
    previous = getattr(source, "_inventory", None)
    terminal = getattr(bridge, "_terminal", None)
    if (
        type(previous) is not MissingRipResolverRuleReachabilityInventory
        or getattr(terminal, "_census", None) is not current_census
        or getattr(frontier._current_census._source, "_inventory", None)
        is not previous
    ):
        _fail("startup singleton reachability binding lineage is cross-spliced")
    return previous


def extend_startup_singleton_rule_reachability_with_canonical_bytes_from_binding(
    binding: StartupSingletonRuleBinding,
    *,
    deadline_monotonic: float | None = None,
) -> tuple[StartupSingletonRuleReachabilityInventory, bytes]:
    """Extend the retained fixed point and return its publication snapshot."""

    deadline = _deadline(deadline_monotonic)
    if type(binding) is not StartupSingletonRuleBinding:
        raise TypeError("binding must be one exact G6I10Q startup binding")
    previous = _retained_previous_from_binding(binding)
    return _extend_startup_singleton_rule_reachability_with_canonical_bytes(
        previous,
        binding,
        deadline_monotonic=deadline,
    )


def _extend_startup_singleton_rule_reachability_from_validated_sources(
    binding: StartupSingletonRuleBinding,
    *,
    previous_state: bytes,
    binding_state: bytes,
    deadline_monotonic: float | None = None,
) -> tuple[StartupSingletonRuleReachabilityInventory, bytes]:
    """Extend from exact G6I10J/G6I10Q snapshots validated in one audit."""

    deadline = _deadline(deadline_monotonic)
    if type(binding) is not StartupSingletonRuleBinding:
        raise TypeError("binding must be one exact G6I10Q startup binding")
    previous = _retained_previous_from_binding(binding)
    components = _components(
        previous,
        binding,
        deadline,
        validated_source_states=(previous_state, binding_state),
    )
    result = StartupSingletonRuleReachabilityInventory(
        _TOKEN,
        previous,
        binding,
        components,
    )
    publication = result._unsigned_bytes(deadline)
    if (
        not result._fast_validate(deadline)
        or not hmac.compare_digest(
            previous_state,
            previous._unsigned_bytes(deadline),
        )
        or not binding._fast_validate()
        or not hmac.compare_digest(
            binding_state,
            binding._state_bytes(),
        )
    ):
        _fail("validated startup reachability mint failed")
    return result, publication


def _extend_startup_singleton_rule_reachability_from_validated_binding(
    binding: StartupSingletonRuleBinding,
    *,
    frontier_state: bytes,
    binding_state: bytes,
    deadline_monotonic: float | None = None,
) -> tuple[StartupSingletonRuleReachabilityInventory, bytes]:
    """Extend a binding minted from one immediately validated frontier."""

    deadline = _deadline(deadline_monotonic)
    if (
        type(binding) is not StartupSingletonRuleBinding
        or type(frontier_state) is not bytes
        or type(binding_state) is not bytes
    ):
        raise TypeError(
            "validated startup binding and states need exact types"
        )
    frontier = binding._frontier
    if type(frontier) is not StartupSingletonFrontierSessionBridge:
        _fail("validated startup binding frontier is cross-spliced")
    frontier_local = frontier._state_bytes()
    binding_local = binding._state_bytes()
    if (
        not frontier._fast_validate()
        or not binding._fast_validate()
        or not hmac.compare_digest(frontier_state, frontier_local)
        or not hmac.compare_digest(frontier_state, frontier._state)
        or not hmac.compare_digest(binding_state, binding_local)
        or not hmac.compare_digest(binding_state, binding._state)
        or not hmac.compare_digest(
            frontier_state,
            binding._source_states[0],
        )
    ):
        _fail("validated startup binding snapshot is stale or cross-spliced")
    previous = _retained_previous_from_binding(binding)
    previous_state = previous._unsigned_bytes(deadline)
    return _extend_startup_singleton_rule_reachability_from_validated_sources(
        binding,
        previous_state=previous_state,
        binding_state=binding_state,
        deadline_monotonic=deadline,
    )


def extend_startup_singleton_rule_reachability_from_binding(
    binding: StartupSingletonRuleBinding,
    *,
    deadline_monotonic: float | None = None,
) -> StartupSingletonRuleReachabilityInventory:
    """Recover the exact retained G6I10J inventory and extend its fixed point."""

    result, _publication = (
        extend_startup_singleton_rule_reachability_with_canonical_bytes_from_binding(
            binding,
            deadline_monotonic=deadline_monotonic,
        )
    )
    return result


__all__ = [
    "BACKEND",
    "EXPECTED_COMBINED_BOUND_SITE_COUNT",
    "EXPECTED_COMBINED_RULE_COUNT",
    "EXPECTED_PREVIOUS_BOUND_SITE_COUNT",
    "EXPECTED_PREVIOUS_RULE_COUNT",
    "SCHEMA_VERSION",
    "StartupSingletonRuleReachabilityError",
    "StartupSingletonRuleReachabilityInventory",
    "extend_startup_singleton_rule_reachability",
    "extend_startup_singleton_rule_reachability_from_binding",
    "extend_startup_singleton_rule_reachability_with_canonical_bytes_from_binding",
]
