"""G6I10R fixed point after ten exact lazy-JUMP_SLOT rule promotions."""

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
from .forward_edge_lazy_jump_slot_independent_rules import (
    LazyJumpSlotIndependentRuleBinding,
)
from .forward_edge_live_decoder import (
    IndirectSiteRule,
    MAX_DECODED_INSTRUCTIONS,
)
from .forward_edge_startup_singleton_rule_reachability import (
    StartupSingletonRuleReachabilityInventory,
)


SCHEMA_VERSION = 1
BACKEND = "held-lazy-jump-slot-rule-reachability-x86_64-v1"
EXPECTED_PREVIOUS_RULE_COUNT = 168
EXPECTED_PREVIOUS_BOUND_SITE_COUNT = 86
EXPECTED_LAZY_RULE_COUNT = 10
EXPECTED_COMBINED_RULE_COUNT = 178
EXPECTED_COMBINED_BOUND_SITE_COUNT = 96
MAX_CANONICAL_BYTES = 8 * 1024 * 1024
_ALLOWED_AUTHORITY_KINDS = frozenset({
    "independent_trusted",
    "root_startup_singleton",
})
_TOKEN = object()
_MINT_LOCK = threading.Lock()
_MINTS: dict[
    int, tuple[weakref.ReferenceType[object], object, tuple[object, ...], bytes]
] = {}


class LazyJumpSlotRuleReachabilityError(RuntimeError):
    """The ten-rule fixed-point boundary failed closed."""


def _fail(message: str) -> NoReturn:
    raise LazyJumpSlotRuleReachabilityError(message)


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
        _fail("lazy JUMP_SLOT reachability deadline expired")
    return result


def _check(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        _fail("lazy JUMP_SLOT reachability deadline expired")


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
                _fail("lazy JUMP_SLOT reachability exceeds byte capacity")
            result.extend(raw)
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise LazyJumpSlotRuleReachabilityError(
            "lazy JUMP_SLOT reachability is not canonical JSON"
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
        _fail("lazy JUMP_SLOT reachability exceeds byte capacity")
    result = prefix + unsigned + b"}"
    _check(deadline)
    return result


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
        if key in _MINTS:
            _fail("lazy JUMP_SLOT reachability mint identity collided")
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
        raise LazyJumpSlotRuleReachabilityError(
            "lazy JUMP_SLOT reachability rule is stale"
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


def _graph_source(previous: StartupSingletonRuleReachabilityInventory) -> object:
    try:
        independent = (
            previous._previous._previous._previous._previous._previous
        )
        return independent._source
    except AttributeError as exc:
        raise LazyJumpSlotRuleReachabilityError(
            "G6I10Q predecessor lost its retained graph source"
        ) from exc


def _components(
    previous: StartupSingletonRuleReachabilityInventory,
    binding: LazyJumpSlotIndependentRuleBinding,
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
    if type(previous) is not StartupSingletonRuleReachabilityInventory:
        raise TypeError("previous must be one exact G6I10Q inventory")
    if type(binding) is not LazyJumpSlotIndependentRuleBinding:
        raise TypeError("binding must be one exact G6I10R rule binding")
    if validated_source_states is None:
        previous_bytes = previous.canonical_bytes(deadline)
        binding_bytes = binding.canonical_bytes()
    else:
        if (
            type(validated_source_states) is not tuple
            or len(validated_source_states) != 2
            or any(type(state) is not bytes for state in validated_source_states)
        ):
            raise TypeError(
                "validated lazy JUMP_SLOT reachability states "
                "have wrong exact types"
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
            _fail("validated lazy JUMP_SLOT reachability source bytes differ")
    source = _graph_source(previous)
    missing_sites = {
        row.site for row in previous.dispositions if row.status == "missing_family"
    }
    binding_sites = {rule.site for rule in binding.indirect_site_rules}
    if (
        binding._previous is not previous
        or len(previous._rules) != EXPECTED_PREVIOUS_RULE_COUNT
        or len(previous.rule_sha256s) != EXPECTED_PREVIOUS_RULE_COUNT
        or previous.bound_indirect_site_count
        != EXPECTED_PREVIOUS_BOUND_SITE_COUNT
        or binding.rule_count != EXPECTED_LAZY_RULE_COUNT
        or len(binding.indirect_site_rules) != EXPECTED_LAZY_RULE_COUNT
        or len(binding.rule_sha256s) != EXPECTED_LAZY_RULE_COUNT
        or len(binding_sites) != EXPECTED_LAZY_RULE_COUNT
        or not binding_sites <= missing_sites
        or binding.every_selected_slot_post_root_immutable is not True
        or binding.every_selected_target_bound is not True
        or binding.every_selected_site_missing_family_retained is not True
        or binding.ten_local_rules_emitted is not True
        or binding.independent_rules_emitted is not True
        or binding.target_inference_performed is not False
        or previous.independent_indirect_rules_complete is not False
        or previous.non_authoritative is not True
    ):
        _fail("lazy JUMP_SLOT reachability source boundary differs")
    combined = tuple(sorted((*previous._rules, *binding.indirect_site_rules)))
    if (
        len(combined) != EXPECTED_COMBINED_RULE_COUNT
        or len({rule.site for rule in combined}) != EXPECTED_COMBINED_RULE_COUNT
        or any(type(rule) is not IndirectSiteRule for rule in combined)
    ):
        _fail("lazy JUMP_SLOT reachability rule union collides")
    for rule in combined:
        _check(deadline)
        rule.__post_init__()
        if (
            rule.authority_source_sha256 in source.combined_forbidden
            or rule.authority_pin_sha256 in source.combined_forbidden
        ):
            _fail("lazy JUMP_SLOT rule collides with forbidden evidence")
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
        allowed_authority_kinds=_ALLOWED_AUTHORITY_KINDS,
    )
    if (
        requests
        or span_counts
        or all(row.status == "bound" for row in dispositions)
        or sum(row.status == "bound" for row in dispositions)
        != EXPECTED_COMBINED_BOUND_SITE_COUNT
        or sum(row_counts) <= previous.reachable_row_count
        or not set(binding.rule_sha256s) <= set(used_rule_sha256s)
    ):
        _fail("lazy JUMP_SLOT reachability lost its expected open frontier")
    return (
        combined,
        dispositions,
        row_counts,
        used_rule_sha256s,
        unused_rule_sha256s,
        previous_bytes,
        binding_bytes,
    )


_TRUE_FLAGS = (
    "exact_g6i10q_predecessor_retained",
    "post_root_slot_immutability_bound",
    "every_lazy_jump_slot_rule_retained",
    "every_lazy_jump_slot_rule_used",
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
class LazyJumpSlotRuleReachabilityInventory:
    previous_inventory_sha256: str
    lazy_rule_binding_sha256: str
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
    lazy_jump_slot_rule_count: int
    exact_g6i10q_predecessor_retained: bool
    post_root_slot_immutability_bound: bool
    every_lazy_jump_slot_rule_retained: bool
    every_lazy_jump_slot_rule_used: bool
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
    _previous: StartupSingletonRuleReachabilityInventory = field(
        repr=False, compare=False
    )
    _binding: LazyJumpSlotIndependentRuleBinding = field(
        repr=False, compare=False
    )
    _rules: tuple[IndirectSiteRule, ...] = field(repr=False, compare=False)
    _source_states: tuple[bytes, bytes] = field(repr=False, compare=False)
    _rule_states: tuple[tuple[object, ...], ...] = field(
        repr=False, compare=False
    )
    _state: bytes = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        previous: StartupSingletonRuleReachabilityInventory,
        binding: LazyJumpSlotIndependentRuleBinding,
        components: tuple[object, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError(
                "LazyJumpSlotRuleReachabilityInventory is factory-minted"
            )
        rules, dispositions, rows, used, unused, previous_state, binding_state = (
            components
        )
        reachable = sum(rows)
        bound = sum(row.status == "bound" for row in dispositions)
        values: dict[str, object] = {
            "previous_inventory_sha256": previous.inventory_sha256,
            "lazy_rule_binding_sha256": binding.binding_sha256,
            "rule_sha256s": tuple(rule.digest() for rule in rules),
            "used_rule_sha256s": used,
            "unused_rule_sha256s": unused,
            "dispositions": dispositions,
            "reachable_row_counts": rows,
            "reachable_row_count": reachable,
            "production_row_capacity": MAX_DECODED_INSTRUCTIONS,
            "production_capacity_excess": reachable - MAX_DECODED_INSTRUCTIONS,
            "diagnostic_row_capacity": MAX_DIAGNOSTIC_DECODED_INSTRUCTIONS,
            "diagnostic_row_capacity_headroom": (
                MAX_DIAGNOSTIC_DECODED_INSTRUCTIONS - reachable
            ),
            "reachable_indirect_site_count": len(dispositions),
            "bound_indirect_site_count": bound,
            "missing_independent_rule_count": len(dispositions) - bound,
            "newly_bound_indirect_site_count": (
                bound - previous.bound_indirect_site_count
            ),
            "newly_reached_row_count": reachable - previous.reachable_row_count,
            "lazy_jump_slot_rule_count": binding.rule_count,
            **{name: True for name in _TRUE_FLAGS},
            **{name: False for name in _FALSE_FLAGS},
            "non_authoritative": True,
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "inventory_sha256": "",
            "_previous": previous,
            "_binding": binding,
            "_rules": rules,
            "_source_states": (previous_state, binding_state),
            "_rule_states": tuple(_rule_state(rule) for rule in rules),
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
            "dispositions": [
                row.canonical_payload() for row in self.dispositions
            ],
            "flags": {
                name: getattr(self, name)
                for name in (*_TRUE_FLAGS, *_FALSE_FLAGS, "non_authoritative")
            },
            "lazy_jump_slot_rule_count": self.lazy_jump_slot_rule_count,
            "lazy_rule_binding_sha256": self.lazy_rule_binding_sha256,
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
            self._source_states,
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
            unsigned = self._unsigned_bytes(deadline)
            state = _canonical_state(
                self.inventory_sha256,
                unsigned,
                deadline,
            )
            rule_states = tuple(_rule_state(rule) for rule in combined)
        except (
            AttributeError,
            TypeError,
            ValueError,
            LazyJumpSlotRuleReachabilityError,
        ):
            return False
        return bool(
            type(self) is LazyJumpSlotRuleReachabilityInventory
            and _current(self, self._witness, self._sources(), state)
            and hmac.compare_digest(state, self._state)
            and combined == self._rules
            and len(combined) == EXPECTED_COMBINED_RULE_COUNT
            and self.rule_sha256s
            == tuple(rule.digest() for rule in combined)
            and rule_states == self._rule_states
            and self.reachable_row_count == sum(self.reachable_row_counts)
            and self.reachable_indirect_site_count == len(self.dispositions)
            and self.bound_indirect_site_count
            == sum(row.status == "bound" for row in self.dispositions)
            and self.bound_indirect_site_count
            == EXPECTED_COMBINED_BOUND_SITE_COUNT
            and self.missing_independent_rule_count
            == self.reachable_indirect_site_count - self.bound_indirect_site_count
            and self.newly_bound_indirect_site_count
            == EXPECTED_LAZY_RULE_COUNT
            and self.newly_reached_row_count > 0
            and self.lazy_jump_slot_rule_count == EXPECTED_LAZY_RULE_COUNT
            and set(self._binding.rule_sha256s)
            <= set(self.used_rule_sha256s)
            and all(getattr(self, name) is True for name in _TRUE_FLAGS)
            and all(getattr(self, name) is False for name in _FALSE_FLAGS)
            and self.non_authoritative is True
            and self.schema_version == SCHEMA_VERSION
            and self.backend == BACKEND
            and self.inventory_sha256 == _sha(unsigned)
            and self.previous_inventory_sha256
            == self._previous.inventory_sha256
            and self.lazy_rule_binding_sha256
            == self._binding.binding_sha256
        )

    def canonical_bytes(self, deadline_monotonic: float | None = None) -> bytes:
        deadline = _deadline(deadline_monotonic)
        previous_state = self._previous.canonical_bytes(deadline)
        binding_state = self._binding.canonical_bytes()
        unsigned = self._unsigned_bytes(deadline)
        if (
            not self._fast_validate(deadline)
            or (previous_state, binding_state) != self._source_states
        ):
            _fail("lazy JUMP_SLOT reachability inventory is stale or forged")
        return unsigned

    def digest(self, deadline_monotonic: float | None = None) -> str:
        return _sha(self.canonical_bytes(deadline_monotonic))

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError(
            "LazyJumpSlotRuleReachabilityInventory cannot be serialized"
        )


def _extend_lazy_jump_slot_rule_reachability_with_canonical_bytes(
    previous: StartupSingletonRuleReachabilityInventory,
    binding: LazyJumpSlotIndependentRuleBinding,
    *,
    deadline_monotonic: float | None = None,
) -> tuple[LazyJumpSlotRuleReachabilityInventory, bytes]:
    """Rerun the fixed point and return its final publication snapshot."""

    deadline = _deadline(deadline_monotonic)
    components = _components(previous, binding, deadline)
    result = LazyJumpSlotRuleReachabilityInventory(
        _TOKEN, previous, binding, components
    )
    publication = result.canonical_bytes(deadline)
    return result, publication


def extend_lazy_jump_slot_rule_reachability(
    previous: StartupSingletonRuleReachabilityInventory,
    binding: LazyJumpSlotIndependentRuleBinding,
    *,
    deadline_monotonic: float | None = None,
) -> LazyJumpSlotRuleReachabilityInventory:
    """Rerun the diagnostic fixed point with the exact ten-rule union."""

    result, _publication = (
        _extend_lazy_jump_slot_rule_reachability_with_canonical_bytes(
            previous,
            binding,
            deadline_monotonic=deadline_monotonic,
        )
    )
    return result


def extend_lazy_jump_slot_rule_reachability_with_canonical_bytes_from_binding(
    binding: LazyJumpSlotIndependentRuleBinding,
    *,
    deadline_monotonic: float | None = None,
) -> tuple[LazyJumpSlotRuleReachabilityInventory, bytes]:
    """Extend the retained fixed point and return its publication snapshot."""

    deadline = _deadline(deadline_monotonic)
    if type(binding) is not LazyJumpSlotIndependentRuleBinding:
        raise TypeError("binding must be one exact G6I10R rule binding")
    return _extend_lazy_jump_slot_rule_reachability_with_canonical_bytes(
        binding._previous,
        binding,
        deadline_monotonic=deadline,
    )


def _extend_lazy_jump_slot_rule_reachability_from_validated_sources(
    binding: LazyJumpSlotIndependentRuleBinding,
    *,
    previous_state: bytes,
    binding_state: bytes,
    deadline_monotonic: float | None = None,
) -> tuple[LazyJumpSlotRuleReachabilityInventory, bytes]:
    """Extend from exact source snapshots already validated in one audit."""

    deadline = _deadline(deadline_monotonic)
    if type(binding) is not LazyJumpSlotIndependentRuleBinding:
        raise TypeError("binding must be one exact G6I10R rule binding")
    previous = binding._previous
    components = _components(
        previous,
        binding,
        deadline,
        validated_source_states=(previous_state, binding_state),
    )
    result = LazyJumpSlotRuleReachabilityInventory(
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
        _fail("validated lazy JUMP_SLOT reachability mint failed")
    return result, publication


def extend_lazy_jump_slot_rule_reachability_from_binding(
    binding: LazyJumpSlotIndependentRuleBinding,
    *,
    deadline_monotonic: float | None = None,
) -> LazyJumpSlotRuleReachabilityInventory:
    if type(binding) is not LazyJumpSlotIndependentRuleBinding:
        raise TypeError("binding must be one exact G6I10R rule binding")
    result, _publication = (
        extend_lazy_jump_slot_rule_reachability_with_canonical_bytes_from_binding(
            binding,
            deadline_monotonic=deadline_monotonic,
        )
    )
    return result


__all__ = [
    "BACKEND",
    "EXPECTED_COMBINED_BOUND_SITE_COUNT",
    "EXPECTED_COMBINED_RULE_COUNT",
    "EXPECTED_LAZY_RULE_COUNT",
    "EXPECTED_PREVIOUS_RULE_COUNT",
    "EXPECTED_PREVIOUS_BOUND_SITE_COUNT",
    "LazyJumpSlotRuleReachabilityError",
    "LazyJumpSlotRuleReachabilityInventory",
    "SCHEMA_VERSION",
    "extend_lazy_jump_slot_rule_reachability",
    "extend_lazy_jump_slot_rule_reachability_from_binding",
    "extend_lazy_jump_slot_rule_reachability_with_canonical_bytes_from_binding",
]
