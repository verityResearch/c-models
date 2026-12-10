"""Independent rules for exact post-root immutable ordinary-PLT slots.

G6I9C consumes only a factory-minted G6I9B terminal carrier.  Every dynamic
PLT plan must still match one protected slot and one immutable observation
before its stopped target can become an ``independent_trusted`` rule.  The
binding is deliberately local: it does not claim that other indirect-site
families are complete and grants no graph, history, confinement, verifier, or
rollout authority.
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

from .forward_edge_dynamic_plt_slot_trace import DynamicPltSlotPlan
from .forward_edge_live_decoder import (
    IndirectSiteRule,
    derive_indirect_site_authority_pin,
)
from .forward_edge_ordinary_plt_slot_immutability import (
    OrdinaryPltSlotImmutabilityEvidence,
)


SCHEMA_VERSION = 1
BACKEND = "ordinary-plt-post-root-independent-rules-x86_64-v1"
MAX_RULES = 4_096
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_TOKEN = object()
_MINT_LOCK = threading.Lock()
_MINTS: dict[
    int,
    tuple[weakref.ReferenceType[object], object, tuple[object, ...], bytes],
] = {}


class OrdinaryPltIndependentRuleError(RuntimeError):
    """Post-root ordinary-PLT rule provenance failed closed."""


def _fail(message: str) -> NoReturn:
    raise OrdinaryPltIndependentRuleError(message)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _canonical(payload: object) -> bytes:
    try:
        return json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise OrdinaryPltIndependentRuleError(
            "ordinary PLT independent rules are not canonical JSON"
        ) from exc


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
            _fail("ordinary PLT independent-rule mint identity collided")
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
        raise OrdinaryPltIndependentRuleError(
            "ordinary PLT independent rule is stale"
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


def _derive(
    source: OrdinaryPltSlotImmutabilityEvidence,
    source_sha256: str,
) -> tuple[IndirectSiteRule, ...]:
    if type(source) is not OrdinaryPltSlotImmutabilityEvidence:
        raise TypeError("source must be one exact G6I9B terminal carrier")
    if _SHA256_RE.fullmatch(source_sha256) is None:
        _fail("ordinary PLT terminal digest is malformed")
    source.canonical_bytes()
    plan = source._plan
    inventory = plan._source
    dynamic_plans = inventory.plans
    protected_by_site = {
        slot.site: slot
        for page in plan.pages
        for slot in page.slots
    }
    observed_values = {
        address: value
        for observation in source.observations
        for address, value in zip(
            observation.slot_addresses,
            observation.slot_values,
            strict=True,
        )
    }
    if (
        source.post_root_slot_immutability_bound is not True
        or source.root_state_restored is not True
        or source.kill_all_filter_installed_last is not True
        or source.slot_count != len(dynamic_plans)
        or source.slot_count != len(protected_by_site)
        or source.slot_count != len(observed_values)
        or not 0 < source.slot_count <= MAX_RULES
        or inventory.blocked
    ):
        _fail("ordinary PLT terminal carrier is incomplete")

    rules: list[IndirectSiteRule] = []
    for plan_row in dynamic_plans:
        if type(plan_row) is not DynamicPltSlotPlan:
            _fail("ordinary PLT dynamic plan has the wrong exact type")
        plan_row.__post_init__()
        protected = protected_by_site.get(plan_row.site)
        if (
            protected is None
            or protected.runtime_address != plan_row.slot_runtime_address
            or protected.expected_value != plan_row.expected_runtime_target
            or protected.expected_value_sha256
            != plan_row.expected_slot_value_sha256
            or protected.relocation_sha256 != plan_row.relocation_sha256
            or observed_values.get(plan_row.slot_runtime_address)
            != plan_row.expected_runtime_target
        ):
            _fail("ordinary PLT rule differs from protected terminal evidence")
        targets = (plan_row.expected_target,)
        pin = derive_indirect_site_authority_pin(
            authority_source_sha256=source_sha256,
            site=plan_row.site,
            terminator=plan_row.terminator,
            allowed_targets=targets,
            authority_kind="independent_trusted",
        )
        rules.append(IndirectSiteRule(
            site=plan_row.site,
            terminator=plan_row.terminator,
            allowed_targets=targets,
            authority_kind="independent_trusted",
            authority_source_sha256=source_sha256,
            authority_pin_sha256=pin,
        ))
    exact = tuple(sorted(rules))
    if (
        len(exact) != source.slot_count
        or len({rule.site for rule in exact}) != len(exact)
        or len({rule.authority_pin_sha256 for rule in exact}) != len(exact)
    ):
        _fail("ordinary PLT independent-rule derivation is incomplete")
    return exact


_TRUE_FLAGS = (
    "exact_terminal_lineage_retained",
    "post_root_slot_immutability_bound",
    "every_protected_slot_has_one_rule",
    "root_state_restoration_bound",
    "kill_all_filter_terminal_bound",
)
_FALSE_FLAGS = (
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
class OrdinaryPltIndependentRuleBinding:
    """Factory-minted 63-rule G6I9C input with no global authority."""

    source_immutability_sha256: str
    indirect_site_rules: tuple[IndirectSiteRule, ...]
    rule_sha256s: tuple[str, ...]
    rule_count: int
    exact_terminal_lineage_retained: bool
    post_root_slot_immutability_bound: bool
    every_protected_slot_has_one_rule: bool
    root_state_restoration_bound: bool
    kill_all_filter_terminal_bound: bool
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
    binding_sha256: str
    _source: OrdinaryPltSlotImmutabilityEvidence = field(
        repr=False,
        compare=False,
    )
    _source_bytes: bytes = field(repr=False, compare=False)
    _rule_states: tuple[tuple[object, ...], ...] = field(
        repr=False,
        compare=False,
    )
    _state: bytes = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        source: OrdinaryPltSlotImmutabilityEvidence,
        source_bytes: bytes,
        rules: tuple[IndirectSiteRule, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("OrdinaryPltIndependentRuleBinding is factory-minted")
        source_sha256 = _sha(source_bytes)
        rule_states = tuple(_rule_state(rule) for rule in rules)
        values: dict[str, object] = {
            "source_immutability_sha256": source_sha256,
            "indirect_site_rules": rules,
            "rule_sha256s": tuple(rule.digest() for rule in rules),
            "rule_count": len(rules),
            **{name: True for name in _TRUE_FLAGS},
            **{name: False for name in _FALSE_FLAGS},
            "non_authoritative": True,
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "binding_sha256": "",
            "_source": source,
            "_source_bytes": source_bytes,
            "_rule_states": rule_states,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "binding_sha256", _sha(self._unsigned_bytes()))
        state = self._state_bytes()
        object.__setattr__(self, "_state", state)
        object.__setattr__(self, "_witness", _retain(self, self._sources(), state))

    def _payload(self, *, include_digest: bool) -> dict[str, object]:
        payload: dict[str, object] = {
            "backend": self.backend,
            "flags": {
                name: getattr(self, name)
                for name in (*_TRUE_FLAGS, *_FALSE_FLAGS, "non_authoritative")
            },
            "rule_count": self.rule_count,
            "rule_sha256s": list(self.rule_sha256s),
            "rules": [rule.canonical_payload() for rule in self.indirect_site_rules],
            "schema_version": self.schema_version,
            "source_immutability_sha256": self.source_immutability_sha256,
        }
        if include_digest:
            payload["binding_sha256"] = self.binding_sha256
        return payload

    def _unsigned_bytes(self) -> bytes:
        return _canonical(self._payload(include_digest=False))

    def _state_bytes(self) -> bytes:
        return _canonical(self._payload(include_digest=True))

    def _sources(self) -> tuple[object, ...]:
        return (
            self._source,
            self._source_bytes,
            self.indirect_site_rules,
            self.rule_sha256s,
            self._rule_states,
            self.binding_sha256,
            self._state,
        )

    def canonical_bytes(self) -> bytes:
        source_bytes = self._source.canonical_bytes()
        source_sha256 = _sha(source_bytes)
        rules = _derive(self._source, source_sha256)
        states = tuple(_rule_state(rule) for rule in rules)
        state = self._state_bytes()
        if (
            type(self) is not OrdinaryPltIndependentRuleBinding
            or not _current(self, self._witness, self._sources(), state)
            or not hmac.compare_digest(state, self._state)
            or not hmac.compare_digest(source_bytes, self._source_bytes)
            or source_sha256 != self.source_immutability_sha256
            or rules != self.indirect_site_rules
            or states != self._rule_states
            or self.rule_sha256s
            != tuple(rule.digest() for rule in self.indirect_site_rules)
            or self.rule_count != self._source.slot_count
            or self.rule_count != len(self.indirect_site_rules)
            or any(getattr(self, name) is not True for name in _TRUE_FLAGS)
            or any(getattr(self, name) is not False for name in _FALSE_FLAGS)
            or self.non_authoritative is not True
            or self.schema_version != SCHEMA_VERSION
            or self.backend != BACKEND
            or self.binding_sha256 != _sha(self._unsigned_bytes())
        ):
            _fail("ordinary PLT independent-rule binding is stale or forged")
        return state

    def digest(self) -> str:
        return _sha(self.canonical_bytes())

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("OrdinaryPltIndependentRuleBinding cannot be serialized")


def bind_ordinary_plt_independent_rules(
    source: OrdinaryPltSlotImmutabilityEvidence,
) -> OrdinaryPltIndependentRuleBinding:
    """Promote only exact post-root immutable ordinary-PLT slots to rules."""

    if type(source) is not OrdinaryPltSlotImmutabilityEvidence:
        raise TypeError("source must be one exact G6I9B terminal carrier")
    source_bytes = source.canonical_bytes()
    rules = _derive(source, _sha(source_bytes))
    result = OrdinaryPltIndependentRuleBinding(
        _TOKEN,
        source,
        source_bytes,
        rules,
    )
    result.canonical_bytes()
    return result


__all__ = [
    "BACKEND",
    "MAX_RULES",
    "OrdinaryPltIndependentRuleBinding",
    "OrdinaryPltIndependentRuleError",
    "SCHEMA_VERSION",
    "bind_ordinary_plt_independent_rules",
]
