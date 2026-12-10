"""Independent singleton rules from exact resolver-causality evidence.

G6I10J consumes only one binder-minted G6I10I trace.  Every rule retains the
exact missing-RIP site and terminator, the root-indexed target, the observed
resolver/interposition result, the selected-slot write, and the terminal
immutability lineage.  No target is inferred and no global completeness or
verifier authority is granted.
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

from .forward_edge_live_decoder import (
    IndirectSiteRule,
    derive_indirect_site_authority_pin,
)
from .forward_edge_missing_rip_resolver_causality_trace import (
    IfuncInterpositionWriteObservation,
    IrelativeResolverCausalityObservation,
    MissingRipResolverCausalityTraceEvidence,
)
from .forward_edge_missing_rip_resolver_terminal import EXPECTED_SLOT_COUNT


SCHEMA_VERSION = 1
BACKEND = "missing-rip-resolver-independent-rules-x86_64-v1"
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_TOKEN = object()
_MINT_LOCK = threading.Lock()
_MINTS: dict[
    int,
    tuple[weakref.ReferenceType[object], object, tuple[object, ...], bytes],
] = {}


class MissingRipResolverIndependentRuleError(RuntimeError):
    """Resolver-causal independent-rule provenance failed closed."""


def _fail(message: str) -> NoReturn:
    raise MissingRipResolverIndependentRuleError(message)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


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
        raise MissingRipResolverIndependentRuleError(
            "resolver independent rules are not canonical JSON"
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
            _fail("resolver independent-rule mint identity collided")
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
        raise MissingRipResolverIndependentRuleError(
            "resolver independent rule is stale"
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
    source: MissingRipResolverCausalityTraceEvidence,
    source_sha256: str,
) -> tuple[IndirectSiteRule, ...]:
    if type(source) is not MissingRipResolverCausalityTraceEvidence:
        raise TypeError("source must be one exact G6I10I causality trace")
    if _SHA256_RE.fullmatch(source_sha256) is None:
        _fail("resolver causality digest is malformed")
    source.canonical_bytes()
    boundary = source._boundary
    plan = boundary._plan._source
    terminal = plan._source
    biases = dict(boundary._root_seal.load_biases)
    observations: dict[
        int,
        IrelativeResolverCausalityObservation
        | IfuncInterpositionWriteObservation,
    ] = {
        row.ordinal: row
        for row in (*source.irelative, *source.interposition)
    }
    if (
        source.resolver_causality_bound is not True
        or source.independent_rules_emitted is not False
        or source.target_inference_performed is not False
        or terminal.post_root_slot_immutability_bound is not True
        or terminal.resolver_causality_bound is not False
        or terminal.independent_rules_emitted is not False
        or terminal.target_inference_performed is not False
        or len(plan.rows) != EXPECTED_SLOT_COUNT
        or len(boundary.slots) != EXPECTED_SLOT_COUNT
        or len(observations) != EXPECTED_SLOT_COUNT
    ):
        _fail("resolver causality source is incomplete")

    rules: list[IndirectSiteRule] = []
    for ordinal, (plan_row, slot) in enumerate(zip(
        plan.rows,
        boundary.slots,
        strict=True,
    )):
        selector = plan_row.word.selector
        observed = observations.get(ordinal)
        target = selector.target
        target_runtime = biases.get(target.object_index)
        if (
            observed is None
            or target_runtime is None
            or target_runtime > (1 << 64) - 1 - target.virtual_address
            or target_runtime + target.virtual_address
            != slot.expected_final_value
            or observed.slot_runtime_address != slot.runtime_address
            or observed.written_value != slot.expected_final_value
            or (
                type(observed) is IrelativeResolverCausalityObservation
                and observed.returned_value != slot.expected_final_value
            )
            or (
                type(observed) is IfuncInterpositionWriteObservation
                and (
                    observed.symbol_name != plan_row.symbol_name
                    or observed.symbol_version != plan_row.symbol_version
                )
            )
            or type(observed) not in {
                IrelativeResolverCausalityObservation,
                IfuncInterpositionWriteObservation,
            }
        ):
            _fail("resolver rule differs from exact causal target evidence")
        targets = (target,)
        pin = derive_indirect_site_authority_pin(
            authority_source_sha256=source_sha256,
            site=selector.site,
            terminator=selector.terminator,
            allowed_targets=targets,
            authority_kind="independent_trusted",
        )
        rules.append(IndirectSiteRule(
            site=selector.site,
            terminator=selector.terminator,
            allowed_targets=targets,
            authority_kind="independent_trusted",
            authority_source_sha256=source_sha256,
            authority_pin_sha256=pin,
        ))
    exact = tuple(sorted(rules))
    if (
        len(exact) != EXPECTED_SLOT_COUNT
        or len({rule.site for rule in exact}) != EXPECTED_SLOT_COUNT
        or len({rule.authority_pin_sha256 for rule in exact})
        != EXPECTED_SLOT_COUNT
    ):
        _fail("resolver independent-rule derivation is incomplete")
    return exact


_TRUE_FLAGS = (
    "exact_causality_lineage_retained",
    "resolver_causality_bound",
    "all_selected_slot_writes_bound",
    "terminal_immutability_retained",
    "every_causal_slot_has_one_rule",
    "independent_rules_emitted",
)
_FALSE_FLAGS = (
    "target_inference_performed",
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
class MissingRipResolverIndependentRuleBinding:
    """Factory-minted 34-rule G6I10J input with no global authority."""

    source_causality_sha256: str
    indirect_site_rules: tuple[IndirectSiteRule, ...]
    rule_sha256s: tuple[str, ...]
    rule_count: int
    exact_causality_lineage_retained: bool
    resolver_causality_bound: bool
    all_selected_slot_writes_bound: bool
    terminal_immutability_retained: bool
    every_causal_slot_has_one_rule: bool
    independent_rules_emitted: bool
    target_inference_performed: bool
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
    _source: MissingRipResolverCausalityTraceEvidence = field(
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
        source: MissingRipResolverCausalityTraceEvidence,
        source_bytes: bytes,
        rules: tuple[IndirectSiteRule, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError(
                "MissingRipResolverIndependentRuleBinding is factory-minted"
            )
        source_sha256 = _sha(source_bytes)
        rule_states = tuple(_rule_state(rule) for rule in rules)
        values: dict[str, object] = {
            "source_causality_sha256": source_sha256,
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
        object.__setattr__(self, "_witness", _retain(
            self,
            self._sources(),
            state,
        ))

    def _payload(self, *, include_digest: bool) -> dict[str, object]:
        payload: dict[str, object] = {
            "backend": self.backend,
            "flags": {
                name: getattr(self, name)
                for name in (*_TRUE_FLAGS, *_FALSE_FLAGS, "non_authoritative")
            },
            "rule_count": self.rule_count,
            "rule_sha256s": list(self.rule_sha256s),
            "rules": [
                rule.canonical_payload() for rule in self.indirect_site_rules
            ],
            "schema_version": self.schema_version,
            "source_causality_sha256": self.source_causality_sha256,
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
            type(self) is not MissingRipResolverIndependentRuleBinding
            or not _current(self, self._witness, self._sources(), state)
            or not hmac.compare_digest(state, self._state)
            or not hmac.compare_digest(source_bytes, self._source_bytes)
            or source_sha256 != self.source_causality_sha256
            or rules != self.indirect_site_rules
            or states != self._rule_states
            or self.rule_sha256s
            != tuple(rule.digest() for rule in self.indirect_site_rules)
            or self.rule_count != EXPECTED_SLOT_COUNT
            or self.rule_count != len(self.indirect_site_rules)
            or any(getattr(self, name) is not True for name in _TRUE_FLAGS)
            or any(getattr(self, name) is not False for name in _FALSE_FLAGS)
            or self.non_authoritative is not True
            or self.schema_version != SCHEMA_VERSION
            or self.backend != BACKEND
            or self.binding_sha256 != _sha(self._unsigned_bytes())
        ):
            _fail("resolver independent-rule binding is stale or forged")
        return state

    def digest(self) -> str:
        return _sha(self.canonical_bytes())

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError(
            "MissingRipResolverIndependentRuleBinding cannot be serialized"
        )


def bind_missing_rip_resolver_independent_rules(
    source: MissingRipResolverCausalityTraceEvidence,
) -> MissingRipResolverIndependentRuleBinding:
    """Promote only exact resolver-causal immutable slots to rules."""

    if type(source) is not MissingRipResolverCausalityTraceEvidence:
        raise TypeError("source must be one exact G6I10I causality trace")
    source_bytes = source.canonical_bytes()
    rules = _derive(source, _sha(source_bytes))
    result = MissingRipResolverIndependentRuleBinding(
        _TOKEN,
        source,
        source_bytes,
        rules,
    )
    result.canonical_bytes()
    return result


__all__ = [
    "BACKEND",
    "MissingRipResolverIndependentRuleBinding",
    "MissingRipResolverIndependentRuleError",
    "SCHEMA_VERSION",
    "bind_missing_rip_resolver_independent_rules",
]
