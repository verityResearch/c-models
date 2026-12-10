"""Ten exact G6I10R rules from same-session immutable lazy JUMP_SLOT words."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
import threading
from typing import NoReturn
import weakref

from .forward_edge_lazy_jump_slot_selector import EXPECTED_SLOT_COUNT
from .forward_edge_lazy_jump_slot_terminal_immutability import (
    LazyJumpSlotTerminalImmutabilityEvidence,
)
from .forward_edge_live_decoder import (
    IndirectSiteRule,
    derive_indirect_site_authority_pin,
)
from .forward_edge_startup_singleton_rule_reachability import (
    StartupSingletonRuleReachabilityInventory,
)


SCHEMA_VERSION = 1
BACKEND = "lazy-jump-slot-independent-rules-x86_64-v1"
EXPECTED_PREVIOUS_RULE_COUNT = 168
EXPECTED_PREVIOUS_BOUND_SITE_COUNT = 86
_DOMAIN = b"c-models-lazy-jump-slot-independent-rules-v1\0"
_TOKEN = object()
_MINT_LOCK = threading.Lock()
_MINTS: dict[
    int, tuple[weakref.ReferenceType[object], object, tuple[object, ...], bytes]
] = {}


class LazyJumpSlotIndependentRuleError(RuntimeError):
    """The exact lazy-JUMP_SLOT rule boundary failed closed."""


def _fail(message: str) -> NoReturn:
    raise LazyJumpSlotIndependentRuleError(message)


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
        raise LazyJumpSlotIndependentRuleError(
            "lazy JUMP_SLOT independent rules are not canonical JSON"
        ) from exc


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
            _fail("lazy JUMP_SLOT independent-rule mint identity collided")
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
        raise LazyJumpSlotIndependentRuleError(
            "lazy JUMP_SLOT independent rule is stale"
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


_TRUE_FLAGS = (
    "exact_g6i10q_predecessor_retained",
    "exact_terminal_immutability_retained",
    "same_session_lineage_retained",
    "every_selected_slot_post_root_immutable",
    "every_selected_target_bound",
    "every_selected_site_missing_family_retained",
    "ten_local_rules_emitted",
    "independent_rules_emitted",
)
_FALSE_FLAGS = (
    "target_inference_performed",
    "registry_coverage_complete",
    "natural_history_bound",
    "global_history_bound",
    "runtime_history_bound",
    "live_history_bound",
    "execution_history_bound",
    "gap_free_history",
    "independent_indirect_rules_complete",
    "boundary_reachability_complete",
    "exact_span_parity_bound",
    "complete_decoder_graph",
    "confinement_complete",
    "verifier_authority",
    "rollout_authority",
    "test_evolution_authority",
)


def _derive(
    previous: StartupSingletonRuleReachabilityInventory,
    terminal: LazyJumpSlotTerminalImmutabilityEvidence,
    *,
    validated_source_states: tuple[bytes, bytes, bytes] | None = None,
) -> tuple[bytes, bytes, dict[str, object], tuple[IndirectSiteRule, ...]]:
    if type(previous) is not StartupSingletonRuleReachabilityInventory:
        raise TypeError("previous must be one exact G6I10Q inventory")
    if type(terminal) is not LazyJumpSlotTerminalImmutabilityEvidence:
        raise TypeError("terminal must be one exact lazy JUMP_SLOT result")
    if validated_source_states is None:
        previous_state = previous.canonical_bytes()
        terminal_state = terminal.canonical_bytes()
        startup_ordinary_state = (
            previous._binding._frontier._terminal._ordinary.canonical_bytes()
        )
        terminal_ordinary_state = terminal._ordinary.canonical_bytes()
    else:
        if (
            type(validated_source_states) is not tuple
            or len(validated_source_states) != 3
            or any(type(state) is not bytes for state in validated_source_states)
        ):
            raise TypeError(
                "validated lazy JUMP_SLOT rule states have wrong exact types"
            )
        previous_state, terminal_state, terminal_ordinary_state = (
            validated_source_states
        )
        startup_ordinary_state = (
            previous._binding._frontier._terminal._source_states[2]
        )
        if (
            not hmac.compare_digest(
                previous_state,
                previous._unsigned_bytes(),
            )
            or not terminal._fast_validate()
            or not hmac.compare_digest(
                terminal_state,
                terminal._state_bytes(),
            )
            or not hmac.compare_digest(
                terminal_ordinary_state,
                terminal._source_states[2],
            )
        ):
            _fail("validated lazy JUMP_SLOT rule source bytes differ")
    startup = previous._binding
    plan = terminal._planning_plan
    missing = {
        row.site for row in previous.dispositions if row.status == "missing_family"
    }
    words = plan.words
    if startup._glob._source is not plan._g6i10m_plan:
        _fail("lazy JUMP_SLOT rule source boundary G6I10M identity differs")
    if not hmac.compare_digest(
        startup_ordinary_state,
        terminal_ordinary_state,
    ):
        _fail("lazy JUMP_SLOT rule source boundary ordinary snapshot differs")
    if startup._frontier.session_sha256 != terminal.session_sha256:
        _fail("lazy JUMP_SLOT rule source boundary session differs")
    if (
        len(previous._rules) != EXPECTED_PREVIOUS_RULE_COUNT
        or len(previous.rule_sha256s) != EXPECTED_PREVIOUS_RULE_COUNT
        or previous.bound_indirect_site_count
        != EXPECTED_PREVIOUS_BOUND_SITE_COUNT
        or previous.independent_indirect_rules_complete is not False
        or previous.non_authoritative is not True
        or terminal.monitored_slot_count != EXPECTED_SLOT_COUNT
        or terminal.extra_mprotect_call_count != 0
        or terminal.post_root_slot_immutability_bound is not True
        or terminal.independent_rules_emitted is not False
        or terminal.target_inference_performed is not False
        or len(words) != EXPECTED_SLOT_COUNT
        or len({word.selector.site for word in words}) != EXPECTED_SLOT_COUNT
        or not {word.selector.site for word in words} <= missing
    ):
        _fail("lazy JUMP_SLOT rule source boundary differs")
    evidence: dict[str, object] = {
        "previous_inventory_sha256": previous.inventory_sha256,
        "terminal_result_sha256": terminal.result_sha256,
        "session_sha256": terminal.session_sha256,
        "rows": [
            {
                "relocation_sha256": word.selector.relocation_sha256,
                "site": word.selector.site.canonical_payload(),
                "slot_virtual_address": word.selector.slot_virtual_address,
                "target": word.target.canonical_payload(),
                "target_window_sha256": word.target_window_sha256,
            }
            for word in words
        ],
    }
    source_sha256 = _sha(_DOMAIN + _canonical(evidence))
    rules: list[IndirectSiteRule] = []
    for word in words:
        targets = (word.target,)
        rules.append(IndirectSiteRule(
            word.selector.site,
            "jump_indirect",
            targets,
            "independent_trusted",
            source_sha256,
            derive_indirect_site_authority_pin(
                authority_source_sha256=source_sha256,
                site=word.selector.site,
                terminator="jump_indirect",
                allowed_targets=targets,
                authority_kind="independent_trusted",
            ),
        ))
    exact = tuple(sorted(rules))
    if (
        len(exact) != EXPECTED_SLOT_COUNT
        or len({rule.site for rule in exact}) != EXPECTED_SLOT_COUNT
        or len({rule.authority_pin_sha256 for rule in exact})
        != EXPECTED_SLOT_COUNT
    ):
        _fail("lazy JUMP_SLOT independent-rule derivation is incomplete")
    return previous_state, terminal_state, evidence, exact


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class LazyJumpSlotIndependentRuleBinding:
    source_evidence_sha256: str
    previous_inventory_sha256: str
    terminal_result_sha256: str
    indirect_site_rules: tuple[IndirectSiteRule, ...]
    rule_sha256s: tuple[str, ...]
    rule_count: int
    binding_sha256: str
    schema_version: int
    backend: str
    exact_g6i10q_predecessor_retained: bool
    exact_terminal_immutability_retained: bool
    same_session_lineage_retained: bool
    every_selected_slot_post_root_immutable: bool
    every_selected_target_bound: bool
    every_selected_site_missing_family_retained: bool
    ten_local_rules_emitted: bool
    independent_rules_emitted: bool
    target_inference_performed: bool
    registry_coverage_complete: bool
    natural_history_bound: bool
    global_history_bound: bool
    runtime_history_bound: bool
    live_history_bound: bool
    execution_history_bound: bool
    gap_free_history: bool
    independent_indirect_rules_complete: bool
    boundary_reachability_complete: bool
    exact_span_parity_bound: bool
    complete_decoder_graph: bool
    confinement_complete: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _previous: StartupSingletonRuleReachabilityInventory = field(
        repr=False, compare=False
    )
    _terminal: LazyJumpSlotTerminalImmutabilityEvidence = field(
        repr=False, compare=False
    )
    _source_states: tuple[bytes, bytes] = field(repr=False, compare=False)
    _source_evidence: dict[str, object] = field(repr=False, compare=False)
    _rule_states: tuple[tuple[object, ...], ...] = field(
        repr=False, compare=False
    )
    _state: bytes = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        previous: StartupSingletonRuleReachabilityInventory,
        terminal: LazyJumpSlotTerminalImmutabilityEvidence,
        components: tuple[
            bytes, bytes, dict[str, object], tuple[IndirectSiteRule, ...]
        ],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError(
                "LazyJumpSlotIndependentRuleBinding is factory-minted"
            )
        previous_state, terminal_state, evidence, rules = components
        source_sha256 = _sha(_DOMAIN + _canonical(evidence))
        values: dict[str, object] = {
            "source_evidence_sha256": source_sha256,
            "previous_inventory_sha256": previous.inventory_sha256,
            "terminal_result_sha256": terminal.result_sha256,
            "indirect_site_rules": rules,
            "rule_sha256s": tuple(rule.digest() for rule in rules),
            "rule_count": len(rules),
            "binding_sha256": "",
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            **{name: True for name in _TRUE_FLAGS},
            **{name: False for name in _FALSE_FLAGS},
            "non_authoritative": True,
            "_previous": previous,
            "_terminal": terminal,
            "_source_states": (previous_state, terminal_state),
            "_source_evidence": evidence,
            "_rule_states": tuple(_rule_state(rule) for rule in rules),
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
            "previous_inventory_sha256": self.previous_inventory_sha256,
            "rule_count": self.rule_count,
            "rule_sha256s": list(self.rule_sha256s),
            "rules": [
                rule.canonical_payload() for rule in self.indirect_site_rules
            ],
            "schema_version": self.schema_version,
            "source_evidence": self._source_evidence,
            "source_evidence_sha256": self.source_evidence_sha256,
            "terminal_result_sha256": self.terminal_result_sha256,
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
            self._previous,
            self._terminal,
            self.indirect_site_rules,
            self.rule_sha256s,
            self._source_states,
            self._source_evidence,
            self._rule_states,
            self.binding_sha256,
            self._state,
        )

    def _fast_validate(self) -> bool:
        try:
            state = self._state_bytes()
            rule_states = tuple(
                _rule_state(rule) for rule in self.indirect_site_rules
            )
        except (
            AttributeError,
            TypeError,
            ValueError,
            LazyJumpSlotIndependentRuleError,
        ):
            return False
        return bool(
            type(self) is LazyJumpSlotIndependentRuleBinding
            and _current(self, self._witness, self._sources(), state)
            and hmac.compare_digest(state, self._state)
            and self._rule_states == rule_states
            and self.rule_sha256s
            == tuple(rule.digest() for rule in self.indirect_site_rules)
            and self.rule_count == EXPECTED_SLOT_COUNT
            and len(self.indirect_site_rules) == EXPECTED_SLOT_COUNT
            and self.source_evidence_sha256
            == _sha(_DOMAIN + _canonical(self._source_evidence))
            and self.previous_inventory_sha256
            == self._previous.inventory_sha256
            and self.terminal_result_sha256
            == self._terminal.result_sha256
            and all(getattr(self, name) is True for name in _TRUE_FLAGS)
            and all(getattr(self, name) is False for name in _FALSE_FLAGS)
            and self.non_authoritative is True
            and self.schema_version == SCHEMA_VERSION
            and self.backend == BACKEND
            and self.binding_sha256 == _sha(self._unsigned_bytes())
        )

    def canonical_bytes(self) -> bytes:
        components = _derive(self._previous, self._terminal)
        state = self._state_bytes()
        if (
            not self._fast_validate()
            or components[:2] != self._source_states
            or components[2] != self._source_evidence
            or components[3] != self.indirect_site_rules
            or tuple(_rule_state(rule) for rule in components[3])
            != self._rule_states
            or self.rule_sha256s
            != tuple(rule.digest() for rule in self.indirect_site_rules)
            or self.rule_count != EXPECTED_SLOT_COUNT
            or self.source_evidence_sha256
            != _sha(_DOMAIN + _canonical(self._source_evidence))
            or self.previous_inventory_sha256
            != self._previous.inventory_sha256
            or self.terminal_result_sha256 != self._terminal.result_sha256
            or any(getattr(self, name) is not True for name in _TRUE_FLAGS)
            or any(getattr(self, name) is not False for name in _FALSE_FLAGS)
            or self.non_authoritative is not True
            or self.schema_version != SCHEMA_VERSION
            or self.backend != BACKEND
            or self.binding_sha256 != _sha(self._unsigned_bytes())
        ):
            _fail("lazy JUMP_SLOT independent-rule binding is stale or forged")
        return state

    def digest(self) -> str:
        return _sha(self.canonical_bytes())

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError(
            "LazyJumpSlotIndependentRuleBinding cannot be serialized"
        )


def bind_lazy_jump_slot_independent_rules(
    previous: StartupSingletonRuleReachabilityInventory,
    terminal: LazyJumpSlotTerminalImmutabilityEvidence,
) -> LazyJumpSlotIndependentRuleBinding:
    """Emit exactly ten local rules from one immutable same-session result."""

    components = _derive(previous, terminal)
    result = LazyJumpSlotIndependentRuleBinding(
        _TOKEN, previous, terminal, components
    )
    result.canonical_bytes()
    return result


def _bind_lazy_jump_slot_independent_rules_from_validated_sources(
    previous: StartupSingletonRuleReachabilityInventory,
    terminal: LazyJumpSlotTerminalImmutabilityEvidence,
    *,
    previous_state: bytes,
    terminal_state: bytes,
    ordinary_state: bytes,
) -> tuple[LazyJumpSlotIndependentRuleBinding, bytes]:
    """Emit rules immediately from exact source snapshots validated in-session."""

    components = _derive(
        previous,
        terminal,
        validated_source_states=(
            previous_state,
            terminal_state,
            ordinary_state,
        ),
    )
    result = LazyJumpSlotIndependentRuleBinding(
        _TOKEN,
        previous,
        terminal,
        components,
    )
    publication = result._state_bytes()
    if (
        not result._fast_validate()
        or not hmac.compare_digest(publication, result._state)
        or not hmac.compare_digest(
            previous_state,
            previous._unsigned_bytes(),
        )
        or not terminal._fast_validate()
        or not hmac.compare_digest(
            terminal_state,
            terminal._state_bytes(),
        )
        or not hmac.compare_digest(
            ordinary_state,
            terminal._source_states[2],
        )
        or not hmac.compare_digest(
            ordinary_state,
            previous._binding._frontier._terminal._source_states[2],
        )
    ):
        _fail("validated lazy JUMP_SLOT rule mint failed")
    return result, publication


__all__ = [
    "BACKEND",
    "EXPECTED_PREVIOUS_RULE_COUNT",
    "EXPECTED_PREVIOUS_BOUND_SITE_COUNT",
    "LazyJumpSlotIndependentRuleBinding",
    "LazyJumpSlotIndependentRuleError",
    "SCHEMA_VERSION",
    "bind_lazy_jump_slot_independent_rules",
]
