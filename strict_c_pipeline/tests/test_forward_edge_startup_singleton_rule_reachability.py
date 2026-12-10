"""Public hostile contracts for G6I10Q startup-singleton reachability."""

from __future__ import annotations

import hashlib
import inspect
import pickle
import time
from types import SimpleNamespace

import pytest

from src.verification import forward_edge_startup_singleton_rule_reachability as reach
from src.verification.forward_edge_independent_rule_reachability import (
    IndirectSiteDisposition,
)
from src.verification.forward_edge_live_decoder import (
    IndirectSiteRule,
    ObjectRelativeLocation,
    derive_indirect_site_authority_pin,
)
from src.verification.forward_edge_missing_rip_resolver_rule_reachability import (
    MissingRipResolverRuleReachabilityInventory,
)
from src.verification.forward_edge_missing_operand_census import MissingOperandCensus
from src.verification.forward_edge_resolver_rip_frontier_provenance import (
    ResolverRipFrontierProvenanceInventory,
)
from src.verification.forward_edge_startup_singleton_rule import (
    StartupSingletonError,
    StartupSingletonFrontierSessionBridge,
    StartupSingletonRuleBinding,
)


def _rule(ordinal: int, *, startup: bool = False) -> IndirectSiteRule:
    source = hashlib.sha256(f"source-{ordinal}".encode("ascii")).hexdigest()
    site = ObjectRelativeLocation(0, 0x1000 + ordinal * 16)
    targets = (
        ObjectRelativeLocation(
            3, 0x2A200 if startup else 0x3000 + ordinal * 16
        ),
    )
    terminator = "call_indirect" if startup else "jump_indirect"
    kind = "root_startup_singleton" if startup else "independent_trusted"
    return IndirectSiteRule(
        site,
        terminator,
        targets,
        kind,
        source,
        derive_indirect_site_authority_pin(
            authority_source_sha256=source,
            site=site,
            terminator=terminator,
            allowed_targets=targets,
            authority_kind=kind,
        ),
    )


def _sources(monkeypatch: pytest.MonkeyPatch):
    prior_rules = tuple(_rule(ordinal) for ordinal in range(167))
    startup_rule = _rule(200, startup=True)
    previous = object.__new__(MissingRipResolverRuleReachabilityInventory)
    for name, value in {
        "inventory_sha256": "b" * 64,
        "_rules": prior_rules,
        "rule_sha256s": tuple(rule.digest() for rule in prior_rules),
        "bound_indirect_site_count": 85,
        "reachable_row_count": 196_068,
        "resolver_rule_count": 34,
        "resolver_causality_bound": True,
        "every_resolver_rule_retained": True,
        "post_root_slot_immutability_bound": True,
        "independent_indirect_rules_complete": False,
        "non_authoritative": True,
    }.items():
        object.__setattr__(previous, name, value)
    binding = object.__new__(StartupSingletonRuleBinding)
    for name, value in {
        "indirect_site_rules": (startup_rule,),
        "rule_sha256s": (startup_rule.digest(),),
        "rule_count": 1,
        "binding_sha256": "c" * 64,
    }.items():
        object.__setattr__(binding, name, value)
    monkeypatch.setattr(
        MissingRipResolverRuleReachabilityInventory,
        "canonical_bytes",
        lambda self, _deadline=None: b"previous",
    )
    monkeypatch.setattr(
        StartupSingletonRuleBinding,
        "canonical_bytes",
        lambda self, _deadline=None: b"binding",
    )
    combined = tuple(sorted((*prior_rules, startup_rule)))
    bound_rules = (*prior_rules[:85], startup_rule)
    unused_rules = prior_rules[85:]
    dispositions = tuple(
        IndirectSiteDisposition(
            rule.site, rule.terminator, "bound", rule.digest()
        )
        for rule in bound_rules
    ) + tuple(
        IndirectSiteDisposition(
            rule.site, rule.terminator, "missing_family", None
        )
        for rule in unused_rules
    ) + (
        IndirectSiteDisposition(
            ObjectRelativeLocation(0, 0x7FFF0000),
            "jump_indirect",
            "missing_family",
            None,
        ),
    )
    components = (
        combined,
        dispositions,
        (196_081,),
        tuple(rule.digest() for rule in bound_rules),
        tuple(rule.digest() for rule in unused_rules),
        b"previous",
        b"binding",
    )
    monkeypatch.setattr(
        reach,
        "_components",
        lambda observed_previous, observed_binding, _deadline: (
            components
            if observed_previous is previous and observed_binding is binding
            else (_ for _ in ()).throw(AssertionError())
        ),
    )
    return previous, binding


def test_records_exact_rule_union_and_open_fixed_point(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous, binding = _sources(monkeypatch)
    result = reach.extend_startup_singleton_rule_reachability(previous, binding)
    assert len(result.rule_sha256s) == 168
    assert result.reachable_row_count == 196_081
    assert result.newly_reached_row_count == 13
    assert result.bound_indirect_site_count == 86
    assert result.missing_independent_rule_count == 83
    assert result.newly_bound_indirect_site_count == 1
    assert result.startup_singleton_bound is True
    assert result.natural_startup_transition_bound is False
    assert result.complete_decoder_graph is False
    assert result.verifier_authority is False
    assert result.canonical_bytes()


def test_rejects_wrong_sources_mutation_direct_mint_and_pickle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous, binding = _sources(monkeypatch)
    with pytest.raises(TypeError, match="exact G6I10J"):
        reach.extend_startup_singleton_rule_reachability(object(), binding)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="exact G6I10Q"):
        reach.extend_startup_singleton_rule_reachability(previous, object())  # type: ignore[arg-type]

    result = reach.extend_startup_singleton_rule_reachability(previous, binding)
    object.__setattr__(result, "startup_terminal_immutability_bound", False)
    with pytest.raises(reach.StartupSingletonRuleReachabilityError, match="stale"):
        result.canonical_bytes()

    previous, binding = _sources(monkeypatch)
    result = reach.extend_startup_singleton_rule_reachability(previous, binding)
    with pytest.raises(TypeError, match="factory-minted"):
        reach.StartupSingletonRuleReachabilityInventory(
            object(), previous, binding, ()
        )
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)


def _component_sources(monkeypatch: pytest.MonkeyPatch):
    previous, binding = _sources(monkeypatch)
    monkeypatch.undo()
    startup = binding.indirect_site_rules[0]
    object.__setattr__(
        previous,
        "dispositions",
        (
            IndirectSiteDisposition(
                startup.site, startup.terminator, "missing_family", None
            ),
        ),
    )
    source = SimpleNamespace(
        snapshots=(object(),), roots=(object(),), combined_forbidden=()
    )
    independent = SimpleNamespace(_source=source)
    chain: object = independent
    for _ in range(4):
        chain = SimpleNamespace(_previous=chain)
    object.__setattr__(previous, "_previous", chain._previous)
    partition = SimpleNamespace(_inventory=previous)
    object.__setattr__(
        binding,
        "_frontier",
        SimpleNamespace(
            _frontier=SimpleNamespace(
                _current_census=SimpleNamespace(_source=partition)
            )
        ),
    )
    for name, value in {
        "startup_slot_target_bound": True,
        "startup_terminal_immutability_bound": True,
        "natural_startup_transition_bound": False,
        "one_startup_singleton_rule_emitted": True,
        "independent_rules_emitted": True,
        "target_inference_performed": False,
    }.items():
        object.__setattr__(binding, name, value)
    monkeypatch.setattr(
        MissingRipResolverRuleReachabilityInventory,
        "canonical_bytes",
        lambda self, _deadline=None: b"previous",
    )
    monkeypatch.setattr(
        StartupSingletonRuleBinding,
        "canonical_bytes",
        lambda self, _deadline=None: b"binding",
    )
    combined = tuple(sorted((*previous._rules, startup)))
    bound_rules = (*previous._rules[:85], startup)
    unused_rules = previous._rules[85:]
    dispositions = tuple(
        IndirectSiteDisposition(rule.site, rule.terminator, "bound", rule.digest())
        for rule in bound_rules
    ) + tuple(
        IndirectSiteDisposition(rule.site, rule.terminator, "missing_family", None)
        for rule in unused_rules
    ) + (
        IndirectSiteDisposition(
            ObjectRelativeLocation(0, 0x7FFF0000),
            "jump_indirect",
            "missing_family",
            None,
        ),
    )

    def derive(snapshots, roots, rules, **kwargs):
        assert snapshots is source.snapshots
        assert roots is source.roots
        assert rules == combined
        assert kwargs["allowed_authority_kinds"] == frozenset({
            "independent_trusted",
            "root_startup_singleton",
        })
        return (
            dispositions,
            (),
            (196_081,),
            (),
            tuple(rule.digest() for rule in bound_rules),
            tuple(rule.digest() for rule in unused_rules),
        )

    monkeypatch.setattr(reach, "_derive_components_with_capacity", derive)
    return previous, binding, partition, source


def test_components_rewalk_deep_lineage_and_reject_cross_splice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous, binding, partition, _source = _component_sources(monkeypatch)
    components = reach._components(previous, binding, None)
    assert len(components[0]) == 168
    assert sum(components[2]) == 196_081

    object.__setattr__(previous, "bound_indirect_site_count", 167)
    with pytest.raises(
        reach.StartupSingletonRuleReachabilityError,
        match="source boundary",
    ):
        reach._components(previous, binding, None)
    object.__setattr__(previous, "bound_indirect_site_count", 85)

    partition._inventory = object()
    with pytest.raises(
        reach.StartupSingletonRuleReachabilityError, match="source boundary"
    ):
        reach._components(previous, binding, None)


def test_public_deadline_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous, binding = _sources(monkeypatch)
    with pytest.raises(
        reach.StartupSingletonRuleReachabilityError, match="deadline expired"
    ):
        reach.extend_startup_singleton_rule_reachability(
            previous,
            binding,
            deadline_monotonic=time.monotonic() - 1,
        )


def test_public_extend_propagates_one_absolute_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous, binding = _sources(monkeypatch)
    observed: list[tuple[str, float | None]] = []
    monkeypatch.setattr(
        StartupSingletonRuleBinding,
        "canonical_bytes",
        lambda self, deadline=None: (
            observed.append(("binding", deadline)) or b"binding"
        ),
    )
    original_components = reach._components

    def components(
        observed_previous: MissingRipResolverRuleReachabilityInventory,
        observed_binding: StartupSingletonRuleBinding,
        deadline: float | None,
    ):
        observed.append(("components", deadline))
        return original_components(observed_previous, observed_binding, deadline)

    monkeypatch.setattr(reach, "_components", components)
    deadline = time.monotonic() + 30
    result = reach.extend_startup_singleton_rule_reachability(
        previous,
        binding,
        deadline_monotonic=deadline,
    )
    assert result.reachable_row_count == 196_081
    assert observed
    assert all(value == deadline for _name, value in observed)


def _binding_with_retained_previous(monkeypatch: pytest.MonkeyPatch):
    previous, binding = _sources(monkeypatch)
    census = object.__new__(MissingOperandCensus)
    source = SimpleNamespace(_inventory=previous)
    object.__setattr__(census, "_source", source)
    frontier = object.__new__(ResolverRipFrontierProvenanceInventory)
    object.__setattr__(frontier, "_current_census", census)
    bridge = object.__new__(StartupSingletonFrontierSessionBridge)
    object.__setattr__(bridge, "_frontier", frontier)
    object.__setattr__(bridge, "_terminal", SimpleNamespace(_census=census))
    object.__setattr__(binding, "_frontier", bridge)
    return previous, binding, bridge


def _deep_binding_with_retained_previous(monkeypatch: pytest.MonkeyPatch):
    previous, binding, partition, source = _component_sources(monkeypatch)
    census = object.__new__(MissingOperandCensus)
    object.__setattr__(census, "_source", partition)
    frontier = object.__new__(ResolverRipFrontierProvenanceInventory)
    object.__setattr__(frontier, "_current_census", census)
    bridge = object.__new__(StartupSingletonFrontierSessionBridge)
    object.__setattr__(bridge, "_frontier", frontier)
    object.__setattr__(bridge, "_terminal", SimpleNamespace(_census=census))
    object.__setattr__(binding, "_frontier", bridge)
    return previous, binding, source


def test_public_from_binding_recovers_exact_retained_previous(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous, binding, _bridge = _binding_with_retained_previous(monkeypatch)
    with pytest.raises(TypeError, match="exact G6I10Q"):
        reach.extend_startup_singleton_rule_reachability_from_binding(object())  # type: ignore[arg-type]
    result = reach.extend_startup_singleton_rule_reachability_from_binding(binding)
    assert result._previous is previous
    assert result._binding is binding
    assert result.reachable_row_count == 196_081


def test_public_from_binding_snapshot_returns_final_canonical_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous, binding, _bridge = _binding_with_retained_previous(monkeypatch)
    result, publication = (
        reach.extend_startup_singleton_rule_reachability_with_canonical_bytes_from_binding(
            binding
        )
    )
    assert result._previous is previous
    assert result._binding is binding
    assert publication == result._unsigned_bytes()
    assert (
        "extend_startup_singleton_rule_reachability_with_canonical_bytes_from_binding"
        in reach.__all__
    )
    assert tuple(
        inspect.signature(
            reach.extend_startup_singleton_rule_reachability_with_canonical_bytes_from_binding
        ).parameters
    ) == ("binding", "deadline_monotonic")


def test_validated_from_binding_skips_recursive_source_canonicalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous, binding, _bridge = _binding_with_retained_previous(monkeypatch)
    components = reach._components(previous, binding, None)

    def validated_components(
        observed_previous: object,
        observed_binding: object,
        _deadline: float | None,
        *,
        validated_source_states: tuple[bytes, bytes] | None = None,
    ):
        assert observed_previous is previous
        assert observed_binding is binding
        if validated_source_states != (b"previous", b"binding"):
            reach._fail("validated startup reachability source bytes differ")
        return components

    monkeypatch.setattr(reach, "_components", validated_components)
    monkeypatch.setattr(
        MissingRipResolverRuleReachabilityInventory,
        "_unsigned_bytes",
        lambda self, _deadline=None: (
            b"previous"
            if self is previous
            else pytest.fail("wrong predecessor")
        ),
    )
    monkeypatch.setattr(
        StartupSingletonRuleBinding,
        "_fast_validate",
        lambda self: self is binding,
    )
    monkeypatch.setattr(
        StartupSingletonRuleBinding,
        "_state_bytes",
        lambda self: (
            b"binding"
            if self is binding
            else pytest.fail("wrong binding")
        ),
    )
    monkeypatch.setattr(
        MissingRipResolverRuleReachabilityInventory,
        "canonical_bytes",
        lambda *_args, **_kwargs: pytest.fail("predecessor recanonicalized"),
    )
    monkeypatch.setattr(
        StartupSingletonRuleBinding,
        "canonical_bytes",
        lambda *_args, **_kwargs: pytest.fail("binding recanonicalized"),
    )
    result, publication = (
        reach._extend_startup_singleton_rule_reachability_from_validated_sources(
            binding,
            previous_state=b"previous",
            binding_state=b"binding",
        )
    )
    assert publication == result._unsigned_bytes()
    with pytest.raises(
        reach.StartupSingletonRuleReachabilityError,
        match="source bytes differ",
    ):
        reach._extend_startup_singleton_rule_reachability_from_validated_sources(
            binding,
            previous_state=b"wrong",
            binding_state=b"binding",
        )


def test_validated_binding_transport_checks_frontier_and_local_states(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous, binding, bridge = _binding_with_retained_previous(monkeypatch)
    frontier_state = b"frontier"
    binding_state = b"binding"
    object.__setattr__(bridge, "_state", frontier_state)
    object.__setattr__(
        binding,
        "_source_states",
        (frontier_state, b"glob"),
    )
    object.__setattr__(binding, "_state", binding_state)
    monkeypatch.setattr(
        StartupSingletonFrontierSessionBridge,
        "_state_bytes",
        lambda self: (
            frontier_state
            if self is bridge
            else pytest.fail("wrong frontier")
        ),
    )
    monkeypatch.setattr(
        StartupSingletonFrontierSessionBridge,
        "_fast_validate",
        lambda self: self is bridge,
    )
    monkeypatch.setattr(
        StartupSingletonRuleBinding,
        "_state_bytes",
        lambda self: (
            binding_state
            if self is binding
            else pytest.fail("wrong binding")
        ),
    )
    monkeypatch.setattr(
        StartupSingletonRuleBinding,
        "_fast_validate",
        lambda self: self is binding,
    )
    monkeypatch.setattr(
        MissingRipResolverRuleReachabilityInventory,
        "_unsigned_bytes",
        lambda self, _deadline=None: (
            b"previous"
            if self is previous
            else pytest.fail("wrong predecessor")
        ),
    )
    observed: list[tuple[object, bytes, bytes, float | None]] = []
    sentinel = object()

    def extend(
        observed_binding: object,
        *,
        previous_state: bytes,
        binding_state: bytes,
        deadline_monotonic: float | None,
    ):
        observed.append((
            observed_binding,
            previous_state,
            binding_state,
            deadline_monotonic,
        ))
        return sentinel, b"publication"

    monkeypatch.setattr(
        reach,
        "_extend_startup_singleton_rule_reachability_from_validated_sources",
        extend,
    )
    deadline = time.monotonic() + 30
    result = (
        reach._extend_startup_singleton_rule_reachability_from_validated_binding(
            binding,
            frontier_state=frontier_state,
            binding_state=binding_state,
            deadline_monotonic=deadline,
        )
    )
    assert result == (sentinel, b"publication")
    assert observed == [(binding, b"previous", binding_state, deadline)]
    with pytest.raises(
        reach.StartupSingletonRuleReachabilityError,
        match="stale or cross-spliced",
    ):
        reach._extend_startup_singleton_rule_reachability_from_validated_binding(
            binding,
            frontier_state=b"stale",
            binding_state=binding_state,
        )
    with pytest.raises(TypeError, match="exact types"):
        reach._extend_startup_singleton_rule_reachability_from_validated_binding(
            binding,
            frontier_state=frontier_state,
            binding_state=bytearray(binding_state),  # type: ignore[arg-type]
        )


def test_public_from_binding_rejects_stale_and_cross_spliced_binding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _previous, binding, bridge = _binding_with_retained_previous(monkeypatch)
    monkeypatch.setattr(
        StartupSingletonRuleBinding,
        "canonical_bytes",
        lambda self, _deadline=None: (
            _ for _ in ()
        ).throw(StartupSingletonError("stale binding")),
    )
    with pytest.raises(StartupSingletonError, match="stale binding"):
        reach.extend_startup_singleton_rule_reachability_from_binding(binding)

    monkeypatch.setattr(
        StartupSingletonRuleBinding,
        "canonical_bytes",
        lambda self, _deadline=None: b"binding",
    )
    equal_valued_census = object.__new__(MissingOperandCensus)
    object.__setattr__(
        equal_valued_census,
        "_source",
        bridge._frontier._current_census._source,
    )
    object.__setattr__(
        bridge,
        "_terminal",
        SimpleNamespace(_census=equal_valued_census),
    )
    with pytest.raises(
        reach.StartupSingletonRuleReachabilityError, match="cross-spliced"
    ):
        reach.extend_startup_singleton_rule_reachability_from_binding(binding)


def test_public_from_binding_deadline_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _previous, binding, _bridge = _binding_with_retained_previous(monkeypatch)
    with pytest.raises(
        reach.StartupSingletonRuleReachabilityError, match="deadline expired"
    ):
        reach.extend_startup_singleton_rule_reachability_from_binding(
            binding,
            deadline_monotonic=time.monotonic() - 1,
        )


def test_public_from_binding_propagates_one_absolute_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous, binding, _source = _deep_binding_with_retained_previous(monkeypatch)
    binding_observed: list[float | None] = []
    previous_observed: list[float | None] = []
    monkeypatch.setattr(
        StartupSingletonRuleBinding,
        "canonical_bytes",
        lambda self, deadline=None: binding_observed.append(deadline) or b"binding",
    )
    monkeypatch.setattr(
        MissingRipResolverRuleReachabilityInventory,
        "canonical_bytes",
        lambda self, deadline=None: (
            previous_observed.append(deadline) or b"previous"
        ),
    )
    deadline = time.monotonic() + 30
    result = reach.extend_startup_singleton_rule_reachability_from_binding(
        binding,
        deadline_monotonic=deadline,
    )
    assert result.reachable_row_count == 196_081
    assert binding_observed == [deadline, deadline]
    assert previous_observed == [deadline, deadline]
    assert result._previous is previous


def test_public_from_binding_final_validation_rejects_walk_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _previous, binding, _source = _deep_binding_with_retained_previous(monkeypatch)
    observed: list[float | None] = []

    def canonical(
        self: StartupSingletonRuleBinding,
        deadline: float | None = None,
    ) -> bytes:
        observed.append(deadline)
        if self.rule_count != 1:
            raise StartupSingletonError("binding changed during walk")
        return b"binding"

    monkeypatch.setattr(
        StartupSingletonRuleBinding,
        "canonical_bytes",
        canonical,
    )
    derive = reach._derive_components_with_capacity

    def mutate_after_walk(*args: object, **kwargs: object):
        result = derive(*args, **kwargs)
        object.__setattr__(binding, "rule_count", 2)
        return result

    monkeypatch.setattr(
        reach,
        "_derive_components_with_capacity",
        mutate_after_walk,
    )
    with pytest.raises(StartupSingletonError, match="changed during walk"):
        reach.extend_startup_singleton_rule_reachability_from_binding(binding)
    assert len(observed) == 2
