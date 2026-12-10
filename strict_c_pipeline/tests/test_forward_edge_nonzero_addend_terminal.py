"""Hostile contracts for the G6I10N selector and terminal evidence."""

from __future__ import annotations

import hashlib
import pickle
from types import SimpleNamespace

import pytest

from src.verification import forward_edge_nonzero_addend_terminal as terminal
from src.verification import (
    forward_edge_nonzero_addend_terminal_immutability as immutability,
)
from src.verification import forward_edge_nonzero_addend_session_bridge as session_bridge
from src.verification.forward_edge_control_relocations import (
    HeldRelocationDisposition,
)
from src.verification.forward_edge_missing_operand_census import MissingOperandCensus
from src.verification.forward_edge_resolver_rip_frontier_provenance import (
    ResolverRipFrontierProvenanceInventory,
)
from src.verification.forward_edge_nonzero_addend_rip_slot_plan import (
    NonzeroAddendRipSlotMonitorPlan,
    NonzeroAddendRipSlotMonitorWord,
)
from src.verification.forward_edge_ordinary_plt_slot_immutability import (
    OrdinaryPltSlotImmutabilityEvidence,
)
from src.verification.forward_edge_ordinary_plt_slot_protection import (
    OrdinaryPltSlotProtectionPlan,
)
from src.verification.forward_edge_runtime_object_bijection import (
    RuntimeHeldObject,
    RuntimeObjectMap,
    RuntimeObjectSeal,
)
from src.verification.forward_edge_runtime_relocations import (
    RuntimeRelocationState,
    RuntimeRelocationWord,
)
from src.verification.forward_edge_runtime_resolver_candidates import (
    RuntimeResolverCandidateInventory,
)


def _set(owner: object, **values: object) -> None:
    for name, value in values.items():
        object.__setattr__(owner, name, value)


def _fixture(monkeypatch: pytest.MonkeyPatch):
    policy = terminal.load_nonzero_addend_terminal_selector()
    biases = {0: 0x400000, 1: 0x700000000000, 3: 0x710000000000}
    held = RuntimeHeldObject(3, "/fixture/libc.so.6", "3" * 64, 4096, "00:03", 3, 13)
    addresses = [
        biases[row.site.object_index] + row.slot_virtual_address
        for row in policy.selectors
    ]
    map_start = min(addresses) & ~4095
    mapping = RuntimeObjectMap(
        map_start,
        (max(addresses) & ~4095) + 4096,
        "r--p",
        0,
        held.device,
        held.inode,
        held.canonical_path,
    )
    root = object.__new__(RuntimeObjectSeal)
    _set(
        root,
        held_objects=(held,),
        maps=(mapping,),
        snapshot_only=True,
    )

    relocation_rows = []
    runtime_rows = []
    for selector in policy.selectors:
        relocation = object.__new__(HeldRelocationDisposition)
        _set(
            relocation,
            object_index=selector.site.object_index,
            destination=selector.slot_virtual_address,
            relocation_sha256=selector.relocation_sha256,
            record_sha256=selector.relocation_record_sha256,
            addend=selector.relocation_addend,
            symbol_name=selector.symbol_name,
            symbol_version_name=selector.symbol_version_name,
        )
        relocation_rows.append(relocation)
        value = biases[selector.target.object_index] + selector.target.virtual_address
        runtime_row = object.__new__(RuntimeRelocationWord)
        _set(
            runtime_row,
            object_index=selector.site.object_index,
            destination=selector.slot_virtual_address,
            relocation_sha256=selector.relocation_sha256,
            target_object_index=selector.target.object_index,
            target_virtual_address=selector.target.virtual_address,
            target_file_offset=selector.target_file_offset,
            target_window_size=selector.target_window_size,
            target_window_sha256=selector.target_window_sha256,
            runtime_address=(
                biases[selector.site.object_index]
                + selector.slot_virtual_address
            ),
            runtime_value=value,
            value_sha256=hashlib.sha256(value.to_bytes(8, "little")).hexdigest(),
        )
        runtime_rows.append(runtime_row)
    summary = SimpleNamespace(
        object_index=3,
        declared_relro_start=policy.selectors[0].declared_relro_start,
        declared_relro_end=policy.selectors[0].declared_relro_end,
    )
    manifest = SimpleNamespace(
        relocations=tuple(relocation_rows),
        objects=(summary,),
    )
    runtime = object.__new__(RuntimeRelocationState)
    _set(
        runtime,
        _inputs=SimpleNamespace(runtime_seal=root, disposition=manifest),
        relocations=tuple(runtime_rows),
        load_biases=tuple(sorted(biases.items())),
    )
    inventory = object.__new__(RuntimeResolverCandidateInventory)
    _set(
        inventory,
        _runtime=runtime,
        _root_seal=root,
        root_stopped_control_values_bound=True,
        resolver_causality_bound=False,
        slot_immutability_bound=False,
    )
    monkeypatch.setattr(
        RuntimeResolverCandidateInventory,
        "canonical_bytes",
        lambda self, _deadline=None: (
            b"current-g6h" if self is inventory else pytest.fail("wrong inventory")
        ),
    )
    monkeypatch.setattr(
        RuntimeResolverCandidateInventory,
        "_canonical_bytes_without_source_revalidation",
        lambda self, _deadline=None: (
            b"current-g6h" if self is inventory else pytest.fail("wrong inventory")
        ),
    )
    ordinary_plan = object.__new__(OrdinaryPltSlotProtectionPlan)
    _set(
        ordinary_plan,
        _source=SimpleNamespace(_source=SimpleNamespace(_source=inventory)),
        spans=(),
        live_page_protection_observed=False,
        post_root_slot_immutability_bound=False,
        plan_sha256="a" * 64,
    )
    monkeypatch.setattr(
        OrdinaryPltSlotProtectionPlan,
        "canonical_bytes",
        lambda self: (
            b"ordinary-plan"
            if self is ordinary_plan
            else pytest.fail("wrong ordinary plan")
        ),
    )
    return policy, inventory, ordinary_plan


def _source_and_ordinary(
    monkeypatch: pytest.MonkeyPatch,
    plan: terminal.NonzeroAddendTerminalMonitorPlan,
):
    source = object.__new__(NonzeroAddendRipSlotMonitorPlan)
    source_words = tuple(
        NonzeroAddendRipSlotMonitorWord(
            word.selector.site,
            word.selector.terminator,
            word.selector.slot_virtual_address,
            word.runtime_address,
            word.selector.relocation_sha256,
            word.selector.relocation_record_sha256,
            word.selector.relocation_addend,
            word.selector.symbol_name,
            word.selector.symbol_version_name,
            word.expected_value,
            word.expected_value_sha256,
            word.selector.target,
            word.selector.target_file_offset,
            word.selector.target_window_size,
            word.selector.target_window_sha256,
            word.mapping_start,
            word.mapping_end,
            word.pre_permissions,
            word.selector.declared_relro_start,
            word.selector.declared_relro_end,
        )
        for word in plan.words
    )
    _set(
        source,
        _inventory=plan._inventory,
        words=source_words,
        selected_site_count=8,
        plan_sha256="b" * 64,
        terminal_pre_revalidation_observed=False,
        terminal_post_revalidation_observed=False,
        post_root_slot_immutability_bound=False,
        independent_rules_emitted=False,
        target_inference_performed=False,
    )
    monkeypatch.setattr(
        NonzeroAddendRipSlotMonitorPlan,
        "canonical_bytes",
        lambda self, _deadline=None: (
            b"current-g6i10m" if self is source else pytest.fail("wrong source")
        ),
    )
    monkeypatch.setattr(
        NonzeroAddendRipSlotMonitorPlan,
        "_state_bytes",
        lambda self, _deadline=None: (
            b"current-g6i10m" if self is source else pytest.fail("wrong source")
        ),
    )
    ordinary = object.__new__(OrdinaryPltSlotImmutabilityEvidence)
    _set(
        ordinary,
        _plan=plan._ordinary_plan,
        result_sha256="c" * 64,
        session_sha256="d" * 64,
        root_state_restored=True,
        kill_all_filter_installed_last=True,
        post_root_slot_immutability_bound=True,
        root_tid=11,
        root_rip=12,
        root_rsp=13,
        root_ssp=14,
    )
    ordinary_payload = {"ordinary": "immutability"}
    monkeypatch.setattr(
        OrdinaryPltSlotImmutabilityEvidence,
        "_payload",
        lambda self, *, include_digest: (
            ordinary_payload
            if self is ordinary and include_digest
            else pytest.fail("wrong ordinary evidence payload")
        ),
    )
    ordinary_state = immutability.ordinary_module._canonical(ordinary_payload)
    monkeypatch.setattr(
        OrdinaryPltSlotImmutabilityEvidence,
        "canonical_bytes",
        lambda self: (
            ordinary_state
            if self is ordinary
            else pytest.fail("wrong ordinary evidence")
        ),
    )
    return source, ordinary


def _session_census(
    monkeypatch: pytest.MonkeyPatch,
    inventory: RuntimeResolverCandidateInventory,
) -> MissingOperandCensus:
    retained_a = object.__new__(RuntimeResolverCandidateInventory)
    terminal_a = SimpleNamespace(_plan=SimpleNamespace(_inventory=retained_a))
    boundary = SimpleNamespace(
        _root_seal=inventory._root_seal,
        _plan=SimpleNamespace(
            _source=SimpleNamespace(_source=terminal_a),
        ),
    )
    causality = SimpleNamespace(
        _boundary=boundary,
        _runtime_resolver_inventory=inventory,
        tracee_pid=11,
        root_entry_runtime_address=12,
        root_rsp=13,
        root_ssp=14,
    )
    resolver = SimpleNamespace(
        _binding=SimpleNamespace(_source=causality),
    )
    census = object.__new__(MissingOperandCensus)
    _set(census, _source=SimpleNamespace(_inventory=resolver))
    monkeypatch.setattr(
        MissingOperandCensus,
        "canonical_bytes",
        lambda self, _deadline=None: (
            b"session-census"
            if self is census
            else pytest.fail("wrong census")
        ),
    )
    return census


def _observations(
    plan: terminal.NonzeroAddendTerminalMonitorPlan,
    session: str,
    phase: str,
) -> tuple[immutability.NonzeroAddendTerminalObservation, ...]:
    return tuple(
        immutability.NonzeroAddendTerminalObservation(
            ordinal,
            word.runtime_address,
            word.expected_value,
            word.mapping_start,
            word.mapping_end,
            word.pre_permissions,
            session,
            phase,
        )
        for ordinal, word in enumerate(plan.words)
    )


def test_selector_is_exact_descriptor_held_and_aslr_free() -> None:
    policy = terminal.load_nonzero_addend_terminal_selector()

    assert policy.policy_sha256 == terminal.POLICY_SHA256
    assert policy.source_plan_sha256 == terminal.SOURCE_PLAN_SHA256
    assert len(policy.selectors) == 8
    assert all(not hasattr(row, "runtime_address") for row in policy.selectors)
    assert all(not hasattr(row, "runtime_value") for row in policy.selectors)
    with pytest.raises(TypeError, match="loader-minted"):
        terminal.NonzeroAddendTerminalSelectorPolicy(  # type: ignore[arg-type]
            object(), b"{}", ()
        )
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(policy)


def test_current_root_remint_binds_eight_read_only_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy, inventory, ordinary_plan = _fixture(monkeypatch)

    result = terminal.bind_nonzero_addend_terminal_monitor_plan(
        policy,
        inventory,
        ordinary_plan,
    )

    assert result._policy is policy
    assert result._inventory is inventory
    assert result._ordinary_plan is ordinary_plan
    assert result.slot_count == 8
    assert result.extra_mprotect_call_count == 0
    assert all(row.pre_permissions == "r--p" for row in result.words)
    assert result.terminal_pre_revalidation_observed is False
    assert result.terminal_post_revalidation_observed is False
    assert result.post_root_slot_immutability_bound is False
    assert result.independent_rules_emitted is False
    assert result.canonical_bytes()
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)


def test_current_root_remint_rejects_value_and_authority_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy, inventory, ordinary_plan = _fixture(monkeypatch)
    object.__setattr__(
        inventory._runtime.relocations[0],
        "runtime_value",
        inventory._runtime.relocations[0].runtime_value + 1,
    )
    with pytest.raises(terminal.NonzeroAddendTerminalError, match="value differs"):
        terminal.bind_nonzero_addend_terminal_monitor_plan(
            policy,
            inventory,
            ordinary_plan,
        )

    policy, inventory, ordinary_plan = _fixture(monkeypatch)
    result = terminal.bind_nonzero_addend_terminal_monitor_plan(
        policy,
        inventory,
        ordinary_plan,
    )
    object.__setattr__(result, "verifier_authority", True)
    assert result._fast_validate() is False


def test_terminal_evidence_joins_current_g6i10m_and_post_kill_all_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy, inventory, ordinary_plan = _fixture(monkeypatch)
    plan = terminal.bind_nonzero_addend_terminal_monitor_plan(
        policy,
        inventory,
        ordinary_plan,
    )
    source, ordinary = _source_and_ordinary(monkeypatch, plan)
    pre = _observations(plan, ordinary.session_sha256, "pre")
    post = _observations(plan, ordinary.session_sha256, "post_kill_all")

    result = immutability.bind_nonzero_addend_terminal_immutability(
        plan,
        source,
        ordinary,
        monitored_slot_count=8,
        pre_observations=pre,
        post_observations=post,
    )

    assert result._plan is plan
    assert result._source is source
    assert result._ordinary is ordinary
    assert result.terminal_pre_revalidation_observed is True
    assert result.terminal_post_revalidation_observed is True
    assert result.post_root_slot_immutability_bound is True
    assert result.independent_rules_emitted is False
    assert result.natural_history_bound is False
    assert result.complete_decoder_graph is False
    assert result.verifier_authority is False
    assert result.canonical_bytes()

    validated = immutability._bind_from_validated_sources(
        plan,
        source,
        ordinary,
        monitored_slot_count=8,
        pre_observations=pre,
        post_observations=post,
        plan_state=plan._state_bytes(),
        source_state=source._state_bytes(),
        ordinary_state=ordinary.canonical_bytes(),
    )
    assert validated.post_root_slot_immutability_bound is True
    with pytest.raises(
        immutability.NonzeroAddendTerminalImmutabilityError,
        match="source bytes differ",
    ):
        immutability._bind_from_validated_sources(
            plan,
            source,
            ordinary,
            monitored_slot_count=8,
            pre_observations=pre,
            post_observations=post,
            plan_state=b"wrong",
            source_state=source._state_bytes(),
            ordinary_state=ordinary.canonical_bytes(),
        )
    with pytest.raises(
        immutability.NonzeroAddendTerminalImmutabilityError,
        match="source bytes differ",
    ):
        immutability._bind_from_validated_sources(
            plan,
            source,
            ordinary,
            monitored_slot_count=8,
            pre_observations=pre,
            post_observations=post,
            plan_state=plan._state_bytes(),
            source_state=source._state_bytes(),
            ordinary_state=b"forged",
        )


def test_terminal_evidence_rejects_prelabelled_post_and_spliced_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy, inventory, ordinary_plan = _fixture(monkeypatch)
    plan = terminal.bind_nonzero_addend_terminal_monitor_plan(
        policy,
        inventory,
        ordinary_plan,
    )
    source, ordinary = _source_and_ordinary(monkeypatch, plan)
    pre = _observations(plan, ordinary.session_sha256, "pre")
    wrong_post = _observations(plan, ordinary.session_sha256, "pre")
    with pytest.raises(
        immutability.NonzeroAddendTerminalImmutabilityError,
        match="differs from its plan",
    ):
        immutability.bind_nonzero_addend_terminal_immutability(
            plan,
            source,
            ordinary,
            monitored_slot_count=8,
            pre_observations=pre,
            post_observations=wrong_post,
        )

    object.__setattr__(source, "_inventory", object())
    with pytest.raises(
        immutability.NonzeroAddendTerminalImmutabilityError,
        match="G6I10M lineage",
    ):
        immutability.bind_nonzero_addend_terminal_immutability(
            plan,
            source,
            ordinary,
            monitored_slot_count=8,
            pre_observations=pre,
            post_observations=_observations(
                plan,
                ordinary.session_sha256,
                "post_kill_all",
            ),
        )


def test_session_bridges_pin_census_root_session_and_frontier_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy, inventory, ordinary_plan = _fixture(monkeypatch)
    monitor = terminal.bind_nonzero_addend_terminal_monitor_plan(
        policy,
        inventory,
        ordinary_plan,
    )
    _source, ordinary = _source_and_ordinary(monkeypatch, monitor)
    census = _session_census(monkeypatch, inventory)
    pre = _observations(monitor, ordinary.session_sha256, "pre")
    post = _observations(monitor, ordinary.session_sha256, "post_kill_all")

    held = session_bridge.bind_nonzero_addend_terminal_session_bridge(
        census,
        monitor,
        ordinary,
        pre,
        post,
    )

    frontier = object.__new__(ResolverRipFrontierProvenanceInventory)
    _set(frontier, _current_census=census)
    monkeypatch.setattr(
        ResolverRipFrontierProvenanceInventory,
        "canonical_bytes",
        lambda self, _deadline=None: (
            b"frontier" if self is frontier else pytest.fail("wrong frontier")
        ),
    )
    joined = session_bridge.bind_nonzero_addend_frontier_session_bridge(
        held,
        frontier,
    )

    assert held._inventory is inventory
    assert held.root_identity == (11, 12, 13, 14)
    assert held.verifier_authority is False
    assert joined._frontier is frontier
    assert joined.canonical_bytes()
    assert held._fast_validate() is True
    assert joined._fast_validate() is True
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(joined)

    object.__setattr__(held, "_source_states", ())
    object.__setattr__(joined, "_source_states", ())
    assert held._fast_validate() is False
    assert joined._fast_validate() is False


def test_session_bridge_rejects_equal_bytes_splice_root_and_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy, inventory, ordinary_plan = _fixture(monkeypatch)
    monitor = terminal.bind_nonzero_addend_terminal_monitor_plan(
        policy,
        inventory,
        ordinary_plan,
    )
    _source, ordinary = _source_and_ordinary(monkeypatch, monitor)
    census = _session_census(monkeypatch, inventory)
    pre = _observations(monitor, ordinary.session_sha256, "pre")
    post = _observations(monitor, ordinary.session_sha256, "post_kill_all")
    held = session_bridge.bind_nonzero_addend_terminal_session_bridge(
        census,
        monitor,
        ordinary,
        pre,
        post,
    )

    clone = object.__new__(MissingOperandCensus)
    _set(clone, _source=census._source)
    monkeypatch.setattr(
        MissingOperandCensus,
        "canonical_bytes",
        lambda self, _deadline=None: b"session-census",
    )
    wrong_frontier = object.__new__(ResolverRipFrontierProvenanceInventory)
    _set(wrong_frontier, _current_census=clone)
    with pytest.raises(
        session_bridge.NonzeroAddendSessionBridgeError,
        match="G6I10K identity",
    ):
        session_bridge.bind_nonzero_addend_frontier_session_bridge(
            held,
            wrong_frontier,
        )

    causality = census._source._inventory._binding._source
    alternate_inventory = object.__new__(RuntimeResolverCandidateInventory)
    _set(alternate_inventory, _root_seal=inventory._root_seal)
    causality._runtime_resolver_inventory = alternate_inventory
    with pytest.raises(
        session_bridge.NonzeroAddendSessionBridgeError,
        match="cross-spliced",
    ):
        held.canonical_bytes()
    causality._runtime_resolver_inventory = inventory

    boundary = causality._boundary
    original_root = boundary._root_seal
    boundary._root_seal = object()
    with pytest.raises(
        session_bridge.NonzeroAddendSessionBridgeError,
        match="cross-spliced",
    ):
        held.canonical_bytes()
    boundary._root_seal = original_root

    object.__setattr__(pre[0], "expected_value", pre[0].expected_value + 1)
    with pytest.raises(
        session_bridge.NonzeroAddendSessionBridgeError,
        match="stale|lineage",
    ):
        held.canonical_bytes()
