"""Hostile contracts for the G6I10P weak-zero terminal family."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import inspect
import pickle
from types import SimpleNamespace

import pytest

from src.verification import forward_edge_glob_dat_terminal as terminal
from src.verification.forward_edge_control_relocations import HeldRelocationDisposition
from src.verification.forward_edge_glob_dat_rip_slot_plan import (
    G6E_UNSUPPORTED,
    GlobDatRipSlotDisposition,
    GlobDatRipSlotPlan,
    GlobDatRootWord,
)
from src.verification.forward_edge_ordinary_plt_slot_immutability import OrdinaryPltSlotImmutabilityEvidence
from src.verification.forward_edge_ordinary_plt_slot_protection import OrdinaryPltSlotProtectionPlan
from src.verification.forward_edge_runtime_object_bijection import (
    RuntimeHeldObject,
    RuntimeObjectMap,
    RuntimeObjectSeal,
)
from src.verification.forward_edge_runtime_relocations import (
    RuntimeRelocationState,
    RuntimeRelocationWord,
)
from src.verification.forward_edge_runtime_resolver_candidates import RuntimeResolverCandidateInventory
from src.verification.forward_edge_resolver_rip_frontier_provenance import ResolverRipFrontierProvenanceInventory


ZERO_SHA256 = hashlib.sha256(bytes(8)).hexdigest()


def _set(owner: object, **values: object) -> None:
    for name, value in values.items():
        object.__setattr__(owner, name, value)


def _plan():
    policy = terminal.load_glob_dat_terminal_selector()
    inventory = object.__new__(RuntimeResolverCandidateInventory)
    _set(inventory, _root_seal=object())
    ordinary = object.__new__(OrdinaryPltSlotProtectionPlan)
    _set(ordinary, plan_sha256="a" * 64)
    words = tuple(
        terminal.GlobDatTerminalMonitorWord(
            selector, 0x70000000 + ordinal * 0x100, 0, ZERO_SHA256,
            f"{ordinal + 5:x}" * 64, 0x70000000, 0x70001000,
            "r--p", 0x549000, 0x54A000,
        )
        for ordinal, selector in enumerate(policy.selectors)
    )
    result = terminal.GlobDatTerminalMonitorPlan(
        terminal._PLAN_TOKEN, policy, inventory, ordinary,
        (policy.canonical_bytes(), b"inventory", b"ordinary", words),
    )
    return result, inventory, ordinary


def _observations(plan, phase: str, session: str = "d" * 64):
    return tuple(
        terminal.GlobDatTerminalObservation(
            ordinal, word.runtime_address, 0, word.mapping_start,
            word.mapping_end, "r--p", session, phase,
        )
        for ordinal, word in enumerate(plan.words)
    )


def _glob_source(plan, inventory):
    source = object.__new__(GlobDatRipSlotPlan)
    dispositions = []
    words = []
    for monitor in plan.words:
        selector = monitor.selector
        dispositions.append(GlobDatRipSlotDisposition(
            selector.site, "jump_indirect", selector.slot_virtual_address,
            selector.relocation_sha256,
            "relocation_symbol_not_ordinary_function", G6E_UNSUPPORTED, None,
        ))
        words.append(GlobDatRootWord(
            selector.site, "jump_indirect", selector.slot_virtual_address,
            monitor.runtime_address, selector.relocation_sha256,
            monitor.relocation_record_sha256, selector.symbol_name, 0, 2, 0,
            ZERO_SHA256, False, None, None, None, None,
            monitor.mapping_start, monitor.mapping_end, "r--p",
            monitor.declared_relro_start, monitor.declared_relro_end,
        ))
    _set(
        source, _source=SimpleNamespace(_inventory=inventory),
        dispositions=tuple(dispositions), words=tuple(words), family_count=5,
        supported_count=1, unsupported_count=4,
        independent_rules_emitted=False, target_inference_performed=False,
        plan_sha256="b" * 64,
    )
    return source


def _ordinary_evidence(ordinary_plan):
    result = object.__new__(OrdinaryPltSlotImmutabilityEvidence)
    _set(
        result, _plan=ordinary_plan, result_sha256="c" * 64,
        session_sha256="d" * 64, root_state_restored=True,
        kill_all_filter_installed_last=True,
        post_root_slot_immutability_bound=True,
    )
    return result


def test_selector_is_descriptor_held_exact_and_aslr_free() -> None:
    policy = terminal.load_glob_dat_terminal_selector()
    assert policy.policy_sha256 == terminal.POLICY_SHA256
    assert len(policy.selectors) == terminal.EXPECTED_SLOT_COUNT == 4
    assert tuple(row.site.virtual_address for row in policy.selectors) == (
        4_219_508, 4_219_556, 4_219_588, 4_219_620,
    )
    assert all(not hasattr(row, "runtime_address") for row in policy.selectors)
    assert all(row.symbol_name != "__libc_start_main" for row in policy.selectors)
    with pytest.raises(TypeError, match="loader-minted"):
        terminal.GlobDatTerminalSelectorPolicy(object(), b"{}", (), ())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(policy)


def test_glob_dat_eagerness_does_not_require_object_bind_now(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy = terminal.load_glob_dat_terminal_selector()
    held = RuntimeHeldObject(0, "/app", "a" * 64, 0x800000, "08:01", 7, 12)
    mapping = RuntimeObjectMap(
        0x500000, 0x600000, "r--p", 0, "08:01", 7, "/app"
    )
    root = object.__new__(RuntimeObjectSeal)
    _set(root, held_objects=(held,), maps=(mapping,))
    relocations = tuple(
        HeldRelocationDisposition(
            0,
            selector.slot_virtual_address,
            6,
            0x400 + ordinal * 24,
            8,
            "rela",
            "rela",
            ordinal + 1,
            0,
            f"{ordinal + 1:x}" * 64,
            selector.relocation_sha256,
            None,
            selector.symbol_name,
            0,
            2,
            None,
            False,
            True,
            "glob_dat",
            "object_eager_declared_relro",
        )
        for ordinal, selector in enumerate(policy.selectors)
    )
    runtime_rows = tuple(
        RuntimeRelocationWord(
            0,
            selector.slot_virtual_address,
            selector.slot_virtual_address,
            8,
            selector.relocation_sha256,
            "glob_dat",
            0,
            0,
            ZERO_SHA256,
            False,
            None,
            None,
            None,
            None,
            None,
        )
        for selector in policy.selectors
    )
    runtime = object.__new__(RuntimeRelocationState)
    _set(
        runtime,
        _inputs=SimpleNamespace(
            runtime_seal=root,
            disposition=SimpleNamespace(
                relocations=relocations,
                objects=(
                    SimpleNamespace(
                        object_index=0,
                        declared_relro_start=0x549000,
                        declared_relro_end=0x54A000,
                    ),
                ),
            ),
        ),
        relocations=runtime_rows,
        load_biases=((0, 0),),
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
    ordinary = object.__new__(OrdinaryPltSlotProtectionPlan)
    _set(
        ordinary,
        _source=SimpleNamespace(_source=SimpleNamespace(_source=inventory)),
        live_page_protection_observed=False,
        post_root_slot_immutability_bound=False,
        spans=(),
    )
    monkeypatch.setattr(
        RuntimeResolverCandidateInventory,
        "canonical_bytes",
        lambda self: b"inventory",
    )
    monkeypatch.setattr(
        OrdinaryPltSlotProtectionPlan,
        "canonical_bytes",
        lambda self: b"ordinary",
    )

    _policy, _inventory, _ordinary, words = terminal._derive_words(
        policy, inventory, ordinary, validate_sources=True
    )

    assert len(words) == terminal.EXPECTED_SLOT_COUNT
    assert all(row.expected_value == 0 for row in words)


def test_monitor_plan_is_zero_capable_and_factory_minted() -> None:
    plan, _inventory, _ordinary = _plan()
    assert plan._fast_validate()
    assert plan.slot_count == 4
    assert all(word.expected_value == 0 for word in plan.words)
    assert all(word.pre_permissions == "r--p" for word in plan.words)
    assert plan.independent_rules_emitted is False
    assert plan.target_inference_performed is False
    assert plan.non_authoritative is True
    with pytest.raises(TypeError, match="factory-minted"):
        terminal.GlobDatTerminalMonitorPlan(object(), object(), object(), object(), ())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(plan)


def test_terminal_binding_emits_typed_zero_dispositions_not_rules(monkeypatch) -> None:
    plan, inventory, ordinary_plan = _plan()
    source = _glob_source(plan, inventory)
    ordinary = _ordinary_evidence(ordinary_plan)
    monkeypatch.setattr(terminal, "_complete_maps_prove_zero_unmapped", lambda root: True)
    result = terminal._bind_validated(
        plan, source, ordinary, monitored_slot_count=4,
        pre_observations=_observations(plan, "pre"),
        post_observations=_observations(plan, "post_kill_all"),
        source_states=(b"plan", b"glob", b"ordinary"),
    )
    assert result._fast_validate()
    assert all(row.outcome == terminal.BOUND_TERMINAL_ZERO for row in result.dispositions)
    assert all(row.instruction_reachability_status == "unknown" for row in result.dispositions)
    assert all(row.instruction_reachable is False for row in result.dispositions)
    assert all(row.executable_successor_count == 0 for row in result.dispositions)
    assert all(row.instruction_unreachable is False for row in result.dispositions)
    assert all(row.indirect_rule_emitted is False for row in result.dispositions)
    assert result.independent_rules_emitted is False
    assert result.post_root_read_only_map_contains_pre_span is True
    assert result.selected_instructions_reachable is False
    assert result.selected_instructions_unreachable is False
    assert result.verifier_authority is False
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)


def test_zero_or_session_splice_fails_closed(monkeypatch) -> None:
    plan, inventory, ordinary_plan = _plan()
    source = _glob_source(plan, inventory)
    ordinary = _ordinary_evidence(ordinary_plan)
    monkeypatch.setattr(terminal, "_complete_maps_prove_zero_unmapped", lambda root: True)
    wrong = list(_observations(plan, "pre"))
    first = wrong[0]
    wrong[0] = terminal.GlobDatTerminalObservation(
        first.ordinal, first.runtime_address, 1, first.mapping_start,
        first.mapping_end, first.permissions, first.session_sha256, first.phase,
    )
    with pytest.raises(terminal.GlobDatTerminalError, match="malformed"):
        terminal._bind_validated(
            plan, source, ordinary, monitored_slot_count=4,
            pre_observations=tuple(wrong),
            post_observations=_observations(plan, "post_kill_all"),
            source_states=(b"plan", b"glob", b"ordinary"),
        )
    with pytest.raises(terminal.GlobDatTerminalError, match="differs from its plan"):
        terminal._bind_validated(
            plan, source, ordinary, monitored_slot_count=4,
            pre_observations=_observations(plan, "pre", "e" * 64),
            post_observations=_observations(plan, "post_kill_all"),
            source_states=(b"plan", b"glob", b"ordinary"),
        )

    crossed = _glob_source(plan, inventory)
    _set(
        crossed,
        words=(
            replace(
                crossed.words[0],
                slot_runtime_address=crossed.words[0].slot_runtime_address + 8,
            ),
            *crossed.words[1:],
        ),
    )
    with pytest.raises(terminal.GlobDatTerminalError, match="differs"):
        terminal._bind_validated(
            plan, crossed, ordinary, monitored_slot_count=4,
            pre_observations=_observations(plan, "pre"),
            post_observations=_observations(plan, "post_kill_all"),
            source_states=(b"plan", b"glob", b"ordinary"),
        )


def test_caller_boolean_cannot_grant_zero_map_authority(monkeypatch) -> None:
    assert "executable_zero_unmapped" not in inspect.signature(
        terminal.bind_glob_dat_terminal_session_bridge
    ).parameters
    assert "executable_zero_unmapped" not in inspect.signature(
        terminal._bind_from_validated_sources
    ).parameters
    policy = terminal.load_glob_dat_terminal_selector()
    inventory = object.__new__(RuntimeResolverCandidateInventory)
    _set(inventory, _root_seal=object())
    ordinary = object.__new__(OrdinaryPltSlotProtectionPlan)
    monkeypatch.setattr(terminal, "_complete_maps_prove_zero_unmapped", lambda root: False)
    with pytest.raises(terminal.GlobDatTerminalError, match="do not prove address zero"):
        terminal.bind_glob_dat_terminal_monitor_plan(policy, inventory, ordinary)


def test_frontier_session_bridge_binds_exact_census_identity(monkeypatch) -> None:
    census = object()
    session = object.__new__(terminal.GlobDatTerminalSessionBridge)
    _set(
        session,
        _census=census,
        session_sha256="d" * 64,
        root_identity=(1, 2, 3, 4),
    )
    frontier = object.__new__(ResolverRipFrontierProvenanceInventory)
    _set(frontier, _current_census=census)
    monkeypatch.setattr(
        terminal.GlobDatTerminalSessionBridge,
        "canonical_bytes",
        lambda self, _deadline=None: b"terminal",
    )
    monkeypatch.setattr(
        ResolverRipFrontierProvenanceInventory,
        "canonical_bytes",
        lambda self, _deadline=None: b"frontier",
    )
    bridge = terminal.bind_glob_dat_frontier_session_bridge(session, frontier)
    assert bridge._fast_validate()
    assert bridge._terminal is session
    assert bridge._frontier is frontier
    with pytest.raises(TypeError, match="factory-minted"):
        terminal.GlobDatFrontierSessionBridge(object(), session, frontier, ())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(bridge)
    _set(frontier, _current_census=object())
    assert bridge._fast_validate() is False
    with pytest.raises(terminal.GlobDatTerminalError, match="cross-spliced"):
        bridge.canonical_bytes()
