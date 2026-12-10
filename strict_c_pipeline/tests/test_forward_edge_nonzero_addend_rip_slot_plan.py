"""Hostile contracts for the G6I10M terminal-slot monitor plan."""

from __future__ import annotations

import hashlib
import pickle
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

from src.verification import forward_edge_nonzero_addend_rip_slot_plan as plan
from src.verification import forward_edge_nonzero_addend_session_bridge as bridge_module
from src.verification import forward_edge_glob_dat_terminal as glob_bridge_module
from src.verification import forward_edge_startup_singleton_rule as startup_bridge_module
from src.verification import forward_edge_ordinary_plt_slot_immutability as ordinary_module
from src.verification.forward_edge_control_relocations import (
    HeldRelocationDisposition,
)
from src.verification.forward_edge_missing_operand_census import MissingOperandCensus
from src.verification.forward_edge_nonzero_addend_terminal import (
    NonzeroAddendTerminalMonitorPlan,
)
from src.verification.forward_edge_nonzero_addend_terminal_immutability import (
    NonzeroAddendTerminalObservation,
)
from src.verification.forward_edge_ordinary_plt_slot_immutability import (
    OrdinaryPltSlotImmutabilityEvidence,
)
from src.verification.forward_edge_live_decoder import ObjectRelativeLocation
from src.verification.forward_edge_pre_root_indirect import ExactIndirectOperand
from src.verification.forward_edge_resolver_rip_frontier_provenance import (
    NEWLY_REACHED,
    RETAINED_ABSENT,
    RETAINED_OBSERVED,
    ResolverRipFrontierDisposition,
    ResolverRipFrontierProvenanceInventory,
    ResolverRipSlotGroup,
)
from src.verification.forward_edge_runtime_object_bijection import (
    RuntimeHeldObject,
    RuntimeObjectMap,
)
from src.verification.forward_edge_runtime_relocations import (
    RuntimeRelocationState,
    RuntimeRelocationWord,
)
from src.verification.forward_edge_runtime_resolver_candidates import (
    RuntimeResolverCandidateInventory,
)


def _operand(site: int, slot: int) -> ExactIndirectOperand:
    return ExactIndirectOperand(
        "jump_indirect",
        "memory",
        None,
        None,
        None,
        1,
        slot - site - 6,
        True,
        6,
    )


def _frontier_row(
    object_index: int,
    site: int,
    slot: int,
    kind: str,
) -> ResolverRipFrontierDisposition:
    return ResolverRipFrontierDisposition(
        ObjectRelativeLocation(object_index, site),
        "jump_indirect",
        _operand(site, slot),
        slot,
        kind,
        (
            (ObjectRelativeLocation(object_index, 0x9000),)
            if kind == RETAINED_OBSERVED
            else ()
        ),
        (7,) if kind == RETAINED_OBSERVED else (),
    )


def _inputs(monkeypatch: pytest.MonkeyPatch):
    for name, value in {
        "EXPECTED_UNRESOLVED_SITE_COUNT": 3,
        "EXPECTED_SELECTED_SITE_COUNT": 1,
        "EXPECTED_UNSELECTED_SITE_COUNT": 2,
        "EXPECTED_UNRESOLVED_UNIQUE_SLOT_COUNT": 3,
        "EXPECTED_SELECTED_UNIQUE_SLOT_COUNT": 1,
        "EXPECTED_UNRESOLVED_SHARED_GROUP_COUNT": 1,
        "EXPECTED_FRONTIER_SLOT_COUNT": 3,
        "EXPECTED_FRONTIER_SHARED_SLOT_COUNT": 1,
        "EXPECTED_FRONTIER_MIXED_SLOT_COUNT": 1,
    }.items():
        monkeypatch.setattr(plan, name, value)

    selected = _frontier_row(3, 0x1000, 0x2000, RETAINED_ABSENT)
    absent = _frontier_row(0, 0x1100, 0x3000, RETAINED_ABSENT)
    new = _frontier_row(0, 0x1200, 0x3100, NEWLY_REACHED)
    observed = _frontier_row(0, 0x1300, 0x3000, RETAINED_OBSERVED)
    groups = (
        ResolverRipSlotGroup(
            0,
            0x3000,
            (absent.site, observed.site),
            tuple(sorted((RETAINED_ABSENT, RETAINED_OBSERVED))),
            2,
            True,
        ),
        ResolverRipSlotGroup(
            0,
            0x3100,
            (new.site,),
            (NEWLY_REACHED,),
            1,
            False,
        ),
        ResolverRipSlotGroup(
            3,
            0x2000,
            (selected.site,),
            (RETAINED_ABSENT,),
            1,
            False,
        ),
    )

    frontier = object.__new__(ResolverRipFrontierProvenanceInventory)
    for name, value in {
        "dispositions": (absent, new, observed, selected),
        "slot_groups": groups,
        "shared_slot_count": 1,
        "mixed_provenance_slot_count": 1,
        "inventory_sha256": "1" * 64,
    }.items():
        object.__setattr__(frontier, name, value)

    relocation = HeldRelocationDisposition(
        object_index=3,
        destination=0x2000,
        kind=7,
        record_file_offset=0x400,
        width=8,
        encoding="rela",
        source_table="jmprel",
        symbol_index=4,
        addend=9,
        record_sha256="2" * 64,
        relocation_sha256="3" * 64,
        relr_bit_index=None,
        symbol_name="target_fn",
        symbol_kind=2,
        symbol_bind=1,
        symbol_version_name="GLIBC_2.2.5",
        object_bind_now=False,
        in_declared_gnu_relro=True,
        control_class="jump_slot",
        disposition="object_lazy_declared_relro",
    )
    unsupported = HeldRelocationDisposition(
        object_index=0,
        destination=0x3000,
        kind=7,
        record_file_offset=0x500,
        width=8,
        encoding="rela",
        source_table="jmprel",
        symbol_index=5,
        addend=0,
        record_sha256="8" * 64,
        relocation_sha256="9" * 64,
        relr_bit_index=None,
        symbol_name="lazy_fn",
        symbol_kind=2,
        symbol_bind=1,
        symbol_version_name=None,
        object_bind_now=False,
        in_declared_gnu_relro=False,
        control_class="jump_slot",
        disposition="object_lazy_writable",
    )
    runtime_address = 0x70002000
    runtime_value = 0x70005000
    raw_value = runtime_value.to_bytes(8, "little")
    runtime_row = RuntimeRelocationWord(
        object_index=3,
        destination=0x2000,
        runtime_address=runtime_address,
        width=8,
        relocation_sha256=relocation.relocation_sha256,
        control_class="jump_slot",
        symbol_kind=2,
        runtime_value=runtime_value,
        value_sha256=hashlib.sha256(raw_value).hexdigest(),
        control_target_required=True,
        target_object_index=3,
        target_virtual_address=0x5000,
        target_file_offset=0x5000,
        target_window_size=16,
        target_window_sha256="4" * 64,
    )
    held = RuntimeHeldObject(
        object_index=3,
        canonical_path="/lib/libc.so.6",
        sha256="5" * 64,
        size=0x100000,
        device="08:01",
        inode=7,
        descriptor_number=12,
    )
    root_map = RuntimeObjectMap(
        start=0x70000000,
        end=0x70004000,
        permissions="r--p",
        file_offset=0,
        device=held.device,
        inode=held.inode,
        path=held.canonical_path,
    )
    root = SimpleNamespace(held_objects=(held,), maps=(root_map,))
    manifest = SimpleNamespace(
        relocations=(unsupported, relocation),
        objects=(SimpleNamespace(
            object_index=3,
            declared_relro_start=0x1F00,
            declared_relro_end=0x3000,
        ),),
    )
    runtime = object.__new__(RuntimeRelocationState)
    for name, value in {
        "_inputs": SimpleNamespace(
            runtime_seal=root,
            disposition=manifest,
        ),
        "relocations": (runtime_row,),
        "load_biases": ((0, 0x60000000), (3, 0x70000000)),
        "runtime_state_bound": True,
        "runtime_control_targets_bound": True,
        "root_observations_equal": True,
        "complete_decoder_graph": False,
    }.items():
        object.__setattr__(runtime, name, value)

    inventory = object.__new__(RuntimeResolverCandidateInventory)
    for name, value in {
        "_runtime": runtime,
        "_root_seal": root,
        "root_stopped_control_values_bound": True,
        "resolver_causality_bound": False,
        "slot_immutability_bound": False,
        "non_authoritative": True,
        "runtime_relocation_state_sha256": "6" * 64,
        "runtime_object_seal_sha256": "7" * 64,
    }.items():
        object.__setattr__(inventory, name, value)

    terminal = SimpleNamespace(_plan=SimpleNamespace(_inventory=inventory))
    resolver = SimpleNamespace(
        _binding=SimpleNamespace(
            _source=SimpleNamespace(
                _boundary=SimpleNamespace(
                    _plan=SimpleNamespace(
                        _source=SimpleNamespace(_source=terminal)
                    )
                )
            )
        )
    )
    object.__setattr__(
        frontier,
        "_current_census",
        SimpleNamespace(_source=SimpleNamespace(_inventory=resolver)),
    )
    monkeypatch.setattr(
        ResolverRipFrontierProvenanceInventory,
        "canonical_bytes",
        lambda self, _deadline=None: b"frontier",
    )
    monkeypatch.setattr(
        ResolverRipFrontierProvenanceInventory,
        "_state_bytes",
        lambda self, _deadline=None: b"frontier",
    )
    monkeypatch.setattr(
        RuntimeResolverCandidateInventory,
        "canonical_bytes",
        lambda self, _deadline=None: b"inventory",
    )
    monkeypatch.setattr(
        RuntimeResolverCandidateInventory,
        "_canonical_bytes_without_source_revalidation",
        lambda self, _deadline=None: b"inventory",
    )
    return frontier, inventory, relocation, root_map


def test_plan_classifies_every_unresolved_site_and_retains_exact_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frontier, inventory, _relocation, _root_map = _inputs(monkeypatch)

    result = plan.bind_nonzero_addend_rip_slot_monitor_plan(
        frontier,
        inventory,
    )

    assert result.unresolved_site_count == 3
    assert result.selected_site_count == 1
    assert result.relocation_present_unsupported_site_count == 1
    assert result.relocation_absent_site_count == 1
    assert result.unresolved_unique_slot_count == 3
    assert result.unresolved_shared_group_count == 1
    assert tuple(row.outcome for row in result.dispositions) == (
        plan.RELOCATION_PRESENT_UNSUPPORTED,
        plan.RELOCATION_ABSENT,
        plan.SUPPORTED_NONZERO_ADDEND_JUMP_SLOT,
    )
    assert result.dispositions[0].frontier_group_mixed_provenance is True
    assert result.words[0].target == ObjectRelativeLocation(3, 0x5000)
    assert result.words[0].root_map_permissions == "r--p"
    assert result.terminal_pre_revalidation_required is True
    assert result.terminal_pre_revalidation_observed is False
    assert result.post_root_slot_immutability_bound is False
    assert result.independent_rules_emitted is False
    assert result.target_inference_performed is False
    assert result.verifier_authority is False
    result.canonical_bytes()
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)


def test_plan_rejects_cross_splice_and_loss_of_selected_relocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frontier, inventory, relocation, _root_map = _inputs(monkeypatch)
    other = object.__new__(RuntimeResolverCandidateInventory)
    with pytest.raises(
        plan.NonzeroAddendRipSlotPlanError,
        match="does not retain this exact",
    ):
        plan.bind_nonzero_addend_rip_slot_monitor_plan(frontier, other)

    object.__setattr__(relocation, "kind", 8)
    with pytest.raises(
        plan.NonzeroAddendRipSlotPlanError,
        match="partition counts differ",
    ):
        plan.bind_nonzero_addend_rip_slot_monitor_plan(frontier, inventory)


def test_plan_rejects_writable_root_map_and_post_mint_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frontier, inventory, _relocation, root_map = _inputs(monkeypatch)
    object.__setattr__(root_map, "permissions", "rw-p")
    with pytest.raises(
        plan.NonzeroAddendRipSlotPlanError,
        match="root read-only map",
    ):
        plan.bind_nonzero_addend_rip_slot_monitor_plan(frontier, inventory)

    frontier, inventory, _relocation, _root_map = _inputs(monkeypatch)
    result = plan.bind_nonzero_addend_rip_slot_monitor_plan(frontier, inventory)
    object.__setattr__(result, "selected_site_count", 2)
    object.__setattr__(result, "plan_sha256", hashlib.sha256(
        result._unsigned_bytes()
    ).hexdigest())
    with pytest.raises(
        plan.NonzeroAddendRipSlotPlanError,
        match="stale or forged",
    ):
        result.canonical_bytes()


def test_plan_is_builder_minted() -> None:
    with pytest.raises(TypeError, match="builder-minted"):
        plan.NonzeroAddendRipSlotMonitorPlan(
            object(), object(), object(), ()  # type: ignore[arg-type]
        )


def test_session_word_projection_accepts_only_aslr_owned_differences(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frontier, inventory, _relocation, _root_map = _inputs(monkeypatch)
    source = plan.bind_nonzero_addend_rip_slot_monitor_plan(frontier, inventory)
    word = source.words[0]
    shift = 0x10000000
    shifted_runtime = object.__new__(RuntimeRelocationState)
    object.__setattr__(
        shifted_runtime,
        "load_biases",
        tuple(
            (object_index, bias + (shift if object_index == 3 else 0))
            for object_index, bias in inventory._runtime.load_biases
        ),
    )
    shifted_inventory = object.__new__(RuntimeResolverCandidateInventory)
    object.__setattr__(shifted_inventory, "_runtime", shifted_runtime)
    shifted_value = word.runtime_value + shift
    shifted_word = replace(
        word,
        slot_runtime_address=word.slot_runtime_address + shift,
        runtime_value=shifted_value,
        runtime_value_sha256=hashlib.sha256(
            shifted_value.to_bytes(8, "little")
        ).hexdigest(),
        root_map_start=word.root_map_start + shift,
        root_map_end=word.root_map_end + shift,
    )

    assert shifted_word != word
    assert plan._aslr_normalized_monitor_words(
        (word,), inventory
    ) == plan._aslr_normalized_monitor_words(
        (shifted_word,), shifted_inventory
    )

    changed_map = replace(
        shifted_word,
        root_map_end=shifted_word.root_map_end + 0x1000,
    )
    changed_target = replace(
        shifted_word,
        target_window_sha256="a" * 64,
    )
    assert plan._aslr_normalized_monitor_words(
        (word,), inventory
    ) != plan._aslr_normalized_monitor_words(
        (changed_map,), shifted_inventory
    )
    assert plan._aslr_normalized_monitor_words(
        (word,), inventory
    ) != plan._aslr_normalized_monitor_words(
        (changed_target,), shifted_inventory
    )


@pytest.mark.parametrize(
    "bridge_family", ("nonzero", "glob_dat", "startup_singleton")
)
def test_prevalidated_bridge_fast_path_rejects_stale_state_and_mutation(
    monkeypatch: pytest.MonkeyPatch,
    bridge_family: str,
) -> None:
    # Pipeline activation tests can evict and reload ``src.*`` modules while
    # this collected test module still retains its original exact classes.
    # Pin both dynamic imports used by the private binder to those classes.
    verification_package = sys.modules["src.verification"]
    for module, attribute in (
        (bridge_module, "forward_edge_nonzero_addend_session_bridge"),
        (glob_bridge_module, "forward_edge_glob_dat_terminal"),
        (startup_bridge_module, "forward_edge_startup_singleton_rule"),
        (ordinary_module, "forward_edge_ordinary_plt_slot_immutability"),
    ):
        monkeypatch.setitem(sys.modules, module.__name__, module)
        monkeypatch.setattr(
            verification_package,
            attribute,
            module,
            raising=False,
        )
    frontier, inventory, _relocation, _root_map = _inputs(monkeypatch)
    baseline = plan.bind_nonzero_addend_rip_slot_monitor_plan(
        frontier, inventory
    )
    components = (
        baseline._source_states[0],
        baseline._source_states[1],
        baseline.dispositions,
        baseline.words,
    )

    census = object.__new__(MissingOperandCensus)
    monitor_type = (
        NonzeroAddendTerminalMonitorPlan
        if bridge_family == "nonzero"
        else (
            glob_bridge_module.GlobDatTerminalMonitorPlan
            if bridge_family == "glob_dat"
            else startup_bridge_module.StartupSingletonMonitorPlan
        )
    )
    monitor = object.__new__(monitor_type)
    ordinary = object.__new__(OrdinaryPltSlotImmutabilityEvidence)
    ordinary_plan = object()
    root_identity = (11, 12, 13, 14)
    object.__setattr__(monitor, "_inventory", inventory)
    object.__setattr__(monitor, "_ordinary_plan", ordinary_plan)
    if bridge_family == "startup_singleton":
        object.__setattr__(
            monitor,
            "words",
            (SimpleNamespace(expected_value=0x7002A200),),
        )
        monkeypatch.setattr(
            startup_bridge_module,
            "_target_is_executable",
            lambda _root, _target: True,
        )
    object.__setattr__(ordinary, "_plan", ordinary_plan)
    object.__setattr__(ordinary, "session_sha256", "d" * 64)
    for name, value in zip(
        ("root_tid", "root_rip", "root_rsp", "root_ssp"),
        root_identity,
        strict=True,
    ):
        object.__setattr__(ordinary, name, value)

    monkeypatch.setattr(
        MissingOperandCensus,
        "_state_bytes",
        lambda self, _deadline=None: b"census",
    )
    monkeypatch.setattr(monitor_type, "_state_bytes", lambda self: b"monitor")
    monkeypatch.setattr(monitor_type, "_fast_validate", lambda self: True)
    monkeypatch.setattr(
        OrdinaryPltSlotImmutabilityEvidence,
        "_payload",
        lambda self, *, include_digest: {
            "ordinary": True,
            "include_digest": include_digest,
        },
    )
    monkeypatch.setattr(
        ResolverRipFrontierProvenanceInventory,
        "_fast_validate",
        lambda self: True,
    )
    if bridge_family == "nonzero":
        monkeypatch.setattr(
            bridge_module, "_session_inventory", lambda _census: inventory
        )
        monkeypatch.setattr(
            bridge_module, "_session_root", lambda _census: inventory._root_seal
        )
        monkeypatch.setattr(
            bridge_module, "_session_root_identity", lambda _census: root_identity
        )
    elif bridge_family == "glob_dat":
        monkeypatch.setattr(
            glob_bridge_module, "_census_inventory", lambda _census: inventory
        )
        monkeypatch.setattr(
            glob_bridge_module, "_census_root", lambda _census: inventory._root_seal
        )
        monkeypatch.setattr(
            glob_bridge_module, "_census_root_identity", lambda _census: root_identity
        )
        monkeypatch.setattr(
            glob_bridge_module, "_complete_maps_prove_zero_unmapped", lambda _root: True
        )
    else:
        monkeypatch.setattr(
            startup_bridge_module, "_census_inventory", lambda _census: inventory
        )
        monkeypatch.setattr(
            startup_bridge_module,
            "_census_root",
            lambda _census: inventory._root_seal,
        )
        monkeypatch.setattr(
            startup_bridge_module,
            "_census_root_identity",
            lambda _census: root_identity,
        )

    observation_type = (
        NonzeroAddendTerminalObservation
        if bridge_family == "nonzero"
        else (
            glob_bridge_module.GlobDatTerminalObservation
            if bridge_family == "glob_dat"
            else startup_bridge_module.StartupSingletonObservation
        )
    )
    observation_count = (
        8 if bridge_family == "nonzero" else 4 if bridge_family == "glob_dat" else 1
    )
    observations = tuple(
        observation_type(
            ordinal,
            0x1000 + ordinal * 8,
            (
                0x2000 + ordinal
                if bridge_family == "nonzero"
                else 0
                if bridge_family == "glob_dat"
                else 0x7002A200
            ),
            0x1000,
            0x2000,
            "r--p",
            ordinary.session_sha256,
            "pre",
        )
        for ordinal in range(observation_count)
    )
    post = tuple(replace(row, phase="post_kill_all") for row in observations)
    ordinary_state = ordinary_module._canonical(
        ordinary._payload(include_digest=True)
    )
    active_bridge_module = (
        bridge_module
        if bridge_family == "nonzero"
        else glob_bridge_module
        if bridge_family == "glob_dat"
        else startup_bridge_module
    )
    pre_state = active_bridge_module._observation_state(
        observations,
        phase="pre",
        session_sha256=ordinary.session_sha256,
    )
    post_state = active_bridge_module._observation_state(
        post,
        phase="post_kill_all",
        session_sha256=ordinary.session_sha256,
    )
    terminal_type = (
        bridge_module.NonzeroAddendTerminalSessionBridge
        if bridge_family == "nonzero"
        else (
            glob_bridge_module.GlobDatTerminalSessionBridge
            if bridge_family == "glob_dat"
            else startup_bridge_module.StartupSingletonSessionBridge
        )
    )
    terminal_token = (
        bridge_module._TERMINAL_TOKEN
        if bridge_family == "nonzero"
        else (
            glob_bridge_module._SESSION_TOKEN
            if bridge_family == "glob_dat"
            else startup_bridge_module._SESSION_TOKEN
        )
    )
    terminal = terminal_type(
        terminal_token,
        census,
        inventory,
        monitor,
        ordinary,
        observations,
        post,
        (b"census", b"monitor", ordinary_state, pre_state, post_state),
    )
    object.__setattr__(frontier, "_current_census", census)
    frontier_bridge_type = (
        bridge_module.NonzeroAddendFrontierSessionBridge
        if bridge_family == "nonzero"
        else (
            glob_bridge_module.GlobDatFrontierSessionBridge
            if bridge_family == "glob_dat"
            else startup_bridge_module.StartupSingletonFrontierSessionBridge
        )
    )
    frontier_token = (
        bridge_module._FRONTIER_TOKEN
        if bridge_family == "nonzero"
        else (
            glob_bridge_module._FRONTIER_SESSION_TOKEN
            if bridge_family == "glob_dat"
            else startup_bridge_module._FRONTIER_SESSION_TOKEN
        )
    )
    bridge = frontier_bridge_type(
        frontier_token,
        terminal,
        frontier,
        (terminal._state_bytes(), b"frontier"),
    )
    bridge_state = bridge._state_bytes()
    monkeypatch.setattr(
        plan,
        "_derive_from_session_bridge_prevalidated",
        lambda *_args, **_kwargs: components,
    )

    result = (
        plan._bind_nonzero_addend_rip_slot_monitor_plan_from_validated_session_bridge(
            bridge, bridge_state
        )
    )
    assert result._inventory is inventory
    with pytest.raises(
        plan.NonzeroAddendRipSlotPlanError,
        match="stale or cross-spliced",
    ):
        plan._bind_nonzero_addend_rip_slot_monitor_plan_from_validated_session_bridge(
            bridge, b"stale-bridge-state"
        )

    monkeypatch.setattr(
        frontier_bridge_type,
        "canonical_bytes",
        lambda self, _deadline=None: self._state_bytes(),
    )
    monkeypatch.setattr(
        plan,
        "_derive",
        lambda *_args, **_kwargs: components,
    )
    monkeypatch.setattr(plan, "_retained_inventory", lambda _frontier: inventory)
    monkeypatch.setattr(
        plan,
        "_aslr_normalized_monitor_words",
        lambda *_args: (("same",),),
    )
    public_result = plan.bind_nonzero_addend_rip_slot_monitor_plan_from_session_bridge(
        bridge
    )
    assert public_result._session_bridge is bridge
    assert public_result._inventory is inventory

    object.__setattr__(frontier, "_current_census", object())
    with pytest.raises(
        plan.NonzeroAddendRipSlotPlanError,
        match="source/target derivations differ",
    ):
        plan.bind_nonzero_addend_rip_slot_monitor_plan_from_session_bridge(bridge)
    object.__setattr__(frontier, "_current_census", census)

    object.__setattr__(ordinary, "root_rip", 99)
    with pytest.raises(
        plan.NonzeroAddendRipSlotPlanError,
        match="stale or cross-spliced",
    ):
        plan._bind_nonzero_addend_rip_slot_monitor_plan_from_validated_session_bridge(
            bridge, bridge_state
        )
