"""Hostile contracts for current-root resolver terminal monitoring."""

from __future__ import annotations

import hashlib
import pickle
from types import SimpleNamespace

import pytest

from src.verification import forward_edge_missing_rip_resolver_terminal as terminal
from src.verification import (
    forward_edge_missing_rip_pre_relocation_boundary as pre_relocation,
    forward_edge_missing_rip_resolver_causality_plan as causality,
    forward_edge_missing_rip_resolver_causality_trace as causality_trace,
    forward_edge_missing_rip_resolver_terminal_immutability as immutability,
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
from src.verification.forward_edge_runtime_resolver_candidates import (
    RuntimeResolverCandidate,
    RuntimeResolverCandidateInventory,
)


def _fixture(monkeypatch: pytest.MonkeyPatch):
    policy = terminal.load_missing_rip_resolver_terminal_selector()
    biases = {0: 0x400000, 3: 0x700000000000, 4: 0x710000000000}
    candidates = []
    for selector in policy.selectors:
        candidate = object.__new__(RuntimeResolverCandidate)
        value = biases[selector.target.object_index] + selector.target.virtual_address
        ifunc_definition = None
        if selector.resolver_family == "ifunc_definition":
            names = {
                (4, 17572): ("strlen", "GLIBC_2.2.5"),
                (4, 17844): ("memcpy", "GLIBC_2.14"),
            }
            name, version = names[
                (selector.site.object_index, selector.site.virtual_address)
            ]
            ifunc_definition = SimpleNamespace(
                name=name,
                version_name=version,
                requester_object_index=selector.site.object_index,
                definition_object_index=selector.resolver.object_index,
                definition_virtual_address=selector.resolver.virtual_address,
            )
        for name, item in {
            "site": selector.site,
            "terminator": selector.terminator,
            "slot_virtual_address": selector.slot_virtual_address,
            "family": selector.resolver_family,
            "relocation_sha256": selector.relocation_sha256,
            "resolver": selector.resolver,
            "target": selector.target,
            "runtime_value": value,
            "runtime_value_sha256": hashlib.sha256(
                value.to_bytes(8, "little")
            ).hexdigest(),
            "ifunc_definition": ifunc_definition,
        }.items():
            object.__setattr__(candidate, name, item)
        candidates.append(candidate)
    monkeypatch.setattr(RuntimeResolverCandidate, "__post_init__", lambda self: None)

    readonly_addresses = [
        biases[row.site.object_index] + row.slot_virtual_address
        for row in policy.selectors
        if row.expected_pre_permissions == "r--p"
    ]
    writable_addresses = [
        biases[row.site.object_index] + row.slot_virtual_address
        for row in policy.selectors
        if row.expected_pre_permissions == "rw-p"
    ]
    writable_page = writable_addresses[0] & ~4095
    root = object.__new__(RuntimeObjectSeal)
    for name, value in {
        "snapshot_only": True,
        "load_biases": tuple(sorted(biases.items())),
        "maps": (
            RuntimeObjectMap(
                min(readonly_addresses) & ~4095,
                (max(readonly_addresses) & ~4095) + 4096,
                "r--p",
                0,
                "00:00",
                0,
            ),
            RuntimeObjectMap(
                writable_page,
                writable_page + 4096,
                "rw-p",
                0,
                "00:00",
                0,
            ),
        ),
    }.items():
        object.__setattr__(root, name, value)

    inventory = object.__new__(RuntimeResolverCandidateInventory)
    for name, value in {
        "_root_seal": root,
        "candidates": tuple(candidates),
        "root_stopped_control_values_bound": True,
        "resolver_causality_bound": False,
        "slot_immutability_bound": False,
    }.items():
        object.__setattr__(inventory, name, value)
    monkeypatch.setattr(
        RuntimeResolverCandidateInventory,
        "canonical_bytes",
        lambda self, _deadline=None: (
            b"resolver-inventory"
            if self is inventory
            else pytest.fail("wrong resolver inventory")
        ),
    )
    monkeypatch.setattr(
        RuntimeResolverCandidateInventory,
        "_canonical_bytes_without_source_revalidation",
        lambda self, _deadline=None: (
            b"resolver-inventory"
            if self is inventory
            else pytest.fail("wrong fast resolver inventory")
        ),
    )
    monkeypatch.setattr(
        RuntimeResolverCandidateInventory,
        "digest",
        lambda self: hashlib.sha256(self.canonical_bytes()).hexdigest(),
    )

    ordinary = object.__new__(OrdinaryPltSlotProtectionPlan)
    for name, value in {
        "_source": SimpleNamespace(_source=SimpleNamespace(_source=inventory)),
        "spans": (SimpleNamespace(
            start=writable_page,
            end=writable_page + 4096,
            mapping_start=writable_page,
            mapping_end=writable_page + 4096,
        ),),
        "live_page_protection_observed": False,
        "post_root_slot_immutability_bound": False,
        "plan_sha256": "a" * 64,
    }.items():
        object.__setattr__(ordinary, name, value)
    monkeypatch.setattr(
        OrdinaryPltSlotProtectionPlan,
        "canonical_bytes",
        lambda self: (
            b"ordinary-plan"
            if self is ordinary
            else pytest.fail("wrong ordinary plan")
        ),
    )
    return policy, inventory, ordinary, writable_page


def _terminal_evidence(monkeypatch: pytest.MonkeyPatch):
    policy, inventory, ordinary_plan, _writable_page = _fixture(monkeypatch)
    monitor = terminal.bind_missing_rip_resolver_terminal_monitor_plan(
        policy, inventory, ordinary_plan
    )
    ordinary = object.__new__(OrdinaryPltSlotImmutabilityEvidence)
    for name, value in {
        "_plan": ordinary_plan,
        "result_sha256": "b" * 64,
        "session_sha256": "c" * 64,
    }.items():
        object.__setattr__(ordinary, name, value)
    monkeypatch.setattr(
        OrdinaryPltSlotImmutabilityEvidence,
        "canonical_bytes",
        lambda self: (
            b"ordinary-immutability"
            if self is ordinary
            else pytest.fail("wrong ordinary immutability")
        ),
    )
    evidence = immutability.bind_missing_rip_resolver_terminal_immutability(
        monitor, ordinary, monitored_slot_count=34
    )
    return evidence, inventory


def test_selector_loads_exact_aslr_free_rows() -> None:
    policy = terminal.load_missing_rip_resolver_terminal_selector()

    assert policy.policy_sha256 == terminal.POLICY_SHA256
    assert len(policy.selectors) == 34
    assert sum(row.expected_pre_permissions == "r--p" for row in policy.selectors) == 32
    assert sum(row.expected_pre_permissions == "rw-p" for row in policy.selectors) == 2
    assert all(not hasattr(row, "runtime_address") for row in policy.selectors)
    with pytest.raises(TypeError, match="loader-minted"):
        terminal.ResolverTerminalSelectorPolicy(  # type: ignore[arg-type]
            object(), b"{}", ()
        )
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(policy)


def test_current_root_binding_reuses_one_ordinary_page_without_extra_syscall(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy, inventory, ordinary, writable_page = _fixture(monkeypatch)

    result = terminal.bind_missing_rip_resolver_terminal_monitor_plan(
        policy, inventory, ordinary
    )

    assert result._policy is policy
    assert result._inventory is inventory
    assert result._ordinary_plan is ordinary
    assert result.slot_count == 34
    assert result.read_only_count == 32
    assert result.writable_count == 2
    assert result.covered_page_count == 1
    assert result.extra_mprotect_call_count == 0
    assert {
        row.runtime_address & ~4095
        for row in result.words
        if row.pre_permissions == "rw-p"
    } == {writable_page}
    assert result.writable_slots_covered_by_ordinary_plan is True
    assert result.resolver_causality_bound is False
    assert result.slot_immutability_bound is False
    assert result.canonical_bytes()


def test_binding_rejects_missing_overlap_and_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy, inventory, ordinary, _writable_page = _fixture(monkeypatch)
    object.__setattr__(ordinary, "spans", ())
    with pytest.raises(
        terminal.MissingRipResolverTerminalError,
        match="overlap differs",
    ):
        terminal.bind_missing_rip_resolver_terminal_monitor_plan(
            policy, inventory, ordinary
        )

    policy, inventory, ordinary, _writable_page = _fixture(monkeypatch)
    result = terminal.bind_missing_rip_resolver_terminal_monitor_plan(
        policy, inventory, ordinary
    )
    object.__setattr__(result, "extra_mprotect_call_count", 1)
    with pytest.raises(
        terminal.MissingRipResolverTerminalError,
        match="stale or forged",
    ):
        result.canonical_bytes()


def test_terminal_evidence_retains_same_ordinary_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy, inventory, ordinary_plan, _writable_page = _fixture(monkeypatch)
    monitor = terminal.bind_missing_rip_resolver_terminal_monitor_plan(
        policy, inventory, ordinary_plan
    )
    ordinary = object.__new__(OrdinaryPltSlotImmutabilityEvidence)
    for name, value in {
        "_plan": ordinary_plan,
        "result_sha256": "b" * 64,
        "session_sha256": "c" * 64,
    }.items():
        object.__setattr__(ordinary, name, value)
    monkeypatch.setattr(
        OrdinaryPltSlotImmutabilityEvidence,
        "canonical_bytes",
        lambda self: (
            b"ordinary-immutability"
            if self is ordinary
            else pytest.fail("wrong ordinary immutability")
        ),
    )

    result = immutability.bind_missing_rip_resolver_terminal_immutability(
        monitor,
        ordinary,
        monitored_slot_count=34,
    )

    assert result._plan is monitor
    assert result._ordinary is ordinary
    assert result.post_root_slot_immutability_bound is True
    assert result.no_extra_mprotect_executed is True
    assert result.resolver_causality_bound is False
    assert result.verifier_authority is False
    with pytest.raises(
        immutability.MissingRipResolverTerminalImmutabilityError,
        match="monitored count differs",
    ):
        immutability.bind_missing_rip_resolver_terminal_immutability(
            monitor,
            ordinary,
            monitored_slot_count=33,
        )


def test_causality_plan_splits_actual_resolver_and_interposition_proofs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evidence, _inventory = _terminal_evidence(monkeypatch)

    result = causality.bind_missing_rip_resolver_causality_trace_plan(evidence)

    assert result._source is evidence
    assert result.slot_count == 34
    assert result.irelative_count == 32
    assert result.interposition_count == 2
    assert result.unique_irelative_resolver_count == 31
    assert result.maximum_irelative_slots_per_resolver == 2
    assert result.interposition_watchpoint_count == 2
    assert result.maximum_concurrent_data_watchpoint_count == 4
    assert result.root_entry_software_breakpoint_count == 1
    assert result.maximum_simultaneous_software_breakpoint_count == 32
    assert result.root_entry_software_breakpoint_required is True
    assert result.eight_byte_watchpoint_alignment_required is True
    assert result.debug_register_schedule_fits is True
    assert result.resolver_causality_bound is False
    assert {
        row.symbol_name for row in result.rows if row.symbol_name is not None
    } == {"strlen", "memcpy"}
    assert result.canonical_bytes()
    with pytest.raises(TypeError, match="factory-minted"):
        causality.MissingRipResolverCausalityTracePlan(  # type: ignore[arg-type]
            object(), evidence, (), b""
        )
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)


def test_causality_plan_rejects_symbol_splice_and_authority_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evidence, inventory = _terminal_evidence(monkeypatch)
    ifunc = next(
        row for row in inventory.candidates if row.ifunc_definition is not None
    )
    ifunc.ifunc_definition.name = "strcmp"
    with pytest.raises(
        causality.MissingRipResolverCausalityPlanError,
        match="interposition profile",
    ):
        causality.bind_missing_rip_resolver_causality_trace_plan(evidence)

    evidence, _inventory = _terminal_evidence(monkeypatch)
    result = causality.bind_missing_rip_resolver_causality_trace_plan(evidence)
    object.__setattr__(result, "resolver_causality_bound", True)
    with pytest.raises(
        causality.MissingRipResolverCausalityPlanError,
        match="stale or forged",
    ):
        result.canonical_bytes()


def _pre_relocation_plan(monkeypatch: pytest.MonkeyPatch):
    evidence, inventory = _terminal_evidence(monkeypatch)
    source = causality.bind_missing_rip_resolver_causality_trace_plan(evidence)
    root = inventory._root_seal
    objects = tuple(
        RuntimeHeldObject(
            index,
            (
                pre_relocation.LOADER_PATH
                if index == pre_relocation.LOADER_OBJECT_INDEX
                else f"/fixture/object-{index}"
            ),
            (
                pre_relocation.LOADER_SHA256
                if index == pre_relocation.LOADER_OBJECT_INDEX
                else f"{index + 1:064x}"
            ),
            4096 + index,
            f"00:{index + 1:02x}",
            index + 1,
            index + 10,
        )
        for index in range(pre_relocation.EXPECTED_OBJECT_COUNT)
    )
    object.__setattr__(root, "held_objects", objects)
    terminal_maps = root.maps
    biases = (
        0x400000,
        0x720000000000,
        0x730000000000,
        0x700000000000,
        0x710000000000,
    )
    executable_points = {index: [0x1000] for index in range(len(biases))}
    executable_points[pre_relocation.LOADER_OBJECT_INDEX].append(
        pre_relocation.LOADER_RELOCATE_OBJECT_VIRTUAL_ADDRESS
    )
    for row in source.rows:
        if row.method.startswith("observe_irelative"):
            selector = row.word.selector
            executable_points[selector.resolver.object_index].append(
                selector.resolver.virtual_address
            )
    object.__setattr__(root, "load_biases", tuple(enumerate(biases)))
    object.__setattr__(
        root,
        "maps",
        tuple(
            RuntimeObjectMap(
                bias + (min(executable_points[index]) & ~4095),
                bias + ((max(executable_points[index]) + 4096) & ~4095),
                "r-xp",
                min(executable_points[index]) & ~4095,
                objects[index].device,
                objects[index].inode,
                objects[index].canonical_path,
            )
            for index, bias in enumerate(biases)
        ) + terminal_maps,
    )
    object.__setattr__(
        inventory,
        "_plan",
        SimpleNamespace(
            ordered_startup_policy=SimpleNamespace(root_entry_rip=0x1000)
        ),
    )
    return source, pre_relocation.bind_missing_rip_pre_relocation_boundary_plan(
        source
    )


def test_pre_relocation_plan_rebinds_only_object_relative_selectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, result = _pre_relocation_plan(monkeypatch)

    assert result._source is source
    assert result.causality_plan_sha256 == source.plan_sha256
    assert result.object_count == 5
    assert result.slot_count == 34
    assert result.software_patch_count == 32
    assert result.loader_object_index == 1
    assert tuple(row.object_index for row in result.load_bias_anchors) == tuple(range(5))
    assert result.loader_relocate_object_virtual_address == 0xF240
    assert result.loader_relocate_object_entry_bytes_hex.startswith("f30f1efa")
    assert result.two_run_lineage_required is True
    assert result.pre_relocation_stop_required is True
    assert result.boundary_live_observed is False
    assert result.resolver_causality_bound is False
    assert len({
        (row.site_object_index, row.site_virtual_address)
        for row in result.selectors
    }) == 34
    assert result.canonical_bytes()
    with pytest.raises(TypeError, match="factory-minted"):
        pre_relocation.MissingRipPreRelocationBoundaryPlan(  # type: ignore[arg-type]
            object(), source
        )
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)


def test_pre_relocation_plan_rejects_loader_and_authority_splices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, result = _pre_relocation_plan(monkeypatch)
    root = source._source._plan._inventory._root_seal
    objects = list(root.held_objects)
    loader = objects[pre_relocation.LOADER_OBJECT_INDEX]
    objects[pre_relocation.LOADER_OBJECT_INDEX] = RuntimeHeldObject(
        loader.object_index,
        loader.canonical_path,
        "f" * 64,
        loader.size,
        loader.device,
        loader.inode,
        loader.descriptor_number,
    )
    object.__setattr__(root, "held_objects", tuple(objects))
    with pytest.raises(
        pre_relocation.MissingRipPreRelocationBoundaryError,
        match="held-object profile",
    ):
        pre_relocation.bind_missing_rip_pre_relocation_boundary_plan(source)

    source, result = _pre_relocation_plan(monkeypatch)
    object.__setattr__(result, "boundary_live_observed", True)
    with pytest.raises(
        pre_relocation.MissingRipPreRelocationBoundaryError,
        match="stale or forged",
    ):
        result.canonical_bytes()


def _pre_relocation_evidence(monkeypatch: pytest.MonkeyPatch):
    _source, plan = _pre_relocation_plan(monkeypatch)
    root = plan._source._source._plan._inventory._root_seal
    object.__setattr__(root, "snapshot_pid", 41)
    monkeypatch.setattr(
        RuntimeObjectSeal,
        "canonical_bytes",
        lambda self: b"current-root-seal" if self is root else pytest.fail(
            "wrong root seal"
        ),
    )
    monkeypatch.setattr(
        RuntimeObjectSeal,
        "digest",
        lambda self: hashlib.sha256(self.canonical_bytes()).hexdigest(),
    )
    biases = dict(root.load_biases)
    bias_rows = tuple(
        pre_relocation.PreRelocationLoadBiasObservation(
            anchor.object_index,
            biases[anchor.object_index],
            anchor.file_offset,
            anchor.virtual_address,
            anchor.span_size,
        )
        for anchor in plan.load_bias_anchors
    )
    slots = tuple(
        pre_relocation.PreRelocationSlotObservation(
            ordinal,
            selector.site_object_index,
            selector.site_virtual_address,
            selector.slot_virtual_address,
            biases[selector.site_object_index] + selector.slot_virtual_address,
            0,
            biases[selector.target_object_index] + selector.target_virtual_address,
            "rw-p",
        )
        for ordinal, selector in enumerate(plan.selectors)
    )
    root_entry = (
        plan._source._source._plan._inventory._plan
        .ordered_startup_policy.root_entry_rip
    )
    patch_specs = {(0, root_entry, 0)}
    patch_specs.update(
        (selector.resolver_object_index, selector.resolver_virtual_address, 1)
        for selector in plan.selectors
        if selector.method.startswith("observe_irelative")
    )
    patches = tuple(
        pre_relocation.PreRelocationPatchObservation(
            ordinal,
            object_index,
            virtual_address,
            biases[object_index] + virtual_address,
            (biases[object_index] + virtual_address) & ~7,
            0xF3,
            role,
        )
        for ordinal, (object_index, virtual_address, role) in enumerate(
            sorted(patch_specs)
        )
    )
    evidence = pre_relocation.bind_missing_rip_pre_relocation_boundary_evidence(
        plan,
        root,
        tracee_pid=41,
        loader_runtime_address=(
            biases[pre_relocation.LOADER_OBJECT_INDEX]
            + pre_relocation.LOADER_RELOCATE_OBJECT_VIRTUAL_ADDRESS
        ),
        boundary_rsp=0x7FFF0000,
        trap_code=128,
        load_biases=bias_rows,
        slots=slots,
        patches=patches,
    )
    return plan, root, evidence


def test_pre_relocation_evidence_binds_second_run_root_and_keeps_causality_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, root, result = _pre_relocation_evidence(monkeypatch)

    assert result._plan is plan
    assert result._root_seal is root
    assert result.tracee_pid == 41
    assert result.trap_code == 128
    assert len(result.load_biases) == 5
    assert len(result.slots) == 34
    assert len(result.patches) == 32
    assert result.pre_relocation_boundary_live_observed is True
    assert result.exact_loader_entry_restored is True
    assert result.software_patch_words_nonoverlapping is True
    assert result.resolver_causality_bound is False
    assert result.verifier_authority is False
    assert result.canonical_bytes()
    with pytest.raises(TypeError, match="binder-minted"):
        pre_relocation.MissingRipPreRelocationBoundaryEvidence(  # type: ignore[arg-type]
            object(), plan, root,
            tracee_pid=41,
            loader_runtime_address=1,
            boundary_rsp=1,
            trap_code=1,
            load_biases=(),
            slots=(),
            patches=(),
        )


def test_pre_relocation_evidence_rejects_patch_word_collision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _plan, _root, result = _pre_relocation_evidence(monkeypatch)
    patches = list(result.patches)
    object.__setattr__(
        patches[1], "word_address", patches[0].word_address
    )
    object.__setattr__(result, "patches", tuple(patches))
    with pytest.raises(
        pre_relocation.MissingRipPreRelocationBoundaryError,
        match="stale or forged",
    ):
        result.canonical_bytes()


def _resolver_causality_trace_evidence(
    monkeypatch: pytest.MonkeyPatch,
    *,
    dynamic_slots: bool = False,
    write_trap_code: int = 4,
):
    _boundary_plan, root, boundary = _pre_relocation_evidence(monkeypatch)
    plan = boundary._plan._source
    biases = dict(root.load_biases)
    irelative = []
    interposition = []
    ifunc_slot = 0
    loader_bias = biases[boundary._plan.loader_object_index]
    for ordinal, (row, slot) in enumerate(zip(
        plan.rows, boundary.slots, strict=True
    )):
        selector = row.word.selector
        expected = slot.expected_final_value
        if row.method.startswith("observe_irelative"):
            entry_rsp = 0x7FFF1000 + ordinal * 0x20
            irelative.append(
                causality_trace.IrelativeResolverCausalityObservation(
                    ordinal,
                    biases[selector.resolver.object_index]
                    + selector.resolver.virtual_address,
                    entry_rsp,
                    loader_bias + 0x1500,
                    entry_rsp + 8,
                    expected,
                    3,
                    slot.runtime_address,
                    loader_bias + 0x1600,
                    expected,
                    (
                        ordinal
                        if dynamic_slots and ordinal < 4
                        else 2 + (ordinal & 1)
                    ),
                    128,
                    2,
                    write_trap_code,
                )
            )
        else:
            interposition.append(
                causality_trace.IfuncInterpositionWriteObservation(
                    ordinal,
                    row.symbol_name,
                    row.symbol_version,
                    slot.runtime_address,
                    loader_bias + 0x1600,
                    expected,
                    ifunc_slot,
                    write_trap_code,
                )
            )
            ifunc_slot += 1
    result = causality_trace.bind_missing_rip_resolver_causality_trace(
        boundary,
        root_entry_runtime_address=biases[0] + 0x1000,
        root_rsp=0x7FFF8000,
        root_ssp=0x7FFE8000,
        root_trap_code=128,
        resolver_entry_count=32,
        resolver_return_count=32,
        irelative=tuple(irelative),
        interposition=tuple(interposition),
    )
    return boundary, result


def test_resolver_causality_trace_binds_all_rows_without_rule_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    boundary, result = _resolver_causality_trace_evidence(monkeypatch)

    assert result._boundary is boundary
    assert len(result.irelative) == 32
    assert len(result.interposition) == 2
    assert result.resolver_causality_bound is True
    assert result.all_selected_slot_writes_observed is True
    assert result.ifunc_interposition_selection_retained is True
    assert result.independent_rules_emitted is False
    assert result.target_inference_performed is False
    assert result.verifier_authority is False
    assert result.canonical_bytes()
    with pytest.raises(TypeError, match="binder-minted"):
        causality_trace.MissingRipResolverCausalityTraceEvidence(  # type: ignore[arg-type]
            object(), boundary,
            root_entry_runtime_address=1,
            root_rsp=1,
            root_ssp=1,
            root_trap_code=1,
            resolver_entry_count=0,
            resolver_return_count=0,
            irelative=(),
            interposition=(),
        )


@pytest.mark.parametrize("write_trap_code", (2, 4))
def test_resolver_causality_trace_accepts_bound_write_stop_forms(
    monkeypatch: pytest.MonkeyPatch,
    write_trap_code: int,
) -> None:
    _boundary, result = _resolver_causality_trace_evidence(
        monkeypatch, write_trap_code=write_trap_code
    )

    assert all(
        row.write_trap_code == write_trap_code
        for row in (*result.irelative, *result.interposition)
    )
    assert result.canonical_bytes()
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)


def test_resolver_causality_trace_pins_hidden_run_inventory_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    boundary, prior = _resolver_causality_trace_evidence(monkeypatch)
    inventory = object.__new__(RuntimeResolverCandidateInventory)
    alternate = object.__new__(RuntimeResolverCandidateInventory)
    for candidate in (inventory, alternate):
        object.__setattr__(candidate, "_root_seal", boundary._root_seal)
    monkeypatch.setattr(
        RuntimeResolverCandidateInventory,
        "canonical_bytes",
        lambda self, _deadline=None: (
            b"run-b-inventory"
            if self is inventory or self is alternate
            else pytest.fail("wrong run-B inventory")
        ),
    )
    result = causality_trace.bind_missing_rip_resolver_causality_trace(
        boundary,
        root_entry_runtime_address=prior.root_entry_runtime_address,
        root_rsp=prior.root_rsp,
        root_ssp=prior.root_ssp,
        root_trap_code=prior.root_trap_code,
        resolver_entry_count=prior.resolver_entry_count,
        resolver_return_count=prior.resolver_return_count,
        irelative=prior.irelative,
        interposition=prior.interposition,
        runtime_resolver_inventory=inventory,
    )
    assert result.canonical_bytes()

    object.__setattr__(result, "_runtime_resolver_inventory", alternate)
    with pytest.raises(
        causality_trace.MissingRipResolverCausalityTraceError,
        match="stale or forged",
    ):
        result.canonical_bytes()


def test_resolver_causality_trace_rejects_return_value_and_step_splices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _boundary, result = _resolver_causality_trace_evidence(monkeypatch)
    object.__setattr__(result.irelative[0], "returned_value", 1)
    with pytest.raises(
        causality_trace.MissingRipResolverCausalityTraceError,
        match="stale or forged",
    ):
        result.canonical_bytes()

    _boundary, result = _resolver_causality_trace_evidence(monkeypatch)
    object.__setattr__(
        result.irelative[0],
        "branch_step_count",
        0,
    )
    with pytest.raises(
        causality_trace.MissingRipResolverCausalityTraceError,
        match="malformed",
    ):
        result.canonical_bytes()

    _boundary, result = _resolver_causality_trace_evidence(monkeypatch)
    object.__setattr__(
        result.irelative[0],
        "branch_step_count",
        causality.EXPECTED_MAX_RESOLVER_BRANCH_STEPS + 1,
    )
    with pytest.raises(
        causality_trace.MissingRipResolverCausalityTraceError,
        match="malformed",
    ):
        result.canonical_bytes()


def test_resolver_causality_trace_accepts_dynamic_slots_and_rejects_splices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _boundary, result = _resolver_causality_trace_evidence(
        monkeypatch,
        dynamic_slots=True,
    )
    assert result.canonical_bytes()

    object.__setattr__(result.irelative[0], "hardware_slot", 4)
    with pytest.raises(
        causality_trace.MissingRipResolverCausalityTraceError,
        match="malformed",
    ):
        result.canonical_bytes()

    _boundary, result = _resolver_causality_trace_evidence(monkeypatch)
    object.__setattr__(result, "boundary_evidence_sha256", "0" * 64)
    with pytest.raises(
        causality_trace.MissingRipResolverCausalityTraceError,
        match="stale or forged",
    ):
        result.canonical_bytes()


def test_resolver_causality_trace_rejects_ifunc_and_authority_splices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _boundary, result = _resolver_causality_trace_evidence(monkeypatch)
    object.__setattr__(result.interposition[0], "symbol_name", "strcmp")
    with pytest.raises(
        causality_trace.MissingRipResolverCausalityTraceError,
        match="stale or forged",
    ):
        result.canonical_bytes()

    _boundary, result = _resolver_causality_trace_evidence(monkeypatch)
    object.__setattr__(result, "verifier_authority", True)
    with pytest.raises(
        causality_trace.MissingRipResolverCausalityTraceError,
        match="stale or forged",
    ):
        result.canonical_bytes()
