from __future__ import annotations

from dataclasses import replace
import hashlib
import pickle
from types import SimpleNamespace

import pytest

import src.verification.forward_edge_confined_application as confined_application
import src.verification.forward_edge_tool_runner as tool_runner
from src.verification.forward_edge_confined_application import (
    FILTER_PROGRAM_SYMBOL,
    KILL_FILTER_BYTES,
    KILL_FILTER_SYMBOL,
    SYSCALL_GADGET_BYTES,
    SYSCALL_GADGET_SYMBOL,
    ConfinedApplicationError,
    ConfinementI4D0Bridge,
    ConfinementApplicationPlan,
    ConfinementApplicationRuntimeBinding,
    HeldFilterProgramAnchor,
    HeldKillFilterAnchor,
    HeldLoadSegment,
    HeldSyscallGadgetAnchor,
    bind_confinement_application_runtime,
    make_confinement_i4d0_bridge,
    make_confinement_application_plan,
)
from src.verification.forward_edge_live_object_policy import LiveObjectPolicy
from src.verification.forward_edge_live_parent import (
    LiveParentPlan,
    RuntimeCredentials,
    RuntimeExecutable,
    RuntimeMap,
    RuntimeSnapshot,
    runtime_snapshot_digest,
)
from src.verification.forward_edge_runtime_object_bijection import (
    RuntimeHeldObject,
    RuntimeObjectMap,
    RuntimeObjectSeal,
)
from src.verification.forward_edge_tool_runner import (
    HeldConfinementAnchor,
    HeldConfinementAnchorManifest,
    HeldConfinementLoadSegment,
    SnapshotIdentity,
)


ELF_SHA = "1" * 64
MANIFEST_SHA = "2" * 64
PLAN_SHA = "3" * 64
SEAL_SHA = "4" * 64
KERNEL_SHA = "5" * 64
CLOSURE_SHA = "6" * 64
KERNEL_POLICY = SimpleNamespace(digest=lambda: KERNEL_SHA)
DEVICE = "00:01"
INODE = 41


def _anchors():
    gadget = HeldSyscallGadgetAnchor(
        SYSCALL_GADGET_SYMBOL,
        "STT_FUNC",
        0,
        0x1000,
        0x401000,
        2,
        SYSCALL_GADGET_BYTES,
        True,
        False,
    )
    kill_filter = HeldKillFilterAnchor(
        KILL_FILTER_SYMBOL,
        "STT_OBJECT",
        1,
        0x2000,
        0x402000,
        8,
        KILL_FILTER_BYTES,
        False,
        False,
    )
    fprog = HeldFilterProgramAnchor(
        FILTER_PROGRAM_SYMBOL,
        "STT_OBJECT",
        1,
        0x2010,
        0x402010,
        16,
        b"\x01\x00" + b"\x00" * 6 + (0x402000).to_bytes(8, "little"),
        False,
        False,
    )
    return gadget, kill_filter, fprog


def _segments():
    return (
        HeldLoadSegment(0, 0x1000, 0x401000, 0x1000, 0x1000, True, False, True),
        HeldLoadSegment(1, 0x2000, 0x402000, 0x1000, 0x1000, True, False, False),
    )


def _anchor_manifest(*, elf_sha=ELF_SHA, manifest_sha=MANIFEST_SHA):
    gadget, kill_filter, fprog = _anchors()
    segments = tuple(
        HeldConfinementLoadSegment(
            row.segment_index,
            row.file_offset,
            row.virtual_address,
            row.file_size,
            row.memory_size,
            row.readable,
            row.writable,
            row.executable,
        )
        for row in _segments()
    )

    def convert(row):
        return HeldConfinementAnchor(
            row.symbol_name,
            row.symbol_type,
            row.load_segment_index,
            row.file_offset,
            row.virtual_address,
            row.symbol_size,
            row.raw_bytes,
            row.executable,
            row.writable,
        )

    return HeldConfinementAnchorManifest(
        tool_runner._CONFINEMENT_MANIFEST_TOKEN,
        held_elf_sha256=elf_sha,
        held_elf_size=0x3000,
        disassembly_manifest_sha256=manifest_sha,
        load_segments=segments,
        syscall_gadget=convert(gadget),
        kill_filter=convert(kill_filter),
        filter_program=convert(fprog),
    )


def _fake_policy(monkeypatch, *, root_path="/sbx/app", closure_sha=CLOSURE_SHA):
    monkeypatch.setattr(LiveObjectPolicy, "canonical_bytes", lambda self: b"policy")
    policy = object.__new__(LiveObjectPolicy)
    root = SimpleNamespace(
        role="root",
        canonical_path=root_path,
        sha256=ELF_SHA,
        size=0x3000,
    )
    for name, value in (
        ("root_path", root_path),
        ("manifest", SimpleNamespace(objects=(root,))),
        ("expected_closure_sha256", closure_sha),
        ("kernel_policy", KERNEL_POLICY),
        ("expected_kernel_policy_sha256", KERNEL_SHA),
    ):
        object.__setattr__(policy, name, value)
    return policy


def _fake_plan(monkeypatch):
    monkeypatch.setattr(LiveParentPlan, "attest_integrity", lambda self: None)
    monkeypatch.setattr(
        confined_application,
        "_reattest_runtime_object_seal",
        lambda policy, seal: None,
    )
    plan = object.__new__(LiveParentPlan)
    object.__setattr__(plan, "plan_sha256", PLAN_SHA)
    object.__setattr__(plan, "elf_sha256", ELF_SHA)
    object.__setattr__(plan, "manifest_sha256", MANIFEST_SHA)
    object.__setattr__(plan, "runtime_app_path", "/sbx/app")
    object.__setattr__(plan, "live_object_policy", _fake_policy(monkeypatch))
    object.__setattr__(
        plan,
        "elf_identity",
        SnapshotIdentity(1, 2, 0o100555, 1, 0, 0, 0x3000, 3, 4),
    )
    return plan


def _application_plan(monkeypatch):
    return make_confinement_application_plan(
        _fake_plan(monkeypatch),
        _anchor_manifest(),
    )


def _credentials():
    return RuntimeCredentials(
        (1000,) * 4,
        (1000,) * 4,
        (1000,),
        0,
        0,
        0,
        0,
        0,
        1,
        2,
        1,
    )


def _snapshot(*, bias=0, data_permissions="r--p"):
    code_start = 0x401000 + bias
    data_start = 0x402000 + bias
    return RuntimeSnapshot(
        91,
        1234,
        RuntimeExecutable("/sbx/app", DEVICE, INODE, ELF_SHA),
        (
            RuntimeMap(code_start, code_start + 0x1000, "r-xp", 0x1000, DEVICE, INODE, "/sbx/app"),
            RuntimeMap(data_start, data_start + 0x1000, data_permissions, 0x2000, DEVICE, INODE, "/sbx/app"),
        ),
        (91,),
        credentials=_credentials(),
    )


def _seal(monkeypatch, snapshot, *, bias=0, root_index=0, root_sha=ELF_SHA, root_size=0x3000, maps=None, biases=None):
    monkeypatch.setattr(RuntimeObjectSeal, "canonical_bytes", lambda self: b"sealed")
    monkeypatch.setattr(RuntimeObjectSeal, "digest", lambda self: self.seal_sha256)
    seal = object.__new__(RuntimeObjectSeal)
    held = RuntimeHeldObject(root_index, "/sbx/app", root_sha, root_size, DEVICE, INODE, 7)
    if maps is None:
        maps = (
            RuntimeObjectMap(0x401000 + bias, 0x402000 + bias, "r-xp", 0x1000, DEVICE, INODE, "/sbx/app"),
            RuntimeObjectMap(0x402000 + bias, 0x403000 + bias, "r--p", 0x2000, DEVICE, INODE, "/sbx/app"),
        )
    for name, value in (
        ("closure_sha256", CLOSURE_SHA),
        ("held_objects", (held,)),
        ("maps", maps),
        ("writable_fds", ()),
        ("load_biases", ((root_index, bias),) if biases is None else biases),
        ("kernel_policy", KERNEL_POLICY),
        ("snapshot_pid", snapshot.tracee_pid),
        ("snapshot_start_time_ticks", snapshot.start_time_ticks),
        ("snapshot_sha256", runtime_snapshot_digest(snapshot)),
        ("seal_sha256", SEAL_SHA),
    ):
        object.__setattr__(seal, name, value)
    return seal


def _reader(plan, *, bias=0, corrupt_ordinal=None):
    memory = {
        0x401000 + bias: plan.syscall_gadget.raw_bytes,
        0x402000 + bias: plan.kill_filter.raw_bytes,
        0x402010 + bias: plan.filter_program.raw_bytes[:8]
        + (0x402000 + bias).to_bytes(8, "little"),
    }
    calls = []

    def read(address, size):
        calls.append((address, size))
        data = memory[address]
        if corrupt_ordinal is not None and len(calls) == corrupt_ordinal:
            return b"\xff" * size
        return data

    return read, calls


def test_plan_binds_exact_held_symbols_without_authority(monkeypatch):
    plan = _application_plan(monkeypatch)
    assert plan.digest() == hashlib.sha256(plan.canonical_bytes()).hexdigest()
    assert plan.live_parent_plan_sha256 == PLAN_SHA
    assert plan.held_elf_sha256 == ELF_SHA
    assert plan.held_elf_size == 0x3000
    assert plan.held_manifest_sha256 == MANIFEST_SHA
    assert plan.filter_program.filter_pointer == plan.kill_filter.virtual_address
    assert (
        plan.observed,
        plan.global_confinement,
        plan.verifier_authority,
        plan.rollout_authority,
        plan.test_evolution_authority,
    ) == (False,) * 5


def test_plan_owns_defensive_anchor_copies(monkeypatch):
    evidence = _anchor_manifest()
    plan = make_confinement_application_plan(
        _fake_plan(monkeypatch), evidence
    )
    assert plan.syscall_gadget is not evidence.syscall_gadget
    assert plan.canonical_bytes()


def test_plan_rejects_public_forged_anchor_evidence(monkeypatch):
    gadget, kill_filter, fprog = _anchors()
    with pytest.raises(ConfinedApplicationError, match="runner-minted"):
        make_confinement_application_plan(_fake_plan(monkeypatch), gadget)
    with pytest.raises(TypeError):
        make_confinement_application_plan(
            _fake_plan(monkeypatch),
            gadget,
            kill_filter,
            fprog,
            held_load_segments=_segments(),
        )


def test_plan_rejects_stale_or_cross_object_minted_evidence(monkeypatch):
    evidence = _anchor_manifest()
    object.__setattr__(evidence.syscall_gadget, "raw_bytes", b"\x90\x90")
    with pytest.raises(ConfinedApplicationError, match="forged or stale"):
        make_confinement_application_plan(_fake_plan(monkeypatch), evidence)
    with pytest.raises(ConfinedApplicationError, match="differs"):
        make_confinement_application_plan(
            _fake_plan(monkeypatch), _anchor_manifest(elf_sha="9" * 64)
        )


def test_plan_rejects_wrong_exact_types_and_direct_mint(monkeypatch):
    base = _fake_plan(monkeypatch)
    gadget, kill_filter, fprog = _anchors()
    with pytest.raises(ConfinedApplicationError, match="runner-minted"):
        make_confinement_application_plan(base, object())
    with pytest.raises(ConfinedApplicationError, match="wrong exact type"):
        make_confinement_application_plan(object(), _anchor_manifest())
    with pytest.raises(TypeError, match="minted"):
        ConfinementApplicationPlan(
            object(),
            live_parent_plan=base,
            anchor_manifest=_anchor_manifest(),
            held_load_segments=_segments(),
            syscall_gadget=gadget,
            kill_filter=kill_filter,
            filter_program=fprog,
        )


def test_plan_detects_mutation_and_forbids_pickle(monkeypatch):
    plan = _application_plan(monkeypatch)
    with pytest.raises(TypeError):
        pickle.dumps(plan)
    object.__setattr__(plan, "observed", True)
    with pytest.raises(ConfinedApplicationError, match="stale"):
        plan.canonical_bytes()


def test_plan_digest_recompute_cannot_rescue_anchor_splice(monkeypatch):
    plan = _application_plan(monkeypatch)
    object.__setattr__(plan.syscall_gadget, "file_offset", 0x1080)
    object.__setattr__(
        plan,
        "plan_sha256",
        hashlib.sha256(plan._payload_bytes()).hexdigest(),
    )
    with pytest.raises(ConfinedApplicationError, match="stale"):
        plan.canonical_bytes()


def test_runtime_binding_cross_binds_maps_reads_and_pointer(monkeypatch):
    plan = _application_plan(monkeypatch)
    snapshot = _snapshot()
    seal = _seal(monkeypatch, snapshot)
    read, calls = _reader(plan)
    binding = bind_confinement_application_runtime(plan, snapshot, seal, read)
    assert calls == [
        (0x401000, 2), (0x401000, 2),
        (0x402000, 8), (0x402000, 8),
        (0x402010, 16), (0x402010, 16),
    ]
    assert binding.filter_program.expected_live_bytes[8:] == (0x402000).to_bytes(8, "little")
    assert binding.digest() == hashlib.sha256(binding.canonical_bytes()).hexdigest()
    assert binding._snapshot is not snapshot
    assert (
        binding.observed,
        binding.global_confinement,
        binding.verifier_authority,
        binding.rollout_authority,
        binding.test_evolution_authority,
    ) == (False,) * 5


def test_runtime_binding_rejects_nonzero_et_exec_load_bias(monkeypatch):
    bias = 0x100000
    plan = _application_plan(monkeypatch)
    snapshot = _snapshot(bias=bias)
    seal = _seal(monkeypatch, snapshot, bias=bias)
    read, _calls = _reader(plan, bias=bias)
    with pytest.raises(ConfinedApplicationError, match="ET_EXEC root load bias"):
        bind_confinement_application_runtime(plan, snapshot, seal, read)


def test_runtime_binding_rejects_identity_matched_root_outside_index_zero(monkeypatch):
    plan = _application_plan(monkeypatch)
    snapshot = _snapshot()
    seal = _seal(monkeypatch, snapshot, root_index=7)
    read, _calls = _reader(plan)
    with pytest.raises(ConfinedApplicationError, match="root held object differs"):
        bind_confinement_application_runtime(plan, snapshot, seal, read)


def test_runtime_binding_rejects_hardlink_alias_executable_target(monkeypatch):
    plan = _application_plan(monkeypatch)
    snapshot = _snapshot()
    alias_snapshot = replace(
        snapshot,
        executable=RuntimeExecutable("/sbx/hardlink-app", DEVICE, INODE, ELF_SHA),
    )
    seal = _seal(monkeypatch, alias_snapshot)
    read, _calls = _reader(plan)
    with pytest.raises(ConfinedApplicationError, match="runtime executable or policy root"):
        bind_confinement_application_runtime(plan, alias_snapshot, seal, read)


def test_runtime_binding_rejects_alternate_closure_seal_splice(monkeypatch):
    plan = _application_plan(monkeypatch)
    snapshot = _snapshot()
    seal = _seal(monkeypatch, snapshot)
    object.__setattr__(seal, "closure_sha256", "7" * 64)
    read, _calls = _reader(plan)
    with pytest.raises(ConfinedApplicationError, match="differs from the live-parent policy"):
        bind_confinement_application_runtime(plan, snapshot, seal, read)


def test_runtime_binding_rejects_alternate_live_object_policy_splice(monkeypatch):
    plan = _application_plan(monkeypatch)
    snapshot = _snapshot()
    seal = _seal(monkeypatch, snapshot)
    object.__setattr__(
        plan._live_parent_plan,
        "live_object_policy",
        _fake_policy(monkeypatch, closure_sha="7" * 64),
    )
    read, _calls = _reader(plan)
    with pytest.raises(ConfinedApplicationError, match="differs from the live-parent policy"):
        bind_confinement_application_runtime(plan, snapshot, seal, read)


def test_runtime_binding_requires_object_seal_provenance_remint(monkeypatch):
    plan = _application_plan(monkeypatch)
    snapshot = _snapshot()
    seal = _seal(monkeypatch, snapshot)
    read, _calls = _reader(plan)

    def reject_forged_seal(_policy, _seal):
        raise ValueError("remint differs")

    monkeypatch.setattr(
        confined_application,
        "_reattest_runtime_object_seal",
        reject_forged_seal,
    )
    with pytest.raises(ConfinedApplicationError, match="provenance is forged"):
        bind_confinement_application_runtime(plan, snapshot, seal, read)


def test_runtime_binding_rejects_root_index_bias_splice(monkeypatch):
    plan = _application_plan(monkeypatch)
    snapshot = _snapshot()
    seal = _seal(monkeypatch, snapshot, root_index=7, biases=((0, 0),))
    read, _calls = _reader(plan)
    with pytest.raises(ConfinedApplicationError, match="root held object differs"):
        bind_confinement_application_runtime(plan, snapshot, seal, read)


@pytest.mark.parametrize("ordinal", range(1, 7))
def test_runtime_binding_rejects_either_bad_read_for_every_anchor(monkeypatch, ordinal):
    plan = _application_plan(monkeypatch)
    snapshot = _snapshot()
    read, _calls = _reader(plan, corrupt_ordinal=ordinal)
    with pytest.raises(ConfinedApplicationError, match="read was short or changed"):
        bind_confinement_application_runtime(plan, snapshot, _seal(monkeypatch, snapshot), read)


def test_runtime_binding_rejects_writable_or_wrong_execution_map(monkeypatch):
    plan = _application_plan(monkeypatch)
    snapshot = _snapshot(data_permissions="rw-p")
    maps = (
        RuntimeObjectMap(0x401000, 0x402000, "r-xp", 0x1000, DEVICE, INODE, "/sbx/app"),
        RuntimeObjectMap(0x402000, 0x403000, "rw-p", 0x2000, DEVICE, INODE, "/sbx/app"),
    )
    read, _ = _reader(plan)
    with pytest.raises(ConfinedApplicationError, match="permissions"):
        bind_confinement_application_runtime(plan, snapshot, _seal(monkeypatch, snapshot, maps=maps), read)


def test_runtime_binding_rejects_snapshot_map_splice(monkeypatch):
    plan = _application_plan(monkeypatch)
    snapshot = _snapshot()
    maps = (
        RuntimeObjectMap(0x401000, 0x402000, "r-xp", 0x1000, DEVICE, INODE, "/sbx/app"),
        RuntimeObjectMap(0x402000, 0x403000, "r--p", 0x2000, DEVICE, INODE + 1, "/sbx/app"),
    )
    read, _ = _reader(plan)
    with pytest.raises(ConfinedApplicationError, match="maps differ"):
        bind_confinement_application_runtime(plan, snapshot, _seal(monkeypatch, snapshot, maps=maps), read)


@pytest.mark.parametrize("biases", ((), ((0, 0), (0, 1))))
def test_runtime_binding_rejects_missing_or_duplicate_root_bias(monkeypatch, biases):
    plan = _application_plan(monkeypatch)
    snapshot = _snapshot()
    read, _ = _reader(plan)
    with pytest.raises(ConfinedApplicationError, match="one load bias"):
        bind_confinement_application_runtime(plan, snapshot, _seal(monkeypatch, snapshot, biases=biases), read)


def test_runtime_binding_rejects_root_identity_and_snapshot_splices(monkeypatch):
    plan = _application_plan(monkeypatch)
    snapshot = _snapshot()
    read, _ = _reader(plan)
    with pytest.raises(ConfinedApplicationError, match="root held object differs"):
        bind_confinement_application_runtime(plan, snapshot, _seal(monkeypatch, snapshot, root_sha="9" * 64), read)
    seal = _seal(monkeypatch, snapshot)
    object.__setattr__(seal, "snapshot_sha256", "8" * 64)
    with pytest.raises(ConfinedApplicationError, match="does not bind"):
        bind_confinement_application_runtime(plan, snapshot, seal, read)


def test_runtime_binding_defensively_owns_snapshot(monkeypatch):
    plan = _application_plan(monkeypatch)
    snapshot = _snapshot()
    read, _ = _reader(plan)
    binding = bind_confinement_application_runtime(plan, snapshot, _seal(monkeypatch, snapshot), read)
    object.__setattr__(snapshot.executable, "sha256", "9" * 64)
    assert binding.canonical_bytes()


def test_runtime_binding_detects_internal_or_seal_mutation_and_forbids_pickle(monkeypatch):
    plan = _application_plan(monkeypatch)
    snapshot = _snapshot()
    seal = _seal(monkeypatch, snapshot)
    read, _ = _reader(plan)
    binding = bind_confinement_application_runtime(plan, snapshot, seal, read)
    with pytest.raises(TypeError):
        pickle.dumps(binding)
    object.__setattr__(seal, "seal_sha256", "9" * 64)
    with pytest.raises(ConfinedApplicationError, match="snapshot binding differs"):
        binding.canonical_bytes()


def test_runtime_binding_detects_post_mint_inner_row_mutation(monkeypatch):
    plan = _application_plan(monkeypatch)
    snapshot = _snapshot()
    seal = _seal(monkeypatch, snapshot)
    read, _ = _reader(plan)
    binding = bind_confinement_application_runtime(plan, snapshot, seal, read)
    object.__setattr__(binding.syscall_gadget, "file_offset", 0x1001)
    with pytest.raises(ConfinedApplicationError, match="provenance is stale"):
        binding.canonical_bytes()


def test_runtime_binding_rejects_consistent_map_forge_and_digest_recompute(monkeypatch):
    plan = _application_plan(monkeypatch)
    snapshot = _snapshot()
    seal = _seal(monkeypatch, snapshot)
    read, _ = _reader(plan)
    binding = bind_confinement_application_runtime(plan, snapshot, seal, read)

    # This invented larger map preserves the row's internal file/runtime
    # arithmetic but does not exist in either retained snapshot.
    object.__setattr__(binding.syscall_gadget, "map_start", 0x400000)
    object.__setattr__(binding.syscall_gadget, "map_end", 0x402000)
    object.__setattr__(binding.syscall_gadget, "map_file_offset", 0)
    object.__setattr__(
        binding,
        "binding_sha256",
        hashlib.sha256(binding._payload_bytes()).hexdigest(),
    )
    with pytest.raises(ConfinedApplicationError, match="provenance is stale"):
        binding.canonical_bytes()


def test_runtime_binding_rejects_retained_application_plan_digest_splice(monkeypatch):
    plan = _application_plan(monkeypatch)
    snapshot = _snapshot()
    seal = _seal(monkeypatch, snapshot)
    read, _ = _reader(plan)
    binding = bind_confinement_application_runtime(plan, snapshot, seal, read)
    monkeypatch.setattr(
        ConfinementApplicationPlan,
        "canonical_bytes",
        lambda self: b"plan",
    )
    object.__setattr__(binding._application_plan, "plan_sha256", "9" * 64)
    with pytest.raises(ConfinedApplicationError, match="application plan binding differs"):
        binding.canonical_bytes()


def test_runtime_binding_rejects_wrong_types_and_direct_mint(monkeypatch):
    plan = _application_plan(monkeypatch)
    snapshot = _snapshot()
    seal = _seal(monkeypatch, snapshot)
    with pytest.raises(ConfinedApplicationError, match="wrong exact types"):
        bind_confinement_application_runtime(plan, snapshot, seal, object())
    with pytest.raises(TypeError, match="minted"):
        ConfinementApplicationRuntimeBinding(
            object(),
            application_plan=plan,
            snapshot=snapshot,
            object_seal=seal,
            root_object_index=0,
            root_load_bias=0,
            syscall_gadget=object(),
            kill_filter=object(),
            filter_program=object(),
        )


def test_i4d0_bridge_cross_binds_exact_held_and_runtime_bytes(monkeypatch):
    plan = _application_plan(monkeypatch)
    snapshot = _snapshot()
    seal = _seal(monkeypatch, snapshot)
    read, _calls = _reader(plan)
    runtime = bind_confinement_application_runtime(plan, snapshot, seal, read)

    bridge = make_confinement_i4d0_bridge(plan, runtime)

    assert bridge.syscall_gadget.instruction_bytes == SYSCALL_GADGET_BYTES
    assert bridge.kill_all_program.held_fprog_bytes == plan.filter_program.raw_bytes
    assert bridge.kill_all_program.runtime_fprog_bytes == (
        runtime.filter_program.expected_live_bytes
    )
    assert bridge.kill_all_program.instruction_bytes == KILL_FILTER_BYTES
    assert int.from_bytes(bridge.kill_all_program.held_fprog_bytes[8:], "little") == (
        plan.kill_filter.virtual_address
    )
    assert int.from_bytes(bridge.kill_all_program.runtime_fprog_bytes[8:], "little") == (
        runtime.kill_filter.runtime_start
    )
    assert bridge.digest() == hashlib.sha256(bridge.canonical_bytes()).hexdigest()
    assert (
        bridge.observed,
        bridge.global_confinement,
        bridge.verifier_authority,
        bridge.rollout_authority,
        bridge.test_evolution_authority,
    ) == (False,) * 5
    assert bridge.non_authoritative is True


def test_i4d0_bridge_rejects_cross_plan_splice_and_direct_mint(monkeypatch):
    plan = _application_plan(monkeypatch)
    snapshot = _snapshot()
    read, _calls = _reader(plan)
    runtime = bind_confinement_application_runtime(
        plan,
        snapshot,
        _seal(monkeypatch, snapshot),
        read,
    )
    other_plan = _application_plan(monkeypatch)

    with pytest.raises(ConfinedApplicationError, match="different plans"):
        make_confinement_i4d0_bridge(other_plan, runtime)
    with pytest.raises(ConfinedApplicationError, match="wrong exact types"):
        make_confinement_i4d0_bridge(plan, object())
    with pytest.raises(TypeError, match="minted"):
        ConfinementI4D0Bridge(
            object(),
            application_plan=plan,
            runtime_binding=runtime,
            syscall_gadget=object(),
            kill_all_program=object(),
        )


def test_i4d0_bridge_detects_mutation_and_forbids_pickle(monkeypatch):
    plan = _application_plan(monkeypatch)
    snapshot = _snapshot()
    read, _calls = _reader(plan)
    runtime = bind_confinement_application_runtime(
        plan,
        snapshot,
        _seal(monkeypatch, snapshot),
        read,
    )
    bridge = make_confinement_i4d0_bridge(plan, runtime)

    with pytest.raises(TypeError):
        pickle.dumps(bridge)
    object.__setattr__(bridge, "observed", True)
    with pytest.raises(ConfinedApplicationError, match="stale"):
        bridge.canonical_bytes()
