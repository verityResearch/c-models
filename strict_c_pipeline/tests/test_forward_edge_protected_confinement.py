from __future__ import annotations

from dataclasses import replace
import hashlib
import pickle

import pytest

from src.verification.forward_edge_protected_confinement import (
    CBPF_RET_K,
    MAX_STEPS,
    CanonicalSeccompArguments,
    ClassicBpfInstruction,
    CredentialBoundaryRestoration,
    ExecutableResourceStability,
    HeldKillAllSeccompProgram,
    HeldObjectLoadSegment,
    HeldSyscallGadget,
    PostLoaderKillAllSyscallFilter,
    ProtectedWindowCleanupEvidence,
    ProtectedWindowConfinementContract,
    ProtectedWindowConfinementError,
    ProtectedWindowSeal,
    ProtectedWindowStepEvidence,
    RestoredStateSeal,
    SetupExcursionEvidence,
    SetupRestorationEvidence,
    SignalUcontextIsolation,
    SingleTaskTopology,
    TracedSeccompEntry,
    TracedSeccompExit,
    bind_protected_window_confinement,
)


def _h(label: str) -> str:
    return hashlib.sha256(label.encode("ascii")).hexdigest()


def _restoration() -> SetupRestorationEvidence:
    def restored(domain: str) -> RestoredStateSeal:
        digest = _h("restored-" + domain)
        return RestoredStateSeal(domain, digest, digest, True)

    credential_boundary = CredentialBoundaryRestoration(
        uid=restored("uid"),
        gid=restored("gid"),
        groups=restored("groups"),
        capabilities=restored("capabilities"),
        no_new_privs=restored("no_new_privs"),
        seccomp_mode=restored("seccomp_mode"),
        filter_count_before=1,
        filter_count_after=2,
    )
    return SetupRestorationEvidence(
        gprs=restored("gprs"),
        flags=restored("flags"),
        ssp=restored("ssp"),
        xstate=restored("xstate"),
        signal_mask=restored("signal_mask"),
        executable_maps=restored("executable_maps"),
        fd_table=restored("fd_table"),
        tasks=restored("tasks"),
        credential_boundary=credential_boundary,
        text=restored("text"),
    )


def _setup() -> SetupExcursionEvidence:
    held_application_sha256 = _h("held-application")
    text_segment = HeldObjectLoadSegment(
        file_offset=0x1000,
        virtual_address=0x401000,
        file_size=0x1000,
    )
    data_segment = HeldObjectLoadSegment(
        file_offset=0x3000,
        virtual_address=0x403000,
        file_size=0x1000,
    )
    gadget = HeldSyscallGadget(
        held_object_sha256=held_application_sha256,
        held_object_size=0x4000,
        object_virtual_address=0x401100,
        file_offset=0x1100,
        load_segment=text_segment,
        runtime_address=0x401100,
        instruction_bytes=b"\x0f\x05",
    )
    program = HeldKillAllSeccompProgram(
        held_object_sha256=held_application_sha256,
        held_object_size=0x4000,
        fprog_object_virtual_address=0x403200,
        fprog_file_offset=0x3200,
        fprog_load_segment=data_segment,
        fprog_runtime_address=0x403200,
        instruction_object_virtual_address=0x403220,
        instruction_file_offset=0x3220,
        instruction_load_segment=data_segment,
        instruction_runtime_address=0x403220,
        held_fprog_bytes=(
            b"\x01\x00" + b"\x00" * 6 + (0x403220).to_bytes(8, "little")
        ),
        runtime_fprog_bytes=(
            b"\x01\x00" + b"\x00" * 6 + (0x403220).to_bytes(8, "little")
        ),
        instruction_bytes=bytes.fromhex("0600000000000080"),
        instructions=(ClassicBpfInstruction(CBPF_RET_K, 0, 0, 0x80000000),),
    )
    arguments = CanonicalSeccompArguments(
        317,
        1,
        1,
        program.fprog_runtime_address,
    )
    entry = TracedSeccompEntry(
        tid=417,
        stop_signal=5,
        ptrace_event=7,
        seccomp_tag=0x0D8E,
        rip=gadget.runtime_address + 2,
        gadget=gadget,
        arguments=arguments,
    )
    exit_stop = TracedSeccompExit(
        tid=417,
        stop_signal=0x85,
        ptrace_event=0,
        rip=gadget.runtime_address + 2,
        rax=0,
        filter_count_before=1,
        filter_count_after=2,
    )
    return SetupExcursionEvidence(
        parent_setup_syscall_count=1,
        gadget=gadget,
        program=program,
        arguments=arguments,
        traced_entry=entry,
        traced_exit=exit_stop,
        restoration=_restoration(),
    )


def _seal(
    *,
    suffix: str = "base",
    setup: SetupExcursionEvidence | None = None,
) -> ProtectedWindowSeal:
    excursion = setup or _setup()
    return ProtectedWindowSeal(
        syscall_filter=PostLoaderKillAllSyscallFilter(
            program=excursion.program,
            installation_stop=excursion.traced_exit,
            observation_sha256=_h("syscall-observation-" + suffix),
            filter_count=excursion.traced_exit.filter_count_after,
            installed_before_window=True,
            locked=True,
            allow_rule_count=0,
            forbidden_syscall_events=0,
        ),
        signal_ucontext=SignalUcontextIsolation(
            disposition_sha256=_h("disposition-" + suffix),
            blocked_mask_sha256=_h("mask-" + suffix),
            observation_sha256=_h("signal-observation-" + suffix),
            signal_delivery_count=0,
            ucontext_write_count=0,
        ),
        topology=SingleTaskTopology(
            root_tid=417,
            task_set_sha256=_h("tasks-" + suffix),
            observation_sha256=_h("topology-observation-" + suffix),
            task_count=1,
            clone_event_count=0,
            fork_event_count=0,
            vfork_event_count=0,
        ),
        executable_resources=ExecutableResourceStability(
            executable_maps_sha256=_h("maps-" + suffix),
            fd_table_sha256=_h("fds-" + suffix),
            text_bytes_sha256=_h("text-" + suffix),
            observation_sha256=_h("resource-observation-" + suffix),
            writable_executable_map_count=0,
            self_memory_fd_count=0,
            executable_map_drift_count=0,
            fd_table_drift_count=0,
            text_drift_count=0,
        ),
    )


def _step(ordinal: int, seal: ProtectedWindowSeal) -> ProtectedWindowStepEvidence:
    return ProtectedWindowStepEvidence(
        ordinal=ordinal,
        resume_ticket_sha256=_h(f"ticket-{ordinal}"),
        classified_stop_sha256=_h(f"stop-{ordinal}"),
        pre_seal=seal,
        post_seal=seal,
        syscall_event_count=0,
        signal_event_count=0,
        ucontext_write_count=0,
        topology_event_count=0,
        executable_map_drift_count=0,
        fd_table_drift_count=0,
        text_drift_count=0,
    )


def _cleanup() -> ProtectedWindowCleanupEvidence:
    return ProtectedWindowCleanupEvidence(
        observation_sha256=_h("cleanup"),
        pidfd_kill_used=True,
        tracee_reaped=True,
        procfs_identity_absent=True,
        waitables_drained_to_echild=True,
        no_live_descendants=True,
        ptrace_state_cleared=True,
        resources_closed=True,
    )


def _bind(
    steps: tuple[ProtectedWindowStepEvidence, ...] | None = None,
    *,
    seal: ProtectedWindowSeal | None = None,
    cleanup: ProtectedWindowCleanupEvidence | None = None,
) -> ProtectedWindowConfinementContract:
    setup = _setup()
    baseline = seal or _seal(setup=setup)
    return bind_protected_window_confinement(
        session_sha256=_h("session"),
        setup_excursion=setup,
        baseline_seal=baseline,
        steps=steps if steps is not None else (_step(0, baseline), _step(1, baseline)),
        cleanup=cleanup or _cleanup(),
    )


def test_complete_local_contract_is_canonical_but_never_global_authority() -> None:
    first = _bind()
    second = _bind()

    assert first == second
    assert first.protected_window_confinement_contract_bound is True
    assert first.protected_window_confinement_observed is False
    assert first.protected_window_confinement_bound is False
    assert first.live_provenance_bound is False
    assert first.non_authoritative is True
    assert first.gap_free_history is False
    assert first.confinement_complete is False
    assert first.verifier_authority is False
    assert first.rollout_authority is False
    assert first.test_evolution_authority is False
    assert first.step_count == 2
    assert first.digest() == hashlib.sha256(first.canonical_bytes()).hexdigest()
    assert first.baseline_seal.syscall_filter.digest() != first.baseline_seal.signal_ucontext.digest()
    with pytest.raises(TypeError, match="cannot be serialized as authority"):
        pickle.dumps(first)
    with pytest.raises(TypeError, match="builder-minted"):
        ProtectedWindowConfinementContract(  # type: ignore[call-arg]
            object(),
            session_sha256=_h("session"),
            setup_excursion=_setup(),
            baseline_seal=_seal(),
            steps=(_step(0, _seal()),),
            cleanup=_cleanup(),
        )


@pytest.mark.parametrize(
    ("domain", "field", "bad"),
    (
        ("syscall_filter", "forbidden_syscall_events", 1),
        ("signal_ucontext", "ucontext_write_count", 1),
        ("topology", "clone_event_count", 1),
        ("executable_resources", "text_drift_count", 1),
    ),
)
def test_each_domain_is_independently_required_and_quiet(
    domain: str,
    field: str,
    bad: int,
) -> None:
    baseline = _seal()
    changed_domain = replace(getattr(baseline, domain), **{field: bad})
    changed = replace(baseline, **{domain: changed_domain})
    with pytest.raises(ProtectedWindowConfinementError):
        _bind((_step(0, changed),), seal=changed)


@pytest.mark.parametrize(
    "field",
    (
        "syscall_event_count",
        "signal_event_count",
        "ucontext_write_count",
        "topology_event_count",
        "executable_map_drift_count",
        "fd_table_drift_count",
        "text_drift_count",
    ),
)
def test_every_forbidden_step_event_rejects(field: str) -> None:
    baseline = _seal()
    step = replace(_step(0, baseline), **{field: 1})
    with pytest.raises(ProtectedWindowConfinementError, match="forbidden event"):
        _bind((step,), seal=baseline)


def test_missing_duplicate_noncontiguous_and_over_cap_transcripts_reject() -> None:
    baseline = _seal()
    with pytest.raises(ProtectedWindowConfinementError, match="collection is malformed"):
        _bind((), seal=baseline)
    with pytest.raises(ProtectedWindowConfinementError, match="not exact and contiguous"):
        _bind((_step(1, baseline),), seal=baseline)

    duplicate = replace(
        _step(1, baseline),
        resume_ticket_sha256=_step(0, baseline).resume_ticket_sha256,
    )
    with pytest.raises(ProtectedWindowConfinementError, match="duplicate evidence"):
        _bind((_step(0, baseline), duplicate), seal=baseline)

    repeated = _step(0, baseline)
    over_cap = tuple(replace(repeated, ordinal=index) for index in range(MAX_STEPS + 1))
    with pytest.raises(ProtectedWindowConfinementError, match="hard cap"):
        _bind(over_cap, seal=baseline)


def test_maximum_supported_transcript_is_canonically_bindable() -> None:
    setup = _setup()
    baseline = _seal(setup=setup)
    steps = tuple(_step(ordinal, baseline) for ordinal in range(MAX_STEPS))

    contract = bind_protected_window_confinement(
        session_sha256=_h("maximum-session"),
        setup_excursion=setup,
        baseline_seal=baseline,
        steps=steps,
        cleanup=_cleanup(),
    )

    assert contract.step_count == MAX_STEPS
    assert len(contract.canonical_bytes()) < 8 * 1024 * 1024


def test_pre_post_and_cross_step_seal_tampering_rejects() -> None:
    baseline = _seal()
    drifted = _seal(suffix="drifted")
    with pytest.raises(ProtectedWindowConfinementError, match="pre/post seals differ"):
        _bind((replace(_step(0, baseline), post_seal=drifted),), seal=baseline)
    with pytest.raises(ProtectedWindowConfinementError, match="seal chain drifted"):
        _bind((_step(0, drifted),), seal=baseline)


@pytest.mark.parametrize(
    "cleanup_field",
    (
        "pidfd_kill_used",
        "tracee_reaped",
        "procfs_identity_absent",
        "waitables_drained_to_echild",
        "no_live_descendants",
        "ptrace_state_cleared",
        "resources_closed",
    ),
)
def test_cleanup_must_succeed_exactly(cleanup_field: str) -> None:
    cleanup = replace(_cleanup(), **{cleanup_field: False})
    with pytest.raises(ProtectedWindowConfinementError, match="must be exactly True"):
        _bind(cleanup=cleanup)


def test_exact_types_boolean_aliases_and_digest_tamper_reject() -> None:
    baseline = _seal()
    aliased = replace(
        baseline,
        syscall_filter=replace(
            baseline.syscall_filter,
            installed_before_window=1,  # type: ignore[arg-type]
        ),
    )
    with pytest.raises(ProtectedWindowConfinementError, match="must be exactly True"):
        _bind((_step(0, aliased),), seal=aliased)
    with pytest.raises(TypeError, match="steps have the wrong exact type"):
        bind_protected_window_confinement(
            session_sha256=_h("session"),
            setup_excursion=_setup(),
            baseline_seal=baseline,
            steps=[_step(0, baseline)],  # type: ignore[arg-type]
            cleanup=_cleanup(),
        )
    with pytest.raises(ProtectedWindowConfinementError, match="not SHA-256"):
        bind_protected_window_confinement(
            session_sha256="0" * 63,
            setup_excursion=_setup(),
            baseline_seal=baseline,
            steps=(_step(0, baseline),),
            cleanup=_cleanup(),
        )

    contract = _bind()
    object.__setattr__(contract, "contract_sha256", _h("tampered"))
    with pytest.raises(ProtectedWindowConfinementError, match="digest is stale"):
        contract.canonical_bytes()


def test_fixed_false_authority_flags_cannot_be_mutated_into_claims() -> None:
    contract = _bind()
    for field in (
        "protected_window_confinement_observed",
        "protected_window_confinement_bound",
        "live_provenance_bound",
        "gap_free_history",
        "confinement_complete",
        "verifier_authority",
        "rollout_authority",
        "test_evolution_authority",
    ):
        tampered = _bind()
        object.__setattr__(tampered, field, True)
        with pytest.raises(ProtectedWindowConfinementError, match="fixed contract is stale"):
            tampered.canonical_bytes()

    object.__setattr__(contract, "protected_window_confinement_contract_bound", 1)
    with pytest.raises(ProtectedWindowConfinementError, match="fixed contract is stale"):
        contract.canonical_bytes()


def test_ret_allow_before_kill_and_wrong_gadget_bytes_reject() -> None:
    setup = _setup()
    ret_allow = ClassicBpfInstruction(CBPF_RET_K, 0, 0, 0x7FFF0000)
    kill = setup.program.instructions[0]
    hostile_program = replace(setup.program, instructions=(ret_allow, kill))
    with pytest.raises(ProtectedWindowConfinementError, match="exactly RET KILL_PROCESS"):
        hostile_program.canonical_bytes()

    wrong_gadget = replace(setup.gadget, instruction_bytes=b"\x90\x90")
    with pytest.raises(ProtectedWindowConfinementError, match="exact syscall bytes"):
        wrong_gadget.canonical_bytes()


def test_object_virtual_addresses_are_not_descriptor_file_offsets() -> None:
    setup = _setup()

    assert setup.gadget.object_virtual_address != setup.gadget.file_offset
    assert (
        setup.program.fprog_object_virtual_address
        != setup.program.fprog_file_offset
    )
    assert (
        setup.program.instruction_object_virtual_address
        != setup.program.instruction_file_offset
    )
    assert setup.canonical_bytes()


def test_load_segment_translation_rejects_in_bounds_file_offset_splices() -> None:
    setup = _setup()
    with pytest.raises(ProtectedWindowConfinementError, match="exact syscall bytes"):
        replace(
            setup.gadget,
            file_offset=setup.gadget.file_offset + 1,
        ).canonical_bytes()
    for field in ("fprog_file_offset", "instruction_file_offset"):
        with pytest.raises(
            ProtectedWindowConfinementError,
            match="exactly RET KILL_PROCESS",
        ):
            replace(
                setup.program,
                **{field: getattr(setup.program, field) + 1},
            ).canonical_bytes()


def test_load_segment_geometry_rejects_overflow_and_held_file_escape() -> None:
    setup = _setup()
    for segment in (
        HeldObjectLoadSegment((1 << 64) - 1, 0, 2),
        HeldObjectLoadSegment(0, (1 << 64) - 1, 2),
    ):
        with pytest.raises(
            ProtectedWindowConfinementError,
            match="load segment overflows uint64",
        ):
            segment.canonical_bytes()

    outside_held_file = HeldObjectLoadSegment(
        setup.gadget.file_offset,
        setup.gadget.object_virtual_address,
        setup.gadget.held_object_size - setup.gadget.file_offset + 1,
    )
    with pytest.raises(ProtectedWindowConfinementError, match="exact syscall bytes"):
        replace(
            setup.gadget,
            load_segment=outside_held_file,
        ).canonical_bytes()


def test_held_descriptor_file_extents_reject_out_of_bounds_anchors() -> None:
    setup = _setup()
    with pytest.raises(ProtectedWindowConfinementError, match="exact syscall bytes"):
        replace(
            setup.gadget,
            file_offset=setup.gadget.held_object_size - 1,
        ).canonical_bytes()
    for field, value in (
        ("fprog_file_offset", setup.program.held_object_size - 15),
        ("instruction_file_offset", setup.program.held_object_size - 7),
    ):
        with pytest.raises(
            ProtectedWindowConfinementError,
            match="exactly RET KILL_PROCESS",
        ):
            replace(setup.program, **{field: value}).canonical_bytes()


def test_setup_rejects_cross_anchor_load_bias_mismatch() -> None:
    setup = _setup()
    shifted_program = replace(
        setup.program,
        fprog_runtime_address=setup.program.fprog_runtime_address + 0x1000,
        instruction_runtime_address=(
            setup.program.instruction_runtime_address + 0x1000
        ),
        runtime_fprog_bytes=(
            setup.program.runtime_fprog_bytes[:8]
            + (setup.program.instruction_runtime_address + 0x1000).to_bytes(
                8, "little"
            )
        ),
    )
    shifted_arguments = replace(
        setup.arguments,
        fprog_address=shifted_program.fprog_runtime_address,
    )
    shifted_entry = replace(setup.traced_entry, arguments=shifted_arguments)

    # The program's two anchors agree with each other.  Only the independent
    # gadget-to-program load-bias binding is wrong.
    assert shifted_program.canonical_bytes()
    with pytest.raises(
        ProtectedWindowConfinementError,
        match="not exactly cross-bound",
    ):
        replace(
            setup,
            program=shifted_program,
            arguments=shifted_arguments,
            traced_entry=shifted_entry,
        ).canonical_bytes()


def test_wrong_seccomp_arguments_and_traced_entry_exit_reject() -> None:
    setup = _setup()
    with pytest.raises(ProtectedWindowConfinementError, match="arguments are not exact"):
        replace(setup.arguments, flags=0).canonical_bytes()
    with pytest.raises(ProtectedWindowConfinementError, match="entry is not exact"):
        replace(setup.traced_entry, seccomp_tag=0).canonical_bytes()
    with pytest.raises(ProtectedWindowConfinementError, match="exit is not exact"):
        replace(setup.traced_exit, rax=1).canonical_bytes()
    with pytest.raises(ProtectedWindowConfinementError, match="exit is not exact"):
        replace(setup.traced_exit, filter_count_after=3).canonical_bytes()


@pytest.mark.parametrize(
    "credential_field",
    ("uid", "gid", "groups", "capabilities", "no_new_privs", "seccomp_mode"),
)
def test_every_non_filter_credential_delta_rejects(credential_field: str) -> None:
    setup = _setup()
    boundary = setup.restoration.credential_boundary
    state = getattr(boundary, credential_field)
    changed = replace(state, after_sha256=_h("changed-" + credential_field))
    changed_boundary = replace(boundary, **{credential_field: changed})
    changed_restoration = replace(
        setup.restoration,
        credential_boundary=changed_boundary,
    )
    with pytest.raises(ProtectedWindowConfinementError, match="did not restore"):
        replace(setup, restoration=changed_restoration).canonical_bytes()


def test_setup_restoration_filter_delta_and_baseline_cross_binding_are_required() -> None:
    setup = _setup()
    broken_gprs = replace(setup.restoration.gprs, after_sha256=_h("different"))
    broken = replace(
        setup,
        restoration=replace(setup.restoration, gprs=broken_gprs),
    )
    with pytest.raises(ProtectedWindowConfinementError, match="did not restore gprs"):
        broken.canonical_bytes()

    bad_boundary = replace(
        setup.restoration.credential_boundary,
        filter_count_after=3,
    )
    with pytest.raises(ProtectedWindowConfinementError, match="wrong filter delta"):
        replace(
            setup.restoration,
            credential_boundary=bad_boundary,
        ).canonical_bytes()

    baseline = _seal(setup=setup)
    other_program = replace(
        setup.program,
        held_object_sha256=_h("different-held-program"),
    )
    wrong_binding = replace(
        baseline,
        syscall_filter=replace(
            baseline.syscall_filter,
            program=other_program,
        ),
    )
    with pytest.raises(ProtectedWindowConfinementError, match="not bound to the setup"):
        bind_protected_window_confinement(
            session_sha256=_h("session"),
            setup_excursion=setup,
            baseline_seal=wrong_binding,
            steps=(_step(0, wrong_binding),),
            cleanup=_cleanup(),
        )


def test_setup_and_window_cannot_splice_tracees() -> None:
    setup = _setup()
    baseline = _seal(setup=setup)
    other_tracee = replace(
        baseline,
        topology=replace(baseline.topology, root_tid=418),
    )
    with pytest.raises(ProtectedWindowConfinementError, match="not bound"):
        bind_protected_window_confinement(
            session_sha256=_h("session"),
            setup_excursion=setup,
            baseline_seal=other_tracee,
            steps=(_step(0, other_tracee),),
            cleanup=_cleanup(),
        )


def test_setup_gadget_and_program_require_one_held_application() -> None:
    setup = _setup()
    for program in (
        replace(setup.program, held_object_sha256=_h("another-object")),
        replace(setup.program, held_object_size=0x5000),
        replace(
            setup.program,
            fprog_runtime_address=0x503200,
            instruction_runtime_address=0x503220,
            runtime_fprog_bytes=(
                setup.program.runtime_fprog_bytes[:8]
                + (0x503220).to_bytes(8, "little")
            ),
        ),
    ):
        with pytest.raises(
            ProtectedWindowConfinementError,
            match="not exactly cross-bound",
        ):
            replace(setup, program=program).canonical_bytes()


def test_held_program_runtime_extents_cannot_wrap_uint64() -> None:
    setup = _setup()
    for field, value in (
        ("fprog_runtime_address", (1 << 64) - 1),
        ("instruction_runtime_address", (1 << 64) - 1),
    ):
        with pytest.raises(
            ProtectedWindowConfinementError,
            match="not exactly RET KILL_PROCESS",
        ):
            replace(setup.program, **{field: value}).canonical_bytes()


def test_held_object_virtual_extents_cannot_wrap_uint64() -> None:
    setup = _setup()
    with pytest.raises(ProtectedWindowConfinementError, match="exact syscall bytes"):
        replace(
            setup.gadget,
            object_virtual_address=(1 << 64) - 1,
            runtime_address=(1 << 64) - 1,
        ).canonical_bytes()
    for field in (
        "fprog_object_virtual_address",
        "instruction_object_virtual_address",
    ):
        with pytest.raises(
            ProtectedWindowConfinementError,
            match="exactly RET KILL_PROCESS",
        ):
            replace(setup.program, **{field: (1 << 64) - 1}).canonical_bytes()


def test_held_program_anchors_cannot_overlap_or_disagree_on_load_bias() -> None:
    setup = _setup()
    hostile_programs = (
        replace(
            setup.program,
            instruction_file_offset=setup.program.fprog_file_offset + 8,
        ),
        replace(
            setup.program,
            instruction_object_virtual_address=(
                setup.program.fprog_object_virtual_address + 8
            ),
            instruction_runtime_address=setup.program.fprog_runtime_address + 8,
        ),
        replace(
            setup.program,
            instruction_runtime_address=(
                setup.program.instruction_runtime_address + 1
            ),
        ),
    )
    for program in hostile_programs:
        with pytest.raises(
            ProtectedWindowConfinementError,
            match="exactly RET KILL_PROCESS",
        ):
            program.canonical_bytes()


def test_held_program_bytes_bind_both_pointers_and_semantic_decode() -> None:
    setup = _setup()
    program = setup.program
    assert program.canonical_bytes()

    hostile = (
        replace(
            program,
            held_fprog_bytes=(
                program.held_fprog_bytes[:8]
                + (program.instruction_object_virtual_address + 1).to_bytes(8, "little")
            ),
        ),
        replace(
            program,
            runtime_fprog_bytes=(
                program.runtime_fprog_bytes[:8]
                + (program.instruction_runtime_address + 1).to_bytes(8, "little")
            ),
        ),
        replace(program, held_fprog_bytes=b"\x02\x00" + program.held_fprog_bytes[2:]),
        replace(program, runtime_fprog_bytes=b"\x01\x00\x01" + program.runtime_fprog_bytes[3:]),
        replace(program, instruction_bytes=bytes.fromhex("06000000000000ff")),
        replace(
            program,
            instruction_bytes=bytes.fromhex("0600000000000080"),
            instructions=(ClassicBpfInstruction(CBPF_RET_K, 0, 0, 0),),
        ),
    )
    for row in hostile:
        with pytest.raises(
            ProtectedWindowConfinementError,
            match="exactly RET KILL_PROCESS",
        ):
            row.canonical_bytes()


def test_shifted_instruction_span_requires_corresponding_exact_pointer_bytes() -> None:
    setup = _setup()
    shifted_object = setup.program.instruction_object_virtual_address + 0x100
    shifted_runtime = setup.program.instruction_runtime_address + 0x100
    shifted = replace(
        setup.program,
        instruction_object_virtual_address=shifted_object,
        instruction_file_offset=setup.program.instruction_file_offset + 0x100,
        instruction_runtime_address=shifted_runtime,
    )
    with pytest.raises(
        ProtectedWindowConfinementError,
        match="exactly RET KILL_PROCESS",
    ):
        shifted.canonical_bytes()


def test_setup_rejects_gadget_overlap_with_fprog_or_instruction() -> None:
    setup = _setup()
    for file_offset, object_virtual_address, runtime_address in (
        (
            setup.program.fprog_file_offset,
            setup.program.fprog_object_virtual_address,
            setup.program.fprog_runtime_address,
        ),
        (
            setup.program.instruction_file_offset,
            setup.program.instruction_object_virtual_address,
            setup.program.instruction_runtime_address,
        ),
    ):
        gadget = replace(
            setup.gadget,
            object_virtual_address=object_virtual_address,
            file_offset=file_offset,
            load_segment=setup.program.fprog_load_segment,
            runtime_address=runtime_address,
        )
        rip = runtime_address + len(gadget.instruction_bytes)
        hostile = replace(
            setup,
            gadget=gadget,
            traced_entry=replace(setup.traced_entry, gadget=gadget, rip=rip),
            traced_exit=replace(setup.traced_exit, rip=rip),
        )
        assert gadget.canonical_bytes()
        with pytest.raises(
            ProtectedWindowConfinementError,
            match="not exactly cross-bound",
        ):
            hostile.canonical_bytes()


def test_setup_rejects_cross_segment_file_overlap_even_when_vas_are_disjoint() -> None:
    setup = _setup()
    overlapping_file_segment = HeldObjectLoadSegment(
        file_offset=setup.program.instruction_file_offset,
        virtual_address=setup.gadget.object_virtual_address,
        file_size=0x100,
    )
    gadget = replace(
        setup.gadget,
        file_offset=setup.program.instruction_file_offset,
        load_segment=overlapping_file_segment,
    )
    assert gadget.object_virtual_address != setup.program.instruction_object_virtual_address
    assert gadget.runtime_address != setup.program.instruction_runtime_address
    assert gadget.canonical_bytes()
    with pytest.raises(
        ProtectedWindowConfinementError,
        match="not exactly cross-bound",
    ):
        replace(
            setup,
            gadget=gadget,
            traced_entry=replace(setup.traced_entry, gadget=gadget),
        ).canonical_bytes()


def test_setup_rejects_object_and_runtime_overlap_when_files_are_disjoint() -> None:
    setup = _setup()
    overlapping_virtual_segment = HeldObjectLoadSegment(
        file_offset=setup.gadget.file_offset,
        virtual_address=setup.program.instruction_object_virtual_address,
        file_size=0x100,
    )
    gadget = replace(
        setup.gadget,
        object_virtual_address=setup.program.instruction_object_virtual_address,
        load_segment=overlapping_virtual_segment,
        runtime_address=setup.program.instruction_runtime_address,
    )
    rip = gadget.runtime_address + len(gadget.instruction_bytes)
    assert gadget.file_offset != setup.program.instruction_file_offset
    assert gadget.canonical_bytes()
    with pytest.raises(
        ProtectedWindowConfinementError,
        match="not exactly cross-bound",
    ):
        replace(
            setup,
            gadget=gadget,
            traced_entry=replace(setup.traced_entry, gadget=gadget, rip=rip),
            traced_exit=replace(setup.traced_exit, rip=rip),
        ).canonical_bytes()
