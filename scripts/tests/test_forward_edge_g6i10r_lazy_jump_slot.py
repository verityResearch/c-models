"""Contracts for the two-session G6I10S3 mutable-ASan audit."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from audits import forward_edge_g6i10r_lazy_jump_slot as audit


def _sources(tmp_path: Path) -> dict[str, object]:
    return {
        "history_capture": tmp_path / "history.gz",
        "history_capture_sha256": "1" * 64,
        "coverage_captures": (tmp_path / "coverage.gz",),
        "coverage_capture_sha256s": ("2" * 64,),
        "evidence_carrier": tmp_path / "carrier.gz",
        "evidence_carrier_sha256": "3" * 64,
        "timeout": 2400,
        "replay_timeout": 600,
        "runtime_replay_timeout": 900,
        "postprocess_timeout": 600,
        "container_image": "image",
        "cc": "gcc",
    }


class _Artifact:
    def __init__(self, state: bytes, **values: object) -> None:
        self._state = state
        self.canonical_call_count = 0
        for name, value in values.items():
            setattr(self, name, value)

    def canonical_bytes(self, _deadline: float | None = None) -> bytes:
        self.canonical_call_count += 1
        return bytes(bytearray(self._state))

    def _state_bytes(self, _deadline: float | None = None) -> bytes:
        return self._state

    def _local_validate(self) -> bool:
        return True

    def _fast_validate(self) -> bool:
        return self._local_validate()


def _install(
    monkeypatch: pytest.MonkeyPatch,
    *,
    bound_site_count: int = 96,
    g6i10s_site_count: int = 27,
    g6i10s_slot_count: int = 19,
    asan_observation_mutator: object | None = None,
    write_trap_code: int = 4,
    emit_write_transcript: bool = True,
    transcript_complete_history_bound: bool = False,
    history_plan_valid: bool = True,
    transcript_exact_type: bool = True,
) -> list[tuple[str, object]]:
    calls: list[tuple[str, object]] = []
    bridge = object.__new__(audit.StartupSingletonFrontierSessionBridge)
    object.__setattr__(
        bridge,
        "_terminal",
        SimpleNamespace(
            _inventory=SimpleNamespace(_root_seal=object())
        ),
    )
    object.__setattr__(bridge, "_state", b'{"source":"startup-frontier"}')
    startup_previous_state = b'{"source":"startup-previous"}'
    object_bytes_snapshot = (b"application", b"loader", b"libc")
    policy = object()
    ordinary_plan = _Artifact(b'{"source":"ordinary-plan"}')
    live_plan = _Artifact(
        b'{"source":"live"}',
        _policy=policy,
        plan_sha256="4" * 64,
    )
    ordinary = _Artifact(b'{"source":"ordinary"}', _plan=ordinary_plan)
    pre = tuple(object() for _ in range(10))
    post = tuple(object() for _ in range(10))
    g6i10m = _Artifact(b'{"source":"g6i10m"}')

    class _GlobArtifact(_Artifact):
        def _state_bytes(self) -> bytes:
            return self._state

        def canonical_bytes(
            self, deadline: float | None = None
        ) -> bytes:
            g6i10m.canonical_bytes(deadline)
            return super().canonical_bytes(deadline)

    g6i10o = _GlobArtifact(b'{"source":"g6i10o"}')
    startup_binding = object()
    startup_reachability = object()
    planning = _Artifact(b'{"source":"planning"}')
    terminal = _Artifact(b'{"source":"terminal"}')
    rules = tuple(
        SimpleNamespace(authority_kind="independent_trusted")
        for _ in range(10)
    )
    binding = _Artifact(
        b'{"source":"binding"}',
        rule_count=10,
        indirect_site_rules=rules,
        rule_sha256s=tuple(f"{index + 1:064x}" for index in range(10)),
    )

    class FakeReachability(_Artifact):
        pass

    reachability = FakeReachability(
        b'{"source":"reachability-private"}',
        rule_sha256s=tuple(
            f"{index + 1:064x}"
            for index in range(audit.EXPECTED_COMBINED_RULE_COUNT)
        ),
        used_rule_sha256s=binding.rule_sha256s,
        newly_bound_indirect_site_count=10,
        newly_reached_row_count=73,
        missing_independent_rule_count=501,
        reachable_row_count=196_488,
        reachable_indirect_site_count=647,
        bound_indirect_site_count=bound_site_count,
        complete_decoder_graph=False,
        verifier_authority=False,
        rollout_authority=False,
        test_evolution_authority=False,
        non_authoritative=True,
    )
    reachability._publication = b'{"source":"reachability"}'
    g6i10s = _Artifact(
        b'{"source":"g6i10s"}',
        site_count=g6i10s_site_count,
        slot_count=g6i10s_slot_count,
    )
    asan_writer_static_plan = _Artifact(
        b'{"source":"g6i10s3-static-plan"}'
    )
    asan_writer_registrations = tuple(
        SimpleNamespace(
            runtime_slot_address=0x71000000 + ordinal * 8,
            writer_return_runtime_address=0x72000000 + ordinal * 16,
        )
        for ordinal in range(11)
    )
    asan_writer_monitor_plan = _Artifact(
        b'{"source":"g6i10s3-monitor-plan"}',
        registrations=asan_writer_registrations,
        registration_count=len(asan_writer_registrations),
        writer_post_store_rips=(0x4F997A, 0x4F99A6),
        plan_sha256="8" * 64,
    )
    asan_write_history_plan = _Artifact(
        b'{"source":"g6i10s3-history-plan"}',
        _monitor=asan_writer_monitor_plan,
        _source_state=asan_writer_monitor_plan._state,
    )
    if not history_plan_valid:
        asan_write_history_plan._fast_validate = lambda: False
    asan_terminal_observation = _Artifact(
        b'{"source":"g6i10s3-terminal-observation"}',
    )
    asan_terminal_binding = _Artifact(
        b'{"source":"g6i10s3-terminal-binding"}',
        terminal_targets_bound=True,
        complete_write_history_bound=False,
    )
    asan_history_binding = _Artifact(
        b'{"source":"g6i10s3-history-binding"}',
        complete_write_history_bound=True,
        verifier_authority=False,
        rollout_authority=False,
        test_evolution_authority=False,
    )
    asan_write_transcript = _Artifact(
        b'{"source":"g6i10s3-write-transcript"}',
        runtime_protocol_observed=True,
        terminal_stop_observed=True,
        gap_free_resume_ledger_bound=True,
        classified_blocks_bound=True,
        pre_instruction_registers_bound=True,
        decoded_write_footprints_bound=True,
        complete_write_history_bound=transcript_complete_history_bound,
        verifier_authority=False,
        rollout_authority=False,
        test_evolution_authority=False,
        non_authoritative=True,
    )
    if transcript_exact_type:
        monkeypatch.setattr(
            audit, "WriteTraceTranscriptEvidence", _Artifact
        )
    loader_addresses = tuple(0x70000000 + slot for slot in (227848, 227856, 227864, 227880, 227888))
    loader_observation = _Artifact(
        b'{"source":"g6i10s1-observation"}',
        phase="root",
        word_count=5,
        runtime_object_seal_sha256="6" * 64,
        words=tuple(
            SimpleNamespace(
                runtime_address=address,
                runtime_value=address + 0x1000,
                runtime_value_sha256=f"{ordinal + 10:064x}",
            )
            for ordinal, address in enumerate(loader_addresses)
        ),
    )
    class FakeLoaderPostFilterProof(_Artifact):
        pass

    loader_post_filter_proof = FakeLoaderPostFilterProof(
        b'{"source":"g6i10s1-post-filter-proof"}',
        runtime_object_seal_sha256="6" * 64,
        session_sha256="7" * 64,
        post_root_words_revalidated=True,
        _root_observation=loader_observation,
    )
    class FakeTerminalZeroObservation(_Artifact):
        pass

    terminal_zero_observation = FakeTerminalZeroObservation(
        b'{"source":"g6i10s2-observation"}',
        phase="root",
        word_count=3,
        _root_seal=bridge._terminal._inventory._root_seal,
    )

    class FakeTerminalZeroProof(_Artifact):
        pass

    terminal_zero_proof = FakeTerminalZeroProof(
        b'{"source":"g6i10s2-proof"}',
        session_sha256="7" * 64,
        post_root_words_zero=True,
        _root_observation=terminal_zero_observation,
    )
    terminal_zero_plan = _Artifact(
        b'{"source":"g6i10s2-plan"}',
        site_count=3,
        slot_count=3,
        session_sha256="7" * 64,
        _root_seal=bridge._terminal._inventory._root_seal,
    )
    terminal_zero_binding = _Artifact(
        b'{"source":"g6i10s2-binding"}',
        disposition_count=3,
        terminal_zero_dispositions_bound=True,
        independent_rules_emitted=False,
        verifier_authority=False,
        rollout_authority=False,
        test_evolution_authority=False,
    )
    loader_plan = _Artifact(
        b'{"source":"g6i10s1-plan"}',
        site_count=7,
        slot_count=5,
        runtime_object_seal_sha256="6" * 64,
        session_sha256="7" * 64,
        reads=tuple(
            SimpleNamespace(runtime_address=address)
            for address in loader_addresses
        ),
    )
    loader_targets = _Artifact(
        b'{"source":"g6i10s1-targets"}',
        site_count=7,
        slot_count=5,
        runtime_words_observed=True,
        runtime_targets_bound=True,
        every_target_required_owner_executable=True,
        targets=tuple(
            SimpleNamespace(
                target=SimpleNamespace(object_index=object_index)
            )
            for object_index in audit.EXPECTED_G6I10S1_TARGET_OBJECT_INDEXES
        ),
        post_root_slot_immutability_bound=False,
        independent_rules_emitted=False,
        verifier_authority=False,
        rollout_authority=False,
        test_evolution_authority=False,
    )
    loader_terminal = _Artifact(
        b'{"source":"g6i10s1-terminal"}',
        site_count=7,
        slot_count=5,
        post_root_slot_immutability_bound=True,
        independent_rules_emitted=False,
        verifier_authority=False,
        rollout_authority=False,
        test_evolution_authority=False,
    )
    loader_rule_rows = tuple(
        SimpleNamespace(authority_kind="independent_trusted")
        for _ in range(7)
    )
    loader_rules = _Artifact(
        b'{"source":"g6i10s1-rules"}',
        rule_count=7,
        indirect_site_rules=loader_rule_rows,
        rule_sha256s=tuple(f"{index + 100:064x}" for index in range(7)),
        independent_rules_emitted=True,
        independent_indirect_rules_complete=False,
        verifier_authority=False,
        rollout_authority=False,
        test_evolution_authority=False,
    )

    class FakeLoaderReachability(_Artifact):
        pass

    loader_reachability = FakeLoaderReachability(
        b'{"source":"g6i10s1-reachability-private"}',
        rule_sha256s=tuple(
            f"{index + 1:064x}"
            for index in range(audit.EXPECTED_G6I10S1_COMBINED_RULE_COUNT)
        ),
        used_rule_sha256s=loader_rules.rule_sha256s,
        newly_bound_indirect_site_count=7,
        newly_reached_row_count=11,
        missing_independent_rule_count=494,
        reachable_row_count=196_499,
        reachable_indirect_site_count=597,
        bound_indirect_site_count=(
            audit.EXPECTED_G6I10S1_COMBINED_BOUND_SITE_COUNT
        ),
        complete_decoder_graph=False,
        verifier_authority=False,
        rollout_authority=False,
        test_evolution_authority=False,
        non_authoritative=True,
    )
    loader_reachability._publication = (
        b'{"source":"g6i10s1-reachability"}'
    )
    monkeypatch.setattr(
        audit, "LazyJumpSlotRuleReachabilityInventory", FakeReachability
    )
    monkeypatch.setattr(
        audit,
        "LoaderRelroHookRuleReachabilityInventory",
        FakeLoaderReachability,
    )
    monkeypatch.setattr(
        audit,
        "LoaderRelroHookPostFilterProof",
        FakeLoaderPostFilterProof,
    )
    monkeypatch.setattr(
        audit,
        "RelocationAbsentTerminalZeroRootObservation",
        FakeTerminalZeroObservation,
    )
    monkeypatch.setattr(
        audit,
        "RelocationAbsentTerminalZeroPostFilterProof",
        FakeTerminalZeroProof,
    )

    def upstream(*_args: object, **kwargs: object) -> dict[str, object]:
        calls.append(("upstream", kwargs))
        assert "decoder_terminal_memory_consumer" not in kwargs
        progress = kwargs.get("progress")
        if callable(progress):
            progress("live_start")
            progress("live_complete")
        object_bytes_consumer = kwargs.get("decoder_object_bytes_consumer")
        if callable(object_bytes_consumer):
            object_bytes_consumer(
                bridge._terminal._inventory._root_seal,
                object_bytes_snapshot,
            )
        observed_root = kwargs["decoder_root_memory_consumer"](
            bridge._terminal._inventory._root_seal,
            object_bytes_snapshot,
            lambda _address, size: b"\x01" * size,
        )
        assert observed_root is loader_observation
        observed_monitor_plan = kwargs.get("asan_writer_monitor_plan")
        if observed_monitor_plan is None:
            assert kwargs["loader_relro_hook_monitor"] is True
            assert kwargs["terminal_zero_callback_monitor"] is True
        else:
            assert "loader_relro_hook_monitor" not in kwargs
            assert "terminal_zero_callback_monitor" not in kwargs
        loader_proof_consumer = kwargs.get(
            "loader_relro_hook_proof_consumer"
        )
        if callable(loader_proof_consumer):
            loader_proof_consumer(loader_post_filter_proof)
        terminal_consumer = kwargs.get("terminal_zero_callback_consumer")
        if callable(terminal_consumer):
            terminal_consumer(
                terminal_zero_observation,
                terminal_zero_proof,
            )
        calls.append(("transport_closed", None))
        session_consumer = kwargs.get("lazy_jump_slot_session_consumer")
        if session_consumer is not None:
            session_consumer(
                bridge,
                bridge._state,
                startup_previous_state,
                live_plan,
                live_plan._state,
                ordinary,
                ordinary._state,
                pre,
                post,
            )
        result: dict[str, object] = {"evidence_sha256": "5" * 64}
        if observed_monitor_plan is not None:
            assert observed_monitor_plan is asan_writer_monitor_plan
            observations = [
                {
                    "ordinal": ordinal,
                    "runtime_slot_address": registration.runtime_slot_address,
                    "writer_return_runtime_address": (
                        registration.writer_return_runtime_address
                    ),
                    "written_value": 0x73000000 + ordinal,
                    "post_store_rip": (
                        asan_writer_monitor_plan.writer_post_store_rips[
                            ordinal & 1
                        ]
                    ),
                    "entry_trap_code": 128,
                    "write_trap_code": write_trap_code,
                }
                for ordinal, registration in enumerate(
                    asan_writer_monitor_plan.registrations
                )
            ]
            if callable(asan_observation_mutator):
                observations = asan_observation_mutator(observations)
            observation_consumer = kwargs.get(
                "asan_writer_observation_consumer"
            )
            assert callable(observation_consumer)
            assert kwargs.get("validated_live_capture_only") is True
            assert "lazy_jump_slot_session_consumer" not in kwargs
            assert "loader_relro_hook_monitor" not in kwargs
            assert "terminal_zero_callback_monitor" not in kwargs
            observation_consumer(observations)
            transcript_consumer = kwargs.get(
                "asan_write_transcript_consumer"
            )
            assert callable(transcript_consumer)
            if emit_write_transcript:
                transcript_consumer(asan_write_transcript)
            result["asan_writer_runtime_observations"] = observations
        return result

    monkeypatch.setattr(audit.g6i10l, "run", upstream)
    monkeypatch.setattr(
        audit,
        "_build_asan_interceptor_writer_plan_from_validated_census",
        lambda observed, observed_state: (
            (asan_writer_static_plan, asan_writer_static_plan._state)
            if observed is g6i10s and observed_state is g6i10s._state
            else pytest.fail("wrong G6I10S3 static-plan source")
        ),
    )
    monkeypatch.setattr(
        audit,
        "_build_asan_interceptor_writer_monitor_plan_from_validated_static_plan",
        lambda observed, observed_state: (
            (asan_writer_monitor_plan, asan_writer_monitor_plan._state)
            if (
                observed is asan_writer_static_plan
                and observed_state is asan_writer_static_plan._state
            )
            else pytest.fail("wrong G6I10S3 monitor-plan source")
        ),
    )
    monkeypatch.setattr(
        audit,
        "build_asan_interceptor_write_history_plan",
        lambda observed: (
            asan_write_history_plan
            if observed is asan_writer_monitor_plan
            else pytest.fail("wrong G6I10S3 history-plan source")
        ),
    )
    monkeypatch.setattr(
        audit,
        "capture_asan_interceptor_terminal_words",
        lambda observed_plan, observed_root, retained, _read: (
            asan_terminal_observation
            if (
                observed_plan is asan_writer_monitor_plan
                and observed_root
                is bridge._terminal._inventory._root_seal
                and retained is object_bytes_snapshot
            )
            else pytest.fail("wrong ASan terminal capture sources")
        ),
    )
    monkeypatch.setattr(
        audit,
        "bind_asan_interceptor_terminal_targets",
        lambda observed_plan, observed_root, observed_rows: (
            asan_terminal_binding
            if (
                observed_plan is asan_writer_monitor_plan
                and observed_root is asan_terminal_observation
                and len(observed_rows) == 11
            )
            else pytest.fail("wrong ASan terminal binding sources")
        ),
    )
    monkeypatch.setattr(
        audit,
        "bind_asan_interceptor_write_history",
        lambda observed_plan, observed_transcript, observed_terminal: (
            asan_history_binding
            if (
                observed_plan is asan_write_history_plan
                and observed_transcript is asan_write_transcript
                and observed_terminal is asan_terminal_binding
            )
            else pytest.fail("wrong ASan write-history binding sources")
        ),
    )
    monkeypatch.setattr(
        audit,
        "_bind_relocation_absent_rip_object_bytes",
        lambda observed, retained: (
            object_bytes_snapshot
            if (
                observed is bridge._terminal._inventory._root_seal
                and retained is object_bytes_snapshot
                and calls[-1][0] == "upstream"
            )
            else pytest.fail("wrong root seal")
        ),
    )

    def bind_g6i10m(
        observed: object,
        observed_state: bytes,
        **kwargs: object,
    ) -> object:
        assert observed is bridge
        assert observed_state == bridge._state
        calls.append(("g6i10m", kwargs["deadline_monotonic"]))
        return g6i10m

    def bind_g6i10o(
        observed: object, observed_state: bytes, **kwargs: object
    ) -> object:
        assert observed is g6i10m
        assert observed_state == g6i10m._state
        calls.append(("g6i10o", kwargs["deadline_monotonic"]))
        return g6i10o

    def bind_startup(
        observed_bridge: object,
        observed_g6i10o: object,
        **kwargs: object,
    ) -> tuple[object, bytes]:
        assert observed_bridge is bridge
        assert observed_g6i10o is g6i10o
        assert kwargs["frontier_state"] == bridge._state
        assert kwargs["glob_state"] == g6i10o._state
        calls.append(("startup_binding", kwargs["deadline_monotonic"]))
        return startup_binding, b'{"source":"startup-binding"}'

    def extend_startup(
        observed: object, **kwargs: object
    ) -> tuple[object, bytes]:
        assert observed is startup_binding
        assert kwargs["previous_state"] == startup_previous_state
        assert kwargs["binding_state"] == b'{"source":"startup-binding"}'
        calls.append(("startup_reachability", kwargs["deadline_monotonic"]))
        return startup_reachability, b'{"source":"startup-reachability"}'

    def bind_planning(
        observed_policy: object,
        observed_g6i10m: object,
        observed_ordinary: object,
        **kwargs: object,
    ) -> tuple[object, bytes]:
        assert observed_policy is policy
        assert observed_g6i10m is g6i10m
        assert observed_ordinary is ordinary_plan
        assert kwargs == {
            "g6i10m_state": g6i10m._state,
            "ordinary_protection_state": ordinary_plan._state,
        }
        calls.append(("planning", None))
        return planning, planning._state

    def bind_terminal(
        observed_live: object,
        observed_planning: object,
        observed_ordinary: object,
        **kwargs: object,
    ) -> object:
        assert observed_live is live_plan
        assert observed_planning is planning
        assert observed_ordinary is ordinary
        assert kwargs == {
            "live_plan_state": live_plan._state,
            "planning_plan_state": planning._state,
            "ordinary_state": ordinary._state,
            "pre_observations": pre,
            "post_observations": post,
            "extra_mprotect_call_count": 0,
        }
        calls.append(("terminal", None))
        return terminal, terminal._state

    def bind_rules(
        previous: object,
        observed: object,
        **kwargs: object,
    ) -> tuple[object, bytes]:
        assert previous is startup_reachability
        assert observed is terminal
        assert kwargs == {
            "previous_state": b'{"source":"startup-reachability"}',
            "terminal_state": terminal._state,
            "ordinary_state": b'{"source":"ordinary"}',
        }
        calls.append(("rules", None))
        return binding, binding._state

    def extend_rules(
        observed: object, **kwargs: object
    ) -> tuple[object, bytes]:
        assert observed is binding
        assert kwargs["previous_state"] == b'{"source":"startup-reachability"}'
        assert kwargs["binding_state"] == binding._state
        calls.append(("reachability", kwargs["deadline_monotonic"]))
        return reachability, reachability._publication

    def bind_g6i10s(
        observed_reachability: object,
        observed_reachability_state: bytes,
        observed_g6i10m: object,
        observed_g6i10m_state: bytes,
        **kwargs: object,
    ) -> tuple[object, bytes]:
        assert observed_reachability is reachability
        assert observed_reachability_state == reachability._publication
        assert observed_g6i10m is g6i10m
        assert observed_g6i10m_state == g6i10m._state
        assert kwargs["object_bytes_snapshot"] is object_bytes_snapshot
        calls.append(("g6i10s", kwargs["deadline_monotonic"]))
        return g6i10s, g6i10s._state

    monkeypatch.setattr(
        audit,
        "_bind_nonzero_addend_rip_slot_monitor_plan_from_validated_session_bridge",
        bind_g6i10m,
    )
    monkeypatch.setattr(
        audit,
        "_bind_glob_dat_rip_slot_plan_from_validated_g6i10m",
        bind_g6i10o,
    )
    monkeypatch.setattr(
        audit, "_bind_startup_singleton_rule_from_validated_sources", bind_startup
    )
    monkeypatch.setattr(
        audit,
        "_extend_startup_singleton_rule_reachability_from_validated_sources",
        extend_startup,
    )
    monkeypatch.setattr(
        audit,
        "_bind_lazy_jump_slot_monitor_plan_from_validated_sources",
        bind_planning,
    )
    monkeypatch.setattr(
        audit,
        "_bind_lazy_jump_slot_terminal_immutability_from_validated_sources",
        bind_terminal,
    )
    monkeypatch.setattr(
        audit,
        "_bind_lazy_jump_slot_independent_rules_from_validated_sources",
        bind_rules,
    )
    monkeypatch.setattr(
        audit,
        "_extend_lazy_jump_slot_rule_reachability_from_validated_sources",
        extend_rules,
    )
    monkeypatch.setattr(
        audit,
        "_build_relocation_absent_rip_census_from_validated_sources",
        bind_g6i10s,
    )
    monkeypatch.setattr(
        audit,
        "capture_loader_relro_hook_root_words",
        lambda observed, read_memory, phase="root": (
            loader_observation
            if (
                phase == "root"
                and
                observed is bridge._terminal._inventory._root_seal
                and read_memory(loader_addresses[0], 8) == b"\x01" * 8
            )
            else pytest.fail("wrong loader root observation inputs")
        ),
    )
    monkeypatch.setattr(
        audit,
        "_build_loader_relro_hook_read_plan_from_validated_census",
        lambda observed, observed_state: (
            (loader_plan, loader_plan._state)
            if observed is g6i10s and observed_state == g6i10s._state
            else pytest.fail("wrong G6I10S1 plan source")
        ),
    )
    monkeypatch.setattr(
        audit,
        "_build_relocation_absent_terminal_zero_read_plan_from_validated_census",
        lambda observed, observed_state: (
            (terminal_zero_plan, terminal_zero_plan._state)
            if observed is g6i10s and observed_state == g6i10s._state
            else pytest.fail("wrong G6I10S2 plan source")
        ),
    )
    monkeypatch.setattr(
        audit,
        "_bind_relocation_absent_terminal_zero_from_validated_sources",
        lambda observed_plan, plan_state, observed_words, words_state,
        observed_proof, proof_state: (
            (terminal_zero_binding, terminal_zero_binding._state)
            if (
                observed_plan is terminal_zero_plan
                and plan_state is terminal_zero_plan._state
                and observed_words is terminal_zero_observation
                and words_state is terminal_zero_observation._state
                and observed_proof is terminal_zero_proof
                and proof_state is terminal_zero_proof._state
            )
            else pytest.fail("wrong G6I10S2 binding sources")
        ),
    )
    monkeypatch.setattr(
        audit,
        "_bind_loader_relro_hook_targets_from_validated_sources",
        lambda observed_plan, observed_words, **kwargs: (
            (loader_targets, loader_targets._state)
            if (
                observed_plan is loader_plan
                and observed_words is loader_observation
                and kwargs["plan_state"] == loader_plan._state
                and kwargs["observation_state"] == loader_observation._state
            )
            else pytest.fail("wrong G6I10S1 target sources")
        ),
    )
    monkeypatch.setattr(
        audit,
        "_bind_loader_relro_hook_terminal_from_validated_sources",
        lambda observed_targets, observed_proof, observed_lazy, **kwargs: (
            (loader_terminal, loader_terminal._state)
            if (
                observed_targets is loader_targets
                and observed_proof is loader_post_filter_proof
                and observed_lazy is terminal
                and kwargs["binding_state"] == loader_targets._state
                and kwargs["post_filter_proof_state"]
                == loader_post_filter_proof._state
                and kwargs["lazy_terminal_state"] == terminal._state
            )
            else pytest.fail("wrong G6I10S1 terminal sources")
        ),
    )
    monkeypatch.setattr(
        audit,
        "_bind_loader_relro_hook_rules_from_validated_terminal",
        lambda observed, **kwargs: (
            (loader_rules, loader_rules._state)
            if (
                observed is loader_terminal
                and kwargs["terminal_state"] == loader_terminal._state
            )
            else pytest.fail("wrong G6I10S1 rule source")
        ),
    )

    def extend_loader_rules(
        observed_previous: object,
        observed_binding: object,
        **kwargs: object,
    ) -> tuple[object, bytes]:
        assert observed_previous is reachability
        assert observed_binding is loader_rules
        assert kwargs["previous_state"] == reachability._publication
        assert kwargs["binding_state"] == loader_rules._state
        calls.append(
            ("loader_reachability", kwargs["deadline_monotonic"])
        )
        return loader_reachability, loader_reachability._publication

    monkeypatch.setattr(
        audit,
        "_extend_loader_relro_hook_rule_reachability_from_validated_sources",
        extend_loader_rules,
    )
    calls.append(("source_counts", (g6i10m, g6i10o, reachability)))
    return calls


def test_run_composes_exact_session_and_rule_lineage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = _install(monkeypatch)
    result = audit.run(**_sources(tmp_path))  # type: ignore[arg-type]
    source_counts = calls.pop(0)
    assert source_counts[0] == "source_counts"
    assert [name for name, _value in calls] == [
        "upstream",
        "transport_closed",
        "g6i10m",
        "g6i10o",
        "startup_binding",
        "startup_reachability",
        "planning",
        "terminal",
        "rules",
        "reachability",
        "g6i10s",
        "upstream",
        "transport_closed",
        "loader_reachability",
    ]
    upstream_calls = [
        value for name, value in calls if name == "upstream"
    ]
    assert [call["replay_timeout"] for call in upstream_calls] == [600, 900]
    assert [call.get("asan_writer_held_timeout") for call in upstream_calls] == [
        None,
        2400,
    ]
    deadline = calls[2][1]
    assert type(deadline) is float
    assert all(
        value == deadline
        for name, value in calls
        if name
        in {
            "g6i10m",
            "g6i10o",
            "startup_binding",
            "startup_reachability",
            "reachability",
            "g6i10s",
            "loader_reachability",
        }
    )
    g6i10m, g6i10o, reachability = source_counts[1]
    assert g6i10m.canonical_call_count == 0
    assert g6i10o.canonical_call_count == 0
    assert reachability.canonical_call_count == 0
    assert result["schema"] == audit.SCHEMA
    assert result["evidence"]["predecessor_schema"] == audit.PREDECESSOR_SCHEMA
    assert result["evidence"]["predecessor_backend"] == audit.PREDECESSOR_BACKEND
    assert result["lazy_rule_count"] == 10
    assert result["loader_relro_rule_count"] == 7
    assert result["combined_rule_count"] == 185
    assert result["newly_bound_indirect_site_count"] == 7
    assert result["newly_reached_row_count"] == 11
    assert result["g6i10s_site_count"] == 27
    assert result["g6i10s_slot_count"] == 19
    assert (
        result["evidence"]["g6i10s3_monitor_plan_evidence"]["source"]
        == "g6i10s3-monitor-plan"
    )
    assert (
        result["evidence"]["g6i10s3_history_plan_evidence"]["source"]
        == "g6i10s3-history-plan"
    )
    assert result["evidence"]["g6i10s3_runtime_observation_count"] == 11
    assert result["evidence"]["g6i10s3_runtime_writes_observed"] is True
    assert (
        result["evidence"]["g6i10s3_write_transcript_evidence"]["source"]
        == "g6i10s3-write-transcript"
    )
    assert (
        result["evidence"]["g6i10s3_decoded_write_footprints_bound"] is True
    )
    assert (
        result["evidence"]["g6i10s3_complete_write_history_bound"] is True
    )
    assert (
        result["evidence"]["g6i10s3_history_binding_evidence"]["source"]
        == "g6i10s3-history-binding"
    )
    assert result["evidence"]["g6i10s3_terminal_targets_bound"] is True
    assert (
        result["evidence"]["g6i10s3_terminal_root_observation_evidence"][
            "source"
        ]
        == "g6i10s3-terminal-observation"
    )
    assert (
        result["evidence"]["g6i10s3_terminal_binding_evidence"]["source"]
        == "g6i10s3-terminal-binding"
    )
    assert (
        result["evidence"]["g6i10s1_plan_evidence"]["source"]
        == "g6i10s1-plan"
    )
    assert (
        result["evidence"]["g6i10s1_root_observation_evidence"]["source"]
        == "g6i10s1-observation"
    )
    assert (
        result["evidence"]["g6i10s1_post_filter_proof_evidence"]["source"]
        == "g6i10s1-post-filter-proof"
    )
    assert (
        result["evidence"]["g6i10s1_target_binding_evidence"]["source"]
        == "g6i10s1-targets"
    )
    assert (
        result["evidence"]["g6i10s1_terminal_binding_evidence"]["source"]
        == "g6i10s1-terminal"
    )
    assert (
        result["evidence"]["g6i10s1_rule_binding_evidence"]["source"]
        == "g6i10s1-rules"
    )
    assert (
        result["evidence"]["g6i10s1_reachability_evidence"]["source"]
        == "g6i10s1-reachability"
    )
    assert result["reachable_indirect_site_count"] == 597
    assert result["bound_indirect_site_count"] == 103
    assert result["missing_independent_rule_count"] == 494
    assert result["non_authoritative"] is True


def test_run_rejects_missing_g6i10s3_write_transcript(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install(monkeypatch, emit_write_transcript=False)
    with pytest.raises(
        audit.G6I10RLazyJumpSlotError,
        match="not consumed exactly once",
    ):
        audit.run(**_sources(tmp_path))  # type: ignore[arg-type]


def test_run_rejects_authoritative_g6i10s3_write_transcript(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install(monkeypatch, transcript_complete_history_bound=True)
    with pytest.raises(
        audit.G6I10RLazyJumpSlotError,
        match="non-authoritative contract",
    ):
        audit.run(**_sources(tmp_path))  # type: ignore[arg-type]


def test_run_rejects_lookalike_g6i10s3_write_transcript(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install(monkeypatch, transcript_exact_type=False)
    with pytest.raises(
        audit.G6I10RLazyJumpSlotError,
        match="lacks exact canonical evidence",
    ):
        audit.run(**_sources(tmp_path))  # type: ignore[arg-type]


def test_run_rejects_stale_g6i10s3_history_plan(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install(monkeypatch, history_plan_valid=False)
    with pytest.raises(
        audit.G6I10RLazyJumpSlotError,
        match="history plan changed",
    ):
        audit.run(**_sources(tmp_path))  # type: ignore[arg-type]


def test_run_serializes_large_write_transcript_only_for_mutation_check(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = 0
    original = _Artifact.canonical_bytes

    def counted(self: _Artifact, deadline: float | None = None) -> bytes:
        nonlocal calls
        if self._state == b'{"source":"g6i10s3-write-transcript"}':
            calls += 1
        return original(self, deadline)

    monkeypatch.setattr(_Artifact, "canonical_bytes", counted)
    _install(monkeypatch)
    audit.run(**_sources(tmp_path))  # type: ignore[arg-type]

    assert calls == 2


def test_run_requires_one_exact_session_capture(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        audit.g6i10l,
        "run",
        lambda *_args, **_kwargs: {"evidence_sha256": "5" * 64},
    )
    with pytest.raises(
        audit.G6I10RLazyJumpSlotError, match="one exact v5d9j session"
    ):
        audit.run(**_sources(tmp_path))  # type: ignore[arg-type]


def test_run_rejects_rule_count_as_bound_site_count(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install(monkeypatch, bound_site_count=178)
    with pytest.raises(
        audit.G6I10RLazyJumpSlotError, match="reachability"
    ):
        audit.run(**_sources(tmp_path))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("site_count", "slot_count"), ((28, 19), (27, 20))
)
def test_run_rejects_g6i10s_count_drift(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    site_count: int,
    slot_count: int,
) -> None:
    _install(
        monkeypatch,
        g6i10s_site_count=site_count,
        g6i10s_slot_count=slot_count,
    )
    with pytest.raises(
        audit.G6I10RLazyJumpSlotError, match="exact count boundary"
    ):
        audit.run(**_sources(tmp_path))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "mutator",
    (
        lambda rows: rows[:-1],
        lambda rows: list(reversed(rows)),
        lambda rows: [
            {**row, "runtime_slot_address": 0xBAD}
            if index == 3
            else row
            for index, row in enumerate(rows)
        ],
        lambda rows: [
            {**row, "written_value": 0}
            if index == 4
            else row
            for index, row in enumerate(rows)
        ],
        lambda rows: [
            {**row, "post_store_rip": 0xBAD}
            if index == 5
            else row
            for index, row in enumerate(rows)
        ],
        lambda rows: [
            {**row, "ordinal": False}
            if index == 0
            else row
            for index, row in enumerate(rows)
        ],
        lambda rows: [
            {**row, "write_trap_code": 1}
            if index == 2
            else row
            for index, row in enumerate(rows)
        ],
        lambda rows: [
            {**row, "unexpected": True}
            if index == 6
            else row
            for index, row in enumerate(rows)
        ],
    ),
)
def test_run_rejects_spliced_g6i10s3_runtime_observations(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mutator: object,
) -> None:
    _install(monkeypatch, asan_observation_mutator=mutator)
    with pytest.raises(
        audit.G6I10RLazyJumpSlotError,
        match="runtime observations crossed their exact plan",
    ):
        audit.run(**_sources(tmp_path))  # type: ignore[arg-type]


@pytest.mark.parametrize("write_trap_code", (2, 4))
def test_run_accepts_capability_bound_writer_stop_codes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    write_trap_code: int,
) -> None:
    _install(monkeypatch, write_trap_code=write_trap_code)

    result = audit.run(**_sources(tmp_path))  # type: ignore[arg-type]

    assert all(
        row["write_trap_code"] == write_trap_code
        for row in result["evidence"]["g6i10s3_runtime_observations"]
    )


def test_run_emits_bounded_ordered_progress(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install(monkeypatch)
    messages: list[str] = []
    audit.run(  # type: ignore[arg-type]
        **_sources(tmp_path),
        progress=messages.append,
    )
    phases = [message.split()[1] for message in messages]
    assert phases == [
        "phase=upstream_start",
        "phase=upstream_live_start",
        "phase=upstream_live_complete",
        "phase=upstream_complete",
        "phase=g6i10m_complete",
        "phase=g6i10o_complete",
        "phase=startup_binding_complete",
        "phase=startup_reachability_complete",
        "phase=planning_complete",
        "phase=terminal_complete",
        "phase=rules_complete",
        "phase=lazy_reachability_complete",
        "phase=g6i10s_complete",
        "phase=g6i10s3_monitor_plan_complete",
        "phase=g6i10s3_runtime_session_start",
        "phase=g6i10s3_runtime_live_start",
        "phase=g6i10s3_runtime_live_complete",
        "phase=g6i10s3_runtime_complete",
        "phase=g6i10s2_plan_complete",
        "phase=g6i10s2_terminal_zero_complete",
        "phase=g6i10s1_plan_complete",
        "phase=g6i10s1_sources_complete",
        "phase=g6i10s1_targets_complete",
        "phase=g6i10s1_terminal_complete",
        "phase=g6i10s1_rules_complete",
        "phase=g6i10s1_reachability_complete",
        "phase=g6i10s1_root_observation_complete",
        "phase=result_complete",
    ]
    assert all(
        message.startswith("g6i10s3 phase=")
        and " elapsed_seconds=" in message
        and "\n" not in message
        for message in messages
    )


def test_run_rejects_noncallable_progress(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="runtime configuration"):
        audit.run(  # type: ignore[arg-type]
            **_sources(tmp_path),
            progress="not-callable",
        )


def test_run_propagates_progress_failure_before_upstream(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        audit.g6i10l,
        "run",
        lambda *_args, **_kwargs: pytest.fail("upstream must not start"),
    )

    def fail(_message: str) -> None:
        raise RuntimeError("progress sink failed")

    with pytest.raises(RuntimeError, match="progress sink failed"):
        audit.run(  # type: ignore[arg-type]
            **_sources(tmp_path),
            progress=fail,
        )


def test_write_atomic_replaces_complete_canonical_artifact(
    tmp_path: Path,
) -> None:
    output = tmp_path / "nested" / "evidence.json"
    output.parent.mkdir()
    output.write_text("old", encoding="ascii")
    payload = {"schema": audit.SCHEMA, "supported": True}
    audit._write_atomic(output, payload)
    assert json.loads(output.read_text(encoding="ascii")) == payload
    assert list(output.parent.glob(f".{output.name}.*")) == []


def test_parse_args_defaults_to_g6i10s3_output(tmp_path: Path) -> None:
    args = audit.parse_args([
        str(tmp_path / "history.gz"),
        "--history-capture-sha256",
        "1" * 64,
        "--evidence-carrier",
        str(tmp_path / "carrier.gz"),
        "--evidence-carrier-sha256",
        "2" * 64,
    ])
    assert args.output == Path(
        ".logs/2026-07-30-g6i10s3-mutable-asan.json"
    )
    assert args.replay_timeout == 600
    assert args.runtime_replay_timeout == 900
    assert args.asan_writer_held_timeout is None


def test_main_publishes_progress_to_stderr_without_artifact_stdout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output = tmp_path / "result.json"
    payload = {"schema": audit.SCHEMA, "supported": True}

    def fake_run(*_args: object, **kwargs: object) -> dict[str, object]:
        kwargs["progress"]("g6i10s3 phase=result_complete elapsed_seconds=1.000")
        return payload

    monkeypatch.setattr(audit, "run", fake_run)
    assert (
        audit.main([
            str(tmp_path / "history.gz"),
            "--history-capture-sha256",
            "1" * 64,
            "--coverage-capture",
            str(tmp_path / "coverage.gz"),
            "--coverage-capture-sha256",
            "2" * 64,
            "--evidence-carrier",
            str(tmp_path / "carrier.gz"),
            "--evidence-carrier-sha256",
            "3" * 64,
            "--output",
            str(output),
        ])
        == 0
    )
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines() == [
        "g6i10s3 phase=result_complete elapsed_seconds=1.000",
        "g6i10s3 phase=artifact_published",
    ]
    assert json.loads(output.read_text(encoding="ascii")) == payload


@pytest.mark.parametrize("postprocess_timeout", (0, 10801, True))
def test_run_rejects_invalid_postprocess_timeout(
    tmp_path: Path, postprocess_timeout: object
) -> None:
    sources = _sources(tmp_path)
    sources["postprocess_timeout"] = postprocess_timeout
    with pytest.raises(ValueError, match="runtime configuration"):
        audit.run(**sources)  # type: ignore[arg-type]


@pytest.mark.parametrize("held_timeout", (0, 10801, True))
def test_run_rejects_invalid_asan_writer_held_timeout(
    tmp_path: Path, held_timeout: object
) -> None:
    sources = _sources(tmp_path)
    sources["asan_writer_held_timeout"] = held_timeout
    with pytest.raises(ValueError, match="configuration is malformed"):
        audit.run(**sources)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("replay_timeout", 601),
        ("runtime_replay_timeout", 901),
        ("runtime_replay_timeout", True),
    ),
)
def test_run_rejects_invalid_split_replay_timeout(
    tmp_path: Path, field: str, value: object
) -> None:
    sources = _sources(tmp_path)
    sources[field] = value
    with pytest.raises(ValueError, match="runtime configuration"):
        audit.run(**sources)  # type: ignore[arg-type]
