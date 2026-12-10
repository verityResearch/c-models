"""Contracts for the G6I10L live/replay RIP-frontier provenance audit."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from audits import forward_edge_g6i10l_rip_frontier_provenance as audit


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
        "container_image": "image",
        "cc": "gcc",
    }


def _evidence(*, newly_reached: int = 4) -> dict[str, object]:
    return {
        "backend": audit.PROVENANCE_BACKEND,
        "counts": {
            "prior_rip_sites": 96,
            "current_rip_sites": 66,
            "promoted_rip_sites": 34,
            "retained_observed_history": 16,
            "retained_registry_absent": 46,
            "newly_reached": newly_reached,
            "unique_slots": 55,
            "shared_slots": 8,
            "mixed_provenance_slots": 1,
        },
        "flags": {
            "exact_frontier_transition_bound": True,
            "slot_alias_groups_complete": True,
            "per_site_reachability_predecessor_bound": False,
            "independent_rules_emitted": False,
            "target_inference_performed": False,
            "complete_decoder_graph": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "non_authoritative": True,
        },
    }


def _install(
    monkeypatch: pytest.MonkeyPatch,
    evidence: dict[str, object],
    *,
    before_consumer: object | None = None,
    observed_deadlines: list[float] | None = None,
    startup_bind_deadlines: list[float] | None = None,
    startup_canonical_deadlines: list[float] | None = None,
    census_timeouts: list[float] | None = None,
    wrong_resolver_type: bool = False,
    live_result_extra: dict[str, object] | None = None,
):
    previous = object()
    resolver = object.__new__(
        audit.MissingRipResolverRuleReachabilityInventory
    )
    object.__setattr__(resolver, "_previous", previous)
    current = SimpleNamespace(
        _source=SimpleNamespace(
            _inventory=object() if wrong_resolver_type else resolver,
        ),
    )
    monkeypatch.setattr(
        audit.MissingRipResolverRuleReachabilityInventory,
        "_unsigned_bytes",
        lambda self, _deadline=None: (
            b'{"source":"startup-previous"}'
            if self is resolver
            else (_ for _ in ()).throw(AssertionError())
        ),
    )
    calls: list[dict[str, object]] = []
    terminal_bridge = object.__new__(audit.NonzeroAddendTerminalSessionBridge)
    frontier_bridge = object.__new__(audit.NonzeroAddendFrontierSessionBridge)
    glob_terminal_bridge = object.__new__(audit.GlobDatTerminalSessionBridge)
    glob_frontier_bridge = object.__new__(audit.GlobDatFrontierSessionBridge)
    object.__setattr__(glob_frontier_bridge, "session_sha256", "d" * 64)
    startup_terminal_bridge = object.__new__(
        audit.StartupSingletonSessionBridge
    )
    startup_frontier_bridge = object.__new__(
        audit.StartupSingletonFrontierSessionBridge
    )
    object.__setattr__(startup_frontier_bridge, "session_sha256", "e" * 64)
    lazy_monitor = SimpleNamespace(canonical_bytes=lambda: b"lazy-monitor")
    lazy_ordinary = SimpleNamespace(canonical_bytes=lambda: b"lazy-ordinary")
    lazy_pre = tuple(
        SimpleNamespace(canonical_payload=lambda index=index: [index, "pre"])
        for index in range(10)
    )
    lazy_post = tuple(
        SimpleNamespace(
            canonical_payload=lambda index=index: [index, "post_kill_all"]
        )
        for index in range(10)
    )

    def run_probe(**kwargs: object) -> dict[str, object]:
        calls.append(kwargs)
        kwargs["resolver_frontier_census_consumer"](current)  # type: ignore[operator]
        terminal_consumer = kwargs.get("nonzero_addend_terminal_consumer")
        if callable(terminal_consumer):
            terminal_consumer(terminal_bridge)
        glob_consumer = kwargs.get("glob_dat_terminal_consumer")
        if callable(glob_consumer):
            glob_consumer(glob_terminal_bridge)
        startup_consumer = kwargs.get("startup_singleton_consumer")
        if callable(startup_consumer):
            startup_consumer(startup_terminal_bridge)
        lazy_consumer = kwargs.get("lazy_jump_slot_consumer")
        if callable(lazy_consumer):
            lazy_consumer(lazy_monitor, lazy_ordinary, lazy_pre, lazy_post)
        return {
            "supported": True,
            "missing_rip_resolver_g6i10k_evidence": {"schema": "g6i10k"},
            **(live_result_extra or {}),
        }

    closure = object.__new__(audit.MissingOperandRegistryObservationClosure)
    monkeypatch.setattr(audit.f6_probe, "run_probe", run_probe)
    monkeypatch.setattr(
        audit,
        "bind_partitioned_reachability",
        lambda source, **_kwargs: SimpleNamespace(source=source),
    )
    monkeypatch.setattr(
        audit,
        "bind_missing_operand_census",
        lambda partition, **_kwargs: SimpleNamespace(partition=partition),
    )
    def bind_observed(*_args: object, **kwargs: object) -> object:
        if observed_deadlines is not None:
            observed_deadlines.append(kwargs["deadline_monotonic"])  # type: ignore[arg-type]
        return object()

    monkeypatch.setattr(audit, "bind_observed_operand_provenance", bind_observed)
    monkeypatch.setattr(audit, "bind_missing_operand_observability", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(audit, "bind_registry_observation_closure", lambda *_args, **_kwargs: closure)
    monkeypatch.setattr(
        audit.MissingOperandRegistryObservationClosure,
        "canonical_chain_bytes",
        lambda self, _deadline=None: (
            (b'{"inventory":true}', b"observability", b"closure")
            if self is closure
            else (_ for _ in ()).throw(AssertionError())
        ),
    )

    def run_census(*_args: object, **kwargs: object) -> dict[str, object]:
        if census_timeouts is not None:
            census_timeouts.append(kwargs["timeout"])  # type: ignore[arg-type]
        if callable(before_consumer):
            before_consumer()
        kwargs["observed_operand_provenance_consumer"](object(), object())  # type: ignore[operator]
        return {"live_indirect_target_binding": {"binding_sha256": "4" * 64}}

    monkeypatch.setattr(audit.decoder_census, "run_census", run_census)
    raw = json.dumps(
        evidence,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    inventory = SimpleNamespace(
        backend=audit.PROVENANCE_BACKEND,
        _state_bytes=lambda _deadline=None: raw,
        canonical_bytes=lambda _deadline=None: pytest.fail(
            "freshly minted provenance was recanonicalized"
        ),
    )
    monkeypatch.setattr(
        audit,
        "bind_resolver_rip_frontier_provenance",
        lambda observed_current, observed_closure, **_kwargs: (
            inventory
            if observed_current is current and observed_closure is closure
            else (_ for _ in ()).throw(AssertionError())
        ),
    )
    monkeypatch.setattr(
        audit,
        "bind_nonzero_addend_frontier_session_bridge",
        lambda terminal, frontier, **_kwargs: (
            frontier_bridge
            if terminal is terminal_bridge and frontier is inventory
            else (_ for _ in ()).throw(AssertionError())
        ),
    )
    monkeypatch.setattr(
        audit.NonzeroAddendFrontierSessionBridge,
        "_state_bytes",
        lambda self: (
            b'{"bridge":true}'
            if self is frontier_bridge
            else (_ for _ in ()).throw(AssertionError())
        ),
    )
    monkeypatch.setattr(
        audit.NonzeroAddendFrontierSessionBridge,
        "canonical_bytes",
        lambda self, _deadline=None: (
            b'{"bridge":true}'
            if self is frontier_bridge
            else (_ for _ in ()).throw(AssertionError())
        ),
    )
    monkeypatch.setattr(
        audit,
        "bind_glob_dat_frontier_session_bridge",
        lambda terminal, frontier, **_kwargs: (
            glob_frontier_bridge
            if terminal is glob_terminal_bridge and frontier is inventory
            else (_ for _ in ()).throw(AssertionError())
        ),
    )
    monkeypatch.setattr(
        audit.GlobDatFrontierSessionBridge,
        "_state_bytes",
        lambda self: (
            b'{"glob_bridge":true}'
            if self is glob_frontier_bridge
            else (_ for _ in ()).throw(AssertionError())
        ),
    )

    def bind_startup(
        terminal: object,
        frontier: object,
        **kwargs: object,
    ) -> object:
        if startup_bind_deadlines is not None:
            startup_bind_deadlines.append(
                kwargs["deadline_monotonic"]  # type: ignore[arg-type]
            )
        if terminal is startup_terminal_bridge and frontier is inventory:
            return startup_frontier_bridge
        raise AssertionError

    monkeypatch.setattr(
        audit,
        "bind_startup_singleton_frontier_session_bridge",
        bind_startup,
    )
    monkeypatch.setattr(
        audit.StartupSingletonFrontierSessionBridge,
        "_state_bytes",
        lambda self: (
            b'{"startup_bridge":true}'
            if self is startup_frontier_bridge
            else (_ for _ in ()).throw(AssertionError())
        ),
    )

    def startup_canonical(self: object, deadline: float | None = None) -> bytes:
        if startup_canonical_deadlines is not None:
            startup_canonical_deadlines.append(deadline)  # type: ignore[arg-type]
        if (
            self is startup_frontier_bridge
            and self.session_sha256 == "e" * 64  # type: ignore[attr-defined]
        ):
            return b'{"startup_bridge":true}'
        return b'{"startup_bridge":"changed"}'

    monkeypatch.setattr(
        audit.StartupSingletonFrontierSessionBridge,
        "canonical_bytes",
        startup_canonical,
    )
    monkeypatch.setattr(
        audit.GlobDatFrontierSessionBridge,
        "canonical_bytes",
        lambda self, _deadline=None: (
            b'{"glob_bridge":true}'
            if self is glob_frontier_bridge
            and self.session_sha256 == "d" * 64
            else b'{"glob_bridge":"changed"}'
        ),
    )
    return calls


def test_run_refreshes_replay_deadline_after_live_capture(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    now = [0.0]
    deadlines: list[float] = []
    monkeypatch.setattr(audit.time, "monotonic", lambda: now[0])
    _install(
        monkeypatch,
        _evidence(),
        before_consumer=lambda: now.__setitem__(0, 700.0),
        observed_deadlines=deadlines,
    )

    audit.run(**_sources(tmp_path))  # type: ignore[arg-type]

    assert deadlines == [1300.0]


def test_run_caps_decoder_census_timeout_below_extended_replay_budget(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    census_timeouts: list[float] = []
    _install(
        monkeypatch,
        _evidence(),
        census_timeouts=census_timeouts,
    )
    sources = _sources(tmp_path)
    sources["replay_timeout"] = 900

    audit.run(**sources)  # type: ignore[arg-type]

    assert census_timeouts == [audit.decoder_census.MAX_TIMEOUT_SECONDS]


def test_run_requests_exact_live_and_replay_sources(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls = _install(monkeypatch, _evidence())

    observed: list[object] = []
    result = audit.run(  # type: ignore[arg-type]
        **_sources(tmp_path),
        frontier_session_consumer=observed.append,
    )

    assert calls[0]["resolver_frontier_census_capture"] is True
    assert calls[0]["resolver_rule_reachability_capture"] is True
    assert callable(calls[0]["resolver_frontier_census_consumer"])
    assert calls[0]["nonzero_addend_terminal_monitor_capture"] is True
    assert callable(calls[0]["nonzero_addend_terminal_consumer"])
    assert len(observed) == 1
    assert type(observed[0]) is audit.NonzeroAddendFrontierSessionBridge
    assert result["per_site_reachability_predecessor_bound"] is False
    assert result["independent_rules_emitted"] is False
    assert result["verifier_authority"] is False


def test_run_rejects_invented_asan_writer_observations_without_plan(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install(
        monkeypatch,
        _evidence(),
        live_result_extra={"asan_writer_runtime_observations": []},
    )

    with pytest.raises(
        audit.G6I10LRipFrontierProvenanceError,
        match="invented ASAN writer evidence",
    ):
        audit.run(**_sources(tmp_path))  # type: ignore[arg-type]


def test_run_binds_asan_writer_observations_to_exact_plan(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    observations = [{"ordinal": 0}, {"ordinal": 1}]
    plan = SimpleNamespace(registration_count=2, plan_sha256="9" * 64)
    calls = _install(
        monkeypatch,
        _evidence(),
        live_result_extra={
            "asan_writer_runtime_observations": observations,
        },
    )

    result = audit.run(  # type: ignore[arg-type]
        **_sources(tmp_path),
        asan_writer_monitor_plan=plan,
    )

    assert calls[0]["asan_writer_monitor_plan"] is plan
    assert result["asan_writer_monitor_plan_sha256"] == "9" * 64
    assert result["asan_writer_runtime_observations"] is observations


def test_run_delivers_asan_writer_observations_before_replay(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    observations = [{"ordinal": 0}, {"ordinal": 1}]
    plan = SimpleNamespace(registration_count=2, plan_sha256="9" * 64)
    consumed: list[list[object]] = []

    def require_pre_replay_delivery() -> None:
        assert consumed == [observations]
        assert consumed[0] is observations

    _install(
        monkeypatch,
        _evidence(),
        before_consumer=require_pre_replay_delivery,
        live_result_extra={
            "asan_writer_runtime_observations": observations,
        },
    )

    audit.run(  # type: ignore[arg-type]
        **_sources(tmp_path),
        asan_writer_monitor_plan=plan,
        asan_writer_observation_consumer=consumed.append,
    )

    assert consumed == [observations]
    assert consumed[0] is observations


def test_run_can_stop_after_validated_live_asan_capture(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    observations = [{"ordinal": 0}, {"ordinal": 1}]
    plan = SimpleNamespace(registration_count=2, plan_sha256="9" * 64)
    consumed: list[list[object]] = []
    transcript_consumer = lambda _transcript: None
    calls = _install(
        monkeypatch,
        _evidence(),
        before_consumer=lambda: pytest.fail("replay must not run"),
        live_result_extra={
            "asan_writer_runtime_observations": observations,
        },
    )

    result = audit.run(  # type: ignore[arg-type]
        **_sources(tmp_path),
        asan_writer_monitor_plan=plan,
        asan_writer_observation_consumer=consumed.append,
        asan_write_transcript_consumer=transcript_consumer,
        validated_live_capture_only=True,
    )

    assert len(calls) == 1
    assert calls[0]["startup_singleton_monitor_capture"] is True
    assert callable(calls[0]["startup_singleton_consumer"])
    assert calls[0]["lazy_jump_slot_monitor_capture"] is True
    assert callable(calls[0]["lazy_jump_slot_consumer"])
    assert calls[0]["loader_relro_hook_monitor"] is True
    assert calls[0]["terminal_zero_callback_monitor"] is True
    assert (
        calls[0]["asan_write_transcript_consumer"]
        is transcript_consumer
    )
    assert consumed == [observations]
    assert result == {
        "asan_writer_monitor_plan_sha256": "9" * 64,
        "asan_writer_runtime_observations": observations,
        "validated_live_capture_only": True,
        "complete_decoder_graph": False,
        "verifier_authority": False,
        "rollout_authority": False,
        "test_evolution_authority": False,
        "non_authoritative": True,
    }


@pytest.mark.parametrize("value", [None, 0, "yes"])
def test_run_rejects_inexact_validated_live_selector(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    value: object,
) -> None:
    _install(monkeypatch, _evidence())
    with pytest.raises(TypeError, match="validated_live_capture_only"):
        audit.run(  # type: ignore[arg-type]
            **_sources(tmp_path),
            validated_live_capture_only=value,  # type: ignore[arg-type]
        )


def test_run_rejects_unbound_validated_live_capture(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install(monkeypatch, _evidence())
    with pytest.raises(ValueError, match="isolated ASAN writer consumer"):
        audit.run(  # type: ignore[arg-type]
            **_sources(tmp_path),
            validated_live_capture_only=True,
        )


def test_run_rejects_provenance_consumer_on_validated_live_capture(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    plan = SimpleNamespace(registration_count=1, plan_sha256="9" * 64)
    _install(monkeypatch, _evidence())
    with pytest.raises(ValueError, match="isolated ASAN writer consumer"):
        audit.run(  # type: ignore[arg-type]
            **_sources(tmp_path),
            asan_writer_monitor_plan=plan,
            asan_writer_observation_consumer=lambda _rows: None,
            provenance_consumer=lambda _inventory: None,
            validated_live_capture_only=True,
        )


def test_run_rejects_asan_writer_observation_consumer_mutation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    observations = [{"ordinal": 0}, {"ordinal": 1}]
    plan = SimpleNamespace(registration_count=2, plan_sha256="9" * 64)
    _install(
        monkeypatch,
        _evidence(),
        live_result_extra={
            "asan_writer_runtime_observations": observations,
        },
    )

    with pytest.raises(
        audit.G6I10LRipFrontierProvenanceError,
        match="consumer changed exact evidence",
    ):
        audit.run(  # type: ignore[arg-type]
            **_sources(tmp_path),
            asan_writer_monitor_plan=plan,
            asan_writer_observation_consumer=lambda rows: rows.clear(),
        )


def test_run_rejects_disappeared_asan_writer_observations(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    plan = SimpleNamespace(registration_count=2, plan_sha256="9" * 64)
    _install(
        monkeypatch,
        _evidence(),
        live_result_extra={"asan_writer_runtime_observations": [{}]},
    )

    with pytest.raises(
        audit.G6I10LRipFrontierProvenanceError,
        match="observations disappeared",
    ):
        audit.run(  # type: ignore[arg-type]
            **_sources(tmp_path),
            asan_writer_monitor_plan=plan,
        )


def test_run_rejects_inexact_current_resolver_before_private_access(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install(monkeypatch, _evidence(), wrong_resolver_type=True)

    with pytest.raises(
        audit.G6I10LRipFrontierProvenanceError,
        match="inexact resolver frontier",
    ):
        audit.run(**_sources(tmp_path))  # type: ignore[arg-type]


def test_run_delivers_exact_glob_frontier_bridge_and_revalidates_consumer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls = _install(monkeypatch, _evidence())
    observed: list[object] = []

    audit.run(  # type: ignore[arg-type]
        **_sources(tmp_path),
        glob_dat_terminal_session_consumer=observed.append,
    )

    assert calls[0]["glob_dat_terminal_monitor_capture"] is True
    assert callable(calls[0]["glob_dat_terminal_consumer"])
    assert len(observed) == 1
    assert type(observed[0]) is audit.GlobDatFrontierSessionBridge

    def mutate(bridge: object) -> None:
        object.__setattr__(bridge, "session_sha256", "e" * 64)

    with pytest.raises(
        audit.G6I10LRipFrontierProvenanceError,
        match="consumer changed exact evidence",
    ):
        audit.run(  # type: ignore[arg-type]
            **_sources(tmp_path),
            glob_dat_terminal_session_consumer=mutate,
        )


def test_run_reuses_minted_state_then_revalidates_startup_frontier_consumer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    now = [100.0]

    def monotonic() -> float:
        now[0] += 1.0
        return now[0]

    monkeypatch.setattr(audit.time, "monotonic", monotonic)
    bind_deadlines: list[float] = []
    canonical_deadlines: list[float] = []
    calls = _install(
        monkeypatch,
        _evidence(),
        startup_bind_deadlines=bind_deadlines,
        startup_canonical_deadlines=canonical_deadlines,
    )
    observed: list[object] = []

    audit.run(  # type: ignore[arg-type]
        **_sources(tmp_path),
        startup_singleton_session_consumer=observed.append,
    )

    assert calls[0]["startup_singleton_monitor_capture"] is True
    assert callable(calls[0]["startup_singleton_consumer"])
    assert len(observed) == 1
    assert type(observed[0]) is audit.StartupSingletonFrontierSessionBridge
    assert len(bind_deadlines) == 1
    assert len(canonical_deadlines) == 1
    assert bind_deadlines[0] < canonical_deadlines[0]

    def mutate(bridge: object) -> None:
        object.__setattr__(bridge, "session_sha256", "f" * 64)

    with pytest.raises(
        audit.G6I10LRipFrontierProvenanceError,
        match="consumer changed exact evidence",
    ):
        audit.run(  # type: ignore[arg-type]
            **_sources(tmp_path),
            startup_singleton_session_consumer=mutate,
        )


def test_run_delivers_lazy_terminal_sources_with_validated_states(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls = _install(monkeypatch, _evidence())
    observed: list[tuple[object, ...]] = []
    object_bytes_consumer = lambda *_parts: None

    audit.run(  # type: ignore[arg-type]
        **_sources(tmp_path),
        lazy_jump_slot_session_consumer=lambda *parts: observed.append(parts),
        decoder_object_bytes_consumer=object_bytes_consumer,
    )

    assert calls[0]["startup_singleton_monitor_capture"] is True
    assert calls[0]["lazy_jump_slot_monitor_capture"] is True
    assert callable(calls[0]["lazy_jump_slot_consumer"])
    assert (
        calls[0]["decoder_object_bytes_consumer"]
        is object_bytes_consumer
    )
    assert len(observed) == 1
    assert len(observed[0]) == 9
    assert type(observed[0][0]) is audit.StartupSingletonFrontierSessionBridge
    assert type(observed[0][1]) is bytes
    assert type(observed[0][2]) is bytes
    assert type(observed[0][4]) is bytes
    assert type(observed[0][6]) is bytes
    assert len(observed[0][7]) == len(observed[0][8]) == 10


def test_run_delivers_the_validated_in_process_inventory_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install(monkeypatch, _evidence())
    observed: list[object] = []

    audit.run(  # type: ignore[arg-type]
        **_sources(tmp_path),
        provenance_consumer=observed.append,
    )

    assert len(observed) == 1
    assert observed[0].backend == audit.PROVENANCE_BACKEND


def test_run_emits_bounded_ordered_upstream_phases(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install(monkeypatch, _evidence())
    phases: list[str] = []

    audit.run(  # type: ignore[arg-type]
        **_sources(tmp_path),
        progress=phases.append,
    )

    assert phases == [
        "live_start",
        "live_complete",
        "prior_census_complete",
        "saved_replay_start",
        "observed_provenance_complete",
        "observability_complete",
        "registry_closure_complete",
        "saved_replay_complete",
        "provenance_complete",
        "terminal_bridge_complete",
    ]


def test_run_rejects_noncallable_progress(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install(monkeypatch, _evidence())
    with pytest.raises(TypeError, match="progress must be callable"):
        audit.run(  # type: ignore[arg-type]
            **_sources(tmp_path),
            progress=object(),  # type: ignore[arg-type]
        )


def test_run_rejects_count_or_authority_splice(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install(monkeypatch, _evidence(newly_reached=20))
    with pytest.raises(
        audit.G6I10LRipFrontierProvenanceError,
        match="authority boundary",
    ):
        audit.run(**_sources(tmp_path))  # type: ignore[arg-type]


def test_main_writes_canonical_json_atomically(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    payload = {"schema": audit.SCHEMA, "value": 1}
    monkeypatch.setattr(audit, "run", lambda *_args, **_kwargs: payload)
    output = tmp_path / "result.json"
    args = [
        "--history-capture", str(tmp_path / "history.gz"),
        "--history-capture-sha256", "1" * 64,
        "--coverage-capture", str(tmp_path / "coverage.gz"),
        "--coverage-capture-sha256", "2" * 64,
        "--evidence-carrier", str(tmp_path / "carrier.gz"),
        "--evidence-carrier-sha256", "3" * 64,
        "--output", str(output),
    ]
    assert audit.main(args) == 0
    assert json.loads(output.read_text()) == payload
