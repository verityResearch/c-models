"""Contracts for the G6I10N same-session terminal join audit."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from audits import forward_edge_g6i10n_nonzero_addend_terminal as audit
from strict_c_pipeline.src.verification.forward_edge_nonzero_addend_terminal_immutability import (
    NonzeroAddendTerminalObservation,
)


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


def _payload(*, authority: bool = False) -> dict[str, object]:
    return {
        "backend": audit.EVIDENCE_BACKEND,
        "flags": {
            "terminal_pre_revalidation_observed": True,
            "terminal_post_revalidation_observed": True,
            "post_root_slot_immutability_bound": True,
            "per_site_reachability_predecessor_bound": False,
            "independent_rules_emitted": False,
            "target_inference_performed": False,
            "registry_coverage_complete": False,
            "natural_history_bound": False,
            "global_history_bound": False,
            "gap_free_history": False,
            "independent_indirect_rules_complete": False,
            "boundary_reachability_complete": False,
            "exact_span_parity_bound": False,
            "complete_decoder_graph": False,
            "confinement_complete": False,
            "verifier_authority": authority,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "non_authoritative": True,
        },
    }


def _install(
    monkeypatch: pytest.MonkeyPatch,
    payload: dict[str, object],
    deadlines: list[tuple[str, float | None]] | None = None,
) -> list[dict[str, object]]:
    monitor = SimpleNamespace(slot_count=8)
    ordinary = object()
    observations = tuple(
        NonzeroAddendTerminalObservation(
            ordinal,
            0x1000 + ordinal * 8,
            0x2000 + ordinal,
            0x1000,
            0x2000,
            "r--p",
            "d" * 64,
            "pre",
        )
        for ordinal in range(8)
    )
    post = tuple(
        NonzeroAddendTerminalObservation(
            row.ordinal,
            row.runtime_address,
            row.expected_value,
            row.mapping_start,
            row.mapping_end,
            row.permissions,
            row.session_sha256,
            "post_kill_all",
        )
        for row in observations
    )
    calls: list[dict[str, object]] = []
    terminal = SimpleNamespace(
        _monitor=monitor,
        _ordinary=ordinary,
        _pre=observations,
        _post=post,
        _source_states=(
            b"census-state",
            b"monitor-state",
            b"ordinary-state",
            b"pre-state",
            b"post-state",
        ),
    )
    bridge = object.__new__(audit.NonzeroAddendFrontierSessionBridge)
    object.__setattr__(bridge, "_terminal", terminal)

    def upstream(*_args: object, **kwargs: object) -> dict[str, object]:
        calls.append(kwargs)
        kwargs["frontier_session_consumer"](bridge)  # type: ignore[operator]
        return {
            "schema": audit.g6i10l.SCHEMA,
            "evidence_sha256": "4" * 64,
            "non_authoritative": True,
        }

    source = object.__new__(audit.NonzeroAddendRipSlotMonitorPlan)
    raw_source = b'{"source":"g6i10m"}'
    evidence = object.__new__(audit.NonzeroAddendTerminalImmutabilityEvidence)
    raw_evidence = json.dumps(
        payload, sort_keys=True, separators=(",", ":")
    ).encode("ascii")
    for name, value in {
        "backend": audit.EVIDENCE_BACKEND,
        "_source": source,
        "_plan": monitor,
        "_ordinary": ordinary,
        "monitored_slot_count": 8,
    }.items():
        object.__setattr__(evidence, name, value)

    monkeypatch.setattr(audit.g6i10l, "run", upstream)
    def bind_source(
        observed: object,
        observed_state: bytes,
        **kwargs: object,
    ) -> object:
        if deadlines is not None:
            deadlines.append((
                "source_bind",
                kwargs.get("deadline_monotonic"),  # type: ignore[arg-type]
            ))
        if observed is bridge and observed_state == b'{"bridge":true}':
            return source
        return pytest.fail("wrong G6I10M lineage")

    def bind_evidence(
        observed_monitor: object,
        observed_source: object,
        observed_ordinary: object,
        **kwargs: object,
    ) -> object:
        if deadlines is not None:
            deadlines.append((
                "evidence_bind",
                kwargs.get("deadline_monotonic"),  # type: ignore[arg-type]
            ))
        if (
            observed_monitor is monitor
            and observed_source is source
            and observed_ordinary is ordinary
        ):
            return evidence
        return pytest.fail("wrong terminal lineage")

    monkeypatch.setattr(
        audit,
        "_bind_nonzero_addend_rip_slot_monitor_plan_from_validated_session_bridge",
        bind_source,
    )
    monkeypatch.setattr(
        audit, "_bind_from_validated_sources", bind_evidence
    )
    monkeypatch.setattr(
        audit.NonzeroAddendFrontierSessionBridge,
        "canonical_bytes",
        lambda self, _deadline=None: pytest.fail(
            "G6I10N redundantly rewalked the post-consumer validated bridge"
        ),
    )
    monkeypatch.setattr(
        audit.NonzeroAddendFrontierSessionBridge,
        "_state_bytes",
        lambda self: b'{"bridge":true}',
    )
    monkeypatch.setattr(
        audit.NonzeroAddendRipSlotMonitorPlan,
        "_state_bytes",
        lambda self, _deadline=None: raw_source,
    )
    monkeypatch.setattr(
        audit.NonzeroAddendRipSlotMonitorPlan,
        "_fast_validate",
        lambda self: True,
    )
    monkeypatch.setattr(
        audit.NonzeroAddendTerminalImmutabilityEvidence,
        "_state_bytes",
        lambda self: raw_evidence,
    )
    monkeypatch.setattr(
        audit.NonzeroAddendTerminalImmutabilityEvidence,
        "_fast_validate",
        lambda self: True,
    )
    return calls


def test_run_joins_one_current_terminal_session(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls = _install(monkeypatch, _payload())

    result = audit.run(**_sources(tmp_path))  # type: ignore[arg-type]

    assert callable(calls[0]["frontier_session_consumer"])
    assert result["schema"] == audit.SCHEMA
    assert result["monitored_slot_count"] == 8
    assert result["post_root_slot_immutability_bound"] is True
    assert result["independent_rules_emitted"] is False
    assert result["verifier_authority"] is False


def test_run_rejects_authority_splice(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install(monkeypatch, _payload(authority=True))
    with pytest.raises(
        audit.G6I10NNonzeroAddendTerminalError,
        match="authority boundary",
    ):
        audit.run(**_sources(tmp_path))  # type: ignore[arg-type]


def test_run_propagates_one_final_replay_deadline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    deadlines: list[tuple[str, float | None]] = []
    _install(monkeypatch, _payload(), deadlines)

    audit.run(**_sources(tmp_path))  # type: ignore[arg-type]

    assert [label for label, _deadline in deadlines] == [
        "source_bind",
        "evidence_bind",
    ]
    values = [deadline for _label, deadline in deadlines]
    assert values[0] is not None
    assert values == [values[0], None]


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
