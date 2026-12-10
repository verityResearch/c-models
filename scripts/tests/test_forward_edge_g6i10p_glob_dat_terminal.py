"""Contracts for the one-run G6I10P terminal join audit."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from audits import forward_edge_g6i10p_glob_dat_terminal as audit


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
        "dispositions": [
            {
                "outcome": audit.BOUND_TERMINAL_ZERO,
                "instruction_reachability_status": "unknown",
                "instruction_reachable": False,
                "executable_successor_count": 0,
                "instruction_unreachable": False,
                "indirect_rule_emitted": False,
            }
            for _ in range(4)
        ],
        "flags": {
            "terminal_pre_revalidation_observed": True,
            "terminal_post_revalidation_observed": True,
            "post_root_slot_immutability_bound": True,
            "complete_executable_map_inventory_bound": True,
            "address_zero_executable_absent": True,
            "kill_all_filter_installed_last": True,
            "terminal_zero_dispositions_bound": True,
            "post_root_read_only_map_contains_pre_span": True,
            "selected_instructions_reachable": False,
            "selected_executable_successor_count_zero": True,
            "selected_instructions_unreachable": False,
            "independent_rules_emitted": False,
            "target_inference_performed": False,
            "complete_decoder_graph": False,
            "verifier_authority": authority,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "non_authoritative": True,
        },
    }


def _install(monkeypatch: pytest.MonkeyPatch, payload: dict[str, object]):
    bridge = object.__new__(audit.GlobDatFrontierSessionBridge)
    terminal = SimpleNamespace()
    inventory = object()
    monitor = SimpleNamespace(slot_count=4)
    ordinary = object()
    object.__setattr__(
        terminal,
        "_monitor",
        monitor,
    )
    object.__setattr__(terminal, "_ordinary", ordinary)
    object.__setattr__(terminal, "_inventory", inventory)
    object.__setattr__(terminal, "_pre", (object(),) * 4)
    object.__setattr__(terminal, "_post", (object(),) * 4)
    object.__setattr__(
        terminal,
        "_source_states",
        (b"census", b"monitor", b"ordinary", b"pre", b"post"),
    )
    object.__setattr__(bridge, "_terminal", terminal)
    calls: list[dict[str, object]] = []

    def upstream(*_args: object, **kwargs: object) -> dict[str, object]:
        calls.append(kwargs)
        kwargs["glob_dat_terminal_session_consumer"](bridge)  # type: ignore[operator]
        return {
            "schema": audit.g6i10l.SCHEMA,
            "evidence_sha256": "4" * 64,
            "non_authoritative": True,
        }

    g6i10m = object.__new__(audit.NonzeroAddendRipSlotMonitorPlan)
    g6i10o = object.__new__(audit.GlobDatRipSlotPlan)
    evidence = object.__new__(audit.GlobDatTerminalEvidence)
    raw_m = b'{"source":"g6i10m"}'
    raw_o = b'{"source":"g6i10o"}'
    raw_e = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("ascii")
    for name, value in {
        "backend": audit.EVIDENCE_BACKEND,
        "_source": g6i10o,
        "_plan": monitor,
        "_ordinary": ordinary,
        "monitored_slot_count": 4,
    }.items():
        object.__setattr__(evidence, name, value)

    monkeypatch.setattr(audit.g6i10l, "run", upstream)
    monkeypatch.setattr(
        audit.GlobDatFrontierSessionBridge,
        "_state_bytes",
        lambda self: b"bridge",
    )
    monkeypatch.setattr(
        audit,
        "_bind_nonzero_addend_rip_slot_monitor_plan_from_validated_session_bridge",
        lambda observed, state, **_kwargs: (
            g6i10m
            if observed is bridge and state == b"bridge"
            else pytest.fail("wrong frontier-session lineage")
        ),
    )
    monkeypatch.setattr(
        audit.NonzeroAddendRipSlotMonitorPlan,
        "_state_bytes",
        lambda self, _deadline=None: raw_m,
    )
    monkeypatch.setattr(
        audit.NonzeroAddendRipSlotMonitorPlan,
        "_fast_validate",
        lambda self: True,
    )
    monkeypatch.setattr(
        audit,
        "_bind_glob_dat_rip_slot_plan_from_validated_g6i10m",
        lambda observed, state, **_kwargs: (
            g6i10o
            if observed is g6i10m and state == raw_m
            else pytest.fail("wrong G6I10M lineage")
        ),
    )
    monkeypatch.setattr(
        audit.GlobDatRipSlotPlan,
        "_state_bytes",
        lambda self: raw_o,
    )
    monkeypatch.setattr(
        audit.GlobDatRipSlotPlan,
        "_fast_validate",
        lambda self: True,
    )

    def bind_evidence(observed_monitor: object, observed_source: object,
                      observed_ordinary: object, **kwargs: object) -> object:
        assert observed_monitor is monitor
        assert observed_source is g6i10o
        assert observed_ordinary is ordinary
        assert kwargs["plan_state"] == b"monitor"
        assert kwargs["glob_state"] == raw_o
        assert kwargs["ordinary_state"] == b"ordinary"
        return evidence

    monkeypatch.setattr(audit, "_bind_from_validated_sources", bind_evidence)
    monkeypatch.setattr(
        audit.GlobDatTerminalEvidence,
        "_state_bytes",
        lambda self: raw_e,
    )
    monkeypatch.setattr(
        audit.GlobDatTerminalEvidence,
        "_fast_validate",
        lambda self: True,
    )
    return calls


def test_run_composes_frontier_and_terminal_in_one_upstream_call(
    monkeypatch, tmp_path
) -> None:
    calls = _install(monkeypatch, _payload())
    result = audit.run(**_sources(tmp_path))  # type: ignore[arg-type]
    assert len(calls) == 1
    assert callable(calls[0]["glob_dat_terminal_session_consumer"])
    assert result["schema"] == audit.SCHEMA
    assert result["monitored_slot_count"] == 4
    assert result["independent_rules_emitted"] is False
    assert result["verifier_authority"] is False


def test_run_rejects_authority_splice(monkeypatch, tmp_path) -> None:
    _install(monkeypatch, _payload(authority=True))
    with pytest.raises(audit.G6I10PGlobDatTerminalError, match="authority boundary"):
        audit.run(**_sources(tmp_path))  # type: ignore[arg-type]


def test_run_requires_exact_frontier_session_bridge(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        audit.g6i10l,
        "run",
        lambda *_args, **_kwargs: {
            "schema": audit.g6i10l.SCHEMA,
            "non_authoritative": True,
        },
    )
    with pytest.raises(audit.G6I10PGlobDatTerminalError, match="one exact"):
        audit.run(**_sources(tmp_path))  # type: ignore[arg-type]


def test_main_writes_canonical_json_atomically(monkeypatch, tmp_path) -> None:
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
