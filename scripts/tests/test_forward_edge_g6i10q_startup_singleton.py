"""Contracts for one-run G6I10Q startup-singleton audit."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from audits import forward_edge_g6i10q_startup_singleton as audit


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
        "postprocess_timeout": 600,
        "container_image": "image",
        "cc": "gcc",
    }


def _binding_payload(*, authority: bool = False) -> dict[str, object]:
    flags = {
        "exact_frontier_session_retained": True,
        "exact_g6i10o_plan_retained": True,
        "confined_eager_startup_policy_retained": True,
        "startup_slot_target_bound": True,
        "startup_terminal_immutability_bound": True,
        "selected_site_missing_family_retained": True,
        "one_startup_singleton_rule_emitted": True,
        "independent_rules_emitted": True,
        "natural_startup_transition_bound": False,
        "target_inference_performed": False,
        "registry_coverage_complete": False,
        "natural_history_bound": False,
        "global_history_bound": False,
        "runtime_history_bound": False,
        "live_history_bound": False,
        "execution_history_bound": False,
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
    }
    return {
        "backend": "startup-rule",
        "binding_sha256": "a" * 64,
        "flags": flags,
        "rule_count": 1,
        "rule_sha256s": ["b" * 64],
        "rules": [{"authority_kind": "root_startup_singleton"}],
    }


def _reachability_payload() -> dict[str, object]:
    flags = {
        "every_resolver_rule_retained": True,
        "every_startup_rule_retained": True,
        "post_root_slot_immutability_bound": True,
        "resolver_causality_bound": True,
        "startup_singleton_bound": True,
        "startup_slot_target_bound": True,
        "startup_terminal_immutability_bound": True,
        "natural_startup_transition_bound": False,
        "target_inference_performed": False,
        "production_capacity_satisfied": False,
        "boundary_reachability_complete": False,
        "independent_indirect_rules_complete": False,
        "exact_span_parity_bound": False,
        "complete_decoder_graph": False,
        "execution_history_bound": False,
        "gap_free_history": False,
        "runtime_history_bound": False,
        "confinement_complete": False,
        "verifier_authority": False,
        "rollout_authority": False,
        "test_evolution_authority": False,
        "non_authoritative": True,
    }
    return {"backend": "reachability", "flags": flags, "startup_rule_count": 1}


def _install(
    monkeypatch: pytest.MonkeyPatch,
    *,
    authority: bool = False,
    upstream_digest: object = "4" * 64,
    bound_site_count: int = 86,
) -> list[dict[str, object]]:
    bridge = object.__new__(audit.StartupSingletonFrontierSessionBridge)
    g6i10m = object.__new__(audit.NonzeroAddendRipSlotMonitorPlan)
    g6i10o = object.__new__(audit.GlobDatRipSlotPlan)
    binding = object.__new__(audit.StartupSingletonRuleBinding)
    rule = SimpleNamespace(authority_kind="root_startup_singleton")
    object.__setattr__(binding, "rule_count", 1)
    object.__setattr__(binding, "indirect_site_rules", (rule,))
    object.__setattr__(binding, "rule_sha256s", ("b" * 64,))
    object.__setattr__(binding, "binding_sha256", "a" * 64)
    reachability = object.__new__(audit.StartupSingletonRuleReachabilityInventory)
    for name, value in {
        "startup_rule_binding_sha256": "a" * 64,
        "startup_rule_count": 1,
        "rule_sha256s": tuple(f"{ordinal:064x}" for ordinal in range(168)),
        "used_rule_sha256s": ("b" * 64,),
        "newly_bound_indirect_site_count": 1,
        "newly_reached_row_count": 19,
        "bound_indirect_site_count": bound_site_count,
        "reachable_row_count": 196_087,
        "missing_independent_rule_count": 543,
    }.items():
        object.__setattr__(reachability, name, value)
    raw_m = b'{"source":"g6i10m"}'
    raw_o = b'{"source":"g6i10o"}'
    raw_bridge = b'{"source":"startup-frontier"}'
    raw_b = json.dumps(
        _binding_payload(authority=authority), sort_keys=True, separators=(",", ":")
    ).encode("ascii")
    raw_r = json.dumps(
        _reachability_payload(), sort_keys=True, separators=(",", ":")
    ).encode("ascii")
    calls: list[dict[str, object]] = []

    def upstream(*_args: object, **kwargs: object) -> dict[str, object]:
        calls.append(kwargs)
        kwargs["startup_singleton_session_consumer"](bridge)  # type: ignore[operator]
        return {
            "schema": audit.g6i10l.SCHEMA,
            "evidence_sha256": upstream_digest,
            "non_authoritative": True,
        }

    monkeypatch.setattr(audit.g6i10l, "run", upstream)
    monkeypatch.setattr(
        audit,
        "_bind_nonzero_addend_rip_slot_monitor_plan_from_validated_session_bridge",
        lambda observed, observed_state, **kwargs: (
            calls.append(
                {
                    "call": "bind_nonzero_addend",
                    "deadline": kwargs.get("deadline_monotonic"),
                }
            )
            or g6i10m
            if observed is bridge and observed_state == raw_bridge
            else pytest.fail("wrong startup frontier-session lineage")
        ),
    )
    monkeypatch.setattr(
        audit.StartupSingletonFrontierSessionBridge,
        "_state_bytes",
        lambda self, deadline=None: (
            raw_bridge
            if self is bridge
            else pytest.fail("wrong startup bridge state source")
        ),
    )
    monkeypatch.setattr(
        audit.NonzeroAddendRipSlotMonitorPlan,
        "_state_bytes",
        lambda self, deadline=None: (
            calls.append({"call": "g6i10m._state_bytes", "deadline": deadline})
            or raw_m
        ),
    )
    monkeypatch.setattr(
        audit,
        "_bind_glob_dat_rip_slot_plan_from_validated_g6i10m",
        lambda observed, observed_state, **kwargs: (
            calls.append(
                {
                    "call": "bind_glob_dat_validated",
                    "deadline": kwargs.get("deadline_monotonic"),
                }
            )
            or g6i10o
            if observed is g6i10m and observed_state == raw_m
            else pytest.fail("wrong G6I10M lineage")
        ),
    )
    monkeypatch.setattr(
        audit.GlobDatRipSlotPlan,
        "_state_bytes",
        lambda self: (
            calls.append({"call": "g6i10o._state_bytes"})
            or raw_o
        ),
    )
    monkeypatch.setattr(
        audit,
        "_bind_startup_singleton_rule_from_validated_sources",
        lambda observed_bridge, observed_glob, **kwargs: (
            calls.append(
                {
                    "call": "bind_startup_singleton_validated",
                    "deadline": kwargs.get("deadline_monotonic"),
                }
            )
            or (binding, raw_b)
            if (
                observed_bridge is bridge
                and observed_glob is g6i10o
                and kwargs.get("frontier_state") == raw_bridge
                and kwargs.get("glob_state") == raw_o
            )
            else pytest.fail("wrong startup rule lineage")
        ),
    )
    monkeypatch.setattr(
        audit,
        "_extend_startup_singleton_rule_reachability_from_validated_binding",
        lambda observed_binding, **kwargs: (
            calls.append(
                {
                    "call": "extend_startup_reachability_validated",
                    "deadline": kwargs.get("deadline_monotonic"),
                }
            )
            or (reachability, raw_r)
            if (
                observed_binding is binding
                and kwargs.get("frontier_state") == raw_bridge
                and kwargs.get("binding_state") == raw_b
            )
            else pytest.fail("wrong additive reachability lineage")
        ),
    )
    return calls


def test_run_composes_one_startup_bridge_and_measured_fixed_point(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = _install(monkeypatch)
    result = audit.run(**_sources(tmp_path))  # type: ignore[arg-type]
    assert len(calls) == 7
    assert callable(calls[0]["startup_singleton_session_consumer"])
    deadline = calls[1]["deadline"]
    assert type(deadline) is float
    assert [call["call"] for call in calls[1:]] == [
        "bind_nonzero_addend",
        "g6i10m._state_bytes",
        "bind_glob_dat_validated",
        "g6i10o._state_bytes",
        "bind_startup_singleton_validated",
        "extend_startup_reachability_validated",
    ]
    assert all(
        call.get("deadline") == deadline
        for call in calls[1:]
        if "deadline" in call
    )
    assert result["schema"] == audit.SCHEMA
    assert result["rule_count"] == 1
    assert result["bound_indirect_site_count"] == 86
    assert result["newly_reached_row_count"] == 19
    assert result["g6i10l_evidence_sha256"] == "4" * 64
    assert result["upstream_elapsed_seconds"] >= 0
    assert result["postprocess_elapsed_seconds"] >= 0
    assert result["g6i10m_plan_sha256"] == hashlib.sha256(
        b'{"source":"g6i10m"}'
    ).hexdigest()
    assert result["g6i10o_plan_sha256"] == hashlib.sha256(
        b'{"source":"g6i10o"}'
    ).hexdigest()
    assert result["natural_startup_transition_bound"] is False
    assert result["verifier_authority"] is False


def test_run_rejects_authority_splice(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install(monkeypatch, authority=True)
    with pytest.raises(
        audit.G6I10QStartupSingletonError, match="authority boundary"
    ):
        audit.run(**_sources(tmp_path))  # type: ignore[arg-type]


def test_run_rejects_rule_count_as_bound_site_count(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install(monkeypatch, bound_site_count=168)
    with pytest.raises(
        audit.G6I10QStartupSingletonError, match="reachability"
    ):
        audit.run(**_sources(tmp_path))  # type: ignore[arg-type]


def test_run_requires_exact_startup_bridge(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        audit.g6i10l,
        "run",
        lambda *_args, **_kwargs: {
            "schema": audit.g6i10l.SCHEMA,
            "non_authoritative": True,
        },
    )
    with pytest.raises(audit.G6I10QStartupSingletonError, match="one exact"):
        audit.run(**_sources(tmp_path))  # type: ignore[arg-type]


@pytest.mark.parametrize("postprocess_timeout", (0, 7201, True))
def test_run_rejects_out_of_range_postprocess_budget(
    tmp_path: Path, postprocess_timeout: object
) -> None:
    sources = _sources(tmp_path)
    sources["postprocess_timeout"] = postprocess_timeout
    with pytest.raises(ValueError, match="runtime configuration"):
        audit.run(**sources)  # type: ignore[arg-type]


@pytest.mark.parametrize("digest", (None, "4" * 63, "G" * 64))
def test_run_requires_exact_upstream_evidence_digest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    digest: object,
) -> None:
    _install(monkeypatch, upstream_digest=digest)
    with pytest.raises(
        audit.G6I10QStartupSingletonError,
        match="exact evidence digest",
    ):
        audit.run(**_sources(tmp_path))  # type: ignore[arg-type]


def _main_args(tmp_path: Path, output: Path) -> list[str]:
    return [
        "--history-capture",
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
    ]


def test_main_writes_canonical_json_atomically(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    payload = {"schema": audit.SCHEMA, "value": 1}
    monkeypatch.setattr(audit, "run", lambda *_args, **_kwargs: payload)
    output = tmp_path / "result.json"
    assert audit.main(_main_args(tmp_path, output)) == 0
    assert output.read_bytes() == audit._canonical(payload) + b"\n"


def test_main_failure_leaves_no_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fail(*_args: object, **_kwargs: object) -> dict[str, object]:
        raise audit.G6I10QStartupSingletonError("failed closed")

    monkeypatch.setattr(audit, "run", fail)
    output = tmp_path / "result.json"
    with pytest.raises(audit.G6I10QStartupSingletonError, match="failed closed"):
        audit.main(_main_args(tmp_path, output))
    assert not output.exists()
