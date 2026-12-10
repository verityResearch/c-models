"""Tests for live-owned confined pre-root policy promotion."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from strict_c_pipeline.src.verification import forward_edge_pre_root_syscall as POLICY


SCRIPT = (
    Path(__file__).parents[1]
    / "audits"
    / "build_forward_edge_confined_pre_root_policy.py"
)
SPEC = importlib.util.spec_from_file_location(
    "build_forward_edge_confined_pre_root_policy", SCRIPT
)
assert SPEC is not None and SPEC.loader is not None
BUILDER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BUILDER)


def _refresh_phase(capture: dict[str, Any]) -> None:
    calibration = capture["startup_syscall_calibration"]
    phase_contract = {
        "audit_arch": POLICY.AUDIT_ARCH,
        "candidate_seccomp_filters": 2,
        "elf_sha256": capture["elf_sha256"],
        "launcher_sha256": capture["launcher_sha256"],
        "object_policy_sha256": capture["live_object_policy_sha256"],
        "ordered_startup_policy_sha256": capture[
            "ordered_startup_policy_sha256"
        ],
        "outer_seccomp_profile": (
            "docker-unconfined+self-installed-allow-all-v1"
        ),
        "phase_fsm": "pre-before-root-post-before-protected-v1",
        "plan_sha256": capture["plan_sha256"],
        "pre_root_normalized_sequence_sha256": (
            POLICY.CONFINED_EAGER_NORMALIZED_SEQUENCE_SHA256
        ),
        "pre_root_returning_syscall_count": POLICY.RETURNING_SYSCALLS,
        "protected_clear_marker": calibration["protected_clear_marker"],
        "protected_start_marker": calibration["protected_start_marker"],
        "ptrace_options": POLICY.TRACE_OPTIONS,
        "root_marker": calibration["root_marker"],
        "root_to_protected_normalized_sequence_sha256": (
            BUILDER.hashlib.sha256(b"[]").hexdigest()
        ),
        "root_to_protected_returning_syscall_count": 0,
        "supervisor_seccomp_filters": 1,
        "trace_tag": POLICY.TRACE_TAG,
        "trace_visibility_complete": True,
    }
    phase_sha256 = BUILDER.hashlib.sha256(
        BUILDER._PHASE_DOMAIN + BUILDER._canonical_bytes(phase_contract)
    ).hexdigest()
    calibration["phase_contract_sha256"] = phase_sha256
    calibration["root_to_protected_zero_syscall_observation_sha256"] = (
        BUILDER.hashlib.sha256(
            BUILDER._ZERO_DOMAIN + phase_sha256.encode("ascii")
        ).hexdigest()
    )


def _captures() -> list[dict[str, Any]]:
    live = BUILDER.make_phase1d5_confined_eager_safe_fixture_live_object_policy()
    startup = (
        BUILDER.make_phase1d5_confined_eager_safe_fixture_ordered_startup_policy()
    )
    policy = POLICY.load_phase1d5_confined_eager_pre_root_syscall_policy()
    rows = [rule.observation_payload() for rule in policy.rules]
    captures: list[dict[str, Any]] = []
    for index in range(3):
        root_rsp = 100_000 + index * 1_000
        root_ssp = 200_000 + index * 1_000
        calibration = {
            "schema": BUILDER._CALIBRATION_SCHEMA,
            "backend": (
                "linux-ptrace-pre-root-and-zero-phase-syscalls-x86_64-v2"
            ),
            "pre_root_returning_syscall_count": POLICY.RETURNING_SYSCALLS,
            "root_to_protected_returning_syscall_count": 0,
            "root_marker": {
                "tid": index + 10,
                "rip": startup.root_entry_rip,
                "rsp": root_rsp,
                "ssp": root_ssp,
            },
            "protected_start_marker": {
                "tid": index + 10,
                "rip": POLICY.PROTECTED_START_RIP,
                "rsp": root_rsp - 312,
                "ssp": root_ssp - 40,
            },
            "protected_clear_marker": {
                "tid": index + 10,
                "rip": BUILDER._PROTECTED_CLEAR_RIP,
                "rsp": root_rsp - 304,
                "ssp": root_ssp - 32,
            },
            "trace_tag": POLICY.TRACE_TAG,
            "audit_arch": POLICY.AUDIT_ARCH,
            "ptrace_options": POLICY.TRACE_OPTIONS,
            "outer_seccomp_profile": (
                "docker-unconfined+self-installed-allow-all-v1"
            ),
            "trace_visibility_complete": True,
            "raw_transcript_sha256": f"{index + 1:064x}",
            "phase_contract_sha256": "0" * 64,
            "pre_root_normalized_sequence_sha256": (
                POLICY.CONFINED_EAGER_NORMALIZED_SEQUENCE_SHA256
            ),
            "root_to_protected_normalized_sequence_sha256": (
                BUILDER.hashlib.sha256(b"[]").hexdigest()
            ),
            "root_to_protected_zero_syscall_observation_sha256": "0" * 64,
            "pre_root_normalized_rows": rows,
            "root_to_protected_normalized_rows": [],
            "pre_root_normalized_syscall_sites_bound": True,
            "root_to_protected_zero_syscall_observed": True,
            "root_to_protected_zero_syscall_phase_bound": False,
            "current_run_pre_root_policy_match_bound": False,
            "expected_pre_root_policy_loaded": False,
            "matches_expected_pre_root_policy": False,
            "block_start_sites_bound": False,
            "endpoint_object_seals_match": True,
            "protected_no_syscall_window_live_observed": True,
            "complete_decoder_graph": False,
            "live_collector_provenance_bound": False,
            "gap_free_history": False,
            "confinement_complete": False,
            "non_authoritative": True,
            "verifier_authority": False,
            "rollout_authority": False,
        }
        capture = {
            "schema": BUILDER._CAPTURE_SCHEMA,
            "supported": True,
            "non_authoritative": True,
            "calibration_only": True,
            "execution_lane": "immutable_container",
            "container_image": live.image_sha256,
            "compiler_target": "x86_64-linux-gnu",
            "loader_profile": "confined-eager",
            "elf_sha256": live.manifest.objects[0].sha256,
            "launcher_sha256": POLICY.TRACE_ALL_LAUNCHER_SHA256,
            "live_object_policy_sha256": live.policy_sha256,
            "object_closure_sha256": live.expected_closure_sha256,
            "ordered_startup_policy_sha256": startup.policy_sha256,
            "loader_policy_sha256": live.loader_policy.digest(),
            "kernel_policy_sha256": live.expected_kernel_policy_sha256,
            "manifest_sha256": "2" * 64,
            "docker_authority": {"local": True, "run": index},
            "docker_prefix": ["/usr/bin/docker", "--host", "unix:///run/docker.sock"],
            "pre_root_syscall_policy_loaded_before_trace": False,
            "pre_root_syscall_policy_matches_observation": False,
            "complete_decoder_graph": False,
            "gap_free_history": False,
            "confinement_complete": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "plan_sha256": f"{index + 7:064x}",
            "startup_syscall_calibration": calibration,
        }
        trace = {
            "schema": BUILDER._TRACE_SCHEMA,
            "backend": BUILDER._TRACE_BACKEND,
            "non_authoritative": True,
            "verifier_authority": False,
            "rollout_authority": False,
            "startup_syscall_calibration": calibration,
            "cleanup_evidence": {
                "container_removed": True,
                "pidfd_kill_used": True,
                "proc_absent": True,
                "tracee_reaped": True,
                "waitable_tracees_drained": True,
            },
        }
        for field in (
            "container_image",
            "elf_sha256",
            "launcher_sha256",
            "live_object_policy_sha256",
            "object_closure_sha256",
            "ordered_startup_policy_sha256",
            "loader_policy_sha256",
            "kernel_policy_sha256",
            "plan_sha256",
            "manifest_sha256",
            "docker_authority",
            "docker_prefix",
            "compiler_target",
        ):
            trace[field] = capture[field]
        capture["trace"] = trace
        _refresh_phase(capture)
        captures.append(capture)
    return captures


def test_three_fresh_exact_captures_reproduce_committed_artifact() -> None:
    document = BUILDER.build_policy_document(tuple(_captures()))
    raw = json.dumps(
        document, indent=2, sort_keys=True, ensure_ascii=True
    ).encode("ascii") + b"\n"

    assert document["policy_sha256"] == POLICY.CONFINED_EAGER_POLICY_SHA256
    assert len(document["policy"]["rules"]) == POLICY.RETURNING_SYSCALLS
    assert raw == POLICY._CONFINED_EAGER_ARTIFACT.read_bytes()


def test_live_builder_owns_exactly_three_isolated_probe_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captures = _captures()
    calls: list[dict[str, Any]] = []

    def run_probe(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return captures[len(calls) - 1]

    monkeypatch.setattr(BUILDER.f6_probe, "run_probe", run_probe)
    document, observed = BUILDER.run_live_policy_build(
        container_image="image",
        cc="gcc",
        timeout=60.0,
    )

    assert observed == tuple(captures)
    assert document["policy_sha256"] == POLICY.CONFINED_EAGER_POLICY_SHA256
    assert calls == [{
        "container_image": "image",
        "cc": "gcc",
        "timeout": 60.0,
        "profile": "confined-eager",
        "confined_pre_root_policy_calibration": True,
    }] * 3


@pytest.mark.parametrize(
    "drift",
    (
        "row",
        "authority",
        "unknown_authority",
        "policy_digest",
        "cleanup",
        "phase",
        "mirrored",
        "semantic_clone",
    ),
)
def test_promotion_rejects_drift_authority_or_semantic_replay(drift: str) -> None:
    captures = _captures()
    if drift == "row":
        captures[2]["startup_syscall_calibration"][
            "pre_root_normalized_rows"
        ] = captures[2]["startup_syscall_calibration"][
            "pre_root_normalized_rows"
        ][:-1]
    elif drift == "authority":
        captures[1]["startup_syscall_calibration"]["verifier_authority"] = True
    elif drift == "unknown_authority":
        captures[1]["test_evolution_authority"] = True
    elif drift == "policy_digest":
        captures[1]["pre_root_syscall_policy_sha256"] = "a" * 64
    elif drift == "cleanup":
        captures[0]["trace"]["cleanup_evidence"]["proc_absent"] = False
    elif drift == "phase":
        captures[0]["startup_syscall_calibration"]["phase_contract_sha256"] = (
            "a" * 64
        )
    elif drift == "mirrored":
        captures[0]["trace"]["plan_sha256"] = "a" * 64
    else:
        source = captures[0]
        captures = [copy.deepcopy(source) for _ in range(3)]
        for index, capture in enumerate(captures):
            capture["plan_sha256"] = f"{index + 20:064x}"
            capture["trace"]["plan_sha256"] = capture["plan_sha256"]
            capture["startup_syscall_calibration"][
                "raw_transcript_sha256"
            ] = f"{index + 30:064x}"
            _refresh_phase(capture)

    with pytest.raises(BUILDER.ConfinedPreRootPromotionError):
        BUILDER.build_policy_document(tuple(captures))


def test_artifact_publication_never_replaces_racing_destination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    destination = tmp_path / "policy.json"
    original_link = BUILDER.os.link

    def racing_link(source: Path, target: Path, **kwargs: Any) -> None:
        destination.write_bytes(b"racer")
        original_link(source, target, **kwargs)

    monkeypatch.setattr(BUILDER.os, "link", racing_link)
    with pytest.raises(
        BUILDER.ConfinedPreRootPromotionError,
        match="already exists",
    ):
        BUILDER._write_new_artifact(destination, {"policy": {}})

    assert destination.read_bytes() == b"racer"
    assert not list(tmp_path.glob(".*.tmp"))
