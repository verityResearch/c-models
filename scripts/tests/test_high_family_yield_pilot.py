"""Pins for the immutable-Docker high-family yield pilot."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import pytest


REPO = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "_high_family_yield_pilot",
    REPO / "scripts" / "audits" / "high_family_yield_pilot.py",
)
pilot = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(pilot)


IMAGE_ID = "sha256:" + "a" * 64
POLICY_SOURCE_SHA256 = "b" * 64
GIT_HEAD = "c" * 40


class FakeVerifier:
    container_image = IMAGE_ID
    certification_docker_authority = {"context": "test"}


def _policy_payload(*, image_id=IMAGE_ID, source_sha256=POLICY_SOURCE_SHA256):
    return {
        "schema": "strict-c-family-policy-v1",
        "source_sha256": source_sha256,
        "admission": {
            "require_citation": True,
            "budget_tokens": 1_600,
            "require_distinct_outputs": True,
        },
        "engine": {
            "container_image": image_id,
            "configured_container_image": "cmodels-strict-c-verifier:test",
            "toolchain": {"mode": "container", "image_id": image_id},
        },
    }


def _install_fakes(monkeypatch, *, admission=None, policy_payload=None):
    def family_zero(index, complexity=0):
        return {}

    def family_one(index, complexity=0):
        return {}

    registry = (family_zero, family_one)
    fallback = ("family_fallback",)
    source_hashes = {0: "0" * 64, 1: "1" * 64}
    dispatch_checks = []
    budget_calls = []
    admission_calls = []

    payload = policy_payload or _policy_payload()
    monkeypatch.setattr(
        pilot.cert_policy,
        "validate_exhaustive_environment",
        lambda verifier: None,
    )
    monkeypatch.setattr(
        pilot.cert_policy,
        "policy_payload",
        lambda verifier: payload,
    )
    monkeypatch.setattr(
        pilot.cert_policy,
        "policy_source_sha256",
        lambda: payload["source_sha256"],
    )
    monkeypatch.setattr(pilot, "_git_head", lambda: GIT_HEAD)
    monkeypatch.setattr(
        pilot.composite_admission,
        "_validate_composite_policy_payload",
        lambda payload: None,
    )
    monkeypatch.setattr(
        pilot.composite_admission,
        "_assert_composite_policy_current",
        lambda verifier, **kwargs: None,
    )
    monkeypatch.setattr(
        pilot.composite_admission,
        "_resolve_local_docker_authority",
        lambda: {"context": "test"},
    )
    monkeypatch.setattr(
        pilot.composite_admission,
        "_verdict_environment_sha256",
        lambda: "d" * 64,
    )
    monkeypatch.setattr(
        pilot.composite_admission,
        "_assert_verdict_environment_current",
        lambda expected: None,
    )
    monkeypatch.setattr(
        pilot.composite_admission,
        "_admission_source_sha256",
        lambda: "e" * 64,
    )
    monkeypatch.setattr(
        pilot.candidate_generator,
        "capture_generation_dispatch",
        lambda: (registry, fallback),
    )
    monkeypatch.setattr(
        pilot.candidate_generator,
        "generation_source_sha256",
        lambda family_index, **kwargs: source_hashes[family_index],
    )

    def assert_snapshot(family_index, registry_arg, fallback_arg, source, boundary):
        assert tuple(registry_arg) == registry
        assert tuple(fallback_arg) == fallback
        assert source == source_hashes[family_index]
        dispatch_checks.append((family_index, boundary))
        return True

    monkeypatch.setattr(
        pilot.candidate_generator,
        "assert_generation_dispatch_snapshot",
        assert_snapshot,
    )

    def build_candidate(
        index,
        family_index=None,
        complexity=0,
        *,
        family_registry=None,
        fallback_policy=None,
    ):
        assert tuple(family_registry) == registry
        assert tuple(fallback_policy) == fallback
        return {
            "instruction": f"Implement family {family_index} row {index}.",
            "reasoning": "ISO C11 citation.",
            "code": f"int f_{family_index}_{index}(void) {{ return 0; }}",
            "testbench": "int main(void) { return 0; }",
            "candidate": True,
            "verified": False,
            "generation_provenance": {
                "schema": "strict-c-candidate-provenance-v1",
                "mode": "per_family",
                "family_index": family_index,
                "local_index": index,
                "complexity": complexity,
            },
        }

    monkeypatch.setattr(
        pilot.candidate_generator,
        "build_candidate",
        build_candidate,
    )
    monkeypatch.setattr(
        pilot,
        "assert_within_budget",
        lambda quad, family_name: budget_calls.append((quad, family_name)),
    )

    nonce = 0

    def default_admission(verifier, quad, require_citation=False):
        nonlocal nonce
        nonce += 1
        admission_calls.append((verifier, quad, require_citation))
        return {
            "admitted": True,
            "verification": {
                "success": True,
                "failure_kind": None,
                "execution_attempted": True,
                "layers": {"compilation": True, "execution": True},
                "errors": [],
                "_completion_nonce": f"{nonce:032x}",
            },
            "reasoning": {"passed": True},
        }

    monkeypatch.setattr(pilot, "admit_c_quad", admission or default_admission)
    return dispatch_checks, budget_calls, admission_calls


def test_fixed_scope_is_exactly_eighty_complexity_zero_rows():
    assert pilot.FAMILY_INDICES == (
        *range(26, 36),
        *range(37, 42),
        *range(124, 129),
    )
    assert pilot.LOCAL_INDICES == (0, 333, 666, 999)
    assert pilot.COMPLEXITY == 0
    assert len(pilot.FAMILY_INDICES) * len(pilot.LOCAL_INDICES) == 80


@pytest.mark.parametrize("complexity", range(4))
def test_explicit_tier_binds_generation_rows_and_scope(monkeypatch, complexity):
    _install_fakes(monkeypatch)
    report = pilot.run_pilot(
        FakeVerifier(), family_indices=(0,), local_indices=(0,),
        complexity=complexity,
    )
    assert report["status"] == "complete"
    assert report["scope"]["complexity"] == complexity
    assert report["families"][0]["rows"][0]["complexity"] == complexity
    assert report["summary"]["admitted"] == 1


@pytest.mark.parametrize("complexity", [-1, 4, True, 1.0, "1", None])
def test_invalid_tier_refused_before_verifier(monkeypatch, complexity):
    monkeypatch.setattr(
        pilot, "_capture_policy",
        lambda *args: pytest.fail("invalid tier reached verifier"),
    )
    with pytest.raises(ValueError, match="complexity"):
        pilot.run_pilot(FakeVerifier(), complexity=complexity)


def test_cli_explicit_scope():
    args = pilot.build_parser().parse_args([
        "--out", "tier3.json", "--workers", "1", "--complexity", "3",
        "--family-index", "1", "--local-index", "0", "--local-index", "333",
    ])
    assert args.complexity == 3
    assert args.family_indices == [1]
    assert args.local_indices == [0, 333]


@pytest.mark.parametrize("fault", [
    "tier", "duplicate", "missing", "order", "source", "family", "bool_index",
])
def test_parent_rejects_wrong_worker_scope(monkeypatch, fault):
    _install_fakes(monkeypatch)
    report = pilot.run_pilot(
        FakeVerifier(), family_indices=(0,), local_indices=(0, 333), complexity=3,
    )
    families = copy.deepcopy(report["families"])
    family = families[0]
    rows = family["rows"]
    if fault == "tier":
        rows[0]["complexity"] = 0
    elif fault == "duplicate":
        rows[1] = copy.deepcopy(rows[0])
    elif fault == "missing":
        rows.pop()
    elif fault == "order":
        rows.reverse()
    elif fault == "source":
        family["generation_source_sha256"] = "f" * 64
    elif fault == "family":
        families.append(copy.deepcopy(family))
    else:
        rows[0]["local_index"] = False
    monkeypatch.setattr(
        pilot, "_run_parallel_families", lambda *args, **kwargs: families,
    )
    with pytest.raises(RuntimeError, match="scope"):
        pilot.run_pilot(
            FakeVerifier(), family_indices=(0,), local_indices=(0, 333),
            complexity=3, workers=2,
        )


@pytest.mark.parametrize("complexity", range(4))
def test_worker_replays_explicit_tier(monkeypatch, complexity):
    _install_fakes(monkeypatch)
    report = pilot.run_pilot(
        FakeVerifier(), family_indices=(0,), local_indices=(0,),
        complexity=complexity,
    )
    bindings = report["bindings"]
    monkeypatch.setattr(
        pilot.composite_admission, "_build_composite_verifier",
        lambda args: (
            FakeVerifier(), bindings["verifier_policy"],
            bindings["verifier_policy_sha256"],
            bindings["verdict_environment_sha256"],
        ),
    )
    family = report["families"][0]
    task = pilot._parallel_family_task(
        binding={key: family[key] for key in (
            "family_index", "family_module", "family_name",
            "generation_source_sha256",
        )},
        local_indices=(0,), expected_bindings=bindings,
        container_image_ref=IMAGE_ID, complexity=complexity,
    )
    result = pilot._run_parallel_family_task(task)
    assert result["family"]["rows"][0]["complexity"] == complexity
    assert result["task_sha256"] == task["task_sha256"]
    changed = {**task, "complexity": (complexity + 1) % 4}
    with pytest.raises(RuntimeError, match="digest"):
        pilot._run_parallel_family_task(changed)


def test_run_reuses_policy_and_emits_byte_deterministic_bound_report(monkeypatch):
    dispatch_checks, budget_calls, admission_calls = _install_fakes(monkeypatch)

    first = pilot.run_pilot(
        FakeVerifier(), family_indices=(0, 1), local_indices=(0, 333)
    )
    second = pilot.run_pilot(
        FakeVerifier(), family_indices=(0, 1), local_indices=(0, 333)
    )

    assert pilot._canonical_bytes(first) == pilot._canonical_bytes(second)
    assert first["status"] == "complete"
    assert first["execution"] == {
        "scheduler": pilot.SERIAL_SCHEDULER_POLICY,
        "workers": 1,
    }
    assert first["scope"] == {
        "family_indices": [0, 1],
        "local_indices": [0, 333],
        "complexity": 0,
        "expected_rows": 4,
    }
    assert first["summary"] == {
        "rows_attempted": 4,
        "verifier_completed": 4,
        "admitted": 4,
        "rejected": 0,
        "exceptions": 0,
        "infrastructure_failures": 0,
    }
    assert first["bindings"]["immutable_image_id"] == IMAGE_ID
    assert first["bindings"]["git_head"] == GIT_HEAD
    assert first["bindings"]["verifier_policy"]["admission"] == {
        "require_citation": True,
        "budget_tokens": 1_600,
        "require_distinct_outputs": True,
    }
    unsigned = dict(first)
    report_sha256 = unsigned.pop("report_sha256")
    assert report_sha256 == pilot._digest_value(unsigned)
    assert "_completion_nonce" not in json.dumps(first)
    assert len(dispatch_checks) == 16  # before + after each row, across two runs
    assert len(budget_calls) == len(admission_calls) == 8
    assert all(call[2] is True for call in admission_calls)
    assert all(
        "candidate" not in quad
        and "verified" not in quad
        and "generation_provenance" not in quad
        for _, quad, _ in admission_calls
    )


def test_parallel_path_binds_scheduler_and_keeps_family_order(
    monkeypatch,
):
    _install_fakes(monkeypatch)
    captured = []

    def fake_parallel(tasks, *, workers, progress=None):
        assert workers == 2
        captured.extend(tasks)
        results = []
        for task in tasks:
            pilot._validate_self_hash(task, "task_sha256", "task")
            binding = task["family_binding"]
            rows = [
                {
                    **pilot._row_identity(
                        binding["family_index"], local_index
                    ),
                    "candidate_sha256": "a" * 64,
                    "verifier_completed": True,
                    "admitted": True,
                    "failure_kind": None,
                }
                for local_index in task["local_indices"]
            ]
            results.append({
                **binding,
                **pilot._family_summary(rows),
                "rows": rows,
            })
        return results

    monkeypatch.setattr(pilot, "_run_parallel_families", fake_parallel)
    report = pilot.run_pilot(
        FakeVerifier(),
        family_indices=(0, 1),
        local_indices=(0, 333),
        workers=2,
    )

    assert report["status"] == "complete"
    assert report["execution"] == {
        "scheduler": pilot.PARALLEL_SCHEDULER_POLICY,
        "workers": 2,
    }
    assert [family["family_index"] for family in report["families"]] == [0, 1]
    assert [task["family_binding"]["family_index"] for task in captured] == [0, 1]


def test_parallel_termination_allows_cleanup_grace_before_kill():
    class StubbornProcess:
        def __init__(self):
            self.alive = True
            self.calls = []

        def is_alive(self):
            return self.alive

        def terminate(self):
            self.calls.append("terminate")

        def join(self, timeout):
            self.calls.append(("join", timeout))

        def kill(self):
            self.calls.append("kill")
            self.alive = False

    class Executor:
        def __init__(self, process):
            self._processes = {1: process}
            self.shutdown_calls = []

        def shutdown(self, *, wait, cancel_futures):
            self.shutdown_calls.append((wait, cancel_futures))

    process = StubbornProcess()
    executor = Executor(process)
    pilot._terminate_parallel_executor(executor)

    assert executor.shutdown_calls == [(False, True)]
    assert process.calls[0] == "terminate"
    assert process.calls[1][0] == "join"
    assert 24 <= process.calls[1][1] <= pilot.TERMINATION_GRACE_SECONDS
    assert process.calls[2:] == ["kill", ("join", 5)]


@pytest.mark.parametrize("workers", [None, True, 0, -1, 17, 1.0, "2"])
def test_run_rejects_invalid_worker_counts(monkeypatch, workers):
    _install_fakes(monkeypatch)
    with pytest.raises(ValueError, match="workers must be"):
        pilot.run_pilot(
            FakeVerifier(),
            family_indices=(0,),
            local_indices=(0,),
            workers=workers,
        )


@pytest.mark.parametrize("value", ["0", "17", "01", "+1", "1.0", "x"])
def test_worker_cli_rejects_noncanonical_or_out_of_range_values(value):
    with pytest.raises(argparse.ArgumentTypeError):
        pilot._workers_arg(value)


def test_run_records_row_exception_but_marks_report_incomplete(monkeypatch):
    def broken_admission(verifier, quad, require_citation=False):
        if "row 333" in quad["instruction"]:
            raise RuntimeError("simulated verifier fault")
        return {
            "admitted": False,
            "verification": {
                "success": False,
                "failure_kind": "testbench_inadequate",
                "execution_attempted": True,
                "layers": {},
                "errors": ["rejected"],
            },
        }

    _install_fakes(monkeypatch, admission=broken_admission)

    report = pilot.run_pilot(
        FakeVerifier(), family_indices=(0,), local_indices=(0, 333)
    )

    assert report["status"] == "incomplete"
    assert report["summary"] == {
        "rows_attempted": 2,
        "verifier_completed": 1,
        "admitted": 0,
        "rejected": 1,
        "exceptions": 1,
        "infrastructure_failures": 0,
    }
    assert report["families"][0]["rows"][1]["failure_kind"] == (
        "exception:RuntimeError"
    )


def test_infrastructure_verdict_marks_report_incomplete(monkeypatch):
    def infrastructure_admission(verifier, quad, require_citation=False):
        return {
            "admitted": False,
            "verification": {
                "success": False,
                "failure_kind": "infrastructure_timeout",
                "execution_attempted": True,
                "layers": {},
                "errors": ["sandbox timed out"],
            },
        }

    _install_fakes(monkeypatch, admission=infrastructure_admission)
    report = pilot.run_pilot(
        FakeVerifier(), family_indices=(0,), local_indices=(0,)
    )

    assert report["status"] == "incomplete"
    assert report["summary"]["verifier_completed"] == 1
    assert report["summary"]["infrastructure_failures"] == 1


def test_run_never_counts_contradictory_verdict_as_admitted(monkeypatch):
    def contradictory_admission(verifier, quad, require_citation=False):
        return {
            "admitted": True,
            "verification": {
                "success": False,
                "failure_kind": None,
                "errors": [],
            },
        }

    _install_fakes(monkeypatch, admission=contradictory_admission)
    report = pilot.run_pilot(
        FakeVerifier(), family_indices=(0,), local_indices=(0,)
    )

    assert report["status"] == "incomplete"
    assert report["summary"]["admitted"] == 0
    assert report["families"][0]["rows"][0]["failure_kind"] == (
        "exception:ValueError"
    )


def test_capture_policy_rejects_mutable_or_mismatched_image(monkeypatch):
    payload = _policy_payload(image_id="mutable:latest")
    monkeypatch.setattr(
        pilot.cert_policy,
        "validate_exhaustive_environment",
        lambda verifier: None,
    )
    monkeypatch.setattr(
        pilot.cert_policy,
        "policy_payload",
        lambda verifier: payload,
    )
    monkeypatch.setattr(
        pilot.composite_admission,
        "_validate_composite_policy_payload",
        lambda policy: None,
    )

    class MutableVerifier:
        container_image = "mutable:latest"

    with pytest.raises(RuntimeError, match="content-addressed Docker image ID"):
        pilot._capture_policy(MutableVerifier(), None)

    payload = _policy_payload()
    monkeypatch.setattr(
        pilot.cert_policy,
        "policy_payload",
        lambda verifier: payload,
    )
    with pytest.raises(RuntimeError, match="verifier image mismatch"):
        pilot._capture_policy(FakeVerifier(), "sha256:" + "d" * 64)


def test_run_fails_closed_when_policy_source_drifts(monkeypatch):
    _install_fakes(monkeypatch)
    observations = iter([
        POLICY_SOURCE_SHA256,
        POLICY_SOURCE_SHA256,
        "d" * 64,
    ])
    monkeypatch.setattr(
        pilot.cert_policy,
        "policy_source_sha256",
        lambda: next(observations),
    )

    with pytest.raises(RuntimeError, match="policy source changed"):
        pilot.run_pilot(FakeVerifier(), family_indices=(0,), local_indices=(0,))


def test_atomic_report_write_is_stable_and_never_replaces(tmp_path):
    payload = {"schema": pilot.REPORT_SCHEMA, "value": 1}
    destination = tmp_path / "report.json"

    written = pilot._atomic_write_report(str(destination), payload)

    assert written == str(destination)
    expected = json.dumps(payload, ensure_ascii=True, allow_nan=False, indent=2, sort_keys=True) + "\n"
    assert destination.read_text(encoding="utf-8") == expected
    with pytest.raises(FileExistsError):
        pilot._atomic_write_report(str(destination), payload)

    symlink = tmp_path / "unsafe.json"
    symlink.symlink_to(destination)
    with pytest.raises(FileExistsError, match="already exists"):
        pilot._atomic_write_report(str(symlink), payload)
    assert os.path.islink(symlink)


def test_report_sha256_binds_canonical_report_content():
    report = {"schema": pilot.REPORT_SCHEMA, "families": [{"family_index": 26}]}
    digest = pilot._digest_value(report)

    assert digest == hashlib.sha256(pilot._canonical_bytes(report)).hexdigest()


def test_main_uses_exact_composite_replacement_verifier_limits(
    monkeypatch, tmp_path
):
    captured = []

    def fake_build(args):
        captured.append(args)
        return FakeVerifier(), {}, "f" * 64, "d" * 64

    report = {
        "status": "complete",
        "report_sha256": "1" * 64,
        "summary": {"rows_attempted": 80},
    }
    monkeypatch.setattr(
        pilot.composite_admission,
        "_build_composite_verifier",
        fake_build,
    )
    run_calls = []
    monkeypatch.setattr(
        pilot,
        "run_pilot",
        lambda *args, **kwargs: run_calls.append((args, kwargs)) or report,
    )
    monkeypatch.setattr(
        pilot,
        "_atomic_write_report",
        lambda path, payload: str(Path(path).absolute()),
    )

    assert pilot.main(["--out", str(tmp_path / "report.json")]) == 0
    assert len(captured) == 1
    args = captured[0]
    assert args.exec_timeout == 5
    assert args.docker_timeout == 60
    assert args.exec_cpus == "1"
    assert args.exec_memory == "256m"
    assert run_calls[0][1]["workers"] == pilot.DEFAULT_WORKERS
