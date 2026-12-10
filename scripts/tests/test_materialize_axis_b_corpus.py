import json
from pathlib import Path
import sys

import pytest


SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import materialize_axis_b_corpus as corpus
import python_source_closure as source_closure


def _verifier_posture():
    return {
        "container_mode": True,
        "host_execution": False,
        "docker_image_digest": "sha256:" + "1" * 64,
        "gcc_major": 13,
        "c_standard": "c11",
        "compile_flags": [
            "-std=c11", "-Wall", "-Wextra", "-Werror", "-pedantic",
            "-fanalyzer",
        ],
        "sanitizers": ["address", "undefined"],
        "bound_execution_checks": True,
    }


def _admitted_reference():
    return {
        "admitted": True,
        "verification": {"success": True, "failure_kind": None, "errors": []},
        "reasoning": {"passed": True},
        "adequacy": {"passed": True},
        "discrimination": {"conclusive": True, "discriminates": True},
    }


def _reference_result(task, admission, *, code="good"):
    return {
        "topic": task[0], "idx": task[1], "tier": task[2],
        "quad": {"instruction": "solve", "reasoning": "proof", "code": code},
        "reference_admission": admission,
        "negatives": [], "emitted_by_mode": {}, "skipped": [],
    }


def _worker_precommit(task, quad, *, digest=None):
    payload = {
        "profile": corpus.WORKER_QUAD_PRECOMMIT_PROFILE,
        "topic": task[0],
        "idx": task[1],
        "tier": task[2],
        "quad": quad,
        "quad_sha256": digest or corpus.canonical_sha256(quad),
    }
    return corpus._PRECOMMIT_PREFIX + json.dumps(payload, sort_keys=True) + "\n"


def test_deduplicate_jsonl_drops_exact_and_whitespace_equivalents(tmp_path):
    path = tmp_path / "pairs.jsonl"
    rows = [
        {"prompt": "p", "chosen": "good code", "rejected": "bad code"},
        {"prompt": "p", "chosen": "good code", "rejected": "bad code"},
        {"prompt": "p", "chosen": "good  code", "rejected": "bad\ncode"},
        {"prompt": "q", "chosen": "good", "rejected": "bad"},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    counts = corpus._deduplicate_jsonl(path)
    assert counts == {"converter_rows": 4, "exact_duplicate_drops": 1,
                      "normalized_duplicate_drops": 1, "pair_count": 2}
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


def test_worker_result_is_bound_to_requested_task(monkeypatch):
    task = (103, 0, 2)
    quad = {"instruction": "solve", "reasoning": "proof", "code": "good"}
    stdout = _worker_precommit(task, quad) + corpus._RESULT_PREFIX + json.dumps({
        "topic": 103, "idx": 0, "tier": 2, "quad": quad,
    }) + "\n"
    monkeypatch.setattr(
        corpus, "_invoke_worker",
        lambda *_args, **_kwargs: (0, stdout, "", False, None),
    )
    assert corpus._run_task((103, 0, 2), 10)["tier"] == 2


def test_worker_outer_timeout_with_exact_precommit_is_retryable(monkeypatch):
    task = (64, 0, 0)
    quad = {"instruction": "solve", "reasoning": "proof", "code": "good"}
    monkeypatch.setattr(
        corpus, "_invoke_worker",
        lambda *_args, **_kwargs:
            (-15, _worker_precommit(task, quad), "terminated", True, "graceful"),
    )
    initial = corpus._run_task(task, 180, "sha256:" + "1" * 64)
    verification = initial["reference_admission"]["verification"]
    assert verification["failure_kind"] == "infrastructure_timeout"
    assert verification["outer_task_timeout"] == {
        "profile": corpus.WORKER_QUAD_PRECOMMIT_PROFILE,
        "task": [64, 0, 0],
        "timeout_seconds": 180,
        "quad_sha256": corpus.canonical_sha256(quad),
        "cleanup": "graceful",
    }
    replacement = _reference_result(task, _admitted_reference())
    monkeypatch.setattr(corpus, "_run_task", lambda *_args: replacement)
    results, reconciliation = corpus._reconcile_reference_infrastructure(
        [initial], 180, "sha256:" + "1" * 64, 1)
    manifest = {
        "schema_version": 3,
        "admission": dict(corpus.ADMISSION_CONTRACT),
        "positive_sample_count": 1,
        "reference_admission": corpus.build_reference_admission_binding(
            corpus._reference_admission_evidence(results), _verifier_posture()),
        "reference_reconciliation": reconciliation,
    }
    corpus.validate_manifest_authority(manifest, [task])

    forged = json.loads(json.dumps(manifest))
    entry = forged["reference_reconciliation"]["entries"][0]
    outer = entry["initial_admission"]["verification"]["outer_task_timeout"]
    outer["task"] = [65, 0, 0]
    entry["initial_verification_sha256"] = corpus.canonical_sha256(
        entry["initial_admission"]["verification"])
    entry["initial_admission_result_sha256"] = corpus.canonical_sha256(
        entry["initial_admission"])
    forged["reference_reconciliation"]["evidence_sha256"] = \
        corpus.canonical_sha256(forged["reference_reconciliation"]["entries"])
    with pytest.raises(ValueError, match="outer task timeout"):
        corpus.validate_manifest_authority(forged, [task])


@pytest.mark.parametrize(
    "variant",
    ["missing", "duplicate", "wrong_task", "bool_task", "bad_digest"],
)
def test_worker_outer_timeout_refuses_unbound_precommit(monkeypatch, variant):
    task = (64, 0, 0)
    quad = {"instruction": "solve", "reasoning": "proof", "code": "good"}
    line = _worker_precommit(task, quad)
    if variant == "missing":
        stdout = ""
    elif variant == "duplicate":
        stdout = line + line
    elif variant == "wrong_task":
        stdout = _worker_precommit((65, 0, 0), quad)
    elif variant == "bool_task":
        payload = json.loads(line[len(corpus._PRECOMMIT_PREFIX):])
        payload["topic"] = True
        stdout = corpus._PRECOMMIT_PREFIX + json.dumps(payload) + "\n"
    else:
        stdout = _worker_precommit(task, quad, digest="9" * 64)
    monkeypatch.setattr(
        corpus, "_invoke_worker",
        lambda *_args, **_kwargs: (-15, stdout, "", True, "graceful"),
    )
    with pytest.raises(RuntimeError, match="precommit"):
        corpus._run_task(task, 180, "sha256:" + "1" * 64)


def test_worker_success_refuses_quad_precommit_drift(monkeypatch):
    task = (64, 0, 0)
    quad = {"instruction": "solve", "reasoning": "proof", "code": "good"}
    changed = {**quad, "code": "changed"}
    stdout = _worker_precommit(task, quad) + corpus._RESULT_PREFIX + json.dumps({
        "topic": task[0], "idx": task[1], "tier": task[2], "quad": changed,
    }) + "\n"
    monkeypatch.setattr(
        corpus, "_invoke_worker",
        lambda *_args, **_kwargs: (0, stdout, "", False, None),
    )
    with pytest.raises(RuntimeError, match="precommit"):
        corpus._run_task(task, 180, "sha256:" + "1" * 64)


@pytest.mark.parametrize(
    ("execution", "message"),
    [
        ((1, "", "worker failed", False, None), "failed"),
        ((-9, "", "cleanup failed", True, "failed"), "cleanup"),
    ],
)
def test_worker_process_failures_remain_terminal(monkeypatch, execution, message):
    monkeypatch.setattr(
        corpus, "_invoke_worker", lambda *_args, **_kwargs: execution)
    with pytest.raises(RuntimeError, match=message):
        corpus._run_task((64, 0, 0), 180, "sha256:" + "1" * 64)


def test_worker_invocation_terminates_and_reaps_outer_timeout(tmp_path):
    program = (
        "import signal,time\n"
        "def stop(*_):\n"
        "    raise SystemExit(0)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        "print('ready', flush=True)\n"
        "time.sleep(60)\n"
    )
    returncode, stdout, _stderr, timed_out, cleanup = corpus._invoke_worker(
        [sys.executable, "-c", program],
        cwd=tmp_path,
        env=dict(corpus.os.environ),
        timeout=1,
    )
    assert returncode == 0
    assert stdout.strip() == "ready"
    assert timed_out is True
    assert cleanup == "graceful"


def test_worker_program_flushes_precommit_before_verifier():
    assert "flush=True" in corpus._WORKER
    assert corpus._WORKER.index(corpus._PRECOMMIT_PREFIX) < \
        corpus._WORKER.index("admit_c_quad")


def test_task_collection_stops_after_terminal_failure(monkeypatch):
    tasks = [(64, 0, tier) for tier in range(4)]
    calls = []

    def fail_first(task, *_args):
        calls.append(task)
        raise RuntimeError("terminal worker failure")

    monkeypatch.setattr(corpus, "_run_task", fail_first)
    with pytest.raises(RuntimeError, match="terminal worker failure"):
        corpus._collect_task_results(
            tasks, workers=1, timeout=180,
            verifier_image="sha256:" + "1" * 64)
    assert calls == [tasks[0]]


def test_reference_infrastructure_failure_is_retried_serially_and_bound(monkeypatch):
    task = (64, 0, 0)
    initial = _reference_result(task, {
        "admitted": False,
        "verification": {
            "success": False,
            "failure_kind": "forced_edge_infrastructure_error",
        },
    })
    replacement = _reference_result(task, _admitted_reference())
    calls = []

    def retry(requested, timeout, image):
        calls.append((requested, timeout, image))
        return replacement

    monkeypatch.setattr(corpus, "_run_task", retry)
    results, evidence = corpus._reconcile_reference_infrastructure(
        [initial], 240, "sha256:" + "1" * 64, 1)
    assert results == [replacement]
    assert calls == [(task, 240, "sha256:" + "1" * 64)]
    assert evidence["profile"] == \
        corpus.REFERENCE_RECONCILIATION_PROFILE
    assert evidence["initial_failure_count"] == 1
    assert evidence["reconciled_count"] == 1
    assert evidence["entries"][0]["initial_failure_kind"] == \
        "forced_edge_infrastructure_error"
    assert evidence["entries"][0]["initial_admitted"] is False
    assert evidence["entries"][0]["initial_verification_success"] is False
    assert evidence["entries"][0]["initial_admission"] == \
        initial["reference_admission"]
    assert evidence["entries"][0]["quad"] == initial["quad"]
    assert evidence["entries"][0]["attempts"][0]["quad"] == replacement["quad"]
    assert evidence["entries"][0]["attempts"][0]["admitted"] is True
    manifest = {
        "schema_version": 3,
        "admission": dict(corpus.ADMISSION_CONTRACT),
        "positive_sample_count": 1,
        "reference_admission": corpus.build_reference_admission_binding(
            corpus._reference_admission_evidence(results), _verifier_posture()),
        "reference_reconciliation": evidence,
    }
    corpus.validate_manifest_authority(manifest, [task])
    missing = dict(manifest)
    missing.pop("reference_reconciliation")
    with pytest.raises(ValueError, match="reconciliation must be an object"):
        corpus.validate_manifest_authority(missing, [task])
    tampered = json.loads(json.dumps(manifest))
    tampered_entry = tampered["reference_reconciliation"]["entries"][0]
    tampered_entry["initial_failure_kind"] = "forced_edge_unsupported"
    tampered["reference_reconciliation"]["evidence_sha256"] = \
        corpus.canonical_sha256(
            tampered["reference_reconciliation"]["entries"])
    with pytest.raises(ValueError, match="non-infrastructure"):
        corpus.validate_manifest_authority(tampered, [task])

    stale_profile = json.loads(json.dumps(manifest))
    stale_profile["reference_reconciliation"]["profile"] = \
        "verifier-infrastructure-serial-retry-v2"
    with pytest.raises(ValueError, match="profile is stale"):
        corpus.validate_manifest_authority(stale_profile, [task])


def test_reference_timeout_is_retried_serially_and_bound(monkeypatch):
    task = (64, 0, 0)
    initial = _reference_result(task, {
        "admitted": False,
        "verification": {
            "success": False,
            "failure_kind": "infrastructure_timeout",
        },
    })
    replacement = _reference_result(task, _admitted_reference())
    calls = []

    def retry(requested, timeout, image):
        calls.append((requested, timeout, image))
        return replacement

    monkeypatch.setattr(corpus, "_run_task", retry)
    results, evidence = corpus._reconcile_reference_infrastructure(
        [initial], 240, "sha256:" + "1" * 64, 1)
    assert results == [replacement]
    assert calls == [(task, 240, "sha256:" + "1" * 64)]
    assert evidence["profile"] == \
        "verifier-infrastructure-serial-retry-v3"
    assert corpus.REFERENCE_RETRYABLE_FAILURE_KINDS == frozenset({
        "forced_edge_infrastructure_error", "infrastructure_timeout",
    })
    assert evidence["initial_failure_count"] == 1
    assert evidence["reconciled_count"] == 1
    assert evidence["entries"][0]["initial_failure_kind"] == \
        "infrastructure_timeout"
    manifest = {
        "schema_version": 3,
        "admission": dict(corpus.ADMISSION_CONTRACT),
        "positive_sample_count": 1,
        "reference_admission": corpus.build_reference_admission_binding(
            corpus._reference_admission_evidence(results), _verifier_posture()),
        "reference_reconciliation": evidence,
    }
    corpus.validate_manifest_authority(manifest, [task])


@pytest.mark.parametrize(
    ("initial_kind", "intermediate_kind"),
    [
        ("forced_edge_infrastructure_error", "infrastructure_timeout"),
        ("infrastructure_timeout", "forced_edge_infrastructure_error"),
    ],
)
def test_reference_retry_continues_across_infrastructure_kinds(
        monkeypatch, initial_kind, intermediate_kind):
    task = (64, 0, 0)

    def failed(kind):
        return _reference_result(task, {
            "admitted": False,
            "verification": {"success": False, "failure_kind": kind},
        })

    replacements = iter([
        failed(intermediate_kind),
        _reference_result(task, _admitted_reference()),
    ])
    calls = []

    def retry(*_args):
        calls.append(True)
        return next(replacements)

    monkeypatch.setattr(corpus, "_run_task", retry)
    results, reconciliation = corpus._reconcile_reference_infrastructure(
        [failed(initial_kind)],
        240, "sha256:" + "1" * 64, 2)
    assert len(calls) == 2
    assert [attempt["failure_kind"] for attempt in
            reconciliation["entries"][0]["attempts"]] == [
        intermediate_kind, None,
    ]
    manifest = {
        "schema_version": 3,
        "admission": dict(corpus.ADMISSION_CONTRACT),
        "positive_sample_count": 1,
        "reference_admission": corpus.build_reference_admission_binding(
            corpus._reference_admission_evidence(results), _verifier_posture()),
        "reference_reconciliation": reconciliation,
    }
    corpus.validate_manifest_authority(manifest, [task])


@pytest.mark.parametrize(
    "failure_kind",
    ["forced_edge_unsupported", "compilation", "infrastructure_error"],
)
def test_reference_non_retryable_failure_is_never_retried(
        monkeypatch, failure_kind):
    task = (64, 0, 0)
    initial = _reference_result(task, {
        "admitted": False,
        "verification": {
            "success": False,
            "failure_kind": failure_kind,
        },
    })
    monkeypatch.setattr(
        corpus, "_run_task",
        lambda *_args, **_kwargs: pytest.fail("semantic failure was retried"),
    )
    results, evidence = corpus._reconcile_reference_infrastructure(
        [initial], 240, "sha256:" + "1" * 64, 1)
    assert results == [initial]
    assert evidence["entries"] == []
    with pytest.raises(RuntimeError, match=failure_kind):
        corpus._reference_admission_evidence(results)


@pytest.mark.parametrize(
    "admission",
    [
        {"verification": {
            "success": False,
            "failure_kind": "forced_edge_infrastructure_error",
        }},
        {"admitted": True, "verification": {
            "success": False,
            "failure_kind": "forced_edge_infrastructure_error",
        }},
        {"admitted": False, "verification": {
            "success": True,
            "failure_kind": "forced_edge_infrastructure_error",
        }},
        {"verification": {
            "success": False,
            "failure_kind": "infrastructure_timeout",
        }},
        {"admitted": True, "verification": {
            "success": False,
            "failure_kind": "infrastructure_timeout",
        }},
        {"admitted": False, "verification": {
            "success": True,
            "failure_kind": "infrastructure_timeout",
        }},
    ],
)
def test_reference_malformed_infrastructure_verdict_is_never_retried(
        monkeypatch, admission):
    task = (64, 0, 0)
    initial = _reference_result(task, admission)
    monkeypatch.setattr(
        corpus, "_run_task",
        lambda *_args, **_kwargs: pytest.fail("malformed verdict was retried"),
    )
    results, evidence = corpus._reconcile_reference_infrastructure(
        [initial], 240, "sha256:" + "1" * 64, 1)
    assert results == [initial]
    assert evidence["entries"] == []
    with pytest.raises(RuntimeError, match="malformed_reference_admission"):
        corpus._reference_admission_evidence(results)


def test_reference_retry_stops_on_malformed_infrastructure_replacement(
        monkeypatch):
    task = (64, 0, 0)
    initial = _reference_result(task, {
        "admitted": False,
        "verification": {
            "success": False,
            "failure_kind": "forced_edge_infrastructure_error",
        },
    })
    malformed = _reference_result(task, {
        "verification": {
            "success": False,
            "failure_kind": "forced_edge_infrastructure_error",
        },
    })
    calls = []

    def retry(*_args):
        calls.append(True)
        return malformed

    monkeypatch.setattr(corpus, "_run_task", retry)
    results, evidence = corpus._reconcile_reference_infrastructure(
        [initial], 240, "sha256:" + "1" * 64, 2)
    assert results == [malformed]
    assert len(calls) == 1
    assert len(evidence["entries"][0]["attempts"]) == 1
    with pytest.raises(RuntimeError, match="malformed_reference_admission"):
        corpus._reference_admission_evidence(results)


def test_reference_admission_rejects_success_with_failure_kind():
    task = (64, 0, 0)
    admission = _admitted_reference()
    admission["verification"]["failure_kind"] = \
        "forced_edge_infrastructure_error"
    with pytest.raises(RuntimeError, match="malformed_reference_admission"):
        corpus._reference_admission_evidence([
            _reference_result(task, admission)
        ])


def test_reconciliation_must_join_final_reference_evidence(monkeypatch):
    task = (64, 0, 0)
    initial = _reference_result(task, {
        "admitted": False,
        "verification": {
            "success": False,
            "failure_kind": "forced_edge_infrastructure_error",
        },
    })
    replacement = _reference_result(task, _admitted_reference())
    monkeypatch.setattr(corpus, "_run_task", lambda *_args: replacement)
    results, reconciliation = corpus._reconcile_reference_infrastructure(
        [initial], 240, "sha256:" + "1" * 64, 1)
    manifest = {
        "schema_version": 3,
        "admission": dict(corpus.ADMISSION_CONTRACT),
        "positive_sample_count": 1,
        "reference_admission": corpus.build_reference_admission_binding(
            corpus._reference_admission_evidence(results), _verifier_posture()),
        "reference_reconciliation": reconciliation,
    }
    for field in (
        "quad_sha256", "admission_result_sha256", "verification_sha256",
    ):
        forged = json.loads(json.dumps(manifest))
        if field == "quad_sha256":
            entry = forged["reference_reconciliation"]["entries"][0]
            entry["quad"]["forged"] = True
            entry[field] = corpus.canonical_sha256(entry["quad"])
            attempt = entry["attempts"][-1]
            attempt["quad"] = dict(entry["quad"])
            attempt[field] = entry[field]
        else:
            attempt = forged["reference_reconciliation"]["entries"][0][
                "attempts"][-1]
            if field == "admission_result_sha256":
                attempt["admission"]["forged"] = True
            else:
                attempt["admission"]["verification"]["forged"] = True
                attempt["verification_sha256"] = corpus.canonical_sha256(
                    attempt["admission"]["verification"])
            attempt["admission_result_sha256"] = corpus.canonical_sha256(
                attempt["admission"])
        forged["reference_reconciliation"]["evidence_sha256"] = \
            corpus.canonical_sha256(
                forged["reference_reconciliation"]["entries"])
        with pytest.raises(ValueError, match="does not join final admission"):
            corpus.validate_manifest_authority(forged, [task])

    malformed_continuation = json.loads(json.dumps(manifest))
    final_attempt = malformed_continuation["reference_reconciliation"][
        "entries"][0]["attempts"][0]
    intermediate_admission = {
        "admitted": True,
        "verification": {
            "success": False,
            "failure_kind": "forced_edge_infrastructure_error",
        },
    }
    malformed_continuation["reference_reconciliation"]["entries"][0][
        "attempts"] = [{
            **final_attempt,
            "round": 1,
            "failure_kind": "forced_edge_infrastructure_error",
            "admitted": True,
            "verification_success": False,
            "admission": intermediate_admission,
            "admission_result_sha256": corpus.canonical_sha256(
                intermediate_admission),
            "verification_sha256": corpus.canonical_sha256(
                intermediate_admission["verification"]),
        }, {
            **final_attempt,
            "round": 2,
        }]
    malformed_continuation["reference_reconciliation"]["max_rounds"] = 2
    malformed_continuation["reference_reconciliation"]["evidence_sha256"] = \
        corpus.canonical_sha256(
            malformed_continuation["reference_reconciliation"]["entries"])
    with pytest.raises(ValueError, match="continued after"):
        corpus.validate_manifest_authority(malformed_continuation, [task])

    non_retryable_continuation = json.loads(json.dumps(manifest))
    final_attempt = non_retryable_continuation["reference_reconciliation"][
        "entries"][0]["attempts"][0]
    non_retryable_admission = {
        "admitted": False,
        "verification": {
            "success": False,
            "failure_kind": "infrastructure_error",
        },
    }
    non_retryable_continuation["reference_reconciliation"]["entries"][0][
        "attempts"] = [{
            **final_attempt,
            "round": 1,
            "failure_kind": "infrastructure_error",
            "admitted": False,
            "verification_success": False,
            "admission": non_retryable_admission,
            "admission_result_sha256": corpus.canonical_sha256(
                non_retryable_admission),
            "verification_sha256": corpus.canonical_sha256(
                non_retryable_admission["verification"]),
        }, {
            **final_attempt,
            "round": 2,
        }]
    non_retryable_continuation["reference_reconciliation"]["max_rounds"] = 2
    non_retryable_continuation["reference_reconciliation"]["evidence_sha256"] = \
        corpus.canonical_sha256(
            non_retryable_continuation["reference_reconciliation"]["entries"])
    with pytest.raises(ValueError, match="continued after"):
        corpus.validate_manifest_authority(non_retryable_continuation, [task])


def test_reconciliation_opens_initial_and_intermediate_evidence(monkeypatch):
    task = (64, 0, 0)

    def rejected():
        return _reference_result(task, {
            "admitted": False,
            "verification": {
                "success": False,
                "failure_kind": "forced_edge_infrastructure_error",
            },
        })

    replacement = _reference_result(task, _admitted_reference())
    retries = iter([rejected(), replacement])
    monkeypatch.setattr(corpus, "_run_task", lambda *_args: next(retries))
    results, reconciliation = corpus._reconcile_reference_infrastructure(
        [rejected()], 240, "sha256:" + "1" * 64, 2)
    manifest = {
        "schema_version": 3,
        "admission": dict(corpus.ADMISSION_CONTRACT),
        "positive_sample_count": 1,
        "reference_admission": corpus.build_reference_admission_binding(
            corpus._reference_admission_evidence(results), _verifier_posture()),
        "reference_reconciliation": reconciliation,
    }
    corpus.validate_manifest_authority(manifest, [task])
    mutations = (
        ("initial_admission_result_sha256", None),
        ("initial_verification_sha256", None),
        ("quad_sha256", 0),
        ("admission_result_sha256", 0),
        ("verification_sha256", 0),
    )
    for field, attempt_index in mutations:
        forged = json.loads(json.dumps(manifest))
        entry = forged["reference_reconciliation"]["entries"][0]
        target = entry if attempt_index is None else entry["attempts"][attempt_index]
        if field == "quad_sha256":
            target["quad"]["forged"] = True
            target[field] = corpus.canonical_sha256(target["quad"])
        else:
            target[field] = "9" * 64
        forged["reference_reconciliation"]["evidence_sha256"] = \
            corpus.canonical_sha256(
                forged["reference_reconciliation"]["entries"])
        with pytest.raises(ValueError, match="is stale"):
            corpus.validate_manifest_authority(forged, [task])


def test_reference_infrastructure_retry_refuses_quad_drift(monkeypatch):
    task = (64, 0, 0)
    initial = _reference_result(task, {
        "admitted": False,
        "verification": {
            "success": False,
            "failure_kind": "forced_edge_infrastructure_error",
        },
    })
    monkeypatch.setattr(
        corpus, "_run_task",
        lambda *_args, **_kwargs:
            _reference_result(task, _admitted_reference(), code="changed"),
    )
    with pytest.raises(RuntimeError, match="changed reference quad"):
        corpus._reconcile_reference_infrastructure(
            [initial], 240, "sha256:" + "1" * 64, 1)


@pytest.mark.parametrize(
    ("replacement_kind", "expected_calls"),
    [("forced_edge_unsupported", 1),
     ("infrastructure_error", 1),
     ("forced_edge_infrastructure_error", 2),
     ("infrastructure_timeout", 2)],
)
def test_reference_infrastructure_retry_stops_on_semantic_or_cap(
        monkeypatch, replacement_kind, expected_calls):
    task = (64, 0, 0)

    def failed(kind):
        return _reference_result(task, {
            "admitted": False,
            "verification": {"success": False, "failure_kind": kind},
        })

    calls = []

    def retry(*_args, **_kwargs):
        calls.append(True)
        return failed(replacement_kind)

    monkeypatch.setattr(corpus, "_run_task", retry)
    results, evidence = corpus._reconcile_reference_infrastructure(
        [failed("forced_edge_infrastructure_error")],
        240, "sha256:" + "1" * 64, 2)
    assert len(calls) == expected_calls
    assert len(evidence["entries"][0]["attempts"]) == expected_calls
    assert evidence["reconciled_count"] == 0
    with pytest.raises(RuntimeError, match=replacement_kind):
        corpus._reference_admission_evidence(results)


def test_source_bindings_cover_materializer_mutator_converter_and_family():
    bindings = corpus._source_bindings([(103, 0, 2), (103, 0, 3)])
    assert bindings["profile"] == "python-import-closure-v1"
    assert {
        "scripts/materialize_axis_b_corpus.py",
        "scripts/axis_b_manifest.py",
        "scripts/mutation_library.py",
        "scripts/python_source_closure.py",
        "scripts/sample_test_entry.py",
        "scripts/topic_families/__init__.py",
        "scripts/topic_families/_bounded_array_family.py",
        "gem_pipeline/train_evolved_weights.py",
        "gem_pipeline/tokenizer.py",
        "strict_c_pipeline/src/generation/converter.py",
        "strict_c_pipeline/src/verification/engine.py",
        "strict_c_pipeline/src/verification/spec_markers.py",
        "scripts/topic_families/family_topic_103.py",
    } <= set(bindings["files"])
    assert len(bindings["aggregate_sha256"]) == 64


@pytest.mark.parametrize("mutated_authority", ["source", "tokenizer"])
def test_materialize_refuses_concurrent_authority_mutation(
        tmp_path, monkeypatch, mutated_authority):
    monkeypatch.setattr(corpus, "ROOT", tmp_path)
    for relative in source_closure.axis_b_source_entry_paths([103]):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# held source\n", encoding="utf-8")
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer_path.write_text("{}\n", encoding="utf-8")
    source_path = tmp_path / "scripts/topic_families/family_topic_103.py"

    def mutate_held_authority(*_args, **_kwargs):
        target = source_path if mutated_authority == "source" else tokenizer_path
        target.write_text("# changed concurrently\n", encoding="utf-8")
        return {"schema_version": 2}

    monkeypatch.setattr(corpus, "_materialize_held", mutate_held_authority)
    manifest_path = tmp_path / "must-not-publish.manifest.json"
    with pytest.raises(ValueError, match="changed"):
        corpus.materialize(
            [(103, 0, 0)],
            tmp_path / "pairs.jsonl",
            manifest_path,
            workers=1,
            timeout=1,
            tokenizer_path=tokenizer_path,
        )
    assert not manifest_path.exists()


def test_audit_provenance_binds_rows_and_returns_drops(tmp_path):
    output = tmp_path / "pairs.jsonl"
    output.write_text(json.dumps({
        "prompt": "one", "chosen": "proof\ngood", "rejected": "proof\nbad-one",
    }) + "\n", encoding="utf-8")
    contrasts = [
        {"topic": 56, "idx": 0, "tier": 0, "mode": "off_by_one",
         "prompt": "one", "code": "bad-one"},
        {"topic": 57, "idx": 0, "tier": 1, "mode": "off_by_one",
         "prompt": "two", "code": "bad-two"},
    ]
    accepted, dropped = corpus._audit_provenance(output, contrasts)
    assert accepted == [{"topic": 56, "idx": 0, "tier": 0, "mode": "off_by_one"}]
    assert dropped == [{"topic": 57, "idx": 0, "tier": 1, "mode": "off_by_one"}]


def test_materialize_records_provenance_distributions_and_digest(tmp_path, monkeypatch):
    quad = {"instruction": "solve", "reasoning": "proof", "code": "good"}
    negative = {"code": "bad", "spec_failure_mode": "off_by_one",
                "verified_admitted": False}
    monkeypatch.setattr(corpus, "_run_task", lambda task, timeout, image: {
        "topic": task[0], "idx": task[1], "tier": task[2], "quad": quad,
        "reference_admission": _admitted_reference(),
        "negatives": [negative, dict(negative)], "emitted_by_mode": {"off_by_one": 1},
        "skipped": [],
    })
    monkeypatch.setattr(
        corpus, "_resolve_verifier_posture",
        lambda _image: (_verifier_posture(), "sha256:" + "1" * 64),
    )

    class Tokenizer:
        @staticmethod
        def encode(text):
            return text.split()

    tokenizer = Tokenizer()
    monkeypatch.setattr(corpus, "_load_tokenizer", lambda _path: tokenizer)

    def converter(source, output, require_verification=True, tokenizer=None,
                  token_budget=None):
        assert tokenizer is not None
        assert token_budget == corpus.DEFAULT_SEQ_LEN - corpus.TOKEN_HEADROOM
        payload = json.loads(Path(source).read_text(encoding="utf-8"))
        assert payload[0]["verification"]["success"] is True
        assert payload[0]["verification"]["discrimination"] == {
            "conclusive": True, "discriminates": True,
        }
        assert len(payload[0]["quadruplet"]["negatives"]) == 1
        Path(output).write_text(json.dumps(
            {"prompt": "solve", "chosen": "proof\ngood", "rejected": "proof\nbad"}) + "\n",
            encoding="utf-8")
        return 1

    monkeypatch.setattr(corpus, "_load_converter", lambda: converter)
    output = tmp_path / "pairs.jsonl"
    manifest_path = tmp_path / "manifest.json"
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer_path.write_text("{}\n", encoding="utf-8")
    manifest = corpus.materialize(
        [(103, 0, 2)], output, manifest_path, 1, 10,
        tokenizer_path=tokenizer_path)
    assert manifest["schema_version"] == 3
    assert manifest["admission"]["negative"].endswith(
        "require_admit_c_quad=True)")
    assert manifest["reference_admission"]["all_admitted"] is True
    assert manifest["reference_admission"]["admitted_task_count"] == 1
    assert manifest["reference_reconciliation"]["initial_failure_count"] == 0
    assert manifest["reference_admission"]["evidence"][0]["admitted"] is True
    assert manifest["raw_negative_count"] == 2
    assert manifest["source_duplicate_drops"] == 1
    assert manifest["pair_count"] == 1
    assert manifest["token_budget_drops"] == 0
    assert manifest["other_converter_gate_drops"] == 0
    assert manifest["token_budget_binding"]["max_tokens"] == 3040
    assert manifest["token_budget_binding"]["max_accepted_tokens"] == 3
    assert manifest["distribution"]["failure_mode"] == {"off_by_one": 1}
    assert manifest["accepted_distribution"]["family"] == {"103": 1}
    assert manifest["accepted_provenance"] == [
        {"topic": 103, "idx": 0, "tier": 2, "mode": "off_by_one"}]
    assert manifest["converter_drops"] == []
    assert manifest["output_sha256"] == corpus._sha256(output)
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == manifest


@pytest.mark.parametrize(
    ("admission", "failure_kind"),
    [
        ({"admitted": False, "verification": {
            "success": False, "failure_kind": "forced_edge_unsupported"}},
         "forced_edge_unsupported"),
        ({"admitted": True}, "malformed_reference_admission"),
    ],
)
def test_materialize_refuses_reference_without_full_admission(
        tmp_path, monkeypatch, admission, failure_kind):
    quad = {"instruction": "solve", "reasoning": "proof", "code": "good"}
    monkeypatch.setattr(corpus, "_run_task", lambda task, timeout, image: {
        "topic": task[0], "idx": task[1], "tier": task[2], "quad": quad,
        "reference_admission": admission,
        "negatives": [], "emitted_by_mode": {}, "skipped": [],
    })
    monkeypatch.setattr(
        corpus, "_resolve_verifier_posture",
        lambda _image: (_verifier_posture(), "sha256:" + "1" * 64),
    )
    monkeypatch.setattr(corpus, "_load_tokenizer", lambda _path: object())
    output = tmp_path / "must-not-publish.jsonl"
    with pytest.raises(RuntimeError, match=failure_kind):
        corpus._materialize_held(
            [(103, 0, 2)], output, 1, 10, tmp_path / "tokenizer.json",
            corpus.DEFAULT_SEQ_LEN, corpus.DEFAULT_CONTAINER_IMAGE,
            source_bindings={}, tokenizer_sha256="0" * 64,
        )
    assert not output.exists()


def test_exact_token_audit_rejects_oversized_emitted_pair(tmp_path):
    output = tmp_path / "pairs.jsonl"
    output.write_text(json.dumps({
        "prompt": "p", "chosen": "good", "rejected": "bad",
    }) + "\n", encoding="utf-8")

    class Tokenizer:
        @staticmethod
        def encode(text):
            return list(text)

    try:
        corpus._audit_token_budget(output, Tokenizer(), 3)
    except RuntimeError as exc:
        assert "exceeds exact token budget" in str(exc)
    else:
        raise AssertionError("oversized pair was accepted")
