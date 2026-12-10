"""Checkpoint-error mutation A/B harness tests.

The harness compares a uniform mutation debugging dataset against a
checkpoint-error-weighted mutation debugging dataset at fixed dataset size.
The heavy parts (dataset generation, training, model eval) are injected so the
contract is testable without GPU or Docker.
"""

import json
import hashlib
import os
import sys
import tempfile
import inspect

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from checkpoint_mutation_ab import (  # noqa: E402
    check_eval_signal,
    check_profile_signal,
    load_error_profile,
    run_checkpoint_mutation_ab,
    validate_generation_manifest,
)


def _bucket(bid, accuracy, count=30, auditable=None):
    aud = count if auditable is None else auditable
    return {
        "bucket_id": bid,
        "accuracy": accuracy,
        "count": count,
        "auditable": aud,
        "success_count": int(accuracy * aud),
    }


def _profile_document(*, histogram=None, dataset_sha256="d" * 64):
    histogram = histogram or {"sanitizer": 9, "wrong_output": 7}
    classified = sum(histogram.values())
    return {
        "schema_version": 2,
        "generated_by": "gem_pipeline/harvest_checkpoint_errors.py",
        "histogram": histogram,
        "provenance": {
            "source_revision": "0" * 40,
            "checkpoint": "checkpoint.pt",
            "checkpoint_sha256": "a" * 64,
            "checkpoint_training_state_sha256": "2" * 64,
            "tokenizer": "tokenizer.json",
            "tokenizer_sha256": "b" * 64,
            "tokenizer_manifest": "tokenizer.json.manifest.json",
            "tokenizer_manifest_sha256": "c" * 64,
            "dataset": "dataset.json",
            "dataset_sha256": dataset_sha256,
            "dataset_rows": 100,
            "jsonl_sha256": "e" * 64,
            "reasoning_format": "think-v1",
            "architecture": {
                "d_model": 32, "num_heads": 4, "n_layers": 1,
                "n_kv_heads": 4, "seq_len": 64, "rope_theta": 10000.0,
                "d_ff": 128, "use_mla": False, "use_moe": False,
                "num_experts": 0, "moe_top_k": 2, "moe_aux_coef": 0.01,
            },
            "selected_case_sha256": "f" * 64,
            "result_sha256": "1" * 64,
            "sampling": {
                "seed": 0, "sample_count": classified, "group_size": 2,
                "max_new_tokens": 64, "seq_len": 64,
                "temperature": 0.8, "top_k": 10, "greedy": False,
            },
            "verifier": {
                "container_mode": True, "link": True,
                "require_distinct_outputs": True,
                "container_image_reference": "verifier:test",
                "container_image": "sha256:" + "9" * 64,
                "gcc_version": "gcc 13.3.0",
                "exec_timeout": 5, "docker_timeout": 60,
                "exec_cpus": "1", "exec_memory": "512m",
            },
            "runtime": {
                "deterministic_algorithms": True,
                "python": "3.12", "torch": "2.12", "device": "cpu",
            },
            "stats": {
                "cases": classified, "rollouts": classified * 2,
                "classified": classified, "excluded": 0,
                "passed": classified,
                "raw_failure_kinds": {"testbench_rejection": classified},
            },
        },
    }


def test_load_error_profile_reads_committed_histogram():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "profile.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(_profile_document(histogram={
                "sanitizer": 9, "wrong_output": 7, "compile_error": 3,
            }), fh)

        loaded = load_error_profile(path)

    assert loaded["histogram"] == {"sanitizer": 9, "wrong_output": 7, "compile_error": 3}
    assert loaded["path"] == path


def test_load_error_profile_rejects_duplicate_authority_keys():
    import checkpoint_mutation_ab

    raw = (
        '{"schema_version":999,'
        + json.dumps(_profile_document(), separators=(",", ":"))[1:]
    ).encode("utf-8")

    with pytest.raises(SystemExit, match="duplicate JSON key: schema_version"):
        checkpoint_mutation_ab._load_error_profile_bytes(raw, "profile.json")


def test_profile_signal_requires_targetable_error_mass():
    with pytest.raises(RuntimeError, match="targetable"):
        check_profile_signal({"compile_error": 100}, min_targetable_total=10)

    report = check_profile_signal(
        {"compile_error": 100, "sanitizer": 8, "wrong_output": 7},
        min_targetable_total=10,
        min_per_targeted_category=5,
    )

    assert report["targetable_total"] == 15
    assert report["targeted_categories"] == {"sanitizer": 8, "wrong_output": 7}


def test_evaluation_outcome_rejects_verifier_infrastructure_failure():
    import checkpoint_mutation_ab

    with pytest.raises(RuntimeError, match="infrastructure failure"):
        checkpoint_mutation_ab._evaluation_outcome(
            {
                "success": False,
                "auditable": True,
                "verification": {
                    "success": False,
                    "failure_kind": "infrastructure_timeout",
                    "execution_attempted": False,
                },
            },
            evaluation_id="a" * 64,
            bucket_id=3,
            seed=1,
            arm="uniform",
        )


def test_runtime_identity_enables_and_reports_deterministic_execution():
    import checkpoint_mutation_ab
    import torch

    prior = torch.are_deterministic_algorithms_enabled()
    prior_cudnn = torch.backends.cudnn.deterministic
    prior_benchmark = torch.backends.cudnn.benchmark
    try:
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        identity = checkpoint_mutation_ab._evaluation_runtime_identity()
        assert identity["deterministic_algorithms"] is True
        assert identity["cudnn_deterministic"] is True
        assert identity["cudnn_benchmark"] is False
        assert torch.are_deterministic_algorithms_enabled()
    finally:
        torch.use_deterministic_algorithms(prior)
        torch.backends.cudnn.deterministic = prior_cudnn
        torch.backends.cudnn.benchmark = prior_benchmark


def test_eval_signal_requires_enough_auditable_samples_per_bucket():
    baseline = [_bucket(0, 0.90, auditable=25), _bucket(3, 0.50, auditable=4)]
    treatment = [_bucket(0, 0.91, auditable=25), _bucket(3, 0.60, auditable=25)]

    with pytest.raises(RuntimeError, match="bucket 3"):
        check_eval_signal(baseline, treatment, min_auditable_per_bucket=10)

    ok = check_eval_signal(
        [_bucket(0, 0.90, auditable=25), _bucket(3, 0.50, auditable=25)],
        treatment,
        min_auditable_per_bucket=10,
    )
    assert ok["checked_buckets"] == [0, 3]

    truncated = [_bucket(0, 0.5, auditable=25)]
    truncated[0]["truncated_count"] = 20
    with pytest.raises(RuntimeError, match="non-truncated"):
        check_eval_signal(
            truncated, truncated,
            min_auditable_per_bucket=5,
            min_nontruncated_per_bucket=10,
        )


def test_run_checkpoint_mutation_ab_pairs_arms_at_fixed_size_and_seed():
    built = []
    trained = []

    def build_dataset(arm, *, target_size, seed, profile_path=None):
        built.append((arm, target_size, seed, profile_path))
        return {
            "path": f"{arm}.json",
            "count": target_size,
            "source_sha256": [f"source-{i}" for i in range(target_size)],
        }

    def train_dataset(dataset, *, seed):
        trained.append((dataset["path"], seed))
        return f"ckpt:{dataset['path']}"

    def eval_checkpoint(checkpoint):
        hard = 0.50 if "uniform" in checkpoint else 0.64
        return [_bucket(0, 0.90), _bucket(3, hard)]

    report = run_checkpoint_mutation_ab(
        build_dataset,
        train_dataset,
        eval_checkpoint,
        error_profile={"sanitizer": 9, "wrong_output": 8},
        profile_path="profiles/ckpt.json",
        target_size=200,
        seed=13,
        min_targetable_total=10,
        min_per_targeted_category=5,
        min_eval_auditable_per_bucket=10,
    )

    assert built == [
        ("uniform", 200, 13, None),
        ("weighted", 200, 13, "profiles/ckpt.json"),
    ]
    assert trained == [("uniform.json", 13), ("weighted.json", 13)]
    assert report["verdict"] == "treatment_helps"
    assert report["config"]["target_size"] == 200
    assert report["config"]["seed"] == 13


def test_run_checkpoint_mutation_ab_rejects_mismatched_dataset_sizes():
    def build_dataset(arm, *, target_size, seed, profile_path=None):
        count = target_size if arm == "uniform" else target_size - 1
        return {"path": f"{arm}.json", "count": count}

    with pytest.raises(RuntimeError, match="fixed dataset size"):
        run_checkpoint_mutation_ab(
            build_dataset,
            lambda dataset, *, seed: dataset["path"],
            lambda checkpoint: [_bucket(0, 0.90), _bucket(3, 0.50)],
            error_profile={"sanitizer": 9, "wrong_output": 8},
            profile_path="profiles/ckpt.json",
            target_size=200,
            min_targetable_total=10,
            min_per_targeted_category=5,
            min_eval_auditable_per_bucket=10,
        )


def test_run_checkpoint_mutation_ab_rejects_different_source_sets():
    def build_dataset(arm, *, target_size, seed, profile_path=None):
        del seed, profile_path
        sources = list(range(target_size))
        if arm == "weighted":
            sources[-1] = 999
        return {
            "path": f"{arm}.json",
            "count": target_size,
            "source_sha256": sources,
        }

    with pytest.raises(RuntimeError, match="ordered source set"):
        run_checkpoint_mutation_ab(
            build_dataset,
            lambda dataset, *, seed: dataset["path"],
            lambda checkpoint: [_bucket(0, 0.90), _bucket(3, 0.50)],
            error_profile={"sanitizer": 9, "wrong_output": 8},
            profile_path="profiles/ckpt.json",
            target_size=3,
            min_targetable_total=10,
            min_per_targeted_category=5,
            min_eval_auditable_per_bucket=10,
        )


_TRANSACTION = "9" * 64


def _oracle_id(source):
    return _oracle_id_for_code(f"original-{source}", f"bench-{source}")


def _oracle_id_for_code(code, testbench):
    raw = json.dumps(
        {"code": code, "testbench": testbench},
        sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ).encode()
    return hashlib.sha256(raw).hexdigest()


def _write_dataset(path, arm, sources, *, suffix, category):
    rows = []
    for source_index, source in enumerate(sources):
        rows.append({
            "quadruplet": {
                "code": f"code-{source}-{suffix}",
                "original_code": f"original-{source}",
                "testbench": f"bench-{source}",
            },
            "verification": {
                "success": True,
                "original_passes": True,
                "buggy_fails": True,
                "execution_attempted": True,
            },
            "mutation_provenance": {
                "arm": arm,
                "source_index": source_index,
                "source_sha256": source,
                "source_oracle_sha256": _oracle_id(source),
                "seed": 13,
                "mutation_operator": f"op-{suffix}",
                "mutation_category": category,
            },
        })
    path.write_text(json.dumps({
        "schema_version": 2,
        "generation_transaction_sha256": _TRANSACTION,
        "samples": rows,
    }, indent=2))


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_manifest(path, uniform, weighted, profile, sources, *, different=2):
    profile_doc = json.loads(profile.read_text())
    count = len(sources)
    provenance = {
        "input_path": str((path.parent / "input.json").resolve()),
        "input_sha256": profile_doc["provenance"]["dataset_sha256"],
        "profile_path": str(profile.resolve()),
        "profile_sha256": _sha(profile),
        "profile_provenance": profile_doc["provenance"],
        "source_revision": "1" * 40,
        "runtime": {
            "python": "3.12",
            "platform": "Linux-test",
            "machine": "x86_64",
        },
        "seed": 13,
        "target_size": count,
    }
    summary = {
        "source_sha256": sources,
        "source_oracle_sha256": [_oracle_id(source) for source in sources],
        "accepted_pairs": count,
        "different_mutations": different,
        "different_categories": count,
        "category_intervention_rate": 1.0,
        "category_distribution_tv": 1.0,
        "arm_category_histograms": {
            "uniform": {"wrong_output": count},
            "weighted": {"sanitizer": count},
        },
        "profile_target_distribution": {
            "sanitizer": 9 / 16, "wrong_output": 7 / 16,
        },
        "arm_profile_distance_tv": {
            "uniform": 9 / 16, "weighted": 7 / 16,
        },
        "profile_distance_improvement": 2 / 16,
        "drops": {},
    }
    transaction = hashlib.sha256(json.dumps({
        "kind": "checkpoint_mutation_ab_generation",
        "provenance": provenance,
        "uniform_path": str(uniform.resolve()),
        "weighted_path": str(weighted.resolve()),
        "manifest_path": str(path.resolve()),
        "summary": summary,
    }, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
       allow_nan=False).encode("utf-8")).hexdigest()
    for dataset_path in (uniform, weighted):
        payload = json.loads(dataset_path.read_text())
        payload["generation_transaction_sha256"] = transaction
        dataset_path.write_text(json.dumps(payload, indent=2))
    path.write_text(json.dumps({
        "schema_version": 1,
        "kind": "checkpoint_mutation_ab_generation",
        "status": "complete",
        "generation_transaction_sha256": transaction,
        **provenance,
        "uniform_path": str(uniform.resolve()),
        "weighted_path": str(weighted.resolve()),
        "uniform_sha256": _sha(uniform),
        "weighted_sha256": _sha(weighted),
        **summary,
    }, indent=2))


def test_generation_manifest_binds_hashes_sources_and_intervention(tmp_path):
    sources = ["a" * 64, "b" * 64]
    uniform = tmp_path / "uniform.json"
    weighted = tmp_path / "weighted.json"
    profile = tmp_path / "profile.json"
    manifest = tmp_path / "manifest.json"
    profile.write_text(json.dumps(_profile_document()))
    _write_dataset(
        uniform, "uniform", sources, suffix="u", category="wrong_output")
    _write_dataset(
        weighted, "weighted", sources, suffix="w", category="sanitizer")
    _write_manifest(manifest, uniform, weighted, profile, sources)

    validated = validate_generation_manifest(
        str(manifest),
        uniform_path=str(uniform),
        weighted_path=str(weighted),
        profile_path=str(profile),
        target_size=2,
        min_category_interventions=2,
        min_category_intervention_rate=1.0,
        min_category_distribution_tv=1.0,
        min_profile_distance_improvement=0.125,
    )

    assert validated["source_sha256"] == sources
    assert validated["different_mutations"] == 2


def test_generation_manifest_rejects_duplicate_authority_keys(tmp_path):
    sources = ["a" * 64, "b" * 64]
    uniform = tmp_path / "uniform.json"
    weighted = tmp_path / "weighted.json"
    profile = tmp_path / "profile.json"
    manifest = tmp_path / "manifest.json"
    profile.write_text(json.dumps(_profile_document()))
    _write_dataset(
        uniform, "uniform", sources, suffix="u", category="wrong_output")
    _write_dataset(
        weighted, "weighted", sources, suffix="w", category="sanitizer")
    _write_manifest(manifest, uniform, weighted, profile, sources)
    manifest.write_text(
        '{"status":"incomplete",' + manifest.read_text().lstrip()[1:])

    with pytest.raises(RuntimeError, match="duplicate JSON key: status"):
        validate_generation_manifest(
            str(manifest), uniform_path=str(uniform),
            weighted_path=str(weighted), profile_path=str(profile),
            target_size=2)


@pytest.mark.parametrize("raw", [
    b'{"schema_version":999,"schema_version":2,"samples":[]}',
    b'{"schema_version":2,"samples":[],"ignored":1e999}',
])
def test_generated_arm_loader_rejects_ambiguous_json(raw):
    import checkpoint_mutation_ab

    with pytest.raises(RuntimeError, match="generated mutation dataset.*non-finite|"
                                           "generated mutation dataset.*duplicate"):
        checkpoint_mutation_ab._load_dataset_rows_bytes(raw, "arm.json")


@pytest.mark.parametrize("raw", [
    b'{"schema_version":999,"schema_version":2,"samples":[]}',
    b'{"schema_version":2,"samples":[],"ignored":1e999}',
])
def test_holdout_loader_rejects_ambiguous_authority_json(raw):
    import checkpoint_mutation_ab

    with pytest.raises(RuntimeError, match="verified holdout.*duplicate|"
                                           "verified holdout.*non-finite"):
        checkpoint_mutation_ab._load_verified_holdout_bytes(raw, "holdout.json")


def test_generation_manifest_requires_source_and_runtime_identity(tmp_path):
    sources = ["a" * 64, "b" * 64]
    uniform = tmp_path / "uniform.json"
    weighted = tmp_path / "weighted.json"
    profile = tmp_path / "profile.json"
    manifest = tmp_path / "manifest.json"
    profile.write_text(json.dumps(_profile_document()))
    _write_dataset(
        uniform, "uniform", sources, suffix="u", category="wrong_output")
    _write_dataset(
        weighted, "weighted", sources, suffix="w", category="sanitizer")
    _write_manifest(manifest, uniform, weighted, profile, sources)

    document = json.loads(manifest.read_text())
    document.pop("source_revision")
    manifest.write_text(json.dumps(document))
    with pytest.raises(RuntimeError, match="source revision"):
        validate_generation_manifest(
            str(manifest), uniform_path=str(uniform),
            weighted_path=str(weighted), profile_path=str(profile),
            target_size=2)

    _write_manifest(manifest, uniform, weighted, profile, sources)
    document = json.loads(manifest.read_text())
    document["runtime"]["machine"] = ""
    manifest.write_text(json.dumps(document))
    with pytest.raises(RuntimeError, match="runtime identity"):
        validate_generation_manifest(
            str(manifest), uniform_path=str(uniform),
            weighted_path=str(weighted), profile_path=str(profile),
            target_size=2)

    _write_manifest(manifest, uniform, weighted, profile, sources)
    document = json.loads(manifest.read_text())
    document["source_revision"] = "2" * 40
    manifest.write_text(json.dumps(document))
    with pytest.raises(RuntimeError, match="transaction SHA"):
        validate_generation_manifest(
            str(manifest), uniform_path=str(uniform),
            weighted_path=str(weighted), profile_path=str(profile),
            target_size=2)

    _write_manifest(manifest, uniform, weighted, profile, sources)
    uniform_doc = json.loads(uniform.read_text())
    uniform_doc["samples"][0]["mutation_provenance"]["seed"] = 99
    uniform.write_text(json.dumps(uniform_doc, indent=2))
    document = json.loads(manifest.read_text())
    document["uniform_sha256"] = _sha(uniform)
    manifest.write_text(json.dumps(document))
    with pytest.raises(RuntimeError, match="seed disagrees"):
        validate_generation_manifest(
            str(manifest), uniform_path=str(uniform),
            weighted_path=str(weighted), profile_path=str(profile),
            target_size=2)


def test_generation_manifest_rejects_tamper_source_drift_and_noop(tmp_path):
    sources = ["a" * 64, "b" * 64]
    uniform = tmp_path / "uniform.json"
    weighted = tmp_path / "weighted.json"
    profile = tmp_path / "profile.json"
    manifest = tmp_path / "manifest.json"
    profile.write_text(json.dumps(_profile_document()))
    _write_dataset(
        uniform, "uniform", sources, suffix="u", category="wrong_output")
    _write_dataset(
        weighted, "weighted", sources, suffix="w", category="sanitizer")
    _write_manifest(manifest, uniform, weighted, profile, sources)

    weighted.write_text(weighted.read_text() + " ")
    with pytest.raises(RuntimeError, match="weighted.*SHA"):
        validate_generation_manifest(
            str(manifest), uniform_path=str(uniform),
            weighted_path=str(weighted), profile_path=str(profile),
            target_size=2)

    _write_dataset(
        weighted, "weighted", list(reversed(sources)), suffix="w",
        category="sanitizer")
    _write_manifest(manifest, uniform, weighted, profile, sources)
    with pytest.raises(RuntimeError, match="ordered source"):
        validate_generation_manifest(
            str(manifest), uniform_path=str(uniform),
            weighted_path=str(weighted), profile_path=str(profile),
            target_size=2)

    _write_dataset(
        weighted, "weighted", sources, suffix="u", category="sanitizer")
    _write_manifest(manifest, uniform, weighted, profile, sources, different=0)
    with pytest.raises(RuntimeError, match="no intervention"):
        validate_generation_manifest(
            str(manifest), uniform_path=str(uniform),
            weighted_path=str(weighted), profile_path=str(profile),
            target_size=2)


def test_generation_manifest_requires_realized_category_distribution_shift(tmp_path):
    sources = ["a" * 64, "b" * 64]
    uniform = tmp_path / "uniform.json"
    weighted = tmp_path / "weighted.json"
    profile = tmp_path / "profile.json"
    manifest = tmp_path / "manifest.json"
    profile.write_text(json.dumps(_profile_document()))
    _write_dataset(
        uniform, "uniform", sources, suffix="u", category="wrong_output")
    _write_dataset(
        weighted, "weighted", sources, suffix="w", category="wrong_output")
    _write_manifest(manifest, uniform, weighted, profile, sources)
    doc = json.loads(manifest.read_text())
    doc["different_categories"] = 0
    doc["category_intervention_rate"] = 0.0
    doc["category_distribution_tv"] = 0.0
    doc["arm_category_histograms"]["weighted"] = {"wrong_output": 2}
    manifest.write_text(json.dumps(doc))

    with pytest.raises(RuntimeError, match="realized treatment"):
        validate_generation_manifest(
            str(manifest), uniform_path=str(uniform),
            weighted_path=str(weighted), profile_path=str(profile),
            target_size=2)


def test_holdout_sources_must_be_disjoint():
    import checkpoint_mutation_ab

    checkpoint_mutation_ab._require_disjoint_oracle_sources(
        ["a", "b"], ["c", "d"])
    with pytest.raises(RuntimeError, match="overlaps training"):
        checkpoint_mutation_ab._require_disjoint_oracle_sources(
            ["a", "b"], ["b", "c"])


def test_debugging_holdout_uses_original_identity_and_converter_prompt():
    import checkpoint_mutation_ab

    row = {
        "quadruplet": {
            "instruction": "repair f",
            "code": "buggy",
            "original_code": "fixed",
            "testbench": "bench",
            "is_buggy": True,
        },
        "verification": {
            "success": True, "original_passes": True,
            "buggy_fails": True, "execution_attempted": True,
        },
        "difficulty": {"scalar": 0.75},
    }
    prepared, sources, digest = checkpoint_mutation_ab._prepare_debugging_holdout(
        [row], "holdout.json")

    assert prepared[0]["quadruplet"]["instruction"] == (
        "repair f\n\n```c\nbuggy\n```")
    assert sources == [_oracle_id_for_code("fixed", "bench")]
    assert len(digest) == 64

    class _Verifier:
        def verify_c_code(self, code, testbench):
            assert testbench == "bench"
            if code == "fixed":
                return {"success": True, "execution_attempted": True}
            return {
                "success": False, "failure_kind": "testbench_rejection",
                "execution_attempted": True,
            }

    proof_digest = checkpoint_mutation_ab._verify_debugging_holdout(
        prepared, _Verifier())
    assert len(proof_digest) == 64

    non_debugging = json.loads(json.dumps(row))
    non_debugging["quadruplet"]["is_buggy"] = False
    with pytest.raises(RuntimeError, match="not a verified debugging pair"):
        checkpoint_mutation_ab._prepare_debugging_holdout(
            [non_debugging], "holdout.json")


def test_statistical_claim_requires_replicated_paired_lift():
    import checkpoint_mutation_ab

    seeds = [1, 2, 3, 4, 5, 6]
    reports = [{
        "config": {"seed": seed, "hard_gain_threshold": 0.01},
        "hard_bucket_delta": 0.2,
        "do_no_harm_pass": True,
    } for seed in seeds]
    outcomes = {}
    for seed in seeds:
        outcomes[(seed, "uniform")] = [
            {
                "evaluation_id_sha256": f"easy-{index}",
                "bucket_id": 0, "success": True,
                "auditable": True, "truncated": False,
            } for index in range(30)
        ] + [
            {
                "evaluation_id_sha256": f"hard-{index}",
                "bucket_id": 3, "success": False,
                "auditable": True, "truncated": False,
            } for index in range(30)
        ]
        outcomes[(seed, "weighted")] = [
            {
                "evaluation_id_sha256": f"easy-{index}",
                "bucket_id": 0, "success": True,
                "auditable": True, "truncated": False,
            } for index in range(30)
        ] + [
            {
                "evaluation_id_sha256": f"hard-{index}",
                "bucket_id": 3, "success": True,
                "auditable": True, "truncated": False,
            } for index in range(30)
        ]

    inference = checkpoint_mutation_ab._paired_statistical_inference(
        reports, outcomes, seeds,
        min_paired_per_bucket=20,
        easy_regression_tol=0.01,
        hard_gain_threshold=0.01,
        bootstrap_samples=200,
        bootstrap_seed=7)

    assert inference["verdict"] == "treatment_helps"
    by_bucket = {row["bucket_id"]: row for row in inference["per_bucket"]}
    assert by_bucket[3]["crossed_bootstrap_ci95"][0] > 0.01
    assert by_bucket[3]["seed_sign_test"]["exact_two_sided_pvalue"] < 0.05
    assert by_bucket[0]["crossed_bootstrap_ci95"] == [0.0, 0.0]
    assert len(inference["complete_ordered_outcomes"]) == 360
    assert len(inference["complete_ordered_outcomes_sha256"]) == 64
    assert "mcnemar" not in inference

    with pytest.raises(ValueError, match="at least 6"):
        checkpoint_mutation_ab._validate_training_seeds([1, 2, 3])


def test_statistical_estimand_excludes_an_item_across_every_seed():
    import checkpoint_mutation_ab

    seeds = [1, 2, 3, 4, 5, 6]
    reports = [{
        "config": {"seed": seed},
        "hard_bucket_delta": 0.0,
        "do_no_harm_pass": True,
    } for seed in seeds]
    outcomes = {}
    for seed in seeds:
        baseline = []
        treatment = []
        for bucket_id in (0, 1):
            for index in range(3):
                evaluation_id = f"bucket-{bucket_id}-row-{index}"
                baseline.append({
                    "evaluation_id_sha256": evaluation_id,
                    "bucket_id": bucket_id,
                    "success": False,
                    "auditable": True,
                    "truncated": seed == 6 and bucket_id == 1 and index == 2,
                })
                treatment.append({
                    "evaluation_id_sha256": evaluation_id,
                    "bucket_id": bucket_id,
                    "success": False,
                    "auditable": True,
                    "truncated": False,
                })
        outcomes[(seed, "uniform")] = baseline
        outcomes[(seed, "weighted")] = treatment

    inference = checkpoint_mutation_ab._paired_statistical_inference(
        reports, outcomes, seeds,
        min_paired_per_bucket=2,
        easy_regression_tol=0.01,
        hard_gain_threshold=0.01,
        bootstrap_samples=50,
        bootstrap_seed=7)
    hard = {row["bucket_id"]: row for row in inference["per_bucket"]}[1]
    assert hard["estimand_paired_per_seed"] == 2
    assert hard["exclusions"]["truncated_in_one_or_more_arms_or_seeds"] == 1
    excluded = [
        row for row in inference["complete_ordered_outcomes"]
        if row["evaluation_id_sha256"] == "bucket-1-row-2"
    ]
    assert len(excluded) == 6
    assert any(row["baseline_truncated"] for row in excluded)

    with pytest.raises(RuntimeError, match="bucket 1 has only 2 common"):
        checkpoint_mutation_ab._paired_statistical_inference(
            reports, outcomes, seeds,
            min_paired_per_bucket=3,
            easy_regression_tol=0.01,
            hard_gain_threshold=0.01,
            bootstrap_samples=50,
            bootstrap_seed=7)


def test_derived_manifest_reuses_exact_tokenizer_and_binds_both_arms(tmp_path):
    import checkpoint_mutation_ab
    from tokenizer import ReasoningTokenizer
    from train_tokenizer import (
        train_canonical_bundle,
        validate_canonical_tokenizer_manifest,
    )

    base = tmp_path / "base.jsonl"
    uniform = tmp_path / "uniform.jsonl"
    weighted = tmp_path / "weighted.jsonl"
    base.write_text('{"instruction":"base","response":"<think>x</think> y"}\n')
    uniform.write_text('{"instruction":"u","response":"<think>x</think> y"}\n')
    weighted.write_text('{"instruction":"w","response":"<think>x</think> z"}\n')
    tokenizer_path = tmp_path / "tokenizer.json"
    train_canonical_bundle([str(base)], str(tokenizer_path), vocab_size=300)
    tokenizer_raw = tokenizer_path.read_bytes()
    tokenizer_sha = hashlib.sha256(tokenizer_raw).hexdigest()
    arms = {
        "uniform": (str(uniform), uniform.read_bytes(), _sha(uniform)),
        "weighted": (str(weighted), weighted.read_bytes(), _sha(weighted)),
    }

    derived = checkpoint_mutation_ab._derive_tokenizer_manifest(
        tokenizer_raw, tokenizer_sha,
        (tmp_path / "tokenizer.json.manifest.json").read_bytes(), arms)
    tokenizer = ReasoningTokenizer.from_bytes(tokenizer_raw)

    for arm in ("uniform", "weighted"):
        validate_canonical_tokenizer_manifest(
            derived, tokenizer=tokenizer, tokenizer_sha256=tokenizer_sha,
            required_source_sha256=arms[arm][2])


def test_reserved_state_first_partial_is_cleaned_for_retry(tmp_path):
    import checkpoint_mutation_ab

    checkpoint = tmp_path / "arm.pt"
    state = tmp_path / "arm.train_state.pt"
    state.write_bytes(b"partial state")

    assert checkpoint_mutation_ab._recover_completed_arm(
        str(checkpoint), tokenizer_path="unused-tokenizer",
        architecture={}, expected_run_config={"epochs": 1},
        recover_reserved_partial=True,
    ) is None
    assert not state.exists()

    checkpoint.write_bytes(b"unowned checkpoint")
    with pytest.raises(RuntimeError, match="partial checkpoint pair"):
        checkpoint_mutation_ab._recover_completed_arm(
            str(checkpoint), tokenizer_path="unused-tokenizer",
            architecture={}, expected_run_config={"epochs": 1},
            recover_reserved_partial=True,
        )


def test_run_mutation_publication_is_consumable_end_to_end(tmp_path):
    import importlib.util
    import checkpoint_mutation_ab
    from src_root_loader import activate_src_root

    prior_path = list(sys.path)
    prior_main = sys.modules.get("main")
    prior_src = {name: value for name, value in sys.modules.items()
                 if name == "src" or name.startswith("src.")}
    activate_src_root("strict_c_pipeline")
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))), "strict_c_pipeline", "run_mutation.py")
    spec = importlib.util.spec_from_file_location("o1_run_mutation_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    sys.path[:] = prior_path
    for name in [name for name in sys.modules
                 if name == "src" or name.startswith("src.")]:
        sys.modules.pop(name, None)
    sys.modules.update(prior_src)
    if prior_main is None:
        sys.modules.pop("main", None)
    else:
        sys.modules["main"] = prior_main

    sources = ["a" * 64, "b" * 64]
    profile = tmp_path / "profile.json"
    profile_doc = _profile_document()
    profile.write_text(json.dumps(profile_doc))
    result = {"uniform": [], "weighted": [], "summary": {
        "source_sha256": sources,
        "source_oracle_sha256": [_oracle_id(source) for source in sources],
        "accepted_pairs": 2,
        "different_mutations": 2,
        "different_categories": 2,
        "category_intervention_rate": 1.0,
        "category_distribution_tv": 1.0,
        "arm_category_histograms": {
            "uniform": {"wrong_output": 2},
            "weighted": {"sanitizer": 2},
        },
        "profile_target_distribution": {
            "sanitizer": 9 / 16, "wrong_output": 7 / 16,
        },
        "arm_profile_distance_tv": {
            "uniform": 9 / 16, "weighted": 7 / 16,
        },
        "profile_distance_improvement": 2 / 16,
        "drops": {},
    }}
    for arm, suffix, category in (
        ("uniform", "u", "wrong_output"),
        ("weighted", "w", "sanitizer"),
    ):
        for source in sources:
            result[arm].append({
                "quadruplet": {
                    "code": f"code-{source}-{suffix}",
                    "original_code": f"original-{source}",
                    "testbench": f"bench-{source}",
                },
                "verification": {
                    "success": True, "original_passes": True,
                    "buggy_fails": True, "execution_attempted": True,
                },
                    "mutation_provenance": {
                        "arm": arm, "source_sha256": source,
                        "source_index": sources.index(source),
                        "source_oracle_sha256": _oracle_id(source),
                        "seed": 13,
                    "mutation_operator": f"op-{suffix}",
                    "mutation_category": category,
                },
            })
    uniform = tmp_path / "uniform.json"
    weighted = tmp_path / "weighted.json"
    manifest = tmp_path / "manifest.json"
    module.publish_paired_mutation_artifacts(
        result,
        uniform_output=str(uniform), weighted_output=str(weighted),
        manifest_output=str(manifest),
            provenance={
                "input_path": str((tmp_path / "input.json").resolve()),
                "input_sha256": profile_doc["provenance"]["dataset_sha256"],
                "profile_path": str(profile.resolve()),
                "profile_sha256": _sha(profile),
                "profile_provenance": profile_doc["provenance"],
                "source_revision": "1" * 40,
                "runtime": {
                    "python": "3.12",
                    "platform": "Linux-test",
                    "machine": "x86_64",
                },
                "seed": 13, "target_size": 2,
            },
    )

    validated = checkpoint_mutation_ab.validate_generation_manifest(
        str(manifest), uniform_path=str(uniform),
        weighted_path=str(weighted), profile_path=str(profile), target_size=2)
    assert validated["category_distribution_tv"] == 1.0


def test_cli_eval_forwards_non_default_architecture_flags():
    import checkpoint_mutation_ab

    source = inspect.getsource(checkpoint_mutation_ab._cli_train_eval)

    assert 'n_layers=architecture["n_layers"]' in source
    assert 'seq_len=architecture["seq_len"]' in source
    assert "init_checkpoint_path=private_init_checkpoint" in source
    assert "deterministic_algorithms=True" in source


@pytest.mark.parametrize("raw", [
    b'{"prompt":"first","prompt":"second"}\n',
    b'{"difficulty":1e999}\n',
])
def test_jsonl_row_count_rejects_ambiguous_authority_rows(raw):
    import checkpoint_mutation_ab

    with pytest.raises(RuntimeError, match="malformed JSONL"):
        checkpoint_mutation_ab._jsonl_row_count(raw, "arm.jsonl")


def test_cli_uses_detached_inputs_shared_exact_tokenizer_and_deterministic_training(
        monkeypatch, tmp_path):
    import checkpoint_mutation_ab
    import train_scaled

    profile = tmp_path / "profile.json"
    profile_doc = _profile_document()
    init_checkpoint = tmp_path / "init.pt"
    init_checkpoint.write_bytes(b"init-checkpoint")
    init_state = tmp_path / "init.train_state.pt"
    init_state.write_bytes(b"init-state")
    tokenizer = tmp_path / "source-tokenizer.json"
    tokenizer.write_bytes(b"tokenizer")
    base_manifest = tmp_path / "source-tokenizer.json.manifest.json"
    base_manifest.write_bytes(b"base-manifest")
    profile_doc["provenance"].update({
        "checkpoint_sha256": hashlib.sha256(init_checkpoint.read_bytes()).hexdigest(),
        "checkpoint_training_state_sha256": hashlib.sha256(
            init_state.read_bytes()).hexdigest(),
        "tokenizer_sha256": hashlib.sha256(tokenizer.read_bytes()).hexdigest(),
        "tokenizer_manifest_sha256": hashlib.sha256(
            base_manifest.read_bytes()).hexdigest(),
    })
    profile.write_text(json.dumps(profile_doc))
    holdout = tmp_path / "holdout.json"
    holdout.write_text(json.dumps({
        "schema_version": 2,
        "samples": [{
            "quadruplet": {
                "instruction": "repair holdout",
                "code": "buggy-holdout-code",
                "original_code": "fixed-holdout-code",
                "testbench": "holdout-bench",
                "is_buggy": True,
            },
            "verification": {
                "success": True, "original_passes": True,
                "buggy_fails": True, "execution_attempted": True,
            },
            "difficulty": {"scalar": 0.5},
        }],
    }))
    train_calls = []
    convert_calls = []
    source_oracles = [hashlib.sha256(f"source-{i}".encode()).hexdigest()
                      for i in range(10)]
    arm_payload = json.dumps({"schema_version": 2, "samples": []}).encode()

    def fake_run_checkpoint_mutation_ab(build_fn, train_fn, eval_fn, **kwargs):
        del eval_fn
        seed = kwargs["seed"]
        for arm in ("uniform", "weighted"):
            dataset = build_fn(arm, target_size=10, seed=seed)
            assert os.path.exists(dataset["path"])
            train_fn(dataset, seed=seed)
        return {
            "config": {"seed": seed, "hard_gain_threshold": 0.01},
            "hard_bucket_delta": 0.0,
            "do_no_harm_pass": True,
        }

    def fake_converter(src, dst, require_verification=True):
        convert_calls.append((src, dst, require_verification,
                              open(src, "rb").read()))
        with open(dst, "x", encoding="utf-8") as handle:
            handle.write('{"text":"row"}\n')

    def fake_train_run(*args, **kwargs):
        train_calls.append((args, kwargs, open(args[0], "rb").read(),
                            open(args[1], "rb").read(),
                            open(args[2], "rb").read()))
        open(args[3], "xb").write(b"checkpoint")
        open(checkpoint_mutation_ab.training_state_path(args[3]), "xb").write(
            b"training-state")

    monkeypatch.setattr(checkpoint_mutation_ab, "run_checkpoint_mutation_ab",
                        fake_run_checkpoint_mutation_ab)
    monkeypatch.setattr(train_scaled, "run", fake_train_run)
    monkeypatch.setattr(
        train_scaled, "_load_c_converter", lambda: fake_converter)
    monkeypatch.setattr(checkpoint_mutation_ab, "_count_dataset_file",
                        lambda _path: 10)
    monkeypatch.setattr(
        checkpoint_mutation_ab, "validate_generation_manifest",
        lambda *_args, **_kwargs: {
            "source_sha256": [f"source-{i}" for i in range(10)],
            "source_oracle_sha256": source_oracles,
            "_uniform_bytes": arm_payload,
            "_weighted_bytes": arm_payload,
            "_profile_document": profile_doc,
            "_manifest_sha256": "2" * 64,
            "profile_sha256": "3" * 64,
            "uniform_sha256": "4" * 64,
            "weighted_sha256": "5" * 64,
            "different_categories": 10,
            "category_intervention_rate": 1.0,
            "category_distribution_tv": 1.0,
            "arm_category_histograms": {
                "uniform": {"wrong_output": 10},
                "weighted": {"sanitizer": 10},
            },
            "profile_target_distribution": {
                "sanitizer": 9 / 16, "wrong_output": 7 / 16,
            },
            "arm_profile_distance_tv": {
                "uniform": 9 / 16, "weighted": 7 / 16,
            },
            "profile_distance_improvement": 2 / 16,
            "source_revision": "1" * 40,
            "runtime": {
                "python": "3.12",
                "platform": "Linux-test",
                "machine": "x86_64",
            },
            "seed": 11,
        },
    )
    monkeypatch.setattr(
        checkpoint_mutation_ab, "_derive_tokenizer_manifest",
        lambda *_args, **_kwargs: b"derived-manifest")
    monkeypatch.setattr(
        checkpoint_mutation_ab, "_paired_statistical_inference",
        lambda reports, outcomes, seeds, **kwargs: {
            "verdict": "inconclusive", "training_seeds": list(seeds),
        })
    monkeypatch.setattr(
        checkpoint_mutation_ab, "require_clean_source_revision",
        lambda **_kwargs: "f" * 40)
    monkeypatch.setattr(
        checkpoint_mutation_ab, "recheck_source_revision",
        lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        checkpoint_mutation_ab, "_evaluation_runtime_identity",
        lambda: {
            "python": "test", "torch": "test", "selected_device": "cpu",
            "deterministic_algorithms": True,
        })
    monkeypatch.setattr(
        checkpoint_mutation_ab, "_verify_debugging_holdout",
        lambda *_args, **_kwargs: "8" * 64)

    out_prefix = tmp_path / "ab"
    args = checkpoint_mutation_ab.argparse.Namespace(
        profile=str(profile),
        generation_manifest=str(tmp_path / "manifest.json"),
        uniform_dataset=str(tmp_path / "uniform.json"),
        weighted_dataset=str(tmp_path / "weighted.json"),
        target_size=10,
        holdout=str(holdout),
        init_checkpoint=str(init_checkpoint),
        tokenizer=str(tokenizer),
        out_prefix=str(out_prefix),
        epochs=1,
        batch_size=2,
        lr=1e-3,
        max_new_tokens=32,
        num_buckets=4,
        n_per_bucket=None,
        stratify_seed=0,
        seeds=[11, 12, 13, 14, 15, 16],
        bootstrap_samples=100,
        bootstrap_seed=7,
        min_targetable_total=1,
        min_per_targeted_category=1,
        min_eval_auditable_per_bucket=1,
        min_eval_nontruncated_per_bucket=1,
        min_category_interventions=1,
        min_category_intervention_rate=0.1,
        min_category_distribution_tv=0.1,
        min_profile_distance_improvement=0.05,
        easy_regression_tol=0.01,
        hard_gain_threshold=None,
        report=str(tmp_path / "report.json"),
    )

    report = checkpoint_mutation_ab._cli_train_eval(args)

    scoped_tokenizer = f"{out_prefix}_tokenizer.json"
    intent = json.loads((tmp_path / "ab.intent.json").read_text())
    assert open(scoped_tokenizer, "rb").read() == b"tokenizer"
    assert report["verdict"] == "inconclusive"
    assert intent["config"] == report["config"]
    assert intent["output_paths"]["report"] == str(tmp_path / "report.json")
    assert intent["generation_source_revision"] == "1" * 40
    assert intent["training_runtime_sha256"] == hashlib.sha256(json.dumps(
        intent["training_runtime"], sort_keys=True, separators=(",", ":")
    ).encode()).hexdigest()
    assert report["evidence"]["deterministic_algorithms"] is True
    report_raw = (tmp_path / "report.json").read_bytes()
    assert json.loads(report_raw) == report
    completion = json.loads((tmp_path / "ab.run_manifest.json").read_text())
    assert completion["report"] == {
        "path": str(tmp_path / "report.json"),
        "sha256": hashlib.sha256(report_raw).hexdigest(),
    }
    assert [call[1]["deterministic_algorithms"] for call in train_calls] == [
        True, True, True, True, True, True,
        True, True, True, True, True, True,
    ]
    assert all(call[1]["require_verification"] is True for call in train_calls)
    assert all(call[0][0] not in (args.uniform_dataset, args.weighted_dataset)
               for call in train_calls)
    assert all(call[0][1] not in (
        f"{out_prefix}_uniform.jsonl", f"{out_prefix}_weighted.jsonl")
               for call in train_calls)
    assert all(call[0][2] != scoped_tokenizer for call in train_calls)
    assert all(call[1]["init_checkpoint_path"] != str(init_checkpoint)
               for call in train_calls)
    assert all(call[1]["experiment_provenance"]["arm"] in {
        "uniform", "weighted"} for call in train_calls)
    assert all(call[1]["experiment_provenance"]["source_revision"] == "f" * 40
               for call in train_calls)
    assert len(convert_calls) == 2
    assert all(call[0] not in (args.uniform_dataset, args.weighted_dataset)
               and call[2] is True and call[3] == arm_payload
               for call in convert_calls)
