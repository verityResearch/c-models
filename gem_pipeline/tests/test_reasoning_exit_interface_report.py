"""Hostile tests for the nine-lane reasoning-exit raw report consumer."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
import subprocess

import pytest
import torch

import reasoning_exit_interface_ab as contract
import reasoning_exit_interface_report as report
import test_reasoning_exit_interface_ab as definition_fixture
from checkpoint_metadata import (
    architecture_run_config,
    save_metadata_sidecar,
    sha256_file,
    training_state_path,
)


def _absolute_definition(root: Path):
    definition = definition_fixture._definition()

    def absolutize(binding):
        binding["path"] = str(root / Path(binding["path"]).name)

    for field in (
        "checkpoint", "sidecar", "tokenizer", "training_jsonl",
        "tokenizer_manifest",
    ):
        absolutize(definition["base"][field])
    for dataset in ("canonical", "diverse_interface"):
        absolutize(definition["datasets"][dataset]["jsonl"])
    for field in ("semantic_source", "pair_manifest", "paired_data_certificate"):
        absolutize(definition["datasets"][field])
    absolutize(definition["datasets"]["legacy_exclusion"])
    absolutize(definition["evaluation"]["external_v1"]["certificate"])
    absolutize(definition["evaluation"]["fresh_external"]["certificate"])
    absolutize(definition["evaluation"]["protected_holdout"]["manifest"])
    return definition


def _binding(path: Path, digest: str):
    return {"path": str(path), "byte_length": 1, "sha256": digest}


def _manifest(root: Path, definition):
    runs = []
    for index, (run_id, seed, arm, position) in enumerate(
            report._expected_run_specs(definition)):
        if run_id == "unchanged_base":
            checkpoint = copy.deepcopy(definition["base"]["checkpoint"])
            sidecar = copy.deepcopy(definition["base"]["sidecar"])
        else:
            checkpoint = _binding(root / f"{run_id}.pt", f"{index + 1:064x}")
            sidecar = _binding(
                root / f"{run_id}.train_state.pt", f"{index + 20:064x}")
        evaluations = {
            benchmark: _binding(
                root / f"{run_id}.{benchmark}.json",
                hashlib.sha256(f"{run_id}:{benchmark}".encode()).hexdigest(),
            )
            for benchmark in report.BENCHMARKS
        }
        runs.append({
            "run_id": run_id,
            "seed": seed,
            "arm": arm,
            "order_position": position,
            "checkpoint": checkpoint,
            "sidecar": sidecar,
            "evaluations": evaluations,
        })
    return {
        "schema_version": report.SCHEMA_VERSION,
        "kind": report.MANIFEST_KIND,
        "status": report.REPORT_STATUS,
        "authority": {
            "diagnostic_only": True,
            "automatic_promotion": False,
            "capability_authority": False,
            "promotion_authority": False,
            "causal_process_credit": False,
        },
        "source": {"revision": "c" * 40, "clean": True},
        "definition": _binding(root / "definition.json", "d" * 64),
        "definition_sha256": contract.definition_sha256(definition),
        "training_reports": {
            "7": _binding(root / "seed-7-training.json", "7" * 64),
            "11": _binding(root / "seed-11-training.json", "b" * 64),
        },
        "runs": runs,
    }


def test_manifest_requires_exact_counterbalanced_nine_lane_topology(tmp_path):
    definition = _absolute_definition(tmp_path)
    manifest = _manifest(tmp_path, definition)

    validated = report.validate_manifest_document(
        manifest, definition, definition_file_sha256="d" * 64)

    assert [run["run_id"] for run in validated["runs"]] == [
        "unchanged_base",
        "seed7-control", "seed7-exit", "seed7-interface", "seed7-joint",
        "seed11-joint", "seed11-interface", "seed11-exit", "seed11-control",
    ]


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda m: m["runs"].pop(), "exactly nine"),
        (lambda m: m["runs"][1].update({"arm": "joint"}), "fixed lane topology"),
        (lambda m: m["authority"].update({"promotion_authority": True}),
         "non-authoritative"),
        (lambda m: m["training_reports"]["7"].update({
            "path": m["runs"][0]["evaluations"]["external_v1"]["path"]}),
         "distinct"),
        (lambda m: m["runs"][1]["checkpoint"].update({
            "sha256": m["runs"][2]["checkpoint"]["sha256"]}),
         "reuse one checkpoint"),
    ],
)
def test_manifest_rejects_missing_spliced_or_authoritative_evidence(
    tmp_path, mutate, match,
):
    definition = _absolute_definition(tmp_path)
    manifest = _manifest(tmp_path, definition)
    mutate(manifest)

    with pytest.raises(ValueError, match=match):
        report.validate_manifest_document(
            manifest, definition, definition_file_sha256="d" * 64)


def test_definition_source_may_precede_later_report_source(tmp_path):
    repository = tmp_path / "repo"
    repository.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repository, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.invalid"],
        cwd=repository,
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test"], cwd=repository, check=True)
    marker = repository / "marker.txt"
    marker.write_text("definition\n", encoding="utf-8")
    subprocess.run(["git", "add", "marker.txt"], cwd=repository, check=True)
    subprocess.run(["git", "commit", "-qm", "definition"], cwd=repository, check=True)
    definition_revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repository, text=True).strip()
    marker.write_text("report\n", encoding="utf-8")
    subprocess.run(["git", "commit", "-qam", "report"], cwd=repository, check=True)
    report_revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repository, text=True).strip()

    report._assert_source_revision_available(repository, report_revision)
    report._assert_definition_precedes_report_source(
        repository,
        definition_revision=definition_revision,
        report_revision=report_revision,
    )

    with pytest.raises(ValueError, match="does not descend"):
        report._assert_definition_precedes_report_source(
            repository,
            definition_revision=report_revision,
            report_revision=definition_revision,
        )


def _datasets():
    return {
        "canonical": [{"pair_id": f"pair-{index}"} for index in range(8)],
        "diverse_interface": [{"pair_id": f"pair-{index}"} for index in range(8)],
    }


def _training_report(seed, definition, manifest):
    runs = {run["run_id"]: run for run in manifest["runs"]}
    arms = []
    for arm_index, arm in enumerate(definition["experiment"]["arm_orders"][str(seed)]):
        arm_spec = definition["experiment"]["arms"][arm]
        rows = _datasets()[arm_spec["dataset"]]
        ordered = sorted(
            rows,
            key=lambda row: (
                hashlib.sha256(f"{seed}:0:{row['pair_id']}".encode()).digest(),
                row["pair_id"],
            ),
        )
        steps = []
        for batch, offset in enumerate(range(0, len(ordered), 2)):
            steps.append({
                "active_width": 128,
                "batch": batch,
                "epoch": 0,
                "gradient_norm": 1.0,
                "loss": 2.0,
                "pair_ids": [row["pair_id"] for row in ordered[offset:offset + 2]],
            })
        run = runs[f"seed{seed}-{arm}"]
        arms.append({
            "arm": arm,
            "completed_updates": 4,
            "dataset": arm_spec["dataset"],
            "dry_run": False,
            "final_state_sha256": f"{seed * 10 + arm_index:064x}",
            "initial_state_sha256": "e" * 64,
            "loss_profile": arm_spec["loss_profile"],
            "order_sha256_by_epoch": [
                report.pair_order_sha256(rows, seed=seed, epoch=0)],
            "seed": seed,
            "steps": steps,
            "checkpoint": run["checkpoint"]["path"],
            "checkpoint_sha256": run["checkpoint"]["sha256"],
            "sidecar": run["sidecar"]["path"],
            "sidecar_sha256": run["sidecar"]["sha256"],
        })
    return {
        "arm_order": definition["experiment"]["arm_orders"][str(seed)],
        "arms": arms,
        "base_state_sha256": "e" * 64,
        "definition_sha256": contract.definition_sha256(definition),
        "dry_run": False,
        "seed": seed,
        "authority": "diagnostic_only",
        "definition_file_sha256": "d" * 64,
        "device": "cuda:0",
        "mode": "train",
        "source_revision": definition["source"]["revision"],
        "verified_precommit": True,
    }


def test_training_report_replays_every_step_and_artifact(tmp_path):
    definition = _absolute_definition(tmp_path)
    manifest = _manifest(tmp_path, definition)
    runs = {run["run_id"]: run for run in manifest["runs"]}
    evidence = _training_report(7, definition, manifest)

    validated = report.validate_training_report(
        evidence,
        seed=7,
        definition=definition,
        definition_file_sha256="d" * 64,
        runs_by_id=runs,
        datasets=_datasets(),
    )

    assert [arm["completed_updates"] for arm in validated["arms"]] == [4] * 4


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda r: r["arms"][0]["steps"].pop(), "step evidence is incomplete"),
        (lambda r: r["arms"][0]["steps"][0].update({"epoch": 2}),
         "invalid step coordinates"),
        (lambda r: r["arms"][0]["order_sha256_by_epoch"].__setitem__(0, "f" * 64),
         "pair order digests drifted"),
        (lambda r: r["arms"][0].update({"initial_state_sha256": "1" * 64}),
         "initialize from one base"),
        (lambda r: r["arms"][0]["steps"][0].update({"active_width": 0}),
         "invalid step coordinates"),
        (lambda r: r["arms"][1].update({
            "final_state_sha256": r["arms"][0]["final_state_sha256"]}),
         "distinct final states"),
    ],
)
def test_training_report_rejects_incomplete_or_reordered_evidence(
    tmp_path, mutate, match,
):
    definition = _absolute_definition(tmp_path)
    manifest = _manifest(tmp_path, definition)
    evidence = _training_report(7, definition, manifest)
    mutate(evidence)

    with pytest.raises(ValueError, match=match):
        report.validate_training_report(
            evidence,
            seed=7,
            definition=definition,
            definition_file_sha256="d" * 64,
            runs_by_id={run["run_id"]: run for run in manifest["runs"]},
            datasets=_datasets(),
        )


def _trained_run_config(definition, *, arm="control", seed=7):
    arm_spec = definition["experiment"]["arms"][arm]
    dataset = definition["datasets"][arm_spec["dataset"]]
    training = definition["experiment"]["training"]
    return architecture_run_config(
        definition["base"]["architecture"],
        source_run_config={
            "mode": "reasoning_exit_interface_ab",
            "experiment_definition_sha256": contract.definition_sha256(definition),
            "experiment_source_revision": definition["source"]["revision"],
            "base_checkpoint_sha256": definition["base"]["checkpoint"]["sha256"],
            "arm": arm,
            "seed": seed,
            "dataset": dataset["jsonl"]["path"],
            "jsonl_sha256": dataset["jsonl"]["sha256"],
            "tokenizer": definition["base"]["tokenizer"]["path"],
            "tokenizer_manifest": definition["base"]["tokenizer_manifest"]["path"],
            "tokenizer_manifest_sha256": (
                definition["base"]["tokenizer_manifest"]["sha256"]),
            "reasoning_format": "think-v1",
            "optimizer": "adamw-v1",
            "adamw_weight_decay": 0.01,
            "adamw_betas": [0.9, 0.999],
            "adamw_eps": 1e-8,
            "gradient_clip_norm": 1.0,
            "epochs": training["epochs"],
            "batch_size": training["batch_size"],
            "updates": training["updates"],
            "learning_rate": training["learning_rate"],
            "loss_profile": arm_spec["loss_profile"],
            "boundary_multiplier": (
                definition["experiment"]["boundary_loss"]["multiplier"]
                if arm_spec["loss_profile"] == "boundary-v1" else None),
            "deterministic_algorithms": True,
        },
        stage="reasoning_exit_interface_ab",
        vocab_size=512,
        tokenizer_sha256=definition["base"]["tokenizer"]["sha256"],
    )


def test_checkpoint_sidecar_replays_exact_training_semantics(tmp_path):
    definition = _absolute_definition(tmp_path)
    checkpoint = tmp_path / "seed7-control.pt"
    torch.save({"weight": torch.tensor([1.0])}, checkpoint)
    checkpoint_sha = sha256_file(checkpoint)
    sidecar = Path(save_metadata_sidecar(
        checkpoint,
        _trained_run_config(definition),
        checkpoint_sha256=checkpoint_sha,
    ))
    run = {
        "run_id": "seed7-control",
        "seed": 7,
        "arm": "control",
        "checkpoint": _binding(checkpoint, checkpoint_sha),
        "sidecar": _binding(sidecar, sha256_file(sidecar)),
    }
    run["checkpoint"]["byte_length"] = checkpoint.stat().st_size
    run["sidecar"]["byte_length"] = sidecar.stat().st_size

    report._validate_checkpoint_sidecar(run, definition=definition)

    save_metadata_sidecar(
        checkpoint,
        _trained_run_config(definition, arm="joint"),
        checkpoint_sha256=checkpoint_sha,
    )
    run["sidecar"] = _binding(
        Path(training_state_path(checkpoint)),
        sha256_file(training_state_path(checkpoint)),
    )
    run["sidecar"]["byte_length"] = Path(
        training_state_path(checkpoint)).stat().st_size
    with pytest.raises(ValueError, match="sidecar drifted at arm"):
        report._validate_checkpoint_sidecar(run, definition=definition)


def _evaluation_report(definition, run, benchmark, count=16):
    descriptor_key, authority_key, taxonomy_key, outcome_key = (
        report._expected_report_fields(benchmark))
    details = []
    for index in range(count):
        details.append({
            "case_id": f"case-{index:03d}",
            "success": True,
            "auditable": True,
            "generated": True,
            "truncated": False,
            "model_response": "<think>reason</think>int f(void){return 0;}",
            "reasoning_envelope": {
                "present": True, "valid": True, "closed": True,
                "format": "think", "status": "valid",
                "raw_open_count": 1, "raw_close_count": 1,
            },
            "answer_extraction": {
                "status": "raw_answer", "c_fence_count": 0,
                "later_code_extraction": False,
            },
            "declared_interface": {
                "status": "valid", "expected_symbol": "f",
                "expected_prototype": "int f(void);",
                "defined_signatures": ["int f(void)"],
                "declared_symbol_adheres": True,
                "prototype_adheres": True,
            },
            "verification": {"success": True, "errors": []},
            outcome_key: "pass",
        })
    if benchmark == "external_v1":
        certificate = definition["evaluation"]["external_v1"]["certificate"]
        descriptor = {
            "operator_certificate_sha256": certificate["sha256"],
            "operator_certificate_byte_length": certificate["byte_length"],
            "case_count": count,
            "complete_packet": True,
            "promotion_authority": False,
        }
    elif benchmark == "fresh_external":
        certificate = definition["evaluation"]["fresh_external"]["certificate"]
        descriptor = {
            "certificate_sha256": certificate["sha256"],
            "certificate_byte_length": certificate["byte_length"],
            "case_count": count,
            "complete_packet": True,
            "capability_authority": False,
            "promotion_authority": False,
            "causal_process_credit": False,
        }
    else:
        certificate = definition["evaluation"]["protected_holdout"]["manifest"]
        descriptor = {
            "certificate_sha256": certificate["sha256"],
            "certificate_byte_length": certificate["byte_length"],
            "case_count": count,
            "complete_holdout": True,
            "capability_authority": False,
            "promotion_authority": False,
            "causal_process_credit": False,
        }
    authority = {
        "benchmark_promotion_authority": False,
        "capability_authority": False,
        "promotion_authority": False,
        "causal_process_credit": False,
        "source_revision": "c" * 40,
        "source_dirty": False,
        "source_state_stable": True,
        "model_inputs": {
            "checkpoint_sha256": run["checkpoint"]["sha256"],
            "sidecar_sha256": run["sidecar"]["sha256"],
            "tokenizer_sha256": definition["base"]["tokenizer"]["sha256"],
            "architecture": definition["base"]["architecture"],
        },
        "generation": {
            "greedy": True,
            "temperature": None,
            "top_k": None,
            "max_new_tokens": 1024,
            "seq_len": 3072,
            "reasoning_format": "think-v1",
            "extract_later_code": False,
            "enforce_declared_interface": True,
        },
        "verification": {
            "container_mode": True,
            "host_execution": False,
            "gcc_major": 13,
            "c_standard": "c11",
            "container_image_id": "sha256:" + "9" * 64,
        },
    }
    taxonomy = {
        "pass": count, "compile_interface": 0, "semantic": 0,
        "truncation": 0, "verifier_infrastructure": 0, "unauditable": 0,
    }
    interface = {
        "valid_envelope": count, "invalid_envelope": 0,
        "declared_symbol_adheres": count, "declared_symbol_mismatch": 0,
        "prototype_adheres": count, "prototype_mismatch": 0,
        "forbidden_later_code_extraction": 0,
    }
    return {
        "accuracy": 1.0,
        "auditable": count,
        "complete_case_identity_join": True,
        "complete_truncation_evidence": True,
        "details": details,
        descriptor_key: descriptor,
        authority_key: authority,
        taxonomy_key: taxonomy,
        "raw_accuracy": 1.0,
        "raw_success_count": count,
        "reasoning_envelope_summary": {
            "present": count, "malformed": 0, "status_counts": {"valid": count},
        },
        "skipped_no_testbench": 0,
        "success_count": count,
        "total": count,
        "truncated_count": 0,
        "truncated_failures": 0,
        "declared_interface_taxonomy": interface,
    }


@pytest.mark.parametrize(
    "benchmark,count",
    [(name, report.CASE_COUNTS[name]) for name in report.BENCHMARKS],
)
def test_evaluation_report_recomputes_raw_outcomes_and_interfaces(
    tmp_path, benchmark, count,
):
    definition = _absolute_definition(tmp_path)
    run = _manifest(tmp_path, definition)["runs"][0]
    expected_rows = [
        {
            "case_id": f"case-{index:03d}",
            "function": "f",
            "prototype": "int f(void);",
        }
        for index in range(count)
    ]
    evidence = _evaluation_report(definition, run, benchmark, count=count)

    _value, summary, image_id = report.validate_evaluation_report(
        evidence,
        benchmark=benchmark,
        run=run,
        definition=definition,
        expected_rows=expected_rows,
        source_revision="c" * 40,
    )

    assert summary.passes == summary.valid_envelopes == count
    assert summary.declared_symbols == summary.prototype_adherence == count
    assert image_id == "sha256:" + "9" * 64


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda r: r["details"][0].update({"case_id": "other"}), "case order"),
        (lambda r: r["details"][0]["answer_extraction"].update({
            "later_code_extraction": True}), "raw answer extraction"),
        (lambda r: r["external_outcome_run_authority"].update({
            "promotion_authority": True}), "forbidden authority"),
        (lambda r: r["details"].pop(), "detail coverage"),
        (lambda r: r.update({"supplemental_pass_at_k": {}}), "cannot substitute"),
        (lambda r: r["details"][0].update({
            "model_response": "int other(void){return 0;}"}),
         "raw reasoning envelope|raw declared interface"),
        (lambda r: r.update({"promotion_authority": False}),
         "diagnostic report schema"),
    ],
)
def test_evaluation_report_rejects_spliced_rescued_or_partial_evidence(
    tmp_path, mutate, match,
):
    definition = _absolute_definition(tmp_path)
    run = _manifest(tmp_path, definition)["runs"][0]
    evidence = _evaluation_report(definition, run, "fresh_external")
    mutate(evidence)

    with pytest.raises(ValueError, match=match):
        report.validate_evaluation_report(
            evidence,
            benchmark="fresh_external",
            run=run,
            definition=definition,
            expected_rows=[{
                "case_id": f"case-{index:03d}",
                "function": "f",
                "prototype": "int f(void);",
            } for index in range(16)],
            source_revision="c" * 40,
        )


def test_training_report_cohort_rejects_base_or_final_state_reuse(tmp_path):
    definition = _absolute_definition(tmp_path)
    manifest = _manifest(tmp_path, definition)
    cohort = {
        seed: _training_report(seed, definition, manifest)
        for seed in (7, 11)
    }
    report.validate_training_report_cohort(cohort)

    different_base = copy.deepcopy(cohort)
    different_base[11]["base_state_sha256"] = "1" * 64
    with pytest.raises(ValueError, match="one exact base"):
        report.validate_training_report_cohort(different_base)

    repeated_final = copy.deepcopy(cohort)
    repeated_final[11]["arms"][0]["final_state_sha256"] = (
        repeated_final[7]["arms"][0]["final_state_sha256"])
    with pytest.raises(ValueError, match="eight distinct"):
        report.validate_training_report_cohort(repeated_final)
