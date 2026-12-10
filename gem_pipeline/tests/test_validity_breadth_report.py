"""Hostile tests for the five-run validity/breadth report consumer."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

import validity_breadth_matrix as matrix
import validity_breadth_report as report
from reasoning_envelope import prompt_with_reasoning_seed
from tokenizer import ReasoningTokenizer

import test_validity_breadth_matrix as fixture


def _evidence(case_id: str, layer: str, status: str):
    value = {"case_id": case_id, "layer": layer, "status": status}
    return value, fixture._canonical_sha(value)


def _layers(case_id: str, failed_layer: str | None = None):
    layers = {}
    stopped = False
    for layer in report.LAYER_ORDER:
        if stopped:
            layers[layer] = {
                "status": "not_run", "evidence": None, "evidence_sha256": None,
            }
        elif layer == failed_layer:
            evidence, digest = _evidence(case_id, layer, "fail")
            layers[layer] = {
                "status": "fail", "evidence": evidence,
                "evidence_sha256": digest,
            }
            stopped = True
        else:
            evidence, digest = _evidence(case_id, layer, "pass")
            layers[layer] = {
                "status": "pass", "evidence": evidence,
                "evidence_sha256": digest,
            }
    return layers


def _completion_row(case_id: str, prompt: str, prompt_sha256: str, answer: str,
                    tokenizer: ReasoningTokenizer,
                    bundle: matrix.ValidityBreadthMatrixBundle):
    seeded = prompt_with_reasoning_seed(
        prompt, tokenizer, bundle.reasoning_format)
    prompt_tokens = len(tokenizer.encode(seeded))
    max_new_tokens = bundle.seq_len - prompt_tokens
    token_ids = [*tokenizer.encode(f"proof</think>\n{answer}"), tokenizer.eos_id]
    assert len(token_ids) < max_new_tokens
    decoded = tokenizer.decode(token_ids)
    return {
        "case_id": case_id,
        "prompt_sha256": prompt_sha256,
        "seeded_prompt_sha256": fixture._sha_text(seeded),
        "prompt_tokens": prompt_tokens,
        "max_new_tokens": max_new_tokens,
        "completion_token_ids": token_ids,
        "completion_token_ids_sha256": fixture._canonical_sha(token_ids),
        "decoded_completion": decoded,
        "decoded_completion_sha256": fixture._sha_text(decoded),
        "infrastructure": {
            "failed": False, "evidence": None, "evidence_sha256": None,
        },
        "layers": _layers(case_id),
        "outcome": "pass",
    }


def _runtime():
    return {
        "schema_version": report.RUNTIME_SCHEMA_VERSION,
        "kind": report.RUNTIME_KIND,
        "host_identity_sha256": "1" * 64,
        "python_version": "3.12-test",
        "torch_version": "2.test",
        "cuda_version": "12.test",
        "gpu_inventory": [
            {"index": 0, "name": "Tesla V100-SXM2-16GB", "uuid_sha256": "2" * 64},
            {"index": 1, "name": "Tesla V100-SXM2-16GB", "uuid_sha256": "3" * 64},
        ],
        "evaluation_device_index": 0,
        "verifier_image_digest": "sha256:" + "1" * 64,
        "gcc_major": 13,
        "deterministic_algorithms": True,
        "cublas_workspace_config": ":4096:8",
        "cudnn_benchmark": False,
    }


def _build_report(root: Path):
    matrix_path, _matrix_manifest, _values, _catalog = fixture._build(root)
    with matrix.load_validity_breadth_matrix(matrix_path, repo_root=root) as bundle:
        tokenizer = ReasoningTokenizer.from_bytes(bundle.tokenizer_bytes)
        generation_rows = [
            _completion_row(
                case.case_id, case.prompt, case.prompt_sha256,
                case.reference_code, tokenizer, bundle)
            for case in report._generation_cases(bundle)
        ]
        repair_rows = []
        for case in report._repair_cases(bundle):
            diagnosis_start, diagnosis_end = next(
                span for span in case.mutation_spans if span[0] < span[1])
            answer = json.dumps({
                "diagnosis": {
                    "defect_class": case.mode,
                    "start_byte": diagnosis_start,
                    "end_byte": diagnosis_end,
                },
                "repaired_code": case.reference_code,
            }, sort_keys=True, separators=(",", ":"))
            repair_rows.append(_completion_row(
                case.case_id, case.prompt, case.prompt_sha256,
                answer, tokenizer, bundle))

        runtime_sha = fixture._write_json(root / "report/runtime.json", _runtime())
        runtime_binding = fixture._binding(
            root, "report/runtime.json", runtime_sha)
        runs = []
        run_rows = {}
        for run_id, role, seed, position in report.RUN_SPECS:
            if run_id == "unchanged_base":
                checkpoint_path = "model/base.pt"
                checkpoint_sha = bundle.base_checkpoint_sha256
                sidecar_path = "model/base.train_state.pt"
                sidecar_sha = bundle.base_sidecar_sha256
            else:
                checkpoint_path = f"report/{run_id}.pt"
                checkpoint_sha = fixture._write_bytes(
                    root / checkpoint_path, f"checkpoint:{run_id}".encode())
                sidecar_path = f"report/{run_id}.train_state.pt"
                sidecar_sha = fixture._write_bytes(
                    root / sidecar_path, f"sidecar:{run_id}".encode())
            generation_path = f"report/{run_id}.generation.json"
            repair_path = f"report/{run_id}.repair.json"
            per_run_generation = copy.deepcopy(generation_rows)
            per_run_repairs = copy.deepcopy(repair_rows)
            generation_sha = fixture._write_json(
                root / generation_path, per_run_generation)
            repair_sha = fixture._write_json(root / repair_path, per_run_repairs)
            runs.append({
                "run_id": run_id,
                "role": role,
                "training_seed": seed,
                "order_position": position,
                "checkpoint": fixture._binding(
                    root, checkpoint_path, checkpoint_sha),
                "sidecar": fixture._binding(root, sidecar_path, sidecar_sha),
                "tokenizer_sha256": bundle.tokenizer_sha256,
                "runtime_sha256": runtime_sha,
                "generation_results": fixture._binding(
                    root, generation_path, generation_sha,
                    row_count=report.GENERATION_ROWS),
                "repair_results": fixture._binding(
                    root, repair_path, repair_sha,
                    row_count=matrix.REPAIR_ROWS),
            })
            run_rows[run_id] = {
                "generation": per_run_generation,
                "repair": per_run_repairs,
            }
        manifest = {
            "schema_version": report.SCHEMA_VERSION,
            "kind": report.MANIFEST_KIND,
            "matrix_sha256": bundle.manifest_sha256,
            "source_state_sha256": bundle.source_state_sha256,
            "generation_case_order_sha256": bundle.generation_case_order_sha256,
            "repair_case_order_sha256": bundle.repair_case_order_sha256,
            "runtime": runtime_binding,
            "runs": runs,
            "automatic_promotion": False,
        }
    report_path = root / "report/manifest.json"
    fixture._write_json(report_path, manifest)
    return matrix_path, report_path, manifest, run_rows


def _rewrite_manifest(path: Path, manifest) -> None:
    fixture._write_json(path, manifest)


def _run(manifest, run_id: str):
    return next(run for run in manifest["runs"] if run["run_id"] == run_id)


def _rewrite_results(root: Path, report_path: Path, manifest, run_rows,
                     run_id: str, kind: str) -> None:
    run = _run(manifest, run_id)
    field = "generation_results" if kind == "generation" else "repair_results"
    binding = run[field]
    digest = fixture._write_json(root / binding["path"], run_rows[run_id][kind])
    binding["sha256"] = digest
    binding["byte_length"] = (root / binding["path"]).stat().st_size
    _rewrite_manifest(report_path, manifest)


def _replace_answer(row, prompt: str, prompt_sha256: str, answer: str,
                    tokenizer: ReasoningTokenizer,
                    bundle: matrix.ValidityBreadthMatrixBundle) -> None:
    replacement = _completion_row(
        str(row["case_id"]), prompt, prompt_sha256, answer, tokenizer, bundle)
    replacement["layers"] = row["layers"]
    replacement["outcome"] = row["outcome"]
    row.clear()
    row.update(replacement)


def test_complete_report_recomputes_all_five_runs_and_never_auto_promotes(tmp_path):
    matrix_path, report_path, _manifest, _rows = _build_report(tmp_path)
    with matrix.load_validity_breadth_matrix(matrix_path, repo_root=tmp_path) as bundle:
        with report.load_validity_breadth_report(
                report_path, bundle, repo_root=tmp_path) as result:
            assert set(result.run_summaries) == {
                "unchanged_base", "seed7_control", "seed7_treatment",
                "seed11_treatment", "seed11_control",
            }
            assert all(
                summary.breadth_floor == 1.0
                for summary in result.run_summaries.values())
            assert all(
                summary.fresh_validated_repair_rate == 1.0
                for summary in result.run_summaries.values())
            assert result.promotion_guardrails_pass is True
            assert result.automatic_promotion is False


def test_report_requires_exact_five_run_counterbalance(tmp_path):
    matrix_path, report_path, manifest, _rows = _build_report(tmp_path)
    manifest["runs"].pop()
    _rewrite_manifest(report_path, manifest)
    with matrix.load_validity_breadth_matrix(matrix_path, repo_root=tmp_path) as bundle:
        with pytest.raises(ValueError, match="exactly five"):
            with report.load_validity_breadth_report(
                    report_path, bundle, repo_root=tmp_path):
                pass


def test_stale_checkpoint_binding_fails_closed(tmp_path):
    matrix_path, report_path, manifest, _rows = _build_report(tmp_path)
    _run(manifest, "seed7_treatment")["checkpoint"]["sha256"] = "f" * 64
    _rewrite_manifest(report_path, manifest)
    with matrix.load_validity_breadth_matrix(matrix_path, repo_root=tmp_path) as bundle:
        with pytest.raises(ValueError, match="digest does not match"):
            with report.load_validity_breadth_report(
                    report_path, bundle, repo_root=tmp_path):
                pass


def test_missing_generation_join_fails_closed(tmp_path):
    matrix_path, report_path, manifest, rows = _build_report(tmp_path)
    rows["seed7_control"]["generation"].pop()
    _rewrite_results(
        tmp_path, report_path, manifest, rows, "seed7_control", "generation")
    with matrix.load_validity_breadth_matrix(matrix_path, repo_root=tmp_path) as bundle:
        with pytest.raises(ValueError, match="exactly 223"):
            with report.load_validity_breadth_report(
                    report_path, bundle, repo_root=tmp_path):
                pass


def test_changed_case_order_fails_closed(tmp_path):
    matrix_path, report_path, manifest, rows = _build_report(tmp_path)
    generation = rows["seed7_control"]["generation"]
    generation[0], generation[1] = generation[1], generation[0]
    _rewrite_results(
        tmp_path, report_path, manifest, rows, "seed7_control", "generation")
    with matrix.load_validity_breadth_matrix(matrix_path, repo_root=tmp_path) as bundle:
        with pytest.raises(ValueError, match="case_id does not match"):
            with report.load_validity_breadth_report(
                    report_path, bundle, repo_root=tmp_path):
                pass


def test_declared_outcome_cannot_override_layer_evidence(tmp_path):
    matrix_path, report_path, manifest, rows = _build_report(tmp_path)
    rows["seed7_control"]["generation"][0]["outcome"] = "compile_error"
    _rewrite_results(
        tmp_path, report_path, manifest, rows, "seed7_control", "generation")
    with matrix.load_validity_breadth_matrix(matrix_path, repo_root=tmp_path) as bundle:
        with pytest.raises(ValueError, match="independently classified outcome pass"):
            with report.load_validity_breadth_report(
                    report_path, bundle, repo_root=tmp_path):
                pass


def test_budget_exhaustion_is_truncation_even_when_producer_calls_it_pass(tmp_path):
    matrix_path, report_path, manifest, rows = _build_report(tmp_path)
    with matrix.load_validity_breadth_matrix(matrix_path, repo_root=tmp_path) as bundle:
        tokenizer = ReasoningTokenizer.from_bytes(bundle.tokenizer_bytes)
        row = rows["seed7_control"]["generation"][0]
        token_id = tokenizer.encode("x")[0]
        token_ids = [token_id] * row["max_new_tokens"]
        decoded = tokenizer.decode(token_ids)
        row["completion_token_ids"] = token_ids
        row["completion_token_ids_sha256"] = fixture._canonical_sha(token_ids)
        row["decoded_completion"] = decoded
        row["decoded_completion_sha256"] = fixture._sha_text(decoded)
        row["layers"] = {
            layer: {"status": "not_run", "evidence": None,
                    "evidence_sha256": None}
            for layer in report.LAYER_ORDER
        }
        row["outcome"] = "pass"
        _rewrite_results(
            tmp_path, report_path, manifest, rows, "seed7_control", "generation")
        with pytest.raises(ValueError, match="classified outcome truncation"):
            with report.load_validity_breadth_report(
                    report_path, bundle, repo_root=tmp_path):
                pass


def test_single_good_order_cannot_hide_other_order_validity_regression(tmp_path):
    matrix_path, report_path, manifest, rows = _build_report(tmp_path)
    row = rows["seed11_treatment"]["generation"][0]
    row["layers"] = _layers(str(row["case_id"]), failed_layer="compile")
    row["outcome"] = "compile_error"
    _rewrite_results(
        tmp_path, report_path, manifest, rows, "seed11_treatment", "generation")
    with matrix.load_validity_breadth_matrix(matrix_path, repo_root=tmp_path) as bundle:
        with report.load_validity_breadth_report(
                report_path, bundle, repo_root=tmp_path) as result:
            assert all(result.replicate_guardrails[7].values())
            assert not all(result.replicate_guardrails[11].values())
            assert result.promotion_guardrails_pass is False


def test_strategy_collapse_is_recomputed_and_blocks_guardrails(tmp_path):
    matrix_path, report_path, manifest, rows = _build_report(tmp_path)
    with matrix.load_validity_breadth_matrix(matrix_path, repo_root=tmp_path) as bundle:
        tokenizer = ReasoningTokenizer.from_bytes(bundle.tokenizer_bytes)
        cases = report._generation_cases(bundle)
        for row, case in zip(rows["seed7_treatment"]["generation"], cases):
            _replace_answer(
                row, case.prompt, case.prompt_sha256,
                "int training_identity(int x) { return x; }", tokenizer, bundle)
        _rewrite_results(
            tmp_path, report_path, manifest, rows, "seed7_treatment", "generation")
        with report.load_validity_breadth_report(
                report_path, bundle, repo_root=tmp_path) as result:
            treatment = result.run_summaries["seed7_treatment"]
            assert treatment.valid_novel_strategy_rate == 0.0
            assert treatment.largest_valid_strategy_cluster_share == 1.0
            assert result.promotion_guardrails_pass is False


def test_repair_diagnosis_is_recomputed_but_cannot_rescue_or_block_validity(tmp_path):
    matrix_path, report_path, manifest, rows = _build_report(tmp_path)
    with matrix.load_validity_breadth_matrix(matrix_path, repo_root=tmp_path) as bundle:
        tokenizer = ReasoningTokenizer.from_bytes(bundle.tokenizer_bytes)
        case = report._repair_cases(bundle)[0]
        answer = json.dumps({
            "diagnosis": {
                "defect_class": "wrong_arithmetic_op"
                if case.mode != "wrong_arithmetic_op" else "off_by_one",
                "start_byte": 0,
                "end_byte": 1,
            },
            "repaired_code": case.reference_code,
        }, sort_keys=True, separators=(",", ":"))
        row = rows["seed7_treatment"]["repair"][0]
        _replace_answer(
            row, case.prompt, case.prompt_sha256, answer, tokenizer, bundle)
        _rewrite_results(
            tmp_path, report_path, manifest, rows, "seed7_treatment", "repair")
        with report.load_validity_breadth_report(
                report_path, bundle, repo_root=tmp_path) as result:
            treatment = result.run_summaries["seed7_treatment"]
            assert treatment.defect_class_accuracy == pytest.approx(35 / 36)
            assert treatment.diagnosis_span_overlap_rate == pytest.approx(35 / 36)
            assert treatment.fresh_validated_repair_rate == 1.0
            assert result.promotion_guardrails_pass is True


def test_multi_site_repairs_do_not_count_other_bound_sites_as_off_site():
    case = report._RepairCase(
        case_id="repair-multi",
        prompt="repair",
        prompt_sha256="a" * 64,
        mode="off_by_one",
        rejected_code="abc X def Y ghi",
        reference_code="abc A def B ghi",
        mutation_spans=((4, 5), (10, 11)),
    )
    assert report._off_site_hunks(case, case.reference_code) == 0
    assert report._off_site_hunks(case, "abc A def B ghZ") == 1
    assert report._diagnosis_overlaps_sites(10, 11, case.mutation_spans) is True


def test_zero_width_mutation_boundary_accepts_insertion_at_bound_site():
    case = report._RepairCase(
        case_id="repair-insert",
        prompt="repair",
        prompt_sha256="a" * 64,
        mode="missing_input_validation",
        rejected_code="abcdef",
        reference_code="abcXdef",
        mutation_spans=((3, 3),),
    )
    assert report._off_site_hunks(case, case.reference_code) == 0
    assert report._diagnosis_overlaps_sites(2, 4, case.mutation_spans) is True


def test_prompt_budget_is_recomputed_from_held_tokenizer(tmp_path):
    matrix_path, report_path, manifest, rows = _build_report(tmp_path)
    rows["seed7_control"]["generation"][0]["max_new_tokens"] -= 1
    _rewrite_results(
        tmp_path, report_path, manifest, rows, "seed7_control", "generation")
    with matrix.load_validity_breadth_matrix(matrix_path, repo_root=tmp_path) as bundle:
        with pytest.raises(ValueError, match="remaining-context budget is stale"):
            with report.load_validity_breadth_report(
                    report_path, bundle, repo_root=tmp_path):
                pass
