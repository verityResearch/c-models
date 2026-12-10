"""Hostile contract tests for the pre-launch three-axis evaluation matrix."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pytest

import validity_breadth_matrix as matrix

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
from strict_c_family_authority import (
    family_case,
    family_group_descriptor,
    family_source_bindings,
    public_family_source_binding,
)
from supplemental_families import SUPPLEMENTAL_FAMILIES
from materialize_validity_breadth_paraphrases import materialize_paraphrases
from holdout_v2_builder_common import STRICT_C_MUTATION_CATALOG


FAMILY_SOURCE_BINDING = public_family_source_binding(
    family_source_bindings())


def _sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha_text(value: str) -> str:
    return _sha_bytes(value.encode("utf-8"))


def _canonical_sha(value) -> str:
    return _sha_bytes(json.dumps(
        value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False).encode("utf-8"))


def _write_bytes(path: Path, value: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(value)
    return _sha_bytes(value)


def _write_json(path: Path, value) -> str:
    payload = (json.dumps(value, sort_keys=True, ensure_ascii=False) + "\n").encode(
        "utf-8")
    return _write_bytes(path, payload)


def _write_native_tokenizer_fixture(path: Path):
    """Write a deterministic native-think tokenizer without runtime artifacts."""
    corpus = (
        "Implement int f_0(int x).",
        "<think>valid</think>\nint f_0(int x) { return x + 1; }",
        "<think>invalid</think>\nint f_0(int x) { return x - 1; }",
        "Return a JSON diagnosis with defect_class and byte span, then repaired C.",
        '{"defect_class":"off_by_one","start_byte":0,"end_byte":1}',
    )
    tokenizer = matrix.ReasoningTokenizer.train(corpus, vocab_size=512)
    path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(path)
    payload = path.read_bytes()
    return matrix.ReasoningTokenizer.from_bytes(payload, source=str(path)), \
        _sha_bytes(payload)


def _binding(root: Path, relative: str, digest: str, **extra):
    return {
        "path": relative,
        "sha256": digest,
        "byte_length": (root / relative).stat().st_size,
        **extra,
    }


def _strict_source_entry(row):
    case_id = row["case_id"]
    quad = row["quadruplet"]
    admission_evidence = {
        "admitted": True,
        "verification": {"success": True},
    }
    oracle_evidence = {
        "case_id": case_id,
        "testbench_byte_length": len(quad["testbench"].encode("utf-8")),
        "testbench_sha256": _sha_text(quad["testbench"]),
        "model_visible_fields": ["instruction"],
    }
    mutation_evidence = {
        "mutation_outcomes": {
            mutation: {
                "killed": True,
                "conclusive": True,
                "failure_kind": "testbench_rejected",
            }
            for mutation in STRICT_C_MUTATION_CATALOG
        },
    }
    return {
        "case_id": case_id,
        "family": row["family"],
        "training_disjoint": True,
        "training_disjoint_evidence": {
            "exact_quadruplet_sha256": matrix._holdout._strict_fingerprint(
                row, f"source {case_id}"),
            "code_skeleton_sha256": _canonical_sha(
                matrix._holdout._strict_skeleton(row, f"source {case_id}")),
        },
        "reference_admission": {
            "admitted": True,
            "contract": "admit_c_quad_current",
            "evidence": admission_evidence,
            "evidence_sha256": _canonical_sha(admission_evidence),
        },
        "oracle": {
            "kind": "hidden_deterministic",
            "evidence": oracle_evidence,
            "sha256": _canonical_sha(oracle_evidence),
        },
        "mutation_evidence": mutation_evidence,
        "mutation_evidence_sha256": _canonical_sha(mutation_evidence),
        "mutations": [
            {
                "id": mutation,
                "killed": True,
                "failure_kind": "testbench_rejected",
            }
            for mutation in STRICT_C_MUTATION_CATALOG
        ],
    }


def _source_dataset_row(row):
    source = {
        "case_id": row["case_id"],
        "family": row["family"],
        "quadruplet": {
            "instruction": row["prompt"],
            "code": row["reference_code"],
            "testbench": row["testbench"],
        },
    }
    if row.get("family_provenance") is not None:
        source["family_provenance"] = row["family_provenance"]
    return source


def _transfer_source_bindings(root: Path, transfer, training_sha256):
    supplemental_rows = [
        _source_dataset_row(row) for row in transfer
        if row["stratum"] == "unseen_family"
    ]
    ordinary_rows = [
        _source_dataset_row(row) for row in transfer
        if row["stratum"] != "unseen_family"
    ]
    for index in range(32):
        family = f"ordinary-extra-family-{index % 2}"
        ordinary_rows.append({
            "case_id": f"ordinary-extra-{index:03d}",
            "family": family,
            "quadruplet": {
                "instruction": f"Implement int extra_{index}(int value).",
                "code": (
                    f"int extra_{index}(int value) {{ return value + "
                    f"{index + 200}; }}"),
                "testbench": "int main(void) { return 0; }",
            },
        })
    assert len(ordinary_rows) == 100
    assert len(supplemental_rows) == 32

    specs = []
    authority = {}
    for profile, rows, schema_version in (
        (matrix.ORDINARY_CERTIFICATE_PROFILE, ordinary_rows, 2),
        (matrix.SUPPLEMENTAL_CERTIFICATE_PROFILE, supplemental_rows, 3),
    ):
        slug = "ordinary" if schema_version == 2 else "supplemental"
        dataset_relative = f"matrix/sources/{slug}.json"
        dataset_sha = _write_json(root / dataset_relative, rows)
        entries = [_strict_source_entry(row) for row in rows]
        certificate = {
            "schema_version": schema_version,
            "dataset_sha256": dataset_sha,
            "mutation_catalog": list(STRICT_C_MUTATION_CATALOG),
            "training_corpora_sha256": [training_sha256],
            "entries": entries,
        }
        if schema_version == 3:
            groups = {
                row["family_group"]["group_id"]: row["family_group"]
                for row in transfer if row["stratum"] == "unseen_family"
            }
            certificate.update({
                "kind": "validity_breadth_supplemental",
                "generator_family_group_profile":
                    "strict-c-generator-family-group-v1",
                "generator_family_groups": [
                    groups[group_id] for group_id in sorted(groups)
                ],
            })
        certificate_relative = f"matrix/sources/{slug}.cert.json"
        certificate_sha = _write_json(root / certificate_relative, certificate)
        specs.append({
            "profile": profile,
            "dataset": _binding(
                root, dataset_relative, dataset_sha, row_count=len(rows)),
            "certificate": _binding(
                root, certificate_relative, certificate_sha),
        })
        for row, entry in zip(rows, entries):
            authority[(profile, row["case_id"])] = {
                "dataset_sha256": dataset_sha,
                "certificate_sha256": certificate_sha,
                "certificate_entry_sha256": _canonical_sha(entry),
                "oracle_sha256": entry["oracle"]["sha256"],
                "reference_admission_evidence_sha256":
                    entry["reference_admission"]["evidence_sha256"],
            }
    return specs, authority


def _axis_rows():
    rows = []
    for index in range(matrix.AXIS_B_ROWS):
        mode = matrix.FAILURE_MODES[index % len(matrix.FAILURE_MODES)]
        group = index % matrix.AXIS_B_GROUPS
        topic = 56 + group
        tier = group % 4
        prompt = f"Implement int f_{index}(int x) for held group {group}."
        reference = f"int f_{index}(int x) {{ return x + {index + 1}; }}"
        rejected = f"int f_{index}(int x) {{ return x - {index + 1}; }}"
        testbench = f"int main(void) {{ return f_{index}(1) != {index + 2}; }}"
        rows.append({
            "case_id": f"axis-{index:03d}",
            "family": f"topic-{topic}",
            "group_id": matrix.source_group_id(topic, 0, tier),
            "mode": mode,
            "prompt": prompt,
            "prompt_sha256": _sha_text(prompt),
            "reference_code": reference,
            "reference_code_sha256": _sha_text(reference),
            "rejected_code": rejected,
            "rejected_code_sha256": _sha_text(rejected),
            "testbench": testbench,
            "testbench_sha256": _sha_text(testbench),
            "interface_sha256": "1" * 64,
            "oracle_sha256": "2" * 64,
            "reference_admission_evidence_sha256": "3" * 64,
            "rejected_failure_evidence_sha256": "4" * 64,
            "provenance": {"topic": topic, "idx": 0, "tier": tier, "mode": mode},
            "source_authority": {
                "schema": matrix.AXIS_B_AUTHORITY_SCHEMA,
                "parent_output_sha256": "a" * 64,
                "parent_manifest_sha256": "b" * 64,
                "holdout_sha256": "c" * 64,
                "holdout_manifest_sha256": "d" * 64,
                "certificate_sha256": "e" * 64,
                "certificate_entry_sha256": _canonical_sha({"index": index}),
                "source_binding_profile": matrix.AXIS_B_SOURCE_BINDING_PROFILE,
                "source_binding_aggregate_sha256": "f" * 64,
                "materializer_sha256": matrix.repair_materializer_sha256(),
                "axis_b_manifest_validator_sha256":
                    matrix.axis_b_manifest_validator_sha256(),
                "holdout_validator_sha256": matrix.holdout_validator_sha256(),
                "matrix_validator_sha256": matrix.matrix_validator_sha256(),
                "split_selector_sha256": matrix.repair_split_selector_sha256(),
            },
            "model_visible_fields": ["prompt"],
        })
    return rows


def _transfer_rows(training_rows, training_sha256):
    training_strategies = {}
    training_families = {}
    training_exact = {}
    training_skeletons = {}
    for row in training_rows:
        fingerprint = matrix.strategy_fingerprint(row["code"])
        training_strategies[fingerprint] = training_strategies.get(fingerprint, 0) + 1
        training_families[row["family"]] = training_families.get(row["family"], 0) + 1
        exact = matrix._holdout._strict_fingerprint(row, "fixture training row")
        skeleton = matrix._holdout._strict_skeleton(row, "fixture training row")
        training_exact[exact] = training_exact.get(exact, 0) + 1
        training_skeletons[skeleton] = training_skeletons.get(skeleton, 0) + 1
    rows = []
    held_indices = [
        registry_index
        for registry_index, family_callable in enumerate(SUPPLEMENTAL_FAMILIES)
        if family_callable.__name__.startswith("held_")
    ]
    assert len(held_indices) == matrix.MIN_UNSEEN_FAMILIES
    for index in range(matrix.TRANSFER_ROWS):
        family_provenance = None
        family_group = None
        case_id = f"transfer-{index:03d}"
        if index < matrix.MIN_UNSEEN_FAMILY_ROWS:
            stratum = "unseen_family"
            registry_index = held_indices[index % len(held_indices)]
            generated, family_provenance = family_case(
                registry_index,
                index // len(held_indices),
                0,
                registry_namespace="supplemental",
            )
            family_group = family_group_descriptor(registry_index)
            case_id = generated["case_id"]
            family = generated["family"]
            prompt = generated["quadruplet"]["instruction"]
            reference = generated["quadruplet"]["code"]
            testbench = generated["quadruplet"]["testbench"]
        elif index < matrix.MIN_UNSEEN_FAMILY_ROWS + \
                matrix.MIN_UNSEEN_COMPOSITION_ROWS:
            stratum = "unseen_composition"
            family = f"seen-composition-family-{index % 4}"
            reference = (
                f"int f_{index}(int seed) {{ return seed * seed + {index + 1}; }}")
        else:
            stratum = "exact_skeleton_disjoint"
            family = f"seen-baseline-family-{index % 4}"
            reference = (
                f"int f_{index}(int seed) {{ int y = seed; while (y > {index + 1}) "
                f"y--; return y; }}")
        if stratum != "unseen_family":
            prompt = (
                f"Implement int f_{index}(int seed): reduce the seed modulo "
                f"{101 + index}, build a 4-item bounded fixture state, apply "
                "helpers fold, mask, span, window, and return the modular "
                "audit checksum.")
            testbench = f"int main(void) {{ return f_{index}(0) != {index + 1}; }}"
        fingerprint = matrix.strategy_fingerprint(reference)
        exact_sha256 = matrix._holdout._strict_fingerprint({
            "instruction": prompt, "code": reference, "testbench": testbench,
        }, "fixture transfer row")
        skeleton = matrix._holdout._strict_skeleton(
            {"code": reference}, "fixture transfer row")
        source_authority = {
            "dataset_sha256": "c" * 64,
            "certificate_sha256": "d" * 64,
            "certificate_profile": (
                matrix.SUPPLEMENTAL_CERTIFICATE_PROFILE
                if stratum == "unseen_family"
                else matrix.ORDINARY_CERTIFICATE_PROFILE
            ),
            "certificate_entry_sha256": _canonical_sha({
                "case_id": case_id, "index": index,
            }),
            "family_source_binding_profile":
                FAMILY_SOURCE_BINDING["profile"],
            "family_source_binding_aggregate_sha256":
                FAMILY_SOURCE_BINDING["aggregate_sha256"],
        }
        disjoint = matrix.transfer_disjointness_evidence(
            case_id=case_id,
            source_authority=source_authority,
            training_corpora_sha256=[training_sha256],
            family=family,
            exact_quadruplet_sha256=exact_sha256,
            code_skeleton_sha256=matrix._holdout._canonical_sha256(skeleton),
            composition_sha256=fingerprint,
            exact_quadruplet_training_occurrences=training_exact.get(exact_sha256, 0),
            code_skeleton_training_occurrences=training_skeletons.get(skeleton, 0),
            family_training_occurrences=training_families.get(family, 0),
            composition_training_occurrences=training_strategies.get(fingerprint, 0),
        )
        assert disjoint["exact_quadruplet"] is True
        assert disjoint["code_skeleton"] is True
        rows.append({
            "case_id": case_id,
            "family": family,
            "stratum": stratum,
            "prompt": prompt,
            "prompt_sha256": _sha_text(prompt),
            "reference_code": reference,
            "reference_code_sha256": _sha_text(reference),
            "testbench": testbench,
            "testbench_sha256": _sha_text(testbench),
            "interface_sha256": matrix.strict_c_interface_sha256(
                prompt, reference, testbench),
            "oracle_sha256": "6" * 64,
            "reference_admission_evidence_sha256": "7" * 64,
            "training_disjoint": disjoint,
            "reference_strategy_sha256": fingerprint,
            "strategy_absent_from_training": fingerprint not in training_strategies,
            "source_authority": source_authority,
            "family_provenance": family_provenance,
            "family_provenance_sha256": _canonical_sha(family_provenance),
            "family_group": family_group,
            "family_group_sha256": _canonical_sha(family_group),
            "model_visible_fields": ["prompt"],
        })
    return rows


def _paraphrase_rows(transfer):
    return materialize_paraphrases(transfer)


def _repair_rows(axis, tokenizer, tokenizer_sha256):
    rows = []
    for index, source in enumerate(axis[:matrix.REPAIR_ROWS]):
        rejected = source["rejected_code"]
        prompt = (
            "Return a JSON diagnosis with defect_class and byte span, then repaired C.\n"
            + rejected)
        spans = matrix.rejected_mutation_spans(
            rejected, source["reference_code"])
        rows.append({
            "case_id": f"repair-{index:03d}",
            "source_case_id": source["case_id"],
            "mode": source["mode"],
            "repair_prompt": prompt,
            "repair_prompt_sha256": _sha_text(prompt),
            "mutation_span_profile": matrix.MUTATION_SPAN_PROFILE,
            "mutation_spans": spans,
            "reference_diff_sha256": matrix.reference_diff_sha256(
                rejected, source["reference_code"]),
            "diagnosis_contract_sha256": matrix.REPAIR_DIAGNOSIS_CONTRACT_SHA256,
            "original_rejection_evidence_sha256": \
                source["rejected_failure_evidence_sha256"],
            "reference_admission_evidence_sha256": \
                source["reference_admission_evidence_sha256"],
            "token_budget": matrix.repair_token_budget(
                prompt=prompt,
                mode=str(source["mode"]),
                spans=spans,
                rejected_code=rejected,
                reference_code=str(source["reference_code"]),
                tokenizer=tokenizer,
                tokenizer_sha256=tokenizer_sha256,
                seq_len=3072,
            ),
            "model_visible_fields": ["repair_prompt"],
        })
    return rows


def _build(root: Path):
    base_sha = _write_bytes(root / "model/base.pt", b"base-checkpoint")
    sidecar_sha = _write_bytes(root / "model/base.train_state.pt", b"base-sidecar")
    held_tokenizer, tokenizer_sha = _write_native_tokenizer_fixture(
        root / "model/tokenizer.json")

    training_code = "int training_identity(int x) { return x; }"
    c_training = [{
        "family": "training-base",
        "instruction": "identity",
        "code": training_code,
        "testbench": "int main(void) { return training_identity(0); }",
    }]
    for index in range(4):
        c_training.append({
            "family": f"seen-composition-family-{index}",
            "instruction": f"training composition family {index}",
            "code": f"int training_comp_{index}(int value) {{ return value; }}",
            "testbench": (
                f"int main(void) {{ return training_comp_{index}(0); }}"),
        })
        c_training.append({
            "family": f"seen-baseline-family-{index}",
            "instruction": f"training baseline family {index}",
            "code": (
                f"int training_baseline_{index}(int value) {{ int acc = value; "
                "while (acc > 999) acc--; return acc; }"),
            "testbench": (
                f"int main(void) {{ return training_baseline_{index}(0); }}"),
        })
    c_training_sha = _write_json(root / "training/c.json", c_training)
    e_training_sha = _write_json(root / "training/english.json", [{
        "instruction": "All A are B.", "response": "Therefore A implies B.",
    }])
    training_strategies = {
        matrix.strategy_fingerprint(row["code"]) for row in c_training}

    implementation_bytes = Path(matrix.__file__).read_bytes()
    implementation_sha = _write_bytes(
        root / "gem_pipeline/validity_breadth_matrix.py", implementation_bytes)
    catalog_value = {
        "schema": matrix.STRATEGY_CATALOG_SCHEMA,
        "implementation": matrix.STRATEGY_FINGERPRINT_VERSION,
        "implementation_sha256": implementation_sha,
        "strict_c_training_corpora_sha256": [c_training_sha],
        "fingerprints": sorted(training_strategies),
    }
    catalog_sha = _write_json(root / "matrix/strategy_catalog.json", catalog_value)

    axis = _axis_rows()
    transfer = _transfer_rows(c_training, c_training_sha)
    transfer_sources, source_authority = _transfer_source_bindings(
        root, transfer, c_training_sha)
    for row in transfer:
        profile = row["source_authority"]["certificate_profile"]
        authority = source_authority[(profile, row["case_id"])]
        row["source_authority"].update({
            "dataset_sha256": authority["dataset_sha256"],
            "certificate_sha256": authority["certificate_sha256"],
            "certificate_entry_sha256": authority[
                "certificate_entry_sha256"],
        })
        row["oracle_sha256"] = authority["oracle_sha256"]
        row["reference_admission_evidence_sha256"] = authority[
            "reference_admission_evidence_sha256"]
        _recompute_transfer_evidence(row)
    paraphrases = _paraphrase_rows(transfer)
    repairs = _repair_rows(axis, held_tokenizer, tokenizer_sha)
    values = {
        "axis_b_generation": axis,
        "transfer": transfer,
        "paraphrases": paraphrases,
        "repairs": repairs,
    }
    case_bindings = {}
    for name, rows in values.items():
        relative = f"matrix/{name}.json"
        digest = _write_json(root / relative, rows)
        case_bindings[name] = _binding(
            root, relative, digest, row_count=len(rows))

    generation_order = [
        *(row["case_id"] for row in axis),
        *(row["case_id"] for row in transfer),
        *(variant["variant_id"] for row in paraphrases for variant in row["variants"]),
    ]
    repair_order = [row["case_id"] for row in repairs]
    manifest = {
        "schema_version": matrix.SCHEMA_VERSION,
        "kind": matrix.MANIFEST_KIND,
        "decision": matrix.DECISION_ID,
        "source_state": {
            "git_head": "c" * 40,
            "status_sha256": "d" * 64,
            "tracked_diff_sha256": "e" * 64,
            "untracked_inventory_sha256": "f" * 64,
            "source_state_sha256": "0" * 64,
        },
        "model": {
            "base_checkpoint": _binding(root, "model/base.pt", base_sha),
            "base_sidecar": _binding(root, "model/base.train_state.pt", sidecar_sha),
            "tokenizer": _binding(root, "model/tokenizer.json", tokenizer_sha),
            "training_corpora": [
                _binding(root, "training/c.json", c_training_sha, kind="strict_c"),
                _binding(root, "training/english.json", e_training_sha, kind="english"),
            ],
            "required_stage": "english_continuation",
            "seq_len": 3072,
        },
        "cases": {
            **case_bindings,
            "transfer_sources": transfer_sources,
        },
        "strategy": {
            "implementation": _binding(
                root, "gem_pipeline/validity_breadth_matrix.py", implementation_sha),
            "catalog": _binding(root, "matrix/strategy_catalog.json", catalog_sha),
        },
        "verifier": {
            "container_mode": True,
            "host_execution": False,
            "docker_image_digest": "sha256:" + "1" * 64,
            "gcc_major": 13,
            "c_standard": "c11",
            "compile_flags": list(matrix.REQUIRED_GCC_FLAGS),
            "sanitizers": ["address", "undefined"],
            "bound_execution_checks": True,
        },
        "decoding": {
            "method": "greedy_argmax",
            "sampling": False,
            "budget": "seq_len_minus_exact_prompt_tokens",
            "eos_required": True,
            "truncation_is_pass": False,
            "reasoning_format": "think-v1",
            "reasoning_envelope_sha256": "2" * 64,
            "extraction_contract_sha256": "3" * 64,
        },
        "execution": {
            "split_seed": 0,
            "replicates": [
                {"training_seed": 7, "order": ["control", "treatment"]},
                {"training_seed": 11, "order": ["treatment", "control"]},
            ],
            "unchanged_base": True,
            "identical_case_order": True,
            "deterministic_algorithms": True,
            "cublas_workspace_config": ":4096:8",
            "cudnn_benchmark": False,
            "generation_case_order_sha256": _canonical_sha(generation_order),
            "repair_case_order_sha256": _canonical_sha(repair_order),
        },
        "outcome_taxonomy": list(matrix.OUTCOME_TAXONOMY),
        "metrics": {
            "breadth": {
                "floor_aggregation": "minimum_family_balanced_valid_rate",
                "floor_strata": list(matrix.PRIMARY_VALIDITY_STRATA),
                "strategy_fingerprint_version": matrix.STRATEGY_FINGERPRINT_VERSION,
                "valid_novel_strategy_rate": True,
                "largest_valid_strategy_cluster_share": True,
            },
            "repairability": {
                "defect_class_accuracy": True,
                "diagnosis_span_overlap": True,
                "fresh_validated_repair_rate": True,
                "token_normalized_edit_distance": True,
                "p50_p90_excess_distance": True,
                "off_site_hunk_count": True,
                "can_rescue_invalid_output": False,
            },
            "promotion": {
                "validity_non_regression": \
                    "every_primary_stratum_vs_control_and_unchanged_base",
                "breadth_non_regression": \
                    "floor_and_strategy_coverage_vs_control_and_unchanged_base",
                "both_arm_orders_required": True,
                "unchanged_base_required": True,
                "single_order_can_promote": False,
            },
        },
    }
    manifest_path = root / "matrix/manifest.json"
    _write_json(manifest_path, manifest)
    return manifest_path, manifest, values, catalog_value


def _rewrite_manifest(path: Path, manifest) -> None:
    _write_json(path, manifest)


def _rewrite_case(root: Path, manifest_path: Path, manifest, values, name: str) -> None:
    binding = manifest["cases"][name]
    digest = _write_json(root / binding["path"], values[name])
    binding["sha256"] = digest
    binding["byte_length"] = (root / binding["path"]).stat().st_size
    binding["row_count"] = len(values[name])
    _rewrite_manifest(manifest_path, manifest)


def test_valid_matrix_loads_and_joins_all_prelaunch_bindings(tmp_path):
    path, _manifest, _values, _catalog = _build(tmp_path)
    with matrix.load_validity_breadth_matrix(path, repo_root=tmp_path) as bundle:
        assert len(bundle.axis_b_rows) == 91
        assert len(bundle.transfer_rows) == 100
        assert len(bundle.paraphrase_rows) == 16
        assert len(bundle.repair_rows) == 36
        assert len(bundle.training_strategy_fingerprints) == 2
        assert bundle.generation_case_order_sha256
        assert bundle.repair_case_order_sha256


def test_strategy_fingerprint_alpha_normalizes_names_literals_and_comments():
    left = "int f_1(int seed) { /* note */ return seed + 7; }"
    right = "int renamed(int value) { return value + 99; }"
    different = "int renamed(int value) { if (value) return value; return 0; }"
    assert matrix.strategy_fingerprint(left) == matrix.strategy_fingerprint(right)
    assert matrix.strategy_fingerprint(left) != matrix.strategy_fingerprint(different)


@pytest.mark.parametrize("return_type", [
    "long",
    "short",
    "signed",
    "unsigned",
    "long long",
    "unsigned long",
])
def test_strict_c_interface_accepts_implicit_int_return_specifiers(return_type):
    prompt = f"Implement {return_type} f_0(int x)."
    reference = f"{return_type} f_0(int x) {{ return x; }}"
    testbench = "int main(void) { return f_0(1) != 1; }"

    assert len(matrix.strict_c_interface_sha256(
        prompt, reference, testbench)) == 64


def test_strict_c_interface_accepts_exact_function_name_before_punctuation():
    reference = "long f_0(int seed) { return seed; }"
    testbench = "int main(void) { return f_0(1) != 1; }"

    assert len(matrix.strict_c_interface_sha256(
        "Repair the overflow finding in f_0: preserve its long result.",
        reference,
        testbench,
    )) == 64
    with pytest.raises(ValueError, match="prompt does not bind"):
        matrix.strict_c_interface_sha256(
            "Repair the overflow finding in f_00: preserve its long result.",
            reference,
            testbench,
        )


@pytest.mark.parametrize("mutation,match", [
    (lambda manifest: manifest["outcome_taxonomy"].remove("sanitizer_failure"),
     "outcome taxonomy"),
    (lambda manifest: manifest["execution"]["replicates"][1].update(
        {"order": ["control", "treatment"]}), "arm orders"),
    (lambda manifest: manifest["execution"].update({"unchanged_base": False}),
     "deterministic/control posture"),
    (lambda manifest: manifest["metrics"]["breadth"].pop(
        "largest_valid_strategy_cluster_share"), "keys mismatch"),
    (lambda manifest: manifest["metrics"]["repairability"].update(
        {"can_rescue_invalid_output": True}), "rescues invalid output"),
    (lambda manifest: manifest["model"].update({"required_stage": "strict_c"}),
     "English continuation base"),
])
def test_protocol_omissions_fail_closed(tmp_path, mutation, match):
    path, manifest, _values, _catalog = _build(tmp_path)
    mutation(manifest)
    _rewrite_manifest(path, manifest)
    with pytest.raises(ValueError, match=match):
        with matrix.load_validity_breadth_matrix(path, repo_root=tmp_path):
            pass


def test_axis_hidden_testbench_cannot_become_model_visible(tmp_path):
    path, manifest, values, _catalog = _build(tmp_path)
    values["axis_b_generation"][0]["model_visible_fields"].append("testbench")
    _rewrite_case(tmp_path, path, manifest, values, "axis_b_generation")
    with pytest.raises(ValueError, match="model-visible fields"):
        with matrix.load_validity_breadth_matrix(path, repo_root=tmp_path):
            pass


def test_transfer_cannot_fake_unseen_family_count(tmp_path):
    path, manifest, values, _catalog = _build(tmp_path)
    row = values["transfer"][0]
    row["stratum"] = "exact_skeleton_disjoint"
    row["training_disjoint"]["family"] = False
    _rewrite_case(tmp_path, path, manifest, values, "transfer")
    with pytest.raises(ValueError, match="classification evidence is stale"):
        with matrix.load_validity_breadth_matrix(path, repo_root=tmp_path):
            pass


def test_unseen_family_can_also_have_independently_unseen_composition(tmp_path):
    path, _manifest, values, _catalog = _build(tmp_path)
    row = values["transfer"][0]
    assert row["stratum"] == "unseen_family"
    assert row["training_disjoint"]["family"] is True
    assert row["training_disjoint"]["composition"] is True
    with matrix.load_validity_breadth_matrix(path, repo_root=tmp_path):
        pass


def test_transfer_stale_family_source_binding_is_rejected(tmp_path):
    path, manifest, values, _catalog = _build(tmp_path)
    values["transfer"][0]["source_authority"][
        "family_source_binding_aggregate_sha256"] = "0" * 64
    _rewrite_case(tmp_path, path, manifest, values, "transfer")
    with pytest.raises(ValueError, match="family source authority is stale"):
        with matrix.load_validity_breadth_matrix(path, repo_root=tmp_path):
            pass


def _recompute_transfer_evidence(row):
    evidence = row["training_disjoint"]
    row["training_disjoint"] = matrix.transfer_disjointness_evidence(
        case_id=row["case_id"],
        source_authority=row["source_authority"],
        training_corpora_sha256=evidence["training_corpora_sha256"],
        family=row["family"],
        exact_quadruplet_sha256=evidence["exact_quadruplet_sha256"],
        code_skeleton_sha256=evidence["code_skeleton_sha256"],
        composition_sha256=evidence["composition_sha256"],
        exact_quadruplet_training_occurrences=evidence[
            "exact_quadruplet_training_occurrences"],
        code_skeleton_training_occurrences=evidence[
            "code_skeleton_training_occurrences"],
        family_training_occurrences=evidence[
            "family_training_occurrences"],
        composition_training_occurrences=evidence[
            "composition_training_occurrences"],
    )


def test_transfer_source_digests_must_join_opened_authority_files(tmp_path):
    path, manifest, values, _catalog = _build(tmp_path)
    row = values["transfer"][0]
    row["source_authority"].update({
        "dataset_sha256": "8" * 64,
        "certificate_sha256": "9" * 64,
        "certificate_entry_sha256": "a" * 64,
    })
    _recompute_transfer_evidence(row)
    _rewrite_case(tmp_path, path, manifest, values, "transfer")

    with pytest.raises(ValueError, match="opened transfer source"):
        with matrix.load_validity_breadth_matrix(path, repo_root=tmp_path):
            pass


def test_transfer_certificate_entry_cannot_be_reused(tmp_path):
    path, manifest, values, _catalog = _build(tmp_path)
    rows = values["transfer"][:2]
    rows[1]["source_authority"]["certificate_entry_sha256"] = \
        rows[0]["source_authority"]["certificate_entry_sha256"]
    _recompute_transfer_evidence(rows[1])
    _rewrite_case(tmp_path, path, manifest, values, "transfer")

    with pytest.raises(ValueError, match="reuses a certificate entry"):
        with matrix.load_validity_breadth_matrix(path, repo_root=tmp_path):
            pass


def test_transfer_stale_generator_family_group_is_rejected(tmp_path):
    path, manifest, values, _catalog = _build(tmp_path)
    row = values["transfer"][0]
    row["family_group"]["group_id"] = "f" * 64
    row["family_group_sha256"] = _canonical_sha(row["family_group"])
    _rewrite_case(tmp_path, path, manifest, values, "transfer")

    with pytest.raises(ValueError, match="generator-family group is stale"):
        with matrix.load_validity_breadth_matrix(path, repo_root=tmp_path):
            pass


def test_transfer_ordinary_profile_cannot_launder_unseen_family(tmp_path):
    path, manifest, values, _catalog = _build(tmp_path)
    row = values["transfer"][0]
    row["source_authority"]["certificate_profile"] = \
        matrix.ORDINARY_CERTIFICATE_PROFILE
    evidence = row["training_disjoint"]
    row["training_disjoint"] = matrix.transfer_disjointness_evidence(
        case_id=row["case_id"],
        source_authority=row["source_authority"],
        training_corpora_sha256=evidence["training_corpora_sha256"],
        family=row["family"],
        exact_quadruplet_sha256=evidence["exact_quadruplet_sha256"],
        code_skeleton_sha256=evidence["code_skeleton_sha256"],
        composition_sha256=evidence["composition_sha256"],
        exact_quadruplet_training_occurrences=0,
        code_skeleton_training_occurrences=0,
        family_training_occurrences=0,
        composition_training_occurrences=0,
    )
    _rewrite_case(tmp_path, path, manifest, values, "transfer")

    with pytest.raises(ValueError, match="opened transfer source"):
        with matrix.load_validity_breadth_matrix(path, repo_root=tmp_path):
            pass


def test_transfer_rekeyed_generator_clone_is_rejected(tmp_path):
    path, manifest, values, _catalog = _build(tmp_path)
    row = values["transfer"][0]
    row["case_id"] = "forged-matrix-clone-id"
    evidence = row["training_disjoint"]
    row["training_disjoint"] = matrix.transfer_disjointness_evidence(
        case_id=row["case_id"],
        source_authority=row["source_authority"],
        training_corpora_sha256=evidence["training_corpora_sha256"],
        family=row["family"],
        exact_quadruplet_sha256=evidence["exact_quadruplet_sha256"],
        code_skeleton_sha256=evidence["code_skeleton_sha256"],
        composition_sha256=evidence["composition_sha256"],
        exact_quadruplet_training_occurrences=evidence[
            "exact_quadruplet_training_occurrences"],
        code_skeleton_training_occurrences=evidence[
            "code_skeleton_training_occurrences"],
        family_training_occurrences=evidence[
            "family_training_occurrences"],
        composition_training_occurrences=evidence[
            "composition_training_occurrences"],
    )
    _rewrite_case(tmp_path, path, manifest, values, "transfer")
    with pytest.raises(ValueError, match="absent from its opened transfer source"):
        with matrix.load_validity_breadth_matrix(path, repo_root=tmp_path):
            pass


def test_family_source_inventory_drift_at_context_exit_is_rejected(
    tmp_path, monkeypatch,
):
    path, _manifest, _values, _catalog = _build(tmp_path)
    authority = matrix._family_authority_module()
    with pytest.raises(ValueError, match="compact family source binding is stale"):
        with matrix.load_validity_breadth_matrix(path, repo_root=tmp_path):
            drifted = json.loads(json.dumps(authority.family_source_bindings()))
            drifted["files"][
                "scripts/topic_families/family_injected_during_load.py"] = "0" * 64
            drifted["aggregate_sha256"] = authority.canonical_sha256(
                drifted["files"])
            monkeypatch.setattr(
                authority, "family_source_bindings", lambda: drifted)


def test_paraphrase_proof_lineages_must_be_independent(tmp_path):
    path, manifest, values, _catalog = _build(tmp_path)
    variants = values["paraphrases"][0]["variants"]
    variants[1]["proof_lineage"] = variants[0]["proof_lineage"]
    _rewrite_case(tmp_path, path, manifest, values, "paraphrases")
    with pytest.raises(ValueError, match="independent proof"):
        with matrix.load_validity_breadth_matrix(path, repo_root=tmp_path):
            pass


def test_paraphrase_semantic_ir_drift_is_rejected(tmp_path):
    path, manifest, values, _catalog = _build(tmp_path)
    row = values["paraphrases"][0]
    variant = row["variants"][0]
    variant["prompt"] = variant["prompt"].replace(
        "topological_layer_count", "topological_layer_count + 1", 1)
    variant["prompt_sha256"] = _sha_text(variant["prompt"])
    variant["variant_id"] = matrix.paraphrase_variant_id(
        row["anchor_case_id"], variant["proof_lineage"], variant["prompt"])
    row["case_id"] = matrix.paraphrase_case_id(
        row["anchor_case_id"],
        [item["variant_id"] for item in row["variants"]],
    )
    evidence = variant["semantic_equivalence_evidence"]
    evidence["variant_prompt_sha256"] = variant["prompt_sha256"]
    evidence["variant_prompt_utf8_bytes"] = len(variant["prompt"].encode("utf-8"))
    forged_ir = matrix.parse_structured_paraphrase(
        variant["prompt"], variant["proof_lineage"])
    evidence["semantic_ir"] = forged_ir
    evidence["semantic_ir_sha256"] = _canonical_sha(forged_ir)
    variant["semantic_equivalence_evidence_sha256"] = _canonical_sha(evidence)
    _rewrite_case(tmp_path, path, manifest, values, "paraphrases")

    with pytest.raises(ValueError, match="bound proof renderer"):
        with matrix.load_validity_breadth_matrix(path, repo_root=tmp_path):
            pass


def test_paraphrase_evidence_cannot_self_attest_renderer_source(tmp_path):
    path, manifest, values, _catalog = _build(tmp_path)
    variant = values["paraphrases"][0]["variants"][0]
    evidence = variant["semantic_equivalence_evidence"]
    evidence["renderer_source_sha256"] = "f" * 64
    variant["semantic_equivalence_evidence_sha256"] = _canonical_sha(evidence)
    _rewrite_case(tmp_path, path, manifest, values, "paraphrases")

    with pytest.raises(ValueError, match="semantic proof evidence is stale"):
        with matrix.load_validity_breadth_matrix(path, repo_root=tmp_path):
            pass


def test_renderer_source_change_during_matrix_context_is_rejected(
        tmp_path, monkeypatch):
    renderer_dir = tmp_path / "held-renderers"
    renderer_dir.mkdir()
    renderer_paths = []
    for name in ("paraphrase_renderer_a.py", "paraphrase_renderer_b.py"):
        source = Path(matrix.__file__).resolve().parent / name
        target = renderer_dir / name
        target.write_bytes(source.read_bytes())
        renderer_paths.append(target)
    monkeypatch.setattr(
        matrix,
        "paraphrase_renderer_source_paths",
        lambda: tuple(renderer_paths),
        raising=False,
    )
    path, _manifest, _values, _catalog = _build(tmp_path)

    with pytest.raises(ValueError, match="changed during immutable"):
        with matrix.load_validity_breadth_matrix(path, repo_root=tmp_path):
            renderer_paths[0].write_bytes(
                renderer_paths[0].read_bytes() + b"\n# concurrent mutation\n")


def test_repair_mutation_span_is_content_bound(tmp_path):
    path, manifest, values, _catalog = _build(tmp_path)
    values["repairs"][0]["mutation_spans"][0][
        "rejected_span_sha256"] = "f" * 64
    _rewrite_case(tmp_path, path, manifest, values, "repairs")
    with pytest.raises(ValueError, match="span.*digest mismatch"):
        with matrix.load_validity_breadth_matrix(path, repo_root=tmp_path):
            pass


def test_repair_diagnosis_contract_is_fixed(tmp_path):
    path, manifest, values, _catalog = _build(tmp_path)
    values["repairs"][0]["diagnosis_contract_sha256"] = "f" * 64
    _rewrite_case(tmp_path, path, manifest, values, "repairs")
    with pytest.raises(ValueError, match="diagnosis contract is stale"):
        with matrix.load_validity_breadth_matrix(path, repo_root=tmp_path):
            pass


def test_repair_reference_roundtrip_budget_is_recomputed(tmp_path):
    path, manifest, values, _catalog = _build(tmp_path)
    values["repairs"][0]["token_budget"]["prompt_tokens"] += 1
    _rewrite_case(tmp_path, path, manifest, values, "repairs")
    with pytest.raises(ValueError, match="repair token budget is stale"):
        with matrix.load_validity_breadth_matrix(path, repo_root=tmp_path):
            pass


def test_repair_matching_minimizes_nonpreferred_group_churn():
    class Tokenizer:
        has_native_think_tokens = True

        @staticmethod
        def encode(value):
            return value.split()

    rows = []
    preferred = set()

    def add(group, mode, case):
        group_id = matrix.source_group_id(200 + group, 0, 0)
        rows.append({
            "case_id": case,
            "mode": mode,
            "group_id": group_id,
            "reference_code": f"int f_{group}(int x) {{ return x + 1; }}",
            "rejected_code": f"int f_{group}(int x) {{ return x - 1; }}",
        })
        return group_id

    # The first mode can use shared or unique preferred groups. The second
    # mode needs those shared groups to avoid six nonpreferred fallbacks.
    for group in range(6):
        shared = add(group, matrix.FAILURE_MODES[0], f"m0-shared-{group}")
        add(group, matrix.FAILURE_MODES[1], f"m1-shared-{group}")
        preferred.add(shared)
    for group in range(6, 12):
        preferred.add(add(
            group, matrix.FAILURE_MODES[0], f"m0-unique-{group}"))
    for group in range(12, 18):
        add(group, matrix.FAILURE_MODES[1], f"m1-fallback-{group}")
    next_group = 18
    for mode in matrix.FAILURE_MODES[2:]:
        for sample in range(matrix.REPAIRS_PER_MODE):
            preferred.add(add(
                next_group, mode, f"{mode}-{sample}"))
            next_group += 1

    selected = matrix.select_repair_sources(
        rows,
        tokenizer=Tokenizer(),
        tokenizer_sha256="b" * 64,
        seq_len=3072,
        preferred_group_ids=preferred,
    )
    assert len(selected) == matrix.REPAIR_ROWS
    assert len({row["group_id"] for row in selected}) == matrix.REPAIR_ROWS
    assert all(row["group_id"] in preferred for row in selected)
    assert {row["case_id"] for row in selected
            if row["mode"] == matrix.FAILURE_MODES[1]} == {
        f"m1-shared-{group}" for group in range(6)}


def test_repairs_cannot_reuse_one_positive_source_group(tmp_path):
    path, manifest, values, _catalog = _build(tmp_path)
    source = values["axis_b_generation"][42]
    repair = values["repairs"][6]
    assert source["mode"] == repair["mode"] == matrix.FAILURE_MODES[0]
    repair["source_case_id"] = source["case_id"]
    repair["repair_prompt"] = (
        "Return a JSON diagnosis with defect_class and byte span, then repaired C.\n"
        + source["rejected_code"])
    repair["repair_prompt_sha256"] = _sha_text(repair["repair_prompt"])
    repair["mutation_spans"] = matrix.rejected_mutation_spans(
        source["rejected_code"], source["reference_code"])
    repair["reference_diff_sha256"] = matrix.reference_diff_sha256(
        source["rejected_code"], source["reference_code"])
    tokenizer_path = tmp_path / "model/tokenizer.json"
    tokenizer = matrix.ReasoningTokenizer.from_bytes(
        tokenizer_path.read_bytes(), source=str(tokenizer_path))
    repair["token_budget"] = matrix.repair_token_budget(
        prompt=repair["repair_prompt"],
        mode=repair["mode"],
        spans=repair["mutation_spans"],
        rejected_code=source["rejected_code"],
        reference_code=source["reference_code"],
        tokenizer=tokenizer,
        tokenizer_sha256=_sha_bytes(tokenizer_path.read_bytes()),
        seq_len=3072,
    )
    repair["original_rejection_evidence_sha256"] = \
        source["rejected_failure_evidence_sha256"]
    repair["reference_admission_evidence_sha256"] = \
        source["reference_admission_evidence_sha256"]
    _rewrite_case(tmp_path, path, manifest, values, "repairs")
    with pytest.raises(ValueError, match="reuses an Axis-B source group"):
        with matrix.load_validity_breadth_matrix(path, repo_root=tmp_path):
            pass


def test_axis_b_legacy_source_profile_cannot_enter_matrix(tmp_path):
    path, manifest, values, _catalog = _build(tmp_path)
    values["axis_b_generation"][0]["source_authority"][
        "source_binding_profile"] = "legacy-hand-list-v1"
    _rewrite_case(tmp_path, path, manifest, values, "axis_b_generation")
    with pytest.raises(ValueError, match="source authority profile is stale"):
        with matrix.load_validity_breadth_matrix(path, repo_root=tmp_path):
            pass


def test_axis_b_legacy_authority_schema_cannot_enter_matrix(tmp_path):
    path, manifest, values, _catalog = _build(tmp_path)
    values["axis_b_generation"][0]["source_authority"]["schema"] = \
        "validity-breadth-axis-b-authority-v1"
    _rewrite_case(tmp_path, path, manifest, values, "axis_b_generation")
    with pytest.raises(ValueError, match="source authority profile is stale"):
        with matrix.load_validity_breadth_matrix(path, repo_root=tmp_path):
            pass


def test_axis_b_stale_split_selector_cannot_enter_matrix(tmp_path):
    path, manifest, values, _catalog = _build(tmp_path)
    values["axis_b_generation"][0]["source_authority"][
        "split_selector_sha256"] = "0" * 64
    _rewrite_case(tmp_path, path, manifest, values, "axis_b_generation")
    with pytest.raises(ValueError, match="source authority profile is stale"):
        with matrix.load_validity_breadth_matrix(path, repo_root=tmp_path):
            pass


@pytest.mark.parametrize(
    "field",
    ["axis_b_manifest_validator_sha256", "holdout_validator_sha256"],
)
def test_axis_b_stale_transitive_validator_cannot_enter_matrix(tmp_path, field):
    path, manifest, values, _catalog = _build(tmp_path)
    values["axis_b_generation"][0]["source_authority"][field] = "0" * 64
    _rewrite_case(tmp_path, path, manifest, values, "axis_b_generation")
    with pytest.raises(ValueError, match="source authority profile is stale"):
        with matrix.load_validity_breadth_matrix(path, repo_root=tmp_path):
            pass


def test_axis_b_certificate_entry_cannot_be_reused(tmp_path):
    path, manifest, values, _catalog = _build(tmp_path)
    values["axis_b_generation"][1]["source_authority"][
        "certificate_entry_sha256"] = values["axis_b_generation"][0][
            "source_authority"]["certificate_entry_sha256"]
    _rewrite_case(tmp_path, path, manifest, values, "axis_b_generation")
    with pytest.raises(ValueError, match="reuses a certificate entry"):
        with matrix.load_validity_breadth_matrix(path, repo_root=tmp_path):
            pass


def test_repair_mutation_spans_bind_multiple_sites_and_missing_text_boundaries(
        tmp_path):
    path, manifest, values, _catalog = _build(tmp_path)
    source = values["axis_b_generation"][0]
    source["reference_code"] = "int f_0(int x) {\n    if (x < 0) return 0;\n    return x + 1;\n}"
    source["reference_code_sha256"] = _sha_text(source["reference_code"])
    source["rejected_code"] = "int f_0(int x) {\n    return x - 1;\n}"
    source["rejected_code_sha256"] = _sha_text(source["rejected_code"])
    repair = values["repairs"][0]
    repair["repair_prompt"] = (
        "Return a JSON diagnosis with defect_class and byte span, then repaired C.\n"
        + source["rejected_code"])
    repair["repair_prompt_sha256"] = _sha_text(repair["repair_prompt"])
    repair["mutation_spans"] = matrix.rejected_mutation_spans(
        source["rejected_code"], source["reference_code"])
    repair["reference_diff_sha256"] = matrix.reference_diff_sha256(
        source["rejected_code"], source["reference_code"])
    tokenizer_path = tmp_path / "model/tokenizer.json"
    tokenizer = matrix.ReasoningTokenizer.from_bytes(
        tokenizer_path.read_bytes(), source=str(tokenizer_path))
    repair["token_budget"] = matrix.repair_token_budget(
        prompt=repair["repair_prompt"],
        mode=repair["mode"],
        spans=repair["mutation_spans"],
        rejected_code=source["rejected_code"],
        reference_code=source["reference_code"],
        tokenizer=tokenizer,
        tokenizer_sha256=_sha_bytes(tokenizer_path.read_bytes()),
        seq_len=3072,
    )
    assert len(repair["mutation_spans"]) > 1
    assert any(
        span["start_byte"] == span["end_byte"]
        for span in repair["mutation_spans"])
    _rewrite_case(tmp_path, path, manifest, values, "axis_b_generation")
    _rewrite_case(tmp_path, path, manifest, values, "repairs")
    with matrix.load_validity_breadth_matrix(path, repo_root=tmp_path):
        pass


def test_training_strategy_catalog_is_independently_recomputed(tmp_path):
    path, manifest, _values, catalog = _build(tmp_path)
    catalog["fingerprints"] = ["f" * 64]
    binding = manifest["strategy"]["catalog"]
    digest = _write_json(tmp_path / binding["path"], catalog)
    binding["sha256"] = digest
    binding["byte_length"] = (tmp_path / binding["path"]).stat().st_size
    _rewrite_manifest(path, manifest)
    with pytest.raises(ValueError, match="does not match bound strict-C corpora"):
        with matrix.load_validity_breadth_matrix(path, repo_root=tmp_path):
            pass


def test_generation_case_order_is_hash_bound(tmp_path):
    path, manifest, _values, _catalog = _build(tmp_path)
    manifest["execution"]["generation_case_order_sha256"] = "f" * 64
    _rewrite_manifest(path, manifest)
    with pytest.raises(ValueError, match="generation case order digest"):
        with matrix.load_validity_breadth_matrix(path, repo_root=tmp_path):
            pass
