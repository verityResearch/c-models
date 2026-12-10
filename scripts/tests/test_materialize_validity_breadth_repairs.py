from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
GEM = ROOT / "gem_pipeline"
for path in (str(SCRIPTS), str(GEM), str(ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

import materialize_validity_breadth_repairs as repairs
import build_validity_breadth_axis_b_certificate as certificate_builder
import python_source_closure as source_closure
import validity_breadth_matrix as matrix
import axis_b_manifest


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _held_fixture():
    rows = []
    provenance = []
    for index in range(matrix.AXIS_B_ROWS):
        group = index % matrix.AXIS_B_GROUPS
        cycle = index // matrix.AXIS_B_GROUPS
        mode = matrix.FAILURE_MODES[(group + cycle) % len(matrix.FAILURE_MODES)]
        prompt = f"Implement int f_{group}(int x)."
        reference = f"int f_{group}(int x) {{ return x + {group + 1}; }}"
        rejected = f"int f_{group}(int x) {{ return x - {cycle + 1}; }}"
        rows.append({
            "prompt": prompt,
            "chosen": f"<think>valid</think>\n{reference}",
            "rejected": f"<think>invalid</think>\n{rejected}",
        })
        provenance.append({
            "topic": 50 + group,
            "idx": 0,
            "tier": group % 4,
            "mode": mode,
        })
    payload = b"".join(
        (json.dumps(row, sort_keys=True) + "\n").encode("utf-8") for row in rows)
    counts = dict(sorted(Counter(row["mode"] for row in provenance).items()))
    manifest = {
        "schema": "axis-b-phase5-holdout-v1",
        "output_sha256": _sha(payload),
        "pair_count": len(rows),
        "accepted_provenance": provenance,
        "derivation": {
            "kind": "axis_b_phase5_grouped_split_v1",
            "split": {
                "seed": 0,
                "holdout_rows": len(rows),
                "holdout_groups": matrix.AXIS_B_GROUPS,
                "holdout_mode_counts": counts,
            },
        },
    }
    return payload, manifest


def _candidate_rows():
    rows = []
    group_index = 0
    for mode in matrix.FAILURE_MODES:
        for sample in range(matrix.REPAIRS_PER_MODE + 1):
            reference = (
                f"int f_{group_index}(int x) {{ return x + {sample + 1}; }}")
            rejected = (
                f"int f_{group_index}(int x) {{ return x - {sample + 1}; }}")
            rows.append({
                "case_id": f"axis-{group_index:03d}",
                "mode": mode,
                "group_id": matrix.source_group_id(100 + group_index, 0, 0),
                "reference_code": reference,
                "rejected_code": rejected,
                "rejected_failure_evidence_sha256": "a" * 64,
                "reference_admission_evidence_sha256": "b" * 64,
            })
            group_index += 1
    return rows


def _repair_ready_parent_fixture():
    modes = matrix.FAILURE_MODES
    group_modes = []
    for group in range(36):
        primary = modes[group // matrix.REPAIRS_PER_MODE]
        group_modes.append((primary, modes[(modes.index(primary) + 1) % len(modes)]))
    group_modes.append(tuple(modes[:4]))
    for group in range(37, 42):
        start = group % len(modes)
        group_modes.append(tuple(modes[(start + offset) % len(modes)]
                                 for offset in range(3)))
    for group in range(42, 48):
        group_modes.append((modes[group - 42], modes[(group - 41) % len(modes)]))

    pairs = []
    provenance = []
    for group, selected_modes in enumerate(group_modes):
        for mode_index, mode in enumerate(selected_modes):
            reference = f"int f_{group}(int x) {{ return x + {group + 1}; }}"
            rejected = f"int f_{group}(int x) {{ return x - {mode_index + 1}; }}"
            pairs.append({
                "prompt": f"Implement int f_{group}(int x).",
                "chosen": f"<think>valid</think>\n{reference}",
                "rejected": f"<think>invalid</think>\n{rejected}",
            })
            provenance.append({
                "topic": 50 + group,
                "idx": 0,
                "tier": 0,
                "mode": mode,
            })
    return pairs, provenance


class _Tokenizer:
    has_native_think_tokens = True

    @staticmethod
    def encode(value):
        return value.split()


def _budget_kwargs():
    return {
        "tokenizer": _Tokenizer(),
        "tokenizer_sha256": "c" * 64,
        "seq_len": 3072,
    }


def _source_binding_fixture(root, topics):
    for relative in source_closure.axis_b_source_entry_paths(topics):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# closure fixture\n", encoding="utf-8")
    return source_closure.axis_b_source_bindings(root, topics)


def _write_native_tokenizer_fixture(path: Path):
    """Write a deterministic native-think tokenizer without runtime artifacts."""
    corpus = (
        "Implement int f_0(int x).",
        "<think>valid</think>\nint f_0(int x) { return x + 1; }",
        "<think>invalid</think>\nint f_0(int x) { return x - 1; }",
        "Return a JSON diagnosis with defect_class and byte span, then repaired C.",
        '{"defect_class":"off_by_one","start_byte":0,"end_byte":1}',
    )
    repairs.ReasoningTokenizer.train(corpus, vocab_size=512).save(path)


def test_audit_recomputes_exact_group_mode_and_span_facts():
    payload, manifest = _held_fixture()
    audit = repairs.audit_holdout(payload, manifest)
    assert audit["rows"] == matrix.AXIS_B_ROWS
    assert audit["groups"] == matrix.AXIS_B_GROUPS
    assert set(audit["mode_counts"]) == set(matrix.FAILURE_MODES)
    assert audit["structurally_selectable"] is True
    assert audit["authority_ready"] is False
    assert sum(
        sum(histogram.values())
        for histogram in audit["span_count_histograms"].values()
    ) == matrix.AXIS_B_ROWS


def test_audit_rejects_stale_pair_digest():
    payload, manifest = _held_fixture()
    manifest["output_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="output binding is stale"):
        repairs.audit_holdout(payload, manifest)


def test_publication_rejects_legacy_non_repair_ready_split():
    payload, manifest = _held_fixture()
    with pytest.raises(ValueError, match="repair-ready v2"):
        repairs._holdout_rows(
            payload, manifest, require_repair_ready=True)


def test_selector_balances_modes_and_uses_36_distinct_groups():
    selected = repairs._select_repair_sources(
        _candidate_rows(), **_budget_kwargs())
    assert len(selected) == matrix.REPAIR_ROWS
    assert len({row["group_id"] for row in selected}) == matrix.REPAIR_ROWS
    assert Counter(row["mode"] for row in selected) == {
        mode: matrix.REPAIRS_PER_MODE for mode in matrix.FAILURE_MODES
    }


def test_selector_rejects_cases_without_reference_repair_context_budget():
    with pytest.raises(ValueError, match="cannot supply 36"):
        repairs._select_repair_sources(
            _candidate_rows(), tokenizer=_Tokenizer(),
            tokenizer_sha256="c" * 64, seq_len=5)


def test_repair_rows_bind_canonical_multi_span_contract():
    rows = _candidate_rows()
    for index in range(matrix.REPAIRS_PER_MODE + 1):
        rows[index]["reference_code"] = (
            f"int f_{index}(int x) {{\n    if (x < 0) return 0;\n"
            "    return x + 1;\n}")
        rows[index]["rejected_code"] = (
            f"int f_{index}(int x) {{\n    return x - 1;\n}}")
    output = repairs._repair_rows(rows, **_budget_kwargs())
    assert len(output) == matrix.REPAIR_ROWS
    assert all(row["mutation_span_profile"] == matrix.MUTATION_SPAN_PROFILE
               for row in output)
    assert all(row["diagnosis_contract_sha256"] ==
               repairs.DIAGNOSIS_CONTRACT_SHA256 for row in output)
    assert all(row["token_budget"]["fits_with_reasoning_headroom"] is True
               for row in output)
    multi = next(row for row in output
                 if row["mode"] == matrix.FAILURE_MODES[0])
    assert len(multi["mutation_spans"]) > 1
    source = next(row for row in rows
                  if row["case_id"] == multi["source_case_id"])
    assert multi["repair_prompt"].count(source["rejected_code"]) == 1


def test_repair_rows_preserve_declared_case_identity_and_order():
    rows = _candidate_rows()
    selected = repairs._select_repair_sources(rows, **_budget_kwargs())
    declared = [str(row["case_id"]) for row in reversed(selected)]
    output = repairs._repair_rows(
        rows, selected_case_ids=declared, **_budget_kwargs())
    assert [row["source_case_id"] for row in output] == declared


@pytest.mark.parametrize("mutation", ["duplicate", "missing"])
def test_repair_rows_reject_invalid_declared_case_identity(mutation):
    rows = _candidate_rows()
    declared = [
        str(row["case_id"])
        for row in repairs._select_repair_sources(rows, **_budget_kwargs())
    ]
    if mutation == "duplicate":
        declared[-1] = declared[0]
        match = "exactly 36 unique"
    else:
        declared[-1] = "axis-does-not-exist"
        match = "absent from Axis-B"
    with pytest.raises(ValueError, match=match):
        repairs._repair_rows(
            rows, selected_case_ids=declared, **_budget_kwargs())


def test_parent_source_profile_must_be_current_before_publication():
    with pytest.raises(ValueError, match="profile is stale"):
        repairs._validate_source_bindings({
            "scope": {"tasks": [[103, 0, 0]], "task_count": 1},
            "accepted_provenance": [
                {"topic": 103, "idx": 0, "tier": 0, "mode": "off_by_one"},
            ],
            "source_bindings": {
                "profile": "legacy-hand-list-v1",
                "files": {"scripts/example.py": "a" * 64},
                "aggregate_sha256": "b" * 64,
            },
        })


def test_certificate_implementation_binding_rejects_stale_matrix():
    current = {
        field: hashlib.sha256(path.read_bytes()).hexdigest()
        for field, path in repairs._certificate_implementation_paths().items()
    }
    certificate = {"implementation": dict(current)}
    certificate["implementation"]["matrix_validator_sha256"] = "0" * 64

    with pytest.raises(ValueError, match="implementation binding is stale"):
        repairs._validate_certificate_implementation(certificate, current)


def test_certificate_implementation_binding_includes_axis_b_manifest_validator():
    paths = repairs._certificate_implementation_paths()
    validator_path = paths["axis_b_manifest_validator_sha256"]
    assert validator_path == Path(axis_b_manifest.__file__).absolute()
    assert paths["holdout_validator_sha256"] == \
        Path(repairs.holdout.__file__).absolute()
    current = {
        field: hashlib.sha256(path.read_bytes()).hexdigest()
        for field, path in paths.items()
    }
    certificate = {"implementation": dict(current)}
    certificate["implementation"]["axis_b_manifest_validator_sha256"] = \
        "0" * 64
    with pytest.raises(ValueError, match="implementation binding is stale"):
        repairs._validate_certificate_implementation(certificate, current)


def test_publication_never_replaces_an_existing_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(repairs, "ROOT", tmp_path)
    output = tmp_path / "published"
    output.mkdir()
    marker = output / "owner-data"
    marker.write_text("keep\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="already exists"):
        repairs._publish_directory(output, {"manifest.json": {"schema": "test"}})
    assert marker.read_text(encoding="utf-8") == "keep\n"


def test_materialize_requires_and_binds_fresh_two_sided_certificate(
        tmp_path, monkeypatch):
    monkeypatch.setattr(repairs, "ROOT", tmp_path)
    parent_rows, parent_provenance = _repair_ready_parent_fixture()
    source_bindings = _source_binding_fixture(
        tmp_path, {int(row["topic"]) for row in parent_provenance})
    tokenizer_path = tmp_path / "tokenizer.json"
    _write_native_tokenizer_fixture(tokenizer_path)
    tokenizer_sha = _sha(tokenizer_path.read_bytes())
    token_budget = {
        "tokenizer": "tokenizer.json",
        "tokenizer_sha256": tokenizer_sha,
        "counting": "ReasoningTokenizer.encode(prompt)+encode(response)",
        "seq_len": 3072,
        "headroom": 32,
        "max_tokens": 3040,
        "max_accepted_tokens": 1000,
    }
    repair_tokenizer = repairs.ReasoningTokenizer.from_bytes(
        tokenizer_path.read_bytes(), source=tokenizer_path)
    repair_ready_split = repairs.select_repair_ready_grouped_holdout(
        parent_rows,
        parent_provenance,
        tokenizer=repair_tokenizer,
        tokenizer_sha256=tokenizer_sha,
        seq_len=3072,
        fraction=0.2,
        seed=0,
    )
    held_raw_rows = [
        parent_rows[index] for index in repair_ready_split["holdout_indices"]]
    held_provenance = [
        parent_provenance[index]
        for index in repair_ready_split["holdout_indices"]]
    payload = b"".join(
        (json.dumps(row, sort_keys=True) + "\n").encode("utf-8")
        for row in held_raw_rows)
    parent_payload = b"".join(
        (json.dumps(row, sort_keys=True) + "\n").encode("utf-8")
        for row in parent_rows)
    held_manifest = {
        "schema": "axis-b-phase5-holdout-v1",
        "output_sha256": _sha(payload),
        "pair_count": len(held_raw_rows),
        "accepted_provenance": held_provenance,
        "token_budget_binding": token_budget,
        "derivation": {
            "kind": "axis_b_phase5_grouped_split_v2",
            "split": repair_ready_split,
        },
    }

    parent_output = tmp_path / "parent.jsonl"
    parent_output.write_bytes(parent_payload)
    parent_manifest_path = tmp_path / "parent.manifest.json"
    parent_tasks = sorted({
        (int(row["topic"]), int(row["idx"]), int(row["tier"]))
        for row in parent_provenance
    })
    reference_evidence = [{
        "topic": topic,
        "idx": sample_index,
        "tier": tier,
        "quad_sha256": hashlib.sha256(
            f"quad:{topic}:{sample_index}:{tier}".encode()).hexdigest(),
        "admission_result_sha256": hashlib.sha256(
            f"admission:{topic}:{sample_index}:{tier}".encode()).hexdigest(),
        "verification_sha256": hashlib.sha256(
            f"verification:{topic}:{sample_index}:{tier}".encode()).hexdigest(),
        "admitted": True,
        "verification_success": True,
    } for topic, sample_index, tier in parent_tasks]
    verifier = {
        "container_mode": True,
        "host_execution": False,
        "docker_image_digest": "sha256:" + "1" * 64,
        "gcc_major": 13,
        "c_standard": "c11",
        "compile_flags": list(axis_b_manifest.REQUIRED_GCC_FLAGS),
        "sanitizers": list(axis_b_manifest.REQUIRED_SANITIZERS),
        "bound_execution_checks": True,
    }
    parent_manifest = {
        "schema_version": axis_b_manifest.MANIFEST_SCHEMA_VERSION,
        "admission": dict(axis_b_manifest.ADMISSION_CONTRACT),
        "generator_skips": {},
        "output_sha256": _sha(parent_payload),
        "pair_count": len(parent_rows),
        "positive_sample_count": len(parent_tasks),
        "scope": {
            "tasks": [list(task) for task in parent_tasks],
            "task_count": len(parent_tasks),
        },
        "reference_admission": axis_b_manifest.build_reference_admission_binding(
            reference_evidence, verifier),
        "reference_reconciliation": {
            "profile": axis_b_manifest.REFERENCE_RECONCILIATION_PROFILE,
            "max_rounds": 1,
            "serial": True,
            "initial_failure_count": 0,
            "reconciled_count": 0,
            "entries": [],
            "evidence_sha256": axis_b_manifest.canonical_sha256([]),
        },
        "accepted_provenance": parent_provenance,
        "token_budget_binding": token_budget,
        "source_bindings": source_bindings,
    }
    parent_manifest_path.write_text(
        json.dumps(parent_manifest, sort_keys=True) + "\n", encoding="utf-8")
    parent_manifest_sha = _sha(parent_manifest_path.read_bytes())
    held_manifest["derivation"].update({
        "parent_manifest_sha256": parent_manifest_sha,
        "parent_output_sha256": _sha(parent_payload),
    })
    held_path = tmp_path / "holdout.jsonl"
    held_path.write_bytes(payload)
    held_manifest_path = tmp_path / "holdout.manifest.json"
    held_manifest_path.write_text(
        json.dumps(held_manifest, sort_keys=True) + "\n", encoding="utf-8")

    certificate_implementation = {
        field: _sha(path.read_bytes())
        for field, path in repairs._certificate_implementation_paths().items()
    }
    certificate_verifier = {
        "container_mode": True,
        "host_execution": False,
        "docker_image_digest": "sha256:" + "1" * 64,
        "gcc_major": 13,
        "c_standard": "c11",
        "compile_flags": list(matrix.REQUIRED_GCC_FLAGS),
        "sanitizers": ["address", "undefined"],
        "bound_execution_checks": True,
    }
    held_rows = repairs._holdout_rows(payload, held_manifest)
    quads = {}
    for row in held_rows:
        provenance = row["provenance"]
        group = (provenance["topic"], provenance["idx"], provenance["tier"])
        function_index = provenance["topic"] - 50
        quad = {
            "instruction": row["prompt"],
            "code": row["reference_code"],
            "testbench": (
                f"int main(void) {{ return f_{function_index}(0) != "
                f"{function_index + 1}; }}"),
        }
        quads[group] = quad
    precommit = repairs._certification_precommit(held_rows, quads)
    reconciliation_policy = repairs._certification_reconciliation_policy(
        precommit["aggregate_sha256"])
    certification_context = repairs._certification_context(
        parent_output_sha256=_sha(parent_payload),
        parent_manifest_sha256=parent_manifest_sha,
        holdout_sha256=_sha(payload),
        holdout_manifest_sha256=_sha(held_manifest_path.read_bytes()),
        implementation=certificate_implementation,
        verifier=certificate_verifier,
        reconciliation_policy=reconciliation_policy,
    )
    certification_context_sha256 = matrix._holdout._canonical_sha256(
        certification_context)
    reference_codes = {str(row["reference_code"]) for row in held_rows}

    def fixture_admission(_verifier, quad, *, require_citation):
        assert require_citation is False
        admitted = str(quad["code"]) in reference_codes
        value = {
            "admitted": admitted,
            "verification": {
                "success": admitted,
                "failure_kind": (
                    None if admitted else repairs.CONCLUSIVE_REPAIR_FAILURE_KIND),
                "execution_attempted": True,
                "layers": {
                    "static_analysis": True,
                    "compilation": True,
                    "execution": admitted,
                    "fuzzing": None,
                },
                    "errors": [] if admitted else [
                        "Runtime Error: hidden testbench rejected candidate"],
                    "_completion_nonce": "1" * 32,
                    "_binding_proof_binary":
                        "/tmp/cmodels-test/binding_solution",
                    "_binding_completion_nonce": "2" * 32,
                },
            "reasoning": None,
            "adequacy": None,
            "discrimination": None,
        }
        if admitted:
            value.update({
                "reasoning": {
                    "passed": True, "errors": [], "citations": []},
                "adequacy": {"passed": True, "errors": []},
                "discrimination": {
                    "discriminates": True,
                    "conclusive": True,
                    "errors": [],
                },
                "discrimination_strength": 0,
            })
        return value

    entries, infrastructure_reconciliation = certificate_builder._certify_rows(
        held_rows,
        quads,
        certification_context_sha256=certification_context_sha256,
        verifier_factory=object,
        admission_fn=fixture_admission,
        workers=4,
        precommit=precommit,
    )
    certificate = {
        "schema": repairs.CERTIFICATE_SCHEMA,
        "holdout_sha256": _sha(payload),
        "holdout_manifest_sha256": _sha(held_manifest_path.read_bytes()),
        "parent_output_sha256": _sha(parent_payload),
        "parent_manifest_sha256": parent_manifest_sha,
        "implementation": certificate_implementation,
        "verifier": certificate_verifier,
        "certification_context": certification_context,
        "certification_context_sha256": certification_context_sha256,
        "infrastructure_reconciliation": infrastructure_reconciliation,
        "entries": entries,
    }
    certificate_path = tmp_path / "certificate.json"
    certificate_path.write_text(
        json.dumps(certificate, sort_keys=True) + "\n", encoding="utf-8")
    output = tmp_path / "published"
    result = repairs.materialize(
        holdout_path=held_path,
        holdout_manifest_path=held_manifest_path,
        parent_output_path=parent_output,
        parent_manifest_path=parent_manifest_path,
        certificate_path=certificate_path,
        output_dir=output,
        reconstruct=lambda group: quads[group],
    )
    assert result["axis_b_generation"]["row_count"] == matrix.AXIS_B_ROWS
    valid_certificate = json.loads(json.dumps(certificate))
    assert result["repairs"]["row_count"] == matrix.REPAIR_ROWS
    assert result["repairs"]["group_count"] == matrix.REPAIR_ROWS
    assert result["source"]["source_binding_profile"] == \
        repairs.SOURCE_BINDING_PROFILE
    published_repairs = json.loads(
        (output / "repairs.json").read_text(encoding="utf-8"))
    assert [row["source_case_id"] for row in published_repairs] == \
        repair_ready_split["repair_selection"]["selected_case_ids"]
    assert {path.name for path in output.iterdir()} == {
        "axis_b_generation.json", "repairs.json", "manifest.json"}

    stale_v3_certificate = json.loads(json.dumps(valid_certificate))
    stale_v3_certificate["schema"] = "validity-breadth-axis-b-certificate-v3"
    stale_v3_path = tmp_path / "stale-v3.certificate.json"
    stale_v3_path.write_text(
        json.dumps(stale_v3_certificate, sort_keys=True) + "\n",
        encoding="utf-8")
    with pytest.raises(ValueError, match="source binding is stale"):
        repairs.materialize(
            holdout_path=held_path,
            holdout_manifest_path=held_manifest_path,
            parent_output_path=parent_output,
            parent_manifest_path=parent_manifest_path,
            certificate_path=stale_v3_path,
            output_dir=tmp_path / "must-not-publish-stale-v3",
            reconstruct=lambda group: quads[group],
        )
    assert not (tmp_path / "must-not-publish-stale-v3").exists()

    stale_context_certificate = json.loads(json.dumps(valid_certificate))
    stale_context_certificate["certification_context"]["schema"] = \
        "validity-breadth-axis-b-certification-context-v1"
    stale_context_certificate["certification_context_sha256"] = \
        matrix._holdout._canonical_sha256(
            stale_context_certificate["certification_context"])
    stale_context_path = tmp_path / "stale-context-v1.certificate.json"
    stale_context_path.write_text(
        json.dumps(stale_context_certificate, sort_keys=True) + "\n",
        encoding="utf-8")
    with pytest.raises(ValueError, match="context binding is stale"):
        repairs.materialize(
            holdout_path=held_path,
            holdout_manifest_path=held_manifest_path,
            parent_output_path=parent_output,
            parent_manifest_path=parent_manifest_path,
            certificate_path=stale_context_path,
            output_dir=tmp_path / "must-not-publish-stale-context",
            reconstruct=lambda group: quads[group],
        )
    assert not (tmp_path / "must-not-publish-stale-context").exists()

    top_level_restamp = json.loads(json.dumps(valid_certificate))
    for entry in top_level_restamp["entries"]:
        entry.pop("certification_context_sha256")
        for surface in (
                "oracle", "reference_admission", "rejected_verification"):
            evidence = entry[surface]["evidence"]
            evidence.pop("certification_context_sha256")
            entry[surface]["evidence_sha256"] = \
                matrix._holdout._canonical_sha256(evidence)
    top_level_restamp_path = tmp_path / "top-level-restamp.certificate.json"
    top_level_restamp_path.write_text(
        json.dumps(top_level_restamp, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="certification context"):
        repairs.materialize(
            holdout_path=held_path,
            holdout_manifest_path=held_manifest_path,
            parent_output_path=parent_output,
            parent_manifest_path=parent_manifest_path,
            certificate_path=top_level_restamp_path,
            output_dir=tmp_path / "must-not-publish-top-level-restamp",
            reconstruct=lambda group: quads[group],
        )
    assert not (tmp_path / "must-not-publish-top-level-restamp").exists()

    bad_typed_manifest = json.loads(json.dumps(held_manifest))
    bad_typed_manifest["derivation"]["split"]["seed"] = False
    bad_typed_manifest_path = tmp_path / "bad-typed.manifest.json"
    bad_typed_manifest_path.write_text(
        json.dumps(bad_typed_manifest, sort_keys=True) + "\n", encoding="utf-8")
    bad_typed_certificate = json.loads(json.dumps(certificate))
    bad_typed_certificate["holdout_manifest_sha256"] = _sha(
        bad_typed_manifest_path.read_bytes())
    bad_typed_certificate_path = tmp_path / "bad-typed.certificate.json"
    bad_typed_certificate_path.write_text(
        json.dumps(bad_typed_certificate, sort_keys=True) + "\n",
        encoding="utf-8")
    with pytest.raises(ValueError, match="parent selection is stale"):
        repairs.materialize(
            holdout_path=held_path,
            holdout_manifest_path=bad_typed_manifest_path,
            parent_output_path=parent_output,
            parent_manifest_path=parent_manifest_path,
            certificate_path=bad_typed_certificate_path,
            output_dir=tmp_path / "must-not-publish-type-confusion",
            reconstruct=lambda group: quads[group],
        )
    assert not (tmp_path / "must-not-publish-type-confusion").exists()

    skipped_frontier_manifest = json.loads(json.dumps(held_manifest))
    skipped_selection = skipped_frontier_manifest["derivation"]["split"][
        "repair_selection"]
    skipped_selection["churn_proved_minimum"] += 1
    skipped_selection["added_groups"] += 1
    skipped_selection["retained_baseline_groups"] -= 1
    skipped_selection["removed_groups"] += 1
    with pytest.raises(ValueError, match="churn accounting is stale"):
        repairs._holdout_rows(
            payload, skipped_frontier_manifest, require_repair_ready=True)

    coherent_forgery = json.loads(json.dumps(held_manifest))
    forged_selection = coherent_forgery["derivation"]["split"][
        "repair_selection"]
    initial_churn = forged_selection["churn_initial_lower_bound"]
    forged_minimum = forged_selection["churn_proved_minimum"] + 1
    forged_selection["churn_proved_minimum"] = forged_minimum
    forged_selection["infeasible_churn_levels"] = list(range(
        initial_churn, forged_minimum))
    forged_selection["added_groups"] = forged_minimum
    forged_selection["retained_baseline_groups"] = \
        matrix.AXIS_B_GROUPS - forged_minimum
    forged_selection["removed_groups"] = \
        forged_selection["baseline_holdout_groups"] - \
        forged_selection["retained_baseline_groups"]
    coherent_forgery_path = tmp_path / "coherent-churn-forgery.manifest.json"
    coherent_forgery_path.write_text(
        json.dumps(coherent_forgery, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="parent selection is stale"):
        repairs.materialize(
            holdout_path=held_path,
            holdout_manifest_path=coherent_forgery_path,
            parent_output_path=parent_output,
            parent_manifest_path=parent_manifest_path,
            certificate_path=certificate_path,
            output_dir=tmp_path / "must-not-publish-coherent-churn-forgery",
            reconstruct=lambda group: quads[group],
        )
    assert not (tmp_path / "must-not-publish-coherent-churn-forgery").exists()

    stale_preference_manifest = json.loads(json.dumps(held_manifest))
    stale_preference_manifest["derivation"]["split"]["repair_selection"][
        "preference_contract"] = \
        "proved-minimum-v1-baseline-group-churn-v1"
    with pytest.raises(ValueError, match="selection binding is stale"):
        repairs._holdout_rows(
            payload, stale_preference_manifest, require_repair_ready=True)

    bad_projection = json.loads(json.dumps(held_manifest))
    held_indices = bad_projection["derivation"]["split"]["holdout_indices"]
    held_indices[0], held_indices[1] = held_indices[1], held_indices[0]
    bad_projection_path = tmp_path / "bad-projection.manifest.json"
    bad_projection_path.write_text(
        json.dumps(bad_projection, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="exact bound parent projection"):
        repairs.materialize(
            holdout_path=held_path,
            holdout_manifest_path=bad_projection_path,
            parent_output_path=parent_output,
            parent_manifest_path=parent_manifest_path,
            certificate_path=certificate_path,
            output_dir=tmp_path / "must-not-publish-projection",
            reconstruct=lambda group: quads[group],
        )
    assert not (tmp_path / "must-not-publish-projection").exists()

    implementation_dir = tmp_path / "implementation-snapshots"
    implementation_dir.mkdir()
    implementation_paths = {}
    for field, source_path in repairs._implementation_paths().items():
        copied_path = implementation_dir / f"{field}.py"
        copied_path.write_bytes(source_path.read_bytes())
        implementation_paths[field] = copied_path
    mutated = False

    def mutate_selector_during_reconstruction(group):
        nonlocal mutated
        if not mutated:
            mutated = True
            implementation_paths["split_selector_sha256"].write_bytes(
                implementation_paths["split_selector_sha256"].read_bytes()
                + b"\n# concurrent mutation\n")
        return quads[group]

    with monkeypatch.context() as implementation_patch:
        implementation_patch.setattr(
            repairs, "_implementation_paths", lambda: implementation_paths)
        with pytest.raises(ValueError, match="changed during immutable"):
            repairs.materialize(
                holdout_path=held_path,
                holdout_manifest_path=held_manifest_path,
                parent_output_path=parent_output,
                parent_manifest_path=parent_manifest_path,
                certificate_path=certificate_path,
                output_dir=tmp_path / "must-not-publish-implementation-race",
                reconstruct=mutate_selector_during_reconstruction,
            )
    assert not (tmp_path / "must-not-publish-implementation-race").exists()

    certificate["entries"][0]["rejected_verification"]["evidence"][
        "verification"]["success"] = True
    bad_certificate = tmp_path / "bad-certificate.json"
    bad_certificate.write_text(
        json.dumps(certificate, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="evidence digest is stale"):
        repairs.materialize(
            holdout_path=held_path,
            holdout_manifest_path=held_manifest_path,
            parent_output_path=parent_output,
            parent_manifest_path=parent_manifest_path,
            certificate_path=bad_certificate,
            output_dir=tmp_path / "must-not-publish",
            reconstruct=lambda group: quads[group],
        )
    assert not (tmp_path / "must-not-publish").exists()

    infrastructure_certificate = json.loads(json.dumps(valid_certificate))
    rejected_entry = infrastructure_certificate["entries"][0][
        "rejected_verification"]
    rejected_entry["failure_kind"] = "sandbox_infrastructure_error"
    rejected_entry["evidence"]["verification"].update(
        success=False, failure_kind="sandbox_infrastructure_error")
    rejected_entry["evidence"]["verification_sha256"] = \
        matrix._holdout._canonical_sha256(
            rejected_entry["evidence"]["verification"])
    rejected_entry["evidence_sha256"] = matrix._holdout._canonical_sha256(
        rejected_entry["evidence"])
    infrastructure_path = tmp_path / "infrastructure-certificate.json"
    infrastructure_path.write_text(
        json.dumps(infrastructure_certificate, sort_keys=True) + "\n",
        encoding="utf-8")
    with pytest.raises(ValueError, match="lacks fresh failure evidence"):
        repairs.materialize(
            holdout_path=held_path,
            holdout_manifest_path=held_manifest_path,
            parent_output_path=parent_output,
            parent_manifest_path=parent_manifest_path,
            certificate_path=infrastructure_path,
            output_dir=tmp_path / "must-not-publish-infrastructure",
            reconstruct=lambda group: quads[group],
        )
    assert not (tmp_path / "must-not-publish-infrastructure").exists()

    incomplete_certificate = json.loads(json.dumps(valid_certificate))
    incomplete_entry = incomplete_certificate["entries"][0][
        "rejected_verification"]
    incomplete_entry["failure_kind"] = "testbench_incomplete"
    incomplete_entry["evidence"]["verification"]["failure_kind"] = \
        "testbench_incomplete"
    incomplete_entry["evidence"]["verification_sha256"] = \
        matrix._holdout._canonical_sha256(
            incomplete_entry["evidence"]["verification"])
    incomplete_entry["evidence_sha256"] = matrix._holdout._canonical_sha256(
        incomplete_entry["evidence"])
    incomplete_path = tmp_path / "incomplete-certificate.json"
    incomplete_path.write_text(
        json.dumps(incomplete_certificate, sort_keys=True) + "\n",
        encoding="utf-8")
    with pytest.raises(ValueError, match="lacks fresh failure evidence"):
        repairs.materialize(
            holdout_path=held_path,
            holdout_manifest_path=held_manifest_path,
            parent_output_path=parent_output,
            parent_manifest_path=parent_manifest_path,
            certificate_path=incomplete_path,
            output_dir=tmp_path / "must-not-publish-incomplete",
            reconstruct=lambda group: quads[group],
        )
    assert not (tmp_path / "must-not-publish-incomplete").exists()

    header_only_certificate = json.loads(json.dumps(valid_certificate))
    admission_entry = header_only_certificate["entries"][0][
        "reference_admission"]
    admission_entry["evidence"]["verification"]["execution_attempted"] = False
    admission_entry["evidence"]["verification_sha256"] = \
        matrix._holdout._canonical_sha256(
            admission_entry["evidence"]["verification"])
    admission_entry["evidence_sha256"] = matrix._holdout._canonical_sha256(
        admission_entry["evidence"])
    header_only_path = tmp_path / "header-only-certificate.json"
    header_only_path.write_text(
        json.dumps(header_only_certificate, sort_keys=True) + "\n",
        encoding="utf-8")
    with pytest.raises(ValueError, match="reference was not freshly admitted"):
        repairs.materialize(
            holdout_path=held_path,
            holdout_manifest_path=held_manifest_path,
            parent_output_path=parent_output,
            parent_manifest_path=parent_manifest_path,
            certificate_path=header_only_path,
            output_dir=tmp_path / "must-not-publish-header-only",
            reconstruct=lambda group: quads[group],
        )
    assert not (tmp_path / "must-not-publish-header-only").exists()
