"""Fail-closed contract tests for the external Strict-C diagnostic packet."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

import external_strict_c_benchmark as external


def _upstream() -> dict[str, str]:
    return {
        "repository": "https://github.com/openai/human-eval",
        "revision": "6d43fb980f9fee3c892a914eda09951f772ad10d",
        "archive_path": "data/HumanEval.jsonl.gz",
        "archive_sha256": (
            "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"
        ),
        "license_spdx": "MIT",
        "license_sha256": (
            "bcba3de214851cce46ed5af42d6698044616eeace887c3231bc7a20474ab639e"
        ),
    }


def _source_rows() -> list[dict[str, str]]:
    return [
        {
            "task_id": task_id,
            "prompt": f"def upstream_{index}(value: int) -> bool:\n    pass\n",
            "entry_point": f"upstream_{index}",
            "canonical_solution": "    return value % 2 == 0\n",
            "test": (
                "def check(candidate):\n"
                f"    assert candidate({index}) == {index % 2 == 0}\n"
                f"    assert not candidate({index + 1})\n"
            ),
        }
        for index, task_id in enumerate(external.EXPECTED_TASK_IDS)
    ]


def _source_payload() -> dict[str, object]:
    return {
        "schema_version": 1,
        "kind": "humaneval_source_projection",
        "upstream": _upstream(),
        "rows": _source_rows(),
    }


def _translations() -> dict[str, object]:
    cases = []
    for index, task_id in enumerate(external.EXPECTED_TASK_IDS):
        function = f"he_fixture_{index}"
        task_number = int(task_id.split("/")[1])
        cases.append({
            "case_id": f"external-humaneval-{task_number:03d}-fixture",
            "upstream_task_id": task_id,
            "family": f"family-{index // 2}",
            "adapter": "scalar_bool",
            "function": function,
            "prototype": f"bool {function}(int value);",
            "instruction": (
                f"Implement bool {function}(int value): return whether value is even."
            ),
            "reference_code": (
                "#include <stdbool.h>\n"
                f"bool {function}(int value) {{ return value % 2 == 0; }}\n"
            ),
            "known_bad_code": (
                "#include <stdbool.h>\n"
                f"bool {function}(int value) {{ (void)value; return false; }}\n"
            ),
        })
    return {
        "schema_version": 1,
        "kind": "humaneval_strict_c_translations",
        "benchmark_id": "humaneval-strict-c-v1",
        "translation_policy": "human-eval-python-assert-to-strict-c-v1",
        "upstream": _upstream(),
        "cases": cases,
    }


def _snapshot(path: str, payload: bytes) -> dict[str, object]:
    return {
        "path": path,
        "byte_length": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _license_bytes() -> bytes:
    repo_root = Path(__file__).resolve().parents[2]
    return (repo_root
            / "docs/reports/external_strict_c_benchmark_20260818"
            / "HUMANEVAL_LICENSE.md").read_bytes()


def _training() -> tuple[list[dict[str, str]], dict[str, object]]:
    records = [{
        "instruction": "Implement an unrelated bounded checksum.",
        "response": "int f_1(int x) { return x + 3; }",
    }]
    payload = (json.dumps(records[0], separators=(",", ":")) + "\n").encode()
    descriptor = {
        "sha256": hashlib.sha256(payload).hexdigest(),
        "byte_length": len(payload),
        "row_count": 1,
    }
    return records, descriptor


def _admit(_verifier, quad, require_citation=False):
    assert require_citation is False
    assert quad["testbench"].count("upstream-vector") == 2
    return {"admitted": True, "verification": {"success": True}}


def _reject_bad(_verifier, _code, _testbench):
    return {
        "success": False,
        "failure_kind": "testbench_rejection",
        "errors": ["known-bad assertion failed"],
    }


def _build_certificate():
    source = _source_payload()
    translations = _translations()
    source_bytes = external.canonical_json_bytes(source)
    translations_bytes = external.canonical_json_bytes(translations)
    license_bytes = _license_bytes()
    training, descriptor = _training()
    return external.build_certificate(
        source,
        translations,
        verifier=object(),
        training_corpora=[(training, descriptor)],
        source_snapshot=_snapshot("source.json", source_bytes),
        translations_snapshot=_snapshot("translations.json", translations_bytes),
        license_snapshot=_snapshot("LICENSE.md", license_bytes),
        admission_fn=_admit,
        verification_fn=_reject_bad,
    )


def test_closed_ast_vector_extractor_handles_supported_assertions():
    vectors = external.extract_upstream_vectors(
        "def check(candidate):\n"
        "    assert candidate(3, -2) == 1 + 2\n"
        "    assert candidate([1, 2])\n"
        "    assert not candidate((4, 5))\n"
    )

    assert vectors == [
        {"args": [3, -2], "expected": 3},
        {"args": [[1, 2]], "expected": True},
        {"args": [[4, 5]], "expected": False},
    ]


@pytest.mark.parametrize(
    "source,match",
    [
        ("def check(candidate):\n    assert candidate(x) == 1\n", "unsupported"),
        ("def check(candidate):\n    assert candidate(1) < 2\n", "candidate assertion"),
        ("def nope(candidate):\n    pass\n", "exactly one check"),
    ],
)
def test_vector_extractor_rejects_unbound_python(source, match):
    with pytest.raises(ValueError, match=match):
        external.extract_upstream_vectors(source)


def test_translation_replay_is_deterministic_and_complete():
    cases = external.materialize_cases(_source_payload(), _translations())

    assert len(cases) == 16
    assert len({case["case_id"] for case in cases}) == 16
    assert {case["family"] for case in cases} == {
        f"family-{index}" for index in range(8)
    }
    for case in cases:
        vectors = case["source_vectors"]
        assert len(vectors) == 2
        assert case["quadruplet"]["reasoning"] == external.REFERENCE_REASONING
        assert case["quadruplet"]["testbench"].count("upstream-vector") == 2
        assert case["quadruplet"]["testbench"].endswith("    return 0;\n}\n")


@pytest.mark.parametrize(
    "mutation,match",
    [
        (lambda source, translations: translations["cases"].pop(), "exactly 16"),
        (lambda source, translations: translations["cases"][1].update(
            {"case_id": translations["cases"][0]["case_id"]}), "duplicate case"),
        (lambda source, translations: translations["cases"][0].update(
            {"adapter": "python"}), "unsupported adapter"),
        (lambda source, translations: source["rows"].pop(), "task join"),
        (lambda source, translations: translations["cases"][0].update(
            {"family": "ninth-family"}), "eight balanced families"),
    ],
)
def test_translation_replay_rejects_partial_or_ambiguous_inputs(mutation, match):
    source = _source_payload()
    translations = _translations()
    mutation(source, translations)

    with pytest.raises(ValueError, match=match):
        external.materialize_cases(source, translations)


@pytest.mark.parametrize("overlap_kind", ["instruction", "task_id", "symbol", "code"])
def test_training_scan_rejects_exact_external_contamination(overlap_kind):
    cases = external.materialize_cases(_source_payload(), _translations())
    first = cases[0]
    value = {
        "instruction": first["quadruplet"]["instruction"],
        "task_id": first["upstream_task_id"],
        "symbol": first["function"],
        "code": first["quadruplet"]["code"],
    }[overlap_kind]

    with pytest.raises(ValueError, match="training contamination"):
        external.scan_training_records(cases, [{"response": f"prefix {value} suffix"}])


def test_certificate_binds_all_external_evidence_without_authority():
    certificate = _build_certificate()

    assert certificate["case_count"] == 16
    assert certificate["diagnostic_only"] is True
    assert certificate["promotion_authority"] is False
    assert certificate["model_visible_fields"] == ["instruction"]
    assert len(certificate["entries"]) == 16
    assert certificate["family_counts"] == {
        f"family-{index}": 2 for index in range(8)
    }
    assert certificate["entries"][0]["source_vector_count"] == 2
    assert certificate["entries"][0]["reference_admission"]["admitted"] is True
    assert certificate["entries"][0]["negative_control"]["failure_kind"] == \
        "testbench_rejection"


def test_certificate_rejects_reference_or_negative_control_uncertainty():
    source = _source_payload()
    translations = _translations()
    training, descriptor = _training()
    kwargs = {
        "training_corpora": [(training, descriptor)],
        "source_snapshot": _snapshot("source.json", external.canonical_json_bytes(source)),
        "translations_snapshot": _snapshot(
            "translations.json", external.canonical_json_bytes(translations)),
        "license_snapshot": _snapshot("LICENSE.md", _license_bytes()),
    }

    with pytest.raises(ValueError, match="reference admission"):
        external.build_certificate(
            source, translations, verifier=object(),
            admission_fn=lambda *_args, **_kwargs: {"admitted": False},
            verification_fn=_reject_bad, **kwargs)

    with pytest.raises(ValueError, match="known-bad control survived"):
        external.build_certificate(
            source, translations, verifier=object(), admission_fn=_admit,
            verification_fn=lambda *_args: {"success": True}, **kwargs)

    with pytest.raises(ValueError, match="semantic testbench rejection"):
        external.build_certificate(
            source, translations, verifier=object(), admission_fn=_admit,
            verification_fn=lambda *_args: {
                "success": False, "failure_kind": "infrastructure_timeout"},
            **kwargs)


def test_real_translation_inputs_materialize_all_pinned_tasks():
    repo_root = Path(__file__).resolve().parents[2]
    report_root = repo_root / "docs/reports/external_strict_c_benchmark_20260818"
    source = external.read_json_file(report_root / "humaneval-selected.json")
    translations = external.read_json_file(report_root / "strict-c-translations.json")

    cases = external.materialize_cases(source, translations)

    assert len(cases) == 16
    assert [case["upstream_task_id"] for case in cases] == [
        "HumanEval/3", "HumanEval/8", "HumanEval/13", "HumanEval/18",
        "HumanEval/24", "HumanEval/31", "HumanEval/40", "HumanEval/43",
        "HumanEval/49", "HumanEval/56", "HumanEval/57", "HumanEval/59",
        "HumanEval/66", "HumanEval/76", "HumanEval/97", "HumanEval/127",
    ]
    sum_product = next(
        case for case in cases if case["upstream_task_id"] == "HumanEval/8")
    assert "nonnegative integers" in sum_product["quadruplet"]["instruction"]
    assert "unsigned long long product" in sum_product["quadruplet"]["code"]
    assert "LLONG_MAX / value" in sum_product["quadruplet"]["code"]
    by_task = {case["upstream_task_id"]: case for case in cases}
    assert all("\x00" not in case["quadruplet"]["code"] for case in cases)
    for task_id in {
        "HumanEval/13", "HumanEval/24", "HumanEval/31", "HumanEval/49",
        "HumanEval/59", "HumanEval/66", "HumanEval/76", "HumanEval/97",
        "HumanEval/127",
    }:
        assert "unsigned int" in by_task[task_id]["quadruplet"]["code"]
    assert "he_divide" in by_task["HumanEval/59"]["quadruplet"]["code"]


def test_json_and_snapshot_inputs_reject_duplicate_keys_and_aliases(tmp_path):
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text('{"key":1,"key":2}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        external.read_json_file(duplicate)

    root = tmp_path / "repo"
    root.mkdir()
    source = root / "source.json"
    source.write_text("{}\n", encoding="utf-8")
    symlink = root / "source-link.json"
    symlink.symlink_to(source.name)
    with pytest.raises(ValueError, match="regular file|symlink"):
        external.snapshot_repo_file(symlink, root)

    hardlink = root / "source-hardlink.json"
    hardlink.hardlink_to(source)
    with pytest.raises(ValueError, match="singly linked"):
        external.snapshot_repo_file(source, root)


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda certificate: certificate.update({"promotion_authority": True}),
         "cannot grant benchmark authority"),
        (lambda certificate: certificate["entries"][0].update(
            {"quadruplet_sha256": "0" * 64}), "quadruplet_sha256 mismatch"),
        (lambda certificate: certificate["entries"][0]["negative_control"].update(
            {"failure_kind": "infrastructure_timeout"}), "negative evidence"),
    ],
)
def test_certificate_consumer_rejects_forged_authority_or_evidence(mutate, match):
    certificate = _build_certificate()
    mutate(certificate)
    training, descriptor = _training()

    with pytest.raises(ValueError, match=match):
        external._validate_certificate(
            certificate,
            _source_payload(),
            _translations(),
            [(training, descriptor)],
        )


def test_certificate_publication_is_exclusive(tmp_path):
    output = tmp_path / "certificate.json"
    external.publish_json_exclusive(output, _build_certificate())

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        external.publish_json_exclusive(output, _build_certificate())


def test_certificate_loader_replays_training_and_rejects_stale_inputs(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    source = _source_payload()
    translations = _translations()
    license_bytes = _license_bytes()
    source_path = repo / "source.json"
    translations_path = repo / "translations.json"
    license_path = repo / "LICENSE.md"
    source_path.write_bytes(external.canonical_json_bytes(source))
    translations_path.write_bytes(external.canonical_json_bytes(translations))
    license_path.write_bytes(license_bytes)
    training, training_descriptor = _training()
    training_path = tmp_path / "training.jsonl"
    training_path.write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in training),
        encoding="utf-8",
    )
    certificate = external.build_certificate(
        source,
        translations,
        verifier=object(),
        training_corpora=[(training, training_descriptor)],
        source_snapshot=external.snapshot_repo_file(source_path, repo),
        translations_snapshot=external.snapshot_repo_file(translations_path, repo),
        license_snapshot=external.snapshot_repo_file(license_path, repo),
        admission_fn=_admit,
        verification_fn=_reject_bad,
    )
    certificate_path = repo / "certificate.json"
    external.publish_json_exclusive(certificate_path, certificate)

    rows, evidence = external.load_external_strict_c_benchmark(
        certificate_path, [training_path], repo_root=repo)

    assert len(rows) == 16
    assert evidence["promotion_authority"] is False
    assert evidence["complete_packet"] is True

    training_path.write_text(
        json.dumps({"instruction": "different"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="training corpus 0 binding mismatch"):
        external.load_external_strict_c_benchmark(
            certificate_path, [training_path], repo_root=repo)
    training_path.write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in training),
        encoding="utf-8",
    )
    translations_path.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="translations.*digest"):
        external.load_external_strict_c_benchmark(
            certificate_path, [training_path], repo_root=repo)
