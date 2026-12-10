"""Builder tests for the complete reasoning-exit raw report manifest."""

from __future__ import annotations

import os
from pathlib import Path
import stat
import subprocess
import sys

import pytest

import build_reasoning_exit_interface_report_manifest as builder


REPO_ROOT = Path(__file__).resolve().parents[2]
GEM_TESTS = REPO_ROOT / "gem_pipeline/tests"
if str(GEM_TESTS) not in sys.path:
    sys.path.insert(0, str(GEM_TESTS))

import test_reasoning_exit_interface_report as fixture  # noqa: E402


def test_builder_repairs_foreign_cached_main_in_combined_process():
    code = f"""
import sys
from pathlib import Path
repo = Path({str(REPO_ROOT)!r})
strict = repo / 'strict_c_pipeline'
gem = repo / 'gem_pipeline'
scripts = repo / 'scripts'
sys.path.insert(0, str(strict))
import main
assert Path(main.__file__).resolve() == (strict / 'main.py').resolve()
sys.path.insert(0, str(scripts))
import build_reasoning_exit_interface_report_manifest
assert Path(sys.modules['main'].__file__).resolve() == (gem / 'main.py').resolve()
assert Path(sys.path[0]).resolve() == gem.resolve()
"""
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT / "scripts",
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_assignment_parser_requires_exact_unique_coverage(tmp_path):
    parsed = builder._parse_assignments(
        [f"7={tmp_path / 'seven.json'}", f"11={tmp_path / 'eleven.json'}"],
        expected={"7", "11"},
        label="training report",
    )
    assert set(parsed) == {"7", "11"}

    with pytest.raises(ValueError, match="incomplete"):
        builder._parse_assignments(
            [f"7={tmp_path / 'seven.json'}"],
            expected={"7", "11"},
            label="training report",
        )
    with pytest.raises(ValueError, match="cover each expected key once"):
        builder._parse_assignments(
            [f"7={tmp_path / 'a'}", f"7={tmp_path / 'b'}"],
            expected={"7", "11"},
            label="training report",
        )


def test_file_binding_rejects_symlink_and_hardlink_aliases(tmp_path):
    source = tmp_path / "source.json"
    source.write_text("{}\n", encoding="utf-8")
    binding = builder._file_binding(source, label="source")
    assert binding["byte_length"] == 3

    symlink = tmp_path / "source-link.json"
    symlink.symlink_to(source)
    with pytest.raises(ValueError, match="direct singly linked"):
        builder._file_binding(symlink, label="source")

    hardlink = tmp_path / "source-hard.json"
    os.link(source, hardlink)
    with pytest.raises(ValueError, match="direct singly linked"):
        builder._file_binding(source, label="source")


def _evidence_documents(tmp_path):
    definition = fixture._absolute_definition(tmp_path)
    manifest = fixture._manifest(tmp_path, definition)
    training = {
        seed: fixture._training_report(seed, definition, manifest)
        for seed in (7, 11)
    }
    evaluations = {}
    for run in manifest["runs"]:
        for benchmark in builder.report.BENCHMARKS:
            evaluations[(run["run_id"], benchmark)] = fixture._evaluation_report(
                definition,
                run,
                benchmark,
                count=builder.report.CASE_COUNTS[benchmark],
            )
    return definition, manifest, training, evaluations


def test_assembler_derives_all_runs_and_one_clean_source_revision(
    tmp_path, monkeypatch,
):
    definition, expected, training, evaluations = _evidence_documents(tmp_path)
    monkeypatch.setattr(
        builder,
        "_file_like_binding",
        lambda record, *, path_field, sha_field, label: {
            "path": record[path_field],
            "byte_length": 1,
            "sha256": record[sha_field],
        },
    )
    evaluation_bindings = {
        (run["run_id"], benchmark): run["evaluations"][benchmark]
        for run in expected["runs"]
        for benchmark in builder.report.BENCHMARKS
    }

    document = builder.assemble_manifest_document(
        definition=definition,
        definition_binding=expected["definition"],
        training_bindings={
            7: expected["training_reports"]["7"],
            11: expected["training_reports"]["11"],
        },
        training_documents=training,
        evaluation_bindings=evaluation_bindings,
        evaluation_documents=evaluations,
    )

    assert len(document["runs"]) == 9
    assert sum(len(run["evaluations"]) for run in document["runs"]) == 27
    assert document["source"] == {"revision": "c" * 40, "clean": True}
    assert document["authority"]["automatic_promotion"] is False


def test_assembler_rejects_cross_revision_report_splice(tmp_path, monkeypatch):
    definition, expected, training, evaluations = _evidence_documents(tmp_path)
    monkeypatch.setattr(
        builder,
        "_file_like_binding",
        lambda record, *, path_field, sha_field, label: {
            "path": record[path_field],
            "byte_length": 1,
            "sha256": record[sha_field],
        },
    )
    first_key = next(iter(evaluations))
    _descriptor, authority, _taxonomy, _detail = (
        builder.report._expected_report_fields(first_key[1]))
    evaluations[first_key][authority]["source_revision"] = "e" * 40
    evaluation_bindings = {
        (run["run_id"], benchmark): run["evaluations"][benchmark]
        for run in expected["runs"]
        for benchmark in builder.report.BENCHMARKS
    }

    with pytest.raises(ValueError, match="one source revision"):
        builder.assemble_manifest_document(
            definition=definition,
            definition_binding=expected["definition"],
            training_bindings={
                7: expected["training_reports"]["7"],
                11: expected["training_reports"]["11"],
            },
            training_documents=training,
            evaluation_bindings=evaluation_bindings,
            evaluation_documents=evaluations,
        )


def test_publication_is_exclusive_out_of_tree_and_mode_0400(tmp_path):
    repo_root = tmp_path / "repo"
    output_root = tmp_path / "evidence"
    repo_root.mkdir()
    output_root.mkdir()
    output = output_root / "manifest.json"

    published = builder.publish_manifest(
        output, {"schema_version": 1}, repo_root=repo_root)

    assert published == output
    assert stat.S_IMODE(os.lstat(output).st_mode) == 0o400
    assert os.lstat(output).st_nlink == 1
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        builder.publish_manifest(
            output, {"schema_version": 1}, repo_root=repo_root)


def test_publication_is_outside_definition_worktree_too(tmp_path):
    report_root = tmp_path / "report-repo"
    definition_root = tmp_path / "definition-repo"
    report_root.mkdir()
    definition_root.mkdir()

    with pytest.raises(ValueError, match="outside the Git checkout"):
        builder.publish_manifest(
            definition_root / "manifest.json",
            {"schema_version": 1},
            repo_root=report_root,
            protected_repo_roots=(definition_root,),
        )
