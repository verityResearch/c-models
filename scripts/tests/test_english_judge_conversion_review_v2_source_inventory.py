"""Static source inspection must not execute fixture code."""

import pytest
from pathlib import Path
import ast

from english_judge_conversion_review_v2_source_inventory import inspect_source_imports, inspect_flat_source_graph, inspect_loader_syntax
from validate_english_judge_conversion_review import ConversionReviewValidationError


def test_nested_conditional_and_relative_imports_are_retained():
    source = b"import os as alias\ndef f():\n from local_peer import thing\n if False:\n  from ..pkg import child\n"
    result = inspect_source_imports(source)
    assert result["imports"] == [
        {"module": "os", "level": 0, "member": None, "line": 1},
        {"module": "local_peer", "level": 0, "member": "thing", "line": 3},
        {"module": "pkg", "level": 2, "member": "child", "line": 5},
    ]
    assert result["complete_import_closure_proved"] is False


def test_source_is_never_executed():
    result = inspect_source_imports(b"raise RuntimeError('must not execute')\nimport nonexistent_module\n")
    assert result["source_executed"] is False
    assert result["imports"][0]["module"] == "nonexistent_module"


def test_dynamic_loading_is_not_mistaken_for_complete_closure():
    result = inspect_source_imports(b"__import__('hidden_dependency')\n")
    assert result["imports"] == []
    assert result["complete_import_closure_proved"] is False


@pytest.mark.parametrize("source", [b"", bytearray(b"pass"), "pass", b"def (", b"\0",
                                     pytest.param(b"x" * (1024 * 1024 + 1), id="oversized-source")])
def test_invalid_sources_reject(source):
    with pytest.raises(ConversionReviewValidationError):
        inspect_source_imports(source)


def test_recursive_graph_includes_function_imports_and_terminates_cycles():
    result = inspect_flat_source_graph(entrypoint="a", sources={
        "a": b"def f():\n import b\n", "b": b"import a\nimport hashlib\n",
        "unused": b"pass\n"})
    assert list(result["modules"]) == ["a", "b"]
    assert result["edges"] == [["a", "b"], ["b", "a"]]
    assert result["unresolved_imports"] == [["b", "hashlib"]]
    assert result["complete_import_closure_proved"] is False


@pytest.mark.parametrize("source", [b"from . import b", b"import b.child"])
def test_package_resolution_is_not_guessed(source):
    with pytest.raises(ConversionReviewValidationError, match="package-aware"):
        inspect_flat_source_graph(entrypoint="a", sources={"a": source, "b": b"pass"})


def test_absent_dependency_remains_unresolved():
    result = inspect_flat_source_graph(entrypoint="a", sources={"a": b"import missing"})
    assert result["unresolved_imports"] == [["a", "missing"]]
    assert result["complete_import_closure_proved"] is False


def test_current_v2_graph_includes_chain_and_preserved_v1():
    scripts = Path(__file__).resolve().parents[1]
    names = (
        "english_judge_conversion_review_v2_evidence",
        "english_judge_conversion_review_v2_synthetic_chain",
        "english_judge_conversion_review_v2_policy",
        "validate_english_judge_conversion_review",
    )
    result = inspect_flat_source_graph(entrypoint=names[0], sources={
        name: (scripts / (name + ".py")).read_bytes() for name in names})
    assert set(result["modules"]) == set(names)
    assert [names[0], names[1]] in result["edges"]
    assert [names[1], names[2]] in result["edges"]
    assert [names[2], names[3]] in result["edges"]
    assert any(module.startswith("cryptography.") for _, module in result["unresolved_imports"])
    assert result["runtime_closure_validated"] is False
    assert result["complete_import_closure_proved"] is False


@pytest.mark.parametrize("source", [b"__import__('x')", b"eval('1')", b"exec('pass')",
    b"import importlib\nimportlib.import_module('x')", b"import sys\nsys.path.append('x')",
    b"from builtins import exec as run", b"import runpy\nrunpy.run_path('x')"])
def test_retained_loader_syntax_guards_reject(source):
    with pytest.raises(ConversionReviewValidationError, match="loader syntax rejected"):
        inspect_loader_syntax(source)


def test_loader_guard_success_does_not_claim_exact_source_or_runtime():
    result = inspect_loader_syntax(b"def f():\n import hashlib\n return hashlib.sha256(b'x')\n")
    assert result["retained_generic_syntax_guards_passed"] is True
    assert result["historical_ast_pin_checked"] is False
    assert result["dynamic_loading_impossibility_proved"] is False
    assert result["runtime_closure_validated"] is False


@pytest.mark.parametrize("module", ["entry", "dependency", "unused"])
def test_graph_applies_loader_guard_to_every_supplied_module(module):
    sources = {"entry": b"import dependency", "dependency": b"pass", "unused": b"pass"}
    sources[module] = b"__import__('hidden')"
    with pytest.raises(ConversionReviewValidationError, match="loader syntax rejected"):
        inspect_flat_source_graph(entrypoint="entry", sources=sources)


def test_aggregate_bound_rejects_before_any_parser_runs(monkeypatch):
    import english_judge_conversion_review_v2_source_inventory as inventory
    monkeypatch.setattr(inventory, "MAX_SOURCE_GRAPH_BYTES", 7)
    def forbidden(source):
        raise AssertionError("parsing started before aggregate validation")
    monkeypatch.setattr(inventory, "inspect_loader_syntax", forbidden)
    with pytest.raises(ConversionReviewValidationError, match="aggregate"):
        inspect_flat_source_graph(entrypoint="a", sources={"a": b"pass", "b": b"pass"})


def test_aggregate_exact_boundary_passes(monkeypatch):
    import english_judge_conversion_review_v2_source_inventory as inventory
    monkeypatch.setattr(inventory, "MAX_SOURCE_GRAPH_BYTES", 8)
    result = inspect_flat_source_graph(entrypoint="a", sources={"a": b"pass", "b": b"pass"})
    assert list(result["modules"]) == ["a"]


def test_evidence_runtime_functions_have_no_late_import_statements():
    source = (Path(__file__).resolve().parents[1] /
              "english_judge_conversion_review_v2_evidence.py").read_bytes()
    tree = ast.parse(source)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    assert {node.name for node in functions} >= {"replay_evidence_acceptance", "project_evidence_pair"}
    for function in functions:
        assert not any(isinstance(node, (ast.Import, ast.ImportFrom))
                       for node in ast.walk(function)), function.name
    assert any(isinstance(node, ast.ImportFrom) and
               node.module == "english_judge_conversion_review_v2_synthetic_chain"
               for node in tree.body)


def test_source_integrated_runtime_graph_excludes_diagnostic_tools():
    scripts = Path(__file__).resolve().parents[1]
    names = (
        "english_judge_conversion_review_v2_evidence",
        "english_judge_conversion_review_v2_synthetic_chain",
        "english_judge_conversion_review_v2_policy",
        "validate_english_judge_conversion_review",
        "english_judge_conversion_review_v2_git_tree",
        "english_judge_conversion_review_v2_source_bytes",
    )
    sources = {name: (scripts / (name + ".py")).read_bytes() for name in names}
    result = inspect_flat_source_graph(entrypoint=names[0], sources=sources)
    assert set(result["modules"]) == set(names)
    for _, imported in result["unresolved_imports"]:
        assert not (scripts / (imported.split(".")[0] + ".py")).exists(), imported
    for name, source in sources.items():
        tree = ast.parse(source)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                assert not any(isinstance(child, (ast.Import, ast.ImportFrom))
                               for child in ast.walk(node)), name
    assert result["complete_import_closure_proved"] is False
