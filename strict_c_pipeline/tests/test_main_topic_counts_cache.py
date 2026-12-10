import ast
from pathlib import Path


def _function_named(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(f"missing function {name}")


def test_topic_counts_other_paths_is_not_recomputed_in_batch_helper():
    source = Path(__file__).resolve().parents[1] / "main.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    main = _function_named(tree, "_main_locked")
    helpers = [
        node for node in ast.walk(main)
        if isinstance(node, ast.FunctionDef) and node.name == "current_topic_counts"
    ]

    assert helpers, "_main_locked() should keep a current_topic_counts helper"
    helper = helpers[0]
    calls = [
        node for node in ast.walk(helper)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "topic_counts"
    ]

    assert calls == []
