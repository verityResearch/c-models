import ast
from pathlib import Path


def test_analyzer_wrappers_expose_expected_lifecycle_functions():
    root = Path(__file__).parents[2]
    wrappers = {
        "prepare_gpt55_analyzer_handoff.py": {"prepare", "prompt", "command"},
        "run_sonnet_analyzer_replay.py": {"replay", "packet", "sonnet_review"},
        "run_fable_analyzer_row_review.py": {"prepare", "execute", "finalize"},
        "run_fable_analyzer_repair.py": {"prepare", "execute"},
        "run_opus_analyzer_closure.py": {"prepare", "execute", "validate_envelope"},
    }
    for filename, expected in wrappers.items():
        tree = ast.parse((root / "scripts" / filename).read_text(encoding="utf-8"))
        names = {node.name for node in tree.body
                 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
        assert expected <= names, filename
