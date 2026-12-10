import importlib.util
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "english_meaning_pipeline" / "main.py"


def load_module():
    for path in (
        REPO,
        REPO / "gem_pipeline",
        REPO / "english_meaning_pipeline",
        REPO / "english_meaning_pipeline" / "src",
        REPO / "scripts",
    ):
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)
    from src_root_loader import activate_src_root
    activate_src_root("english_meaning_pipeline")
    spec = importlib.util.spec_from_file_location(
        "english_meaning_main_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_main_fingerprint_uses_candidate_fingerprint_ssot():
    module = load_module()
    sample = {
        "instruction": "Given P, prove Q.",
        "thought": "Use modus ponens.",
        "response": "Q follows.",
    }

    assert module._english_fingerprint(sample) == module.candidate_fingerprint(sample)
    assert module._english_fingerprint({"sample": sample}) == module.candidate_fingerprint(sample)


def test_main_fingerprint_distinguishes_thought_variants():
    module = load_module()
    base = {
        "instruction": "Given P, prove Q.",
        "thought": "Use modus ponens.",
        "response": "Q follows.",
    }
    variant = dict(base, thought="Use implication elimination.")

    assert module._english_fingerprint(base) != module._english_fingerprint(variant)


def test_main_fingerprint_normalizes_structured_thought_before_dedupe():
    module = load_module()
    structured = {
        "instruction": "Given P, prove Q.",
        "thought": [
            {"rule": "Use modus ponens."},
            {"limit": "This proves Q only under the stated premise."},
        ],
        "response": "Q follows.",
    }
    normalized = dict(
        structured,
        thought=module.thought_to_text(structured["thought"]).strip(),
    )

    assert module._english_fingerprint(structured) == module.candidate_fingerprint(normalized)
    assert module._english_fingerprint({"sample": structured}) == module.candidate_fingerprint(normalized)
