import builtins
import sys

import pytest

from src.generation.retrieval import RetrievalEngine


def test_retrieval_does_not_import_sentence_transformers_by_default(monkeypatch, tmp_path):
    catalog = tmp_path / "refs.md"
    catalog.write_text("## malloc\nUse MEM35-C for allocation checks.\n", encoding="utf-8")
    monkeypatch.delenv("STRICT_C_ENABLE_SEMANTIC_RETRIEVAL", raising=False)
    sys.modules.pop("sentence_transformers", None)

    engine = RetrievalEngine([str(catalog)])

    assert "MEM35-C" in engine.retrieve("malloc")
    assert "sentence_transformers" not in sys.modules


def test_retrieval_does_not_swallow_keyboard_interrupt(monkeypatch, tmp_path):
    catalog = tmp_path / "refs.md"
    catalog.write_text("## malloc\nUse MEM35-C for allocation checks.\n", encoding="utf-8")
    monkeypatch.setenv("STRICT_C_ENABLE_SEMANTIC_RETRIEVAL", "1")
    real_import = builtins.__import__

    def interrupt_sentence_transformers(name, *args, **kwargs):
        if name == "sentence_transformers":
            raise KeyboardInterrupt()
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", interrupt_sentence_transformers)

    with pytest.raises(KeyboardInterrupt):
        RetrievalEngine([str(catalog)])
