import os
import sys
from types import ModuleType

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
GEM = os.path.dirname(HERE)
sys.path.insert(0, GEM)

from src_root_loader import activate_src_root


def test_activate_src_root_front_moves_and_evicts_cached_src_modules(tmp_path):
    strict_root = tmp_path / "strict_c_pipeline"
    english_root = tmp_path / "english_meaning_pipeline"
    strict_root.mkdir()
    english_root.mkdir()

    saved_path = list(sys.path)
    saved_modules = dict(sys.modules)
    try:
        sys.path[:] = [str(english_root), str(strict_root), "tail"]
        sys.modules["src"] = ModuleType("src")
        sys.modules["src.generation"] = ModuleType("src.generation")
        sys.modules["evaluate_model"] = ModuleType("evaluate_model")

        activate_src_root(str(strict_root), extra_module_prefixes=("evaluate_model",))

        assert sys.path[0] == str(strict_root.resolve())
        assert str(english_root) not in sys.path
        assert sys.path.count(str(strict_root)) == 1
        assert "src" not in sys.modules
        assert "src.generation" not in sys.modules
        assert "evaluate_model" not in sys.modules
    finally:
        sys.path[:] = saved_path
        sys.modules.clear()
        sys.modules.update(saved_modules)


def test_activate_src_root_rejects_unknown_root_name(tmp_path):
    with pytest.raises(ValueError):
        activate_src_root(str(tmp_path / "not_a_pipeline"))


def test_activate_src_root_resolves_pipeline_name_from_component_cwd(monkeypatch):
    saved_path = list(sys.path)
    saved_modules = dict(sys.modules)
    try:
        monkeypatch.chdir(GEM)
        resolved = activate_src_root("strict_c_pipeline")

        assert resolved == os.path.abspath(os.path.join(GEM, "..", "strict_c_pipeline"))
        assert sys.path[0] == resolved
        assert os.path.isdir(resolved)
    finally:
        sys.path[:] = saved_path
        sys.modules.clear()
        sys.modules.update(saved_modules)
