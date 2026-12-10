"""activate_src_root switches roots without orphaning an already-active one."""
import importlib
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "gem_pipeline"))
import src_root_loader  # noqa: E402

STRICT = str(REPO / "strict_c_pipeline")
ENGLISH = str(REPO / "english_meaning_pipeline")


@pytest.fixture(autouse=True)
def restore_import_state():
    """Every test here mutates sys.path and sys.modules; put both back."""
    path, modules = list(sys.path), dict(sys.modules)
    yield
    sys.path[:] = path
    for name in [n for n in sys.modules if n == "src" or n.startswith("src.")]:
        del sys.modules[name]
    sys.modules.update({k: v for k, v in modules.items() if k == "src" or k.startswith("src.")})


def test_rejects_a_root_that_is_not_a_pipeline():
    with pytest.raises(ValueError):
        src_root_loader.activate_src_root("gem_pipeline")


def test_activating_returns_the_absolute_root():
    assert src_root_loader.activate_src_root("strict_c_pipeline") == STRICT
    assert os.path.abspath(sys.path[0]) == STRICT


def test_reactivating_the_same_root_keeps_module_identity():
    """The regression: a second activation must not orphan live references.

    Evicting when nothing changes leaves earlier importers holding a stale
    module while later ones build a fresh copy with the same ``__name__``. Two
    copies make ``isinstance`` fail across them, which surfaced as a bogus
    ``pointer used as scalar`` from the graph proof.
    """
    src_root_loader.activate_src_root("strict_c_pipeline")
    state = importlib.import_module("src.verification.forced_edge_state")
    src_root_loader.activate_src_root("strict_c_pipeline")
    assert importlib.import_module("src.verification.forced_edge_state") is state
    assert sys.modules["src.verification.forced_edge_state"] is state


def test_reactivation_keeps_class_identity_across_sibling_modules():
    src_root_loader.activate_src_root("strict_c_pipeline")
    state = importlib.import_module("src.verification.forced_edge_state")
    graph = importlib.import_module("src.verification.forced_edge_graph")
    assert graph.s is state
    src_root_loader.activate_src_root("strict_c_pipeline")
    assert importlib.import_module("src.verification.forced_edge_graph").s is state


@pytest.mark.skipif(not Path(ENGLISH).is_dir(), reason="english pipeline absent")
def test_switching_roots_still_evicts():
    """Switching is what eviction is for; it must still happen."""
    src_root_loader.activate_src_root("strict_c_pipeline")
    importlib.import_module("src.verification.forced_edge_state")
    assert "src.verification.forced_edge_state" in sys.modules
    src_root_loader.activate_src_root("english_meaning_pipeline")
    assert "src.verification.forced_edge_state" not in sys.modules
    assert "src" not in sys.modules
    assert os.path.abspath(sys.path[0]) == ENGLISH


def test_extra_prefixes_are_evicted_when_already_active():
    """The regression: a re-activation must still evict the named extras.

    ``star_loop`` passes ``extra_module_prefixes=("main",)`` so that
    ``from main import ...`` resolves to strict-C's ``main`` and not to
    whichever ``main`` an earlier import cached. Gating that eviction behind
    the same "did the root change" test as the ``src*`` sweep left the wrong
    module in place whenever the root already matched, which is what
    ``test_star_loop_checkpoint_contract`` caught.
    """
    src_root_loader.activate_src_root("strict_c_pipeline")
    state = importlib.import_module("src.verification.forced_edge_state")
    sentinel = sys.modules["src_root_loader_probe"] = object()  # type: ignore[assignment]
    try:
        src_root_loader.activate_src_root(
            "strict_c_pipeline", extra_module_prefixes=("src_root_loader_probe",))
        # The extra is gone even though the root never changed ...
        assert "src_root_loader_probe" not in sys.modules
        # ... and the src tree is untouched, so no duplicate module appears.
        assert sys.modules["src.verification.forced_edge_state"] is state
    finally:
        sys.modules.pop("src_root_loader_probe", None)
        del sentinel


def test_extra_prefixes_are_evicted_when_switching():
    src_root_loader.activate_src_root("strict_c_pipeline")
    sentinel = sys.modules["src_root_loader_probe"] = object()  # type: ignore[assignment]
    try:
        src_root_loader.activate_src_root(
            "english_meaning_pipeline", extra_module_prefixes=("src_root_loader_probe",))
        assert "src_root_loader_probe" not in sys.modules
    finally:
        sys.modules.pop("src_root_loader_probe", None)
        del sentinel
