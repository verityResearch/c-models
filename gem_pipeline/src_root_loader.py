"""Shared activation helper for pipeline packages named ``src``.

Both strict_c_pipeline and english_meaning_pipeline expose a top-level package
named ``src``. A process that loads both must front-move the desired root and
evict cached ``src.*`` modules before importing from it.
"""
import os
import sys
from typing import Iterable

PIPELINE_SRC_ROOTS = ("strict_c_pipeline", "english_meaning_pipeline")
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _module_matches(name: str, prefixes: Iterable[str]) -> bool:
    return any(name == p or name.startswith(p + ".") for p in prefixes)


def activate_src_root(pipeline_root: str, *, extra_module_prefixes=()) -> str:
    """Make one pipeline root active for ``import src`` and return its abs path."""
    if os.path.isabs(pipeline_root):
        abs_root = os.path.abspath(pipeline_root)
    else:
        repo_relative = os.path.abspath(os.path.join(_REPO_ROOT, pipeline_root))
        cwd_relative = os.path.abspath(pipeline_root)
        abs_root = repo_relative if os.path.isdir(repo_relative) else cwd_relative
    root_name = os.path.basename(abs_root)
    if root_name not in PIPELINE_SRC_ROOTS:
        raise ValueError(
            f"activate_src_root expected one of {PIPELINE_SRC_ROOTS}, got {pipeline_root!r}")

    remove_names = set(PIPELINE_SRC_ROOTS)
    sys.path[:] = [
        p for p in sys.path
        if os.path.abspath(p) != abs_root and os.path.basename(os.path.abspath(p)) not in remove_names
    ]
    # The two evictions answer different questions and are gated separately.
    #
    # The ``src*`` sweep is how this helper SWITCHES roots. Running it when the
    # requested root is already active switches nothing and orphans every
    # reference callers hold: the next import builds a second module object
    # with the same __name__, and isinstance across the two copies fails.
    #
    # ``extra_module_prefixes`` is not about roots at all. A caller names a
    # module that both pipelines publish under the same top-level name -- e.g.
    # ``star_loop`` passes ("main",) so ``from main import ...`` resolves to
    # strict-C's ``main`` rather than whichever one an earlier import cached.
    # That eviction is needed EVERY time, active root or not: skipping it when
    # the root already matches leaves the wrong ``main`` in place, which is
    # exactly what test_star_loop_checkpoint_contract pins.
    for name in list(sys.modules):
        if _module_matches(name, extra_module_prefixes):
            del sys.modules[name]
    if not _already_active(abs_root):
        for name in list(sys.modules):
            if name == "src" or name.startswith("src."):
                del sys.modules[name]
    sys.path.insert(0, abs_root)
    return abs_root


def _already_active(abs_root: str) -> bool:
    """True when ``src`` is imported and already rooted at ``abs_root``."""
    package = sys.modules.get("src")
    paths = list(getattr(package, "__path__", ()) or ())
    if not paths:
        return False
    return os.path.abspath(paths[0]) == os.path.join(abs_root, "src")
