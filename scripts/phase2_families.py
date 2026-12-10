"""Phase-2 complex candidate families (complexity-tiered).

Phase-1 families (candidate_families.py) emit single-expression functions. Phase-2
families emit MORE COMPLEX samples: multi-function programs, real (small) algorithms
(sort + order-statistic, build/transform/query over data structures, parsing,
search), input-parameterized so the testbench still DISCRIMINATES (a constant stub
fails), self-complete warning-clean ISO C11, F6-overflow-safe, with an exact Python
oracle so the expected values are correct.

Every family lives in ``phase2_families_pkg/`` as its own module:
``def <fn>(idx, complexity=0)`` returning a gate-verified quadruplet, with 4
structurally-distinct complexity tiers (0-3). The generator's ``--auto-complexity``
knob raises ``complexity`` as the new-skeleton rate drops. ``PHASE2_FAMILIES`` is
built by globbing that package (sorted, so new modules are picked up automatically).
Each family was verified against the real ``admit_c_quad`` before being added.
"""
import glob as _glob
import importlib as _importlib
import os as _os

PHASE2_FAMILIES = []

_pkg = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "phase2_families_pkg")
for _p in sorted(_glob.glob(_os.path.join(_pkg, "phase2_*.py"))):
    _name = _os.path.basename(_p)[:-3]
    # Isolate each module: one broken phase-2 family must not crash the registry.
    try:
        PHASE2_FAMILIES.append(getattr(_importlib.import_module("phase2_families_pkg." + _name), _name))
    except Exception as _exc:  # noqa: BLE001 -- registry must survive a bad module
        import sys as _sys
        print(f"WARNING: skipping phase-2 family {_name!r}: {_exc}", file=_sys.stderr)
        del _sys

# ``_p``/``_name`` are unbound if the glob matched nothing; delete defensively.
for _n in ("_importlib", "_os", "_glob", "_pkg", "_p", "_name", "_exc"):
    globals().pop(_n, None)
