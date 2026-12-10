"""Auto-generated strict-C candidate template families.

Each family_<name>(idx) is DETERMINISTIC in idx and returns a 5-key quadruplet
{instruction, reasoning, code, testbench, topic} that the codebase's real
admission gate (admit_c_quad) ADMITS. Every family was empirically forged and
verified against the live gate (host gcc, container_mode=False) for several idx
before being recorded here. Design invariants (do not break):
  * C function is named exactly f_{idx}  -> globally-unique code body per idx
  * scalar (probeable) return; testbench has >=2 distinct expected values
    -> passes mutation/discrimination adequacy (a constant stub fails it)
  * F6-overflow-safe (no two-param multiply, no array-element summation)
  * topics avoid the other developer's space (overflow/bitwise/bitfield/etc.)
Regenerate via the forge-gate-passing-families workflow; do not hand-edit lightly.
"""


# --- Unified family registry. EVERY family now lives in its own module under
# topic_families/ (the originally-inline ad-hoc families were extracted there too),
# so all families are uniform, individually gate-verified, and isolated: one bad
# module is skipped, not fatal. ---
FAMILIES = []

import importlib as _importlib
import os as _os
import glob as _glob

_tf_dir = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "topic_families")
_paths = sorted(_glob.glob(_os.path.join(_tf_dir, "family_*.py")))
# Topic 53 fills a historical gap. Append it so every established family index
# remains stable for manifests, resume state, and --family-index operators.
_paths.sort(key=lambda _path: _os.path.basename(_path) == "family_topic_53.py")
for _p in _paths:
    _name = _os.path.basename(_p)[:-3]
    try:
        FAMILIES.append(getattr(_importlib.import_module("topic_families." + _name), _name))
    except Exception as _exc:  # noqa: BLE001 -- registry must survive a bad module
        import sys as _sys
        print(f"WARNING: skipping family {_name!r}: {_exc}", file=_sys.stderr)
        del _sys

# ``_p``/``_name`` are unbound if the glob matched nothing; delete defensively.
for _n in ("_importlib", "_os", "_glob", "_tf_dir", "_paths", "_p", "_name", "_exc"):
    globals().pop(_n, None)
