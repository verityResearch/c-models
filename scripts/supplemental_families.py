"""Registry for substantive generators held out from training-family credit.

These callables are not part of the phase-2 auto-complexity curriculum. They
exist solely to mint source-bound supplemental transfer cases after their exact
callable group and stable topic contract pass current verifier authority.
"""

import glob as _glob
import importlib as _importlib
import os as _os


SUPPLEMENTAL_FAMILIES = []

_pkg = _os.path.join(
    _os.path.dirname(_os.path.abspath(__file__)), "supplemental_families_pkg")
for _path in sorted(_glob.glob(_os.path.join(_pkg, "held_*.py"))):
    _name = _os.path.basename(_path)[:-3]
    try:
        SUPPLEMENTAL_FAMILIES.append(getattr(
            _importlib.import_module("supplemental_families_pkg." + _name), _name))
    except Exception as _exc:  # noqa: BLE001 - isolate a malformed held family
        import sys as _sys
        print(f"WARNING: skipping supplemental family {_name!r}: {_exc}",
              file=_sys.stderr)
        del _sys

for _symbol in (
        "_glob", "_importlib", "_os", "_pkg", "_path", "_name", "_exc"):
    globals().pop(_symbol, None)
