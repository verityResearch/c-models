"""Unified registry of English formal-logic candidate families.

Each ``def family_X(idx, complexity=0)`` is DETERMINISTIC in idx and returns a triplet
``{instruction, thought, response, topic}`` (plus an optional machine-checkable
``_check`` record) that passes the deterministic English gates: the substantive,
formal-logic-citing ``verify_thought`` CoT filter AND, where a ``_check`` is present,
re-derivation by ``logic_oracle`` (so the conclusion is a provable truth). The LLM
reasoning judge is the additional confirmation run at generation time.

Every family lives in its own module under ``english_topics/`` (glob-loaded, sorted,
isolated: one broken module is skipped, not fatal), mirroring the strict-C
``candidate_families`` registry + ``topic_families/`` package.
"""
import glob as _glob
import importlib as _importlib
import os as _os

ENGLISH_FAMILIES = []

_pkg = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "english_topics")
for _p in sorted(_glob.glob(_os.path.join(_pkg, "family_*.py"))):
    _name = _os.path.basename(_p)[:-3]
    try:
        ENGLISH_FAMILIES.append(
            getattr(_importlib.import_module("english_topics." + _name), _name)
        )
    except Exception as _exc:  # noqa: BLE001 -- registry must survive a bad module
        import sys as _sys
        print(f"WARNING: skipping English family {_name!r}: {_exc}", file=_sys.stderr)
        del _sys

for _n in ("_importlib", "_os", "_glob", "_pkg", "_p", "_name", "_exc"):
    globals().pop(_n, None)
