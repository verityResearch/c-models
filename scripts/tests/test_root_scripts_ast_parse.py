"""Preventive AST-parse pin for operational Python scripts.

Per lead T05:40Z catch: a prior commit migrated 5 operational scripts (poison_oases.py,
spec_inversion.py, purge_python_data.py + 2 others) via load-block-flattening edits. The
spec_inversion edit had an indentation bug I caught + fixed via post-edit-read; the
poison_oases edit had an analogous indentation bug I MISSED, which got committed to main.
CI stayed green because poison_oases.py isn't imported by any test — "green CI" masked the
syntax regression. Lead caught it (codex + reader).

This test closes that surface by AST-parsing EVERY operational .py script under
scripts/ and scripts/audits/. Future load-block-flattening edits (or any other
syntax-breaking change) to these scripts will fail this test even if the script
isn't otherwise imported by the suite.

Sp's "test-infrastructure-as-production-mirror" umbrella named-pattern, sub-pattern (b)
"test-helper-shape-audit" + adjacent "syntax-validity-as-CI-floor" — both apply here:
the test is preventive coverage for scripts that wouldn't otherwise trip a test if broken.

Same shape as lead's M8 CI inclusion fix (scripts/tests/ tests not run by CI →
locally-green-but-not-enforced); now extending to operational scripts not in any
suite via the simplest possible CI-enforced gate: do they at least parse?
"""
import ast
import os
from pathlib import Path

import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _operational_python_scripts():
    """Enumerate executable operational scripts after root housekeeping."""
    scripts_root = Path(_REPO) / "scripts"
    skip_dirs = {"tests", "topic_families", "phase2_families_pkg",
                 "composition", "masked_composition"}
    scripts = []
    for path in scripts_root.rglob("*.py"):
        rel_parts = path.relative_to(scripts_root).parts
        if rel_parts and rel_parts[0] in skip_dirs:
            continue
        scripts.append(str(path))
    return sorted(scripts)


@pytest.mark.parametrize("script_path", _operational_python_scripts())
def test_operational_script_parses(script_path):
    """Every operational Python script must AST-parse cleanly.

    Catches the syntax-regression class that "green CI" masks when the script
    isn't imported by any test (lead T05:40Z poison_oases catch). Fix-shape: a
    script that fails this test must be syntactically repaired before merge.
    """
    with open(script_path, "r") as f:
        source = f.read()
    try:
        ast.parse(source)
    except SyntaxError as exc:
        pytest.fail(
            f"Operational script {os.path.relpath(script_path, _REPO)} failed AST parse — "
            f"this is the syntax-regression class lead caught at 66ad33f's "
            f"poison_oases.py indentation bug. Green CI did not mask it because "
            f"this test now enforces parse-validity for operational scripts.\n"
            f"  SyntaxError: {exc}"
        )


def test_operational_scripts_enumeration_nonempty():
    """Sanity: the enumeration must find the migrated audit scripts."""
    scripts = _operational_python_scripts()
    assert len(scripts) >= 5, (
        f"Expected >= 5 operational Python scripts (66ad33f migrated 5); "
        f"found {len(scripts)}: {[os.path.basename(p) for p in scripts]}"
    )
    poison_oases = os.path.join(_REPO, "scripts", "audits", "poison_oases.py")
    assert poison_oases in scripts, (
        f"Sentinel scripts/audits/poison_oases.py not in enumeration; glob pattern "
        f"may be broken. Scripts found: {scripts}"
    )
