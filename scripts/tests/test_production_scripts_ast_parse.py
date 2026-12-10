"""Per sp 9th 10-pass T01:39Z NEW MED: AST-parse twin gap.

Sp's catch: an earlier AST-parse test sealed root-level scripts only. Subdirectory
scripts were uncovered — including scripts/ (the SSOT lane), gem_pipeline/,
strict_c_pipeline/, and english_meaning_pipeline/. **This is the EXACT class of
risk the original parse pin was created to prevent** — the immediate-framing fix
didn't close parallel-structure twins at subdirectory level.

7th instance of sp's "close-by-enumeration-not-by-immediate-framing" pattern this arc.
Sp's recommended fix-shape: minimal copy of fe3772b's root-level pattern for scripts/.

This commit closes BROADER than sp's exact recommendation — applies the close-by-
enumeration discipline recursively to the fix-shape itself: walks EVERY production
.py file across ALL main code directories, not just scripts/. Future syntax
regressions in compute_difficulty.py (the c-strict T00:14Z MED rewrite target),
admit_output_candidates.py, the converter, OR any pipeline file would be caught
before merge instead of slipping green CI.

Test files (test_*.py, *_test.py, conftest.py) are excluded — they're test
infrastructure, not production. __init__.py is excluded — empty + irrelevant.
.venv + __pycache__ + .git excluded — non-production paths.

Per sp's "test-infrastructure-as-production-mirror" umbrella sub-pattern (c)
"syntax-validity-as-CI-floor" — same shape as fe3772b but at the full
production-code coverage layer instead of root-only.

CI-enforced post-7a15d23 M8 closure on both Linux + macOS lanes.
"""
import ast
import glob
import os

import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _is_test_file(path):
    """Test infrastructure files are excluded from this production-only coverage."""
    name = os.path.basename(path)
    if name == "conftest.py" or name == "__init__.py":
        return True
    if name.startswith("test_") or name.endswith("_test.py"):
        return True
    # Test-directory anywhere in path: also excluded
    return os.sep + "tests" + os.sep in path


def _production_python_scripts():
    """Enumerate every production .py file across:
      - scripts/ (sp's MED target — SSOT lane)
      - gem_pipeline/ (consumer-side SFT/DPO training)
      - strict_c_pipeline/ (producer-side C generation + verification)
      - english_meaning_pipeline/ (producer-side English generation)
      - promoted audit helpers under scripts/audits/

    Test infrastructure (test_*.py, *_test.py, conftest.py, __init__.py, anything
    under */tests/) excluded — those are test surface, not production surface.
    """
    patterns = [
        os.path.join(_REPO, "scripts", "*.py"),
        os.path.join(_REPO, "scripts", "**", "*.py"),
        os.path.join(_REPO, "gem_pipeline", "**", "*.py"),
        os.path.join(_REPO, "strict_c_pipeline", "**", "*.py"),
        os.path.join(_REPO, "english_meaning_pipeline", "**", "*.py"),
    ]
    seen = set()
    for pattern in patterns:
        for path in glob.glob(pattern, recursive=True):
            if not os.path.isfile(path):
                continue
            if _is_test_file(path):
                continue
            # Exclude .venv + __pycache__ + .git defensive (glob shouldn't hit these
            # in our pattern but belt-and-suspenders)
            if any(skip in path for skip in (os.sep + ".venv" + os.sep,
                                              os.sep + "__pycache__" + os.sep,
                                              os.sep + ".git" + os.sep)):
                continue
            seen.add(os.path.abspath(path))
    return sorted(seen)


@pytest.mark.parametrize("script_path", _production_python_scripts())
def test_production_script_parses(script_path):
    """Every production .py file across the repo must AST-parse cleanly.

    Catches the syntax-regression class that "green CI" masks when the script
    isn't imported by any test (sp 9th-pass T01:39Z NEW MED catch). Fix-shape:
    a script that fails this test must be syntactically repaired before merge.

    Closes the AST-parse twin gap sp flagged: fe3772b sealed root-level (9
    files); this test extends coverage to scripts/ (29) + gem_pipeline (12) +
    strict_c_pipeline (17) + english_meaning_pipeline (4) + audit helpers.

    Specifically protects the c-strict T00:14Z MED rewrite target
    (scripts/compute_difficulty.py) from a load-block-flattening-class
    indentation regression during the upcoming rewrite.
    """
    with open(script_path, "r") as f:
        source = f.read()
    try:
        ast.parse(source)
    except SyntaxError as exc:
        rel = os.path.relpath(script_path, _REPO)
        pytest.fail(
            f"Production script {rel} failed AST parse — this is the "
            f"syntax-regression class fe3772b root-level + this test's "
            f"subdirectory extension are designed to catch.\n"
            f"  SyntaxError: {exc}"
        )


def test_production_script_enumeration_nonempty_and_covers_known_subdirs():
    """Sanity: enumeration must find the known subdirectory surface that
    motivated this test. If enumeration drops to 0 or fails to find the
    SSOT lane, the glob is broken + the parametrize would silently skip
    everything (the same class of risk M8 closed for scripts/tests itself)."""
    scripts = _production_python_scripts()
    # Pin >= 60 as a floor that catches "glob broke silently"
    # without false-failing if some files are removed/renamed.
    assert len(scripts) >= 60, (
        f"Expected >= 60 production .py files across root + scripts + pipelines; "
        f"found {len(scripts)}. Glob may be broken; parametrize would silently skip."
    )

    # Specific sentinels: each major directory must contribute at least one file.
    # Catches the case where one directory's glob pattern stops matching (e.g.,
    # someone reorganizes scripts/ into scripts/lib/ and the glob misses it).
    by_dir = {
        "scripts": False, "gem_pipeline": False, "strict_c_pipeline": False,
        "english_meaning_pipeline": False,
    }
    for path in scripts:
        rel = os.path.relpath(path, _REPO)
        parts = rel.split(os.sep)
        if parts[0] in by_dir:
            by_dir[parts[0]] = True
    missing = [d for d, found in by_dir.items() if not found]
    assert not missing, (
        f"Enumeration missing files from these directories: {missing}. "
        f"The directory glob may have broken; sp's MED target scripts/ MUST be covered."
    )

    root_scripts = [
        path for path in glob.glob(os.path.join(_REPO, "*.py"))
        if os.path.isfile(path)
    ]
    assert root_scripts == [], (
        f"Root-level Python scripts should be sorted into scripts/: {root_scripts}"
    )

    # Specific sentinel: compute_difficulty.py (c-strict T00:14Z MED rewrite target)
    # MUST be in the enumeration. This is THE file the next substantive agent-lane
    # commit will edit; protect it explicitly.
    compute_difficulty = os.path.join(_REPO, "scripts", "compute_difficulty.py")
    assert compute_difficulty in scripts, (
        f"Sentinel file scripts/compute_difficulty.py not in enumeration — "
        f"this is the c-strict T00:14Z MED rewrite target; AST-parse pin is "
        f"explicitly load-bearing for upcoming edits."
    )
