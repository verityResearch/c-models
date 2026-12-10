"""Static F6 proof-shape pins for the bounded affine generator family."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS = str(_REPO_ROOT / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from topic_families.family_affine import family_affine  # noqa: E402
from src.verification import forced_edge_audit as f6  # noqa: E402


_CURRENT_MAPPED_ROWS = (
    (400, 0),
    (500, 1),
    (600, 2),
    (700, 3),
)


def _static_f6_profile(code: str) -> tuple[tuple[str, ...], int]:
    """Return producer-visible F6 coverage gaps and requested probe rows."""
    gaps: list[str] = []
    requested = 0
    for name in f6._target_names(code, None):
        signature = f6._parse_sig(code, name)
        if signature is None:
            continue
        return_type, parameters = signature
        priorities = f6._division_priority_pairs(code, parameters, name)
        gaps.extend(priorities.unresolved)
        division_surface = bool(priorities.reachable_expressions)
        rows = f6._gen_inputs(
            return_type,
            parameters,
            name,
            priorities,
            include_constant_division_fallback=division_surface,
            division_types=f6._resolve_division_param_types(
                code, parameters, name
            ),
            source_code=code,
            include_negative_edges=bool(
                len(parameters) == 1
                and f6._is_scalar_int(parameters[0][0])
            ),
        )
        gaps.extend(rows.coverage_gaps)
        requested += len(rows)
    return tuple(gaps), requested


@pytest.mark.parametrize(("index", "complexity"), _CURRENT_MAPPED_ROWS)
def test_affine_current_rows_have_bounded_unsigned_source_shape(
    index: int, complexity: int
) -> None:
    code = family_affine(index, complexity=complexity)["code"]

    assert code.count("int seed_rem = seed %") == 1
    assert "unsigned int seed_base = (unsigned int)seed_rem;" in code
    assert "raw += (unsigned int)i;" in code
    assert "raw = (raw + (int)i) %" not in code
    assert "static int affine_" not in code
    assert "mapped *=" in code
    assert "while (mapped >=" in code
    assert "mapped %" not in code
    if complexity == 2:
        assert "if ((i & 1U) == 0U)" in code


@pytest.mark.parametrize(("index", "complexity"), _CURRENT_MAPPED_ROWS)
def test_affine_current_rows_have_complete_static_f6_profiles(
    index: int, complexity: int
) -> None:
    code = family_affine(index, complexity=complexity)["code"]

    gaps, requested = _static_f6_profile(code)

    assert gaps == ()
    assert requested == 7
