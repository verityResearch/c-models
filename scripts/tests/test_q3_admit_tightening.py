"""Pin Q3 near-const-stub admission measurement helpers."""

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "_q3", ROOT / "scripts" / "audits" / "q3_admit_tightening.py"
)
q3 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(q3)


def test_near_const_stub_rejects_when_boundaries_need_multiple_fallbacks():
    result = q3.near_const_admission(
        static_inputs=[1, 2],
        static_expecteds=[10, 20],
        spec_inputs=[3, 4],
        spec_expecteds=[30, 31],
    )

    assert result["single_admit"] is True
    assert result["multi_admit"] is False
    assert result["fallback_expected_count"] == 2
    assert result["reason"] == "multiple_fallback_expecteds"


def test_near_const_stub_admits_when_unseen_boundaries_share_one_fallback():
    result = q3.near_const_admission(
        static_inputs=[1, 2],
        static_expecteds=[10, 20],
        spec_inputs=[2, 3, 4],
        spec_expecteds=[20, 7, 7],
    )

    assert result["single_admit"] is True
    assert result["multi_admit"] is True
    assert result["fallback_expected_count"] == 1
    assert result["reason"] == "single_fallback_expected"


def test_near_const_stub_rejects_boundary_conflict_with_memorized_input():
    result = q3.near_const_admission(
        static_inputs=[(1, 2, 3)],
        static_expecteds=[6],
        spec_inputs=[(1, 2, 3), (5, 5, 5)],
        spec_expecteds=[7, 9],
    )

    assert result["single_admit"] is True
    assert result["multi_admit"] is False
    assert result["fallback_expected_count"] == 1
    assert result["reason"] == "mapped_conflict"
