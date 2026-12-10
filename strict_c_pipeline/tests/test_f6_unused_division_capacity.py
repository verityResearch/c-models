"""Unused division batteries must not poison comparison-only coverage."""
from unittest.mock import patch
from src.verification import forced_edge_audit as f6


def test_unused_division_preserves_legacy_without_generating_profiles():
    params = [("int", name) for name in ("a", "b", "c", "lo", "hi")]
    with patch.object(f6, "_division_edge_tuples", side_effect=AssertionError("unused")):
        rows = f6._gen_inputs("int", params, "q", include_division_edges=False)
    assert rows
    assert not rows.coverage_gaps
    assert all(key not in f6.SIGNED_DIVISION_OVERFLOW_PAIRS for _, key, _ in rows)


def test_division_generation_remains_default_and_reports_capacity():
    params = [("int", "a"), ("int", "b")]
    with patch.object(f6, "_MAX_DIVISION_PAIR_CASES", 1):
        rows = f6._gen_inputs("int", params, "q")
    assert any(key in f6.SIGNED_DIVISION_OVERFLOW_PAIRS for _, key, _ in rows)
    assert "division probe row capacity reached" in rows.coverage_gaps
