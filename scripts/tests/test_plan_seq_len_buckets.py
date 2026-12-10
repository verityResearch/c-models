"""Pin the read-only seq-len bucket planner."""

import importlib.util
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "_planner", ROOT / "scripts" / "audits" / "plan_seq_len_buckets.py"
)
planner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(planner)


def test_plan_buckets_reports_slot_savings_and_counts():
    report = planner.plan_buckets(
        lengths=[3, 7, 11],
        buckets=[8, 16],
        fixed_seq_len=16,
    )

    assert report["ok"] is True
    assert report["row_count"] == 3
    assert report["real_token_slots"] == 24
    assert report["fixed_token_slots"] == 48
    assert report["bucket_token_slots"] == 32
    assert report["bucket_counts"] == {8: 2, 16: 1}
    assert report["fixed_utilization"] == pytest.approx(0.5)
    assert report["bucket_utilization"] == pytest.approx(0.75)
    assert report["savings_vs_fixed"] == pytest.approx(1 / 3)


def test_plan_buckets_refuses_rows_that_exceed_max_bucket():
    report = planner.plan_buckets(
        lengths=[3, 12],
        buckets=[8],
        fixed_seq_len=16,
    )

    assert report["ok"] is False
    assert report["too_long_count"] == 1
    assert report["too_long_rows"] == [
        {"row_index": 1, "token_length": 12, "required_seq_len": 13}
    ]


def test_parse_buckets_sorts_dedupes_and_rejects_bad_values():
    assert planner.parse_buckets("16,8,8") == [8, 16]

    with pytest.raises(ValueError, match="positive"):
        planner.parse_buckets("0,8")

    with pytest.raises(ValueError, match="ascending"):
        planner.parse_buckets("8")
