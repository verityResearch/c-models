"""Regression for null-tier metric correction."""

import recompute_holdout_v2_thought_report as recompute
from holdout_v2_builder_common import canonical_sha256


def test_unscored_rule_rows_do_not_enter_correct_numerator():
    results = [
        {"status": "judged", "correct": True, "derives_correct": True,
         "expected_rule_used": None, "rule_used_correct": True},
        {"status": "judged", "correct": True, "derives_correct": True,
         "expected_rule_used": False, "rule_used_correct": True},
    ]
    report = {"schema": "english-thought-judge-diagnostic-report-v1",
              "results_sha256": canonical_sha256(results), "results": results}
    corrected = recompute.corrected_report(report, "a" * 64)
    assert corrected["metrics"]["rule_used_correct_count"] == 1
    assert corrected["metrics"]["rule_used_scored_count"] == 1
