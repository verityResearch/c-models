#!/usr/bin/env python3
"""Publish corrected metrics from an immutable thought-pilot result report."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from holdout_v2_builder_common import canonical_sha256, publish_json_exclusive


def corrected_report(report: dict[str, Any], source_sha256: str) -> dict[str, Any]:
    if report.get("schema") != "english-thought-judge-diagnostic-report-v1":
        raise ValueError("source thought report schema is invalid")
    results = report.get("results")
    if not isinstance(results, list) or report.get("results_sha256") != canonical_sha256(results):
        raise ValueError("source thought report results are invalid")
    judged = [row for row in results if row.get("status") == "judged"]
    metrics = {
        "case_count": len(results),
        "judged_count": len(judged),
        "correct_count": sum(row.get("correct") is True for row in judged),
        "derives_correct_count": sum(
            row.get("derives_correct") is True for row in judged),
        "rule_used_correct_count": sum(
            row.get("expected_rule_used") is not None
            and row.get("rule_used_correct") is True for row in judged),
        "rule_used_scored_count": sum(
            row.get("expected_rule_used") is not None for row in judged),
        "output_failure_count": sum(
            row.get("status") == "output_failure" for row in results),
        "transport_failure_count": sum(
            row.get("status") == "transport_failure" for row in results),
    }
    corrected = dict(report)
    corrected["schema"] = "english-thought-judge-diagnostic-report-v2"
    corrected["source_report_sha256"] = source_sha256
    corrected["metric_correction"] = (
        "rule_used_correct_count excludes expected_rule_used=null rows")
    corrected["metrics"] = metrics
    corrected["report_body_sha256"] = canonical_sha256({
        key: value for key, value in corrected.items()
        if key != "report_body_sha256"
    })
    return corrected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    source = Path(args.input)
    raw = source.read_bytes()
    report = json.loads(raw)
    corrected = corrected_report(report, hashlib.sha256(raw).hexdigest())
    output = publish_json_exclusive(args.output, corrected)
    print(f"Corrected thought report saved to {output}")
    print(json.dumps(corrected["metrics"], sort_keys=True))


if __name__ == "__main__":
    main()
