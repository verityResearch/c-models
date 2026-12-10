"""Phase 0 scaffold for thought-trace calibration."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from audits.thought_trace_calibration import (  # noqa: E402
    calibrate,
    load_default_deterministic_check,
)


def test_calibrate_reports_reject_rate_and_sample_rejects():
    samples = [
        {"id": "ok", "reasoning": "valid", "code": "int f(void){return 1;}", "testbench": ""},
        {"id": "bad-det", "reasoning": "unsupported", "code": "int f(void){return 1;}", "testbench": ""},
        {"id": "bad-judge", "reasoning": "lucky", "code": "int f(void){return 1;}", "testbench": ""},
    ]

    def deterministic(reasoning, code, testbench):
        del code, testbench
        return {"rejected": reasoning == "unsupported", "reasons": ["unsupported"]}

    def judge(instruction, reasoning, code, testbench):
        del instruction, code, testbench
        if reasoning == "lucky":
            return {"verdict": "reject", "flaws": ["lucky guess"]}
        return {"verdict": "pass", "flaws": []}

    report = calibrate(samples, deterministic, judge, sample_limit=1)

    assert report["total"] == 3
    assert report["rejected"] == 2
    assert report["reject_rate"] == 2 / 3
    assert report["reject_ids"] == ["bad-det", "bad-judge"]
    assert report["sample_rejects"] == [{
        "id": "bad-det",
        "deterministic_reasons": ["unsupported"],
        "judge_verdict": "pass",
        "judge_flaws": [],
    }]


def test_calibrate_is_read_only_when_no_judge_supplied():
    report = calibrate(
        [{"reasoning": "x", "code": "c", "testbench": "t"}],
        lambda reasoning, code, testbench: {"rejected": False, "reasons": []},
        judge_check=None,
    )

    assert report["total"] == 1
    assert report["rejected"] == 0
    assert report["reject_ids"] == []


def test_default_deterministic_check_uses_strict_c_thought_trace():
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    check = load_default_deterministic_check(repo)

    result = check(
        "The testbench exercises the zero input.",
        "int inc(int n) { return n + 1; }",
        "int inc(int); int main(void){ return inc(4) == 5 ? 0 : 1; }",
    )

    assert result["rejected"] is True
