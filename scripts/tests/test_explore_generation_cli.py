import os
import sys

import pytest


_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
sys.path.insert(0, _SCRIPTS)

import explore_generation


def test_unknown_source_weight_reports_argparse_error(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc_info:
        explore_generation.main([
            "--out",
            str(tmp_path / "out"),
            "--source-weights",
            '{"composition": 1, "unknown": 1}',
            "--count",
            "1",
            "--max-attempts",
            "1",
        ])

    captured = capsys.readouterr()
    assert exc_info.value.code == 2
    assert "unknown sources" in captured.err
    assert "Traceback" not in captured.err


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--count", "-1"),
        ("--per-file", "0"),
        ("--max-attempts", "-1"),
    ],
)
def test_invalid_numeric_args_report_argparse_error(tmp_path, capsys, flag, value):
    with pytest.raises(SystemExit) as exc_info:
        explore_generation.main([
            "--out",
            str(tmp_path / "out"),
            flag,
            value,
        ])

    captured = capsys.readouterr()
    assert exc_info.value.code == 2
    assert flag in captured.err
    assert "Traceback" not in captured.err


@pytest.mark.parametrize("value", ["nan", "inf"])
def test_invalid_min_score_reports_argparse_error(tmp_path, capsys, value):
    with pytest.raises(SystemExit) as exc_info:
        explore_generation.main([
            "--out",
            str(tmp_path / "out"),
            "--min-score",
            value,
            "--count",
            "1",
            "--max-attempts",
            "1",
        ])

    captured = capsys.readouterr()
    assert exc_info.value.code == 2
    assert "--min-score" in captured.err
    assert "Traceback" not in captured.err
