"""Hostile tests for the D-20260829-04 denial-only publisher."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest


HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import publish_english_judge_conversion_review as publisher  # noqa: E402


@pytest.mark.parametrize("operation", publisher.GOVERNED_OPERATIONS)
def test_public_cli_denies_before_any_operand_read_or_publication(
    operation: str,
    tmp_path: Path,
) -> None:
    output = tmp_path / f"{operation}.json"
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-S",
            str(SCRIPTS / "publish_english_judge_conversion_review.py"),
            operation,
            "--input",
            str(tmp_path / "missing-protected-input"),
            "--key",
            str(tmp_path / "missing-private-key"),
            "--url",
            "https://invalid.example/review",
            "--output",
            str(output),
        ],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert result.returncode == 2
    assert result.stdout == ""
    assert publisher.DENIAL_MESSAGE in result.stderr
    assert not output.exists()


@pytest.mark.parametrize("operation", ("request", "accept", "result"))
def test_public_api_denies_and_unknown_operations_fail_closed(
    operation: str,
) -> None:
    with pytest.raises(
        publisher.ProductionPublicationDenied,
        match="publication is disabled",
    ):
        publisher.refuse_governed_operation(operation)
    with pytest.raises(ValueError, match="unknown governed operation"):
        publisher.refuse_governed_operation("synthetic")


@pytest.mark.parametrize(
    "operation", ("request", "publish", "sign", "accept", "result")
)
def test_public_main_cannot_reach_filesystem_or_test_publisher(
    operation: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("public denial crossed an operand boundary")

    monkeypatch.setattr("builtins.open", forbidden)
    output = tmp_path / "must-not-exist.json"
    assert publisher.main([
        operation,
        "--input",
        str(tmp_path / "must-not-read"),
        "--key",
        str(tmp_path / "must-not-read-key"),
        "--output",
        str(output),
    ]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert publisher.DENIAL_MESSAGE in captured.err
    assert not output.exists()
