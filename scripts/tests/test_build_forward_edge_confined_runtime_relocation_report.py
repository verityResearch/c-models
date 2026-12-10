"""Tests for the live-owned confined runtime-relocation report builder."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest

from audits import build_forward_edge_confined_runtime_relocation_report as BUILDER


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("ascii")).hexdigest()


def _summary_capture(index: int) -> dict[str, Any]:
    capture: dict[str, Any] = {}
    for field in BUILDER._STABLE_FIELDS:
        if field == "container_image":
            capture[field] = "sha256:" + "1" * 64
        elif field == "runtime_control_target_policy_sha256":
            capture[field] = (
                BUILDER.f6_probe
                ._EXPECTED_CONFINED_RUNTIME_CONTROL_TARGET_POLICY_SHA256
            )
        elif field == "runtime_reserved_pltgot_policy_sha256":
            capture[field] = (
                BUILDER.f6_probe
                ._EXPECTED_CONFINED_RUNTIME_RESERVED_PLTGOT_POLICY_SHA256
            )
        elif field.endswith("sha256"):
            capture[field] = _digest(field)
        else:
            capture[field] = 100
    capture.update({
        "plan_sha256": _digest(f"plan-{index}"),
        "decoder_seal_sha256": _digest(f"decoder-{index}"),
        "runtime_relocation_state_sha256": _digest(f"state-{index}"),
        "trace": {
            "runtime_relocation_state_evidence": {
                "snapshot_pid": 1000 + index,
                "snapshot_start_time_ticks": 2000 + index,
                "snapshot_sha256": _digest(f"snapshot-{index}"),
                "runtime_object_seal_sha256": _digest(f"object-{index}"),
            },
        },
    })
    return capture


def _run_summary_build(
    monkeypatch: pytest.MonkeyPatch,
    captures: list[dict[str, Any]] | None = None,
) -> tuple[BUILDER._OwnedReport, tuple[BUILDER._OwnedCapture, ...]]:
    supplied = captures or [_summary_capture(index) for index in range(3)]
    calls = 0

    def run_probe(**_kwargs: Any) -> dict[str, Any]:
        nonlocal calls
        capture = supplied[calls]
        calls += 1
        return capture

    monkeypatch.setattr(BUILDER.f6_probe, "run_probe", run_probe)
    monkeypatch.setattr(
        BUILDER,
        "_validate_capture",
        lambda capture, **_kwargs: capture,
    )
    return BUILDER.run_live_report_build(
        container_image="image", cc="gcc", timeout=60.0
    )


def test_live_build_owns_exactly_three_confined_calibration_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    captures = tuple(_summary_capture(index) for index in range(3))

    def run_probe(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return captures[len(calls) - 1]

    monkeypatch.setattr(BUILDER.f6_probe, "run_probe", run_probe)
    monkeypatch.setattr(
        BUILDER,
        "_validate_capture",
        lambda capture, **_kwargs: capture,
    )

    report, observed = BUILDER.run_live_report_build(
        container_image="image", cc="gcc", timeout=60.0
    )
    document = BUILDER._strict_json_object(report._attest(), "test report")

    assert [BUILDER._owned_capture_payload(item) for item in observed] == list(
        captures
    )
    assert document["run_count"] == 3
    assert calls == [
        {
            "container_image": "image",
            "cc": "gcc",
            "timeout": 60.0,
            "profile": "confined-eager",
            "confined_runtime_relocation_calibration": True,
        }
    ] * 3


def test_cli_rejects_capture_file_inputs(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        BUILDER.main(["--capture", "forged.json", "--output", "out.json"])

    assert exc_info.value.code == 2
    assert "unrecognized arguments: --capture forged.json" in capsys.readouterr().err


@pytest.mark.parametrize(
    "payload",
    (
        {"verifier_authority": True},
        {"test_evolution_authority": False},
        {"verification": {"success": True}},
        {"nested": [{"reward": 1.0}]},
        {"mystery_authority": False},
    ),
)
def test_authority_and_verdict_injection_rejects(payload: object) -> None:
    with pytest.raises(
        BUILDER.ConfinedRuntimeRelocationReportError,
        match="authority|verdict",
    ):
        BUILDER._reject_authority_or_verdict_injection(payload)


def test_report_requires_stable_fresh_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report, _captures = _run_summary_build(monkeypatch)
    document = BUILDER._strict_json_object(report._attest(), "test report")

    assert document["schema"] == BUILDER._REPORT_SCHEMA
    assert document["run_count"] == 3
    assert len(document["runs"]) == 3
    assert document["authority"]["non_authoritative"] is True
    assert document["authority"]["verifier_authority"] is False
    assert document["authority"]["rollout_authority"] is False

    unstable = [_summary_capture(index) for index in range(3)]
    unstable[2]["runtime_relocation_count"] += 1
    with pytest.raises(
        BUILDER.ConfinedRuntimeRelocationReportError,
        match="unstable runtime_relocation_count",
    ):
        _run_summary_build(monkeypatch, unstable)

    replayed = [_summary_capture(index) for index in range(3)]
    replayed[2]["plan_sha256"] = replayed[1]["plan_sha256"]
    with pytest.raises(
        BUILDER.ConfinedRuntimeRelocationReportError,
        match="replayed|fresh",
    ):
        _run_summary_build(monkeypatch, replayed)


def test_report_rejects_pin_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    captures = [_summary_capture(index) for index in range(3)]
    for capture in captures:
        capture["runtime_control_target_policy_sha256"] = "0" * 64

    with pytest.raises(
        BUILDER.ConfinedRuntimeRelocationReportError,
        match="control-target policy pin differs",
    ):
        _run_summary_build(monkeypatch, captures)


def test_caller_dicts_and_forged_mints_cannot_publish(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captures = tuple(
        BUILDER._strict_json_object(
            BUILDER._canonical_bytes(_summary_capture(index)),
            f"saved capture {index}",
        )
        for index in range(3)
    )
    for removed_surface in (
        "_mint_live_capture", "_CAPTURE_TOKEN", "_retain_mint", "_MINTS",
    ):
        assert not hasattr(BUILDER, removed_surface)
    with pytest.raises(
        BUILDER.ConfinedRuntimeRelocationReportError,
        match="direct live results|provenance-minted",
    ):
        BUILDER.build_report_document(captures)  # type: ignore[arg-type]

    forged = []
    for capture in captures:
        item = object.__new__(BUILDER._OwnedCapture)
        item._raw = BUILDER._canonical_bytes(capture)
        item._sha256 = hashlib.sha256(item._raw).hexdigest()
        item._witness = object()
        forged.append(item)
    with pytest.raises(
        BUILDER.ConfinedRuntimeRelocationReportError,
        match="provenance",
    ):
        BUILDER.build_report_document(tuple(forged))
    with pytest.raises(
        BUILDER.ConfinedRuntimeRelocationReportError,
        match="provenance",
    ):
        BUILDER._mint_owned_report(
            tuple(forged),
        )

    _report, genuine = _run_summary_build(monkeypatch)
    with pytest.raises(TypeError):
        BUILDER._mint_owned_report(
            {
                "schema": BUILDER._REPORT_SCHEMA,
                "run_count": 3,
                "authority": {"verifier_authority": True},
            },
            genuine,
        )

    with pytest.raises(TypeError, match="minted by live acquisition"):
        BUILDER._OwnedCapture(b"{}")
    with pytest.raises(TypeError, match="minted by live summarization"):
        BUILDER._OwnedReport({"run_count": 3})
    with pytest.raises(
        BUILDER.ConfinedRuntimeRelocationReportError,
        match="provenance-minted live report",
    ):
        BUILDER._write_new_report(
            tmp_path / "forged.json",
            {"run_count": 3},  # type: ignore[arg-type]
        )


def test_owned_capture_freezes_caller_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        BUILDER,
        "_validate_capture",
        lambda capture, **_kwargs: capture,
    )
    source = _summary_capture(0)
    _report, captures = _run_summary_build(monkeypatch, [
        source,
        _summary_capture(1),
        _summary_capture(2),
    ])
    owned = captures[0]
    source["runtime_relocation_count"] = -1

    assert BUILDER._owned_capture_payload(owned)[
        "runtime_relocation_count"
    ] == 100


def test_external_mint_registry_rejects_full_field_morphs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_report, first_captures = _run_summary_build(monkeypatch)
    first_capture, second_capture = first_captures[:2]
    first_capture._raw = second_capture._raw
    first_capture._sha256 = second_capture._sha256
    first_capture._witness = second_capture._witness
    with pytest.raises(
        BUILDER.ConfinedRuntimeRelocationReportError,
        match="provenance",
    ):
        _ = first_capture.sha256

    second_report, _second_captures = _run_summary_build(
        monkeypatch,
        [_summary_capture(index + 3) for index in range(3)],
    )
    first_report._raw = second_report._raw
    first_report._sha256 = second_report._sha256
    first_report._run_count = second_report._run_count
    first_report._witness = second_report._witness
    with pytest.raises(
        BUILDER.ConfinedRuntimeRelocationReportError,
        match="provenance",
    ):
        first_report._attest()


def test_report_publication_is_canonical_and_no_overwrite(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    output = tmp_path / "report.json"
    report, _captures = _run_summary_build(monkeypatch)
    expected_raw = report._attest()

    assert BUILDER._write_new_report(output, report) == hashlib.sha256(
        expected_raw
    ).hexdigest()
    assert output.read_bytes() == expected_raw
    assert output.stat().st_mode & 0o777 == 0o600

    with pytest.raises(
        BUILDER.ConfinedRuntimeRelocationReportError,
        match="already exists",
    ):
        BUILDER._write_new_report(output, report)
    assert output.read_bytes() == expected_raw


def test_post_link_fsync_failure_rolls_back_destination(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    output = tmp_path / "report.json"
    report, _captures = _run_summary_build(monkeypatch)
    real_fsync = BUILDER.os.fsync
    calls = 0

    def fail_directory_fsync(descriptor: int) -> None:
        nonlocal calls
        calls += 1
        if calls >= 2:
            raise OSError("forced directory fsync failure")
        real_fsync(descriptor)

    monkeypatch.setattr(BUILDER.os, "fsync", fail_directory_fsync)
    with pytest.raises(OSError, match="forced directory fsync failure"):
        BUILDER._write_new_report(output, report)

    assert not output.exists()
    assert not tuple(tmp_path.glob(".*.tmp"))
