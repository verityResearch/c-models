"""Tests for the protected-free English-judge output-contract precheck."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import stat
import sys
from typing import Any, Iterator

import pytest

import judge_output_contract_precheck as precheck
import run_holdout_v2_semantic_adversarial_pilot as semantic_runner
import run_holdout_v2_thought_pilot as thought_runner


class _Response:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self, amount: int = -1) -> bytes:
        if amount < 0:
            return self._body
        return self._body[:amount]


def _body(content: str, *, finish_reason: str = "stop") -> bytes:
    return json.dumps({
        "choices": [{
            "message": {"content": content},
            "finish_reason": finish_reason,
        }],
        "usage": {"completion_tokens": 1},
        "timings": {"predicted_ms": 1.0},
        "system_fingerprint": "test-runtime",
    }, sort_keys=True).encode("utf-8")


def _content(value: dict[str, Any]) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _install_responses(
    monkeypatch: pytest.MonkeyPatch,
    *,
    semantic: list[bytes] | None = None,
    thought: list[bytes] | None = None,
) -> None:
    response_rows: Iterator[bytes] = iter([
        *(semantic or []),
        *(thought or []),
    ])

    def urlopen(_request: object, timeout: float) -> _Response:
        assert timeout > 0
        return _Response(next(response_rows))

    # Both runners import the same urllib.request module object.
    monkeypatch.setattr(semantic_runner.request, "urlopen", urlopen)


def _all_success(monkeypatch: pytest.MonkeyPatch) -> None:
    # Deliberately wrong verdicts prove the gate measures shape, not capability.
    _install_responses(
        monkeypatch,
        semantic=[
            _body(_content({"passed": False, "errors": ["wrong"]})),
            _body(_content({
                "indictment": "wrong",
                "defense": "wrong",
                "passed": False,
                "reasoning": "wrong",
            })),
        ],
        thought=[_body(_content({
            "derives": False,
            "rule_used": False,
            "errors": ["wrong"],
        }))],
    )


def _build(
    monkeypatch: pytest.MonkeyPatch,
    *,
    role: str = precheck.ROLE_ALL,
) -> dict[str, Any]:
    _all_success(monkeypatch)
    return precheck.build_report(
        candidate_id="candidate-v1",
        model_name="candidate-model",
        role_selection=role,
        endpoint="http://127.0.0.1:9210",
        timeout=10.0,
    )


def test_all_role_pass_requires_shape_not_verdict_correctness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = _build(monkeypatch)

    assert report["format_contract_passed"] is True
    assert report["development_screen_allowed"] is True
    assert report["verdict_correctness_ignored"] is True
    assert report["metrics"] == {
        "selected_layers": ["semantic", "adversarial", "thought"],
        "call_count": 3,
        "judged_count": 3,
        "output_failure_count": 0,
        "transport_failure_count": 0,
    }
    assert report["calls"][0]["result"]["correct"] is False
    assert report["calls"][2]["result"]["correct"] is False
    assert precheck.validate_report(report) == report


def test_strict_json_output_failure_is_sealed_as_a_failed_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_responses(
        monkeypatch,
        semantic=[
            _body('```json\n{"passed":true,"errors":[]}\n```'),
            _body(_content({
                "indictment": "none",
                "defense": "valid",
                "passed": True,
                "reasoning": "valid",
            })),
        ],
    )
    report = precheck.build_report(
        candidate_id="fenced",
        model_name="candidate-model",
        role_selection=precheck.SEMANTIC_ROLE,
        endpoint="http://127.0.0.1:9210",
        timeout=10.0,
    )

    assert report["format_contract_passed"] is False
    assert report["metrics"]["output_failure_count"] == 1
    assert precheck.validate_report(report) == report


def test_duplicate_json_keys_fail_the_output_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_responses(
        monkeypatch,
        semantic=[
            _body('{"passed":true,"passed":false,"errors":[]}'),
            _body(_content({
                "indictment": "none",
                "defense": "valid",
                "passed": True,
                "reasoning": "valid",
            })),
        ],
    )
    report = precheck.build_report(
        candidate_id="duplicate",
        model_name="candidate-model",
        role_selection=precheck.SEMANTIC_ROLE,
        endpoint="http://127.0.0.1:9210",
    )

    assert report["format_contract_passed"] is False
    assert report["calls"][0]["result"]["status"] == "output_failure"


def test_transport_failure_fails_closed_and_replays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(_request: object, timeout: float) -> _Response:
        raise TimeoutError(f"timed out after {timeout}")

    monkeypatch.setattr(thought_runner.request, "urlopen", fail)
    report = precheck.build_report(
        candidate_id="timeout",
        model_name="candidate-model",
        role_selection=precheck.THOUGHT_ROLE,
        endpoint="http://127.0.0.1:9210",
        timeout=1.0,
    )

    assert report["format_contract_passed"] is False
    assert report["metrics"]["transport_failure_count"] == 1
    assert report["transport_failure_independently_attested"] is False
    assert precheck.validate_report(report) == report


@pytest.mark.parametrize(
    "mutation",
    [
        lambda value: value.update({"judge_authority_granted": True}),
        lambda value: value["metrics"].update({"judged_count": 2}),
        lambda value: value["format_fixture"].update({"response": "drift"}),
        lambda value: value["source_bindings"]["precheck_source"].update(
            {"sha256": "0" * 64}),
        lambda value: value["calls"][0]["result"]["raw_output"].update(
            {"passed": True}),
    ],
)
def test_report_tampering_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    mutation: Any,
) -> None:
    report = _build(monkeypatch)
    tampered = copy.deepcopy(report)
    mutation(tampered)

    with pytest.raises(ValueError):
        precheck.validate_report(tampered)


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://127.0.0.1:9210",
        "http://127.0.0.1:9210/",
        "http://example.com:9210",
        "http://LOCALHOST:9210",
    ],
)
def test_endpoint_must_be_canonical_loopback_http(endpoint: str) -> None:
    with pytest.raises(ValueError):
        precheck.build_report(
            candidate_id="bad-endpoint",
            model_name="candidate-model",
            role_selection=precheck.THOUGHT_ROLE,
            endpoint=endpoint,
        )


def test_sealed_pass_is_role_endpoint_and_model_bound(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    report = _build(monkeypatch, role=precheck.SEMANTIC_ROLE)
    artifact = precheck._publish_sealed(tmp_path / "precheck.json", report)

    binding = precheck.require_passing_precheck(
        artifact,
        required_role=precheck.SEMANTIC_ROLE,
        endpoint="http://127.0.0.1:9210",
        model_name="candidate-model",
    )

    assert binding["path"] == str(artifact)
    assert stat.S_IMODE(artifact.stat().st_mode) == 0o444
    with pytest.raises(ValueError, match="required role"):
        precheck.require_passing_precheck(
            artifact,
            required_role=precheck.THOUGHT_ROLE,
            endpoint="http://127.0.0.1:9210",
            model_name="candidate-model",
        )
    with pytest.raises(ValueError, match="endpoint"):
        precheck.require_passing_precheck(
            artifact,
            required_role=precheck.SEMANTIC_ROLE,
            endpoint="http://127.0.0.1:9211",
            model_name="candidate-model",
        )
    with pytest.raises(ValueError, match="model"):
        precheck.require_passing_precheck(
            artifact,
            required_role=precheck.SEMANTIC_ROLE,
            endpoint="http://127.0.0.1:9210",
            model_name="other-model",
        )


def test_publish_sealed_ignores_restrictive_umask(tmp_path: Path) -> None:
    output = tmp_path / "precheck.json"
    previous_umask = os.umask(0o077)
    try:
        precheck._publish_sealed(output, {"value": 1})
    finally:
        os.umask(previous_umask)

    assert stat.S_IMODE(os.lstat(output).st_mode) == 0o444
    assert not list(tmp_path.glob(".judge-publish-*.tmp"))


def test_publish_sealed_fstat_failure_closes_fd_and_leaves_public_retryable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "precheck.json"
    real_close = os.close
    closed: list[int] = []

    def fail_fstat(_descriptor: int) -> os.stat_result:
        raise OSError("forced fstat failure")

    def record_close(descriptor: int) -> None:
        closed.append(descriptor)
        real_close(descriptor)

    with monkeypatch.context() as patch:
        patch.setattr(precheck.os, "fstat", fail_fstat)
        patch.setattr(precheck.os, "close", record_close)
        with pytest.raises(OSError, match="forced fstat failure") as raised:
            precheck._publish_sealed(output, {"value": 1})

    assert len(closed) == 1
    assert not output.exists()
    staging = list(tmp_path.glob(".judge-publish-*.tmp"))
    assert len(staging) == 1
    assert "identity unavailable" in "\n".join(raised.value.__notes__)
    staging[0].unlink()
    precheck._publish_sealed(output, {"value": 2})


def test_publish_sealed_prelink_failure_cleans_staging_and_allows_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "precheck.json"
    validate = precheck._validate_sealed_publication
    with monkeypatch.context() as patch:
        patch.setattr(
            precheck,
            "_validate_sealed_publication",
            lambda *_args: (_ for _ in ()).throw(
                ValueError("forced failure")),
        )
        with pytest.raises(ValueError, match="forced failure"):
            precheck._publish_sealed(output, {"value": 1})

    assert not output.exists()
    assert not list(tmp_path.glob(".judge-publish-*.tmp"))
    precheck._publish_sealed(output, {"value": 2})
    validate(output, os.lstat(output))


def test_publish_sealed_preserves_destination_inserted_before_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "precheck.json"
    real_link = os.link

    def insert_destination_then_link(
        source: os.PathLike[str], destination: os.PathLike[str],
        *, follow_symlinks: bool = True,
    ) -> None:
        Path(destination).write_text("inserted", encoding="utf-8")
        real_link(
            source, destination, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(precheck.os, "link", insert_destination_then_link)
    with pytest.raises(FileExistsError):
        precheck._publish_sealed(output, {"value": 1})

    assert output.read_text(encoding="utf-8") == "inserted"
    assert not list(tmp_path.glob(".judge-publish-*.tmp"))


def test_publish_sealed_postlink_replacement_is_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "precheck.json"
    validate = precheck._validate_sealed_publication

    def replace_public_destination(
        path: Path, created: os.stat_result, expected_links: int = 1,
    ) -> None:
        if path == output:
            path.unlink()
            path.write_text("replacement", encoding="utf-8")
            raise ValueError("forced post-link replacement")
        validate(path, created, expected_links)

    monkeypatch.setattr(
        precheck, "_validate_sealed_publication", replace_public_destination)
    with pytest.raises(ValueError, match="forced post-link replacement"):
        precheck._publish_sealed(output, {"value": 1})

    assert output.read_text(encoding="utf-8") == "replacement"
    assert not list(tmp_path.glob(".judge-publish-*.tmp"))


def test_publish_sealed_directory_fsync_failure_leaves_committed_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "precheck.json"
    real_fstat = os.fstat
    real_fsync = os.fsync

    def fail_directory_fsync(descriptor: int) -> None:
        if stat.S_ISDIR(real_fstat(descriptor).st_mode):
            raise OSError("forced directory fsync failure")
        real_fsync(descriptor)

    with monkeypatch.context() as patch:
        patch.setattr(precheck.os, "fsync", fail_directory_fsync)
        with pytest.raises(OSError, match="forced directory fsync failure"):
            precheck._publish_sealed(output, {"value": 1})

    assert stat.S_IMODE(os.lstat(output).st_mode) == 0o444
    assert output.read_bytes() == b'{\n  "value": 1\n}\n'
    assert not list(tmp_path.glob(".judge-publish-*.tmp"))
    with pytest.raises(FileExistsError):
        precheck._publish_sealed(output, {"value": 2})
    assert output.read_bytes() == b'{\n  "value": 1\n}\n'


def test_publish_sealed_refuses_overwrite_and_preserves_existing(
    tmp_path: Path,
) -> None:
    output = tmp_path / "precheck.json"
    output.write_text("existing", encoding="utf-8")

    with pytest.raises(FileExistsError):
        precheck._publish_sealed(output, {"value": 1})

    assert output.read_text(encoding="utf-8") == "existing"
    assert not list(tmp_path.glob(".judge-publish-*.tmp"))


def test_combined_precheck_cannot_substitute_for_role_specific_artifact(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    report = _build(monkeypatch, role=precheck.ROLE_ALL)
    artifact = precheck._publish_sealed(tmp_path / "combined.json", report)

    with pytest.raises(ValueError, match="exactly match"):
        precheck.require_passing_precheck(
            artifact,
            required_role=precheck.SEMANTIC_ROLE,
            endpoint="http://127.0.0.1:9210",
            model_name="candidate-model",
        )


def test_failed_artifact_cannot_unlock_full_screen(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def fail(*_args: object, **_kwargs: object) -> _Response:
        raise TimeoutError("down")

    monkeypatch.setattr(thought_runner.request, "urlopen", fail)
    report = precheck.build_report(
        candidate_id="failed",
        model_name="candidate-model",
        role_selection=precheck.THOUGHT_ROLE,
        endpoint="http://127.0.0.1:9210",
    )
    artifact = precheck._publish_sealed(tmp_path / "failed.json", report)

    with pytest.raises(ValueError, match="did not pass"):
        precheck.require_passing_precheck(
            artifact,
            required_role=precheck.THOUGHT_ROLE,
            endpoint="http://127.0.0.1:9210",
            model_name="candidate-model",
        )


def test_runner_clis_require_both_format_prechecks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for runner in (semantic_runner, thought_runner):
        monkeypatch.setattr(sys, "argv", [
            str(Path(runner.__file__).name),
            "--pilot", "missing.json",
            "--endpoint", "http://127.0.0.1:9210",
            "--output", "unused.json",
        ])
        with pytest.raises(SystemExit) as exc_info:
            runner.main()
        assert exc_info.value.code == 2
