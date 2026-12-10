"""Tests for exact-production semantic/adversarial judge diagnostics."""

from __future__ import annotations

import base64
import copy
import hashlib
import json
from pathlib import Path

import pytest

import replay_holdout_v2_semantic_adversarial_report as independent_replay
import run_holdout_v2_semantic_adversarial_pilot as runner


class _SourceAuthority:
    def __init__(self) -> None:
        self.rendered: list[tuple[str, str, str, str, str]] = []
        self.unchanged_checks = 0

    def render_case_prompts(
        self,
        layer: str,
        *,
        instruction: str,
        response: str,
        thought: str,
        marker: str,
    ) -> tuple[str, str]:
        self.rendered.append((layer, instruction, response, thought, marker))
        return f"system:{layer}:{marker}", f"user:{instruction}:{response}"

    def role_contract(self, role: str) -> dict[str, object]:
        assert role == runner.SEMANTIC_ROLE
        return {
            "renderer": "english-judge-renderer-v1",
            "renderer_sha256": "1" * 64,
            "prompt_sha256": "2" * 64,
            "response_schema_sha256": "3" * 64,
        }

    def render_bound_case_prompts(
        self,
        layer: str,
        *,
        instruction: str,
        response: str,
        thought: str,
        system_prompt: str,
    ) -> tuple[str, str]:
        marker = system_prompt.rsplit(":", 1)[-1]
        return self.render_case_prompts(
            layer,
            instruction=instruction,
            response=response,
            thought=thought,
            marker=marker,
        )

    def assert_unchanged(self) -> None:
        self.unchanged_checks += 1


def _case(case_id: str = "case-a", expected_pass: bool = True) -> dict:
    return {
        "case_id": case_id,
        "pair_id": "pair-a",
        "expected_pass": expected_pass,
        "family_name": "family-a",
        "mutation": (
            "none" if expected_pass else "oracle_boolean_polarity_flip"),
        "instruction": "Determine whether P follows.",
        "response": "VALID" if expected_pass else "INVALID",
        "source_fingerprint": "a" * 64,
        "oracle_kind": "entailment",
    }


def _pilot(cases: list[dict]) -> dict:
    return {
        "schema": runner.PILOT_SCHEMA,
        "non_authoritative": True,
        "protected_holdout_excluded": True,
        "pair_count": len({case["pair_id"] for case in cases}),
        "case_count": len(cases),
        "family_count": len({case["family_name"] for case in cases}),
        "valid_response_source": "candidate_response",
        "cases_sha256": runner.canonical_sha256(cases),
        "cases": cases,
    }


def test_v2_natural_pilot_requires_natural_answer_mutation() -> None:
    valid = _case("valid", True)
    invalid = _case("invalid", False)
    pilot = _pilot([valid, invalid])
    pilot["valid_response_source"] = "family_natural_response"
    pilot["cases_sha256"] = runner.canonical_sha256(pilot["cases"])

    with pytest.raises(ValueError, match="mutation catalog"):
        runner.run_pilot(
            pilot, "http://judge.invalid", source_authority=_SourceAuthority(),
            deployment_bindings=_bindings())

    invalid["mutation"] = "natural_answer_polarity_flip"
    pilot["cases_sha256"] = runner.canonical_sha256(pilot["cases"])
    cases = runner._validated_pilot_cases(pilot)
    assert len(cases) == 2


def _bindings() -> dict[str, dict[str, object]]:
    return {
        label: {
            "path": f"/diagnostic/{label}",
            "bytes": 1,
            "sha256": f"{index:x}" * 64,
        }
        for index, label in enumerate(
            sorted(runner.REQUIRED_DEPLOYMENT_BINDINGS), start=1)
    }


def _pair_bindings() -> dict[str, dict[str, object]]:
    return {
        label: {
            "path": f"/diagnostic/{label}",
            "bytes": 1,
            "sha256": f"{index:x}" * 64,
        }
        for index, label in enumerate(
            sorted(runner.ROLE_PAIR_REQUIRED_DEPLOYMENT_BINDINGS), start=1)
    }


def test_role_pair_deployment_bindings_are_replayable() -> None:
    bindings = _pair_bindings()

    assert runner._validated_deployment_bindings(bindings) == bindings
    replayed, observations = independent_replay.validate_bindings(
        bindings, check_files=False)
    assert replayed == bindings
    assert observations == []


def test_incomplete_role_pair_deployment_bindings_fail_closed() -> None:
    bindings = _pair_bindings()
    del bindings["semantic_router_config"]

    with pytest.raises(ValueError, match="role_pair=.*semantic_router_config"):
        runner._validated_deployment_bindings(bindings)
    with pytest.raises(ValueError, match="role_pair=.*semantic_router_config"):
        independent_replay.validate_bindings(bindings, check_files=False)


class _PersistedResponse:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, amount: int = -1) -> bytes:
        return self._body if amount < 0 else self._body[:amount]


def _actual_bindings(
    tmp_path: Path,
) -> tuple[dict[str, dict[str, object]], dict[str, Path]]:
    bindings: dict[str, dict[str, object]] = {}
    paths: dict[str, Path] = {}
    for index, label in enumerate(
            sorted(runner.REQUIRED_DEPLOYMENT_BINDINGS), start=1):
        path = tmp_path / f"{label}.bin"
        body = f"binding-{index}-{label}".encode()
        path.write_bytes(body)
        paths[label] = path
        bindings[label] = {
            "path": str(path.resolve()),
            "bytes": len(body),
            "sha256": hashlib.sha256(body).hexdigest(),
        }
    return bindings, paths


def _persist_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    urlopen,
) -> tuple[Path, Path, dict, list[dict], dict[str, Path]]:
    cases = [_case("valid", True), _case("invalid", False)]
    pilot = _pilot(cases)
    pilot_path = tmp_path / "pilot.json"
    pilot_body = json.dumps(
        pilot, indent=2, sort_keys=True, allow_nan=False) + "\n"
    pilot_path.write_text(pilot_body, encoding="utf-8")
    pilot_sha256 = hashlib.sha256(pilot_body.encode()).hexdigest()
    bindings, binding_paths = _actual_bindings(tmp_path)
    monkeypatch.setattr(runner.request, "urlopen", urlopen)
    with runner.hold_judge_source_authority() as source_authority:
        report = runner.run_pilot(
            pilot,
            "http://judge.invalid",
            source_authority=source_authority,
            workers=1,
            model_name="model-a",
            deployment_bindings=bindings,
        )
        report["pilot_file_sha256"] = pilot_sha256
        runner.validate_report(
            report,
            pilot,
            source_authority=source_authority,
            pilot_file_sha256=pilot_sha256,
        )
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(
        report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report_path, pilot_path, report, cases, binding_paths


def _write_forged_report(tmp_path: Path, name: str, report: dict) -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(
        report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize(
    ("layer", "content", "expected"),
    [
        (
            "semantic",
            {"passed": True, "errors": []},
            True,
        ),
        (
            "adversarial",
            {
                "indictment": "None.",
                "defense": "The entailment holds.",
                "passed": True,
                "reasoning": "All interpretations satisfy it.",
            },
            True,
        ),
    ],
)
def test_parse_layer_output_requires_exact_production_schema(
    layer: str, content: dict, expected: bool,
) -> None:
    assert runner.parse_layer_output(layer, content)["passed"] is expected
    with pytest.raises(ValueError, match="schema mismatch"):
        runner.parse_layer_output(layer, {**content, "extra": "forged"})


def test_parse_message_rejects_duplicate_keys_and_nonfinite_numbers() -> None:
    with pytest.raises(ValueError, match="repeats key"):
        runner._parse_message(
            "semantic",
            {"content": '{"passed":true,"passed":false,"errors":[]}'},
        )
    with pytest.raises(ValueError, match="non-finite"):
        runner._parse_message(
            "semantic",
            {"content": '{"passed":true,"errors":[],"score":NaN}'},
        )


def test_run_layer_transmits_exact_renderer_and_binds_raw_evidence(monkeypatch) -> None:
    authority = _SourceAuthority()
    seen: dict = {}

    class _Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, amount: int = -1) -> bytes:
            body = json.dumps({
                "choices": [{
                    "message": {
                        "content": json.dumps({"passed": True, "errors": []}),
                    },
                    "finish_reason": "stop",
                }],
                "system_fingerprint": "runtime-a",
            }).encode()
            return body if amount < 0 else body[:amount]

    def _urlopen(req, **_kwargs):
        seen.update(json.loads(req.data))
        return _Response()

    monkeypatch.setattr(runner.request, "urlopen", _urlopen)
    row = runner._run_layer(
        _case(), "semantic", "http://judge.invalid", 1.0,
        "model-a", runner.DEFAULT_REQUEST_SEMANTICS, authority,
    )

    assert row["status"] == "judged"
    assert row["correct"] is True
    assert row["raw_output"] == {"passed": True, "errors": []}
    assert runner.base64.b64decode(row["response_body_base64"]) \
        .startswith(b'{"choices"')
    assert row["request_sha256"] == runner.canonical_sha256(row["request"])
    assert row["request_url"] == "http://judge.invalid/v1/chat/completions"
    assert seen == row["request"]
    assert seen["messages"][0]["content"].startswith("system:semantic:")
    assert seen["messages"][1]["content"] == (
        "user:Determine whether P follows.:VALID")
    assert seen["reasoning_effort"] == "none"
    assert seen["response_format"] == {"type": "json_object"}
    assert seen["max_tokens"] == 1024
    assert seen["seed"] == 0
    assert seen["top_p"] == 1.0
    assert seen["top_k"] == 0
    assert seen["stop"] == []
    assert len(authority.rendered[0][-1]) == 16


def test_response_body_limit_is_inclusive_and_oversize_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Response:
        def __init__(self, body: bytes) -> None:
            self.body = body
            self.requested_amount: int | None = None

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, amount: int = -1) -> bytes:
            self.requested_amount = amount
            return self.body if amount < 0 else self.body[:amount]

    exact = _Response(b"x" * runner.MAX_HTTP_RESPONSE_BODY_BYTES)
    assert len(runner._read_response_body(exact)) == (
        runner.MAX_HTTP_RESPONSE_BODY_BYTES)
    assert exact.requested_amount == runner.MAX_HTTP_RESPONSE_BODY_BYTES + 1

    envelope = {
        "choices": [{
            "message": {
                "content": json.dumps({"passed": True, "errors": []}),
            },
            "finish_reason": "stop",
        }],
        "padding": "",
    }
    unpadded = json.dumps(envelope, separators=(",", ":")).encode()
    envelope["padding"] = "x" * (
        runner.MAX_HTTP_RESPONSE_BODY_BYTES + 1 - len(unpadded))
    oversize_body = json.dumps(envelope, separators=(",", ":")).encode()
    assert len(oversize_body) == runner.MAX_HTTP_RESPONSE_BODY_BYTES + 1
    assert runner._decode_openai_response(
        "semantic", oversize_body)[2]["passed"] is True

    oversize = _Response(oversize_body)
    monkeypatch.setattr(
        runner.request, "urlopen", lambda *_args, **_kwargs: oversize)
    row = runner._run_layer(
        _case(), "semantic", "http://judge.invalid", 1.0,
        "model-a", runner.DEFAULT_REQUEST_SEMANTICS, _SourceAuthority(),
    )

    assert oversize.requested_amount == runner.MAX_HTTP_RESPONSE_BODY_BYTES + 1
    assert row["status"] == "transport_failure"
    assert row["error_type"] == "ResponseBodyTooLarge"
    assert not any(key.startswith("response_body_") for key in row)


def test_replay_response_body_limit_rejects_oversize_before_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exact_body = b"x" * runner.MAX_HTTP_RESPONSE_BODY_BYTES
    assert runner._response_bytes(
        runner._response_evidence(exact_body)) == exact_body

    monkeypatch.setattr(
        runner.base64,
        "b64decode",
        lambda *_args, **_kwargs: pytest.fail("oversize body was decoded"),
    )
    with pytest.raises(ValueError, match="byte length is invalid"):
        runner._response_bytes({
            "response_body_base64": "",
            "response_body_bytes": runner.MAX_HTTP_RESPONSE_BODY_BYTES + 1,
            "response_body_sha256": hashlib.sha256(b"").hexdigest(),
        })
    with pytest.raises(ValueError, match="base64 exceeds maximum length"):
        runner._response_bytes({
            "response_body_base64": (
                "A" * (runner.MAX_HTTP_RESPONSE_BODY_BASE64_CHARS + 1)),
            "response_body_bytes": runner.MAX_HTTP_RESPONSE_BODY_BYTES,
            "response_body_sha256": hashlib.sha256(b"").hexdigest(),
        })


def test_run_pilot_requires_both_layers_and_reports_per_layer_metrics(monkeypatch) -> None:
    cases = [_case("valid", True), _case("invalid", False)]
    outcomes = iter([
        {"case_id": "valid", "layer": "semantic", "expected_pass": True,
         "status": "judged", "predicted_pass": True, "correct": True},
        {"case_id": "valid", "layer": "adversarial", "expected_pass": True,
         "status": "judged", "predicted_pass": False, "correct": False},
        {"case_id": "invalid", "layer": "semantic", "expected_pass": False,
         "status": "judged", "predicted_pass": True, "correct": False},
        {"case_id": "invalid", "layer": "adversarial", "expected_pass": False,
         "status": "output_failure", "predicted_pass": None, "correct": False},
    ])
    monkeypatch.setattr(
        runner, "_run_layer", lambda *_args, **_kwargs: next(outcomes))
    authority = _SourceAuthority()

    report = runner.run_pilot(
        _pilot(cases), "http://judge.invalid", source_authority=authority,
        workers=1, model_name="model-a",
        request_semantics=runner.DEFAULT_REQUEST_SEMANTICS,
        deployment_bindings=_bindings(),
    )

    assert report["non_authoritative"] is True
    assert report["calibration_digest_eligible"] is False
    assert report["production_transport_parity"] is False
    assert report["effective_request_attested"] is False
    assert report["deployment_attested"] is False
    assert report["runner_execution_attested"] is False
    assert report["pilot_source_posture"] == {
        "caller_asserted_protected_holdout_excluded": True,
        "expected_pass_recomputed": False,
        "mutation_derivation_recomputed": False,
        "source_fingerprint_recomputed": False,
        "source_exclusion_replayed": False,
    }
    assert report["production_prompt_text_and_shape_contract"] == (
        authority.role_contract(runner.SEMANTIC_ROLE))
    assert report["metrics"]["semantic"] == {
        "case_count": 2,
        "judged_count": 2,
        "correct_count": 1,
        "critical_false_accept_count": 1,
        "false_reject_count": 0,
        "output_failure_count": 0,
        "transport_failure_count": 0,
    }
    assert report["metrics"]["adversarial"]["output_failure_count"] == 1
    assert report["metrics"]["joint"]["fully_correct_count"] == 0
    assert authority.unchanged_checks >= 2


def test_run_pilot_rejects_stale_cases_digest() -> None:
    pilot = _pilot([_case()])
    pilot["cases"][0]["response"] = "drifted"

    with pytest.raises(ValueError, match="cases digest mismatch"):
        runner.run_pilot(
            pilot, "http://judge.invalid", source_authority=_SourceAuthority(),
            deployment_bindings=_bindings())


def test_run_pilot_rejects_boolean_summary_count() -> None:
    cases = [_case("valid", True), _case("invalid", False)]
    pilot = _pilot(cases)
    pilot["pair_count"] = True

    with pytest.raises(ValueError, match="summary counts"):
        runner.run_pilot(
            pilot, "http://judge.invalid", source_authority=_SourceAuthority(),
            deployment_bindings=_bindings())


def test_run_pilot_rejects_missing_case_text_before_network(monkeypatch) -> None:
    case = _case()
    del case["response"]
    pilot = _pilot([case])
    monkeypatch.setattr(
        runner, "_run_layer",
        lambda *_args, **_kwargs: pytest.fail("invalid case reached network"),
    )

    with pytest.raises(ValueError, match="response"):
        runner.run_pilot(
            pilot, "http://judge.invalid", source_authority=_SourceAuthority(),
            deployment_bindings=_bindings())


def test_validate_report_replays_requests_results_and_metrics(monkeypatch) -> None:
    authority = _SourceAuthority()
    cases = [_case("valid", True), _case("invalid", False)]
    pilot = _pilot(cases)

    class _Response:
        def __init__(self, body: dict) -> None:
            self._body = body

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, amount: int = -1) -> bytes:
            body = json.dumps(self._body).encode()
            return body if amount < 0 else body[:amount]

    def _urlopen(req, **_kwargs):
        payload = json.loads(req.data)
        expected_pass = payload["messages"][1]["content"].endswith(":VALID")
        layer = (
            "semantic"
            if payload["messages"][0]["content"].startswith("system:semantic:")
            else "adversarial"
        )
        if layer == "semantic":
            output = {"passed": expected_pass, "errors": []}
        else:
            output = {
                "indictment": "none" if expected_pass else "invalid",
                "defense": "sound" if expected_pass else "none",
                "passed": expected_pass,
                "reasoning": "replayed",
            }
        return _Response({
            "choices": [{
                "message": {"content": json.dumps(output)},
                "finish_reason": "stop",
            }],
        })

    monkeypatch.setattr(runner.request, "urlopen", _urlopen)
    report = runner.run_pilot(
        pilot,
        "http://judge.invalid",
        source_authority=authority,
        workers=1,
        model_name="model-a",
        request_semantics=runner.DEFAULT_REQUEST_SEMANTICS,
        deployment_bindings=_bindings(),
    )

    assert runner.validate_report(
        report, pilot, source_authority=authority) is report
    forged = copy.deepcopy(report)
    forged["results"][0]["request"]["model"] = "substituted"
    forged["results_sha256"] = runner.canonical_sha256(forged["results"])
    with pytest.raises(ValueError, match="sampling mismatch"):
        runner.validate_report(forged, pilot, source_authority=authority)

    forged = copy.deepcopy(report)
    forged["metrics"]["joint"]["fully_correct_count"] = 0
    with pytest.raises(ValueError, match="metrics do not replay"):
        runner.validate_report(forged, pilot, source_authority=authority)

    forged = copy.deepcopy(report)
    row = forged["results"][0]
    row["raw_output"]["passed"] = not row["raw_output"]["passed"]
    row["predicted_pass"] = row["raw_output"]["passed"]
    row["correct"] = row["predicted_pass"] is row["expected_pass"]
    forged["results_sha256"] = runner.canonical_sha256(forged["results"])
    forged["metrics"] = {
        **{
            layer: runner._layer_metrics(forged["results"], layer)
            for layer in runner.LAYERS
        },
        "joint": runner._joint_metrics(cases, forged["results"]),
    }
    with pytest.raises(ValueError, match="preserved response body"):
        runner.validate_report(forged, pilot, source_authority=authority)


def test_independent_replay_reconstructs_judged_reports_and_rejects_forgery(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def _urlopen(req, **_kwargs):
        payload = json.loads(req.data)
        system = payload["messages"][0]["content"]
        prompt = payload["messages"][1]["content"]
        layer = "adversarial" if "Unified Adversarial" in system else "semantic"
        passed = "INVALID" not in prompt
        output = (
            {"passed": passed, "errors": []}
            if layer == "semantic"
            else {
                "indictment": "none",
                "defense": "sound",
                "passed": passed,
                "reasoning": "replayed",
            }
        )
        return _PersistedResponse(json.dumps({
            "choices": [{
                "message": {"content": json.dumps(output)},
                "finish_reason": "stop",
            }],
            "system_fingerprint": "runtime-a",
        }).encode())

    report_path, pilot_path, report, _cases, _bindings = _persist_report(
        tmp_path, monkeypatch, _urlopen)
    repo = Path(__file__).resolve().parents[2]
    certificate = independent_replay.replay(
        report_path.resolve(),
        pilot_path.resolve(),
        repo.resolve(),
        check_binding_files=True,
    )

    assert certificate["replay_passed"] is True
    assert certificate["deployment_binding_files_verified"] is True
    assert certificate["deployment_binding_count"] == 6
    assert certificate["result_count"] == 4
    assert certificate["metrics"] == report["metrics"]
    assert certificate["failure_classification"] == {
        "semantic_false_accept_case_ids": [],
        "semantic_false_reject_case_ids": [],
        "semantic_output_failure_case_ids": [],
        "semantic_transport_failure_case_ids": [],
        "adversarial_false_accept_case_ids": [],
        "adversarial_false_reject_case_ids": [],
        "adversarial_output_failure_case_ids": [],
        "adversarial_transport_failure_case_ids": [],
        "joint_infrastructure_failure_case_ids": [],
    }

    forged = copy.deepcopy(report)
    row = forged["results"][0]
    row["raw_output"]["passed"] = not row["raw_output"]["passed"]
    row["predicted_pass"] = row["raw_output"]["passed"]
    row["correct"] = row["predicted_pass"] is row["expected_pass"]
    forged["results_sha256"] = independent_replay.canonical_sha256(
        forged["results"])
    forged["metrics"] = {
        **{
            layer: independent_replay.layer_metrics(forged["results"], layer)
            for layer in independent_replay.LAYERS
        },
        "joint": independent_replay.joint_metrics(_cases, forged["results"]),
    }
    forged_path = _write_forged_report(tmp_path, "forged-judged.json", forged)
    with pytest.raises(ValueError, match="response output mismatch"):
        independent_replay.replay(
            forged_path.resolve(),
            pilot_path.resolve(),
            repo.resolve(),
            check_binding_files=True,
        )


def test_independent_replay_accepts_failure_only_and_rejects_tampering(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def _urlopen(req, **_kwargs):
        payload = json.loads(req.data)
        system = payload["messages"][0]["content"]
        output = (
            '{"passed":true,"errors":[]}'
            if "Unified Adversarial" not in system
            else (
                '{"indictment":"none","defense":"sound",'
                '"passed":true,"reasoning":"replayed"}'
            )
        )
        body = json.dumps({
            "choices": [{
                "message": {"content": f"<think>\n\n</think>\n\n{output}"},
                "finish_reason": "stop",
            }],
        }).encode()
        return _PersistedResponse(body)

    report_path, pilot_path, report, _cases, binding_paths = _persist_report(
        tmp_path, monkeypatch, _urlopen)
    repo = Path(__file__).resolve().parents[2]
    certificate = independent_replay.replay(
        report_path.resolve(),
        pilot_path.resolve(),
        repo.resolve(),
        check_binding_files=True,
    )

    assert certificate["metrics"]["semantic"]["output_failure_count"] == 2
    assert certificate["metrics"]["adversarial"]["output_failure_count"] == 2
    assert certificate["metrics"]["joint"]["infrastructure_failure_count"] == 2
    failures = certificate["failure_classification"]
    assert set(failures["semantic_output_failure_case_ids"]) == {
        "valid", "invalid"}
    assert set(failures["adversarial_output_failure_case_ids"]) == {
        "valid", "invalid"}
    assert set(failures["joint_infrastructure_failure_case_ids"]) == {
        "valid", "invalid"}

    forged = copy.deepcopy(report)
    forged["results"][0]["raw_content"] += "tampered"
    forged["results_sha256"] = independent_replay.canonical_sha256(
        forged["results"])
    forged_path = _write_forged_report(tmp_path, "forged-evidence.json", forged)
    with pytest.raises(ValueError, match="raw-content evidence mismatch"):
        independent_replay.replay(
            forged_path.resolve(), pilot_path.resolve(), repo.resolve(),
            check_binding_files=True)

    forged = copy.deepcopy(report)
    forged["results"][0]["error"] = "forged parse error"
    forged["results_sha256"] = independent_replay.canonical_sha256(
        forged["results"])
    forged_path = _write_forged_report(tmp_path, "forged-error.json", forged)
    with pytest.raises(ValueError, match="output failure does not replay"):
        independent_replay.replay(
            forged_path.resolve(), pilot_path.resolve(), repo.resolve(),
            check_binding_files=True)

    forged = copy.deepcopy(report)
    row = forged["results"][0]
    valid_content = json.dumps({
        "indictment": "none",
        "defense": "sound",
        "passed": True,
        "reasoning": "valid",
    })
    valid_body = json.dumps({
        "choices": [{
            "message": {"content": valid_content},
            "finish_reason": "stop",
        }],
    }).encode()
    row["response_body_base64"] = base64.b64encode(valid_body).decode("ascii")
    row["response_body_bytes"] = len(valid_body)
    row["response_body_sha256"] = hashlib.sha256(valid_body).hexdigest()
    for key in (
        "raw_content", "raw_content_bytes", "raw_content_sha256",
        "raw_content_truncated",
    ):
        row.pop(key)
    row.update(independent_replay.bounded_text(valid_content))
    forged["results_sha256"] = independent_replay.canonical_sha256(
        forged["results"])
    forged_path = _write_forged_report(tmp_path, "forged-valid-body.json", forged)
    with pytest.raises(ValueError, match="body is now valid"):
        independent_replay.replay(
            forged_path.resolve(), pilot_path.resolve(), repo.resolve(),
            check_binding_files=True)

    binding_paths["model_artifact"].write_bytes(b"mutated model")
    with pytest.raises(ValueError, match="deployment binding bytes changed"):
        independent_replay.replay(
            report_path.resolve(), pilot_path.resolve(), repo.resolve(),
            check_binding_files=True)


def test_independent_replay_accepts_transport_failure_reports(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def _urlopen(_req, **_kwargs):
        raise TimeoutError("sealed timeout")

    report_path, pilot_path, report, _cases, _bindings = _persist_report(
        tmp_path, monkeypatch, _urlopen)
    repo = Path(__file__).resolve().parents[2]
    certificate = independent_replay.replay(
        report_path.resolve(),
        pilot_path.resolve(),
        repo.resolve(),
        check_binding_files=True,
    )

    assert certificate["metrics"] == report["metrics"]
    assert certificate["metrics"]["semantic"]["transport_failure_count"] == 2
    assert certificate["metrics"]["adversarial"]["transport_failure_count"] == 2
    assert set(certificate["failure_classification"][
        "joint_infrastructure_failure_case_ids"]) == {"valid", "invalid"}


@pytest.mark.parametrize("timeout", [float("nan"), float("inf")])
def test_run_pilot_rejects_nonfinite_timeout(timeout: float) -> None:
    with pytest.raises(ValueError, match="timeout must be finite"):
        runner.run_pilot(
            _pilot([_case("valid", True), _case("invalid", False)]),
            "http://judge.invalid",
            source_authority=_SourceAuthority(),
            timeout=timeout,
            deployment_bindings=_bindings(),
        )


def test_hold_deployment_bindings_hashes_and_detects_mutation(tmp_path) -> None:
    artifact = tmp_path / "model.gguf"
    artifact.write_bytes(b"exact model bytes")

    with pytest.raises(ValueError, match="changed during pilot"):
        with runner.hold_deployment_bindings(
            [f"model_artifact={artifact.resolve()}"]
        ) as bindings:
            assert bindings.manifest["model_artifact"] == {
                "path": str(artifact.resolve()),
                "bytes": len(b"exact model bytes"),
                "sha256": runner.hashlib.sha256(b"exact model bytes").hexdigest(),
            }
            artifact.write_bytes(b"changed model bytes")


def test_hold_deployment_bindings_rejects_symlink(tmp_path) -> None:
    artifact = tmp_path / "model.gguf"
    artifact.write_bytes(b"model")
    link = tmp_path / "model-link.gguf"
    link.symlink_to(artifact)

    with pytest.raises(ValueError, match="must not traverse symlinks"):
        with runner.hold_deployment_bindings(
            [f"model_artifact={link.resolve().parent / link.name}"]
        ):
            pass


def test_hold_deployment_bindings_rejects_symlinked_parent(tmp_path) -> None:
    external = tmp_path / "external"
    external.mkdir()
    artifact = external / "model.gguf"
    artifact.write_bytes(b"model")
    alias = tmp_path / "alias"
    alias.symlink_to(external, target_is_directory=True)

    with pytest.raises(ValueError, match="must not traverse symlinks"):
        with runner.hold_deployment_bindings(
            [f"model_artifact={alias / 'model.gguf'}"]
        ):
            pass
