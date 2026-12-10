"""Tests for replayable exact-production thought-judge diagnostics."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

import replay_holdout_v2_thought_report as independent_replay
import run_holdout_v2_thought_pilot as runner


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
        return (
            f"system:{layer}:{marker}",
            f"user:{instruction}:{thought}:{response}",
        )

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

    def role_contract(self, role: str) -> dict[str, object]:
        assert role == runner.THOUGHT_ROLE
        return {
            "renderer": "english-judge-renderer-v1",
            "renderer_sha256": "1" * 64,
            "prompt_sha256": "2" * 64,
            "response_schema_sha256": "3" * 64,
        }

    def assert_unchanged(self) -> None:
        self.unchanged_checks += 1


def _case(
    index: int, case_id: str, mutation: str, expected_derives: bool,
    expected_rule_used: bool,
) -> dict:
    return {
        "triplet_id": f"thought-triplet-{index:03d}",
        "source_fingerprint": f"{index + 1:064x}",
        "family_name": f"family_test_{index}",
        "instruction": "P and P implies Q.",
        "response": "Q.",
        "case_id": f"{case_id}-{index}",
        "thought": f"Thought for {case_id}.",
        "mutation": mutation,
        "expected_derives": expected_derives,
        "expected_rule_used": expected_rule_used,
    }


def _v2_pilot() -> dict:
    cases = []
    for index, (derivation_mutation, rule_mutation) in enumerate(zip(
            runner.DERIVATION_NEGATIVE_MUTATIONS,
            runner.RULE_NEGATIVE_MUTATIONS)):
        cases.extend((
            _case(index, "sound", "none", True, True),
            _case(
                index, "no-derivation", derivation_mutation, False, True),
            _case(index, "bad-rule", rule_mutation, True, False),
        ))
    return {
        "schema": runner.PILOT_SCHEMA,
        "non_authoritative": True,
        "semantic_pilot_schema": "english-judge-diagnostic-pilot-v2",
        "semantic_pilot_cases_sha256": "b" * 64,
        "derivation_negative_mutations": list(
            runner.DERIVATION_NEGATIVE_MUTATIONS),
        "rule_negative_mutations": list(runner.RULE_NEGATIVE_MUTATIONS),
        "source_count": 4,
        "case_count": 12,
        "family_count": 4,
        "cases_sha256": runner.canonical_sha256(cases),
        "cases": cases,
    }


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
    del bindings["thought_router_config"]

    with pytest.raises(ValueError, match="role_pair=.*thought_router_config"):
        runner._validated_deployment_bindings(bindings)
    with pytest.raises(ValueError, match="role_pair=.*thought_router_config"):
        independent_replay.validate_bindings(bindings, check_files=False)


def _response_body(derives: bool, rule_used: bool) -> bytes:
    return json.dumps({
        "choices": [{
            "message": {"content": json.dumps({
                "derives": derives,
                "rule_used": rule_used,
                "errors": [],
            })},
            "finish_reason": "stop",
        }],
        "system_fingerprint": "runtime-a",
    }).encode()


class _Response:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, amount: int = -1) -> bytes:
        return self._body if amount < 0 else self._body[:amount]


def test_module_import_preserves_preloaded_strict_src_namespace() -> None:
    repo = Path(__file__).resolve().parents[2]
    script = f"""
import importlib.util
import sys
sys.path.insert(0, {str(repo / 'strict_c_pipeline')!r})
import src.verification.engine
before = sys.modules['src.verification.engine']
spec = importlib.util.spec_from_file_location(
    '_thought_pilot_isolation_probe',
    {str(repo / 'scripts/run_holdout_v2_thought_pilot.py')!r},
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
assert sys.modules['src.verification.engine'] is before
assert module.THOUGHT_ROLE == 'thought'
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout


def test_parse_message_requires_exact_boolean_contract() -> None:
    assert runner.parse_message({"content": json.dumps({
        "derives": True, "rule_used": False, "errors": [],
    })})["derives"] is True
    with pytest.raises(ValueError, match="schema mismatch"):
        runner.parse_message({"content": json.dumps({
            "derives": True, "rule_used": False, "errors": [], "extra": 1,
        })})
    with pytest.raises(ValueError, match="must be booleans"):
        runner.parse_message({"content": json.dumps({
            "derives": "true", "rule_used": False, "errors": [],
        })})


def test_parse_message_rejects_duplicate_keys_and_nonfinite_numbers() -> None:
    with pytest.raises(ValueError, match="repeats key"):
        runner.parse_message({
            "content": (
                '{"derives":true,"derives":false,'
                '"rule_used":true,"errors":[]}'),
        })
    with pytest.raises(ValueError, match="non-finite"):
        runner.parse_message({
            "content": (
                '{"derives":true,"rule_used":true,'
                '"errors":[],"score":NaN}'),
        })


def test_run_pilot_rejects_stale_digest() -> None:
    with pytest.raises(ValueError, match="cases are invalid"):
        runner.run_pilot(
            {
                "schema": runner.PILOT_SCHEMA,
                "non_authoritative": True,
                "cases_sha256": "0" * 64,
                "cases": [{"case_id": "x"}],
            },
            "http://judge.invalid",
            source_authority=_SourceAuthority(),
            deployment_bindings=_bindings(),
        )


def test_run_case_transmits_exact_request_and_binds_raw_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    authority = _SourceAuthority()
    seen: dict = {}

    def _urlopen(req, **_kwargs):
        seen.update(json.loads(req.data))
        return _Response(_response_body(True, True))

    monkeypatch.setattr(runner.request, "urlopen", _urlopen)
    row = runner._run_case(
        _case(0, "sound", "none", True, True),
        "http://judge.invalid",
        1.0,
        "model-a",
        runner.DEFAULT_REQUEST_SEMANTICS,
        authority,
    )

    assert row["status"] == "judged"
    assert row["correct"] is True
    assert row["raw_output"] == {
        "derives": True, "rule_used": True, "errors": []}
    assert runner.base64.b64decode(row["response_body_base64"]) \
        .startswith(b'{"choices"')
    assert row["request_sha256"] == runner.canonical_sha256(row["request"])
    assert row["request_url"] == "http://judge.invalid/v1/chat/completions"
    assert seen == row["request"]
    assert seen["messages"][0]["content"].startswith("system:thought:")
    assert seen["messages"][1]["content"] == (
        "user:P and P implies Q.:Thought for sound.:Q.")
    assert seen["reasoning_effort"] == "none"
    assert seen["response_format"] == {"type": "json_object"}
    assert seen["max_tokens"] == 384
    assert seen["seed"] == 0
    assert seen["top_p"] == 1.0
    assert seen["top_k"] == 0
    assert seen["stop"] == []
    assert len(authority.rendered[0][-1]) == 16


def test_response_body_limit_is_inclusive_and_oversize_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exact = _Response(b"x" * runner.MAX_HTTP_RESPONSE_BODY_BYTES)
    assert len(runner._read_response_body(exact)) == (
        runner.MAX_HTTP_RESPONSE_BODY_BYTES)

    oversize = _Response(
        b"x" * (runner.MAX_HTTP_RESPONSE_BODY_BYTES + 1))
    monkeypatch.setattr(
        runner.request, "urlopen", lambda *_args, **_kwargs: oversize)
    row = runner._run_case(
        _case(0, "sound", "none", True, True),
        "http://judge.invalid",
        1.0,
        "model-a",
        runner.DEFAULT_REQUEST_SEMANTICS,
        _SourceAuthority(),
    )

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


def test_run_pilot_scores_both_verdict_dimensions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pilot = _v2_pilot()

    def fake_run_case(case, *_args, **_kwargs):
        bad_rule = case["case_id"] == "bad-rule-0"
        predicted_rule = True if bad_rule else case["expected_rule_used"]
        rule_correct = predicted_rule is case["expected_rule_used"]
        return {
            "case_id": case["case_id"],
            "status": "judged",
            "expected_derives": case["expected_derives"],
            "expected_rule_used": case["expected_rule_used"],
            "predicted_derives": case["expected_derives"],
            "predicted_rule_used": predicted_rule,
            "correct": rule_correct,
            "derives_correct": True,
            "rule_used_correct": rule_correct,
        }

    monkeypatch.setattr(runner, "_run_case", fake_run_case)
    authority = _SourceAuthority()
    report = runner.run_pilot(
        pilot,
        "http://judge.invalid",
        source_authority=authority,
        deployment_bindings=_bindings(),
    )
    metrics = report["metrics"]
    assert report["schema"] == runner.REPORT_SCHEMA
    assert report["pilot_object_sha256"] == runner.canonical_sha256(pilot)
    assert report["non_authoritative"] is True
    assert report["authority_granted"] is False
    assert report["calibration_digest_eligible"] is False
    assert report["production_transport_parity"] is False
    assert report["effective_request_attested"] is False
    assert report["deployment_attested"] is False
    assert report["runner_execution_attested"] is False
    assert report["production_prompt_text_and_shape_contract"] == (
        authority.role_contract(runner.THOUGHT_ROLE))
    assert metrics["correct_count"] == 11
    assert metrics["derives_correct_count"] == 12
    assert metrics["critical_derivation_false_accept_count"] == 0
    assert metrics["rule_used_correct_count"] == 11
    assert metrics["rule_used_scored_count"] == 12
    assert metrics["rule_false_accept_count"] == 1
    assert authority.unchanged_checks >= 2


def test_validate_report_replays_requests_responses_and_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pilot = _v2_pilot()
    authority = _SourceAuthority()

    def _urlopen(req, **_kwargs):
        payload = json.loads(req.data)
        prompt = payload["messages"][1]["content"]
        derives = "Thought for no-derivation." not in prompt
        rule_used = "Thought for bad-rule." not in prompt
        return _Response(_response_body(derives, rule_used))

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
    forged["metrics"]["derives_correct_count"] = 0
    with pytest.raises(ValueError, match="metrics do not replay"):
        runner.validate_report(forged, pilot, source_authority=authority)

    forged = copy.deepcopy(report)
    row = forged["results"][0]
    row["raw_output"]["derives"] = not row["raw_output"]["derives"]
    row["predicted_derives"] = row["raw_output"]["derives"]
    row["derives_correct"] = (
        row["predicted_derives"] is row["expected_derives"])
    row["correct"] = row["derives_correct"] and row["rule_used_correct"]
    forged["results_sha256"] = runner.canonical_sha256(forged["results"])
    forged["metrics"] = runner._metrics(forged["results"])
    with pytest.raises(ValueError, match="preserved response body"):
        runner.validate_report(forged, pilot, source_authority=authority)


def test_independent_replay_reconstructs_prompts_and_rehashes_bindings(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    pilot = _v2_pilot()
    bindings: dict[str, dict[str, object]] = {}
    for index, label in enumerate(
            sorted(runner.REQUIRED_DEPLOYMENT_BINDINGS), start=1):
        artifact = tmp_path / f"{label}.bin"
        body = f"binding-{index}-{label}".encode()
        artifact.write_bytes(body)
        bindings[label] = {
            "path": str(artifact.resolve()),
            "bytes": len(body),
            "sha256": hashlib.sha256(body).hexdigest(),
        }

    def _urlopen(req, **_kwargs):
        payload = json.loads(req.data)
        prompt = payload["messages"][1]["content"]
        derives = "Thought for no-derivation." not in prompt
        rule_used = "Thought for bad-rule." not in prompt
        return _Response(_response_body(derives, rule_used))

    monkeypatch.setattr(runner.request, "urlopen", _urlopen)
    pilot_path = tmp_path / "pilot.json"
    pilot_body = json.dumps(
        pilot, indent=2, sort_keys=True, allow_nan=False) + "\n"
    pilot_path.write_text(pilot_body, encoding="utf-8")
    pilot_sha256 = hashlib.sha256(pilot_body.encode()).hexdigest()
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
    assert certificate["result_count"] == 12
    assert certificate["metrics"] == report["metrics"]
    assert len(certificate["deployment_binding_observations"]) == 6

    forged = copy.deepcopy(report)
    forged["results"][0]["raw_output"]["derives"] = not (
        forged["results"][0]["raw_output"]["derives"])
    forged["results"][0]["predicted_derives"] = (
        forged["results"][0]["raw_output"]["derives"])
    forged["results"][0]["derives_correct"] = (
        forged["results"][0]["predicted_derives"]
        is forged["results"][0]["expected_derives"])
    forged["results"][0]["correct"] = (
        forged["results"][0]["derives_correct"]
        and forged["results"][0]["rule_used_correct"])
    forged["results_sha256"] = independent_replay.canonical_sha256(
        forged["results"])
    forged["metrics"] = independent_replay.metrics(forged["results"])
    forged_path = tmp_path / "forged-report.json"
    forged_path.write_text(json.dumps(
        forged, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="response output mismatch"):
        independent_replay.replay(
            forged_path.resolve(),
            pilot_path.resolve(),
            repo.resolve(),
            check_binding_files=True,
        )


def test_v2_rejects_unscored_or_mislabeled_cases() -> None:
    pilot = _v2_pilot()
    pilot["cases"][1]["expected_rule_used"] = None
    pilot["cases_sha256"] = runner.canonical_sha256(pilot["cases"])
    with pytest.raises(ValueError, match="verdict labels must be booleans"):
        runner._validated_pilot_cases(pilot)

    pilot = _v2_pilot()
    pilot["cases"][1]["mutation"] = "unknown_mutation"
    pilot["cases_sha256"] = runner.canonical_sha256(pilot["cases"])
    with pytest.raises(ValueError, match="label catalog is invalid"):
        runner._validated_pilot_cases(pilot)


def test_v2_rejects_catalog_and_triplet_identity_drift() -> None:
    pilot = _v2_pilot()
    pilot["derivation_negative_mutations"] = ["answer_only_assertion"]
    with pytest.raises(ValueError, match="derivation mutation catalog"):
        runner._validated_pilot_cases(pilot)

    pilot = _v2_pilot()
    pilot["cases"][2]["response"] = "Different response."
    pilot["cases_sha256"] = runner.canonical_sha256(pilot["cases"])
    with pytest.raises(ValueError, match="changes response"):
        runner._validated_pilot_cases(pilot)


@pytest.mark.parametrize(
    ("label", "expected_derives", "expected_rule_used", "message"),
    (
        ("derivation", False, True, "derivation mutation coverage"),
        ("rule", True, False, "rule mutation coverage"),
    ),
)
def test_v2_rejects_mutation_monocultures(
    label: str,
    expected_derives: bool,
    expected_rule_used: bool,
    message: str,
) -> None:
    pilot = _v2_pilot()
    catalog = (
        runner.DERIVATION_NEGATIVE_MUTATIONS
        if label == "derivation" else runner.RULE_NEGATIVE_MUTATIONS
    )
    for case in pilot["cases"]:
        if case["expected_derives"] is expected_derives \
                and case["expected_rule_used"] is expected_rule_used:
            case["mutation"] = catalog[0]
    pilot["cases_sha256"] = runner.canonical_sha256(pilot["cases"])

    with pytest.raises(ValueError, match=message):
        runner._validated_pilot_cases(pilot)
    with pytest.raises(ValueError, match="mutation catalogs are not balanced"):
        independent_replay.validate_pilot(pilot)


@pytest.mark.parametrize("timeout", [float("nan"), float("inf")])
def test_run_pilot_rejects_nonfinite_timeout(timeout: float) -> None:
    with pytest.raises(ValueError, match="timeout must be finite"):
        runner.run_pilot(
            _v2_pilot(),
            "http://judge.invalid",
            source_authority=_SourceAuthority(),
            timeout=timeout,
            deployment_bindings=_bindings(),
        )


def test_hold_deployment_bindings_hashes_and_detects_mutation(
    tmp_path: Path,
) -> None:
    artifact = tmp_path / "model.gguf"
    artifact.write_bytes(b"exact model bytes")

    with pytest.raises(ValueError, match="changed during thought pilot"):
        with runner.hold_deployment_bindings(
            [f"model_artifact={artifact.resolve()}"]
        ) as bindings:
            assert bindings.manifest["model_artifact"] == {
                "path": str(artifact.resolve()),
                "bytes": len(b"exact model bytes"),
                "sha256": runner.hashlib.sha256(
                    b"exact model bytes").hexdigest(),
            }
            artifact.write_bytes(b"changed model bytes")


def test_hold_deployment_bindings_rejects_symlink(tmp_path: Path) -> None:
    artifact = tmp_path / "model.gguf"
    artifact.write_bytes(b"model")
    link = tmp_path / "model-link.gguf"
    link.symlink_to(artifact)

    with pytest.raises(ValueError, match="must not traverse symlinks"):
        with runner.hold_deployment_bindings(
            [f"model_artifact={link.resolve().parent / link.name}"]
        ):
            pass


def test_hold_deployment_bindings_rejects_symlinked_parent(
    tmp_path: Path,
) -> None:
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


def test_legacy_v1_remains_readable_without_v2_posture() -> None:
    cases = [{"case_id": "legacy"}]
    pilot = {
        "schema": runner.LEGACY_PILOT_SCHEMA,
        "non_authoritative": True,
        "cases_sha256": runner.canonical_sha256(cases),
        "cases": cases,
    }
    assert runner._validated_pilot_cases(pilot) == cases
    assert runner._pilot_source_posture(pilot)[
        "semantic_pilot_binding_caller_asserted"] is False
    assert runner._pilot_source_posture(_v2_pilot())[
        "semantic_pilot_binding_caller_asserted"] is True
