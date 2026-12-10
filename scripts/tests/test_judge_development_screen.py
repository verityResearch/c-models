"""Tests for the fail-closed English-judge development screen."""

from __future__ import annotations

import copy
import errno
import hashlib
import os
from pathlib import Path
import socket
import stat
from types import SimpleNamespace

import pytest

import build_holdout_v2_judge_pilot as semantic_builder
import build_holdout_v2_thought_pilot as thought_builder
import english_generation_manifest as generation_manifest
import generate_english_candidates as candidate_generator
import judge_development_screen as screen
from select_holdout_v2_english import promote_oracle_reference


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _binding(label: str) -> dict[str, object]:
    return {
        "path": f"/var/tmp/c-models-judge-screen-{label}",
        "bytes": len(label),
        "sha256": _sha(label),
    }


def _development_evidence() -> dict[str, object]:
    evidence: dict[str, object] = {}
    for key in screen.DEVELOPMENT_EVIDENCE_KEYS:
        if key.endswith("_sha256"):
            evidence[key] = _sha(key)
        elif key.endswith("_count"):
            evidence[key] = 0
        elif key.endswith("_exact"):
            evidence[key] = True
        else:  # pragma: no cover - the schema has no other evidence type.
            raise AssertionError(key)
    evidence.update({
        "candidate_row_count": 30,
        "candidate_fingerprint_count": 30,
        "semantic_pair_count": 24,
        "semantic_case_count": 48,
        "semantic_family_count": 24,
        "thought_source_count": 24,
        "thought_case_count": 72,
        "thought_family_count": 24,
        "selected_source_fingerprint_count": 24,
        "selected_source_coordinate_count": 24,
        "diagnostic_source_fingerprint_count": 24,
        "diagnostic_source_coordinate_count": 24,
        "protected_natural_source_fingerprint_count": 100,
        "protected_natural_source_coordinate_count": 50,
        "fingerprint_overlap_count": 0,
        "coordinate_overlap_count": 0,
    })
    return evidence


def _candidate() -> dict[str, object]:
    return {
        "model_name": "candidate-model",
        "declared_lineage": "candidate-lineage",
        "base_repository": "example/base",
        "base_revision": "a" * 40,
        "conversion_repository": "example/conversion",
        "conversion_revision": "b" * 40,
        "conversion_provenance_reviewed": False,
    }


def _pair_candidate() -> dict[str, object]:
    semantic = _candidate()
    semantic.update({
        "model_name": "semantic-model",
        "declared_lineage": "semantic-lineage",
        "base_repository": "example/semantic-base",
        "base_revision": "1" * 40,
        "conversion_revision": "2" * 40,
    })
    thought = _candidate()
    thought.update({
        "model_name": "thought-model",
        "declared_lineage": "thought-lineage",
        "base_repository": "example/thought-base",
        "base_revision": "3" * 40,
        "conversion_revision": "4" * 40,
    })
    return {
        "pair_name": "candidate-role-pair",
        "role_deployments": {
            "semantic_adversarial": semantic,
            "thought": thought,
        },
    }


def _precommit() -> dict[str, object]:
    inputs = {
        label: _binding(label)
        for label in screen.PRECOMMIT_INPUT_KEYS
    }
    protected_thought = inputs["protected_thought"]
    return {
        "schema": screen.PRECOMMIT_SCHEMA,
        "non_authoritative": True,
        "authority_granted": False,
        "judge_authority_granted": False,
        "calibration_digest_eligible": False,
        "certificate_eligible": False,
        "model_score_eligible": False,
        "training_data_eligible": False,
        "protected_fixture_consumed": False,
        "format_prechecks_completed_before_precommit": True,
        "candidate_service_stopped_before_precommit": True,
        "sealed_before_full_screen_run": True,
        "no_same_artifact_prompt_or_threshold_tuning": True,
        "role_independent_qualification": True,
        "created_at_utc": "2026-08-18T12:34:56Z",
        "candidate": _candidate(),
        "source_revision": {
            "repo_head": "c" * 40,
            "origin_main_head": "c" * 40,
            "clean": True,
        },
        "role_endpoints": {
            "semantic_adversarial": "http://127.0.0.1:9210",
            "thought": "http://127.0.0.1:9210",
        },
        "preload_checks": {
            "initial_check_at_utc": "2026-08-18T12:34:55Z",
            "final_check_at_utc": "2026-08-18T12:34:56Z",
            "process_markers": ["candidate-model", "judge-router"],
            "loopback_ports": [9210, 9211],
            "candidate_process_count": 0,
            "open_port_count": 0,
        },
        "inputs": inputs,
        "deployment_extra_bindings": {
            "format_precheck_semantic": _binding("semantic-precheck"),
            "format_precheck_thought": _binding("thought-precheck"),
            "shared_library": _binding("shared-library"),
        },
        "diagnostic_pilot_bindings": [protected_thought],
        "diagnostic_source_corpus_bindings": [
            _binding("diagnostic-source"),
        ],
        "development_evidence": _development_evidence(),
        "requested_semantics": {
            "semantic_adversarial": dict(
                screen.SEMANTIC_REQUEST_SEMANTICS),
            "thought": dict(screen.THOUGHT_REQUEST_SEMANTICS),
        },
        "development_pass_rule": screen.exact_pass_rule(),
        "protected_evaluation_allowed_before_development_pass": {
            "semantic_adversarial_role": False,
            "thought_role": False,
        },
    }


def _pair_precommit(
    schema: str = screen.PAIR_PRECOMMIT_SCHEMA,
) -> dict[str, object]:
    value = _precommit()
    value["schema"] = schema
    value["candidate"] = _pair_candidate()
    value["role_endpoints"] = {
        "semantic_adversarial": "http://127.0.0.1:9210",
        "thought": "http://127.0.0.1:9211",
    }
    value["inputs"] = {
        label: _binding(label)
        for label in screen.PAIR_PRECOMMIT_INPUT_KEYS
    }
    value["diagnostic_pilot_bindings"] = [
        value["inputs"]["protected_thought"],
    ]
    if schema == screen.PAIR_PRECOMMIT_SCHEMA:
        value["role_upstream_ports"] = {
            "semantic_adversarial": 5800,
            "thought": 5801,
        }
        value["preload_checks"]["loopback_ports"] = [5800, 5801, 9210, 9211]
    return value


def test_validate_precommit_accepts_exact_non_authoritative_contract():
    validated = screen.validate_precommit(_precommit())

    assert validated["candidate"]["model_name"] == "candidate-model"
    assert validated["deployment_extra_bindings"] == {
        "format_precheck_semantic": _binding("semantic-precheck"),
        "format_precheck_thought": _binding("thought-precheck"),
        "shared_library": _binding("shared-library"),
    }


def test_validate_role_pair_precommit_binds_distinct_role_closures():
    validated = screen.validate_precommit(_pair_precommit())

    assert validated["schema"] == screen.PAIR_PRECOMMIT_SCHEMA
    assert set(validated["candidate"]["role_deployments"]) == {
        "semantic_adversarial",
        "thought",
    }
    assert set(validated["inputs"]) == screen.PAIR_PRECOMMIT_INPUT_KEYS
    assert validated["role_upstream_ports"] == {
        "semantic_adversarial": 5800,
        "thought": 5801,
    }

    shared_alias = _pair_precommit()
    shared_alias["candidate"]["role_deployments"]["thought"][
        "model_name"] = "semantic-model"
    screen.validate_precommit(shared_alias)


def test_validate_legacy_role_pair_v3_remains_replayable():
    validated = screen.validate_precommit(
        _pair_precommit(screen.PAIR_PRECOMMIT_SCHEMA_V3))

    assert validated["schema"] == screen.PAIR_PRECOMMIT_SCHEMA_V3
    assert "role_upstream_ports" not in validated


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("models: {}\n", "exactly one top-level startPort"),
        (
            "startPort: 5800\nstartPort: 5801\nmodels: {}\n",
            "exactly one top-level startPort",
        ),
        ("startPort: '5800'\nmodels: {}\n", "not canonical"),
        ("startPort:5800\nmodels: {}\n", "not canonical"),
        ("startPort: 5800#text\nmodels: {}\n", "not canonical"),
        ("startPort:\t5800\nmodels: {}\n", "not canonical"),
        ("startPort: 80\nmodels: {}\n", "unprivileged range"),
    ],
)
def test_router_start_port_rejects_implicit_or_ambiguous_config(
    tmp_path, body, message,
):
    path = tmp_path / "router.yaml"
    path.write_text(body, encoding="utf-8")
    binding = screen._snapshot_regular(path)[0]

    with pytest.raises(ValueError, match=message):
        screen._router_start_port(binding, "test router config")


def test_role_router_start_ports_replay_exact_bound_configs(tmp_path):
    bindings = {}
    for role, port in (("semantic_adversarial", 5810), ("thought", 5820)):
        path = tmp_path / f"{role}.yaml"
        path.write_text(
            f"startPort: {port}\nmodels:\n  model:\n    cmd: serve ${{PORT}}\n",
            encoding="utf-8",
        )
        bindings[role] = screen._snapshot_regular(path)[0]

    assert screen._role_router_start_ports(bindings) == {
        "semantic_adversarial": 5810,
        "thought": 5820,
    }


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            lambda value: value["candidate"]["role_deployments"][
                "thought"].update({"declared_lineage": "semantic-lineage"}),
            "lineages must be distinct",
        ),
        (
            lambda value: value["inputs"].update({
                "thought_model_artifact": value["inputs"][
                    "semantic_model_artifact"],
            }),
            "model artifacts must be distinct",
        ),
        (
            lambda value: value["role_endpoints"].update({
                "thought": value["role_endpoints"]["semantic_adversarial"],
            }),
            "endpoints must be distinct",
        ),
        (
            lambda value: value["role_upstream_ports"].update({
                "thought": value["role_upstream_ports"][
                    "semantic_adversarial"],
            }),
            "endpoint and upstream ports must be distinct",
        ),
        (
            lambda value: value["role_endpoints"].update({
                "thought": "http://localhost:9210",
            }),
            "endpoint and upstream ports must be distinct",
        ),
        (
            lambda value: value["preload_checks"]["loopback_ports"].remove(
                value["role_upstream_ports"]["thought"]),
            "preload checks omit a role upstream port",
        ),
        (
            lambda value: value["candidate"]["role_deployments"].pop(
                "thought"),
            "role deployments are not exact",
        ),
        (
            lambda value: value["inputs"].update({
                "model_artifact": _binding("singular-model"),
            }),
            "input bindings are not exact",
        ),
    ],
)
def test_validate_role_pair_precommit_rejects_collapsed_or_mixed_metadata(
    mutation, message,
):
    value = _pair_precommit()
    mutation(value)

    with pytest.raises(ValueError, match=message):
        screen.validate_precommit(value)


def test_pair_input_snapshot_requires_two_read_only_nonaliased_artifacts(tmp_path):
    paths = {}
    for label in screen.PAIR_PRECOMMIT_INPUT_KEYS:
        path = tmp_path / label
        path.write_text(label, encoding="utf-8")
        paths[label] = path
    model_labels = frozenset({
        "semantic_model_artifact",
        "thought_model_artifact",
    })
    for label in model_labels:
        paths[label].chmod(0o444)

    screen._snapshot_inputs(
        paths,
        expected_keys=screen.PAIR_PRECOMMIT_INPUT_KEYS,
        model_labels=model_labels,
    )

    paths["thought_model_artifact"].chmod(0o644)
    with pytest.raises(ValueError, match="mode 0444"):
        screen._snapshot_inputs(
            paths,
            expected_keys=screen.PAIR_PRECOMMIT_INPUT_KEYS,
            model_labels=model_labels,
        )
    paths["thought_model_artifact"].chmod(0o444)
    paths["thought_model_artifact"] = paths["semantic_model_artifact"]
    with pytest.raises(ValueError, match="alias one file"):
        screen._snapshot_inputs(
            paths,
            expected_keys=screen.PAIR_PRECOMMIT_INPUT_KEYS,
            model_labels=model_labels,
        )


def test_legacy_precommit_replays_without_claiming_current_prechecks():
    legacy = _precommit()
    legacy["schema"] = screen.LEGACY_PRECOMMIT_SCHEMA
    del legacy["format_prechecks_completed_before_precommit"]
    del legacy["candidate_service_stopped_before_precommit"]
    del legacy["sealed_before_full_screen_run"]
    legacy["sealed_before_model_load"] = True
    legacy["server_started_before_precommit"] = False
    del legacy["deployment_extra_bindings"]["format_precheck_semantic"]
    del legacy["deployment_extra_bindings"]["format_precheck_thought"]

    validated = screen.validate_precommit(legacy)

    assert validated["schema"] == screen.LEGACY_PRECOMMIT_SCHEMA
    current_missing = copy.deepcopy(legacy)
    current_missing["schema"] = screen.PRECOMMIT_SCHEMA
    del current_missing["sealed_before_model_load"]
    del current_missing["server_started_before_precommit"]
    current_missing["format_prechecks_completed_before_precommit"] = True
    current_missing["candidate_service_stopped_before_precommit"] = True
    current_missing["sealed_before_full_screen_run"] = True
    with pytest.raises(ValueError, match="omits a role-specific"):
        screen.validate_precommit(current_missing)


def test_legacy_precommit_cannot_claim_current_format_prechecks():
    legacy = _precommit()
    legacy["schema"] = screen.LEGACY_PRECOMMIT_SCHEMA
    del legacy["format_prechecks_completed_before_precommit"]
    del legacy["candidate_service_stopped_before_precommit"]
    del legacy["sealed_before_full_screen_run"]
    legacy["sealed_before_model_load"] = True
    legacy["server_started_before_precommit"] = False

    with pytest.raises(ValueError, match="cannot claim current"):
        screen.validate_precommit(legacy)


def test_format_prechecks_are_role_bound_and_distinct(monkeypatch, tmp_path):
    semantic = tmp_path / "semantic.json"
    thought = tmp_path / "thought.json"
    calls = []

    def require(path, *, required_role, endpoint, model_name):
        calls.append((path, required_role, endpoint, model_name))
        return _binding(required_role)

    monkeypatch.setattr(screen, "require_passing_precheck", require)
    endpoints = {
        "semantic_adversarial": "http://127.0.0.1:9210",
        "thought": "http://127.0.0.1:9211",
    }
    observed = screen._require_format_prechecks({
        "format_precheck_semantic": semantic,
        "format_precheck_thought": thought,
    }, role_endpoints=endpoints, model_name="candidate-model")

    assert observed == {
        "format_precheck_semantic": _binding("semantic_adversarial"),
        "format_precheck_thought": _binding("thought"),
    }
    assert calls == [
        (
            semantic,
            "semantic_adversarial",
            "http://127.0.0.1:9210",
            "candidate-model",
        ),
        (
            thought,
            "thought",
            "http://127.0.0.1:9211",
            "candidate-model",
        ),
    ]
    with pytest.raises(ValueError, match="must be distinct"):
        screen._require_format_prechecks({
            "format_precheck_semantic": semantic,
            "format_precheck_thought": semantic,
        }, role_endpoints=endpoints, model_name="candidate-model")


def test_pair_format_prechecks_join_each_role_model(monkeypatch, tmp_path):
    calls = []

    def require(path, *, required_role, endpoint, model_name):
        calls.append((required_role, endpoint, model_name))
        return _binding(required_role)

    monkeypatch.setattr(screen, "require_passing_precheck", require)
    screen._require_format_prechecks({
        "format_precheck_semantic": tmp_path / "semantic.json",
        "format_precheck_thought": tmp_path / "thought.json",
    }, role_endpoints={
        "semantic_adversarial": "http://127.0.0.1:9210",
        "thought": "http://127.0.0.1:9211",
    }, model_names={
        "semantic_adversarial": "semantic-model",
        "thought": "thought-model",
    })

    assert calls == [
        (
            "semantic_adversarial",
            "http://127.0.0.1:9210",
            "semantic-model",
        ),
        ("thought", "http://127.0.0.1:9211", "thought-model"),
    ]
    with pytest.raises(ValueError, match="model names are not exact"):
        screen._require_format_prechecks({
            "format_precheck_semantic": tmp_path / "semantic.json",
            "format_precheck_thought": tmp_path / "thought.json",
        }, role_endpoints={
            "semantic_adversarial": "http://127.0.0.1:9210",
            "thought": "http://127.0.0.1:9211",
        }, model_names={"semantic_adversarial": "semantic-model"})


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://127.0.0.1:9210",
        "http://127.0.0.1:9210/",
        "http://LOCALHOST:9210",
        "http://example.com:9210",
    ],
)
def test_role_endpoints_must_be_canonical_loopback_http(endpoint):
    value = _precommit()
    value["role_endpoints"]["thought"] = endpoint

    with pytest.raises(ValueError):
        screen.validate_precommit(value)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda value: value.update({"unexpected": True}), "keys are not exact"),
        (
            lambda value: value["development_evidence"].update(
                {"unexpected_sha256": "0" * 64}),
            "development evidence is invalid",
        ),
        (
            lambda value: value["development_pass_rule"]["thought"].update(
                {"correct_count": 71}),
            "pass rule",
        ),
        (
            lambda value: value.update({"judge_authority_granted": True}),
            "posture",
        ),
        (
            lambda value: value.update({"protected_fixture_consumed": True}),
            "posture",
        ),
        (
            lambda value: value["inputs"]["semantic_pilot"].update(
                {"path": "relative.json"}),
            "must be absolute",
        ),
        (
            lambda value: value["role_endpoints"].update(
                {"thought": "http://127.0.0.1:9220"}),
            "omit a role endpoint port",
        ),
        (
            lambda value: value["preload_checks"].update(
                {"process_markers": ["candidate-model", "candidate-model"]}),
            "not canonical and unique",
        ),
        (
            lambda value: value.update(
                {"created_at_utc": "2026-08-18T12:34:57Z"}),
            "outside preload checks",
        ),
    ],
)
def test_validate_precommit_rejects_schema_and_authority_drift(
    mutation, message,
):
    value = _precommit()
    mutation(value)

    with pytest.raises(ValueError, match=message):
        screen.validate_precommit(value)


def test_validate_precommit_allows_only_the_declared_protected_alias():
    missing = _precommit()
    missing["diagnostic_pilot_bindings"] = [_binding("another-pilot")]
    with pytest.raises(ValueError, match="protected thought"):
        screen.validate_precommit(missing)

    aliased = _precommit()
    aliased["diagnostic_source_corpus_bindings"] = [
        aliased["inputs"]["semantic_pilot"],
    ]
    with pytest.raises(ValueError, match="alias unexpectedly"):
        screen.validate_precommit(aliased)


def test_precommit_evidence_requires_canonical_protected_inputs(
    tmp_path, monkeypatch,
):
    paths = []
    for index in range(6):
        path = tmp_path / f"pilot-{index}.json"
        path.write_text(f'{{"index":{index}}}\n', encoding="utf-8")
        paths.append(path)
    natural = paths[0]
    thought = paths[-1]
    diagnostics = tuple(paths[1:])
    monkeypatch.setattr(screen, "CANONICAL_PROTECTED_NATURAL", natural)
    monkeypatch.setattr(screen, "CANONICAL_PROTECTED_THOUGHT", thought)
    monkeypatch.setattr(screen, "CANONICAL_DIAGNOSTIC_PILOTS", diagnostics)
    precommit = screen.validate_precommit(_precommit())
    monkeypatch.setattr(
        screen, "FROZEN_DEVELOPMENT_INPUT_DIGESTS",
        {"semantic_pilot": precommit["inputs"]["semantic_pilot"]["sha256"]},
    )
    monkeypatch.setattr(
        screen, "FROZEN_DIAGNOSTIC_SOURCE_DIGESTS",
        frozenset({precommit["diagnostic_source_corpus_bindings"][0]["sha256"]}),
    )
    precommit["inputs"]["protected_natural"] = screen._snapshot_regular(
        natural)[0]
    precommit["inputs"]["protected_thought"] = screen._snapshot_regular(
        thought)[0]
    precommit["diagnostic_pilot_bindings"] = sorted(
        [screen._snapshot_regular(path)[0] for path in diagnostics],
        key=lambda binding: (binding["sha256"], binding["path"]),
    )
    monkeypatch.setattr(screen, "_precommit_binding_manifest", lambda value: ({}, frozenset()))
    monkeypatch.setattr(screen, "_verify_bound_files", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        screen, "_verify_precommit_format_prechecks", lambda value: None)
    monkeypatch.setattr(
        screen, "rebuild_bound_development_evidence",
        lambda value: value["development_evidence"],
    )

    screen.verify_precommit_evidence(precommit)

    drifted = copy.deepcopy(precommit)
    drifted["inputs"]["semantic_pilot"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="development input drifted"):
        screen.verify_precommit_evidence(drifted)

    precommit["diagnostic_pilot_bindings"] = precommit[
        "diagnostic_pilot_bindings"][1:]
    with pytest.raises(ValueError, match="pilot bindings are not exact"):
        screen.verify_precommit_evidence(precommit)


def test_validate_precommit_rejects_reserved_extra_deployment_label():
    value = _precommit()
    value["deployment_extra_bindings"] = {
        "screening_precommit": _binding("extra"),
    }

    with pytest.raises(ValueError, match="reserved label"):
        screen.validate_precommit(value)

    pair = _pair_precommit()
    pair["deployment_extra_bindings"]["model_artifact"] = _binding(
        "mixed-singular-model")
    with pytest.raises(ValueError, match="reserved label"):
        screen.validate_precommit(pair)

    historical_v2 = _precommit()
    historical_v2["deployment_extra_bindings"][
        "semantic_model_artifact"] = _binding("historical-extra")
    screen.validate_precommit(historical_v2)


def _reports_for_precommit(
    precommit: dict[str, object], precommit_binding: dict[str, object],
) -> tuple[dict[str, object], dict[str, object]]:
    inputs = precommit["inputs"]
    common = {
        label: inputs[label]
        for label in screen.COMMON_REPORT_BINDINGS
    }
    common.update(precommit["deployment_extra_bindings"])
    common["screening_precommit"] = precommit_binding
    semantic = {
        "model_name": precommit["candidate"]["model_name"],
        "endpoint": precommit["role_endpoints"]["semantic_adversarial"],
        "requested_openai_semantics": precommit["requested_semantics"][
            "semantic_adversarial"],
        "pilot_file_sha256": inputs["semantic_pilot"]["sha256"],
        "deployment_bindings": {
            **common,
            "runner_source_snapshot": inputs["semantic_runner_source"],
        },
    }
    thought = {
        "model_name": precommit["candidate"]["model_name"],
        "endpoint": precommit["role_endpoints"]["thought"],
        "requested_openai_semantics": precommit["requested_semantics"][
            "thought"],
        "pilot_file_sha256": inputs["thought_pilot"]["sha256"],
        "deployment_bindings": {
            **common,
            "runner_source_snapshot": inputs["thought_runner_source"],
        },
    }
    return semantic, thought


def _pair_reports_for_precommit(
    precommit: dict[str, object], precommit_binding: dict[str, object],
) -> tuple[dict[str, object], dict[str, object]]:
    inputs = precommit["inputs"]
    candidates = precommit["candidate"]["role_deployments"]
    common = {
        label: inputs[label]
        for label in screen.PAIR_COMMON_REPORT_BINDINGS
    }
    common.update(precommit["deployment_extra_bindings"])
    common["screening_precommit"] = precommit_binding
    semantic = {
        "model_name": candidates["semantic_adversarial"]["model_name"],
        "endpoint": precommit["role_endpoints"]["semantic_adversarial"],
        "requested_openai_semantics": precommit["requested_semantics"][
            "semantic_adversarial"],
        "pilot_file_sha256": inputs["semantic_pilot"]["sha256"],
        "deployment_bindings": {
            **common,
            "runner_source_snapshot": inputs["semantic_runner_source"],
        },
    }
    thought = {
        "model_name": candidates["thought"]["model_name"],
        "endpoint": precommit["role_endpoints"]["thought"],
        "requested_openai_semantics": precommit["requested_semantics"][
            "thought"],
        "pilot_file_sha256": inputs["thought_pilot"]["sha256"],
        "deployment_bindings": {
            **common,
            "runner_source_snapshot": inputs["thought_runner_source"],
        },
    }
    return semantic, thought


def test_report_joins_bind_exact_model_runtime_runner_pilot_and_precommit():
    precommit = screen.validate_precommit(_precommit())
    precommit_binding = _binding("precommit")
    semantic, thought = _reports_for_precommit(precommit, precommit_binding)

    screen._require_report_joins(
        precommit=precommit,
        precommit_binding=precommit_binding,
        semantic_report=semantic,
        thought_report=thought,
    )

    hostile_cases = []
    changed_model = copy.deepcopy((semantic, thought))
    changed_model[0]["model_name"] = "other-model"
    hostile_cases.append(changed_model)
    changed_endpoint = copy.deepcopy((semantic, thought))
    changed_endpoint[1]["endpoint"] = "http://127.0.0.1:9211"
    hostile_cases.append(changed_endpoint)
    changed_artifact = copy.deepcopy((semantic, thought))
    changed_artifact[0]["deployment_bindings"]["model_artifact"] = \
        _binding("other-artifact")
    hostile_cases.append(changed_artifact)
    changed_runner = copy.deepcopy((semantic, thought))
    changed_runner[1]["deployment_bindings"]["runner_source_snapshot"] = \
        _binding("other-runner")
    hostile_cases.append(changed_runner)
    changed_pilot = copy.deepcopy((semantic, thought))
    changed_pilot[0]["pilot_file_sha256"] = "0" * 64
    hostile_cases.append(changed_pilot)
    changed_precommit = copy.deepcopy((semantic, thought))
    changed_precommit[1]["deployment_bindings"]["screening_precommit"] = \
        _binding("other-precommit")
    hostile_cases.append(changed_precommit)
    extra_binding = copy.deepcopy((semantic, thought))
    extra_binding[0]["deployment_bindings"]["unbound_extra"] = \
        _binding("unbound-extra")
    hostile_cases.append(extra_binding)

    for hostile_semantic, hostile_thought in hostile_cases:
        with pytest.raises(ValueError):
            screen._require_report_joins(
                precommit=precommit,
                precommit_binding=precommit_binding,
                semantic_report=hostile_semantic,
                thought_report=hostile_thought,
            )


def test_role_pair_reports_bind_complete_pair_and_role_identity():
    precommit = screen.validate_precommit(_pair_precommit())
    precommit_binding = _binding("pair-precommit")
    semantic, thought = _pair_reports_for_precommit(
        precommit, precommit_binding)

    screen._require_report_joins(
        precommit=precommit,
        precommit_binding=precommit_binding,
        semantic_report=semantic,
        thought_report=thought,
    )

    hostile_cases = []
    wrong_model = copy.deepcopy((semantic, thought))
    wrong_model[0]["model_name"] = "thought-model"
    hostile_cases.append(wrong_model)
    wrong_endpoint = copy.deepcopy((semantic, thought))
    wrong_endpoint[1]["endpoint"] = "http://127.0.0.1:9210"
    hostile_cases.append(wrong_endpoint)
    missing_pair_binding = copy.deepcopy((semantic, thought))
    del missing_pair_binding[0]["deployment_bindings"][
        "thought_model_artifact"]
    hostile_cases.append(missing_pair_binding)
    swapped_binding = copy.deepcopy((semantic, thought))
    swapped_binding[1]["deployment_bindings"][
        "semantic_model_artifact"] = precommit["inputs"][
            "thought_model_artifact"]
    hostile_cases.append(swapped_binding)
    wrong_launcher = copy.deepcopy((semantic, thought))
    wrong_launcher[0]["deployment_bindings"][
        "thought_model_launcher"] = _binding("wrong-thought-launcher")
    hostile_cases.append(wrong_launcher)

    for hostile_semantic, hostile_thought in hostile_cases:
        with pytest.raises(ValueError):
            screen._require_report_joins(
                precommit=precommit,
                precommit_binding=precommit_binding,
                semantic_report=hostile_semantic,
                thought_report=hostile_thought,
            )


def test_source_checkout_must_match_clean_precommit_tip(tmp_path, monkeypatch):
    precommit = screen.validate_precommit(_precommit())
    monkeypatch.setattr(screen, "REPO_ROOT", tmp_path)
    responses = {
        ("rev-parse", "HEAD"): "c" * 40,
        ("status", "--porcelain"): "",
    }
    monkeypatch.setattr(
        screen, "_git_in", lambda root, *args: responses[args])

    screen._verify_source_checkout(precommit, tmp_path)

    responses[("status", "--porcelain")] = " M scripts/example.py"
    with pytest.raises(ValueError, match="clean precommit tip"):
        screen._verify_source_checkout(precommit, tmp_path)

    responses[("status", "--porcelain")] = ""
    responses[("rev-parse", "HEAD")] = "d" * 40
    with pytest.raises(ValueError, match="clean precommit tip"):
        screen._verify_source_checkout(precommit, tmp_path)

    other_root = tmp_path / "other"
    other_root.mkdir()
    with pytest.raises(ValueError, match="executing checkout"):
        screen._verify_source_checkout(precommit, other_root)


def test_port_probe_checks_ipv4_loopback():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]

        assert screen._port_is_open(port) is True


def test_port_probe_checks_ipv6_loopback():
    try:
        listener = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        listener.bind(("::1", 0))
    except OSError as exc:
        pytest.skip(f"IPv6 loopback is unavailable: {exc}")
    with listener:
        listener.listen()
        port = listener.getsockname()[1]

        assert screen._port_is_open(port) is True


def test_port_probe_fails_closed_on_unexpected_socket_error(monkeypatch):
    class BrokenSocket:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def settimeout(self, timeout):
            assert timeout == 0.2

        def connect_ex(self, address):
            return errno.EACCES

    monkeypatch.setattr(socket, "socket", lambda *args: BrokenSocket())

    with pytest.raises(ValueError, match="socket error"):
        screen._port_is_open(9210)


def test_role_passes_are_exact_and_independent():
    rule = screen.exact_pass_rule()
    semantic_metrics = {
        role: copy.deepcopy(rule[role])
        for role in ("semantic", "adversarial", "joint")
    }
    thought_metrics = copy.deepcopy(rule["thought"])

    passed = screen.classify_metrics(semantic_metrics, thought_metrics)
    assert passed["protected_evaluation_allowed_after_development_pass"] == {
        "semantic_adversarial_role": True,
        "thought_role": True,
    }

    semantic_metrics["adversarial"]["critical_false_accept_count"] = 1
    split = screen.classify_metrics(semantic_metrics, thought_metrics)
    assert split["protected_evaluation_allowed_after_development_pass"] == {
        "semantic_adversarial_role": False,
        "thought_role": True,
    }

    thought_metrics["unexpected"] = 0
    with pytest.raises(ValueError, match="metric keys are not exact"):
        screen.classify_metrics(semantic_metrics, thought_metrics)


def _classification() -> dict[str, object]:
    rule = screen.exact_pass_rule()
    observed = {
        "semantic_adversarial": {
            role: copy.deepcopy(rule[role])
            for role in ("semantic", "adversarial", "joint")
        },
        "thought": copy.deepcopy(rule["thought"]),
    }
    inputs = {
        "precommit": _binding("precommit"),
        "semantic_report": _binding("semantic-report"),
        "thought_report": _binding("thought-report"),
    }
    result = screen.classify_metrics(
        observed["semantic_adversarial"], observed["thought"])
    return {
        "schema": screen.CLASSIFICATION_SCHEMA,
        "scope": "development-screen-protected-evaluation-selection-only",
        "non_authoritative": True,
        "authority_granted": False,
        "judge_authority_granted": False,
        "calibration_digest_eligible": False,
        "certificate_eligible": False,
        "model_score_eligible": False,
        "training_data_eligible": False,
        "protected_fixture_consumed": False,
        "classified_at_utc": "2026-08-18T13:00:00Z",
        "candidate": _candidate(),
        "pass_profile": screen.PASS_PROFILE,
        "inputs": inputs,
        "observed_metrics": observed,
        "replays": {
            "semantic_adversarial": {
                "report_file_sha256": inputs["semantic_report"]["sha256"],
                "results_sha256": _sha("semantic-results"),
                "deployment_bindings_sha256": _sha("semantic-bindings"),
                "binding_files_verified": True,
            },
            "thought": {
                "report_file_sha256": inputs["thought_report"]["sha256"],
                "results_sha256": _sha("thought-results"),
                "deployment_bindings_sha256": _sha("thought-bindings"),
                "binding_files_verified": True,
            },
        },
        **result,
    }


def test_classification_schema_replays_and_cannot_grant_authority():
    classification = _classification()
    screen.validate_classification(classification)

    for field in (
        "authority_granted", "judge_authority_granted",
        "calibration_digest_eligible", "certificate_eligible",
        "model_score_eligible", "training_data_eligible",
        "protected_fixture_consumed",
    ):
        hostile = copy.deepcopy(classification)
        hostile[field] = True
        with pytest.raises(ValueError, match="posture"):
            screen.validate_classification(hostile)

    drifted = copy.deepcopy(classification)
    drifted["role_results"]["thought"]["qualified"] = False
    with pytest.raises(ValueError, match="does not replay"):
        screen.validate_classification(drifted)


def test_classification_schema_accepts_exact_role_pair_candidate():
    classification = _classification()
    classification["candidate"] = _pair_candidate()

    validated = screen.validate_classification(classification)

    assert validated["candidate"]["pair_name"] == "candidate-role-pair"
    collapsed = copy.deepcopy(classification)
    collapsed["candidate"]["role_deployments"]["thought"][
        "declared_lineage"] = "semantic-lineage"
    with pytest.raises(ValueError, match="lineages must be distinct"):
        screen.validate_classification(collapsed)


def test_strict_json_read_rejects_repeated_keys(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"schema":"a","schema":"b"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate JSON key"):
        screen._read_json_binding(path, "duplicate artifact")


def test_sealed_publication_refuses_overwrite(tmp_path):
    output = tmp_path / "screen.json"
    screen._publish_sealed(output, {"value": 1})
    original = output.read_bytes()

    assert (os.stat(output).st_mode & 0o777) == 0o444
    with pytest.raises(FileExistsError):
        screen._publish_sealed(output, {"value": 2})
    assert output.read_bytes() == original
    assert not list(tmp_path.glob(".judge-publish-*.tmp"))


def test_publish_sealed_ignores_restrictive_umask(tmp_path):
    output = tmp_path / "screen.json"
    previous_umask = os.umask(0o077)
    try:
        screen._publish_sealed(output, {"value": 1})
    finally:
        os.umask(previous_umask)

    assert stat.S_IMODE(os.lstat(output).st_mode) == 0o444
    assert not list(tmp_path.glob(".judge-publish-*.tmp"))


def test_publish_sealed_fstat_failure_closes_fd_and_leaves_public_retryable(
    tmp_path, monkeypatch,
):
    output = tmp_path / "screen.json"
    real_close = os.close
    closed = []

    def fail_fstat(_descriptor: int) -> os.stat_result:
        raise OSError("forced fstat failure")

    def record_close(descriptor: int) -> None:
        closed.append(descriptor)
        real_close(descriptor)

    with monkeypatch.context() as patch:
        patch.setattr(screen.os, "fstat", fail_fstat)
        patch.setattr(screen.os, "close", record_close)
        with pytest.raises(OSError, match="forced fstat failure") as raised:
            screen._publish_sealed(output, {"value": 1})

    assert len(closed) == 1
    assert not output.exists()
    staging = list(tmp_path.glob(".judge-publish-*.tmp"))
    assert len(staging) == 1
    assert "identity unavailable" in "\n".join(raised.value.__notes__)
    staging[0].unlink()
    screen._publish_sealed(output, {"value": 2})


def test_publish_sealed_prelink_failure_cleans_staging_and_allows_retry(
    tmp_path, monkeypatch,
):
    output = tmp_path / "screen.json"
    validate = screen._validate_sealed_publication
    with monkeypatch.context() as patch:
        patch.setattr(
            screen,
            "_validate_sealed_publication",
            lambda *_args: (_ for _ in ()).throw(
                ValueError("forced failure")),
        )
        with pytest.raises(ValueError, match="forced failure"):
            screen._publish_sealed(output, {"value": 1})

    assert not output.exists()
    assert not list(tmp_path.glob(".judge-publish-*.tmp"))
    screen._publish_sealed(output, {"value": 2})
    validate(output, os.lstat(output))


def test_publish_sealed_preserves_destination_inserted_before_link(
    tmp_path, monkeypatch,
):
    output = tmp_path / "screen.json"
    real_link = os.link

    def insert_destination_then_link(
        source: os.PathLike[str], destination: os.PathLike[str],
        *, follow_symlinks: bool = True,
    ) -> None:
        Path(destination).write_text("inserted", encoding="utf-8")
        real_link(
            source, destination, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(screen.os, "link", insert_destination_then_link)
    with pytest.raises(FileExistsError):
        screen._publish_sealed(output, {"value": 1})

    assert output.read_text(encoding="utf-8") == "inserted"
    assert not list(tmp_path.glob(".judge-publish-*.tmp"))


def test_publish_sealed_postlink_replacement_is_preserved(
    tmp_path, monkeypatch,
):
    output = tmp_path / "screen.json"
    validate = screen._validate_sealed_publication

    def replace_public_destination(
        path: Path, created: os.stat_result, expected_links: int = 1,
    ) -> None:
        if path == output:
            path.unlink()
            path.write_text("replacement", encoding="utf-8")
            raise ValueError("forced post-link replacement")
        validate(path, created, expected_links)

    monkeypatch.setattr(
        screen, "_validate_sealed_publication", replace_public_destination)
    with pytest.raises(ValueError, match="forced post-link replacement"):
        screen._publish_sealed(output, {"value": 1})

    assert output.read_text(encoding="utf-8") == "replacement"
    assert not list(tmp_path.glob(".judge-publish-*.tmp"))


def test_publish_sealed_directory_fsync_failure_leaves_committed_output(
    tmp_path, monkeypatch,
):
    output = tmp_path / "screen.json"
    real_fstat = os.fstat
    real_fsync = os.fsync

    def fail_directory_fsync(descriptor: int) -> None:
        if stat.S_ISDIR(real_fstat(descriptor).st_mode):
            raise OSError("forced directory fsync failure")
        real_fsync(descriptor)

    with monkeypatch.context() as patch:
        patch.setattr(screen.os, "fsync", fail_directory_fsync)
        with pytest.raises(OSError, match="forced directory fsync failure"):
            screen._publish_sealed(output, {"value": 1})

    assert stat.S_IMODE(os.lstat(output).st_mode) == 0o444
    assert output.read_bytes() == b'{\n  "value": 1\n}\n'
    assert not list(tmp_path.glob(".judge-publish-*.tmp"))
    with pytest.raises(FileExistsError):
        screen._publish_sealed(output, {"value": 2})
    assert output.read_bytes() == b'{\n  "value": 1\n}\n'


def test_build_precommit_allows_snapshots_to_cross_timestamp_ticks(
    tmp_path, monkeypatch,
):
    fixed_sha = "c" * 40

    def binding_for(path):
        resolved = str(Path(path).resolve())
        return {
            "path": resolved,
            "bytes": len(resolved),
            "sha256": hashlib.sha256(resolved.encode("utf-8")).hexdigest(),
        }

    monkeypatch.setattr(
        screen, "_utc_now",
        iter([
            "2026-08-23T12:00:00Z",
            "2026-08-23T12:00:02Z",
            "2026-08-23T12:00:03Z",
        ]).__next__,
    )
    monkeypatch.setattr(
        screen, "_git",
        lambda *args: fixed_sha if args[0] == "rev-parse" else "",
    )
    monkeypatch.setattr(screen, "_candidate_processes", lambda marker: [])
    monkeypatch.setattr(screen, "_port_is_open", lambda port: False)
    monkeypatch.setattr(
        screen, "_snapshot_inputs",
        lambda paths: {label: binding_for(path) for label, path in paths.items()},
    )
    monkeypatch.setattr(
        screen, "_snapshot_named_paths",
        lambda paths, **kwargs: {
            label: binding_for(path) for label, path in sorted(paths.items())
        },
    )
    monkeypatch.setattr(
        screen, "_require_format_prechecks",
        lambda paths, **kwargs: {
            label: binding_for(path) for label, path in sorted(paths.items())
        },
    )
    monkeypatch.setattr(
        screen, "_snapshot_regular", lambda path: (binding_for(path), None))
    monkeypatch.setattr(
        screen, "read_regular_json", lambda path: ({"kind": str(path)}, None))
    monkeypatch.setattr(
        screen, "read_regular_records", lambda path: ([{"row": 1}], None))
    monkeypatch.setattr(
        screen.english_generation_manifest, "validate_generation_manifest",
        lambda value: None,
    )
    monkeypatch.setattr(screen, "_load_json_list", lambda paths: [{}])
    monkeypatch.setattr(screen, "_load_record_sets", lambda paths: [[{}]])
    monkeypatch.setattr(
        screen, "rebuild_development_evidence",
        lambda **kwargs: _development_evidence(),
    )
    monkeypatch.setattr(screen, "verify_precommit_evidence", lambda value: None)
    published = {}

    def publish(output, value):
        published["value"] = copy.deepcopy(value)
        return Path(output)

    monkeypatch.setattr(
        screen, "_publish_sealed",
        publish,
    )

    semantic_precheck = tmp_path / "semantic-precheck.json"
    thought_precheck = tmp_path / "thought-precheck.json"
    protected_thought = tmp_path / "protected-thought.json"
    args = SimpleNamespace(
        output=str(tmp_path / "precommit.json"),
        semantic_endpoint="http://127.0.0.1:9210",
        thought_endpoint="http://127.0.0.1:9210",
        process_marker=["candidate-model"],
        check_port=[9210],
        model_artifact=str(tmp_path / "model.gguf"),
        runtime_executable=str(tmp_path / "runtime"),
        model_launcher=str(tmp_path / "launcher"),
        router_executable=str(tmp_path / "router"),
        router_config=str(tmp_path / "router.yaml"),
        semantic_pilot=str(tmp_path / "semantic-pilot.json"),
        thought_pilot=str(tmp_path / "thought-pilot.json"),
        source_candidates=str(tmp_path / "candidates.jsonl"),
        source_generation_manifest=str(tmp_path / "generation.json"),
        protected_natural=str(tmp_path / "protected-natural.json"),
        protected_thought=str(protected_thought),
        deployment_bind_file=[],
        semantic_format_precheck=str(semantic_precheck),
        thought_format_precheck=str(thought_precheck),
        diagnostic_pilot=[str(protected_thought)],
        diagnostic_source_corpus=[str(tmp_path / "diagnostic.jsonl")],
        model_name="candidate-model",
        declared_lineage="candidate-lineage",
        base_repository="example/base",
        base_revision="a" * 40,
        conversion_repository="example/conversion",
        conversion_revision="b" * 40,
    )

    screen._build_command(args)

    assert published["value"]["created_at_utc"] == "2026-08-23T12:00:02Z"
    assert published["value"]["preload_checks"] == {
        "initial_check_at_utc": "2026-08-23T12:00:00Z",
        "final_check_at_utc": "2026-08-23T12:00:03Z",
        "process_markers": ["candidate-model"],
        "loopback_ports": [9210],
        "candidate_process_count": 0,
        "open_port_count": 0,
    }


def test_build_pair_emits_exact_role_distinct_v4_document(
    tmp_path, monkeypatch,
):
    fixed_sha = "c" * 40

    def binding_for(path):
        resolved = str(Path(path).resolve())
        return {
            "path": resolved,
            "bytes": len(resolved),
            "sha256": hashlib.sha256(resolved.encode("utf-8")).hexdigest(),
        }

    monkeypatch.setattr(
        screen,
        "_utc_now",
        iter([
            "2026-08-24T12:00:00Z",
            "2026-08-24T12:00:02Z",
            "2026-08-24T12:00:03Z",
        ]).__next__,
    )
    monkeypatch.setattr(
        screen, "_git",
        lambda *args: fixed_sha if args[0] == "rev-parse" else "",
    )
    monkeypatch.setattr(screen, "_candidate_processes", lambda marker: [])
    monkeypatch.setattr(screen, "_port_is_open", lambda port: False)
    monkeypatch.setattr(
        screen,
        "_role_router_start_ports",
        lambda bindings: {
            "semantic_adversarial": 5800,
            "thought": 5801,
        },
    )
    monkeypatch.setattr(
        screen, "_snapshot_inputs",
        lambda paths, **kwargs: {
            label: binding_for(path) for label, path in paths.items()
        },
    )
    monkeypatch.setattr(
        screen, "_snapshot_named_paths",
        lambda paths, **kwargs: {
            label: binding_for(path) for label, path in sorted(paths.items())
        },
    )
    precheck_calls = []

    def require_prechecks(paths, **kwargs):
        precheck_calls.append(copy.deepcopy(kwargs))
        return {
            label: binding_for(path) for label, path in sorted(paths.items())
        }

    monkeypatch.setattr(
        screen, "_require_format_prechecks", require_prechecks)
    monkeypatch.setattr(
        screen, "_snapshot_regular", lambda path: (binding_for(path), None))
    monkeypatch.setattr(
        screen, "read_regular_json", lambda path: ({"kind": str(path)}, None))
    monkeypatch.setattr(
        screen, "read_regular_records", lambda path: ([{"row": 1}], None))
    monkeypatch.setattr(
        screen.english_generation_manifest, "validate_generation_manifest",
        lambda value: None,
    )
    monkeypatch.setattr(screen, "_load_json_list", lambda paths: [{}])
    monkeypatch.setattr(screen, "_load_record_sets", lambda paths: [[{}]])
    monkeypatch.setattr(
        screen, "rebuild_development_evidence",
        lambda **kwargs: _development_evidence(),
    )
    monkeypatch.setattr(screen, "verify_precommit_evidence", lambda value: None)
    published = {}

    def publish(output, value):
        published["value"] = copy.deepcopy(value)
        return Path(output)

    monkeypatch.setattr(screen, "_publish_sealed", publish)
    protected_thought = tmp_path / "protected-thought.json"
    args = SimpleNamespace(
        output=str(tmp_path / "pair-precommit.json"),
        pair_name="candidate-role-pair",
        semantic_endpoint="http://127.0.0.1:9210",
        thought_endpoint="http://127.0.0.1:9211",
        process_marker=["semantic-model", "thought-model"],
        check_port=[9210, 9211],
        semantic_model_artifact=str(tmp_path / "semantic.gguf"),
        thought_model_artifact=str(tmp_path / "thought.gguf"),
        runtime_executable=str(tmp_path / "runtime"),
        semantic_model_launcher=str(tmp_path / "semantic-launcher"),
        thought_model_launcher=str(tmp_path / "thought-launcher"),
        router_executable=str(tmp_path / "router"),
        semantic_router_config=str(tmp_path / "semantic-router.yaml"),
        thought_router_config=str(tmp_path / "thought-router.yaml"),
        semantic_pilot=str(tmp_path / "semantic-pilot.json"),
        thought_pilot=str(tmp_path / "thought-pilot.json"),
        source_candidates=str(tmp_path / "candidates.jsonl"),
        source_generation_manifest=str(tmp_path / "generation.json"),
        protected_natural=str(tmp_path / "protected-natural.json"),
        protected_thought=str(protected_thought),
        deployment_bind_file=[],
        semantic_format_precheck=str(tmp_path / "semantic-precheck.json"),
        thought_format_precheck=str(tmp_path / "thought-precheck.json"),
        diagnostic_pilot=[str(protected_thought)],
        diagnostic_source_corpus=[str(tmp_path / "diagnostic.jsonl")],
        semantic_model_name="semantic-model",
        semantic_declared_lineage="semantic-lineage",
        semantic_base_repository="example/semantic-base",
        semantic_base_revision="1" * 40,
        semantic_conversion_repository="example/conversion",
        semantic_conversion_revision="2" * 40,
        thought_model_name="thought-model",
        thought_declared_lineage="thought-lineage",
        thought_base_repository="example/thought-base",
        thought_base_revision="3" * 40,
        thought_conversion_repository="example/conversion",
        thought_conversion_revision="4" * 40,
    )

    screen._build_pair_command(args)

    document = published["value"]
    assert document["schema"] == screen.PAIR_PRECOMMIT_SCHEMA
    assert document["candidate"] == _pair_candidate()
    assert set(document["inputs"]) == screen.PAIR_PRECOMMIT_INPUT_KEYS
    assert document["role_upstream_ports"] == {
        "semantic_adversarial": 5800,
        "thought": 5801,
    }
    assert document["preload_checks"]["loopback_ports"] == [
        5800, 5801, 9210, 9211,
    ]
    assert precheck_calls == [{
        "role_endpoints": document["role_endpoints"],
        "model_names": {
            "semantic_adversarial": "semantic-model",
            "thought": "thought-model",
        },
    }]


def _current_generation_manifest() -> dict[str, object]:
    policy = generation_manifest.build_complexity_policy(
        source="families",
        requested_starting_tier=0,
        auto_complexity=False,
        max_tier=3,
        novelty_window=2_000,
        novelty_threshold=0.02,
    )
    return candidate_generator.build_generation_run_manifest(
        source="families",
        family_balance="registry",
        dedup_mode="structural",
        topics=None,
        require_citation=True,
        per_file=100,
        max_candidate_attempts=0,
        complexity_policy=policy,
        target_unique_skeletons=0,
        external_dupe_state=generation_manifest.build_external_dupe_state([]),
    )


def _family_candidates(start: int) -> list[dict[str, object]]:
    families = candidate_generator._load_families()
    rows = []
    for family_index in range(len(families)):
        for round_index in range(64):
            row = candidate_generator.build_family_candidate(
                start + (round_index * len(families)) + family_index,
                complexity=(round_index + family_index) % 4,
                family_index=family_index,
                family_balance="registry",
            )
            if semantic_builder._eligible(row) is None:
                continue
            try:
                natural = promote_oracle_reference(row)["response"]
                semantic_builder.natural_answer_polarity_flip(natural)
            except ValueError:
                continue
            rows.append(row)
            break
    assert len(rows) == 24
    return rows


def test_rebuilds_exact_pilots_and_rejects_source_overlap():
    diagnostic_candidates = _family_candidates(10_000)
    protected_semantic = semantic_builder.build_pilot(
        diagnostic_candidates,
        [],
        pair_count=24,
        valid_response_source="family_natural_response",
    )
    protected_thought = thought_builder.build_thought_pilot(
        diagnostic_candidates, protected_semantic)
    diagnostic_fingerprints = {
        case["source_fingerprint"]
        for case in protected_thought["cases"]
    }

    protected_natural = [
        promote_oracle_reference(
            candidate_generator.build_family_candidate(
                20_000 + index,
                complexity=index % 4,
                family_index=0,
                family_balance="registry",
            )
        )
        for index in range(50)
    ]
    candidates = _family_candidates(30_000)
    semantic = semantic_builder.build_pilot(
        candidates,
        protected_natural,
        pair_count=24,
        valid_response_source="family_natural_response",
        excluded_source_fingerprints=diagnostic_fingerprints,
    )
    thought = thought_builder.build_thought_pilot(candidates, semantic)
    arguments = {
        "candidates": candidates,
        "semantic_pilot": semantic,
        "thought_pilot": thought,
        "generation_manifest": _current_generation_manifest(),
        "protected_natural": protected_natural,
        "diagnostic_pilots": [protected_semantic, protected_thought],
        "diagnostic_source_corpora": [diagnostic_candidates],
    }

    evidence = screen.rebuild_development_evidence(**arguments)

    assert evidence["semantic_rebuild_exact"] is True
    assert evidence["thought_rebuild_exact"] is True
    assert evidence["selected_source_coordinate_count"] == 24
    assert evidence["protected_natural_source_fingerprint_count"] == 100
    assert evidence["fingerprint_overlap_count"] == 0
    assert evidence["coordinate_overlap_count"] == 0

    hostile = copy.deepcopy(arguments)
    hostile["protected_natural"] = list(protected_natural)
    selected_fingerprint = semantic["cases"][0]["source_fingerprint"]
    selected_row = next(
        row for row in candidates
        if candidate_generator.candidate_fingerprint(row)
        == selected_fingerprint
    )
    hostile["protected_natural"][0] = promote_oracle_reference(selected_row)
    with pytest.raises(ValueError):
        screen.rebuild_development_evidence(**hostile)
