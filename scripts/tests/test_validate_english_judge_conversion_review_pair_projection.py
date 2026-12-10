"""Pure synthetic tests for the schema-v2 replay pair projector."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import FrozenInstanceError
import hashlib
from itertools import combinations
import os
from pathlib import Path
import sys
from typing import Any, Callable

import pytest


SCRIPTS = Path(__file__).resolve().parents[1]
REPO_ROOT = SCRIPTS.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import validate_english_judge_conversion_review as validator  # noqa: E402


POLICY_BYTES = (
    REPO_ROOT
    / "docs/reference/english_judge_conversion_review_policy.v1.json"
).read_bytes()
POLICY = validator.parse_canonical_json(
    POLICY_BYTES, label="test conversion-review policy", pretty=True
)
FALSE_FIELDS = tuple(POLICY["schema_v2_replay_projection"]["report_false_fields"])


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _pretty(value: Any) -> bytes:
    return validator.canonical_json_bytes(value, pretty=True)


def _set_self_digest(value: dict[str, Any], field: str) -> None:
    value[field] = ""
    value[field] = validator.self_hashed_object_sha256(value, field)


def _false_flags() -> dict[str, bool]:
    return {field: False for field in FALSE_FIELDS}


def _runtime_manifest(*, worker_byte_length: int = 31) -> dict[str, Any]:
    value: dict[str, Any] = {
        "schema": "english-judge-gguf-conversion-runtime-v1",
        "non_authoritative": True,
        "python": {"version": "3.12.8"},
        "worker": {
            "path": "/opt/cmodels/conversion_worker.py",
            "byte_length": worker_byte_length,
            "sha256": "1" * 64,
        },
        "requirements_lock": {
            "path": "/opt/cmodels/requirements-cpu.lock",
            "byte_length": 41,
            "sha256": "2" * 64,
        },
        "llama_cpp_inventory": {
            "path": "/opt/cmodels/llama-cpp-inventory.json",
            "byte_length": 51,
            "sha256": "3" * 64,
        },
        "package_inventory": {
            "path": "/opt/cmodels/package-inventory.json",
        },
        "shared_library_inventory": {
            "path": "/opt/cmodels/shared-library-inventory.json",
        },
        "cpu_only": {
            "rejected_elf_gpu_references": [],
            "rejected_libraries": [],
            "rejected_packages": [],
            "torch_cuda_available": False,
            "torch_cuda_built": False,
            "torch_cuda_version": None,
            "torch_version": "2.8.0+cpu",
        },
        "manifest_sha256": "",
        **_false_flags(),
    }
    _set_self_digest(value, "manifest_sha256")
    return value


def _build_host_runtime() -> dict[str, Any]:
    return {
        "git_client": {"path": "/usr/bin/git", "sha256": "4" * 64},
        "docker_client": {"path": "/usr/bin/docker", "sha256": "5" * 64},
        "docker_socket": {"device": 1, "inode": 2},
        "runc": {"path": "/usr/bin/runc", "sha256": "6" * 64},
        "docker_server": {
            "client_version": "28.3.3",
            "client_api_version": "1.51",
            "server_version": "28.3.3",
            "os": "linux",
            "architecture": "x86_64",
            "default_runtime": "runc",
            "runc_path": "/usr/bin/runc",
            "runc_commit": "7" * 40,
            "pids_limit": True,
            "cgroup_driver": "systemd",
            "cgroup_version": "2",
            "security_options": ["name=seccomp", "name=cgroupns"],
            "server_id": "synthetic-daemon",
        },
    }


def _image_build_report(
    runtime_manifest_bytes: bytes,
    runtime_manifest: dict[str, Any],
    *,
    worker_byte_length: int = 31,
    image_id: Any = "sha256:" + "0" * 64,
    implementation_commit: Any = "8" * 40,
    implementation_tree: Any = "9" * 40,
    converter_commit: Any = "a" * 40,
    converter_tree: Any = "b" * 40,
) -> dict[str, Any]:
    runtime_binding = {
        "path": "/opt/cmodels/runtime-manifest.json",
        "schema": "english-judge-gguf-conversion-runtime-v1",
        "byte_length": len(runtime_manifest_bytes),
        "sha256": _sha(runtime_manifest_bytes),
        "manifest_sha256": runtime_manifest["manifest_sha256"],
    }
    value: dict[str, Any] = {
        "schema": "english-judge-gguf-conversion-image-build-v1",
        "mode": "protected_free_closed_conversion_image_build",
        "created_at_utc": "2026-08-29T12:00:00+00:00",
        "non_authoritative": True,
        "implementation": {
            "commit": implementation_commit,
            "tree": implementation_tree,
            "sources": {
                "scripts/containers/english_judge_gguf_conversion/conversion_worker.py": {
                    "byte_length": worker_byte_length,
                    "sha256": "1" * 64,
                }
            },
        },
        "converter": {
            "commit": converter_commit,
            "tree": converter_tree,
            "closure": {
                "file_count": 17,
                "byte_length": 1700,
                "inventory_sha256": "c" * 64,
            },
        },
        "requirements_lock": {
            "byte_length": 41,
            "sha256": "2" * 64,
        },
        "wheelhouse": {"file_count": 3, "sha256": "d" * 64},
        "build_context": {"file_count": 7, "sha256": "e" * 64},
        "base_image": {"os": "linux", "architecture": "amd64"},
        "host_runtime": _build_host_runtime(),
        "build": {
            "argv": ["docker", "build"],
            "argv_sha256": "f" * 64,
            "network": "none",
            "pull": False,
            "cache": False,
            "buildkit": False,
            "force_remove_intermediate_containers": True,
            "platform": "linux/amd64",
            "exit_code": 0,
        },
        "image": {
            "absent_before_build": True,
            "architecture": "amd64",
            "os": "linux",
            "image_id": image_id,
            "inspect_sha256": "1" * 64,
        },
        "runtime_manifest": runtime_binding,
        "runtime_manifest_companion": {
            "byte_length": len(runtime_manifest_bytes),
            "sha256": _sha(runtime_manifest_bytes),
        },
        "embedded_llama_inventory": {
            "byte_length": 51,
            "sha256": "3" * 64,
            "file_inventory_sha256": "c" * 64,
        },
        "report_sha256": "",
        **_false_flags(),
    }
    _set_self_digest(value, "report_sha256")
    return value


def _live_host_runtime(build_runtime: dict[str, Any]) -> dict[str, Any]:
    value = deepcopy(build_runtime)
    docker_server = value["docker_server"]
    docker_server["id"] = docker_server.pop("server_id")
    value["invoking_operator"] = {"uid": 1000, "gid": 1000}
    value["cgroup_namespace"] = {"inode": 9001, "link": "cgroup:[9001]"}
    return value


def _embedded_image_build(
    image_build: dict[str, Any], image_build_bytes: bytes
) -> dict[str, Any]:
    return {
        "path": "/synthetic/non-authoritative/image-build-report.json",
        "byte_length": len(image_build_bytes),
        "sha256": _sha(image_build_bytes),
        "report_sha256": image_build["report_sha256"],
        "implementation": deepcopy(image_build["implementation"]),
        "converter": deepcopy(image_build["converter"]),
        "wheelhouse": deepcopy(image_build["wheelhouse"]),
        "build_context": deepcopy(image_build["build_context"]),
        "base_image": deepcopy(image_build["base_image"]),
        "host_runtime": deepcopy(image_build["host_runtime"]),
        "build": deepcopy(image_build["build"]),
        "image": deepcopy(image_build["image"]),
        "runtime_manifest": deepcopy(image_build["runtime_manifest"]),
        "runtime_manifest_companion": deepcopy(
            image_build["runtime_manifest_companion"]
        ),
    }


def _resign_report(report: dict[str, Any]) -> bytes:
    staged = report["staged_inputs"]
    staged["inventory_sha256"] = validator.canonical_object_sha256(
        staged["inventory"]
    )
    for artifact in ("base", "adapter"):
        replay = report["replay"][artifact]
        replay["command_sha256"] = validator.canonical_object_sha256(
            replay["command"]
        )
    report["conversion_runtime_sha256"] = validator.canonical_object_sha256(
        report["conversion_runtime"]
    )
    report["deployment_sha256"] = validator.canonical_object_sha256(
        report["deployment"]
    )
    _set_self_digest(report, "report_sha256")
    return _pretty(report)


def _report(
    role: str,
    image_build: dict[str, Any],
    image_build_bytes: bytes,
) -> dict[str, Any]:
    role_digit = "2" if role == "semantic_adversarial" else "3"
    base = {"byte_length": 101, "sha256": "4" * 64}
    adapter = {"byte_length": 202, "sha256": role_digit * 64}
    embedded = _embedded_image_build(image_build, image_build_bytes)
    live_host = _live_host_runtime(image_build["host_runtime"])
    validation = {"validated": True, "digest": "5" * 64}
    report: dict[str, Any] = {
        "schema": "english-judge-gguf-conversion-replay-v2",
        "mode": "protected_free_staged_closed_conversion_replay",
        "created_at_utc": "2026-08-29T12:01:00+00:00",
        "non_authoritative": True,
        "role": role,
        "conversion_reproduced": True,
        "staged_inputs_authenticated": True,
        "conversion_runtime_closed_observed": True,
        "training_packet": {
            "role": role,
            "manifest_sha256": role_digit * 64,
            "base_repository": "synthetic/base-model",
            "base_revision": "6" * 40,
        },
        "source_training_validation": validation,
        "staged_inputs": {
            "directories_mode": "0555",
            "files_mode": "0444",
            "symlink_free": True,
            "validation": deepcopy(validation),
            "inventory": {"files": ["adapter", "base"]},
            "inventory_sha256": "",
        },
        "implementation": {
            "commit": image_build["implementation"]["commit"],
            "tree": image_build["implementation"]["tree"],
        },
        "conversion_runtime": {
            "schema": "english-judge-gguf-conversion-runtime-binding-v1",
            "image": {
                "id": image_build["image"]["image_id"],
                "inspect_sha256": image_build["image"]["inspect_sha256"],
                "os": "linux",
                "architecture": "amd64",
            },
            "container": {
                "image_id": image_build["image"]["image_id"],
                "pids_limit": 256,
            },
            "image_build_report": embedded,
            "runtime_manifest": {
                "byte_length": image_build["runtime_manifest"]["byte_length"],
                "sha256": image_build["runtime_manifest"]["sha256"],
                "manifest_sha256": image_build["runtime_manifest"][
                    "manifest_sha256"
                ],
            },
            "host_runtime": live_host,
            "role_runtime_nonce": role,
        },
        "conversion_runtime_sha256": "",
        "worker_evidence": {
            "preflight": {
                "input_symlink_free": True,
                "uid": 1000,
                "gid": 1000,
                "cgroup": {
                    "host_namespace_inode": 9001,
                    "host_namespace_link": "cgroup:[9001]",
                    "pids_max": 256,
                },
                "torch_version": "2.8.0+cpu",
                "torch_cuda_version": None,
                "torch_cuda_available": False,
                "torch_cuda_built": False,
            }
        },
        "expected_deployment_artifacts": {
            "base": deepcopy(base),
            "adapter": deepcopy(adapter),
        },
        "replay": {
            "base": {
                "exact_match": True,
                "exit_code": 0,
                "generated": deepcopy(base),
                "command": {"argv": ["convert", "base", role]},
                "command_sha256": "",
            },
            "adapter": {
                "exact_match": True,
                "exit_code": 0,
                "generated": deepcopy(adapter),
                "command": {"argv": ["convert", "adapter", role]},
                "command_sha256": "",
            },
        },
        "deployment": {
            "schema": "english-judge-gguf-deployment-binding-v1",
            "role": role,
            "training_manifest_sha256": role_digit * 64,
            "base_repository": "synthetic/base-model",
            "base_revision": "6" * 40,
            "base_gguf": {**base, "outtype": "q8_0"},
            "adapter_gguf": {**adapter, "outtype": "bf16"},
            "runtime_lora_scale": "1.0",
        },
        "deployment_sha256": "",
        "report_sha256": "",
        **_false_flags(),
    }
    _resign_report(report)
    return report


def _fixture(
    *,
    runtime_worker_byte_length: int = 31,
    build_worker_byte_length: int = 31,
    image_id: Any = "sha256:" + "0" * 64,
    implementation_commit: Any = "8" * 40,
    implementation_tree: Any = "9" * 40,
    converter_commit: Any = "a" * 40,
    converter_tree: Any = "b" * 40,
) -> dict[str, Any]:
    runtime = _runtime_manifest(worker_byte_length=runtime_worker_byte_length)
    runtime_bytes = _pretty(runtime)
    build = _image_build_report(
        runtime_bytes,
        runtime,
        worker_byte_length=build_worker_byte_length,
        image_id=image_id,
        implementation_commit=implementation_commit,
        implementation_tree=implementation_tree,
        converter_commit=converter_commit,
        converter_tree=converter_tree,
    )
    build_bytes = _pretty(build)
    semantic = _report("semantic_adversarial", build, build_bytes)
    thought = _report("thought", build, build_bytes)
    return {
        "runtime": runtime,
        "runtime_bytes": runtime_bytes,
        "build": build,
        "build_bytes": build_bytes,
        "semantic": semantic,
        "semantic_bytes": _resign_report(semantic),
        "thought": thought,
        "thought_bytes": _resign_report(thought),
    }


def _project(fixture: dict[str, Any], **overrides: bytes) -> Any:
    arguments = {
        "policy_bytes": POLICY_BYTES,
        "semantic_adversarial_report_bytes": fixture["semantic_bytes"],
        "thought_report_bytes": fixture["thought_bytes"],
        "image_build_report_bytes": fixture["build_bytes"],
        "runtime_manifest_bytes": fixture["runtime_bytes"],
    }
    arguments.update(overrides)
    return validator.project_schema_v2_pair(**arguments)


def _findings(role: str) -> dict[str, Any]:
    value: dict[str, Any] = {
        "schema_version": POLICY["schema_version"],
        "kind": POLICY["kind_values"]["protected_free_findings"],
        "role": role,
        "checks": {
            field: True for field in POLICY["schemas"]["review_check_fields"]
        },
        "blocker_count": 0,
        "protected_input_flags": {
            field: False
            for field in POLICY["schemas"]["false_protected_input_flags"]
        },
        "authority_flags": {
            field: False
            for field in POLICY["schemas"]["false_authority_flags"]
        },
        "findings_sha256": "",
    }
    _set_self_digest(value, "findings_sha256")
    return value


def _findings_bytes(role: str) -> bytes:
    return _pretty(_findings(role))


def _project_with_findings(
    fixture: dict[str, Any],
    **overrides: bytes,
) -> Any:
    arguments = {
        "policy_bytes": POLICY_BYTES,
        "semantic_adversarial_report_bytes": fixture["semantic_bytes"],
        "thought_report_bytes": fixture["thought_bytes"],
        "image_build_report_bytes": fixture["build_bytes"],
        "runtime_manifest_bytes": fixture["runtime_bytes"],
        "semantic_adversarial_findings_bytes": _findings_bytes(
            "semantic_adversarial"
        ),
        "thought_findings_bytes": _findings_bytes("thought"),
    }
    arguments.update(overrides)
    return validator.project_schema_v2_pair_with_findings(**arguments)


def test_projects_exact_pair_to_frozen_non_authoritative_values() -> None:
    fixture = _fixture()
    original_inputs = tuple(
        fixture[key]
        for key in ("semantic_bytes", "thought_bytes", "build_bytes", "runtime_bytes")
    )

    result = _project(fixture)

    assert result.non_authoritative is True
    assert result.conversion_provenance_reviewed is False
    assert result.independent_review_completed is False
    assert result.evidence_manifest_built is False
    assert result.runtime_closure_validated is False
    assert tuple(item.role for item in result.roles) == (
        "semantic_adversarial",
        "thought",
    )
    assert tuple(
        fixture[key]
        for key in ("semantic_bytes", "thought_bytes", "build_bytes", "runtime_bytes")
    ) == original_inputs
    with pytest.raises(FrozenInstanceError):
        result.non_authoritative = False  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        result.roles[0].role = "thought"  # type: ignore[misc]

    for role in result.roles:
        member = validator.strict_json_loads(
            role.role_member_canonical_json, label="projected role member"
        )
        assert validator.canonical_json_bytes(member) == role.role_member_canonical_json
        assert role.role_member_sha256 == validator.self_hashed_object_sha256(
            member, "role_member_sha256"
        )
        assert role.replay_report_file_sha256 == _sha(
            fixture[f"{'semantic' if role.role == 'semantic_adversarial' else 'thought'}_bytes"]
        )
    left_member = validator.strict_json_loads(
        result.roles[0].role_member_canonical_json, label="left role member"
    )
    right_member = validator.strict_json_loads(
        result.roles[1].role_member_canonical_json, label="right role member"
    )
    assert left_member["base_gguf"] == right_member["base_gguf"]

    expected_pair = validator.canonical_object_sha256(
        [item.role_member_sha256 for item in result.roles]
    )
    assert result.pair_members_sha256 == expected_pair
    shared = validator.strict_json_loads(
        result.partial_shared_projection_canonical_json,
        label="partial shared projection",
    )
    assert validator.canonical_json_bytes(shared) == (
        result.partial_shared_projection_canonical_json
    )


def test_synthetic_projection_golden_hashes() -> None:
    result = _project(_fixture())
    assert tuple(item.role_member_sha256 for item in result.roles) == (
        "5c85bd0c830f245a3d676e42328f6d71731fd372b849c11aacae568434cbd166",
        "13eca457162a7ceb7fb16c5919a0401c24510cf6e5d595b6beb57a1407a44ed1",
    )
    assert result.pair_members_sha256 == (
        "4d50653fbc5e97cf6f6d87491e12d4f9cb0a2f1faafeba71f03c281dcd7276d2"
    )
    assert _sha(result.partial_shared_projection_canonical_json) == (
        "70444f8883d74fcff7f624434b79ca6d5e3a631e2febb72d9eec3fe004913f8f"
    )


def test_companion_key_counts_are_exact_policy_boundaries() -> None:
    fixture = _fixture()
    assert len(fixture["build"]) == 37
    assert len(fixture["runtime"]) == 30
    _project(fixture)


ReportMutation = Callable[[dict[str, Any]], None]


def _extra_top_key(report: dict[str, Any]) -> None:
    report["smuggled_authority"] = False


def _false_integer_alias(report: dict[str, Any]) -> None:
    report[FALSE_FIELDS[0]] = 0


def _wrong_mode(report: dict[str, Any]) -> None:
    report["mode"] = "other"


def _wrong_role(report: dict[str, Any]) -> None:
    report["role"] = "thought"
    report["training_packet"]["role"] = "thought"
    report["deployment"]["role"] = "thought"


def _base_join_mismatch(report: dict[str, Any]) -> None:
    report["expected_deployment_artifacts"]["base"]["sha256"] = "9" * 64


def _embedded_unknown_key(report: dict[str, Any]) -> None:
    report["conversion_runtime"]["image_build_report"]["extra"] = False


def _normalized_build_mismatch(report: dict[str, Any]) -> None:
    report["conversion_runtime"]["image_build_report"]["wheelhouse"] = {
        "file_count": 4,
        "sha256": "d" * 64,
    }


def _host_runtime_mismatch(report: dict[str, Any]) -> None:
    report["conversion_runtime"]["host_runtime"]["docker_server"][
        "client_version"
    ] = "other"


def _runtime_binding_mismatch(report: dict[str, Any]) -> None:
    report["conversion_runtime"]["runtime_manifest"]["sha256"] = "8" * 64


def _worker_evidence_mismatch(report: dict[str, Any]) -> None:
    report["worker_evidence"]["preflight"]["uid"] = 1001


@pytest.mark.parametrize(
    "mutation",
    [
        _extra_top_key,
        _false_integer_alias,
        _wrong_mode,
        _wrong_role,
        _base_join_mismatch,
        _embedded_unknown_key,
        _normalized_build_mismatch,
        _host_runtime_mismatch,
        _runtime_binding_mismatch,
        _worker_evidence_mismatch,
    ],
)
def test_rejects_hostile_report_projection_mutations(
    mutation: ReportMutation,
) -> None:
    fixture = _fixture()
    report = deepcopy(fixture["semantic"])
    mutation(report)
    hostile = _resign_report(report)

    with pytest.raises(validator.ConversionReviewValidationError):
        _project(fixture, semantic_adversarial_report_bytes=hostile)


def test_rejects_unreplayed_internal_digest() -> None:
    fixture = _fixture()
    report = deepcopy(fixture["semantic"])
    report["replay"]["base"]["command_sha256"] = "0" * 64
    _set_self_digest(report, "report_sha256")

    with pytest.raises(validator.ConversionReviewValidationError, match="internal digest"):
        _project(
            fixture,
            semantic_adversarial_report_bytes=_pretty(report),
        )


@pytest.mark.parametrize("logical_name", ["semantic", "thought", "build"])
def test_rejects_noncanonical_producer_timestamp(logical_name: str) -> None:
    fixture = _fixture()
    producer = deepcopy(fixture[logical_name])
    producer["created_at_utc"] = "2026-08-29T12:00:00Z"
    if logical_name == "build":
        _set_self_digest(producer, "report_sha256")
        keyword = "image_build_report_bytes"
    else:
        _resign_report(producer)
        keyword = (
            "semantic_adversarial_report_bytes"
            if logical_name == "semantic"
            else "thought_report_bytes"
        )

    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="python_datetime_utc_isoformat",
    ):
        _project(fixture, **{keyword: _pretty(producer)})


@pytest.mark.parametrize(
    "inequality",
    ["training_manifest", "adapter", "conversion_runtime"],
)
def test_rejects_cross_role_inequality_collapse(inequality: str) -> None:
    fixture = _fixture()
    report = deepcopy(fixture["thought"])
    semantic = fixture["semantic"]
    if inequality == "training_manifest":
        digest = semantic["deployment"]["training_manifest_sha256"]
        report["deployment"]["training_manifest_sha256"] = digest
        report["training_packet"]["manifest_sha256"] = digest
    elif inequality == "adapter":
        digest = semantic["deployment"]["adapter_gguf"]["sha256"]
        report["deployment"]["adapter_gguf"]["sha256"] = digest
        report["expected_deployment_artifacts"]["adapter"]["sha256"] = digest
        report["replay"]["adapter"]["generated"]["sha256"] = digest
    else:
        report["conversion_runtime"]["role_runtime_nonce"] = (
            semantic["conversion_runtime"]["role_runtime_nonce"]
        )
    hostile = _resign_report(report)

    with pytest.raises(validator.ConversionReviewValidationError, match="distinct"):
        _project(fixture, thought_report_bytes=hostile)


@pytest.mark.parametrize("logical_name", ["build", "runtime"])
def test_rejects_companion_unknown_keys(logical_name: str) -> None:
    fixture = _fixture()
    companion = deepcopy(fixture[logical_name])
    companion["unexpected"] = False
    field = "report_sha256" if logical_name == "build" else "manifest_sha256"
    _set_self_digest(companion, field)
    keyword = (
        "image_build_report_bytes" if logical_name == "build"
        else "runtime_manifest_bytes"
    )

    with pytest.raises(validator.ConversionReviewValidationError):
        _project(fixture, **{keyword: _pretty(companion)})


@pytest.mark.parametrize("logical_name", ["build", "runtime"])
def test_rejects_companion_false_field_type_alias(logical_name: str) -> None:
    fixture = _fixture()
    companion = deepcopy(fixture[logical_name])
    companion[FALSE_FIELDS[-1]] = 0
    field = "report_sha256" if logical_name == "build" else "manifest_sha256"
    _set_self_digest(companion, field)
    keyword = (
        "image_build_report_bytes" if logical_name == "build"
        else "runtime_manifest_bytes"
    )

    with pytest.raises(validator.ConversionReviewValidationError):
        _project(fixture, **{keyword: _pretty(companion)})


@pytest.mark.parametrize("logical_name", ["build", "runtime"])
def test_rejects_companion_bad_self_digest(logical_name: str) -> None:
    fixture = _fixture()
    companion = deepcopy(fixture[logical_name])
    field = "report_sha256" if logical_name == "build" else "manifest_sha256"
    companion[field] = "0" * 64
    keyword = (
        "image_build_report_bytes" if logical_name == "build"
        else "runtime_manifest_bytes"
    )

    with pytest.raises(validator.ConversionReviewValidationError, match="self-digest"):
        _project(fixture, **{keyword: _pretty(companion)})


def test_rejects_literal_worker_source_join_mismatch() -> None:
    fixture = _fixture(
        runtime_worker_byte_length=31,
        build_worker_byte_length=32,
    )

    with pytest.raises(validator.ConversionReviewValidationError, match="worker source"):
        _project(fixture)


@pytest.mark.parametrize(
    ("keyword", "value"),
    [
        ("image_id", False),
        ("implementation_commit", False),
        ("implementation_tree", False),
        ("converter_commit", False),
        ("converter_tree", False),
    ],
)
def test_rejects_coordinated_malformed_shared_projection(
    keyword: str,
    value: Any,
) -> None:
    fixture = _fixture(**{keyword: value})

    with pytest.raises(validator.ConversionReviewValidationError):
        _project(fixture)


@pytest.mark.parametrize(
    "path",
    [
        ("conversion_runtime", "image_build_report", "byte_length"),
        ("conversion_runtime", "image_build_report", "sha256"),
        ("conversion_runtime", "image_build_report", "report_sha256"),
        ("conversion_runtime", "runtime_manifest", "byte_length"),
        ("conversion_runtime", "runtime_manifest", "sha256"),
        ("conversion_runtime", "runtime_manifest", "manifest_sha256"),
    ],
)
def test_rejects_type_alias_in_each_shared_binding_leaf(
    path: tuple[str, ...],
) -> None:
    fixture = _fixture()
    overrides: dict[str, bytes] = {}
    for logical_name, keyword in (
        ("semantic", "semantic_adversarial_report_bytes"),
        ("thought", "thought_report_bytes"),
    ):
        report = deepcopy(fixture[logical_name])
        target: dict[str, Any] = report
        for component in path[:-1]:
            target = target[component]
        target[path[-1]] = False
        overrides[keyword] = _resign_report(report)

    with pytest.raises(validator.ConversionReviewValidationError):
        _project(fixture, **overrides)


@pytest.mark.parametrize(
    "keyword",
    [
        "policy_bytes",
        "semantic_adversarial_report_bytes",
        "thought_report_bytes",
        "image_build_report_bytes",
        "runtime_manifest_bytes",
    ],
)
def test_rejects_mutable_byte_inputs(keyword: str) -> None:
    fixture = _fixture()
    value = POLICY_BYTES if keyword == "policy_bytes" else {
        "semantic_adversarial_report_bytes": fixture["semantic_bytes"],
        "thought_report_bytes": fixture["thought_bytes"],
        "image_build_report_bytes": fixture["build_bytes"],
        "runtime_manifest_bytes": fixture["runtime_bytes"],
    }[keyword]

    with pytest.raises(validator.ConversionReviewValidationError, match="immutable bytes"):
        _project(fixture, **{keyword: bytearray(value)})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "keyword",
    [
        "policy_bytes",
        "semantic_adversarial_report_bytes",
        "thought_report_bytes",
        "image_build_report_bytes",
        "runtime_manifest_bytes",
    ],
)
def test_rejects_inputs_above_fixed_byte_cap(keyword: str) -> None:
    fixture = _fixture()
    oversized = b"x" * (validator._PAIR_PROJECTION_MAX_BYTES + 1)

    with pytest.raises(validator.ConversionReviewValidationError, match="1\\.\\."):
        _project(fixture, **{keyword: oversized})


@pytest.mark.parametrize(
    "keyword",
    [
        "semantic_adversarial_report_bytes",
        "thought_report_bytes",
        "image_build_report_bytes",
        "runtime_manifest_bytes",
    ],
)
def test_rejects_noncanonical_pretty_data_inputs(keyword: str) -> None:
    fixture = _fixture()
    logical = {
        "semantic_adversarial_report_bytes": "semantic",
        "thought_report_bytes": "thought",
        "image_build_report_bytes": "build",
        "runtime_manifest_bytes": "runtime",
    }[keyword]
    compact = validator.canonical_json_bytes(fixture[logical])

    with pytest.raises(validator.ConversionReviewValidationError, match="canonical-pretty"):
        _project(fixture, **{keyword: compact})


def test_rejects_swapped_policy_roles() -> None:
    fixture = _fixture()

    with pytest.raises(validator.ConversionReviewValidationError, match="policy role"):
        _project(
            fixture,
            semantic_adversarial_report_bytes=fixture["thought_bytes"],
            thought_report_bytes=fixture["semantic_bytes"],
        )


def test_rejects_policy_digest_drift_before_projection() -> None:
    fixture = _fixture()
    policy = deepcopy(POLICY)
    policy["production_activation"]["positive_conversion_review_allowed"] = True

    with pytest.raises(validator.ConversionReviewValidationError, match="SHA-256"):
        _project(fixture, policy_bytes=_pretty(policy))


def test_projects_pair_with_frozen_findings_bindings_and_only_nonclaims() -> None:
    fixture = _fixture()
    semantic_bytes = _findings_bytes("semantic_adversarial")
    thought_bytes = _findings_bytes("thought")

    result = _project_with_findings(
        fixture,
        semantic_adversarial_findings_bytes=semantic_bytes,
        thought_findings_bytes=thought_bytes,
    )

    assert result.pair_projection == _project(fixture)
    assert tuple(item.role for item in result.findings) == tuple(POLICY["roles"])
    assert tuple(item.logical_name for item in result.findings) == tuple(
        POLICY["role_binding_constraints"]["findings_logical_name_by_role"][role]
        for role in POLICY["roles"]
    )
    for binding, findings_bytes in zip(
        result.findings,
        (semantic_bytes, thought_bytes),
        strict=True,
    ):
        findings = validator.strict_json_loads(
            findings_bytes, label=f"{binding.role} findings"
        )
        assert binding.file_byte_length == len(findings_bytes)
        assert binding.file_sha256 == _sha(findings_bytes)
        assert binding.findings_sha256 == findings["findings_sha256"]
        for omitted_claim in (
            "checks",
            "blocker_count",
            "protected_input_flags",
            "authority_flags",
        ):
            assert not hasattr(binding, omitted_claim)
    assert result.non_authoritative is True
    for false_field in (
        "findings_claims_authenticated",
        "evidence_manifest_built",
        "review_request_validated",
        "reviewer_attestation_validated",
        "pair_decision_validated",
        "review_result_built",
        "independent_review_completed",
        "conversion_provenance_reviewed",
    ):
        assert getattr(result, false_field) is False
    assert not hasattr(result, "findings_sha256")
    with pytest.raises(FrozenInstanceError):
        result.findings_claims_authenticated = True  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        result.findings[0].logical_name = "other"  # type: ignore[misc]


def test_pair_with_findings_derives_pair_internally_from_all_five_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _fixture()
    expected = _project(fixture)
    calls: list[dict[str, bytes]] = []

    def tracked_pair(**arguments: bytes) -> Any:
        calls.append(arguments)
        return expected

    monkeypatch.setattr(validator, "project_schema_v2_pair", tracked_pair)
    result = _project_with_findings(fixture)

    assert result.pair_projection is expected
    assert calls == [{
        "policy_bytes": POLICY_BYTES,
        "semantic_adversarial_report_bytes": fixture["semantic_bytes"],
        "thought_report_bytes": fixture["thought_bytes"],
        "image_build_report_bytes": fixture["build_bytes"],
        "runtime_manifest_bytes": fixture["runtime_bytes"],
    }]


def test_pair_with_findings_independently_rechecks_policy_pin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy = deepcopy(POLICY)
    policy["role_binding_constraints"]["findings_logical_name_by_role"][
        "semantic_adversarial"
    ] = "attacker_selected_findings"

    monkeypatch.setattr(
        validator,
        "project_schema_v2_pair",
        lambda **_arguments: object(),
    )
    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="policy SHA-256",
    ):
        _project_with_findings(_fixture(), policy_bytes=_pretty(policy))


@pytest.mark.parametrize(
    "drift",
    ("map-mismatch", "evidence-order", "duplicate", "coordinated-rename"),
)
def test_pair_with_findings_rejects_logical_name_evidence_contract_drift(
    monkeypatch: pytest.MonkeyPatch,
    drift: str,
) -> None:
    fixture = _fixture()
    expected_pair = _project(fixture)
    policy = deepcopy(POLICY)
    logical_names = policy["role_binding_constraints"][
        "findings_logical_name_by_role"
    ]
    evidence_names = policy["evidence"]["review_findings_logical_names"]
    if drift == "map-mismatch":
        logical_names["semantic_adversarial"] = "attacker_selected_findings"
    elif drift == "evidence-order":
        evidence_names.reverse()
    elif drift == "duplicate":
        logical_names["semantic_adversarial"] = logical_names["thought"]
        evidence_names[0] = evidence_names[1]
    else:
        logical_names["semantic_adversarial"] = "attacker_selected_findings"
        evidence_names[0] = "attacker_selected_findings"
    policy_bytes = _pretty(policy)

    monkeypatch.setattr(
        validator,
        "POLICY_FILE_SHA256",
        _sha(policy_bytes),
    )
    monkeypatch.setattr(
        validator,
        "project_schema_v2_pair",
        lambda **_arguments: expected_pair,
    )
    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="logical-name evidence contract drifted",
    ):
        _project_with_findings(fixture, policy_bytes=policy_bytes)


@pytest.mark.parametrize(
    ("keyword", "wrong_role"),
    (
        ("semantic_adversarial_findings_bytes", "thought"),
        ("thought_findings_bytes", "semantic_adversarial"),
    ),
)
def test_pair_with_findings_rejects_each_role_swap(
    keyword: str,
    wrong_role: str,
) -> None:
    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="enclosing role",
    ):
        _project_with_findings(_fixture(), **{keyword: _findings_bytes(wrong_role)})


FindingsMutation = Callable[[dict[str, Any]], None]


def _findings_unknown_key(value: dict[str, Any]) -> None:
    value["extra"] = False


def _findings_schema_version_bool(value: dict[str, Any]) -> None:
    value["schema_version"] = True


def _findings_wrong_kind(value: dict[str, Any]) -> None:
    value["kind"] = "other"


def _findings_check_integer_alias(value: dict[str, Any]) -> None:
    first = POLICY["schemas"]["review_check_fields"][0]
    value["checks"][first] = 1


def _findings_blocker_bool_alias(value: dict[str, Any]) -> None:
    value["blocker_count"] = False


def _findings_protected_flag_integer_alias(value: dict[str, Any]) -> None:
    first = POLICY["schemas"]["false_protected_input_flags"][0]
    value["protected_input_flags"][first] = 0


def _findings_authority_smuggling(value: dict[str, Any]) -> None:
    first = POLICY["schemas"]["false_authority_flags"][0]
    value["authority_flags"][first] = True


@pytest.mark.parametrize(
    "mutation",
    (
        _findings_unknown_key,
        _findings_schema_version_bool,
        _findings_wrong_kind,
        _findings_check_integer_alias,
        _findings_blocker_bool_alias,
        _findings_protected_flag_integer_alias,
        _findings_authority_smuggling,
    ),
)
def test_pair_with_findings_rejects_schema_and_type_confusion(
    mutation: FindingsMutation,
) -> None:
    fixture = _fixture()
    findings = _findings("semantic_adversarial")
    mutation(findings)
    _set_self_digest(findings, "findings_sha256")

    with pytest.raises(validator.ConversionReviewValidationError):
        _project_with_findings(
            fixture,
            semantic_adversarial_findings_bytes=_pretty(findings),
        )


def test_pair_with_findings_rejects_bad_findings_self_digest() -> None:
    fixture = _fixture()
    findings = _findings("semantic_adversarial")
    findings["findings_sha256"] = "0" * 64

    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="findings_sha256 does not replay",
    ):
        _project_with_findings(
            fixture,
            semantic_adversarial_findings_bytes=_pretty(findings),
        )


@pytest.mark.parametrize(
    ("keyword", "hostile"),
    (
        ("semantic_adversarial_findings_bytes", bytearray(b"{}\n")),
        ("thought_findings_bytes", b""),
        pytest.param(
            "semantic_adversarial_findings_bytes",
            b"x" * (validator._PAIR_PROJECTION_MAX_BYTES + 1),
            id="oversized-findings",
        ),
    ),
)
def test_pair_with_findings_rejects_mutable_empty_or_oversized_bytes(
    keyword: str,
    hostile: Any,
) -> None:
    with pytest.raises(validator.ConversionReviewValidationError):
        _project_with_findings(_fixture(), **{keyword: hostile})


def test_pair_with_findings_rejects_noncanonical_pretty_findings() -> None:
    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="canonical-pretty",
    ):
        _project_with_findings(
            _fixture(),
            thought_findings_bytes=validator.canonical_json_bytes(
                _findings("thought")
            ),
        )


def test_pair_with_findings_explicitly_rejects_equal_self_digests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    semantic = _findings("semantic_adversarial")
    thought = _findings("thought")
    semantic["findings_sha256"] = "0" * 64
    thought["findings_sha256"] = "0" * 64
    monkeypatch.setattr(validator, "validate_schema", lambda *_args, **_kwargs: None)

    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="self-digests must be distinct",
    ):
        _project_with_findings(
            _fixture(),
            semantic_adversarial_findings_bytes=_pretty(semantic),
            thought_findings_bytes=_pretty(thought),
        )


def _held_pair_paths(
    tmp_path: Path,
    fixture: dict[str, Any],
) -> dict[str, Path]:
    payloads = {
        "policy_path": POLICY_BYTES,
        "semantic_adversarial_report_path": fixture["semantic_bytes"],
        "thought_report_path": fixture["thought_bytes"],
        "image_build_report_path": fixture["build_bytes"],
        "runtime_manifest_path": fixture["runtime_bytes"],
    }
    paths: dict[str, Path] = {}
    for keyword, payload in payloads.items():
        path = tmp_path / f"{keyword}.json"
        path.write_bytes(payload)
        paths[keyword] = path
    return paths


def _project_held(paths: dict[str, Path]) -> Any:
    return validator.project_held_schema_v2_pair(
        policy_path=paths["policy_path"],
        semantic_adversarial_report_path=(
            paths["semantic_adversarial_report_path"]
        ),
        thought_report_path=paths["thought_report_path"],
        image_build_report_path=paths["image_build_report_path"],
        runtime_manifest_path=paths["runtime_manifest_path"],
    )


def test_held_pair_projects_once_between_ordered_exact_rechecks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _fixture()
    paths = _held_pair_paths(tmp_path, fixture)
    expected = _project(fixture)
    labels = (
        "conversion-review policy",
        "semantic_adversarial schema-v2 replay report",
        "thought schema-v2 replay report",
        "conversion image-build report",
        "conversion runtime manifest",
    )
    events: list[str] = []
    real_assert = validator.HeldCanonicalJson.assert_unchanged
    real_project = validator.project_schema_v2_pair

    def tracked_assert(held: Any) -> None:
        events.append(f"assert:{held.label}")
        real_assert(held)

    def tracked_project(**arguments: bytes) -> Any:
        events.append("project")
        return real_project(**arguments)

    monkeypatch.setattr(
        validator.HeldCanonicalJson,
        "assert_unchanged",
        tracked_assert,
    )
    monkeypatch.setattr(validator, "project_schema_v2_pair", tracked_project)

    observed = _project_held(paths)

    assert observed == expected
    assert events == (
        [f"assert:{label}" for label in labels]
        + ["project"]
        + [f"assert:{label}" for label in labels]
    )


_HELD_PATH_KEYS = (
    "policy_path",
    "semantic_adversarial_report_path",
    "thought_report_path",
    "image_build_report_path",
    "runtime_manifest_path",
)


@pytest.mark.parametrize(
    "first_key,second_key",
    tuple(combinations(_HELD_PATH_KEYS, 2)),
)
def test_held_pair_rejects_duplicate_device_inode_before_projection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    first_key: str,
    second_key: str,
) -> None:
    paths = _held_pair_paths(tmp_path, _fixture())
    paths[second_key] = paths[first_key]

    def unexpected_project(**_arguments: bytes) -> Any:
        raise AssertionError("pure projector must not receive aliased inputs")

    monkeypatch.setattr(validator, "project_schema_v2_pair", unexpected_project)
    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="distinct device/inode identities",
    ):
        _project_held(paths)


def test_held_pair_allows_equal_bytes_on_distinct_inodes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _held_pair_paths(tmp_path, _fixture())
    shared_bytes = paths["semantic_adversarial_report_path"].read_bytes()
    paths["thought_report_path"].write_bytes(shared_bytes)
    sentinel = object()
    calls = 0

    def accepting_project(**arguments: bytes) -> object:
        nonlocal calls
        calls += 1
        assert arguments["semantic_adversarial_report_bytes"] == shared_bytes
        assert arguments["thought_report_bytes"] == shared_bytes
        return sentinel

    monkeypatch.setattr(validator, "project_schema_v2_pair", accepting_project)

    assert _project_held(paths) is sentinel
    assert calls == 1


@pytest.mark.parametrize(
    "path_key",
    _HELD_PATH_KEYS,
)
def test_held_pair_requires_each_path_to_be_absolute(
    tmp_path: Path,
    path_key: str,
) -> None:
    paths = _held_pair_paths(tmp_path, _fixture())
    paths[path_key] = Path(paths[path_key].name)

    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="direct, normalized, and absolute",
    ):
        _project_held(paths)


@pytest.mark.parametrize(
    "path_key",
    _HELD_PATH_KEYS,
)
def test_held_pair_rejects_each_post_projection_file_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    path_key: str,
) -> None:
    paths = _held_pair_paths(tmp_path, _fixture())
    target = paths[path_key]
    real_project = validator.project_schema_v2_pair

    def mutating_project(**arguments: bytes) -> Any:
        result = real_project(**arguments)
        target.write_bytes(b"{}\n")
        return result

    monkeypatch.setattr(validator, "project_schema_v2_pair", mutating_project)
    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="changed while held",
    ):
        _project_held(paths)


@pytest.mark.parametrize("path_key", _HELD_PATH_KEYS)
def test_held_pair_rehashes_same_length_post_projection_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    path_key: str,
) -> None:
    paths = _held_pair_paths(tmp_path, _fixture())
    target = paths[path_key]
    real_project = validator.project_schema_v2_pair
    real_identity = validator._identity

    def identity_without_timestamps(value: os.stat_result) -> tuple[int, ...]:
        return real_identity(value)[:5]

    def mutating_project(**arguments: bytes) -> Any:
        result = real_project(**arguments)
        mutated = bytearray(target.read_bytes())
        mutated[0] ^= 1
        target.write_bytes(mutated)
        return result

    monkeypatch.setattr(validator, "_identity", identity_without_timestamps)
    monkeypatch.setattr(validator, "project_schema_v2_pair", mutating_project)

    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="changed while held",
    ):
        _project_held(paths)


def test_held_pair_preserves_projector_error_and_closes_all_descriptors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _held_pair_paths(tmp_path, _fixture())
    opened: list[Any] = []
    real_open = validator.HeldCanonicalJson.open.__func__

    def tracked_open(cls: type[Any], *args: Any, **kwargs: Any) -> Any:
        held = real_open(cls, *args, **kwargs)
        opened.append(held)
        return held

    def rejected_project(**_arguments: bytes) -> Any:
        paths["runtime_manifest_path"].write_bytes(b"{}\n")
        raise validator.ConversionReviewValidationError(
            "primary projector rejection"
        )

    monkeypatch.setattr(
        validator.HeldCanonicalJson,
        "open",
        classmethod(tracked_open),
    )
    monkeypatch.setattr(validator, "project_schema_v2_pair", rejected_project)

    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="^primary projector rejection$",
    ):
        _project_held(paths)

    assert len(opened) == 5
    assert all(held.descriptor == -1 for held in opened)


def test_held_pair_success_close_fault_cancels_projection_return(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _held_pair_paths(tmp_path, _fixture())
    opened: list[Any] = []
    real_open = validator.HeldCanonicalJson.open.__func__
    real_project = validator.project_schema_v2_pair
    real_close = validator.os.close
    fault_descriptor: int | None = None
    calls = 0

    def tracked_open(cls: type[Any], *args: Any, **kwargs: Any) -> Any:
        held = real_open(cls, *args, **kwargs)
        opened.append(held)
        return held

    def successful_project(**arguments: bytes) -> Any:
        nonlocal calls, fault_descriptor
        calls += 1
        result = real_project(**arguments)
        fault_descriptor = opened[2].descriptor
        return result

    def injected_close(candidate: int) -> None:
        if candidate == fault_descriptor:
            raise OSError(5, "injected close fault")
        real_close(candidate)

    monkeypatch.setattr(
        validator.HeldCanonicalJson,
        "open",
        classmethod(tracked_open),
    )
    monkeypatch.setattr(validator, "project_schema_v2_pair", successful_project)
    monkeypatch.setattr(validator.os, "close", injected_close)

    try:
        with pytest.raises(
            validator.ConversionReviewValidationError,
            match="descriptor could not be closed",
        ):
            _project_held(paths)
    finally:
        if fault_descriptor is not None:
            real_close(fault_descriptor)

    assert calls == 1
    assert len(opened) == 5
    assert all(held.descriptor == -1 for held in opened)


_HELD_PAIR_FINDINGS_PATH_KEYS = _HELD_PATH_KEYS + (
    "semantic_adversarial_findings_path",
    "thought_findings_path",
)


def _held_pair_findings_paths(
    tmp_path: Path,
    fixture: dict[str, Any],
) -> dict[str, Path]:
    paths = _held_pair_paths(tmp_path, fixture)
    for role, keyword in (
        ("semantic_adversarial", "semantic_adversarial_findings_path"),
        ("thought", "thought_findings_path"),
    ):
        path = tmp_path / f"{keyword}.json"
        path.write_bytes(_findings_bytes(role))
        paths[keyword] = path
    return paths


def _project_held_with_findings(paths: dict[str, Path]) -> Any:
    return validator.project_held_schema_v2_pair_with_findings(
        policy_path=paths["policy_path"],
        semantic_adversarial_report_path=(
            paths["semantic_adversarial_report_path"]
        ),
        thought_report_path=paths["thought_report_path"],
        image_build_report_path=paths["image_build_report_path"],
        runtime_manifest_path=paths["runtime_manifest_path"],
        semantic_adversarial_findings_path=(
            paths["semantic_adversarial_findings_path"]
        ),
        thought_findings_path=paths["thought_findings_path"],
    )


def test_held_pair_with_findings_matches_pure_projection(tmp_path: Path) -> None:
    fixture = _fixture()
    paths = _held_pair_findings_paths(tmp_path, fixture)

    assert _project_held_with_findings(paths) == _project_with_findings(fixture)


@pytest.mark.parametrize(
    "first_key,second_key",
    tuple(combinations(_HELD_PAIR_FINDINGS_PATH_KEYS, 2)),
)
def test_held_pair_with_findings_rejects_all_device_inode_aliases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    first_key: str,
    second_key: str,
) -> None:
    paths = _held_pair_findings_paths(tmp_path, _fixture())
    paths[second_key] = paths[first_key]

    def unexpected_project(**_arguments: bytes) -> Any:
        raise AssertionError("projector must not receive aliased inputs")

    monkeypatch.setattr(
        validator,
        "project_schema_v2_pair_with_findings",
        unexpected_project,
    )
    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="distinct device/inode identities",
    ):
        _project_held_with_findings(paths)


def test_held_pair_with_findings_equal_bytes_on_distinct_inodes_reach_schema(
    tmp_path: Path,
) -> None:
    paths = _held_pair_findings_paths(tmp_path, _fixture())
    paths["thought_findings_path"].write_bytes(
        paths["semantic_adversarial_findings_path"].read_bytes()
    )

    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="enclosing role",
    ):
        _project_held_with_findings(paths)


def test_held_pair_with_findings_keeps_all_seven_descriptors_live_through_stages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _fixture()
    paths = _held_pair_findings_paths(tmp_path, fixture)
    opened: list[Any] = []
    events: list[str] = []
    real_open = validator.HeldCanonicalJson.open.__func__
    real_pair = validator.project_schema_v2_pair
    real_validate = validator.validate_schema

    def tracked_open(cls: type[Any], *args: Any, **kwargs: Any) -> Any:
        held = real_open(cls, *args, **kwargs)
        opened.append(held)
        return held

    def assert_all_live(stage: str) -> None:
        assert len(opened) == 7
        assert all(held.descriptor >= 0 for held in opened)
        for held in opened:
            os.fstat(held.descriptor)
        events.append(stage)

    def tracked_pair(**arguments: bytes) -> Any:
        assert_all_live("pair")
        return real_pair(**arguments)

    def tracked_validate(
        value: Any,
        schema_name: str,
        policy: Any,
        *,
        enclosing_role: str | None = None,
    ) -> None:
        if schema_name == "protected_free_findings":
            assert_all_live(f"findings:{enclosing_role}")
        real_validate(
            value,
            schema_name,
            policy,
            enclosing_role=enclosing_role,
        )

    monkeypatch.setattr(
        validator.HeldCanonicalJson,
        "open",
        classmethod(tracked_open),
    )
    monkeypatch.setattr(validator, "project_schema_v2_pair", tracked_pair)
    monkeypatch.setattr(validator, "validate_schema", tracked_validate)

    _project_held_with_findings(paths)

    assert events == [
        "pair",
        "findings:semantic_adversarial",
        "findings:thought",
    ]
    assert all(held.descriptor == -1 for held in opened)


@pytest.mark.parametrize("path_key", _HELD_PAIR_FINDINGS_PATH_KEYS)
def test_held_pair_with_findings_rehashes_each_same_length_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    path_key: str,
) -> None:
    paths = _held_pair_findings_paths(tmp_path, _fixture())
    target = paths[path_key]
    real_project = validator.project_schema_v2_pair_with_findings
    real_identity = validator._identity

    def identity_without_timestamps(value: os.stat_result) -> tuple[int, ...]:
        return real_identity(value)[:5]

    def mutating_project(**arguments: bytes) -> Any:
        result = real_project(**arguments)
        mutated = bytearray(target.read_bytes())
        mutated[0] ^= 1
        target.write_bytes(mutated)
        return result

    monkeypatch.setattr(validator, "_identity", identity_without_timestamps)
    monkeypatch.setattr(
        validator,
        "project_schema_v2_pair_with_findings",
        mutating_project,
    )

    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="changed while held",
    ):
        _project_held_with_findings(paths)


def test_held_pair_with_findings_partial_open_failure_closes_prior_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _held_pair_findings_paths(tmp_path, _fixture())
    opened: list[Any] = []
    real_open = validator.HeldCanonicalJson.open.__func__
    calls = 0

    def failing_open(cls: type[Any], *args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 6:
            raise validator.ConversionReviewValidationError(
                "injected partial-open failure"
            )
        held = real_open(cls, *args, **kwargs)
        opened.append(held)
        return held

    monkeypatch.setattr(
        validator.HeldCanonicalJson,
        "open",
        classmethod(failing_open),
    )

    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="^injected partial-open failure$",
    ):
        _project_held_with_findings(paths)

    assert calls == 6
    assert len(opened) == 5
    assert all(held.descriptor == -1 for held in opened)


def test_held_pair_with_findings_preserves_primary_error_and_closes_all(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _held_pair_findings_paths(tmp_path, _fixture())
    opened: list[Any] = []
    real_open = validator.HeldCanonicalJson.open.__func__

    def tracked_open(cls: type[Any], *args: Any, **kwargs: Any) -> Any:
        held = real_open(cls, *args, **kwargs)
        opened.append(held)
        return held

    def rejected_project(**_arguments: bytes) -> Any:
        paths["thought_findings_path"].write_bytes(b"{}\n")
        raise validator.ConversionReviewValidationError(
            "primary pair-findings rejection"
        )

    monkeypatch.setattr(
        validator.HeldCanonicalJson,
        "open",
        classmethod(tracked_open),
    )
    monkeypatch.setattr(
        validator,
        "project_schema_v2_pair_with_findings",
        rejected_project,
    )

    with pytest.raises(
        validator.ConversionReviewValidationError,
        match="^primary pair-findings rejection$",
    ):
        _project_held_with_findings(paths)

    assert len(opened) == 7
    assert all(held.descriptor == -1 for held in opened)


def test_held_pair_with_findings_success_close_fault_cancels_return(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _held_pair_findings_paths(tmp_path, _fixture())
    opened: list[Any] = []
    real_open = validator.HeldCanonicalJson.open.__func__
    real_project = validator.project_schema_v2_pair_with_findings
    real_close = validator.os.close
    fault_descriptor: int | None = None

    def tracked_open(cls: type[Any], *args: Any, **kwargs: Any) -> Any:
        held = real_open(cls, *args, **kwargs)
        opened.append(held)
        return held

    def successful_project(**arguments: bytes) -> Any:
        nonlocal fault_descriptor
        result = real_project(**arguments)
        fault_descriptor = opened[5].descriptor
        return result

    def injected_close(candidate: int) -> None:
        if candidate == fault_descriptor:
            raise OSError(5, "injected close fault")
        real_close(candidate)

    monkeypatch.setattr(
        validator.HeldCanonicalJson,
        "open",
        classmethod(tracked_open),
    )
    monkeypatch.setattr(
        validator,
        "project_schema_v2_pair_with_findings",
        successful_project,
    )
    monkeypatch.setattr(validator.os, "close", injected_close)

    try:
        with pytest.raises(
            validator.ConversionReviewValidationError,
            match="descriptor could not be closed",
        ):
            _project_held_with_findings(paths)
    finally:
        if fault_descriptor is not None:
            real_close(fault_descriptor)

    assert len(opened) == 7
    assert all(held.descriptor == -1 for held in opened)
