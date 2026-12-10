"""Focused hostile tests for the offline conversion-review source closure."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import selectors
import subprocess
import sys
import time
from typing import Any, cast

import pytest


SCRIPTS = Path(__file__).resolve().parents[1]
REPO = SCRIPTS.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import build_english_judge_conversion_review_source_closure as builder  # noqa: E402
import validate_english_judge_conversion_review as policy_engine  # noqa: E402


POLICY_BYTES = (
    REPO / "docs/reference/english_judge_conversion_review_policy.v1.json"
).read_bytes()
POLICY = policy_engine.parse_canonical_json(
    POLICY_BYTES,
    label="test conversion-review policy",
    pretty=True,
)
BASE_BOOTSTRAP = (REPO / builder.BOOTSTRAP_PATH).read_bytes()
BASE_VALIDATOR = (REPO / builder.ENTRYPOINT_PATH).read_bytes()


def _git_blob_oid(data: bytes) -> str:
    framed = f"blob {len(data)}\0".encode("ascii") + data
    return hashlib.sha1(framed, usedforsecurity=False).hexdigest()


def _expected(data: bytes) -> builder.ExpectedSource:
    return builder.ExpectedSource(
        blob_sha1=_git_blob_oid(data),
        byte_length=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
    )


def _run_git(repo: Path, *arguments: str) -> bytes:
    environment = {
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_AUTHOR_EMAIL": "source-closure@example.invalid",
        "GIT_AUTHOR_NAME": "Source Closure Test",
        "GIT_COMMITTER_EMAIL": "source-closure@example.invalid",
        "GIT_COMMITTER_NAME": "Source Closure Test",
        "LANG": "C",
        "LC_ALL": "C",
    }
    return subprocess.run(
        (builder.GIT_BINARY, "-C", str(repo), *arguments),
        env=environment,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
        timeout=10,
    ).stdout


def _make_repo(
    root: Path,
    *,
    bootstrap: bytes = BASE_BOOTSTRAP,
    validator: bytes = BASE_VALIDATOR,
    extra_files: dict[str, bytes] | None = None,
    validator_symlink: bool = False,
) -> tuple[str, str, dict[str, builder.ExpectedSource]]:
    root.mkdir()
    _run_git(root, "init", "-q")
    scripts = root / "scripts"
    scripts.mkdir()
    (root / builder.BOOTSTRAP_PATH).write_bytes(bootstrap)
    validator_path = root / builder.ENTRYPOINT_PATH
    if validator_symlink:
        validator_path.symlink_to(Path(builder.BOOTSTRAP_PATH).name)
    else:
        validator_path.write_bytes(validator)
    for relative, data in (extra_files or {}).items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    _run_git(root, "add", "--all")
    _run_git(root, "commit", "-q", "-m", "source closure fixture")
    commit = _run_git(root, "rev-parse", "HEAD").decode("ascii").strip()
    tree = _run_git(root, "show", "-s", "--format=%T", commit).decode(
        "ascii").strip()
    return commit, tree, {
        builder.BOOTSTRAP_PATH: _expected(bootstrap),
        builder.ENTRYPOINT_PATH: _expected(
            (Path(builder.BOOTSTRAP_PATH).name.encode("utf-8"))
            if validator_symlink else validator
        ),
    }


def _retarget(
    monkeypatch: pytest.MonkeyPatch,
    commit: str,
    tree: str,
    expected: dict[str, builder.ExpectedSource],
) -> None:
    monkeypatch.setattr(builder, "TARGET_IMPLEMENTATION_COMMIT", commit)
    monkeypatch.setattr(builder, "TARGET_IMPLEMENTATION_TREE", tree)
    monkeypatch.setattr(builder, "EXPECTED_SOURCES", expected)


def test_exact_a471cd78_manifest_is_canonical_and_policy_valid() -> None:
    manifest = builder.build_source_closure(REPO, policy=POLICY)
    assert manifest["implementation_commit"] == builder.TARGET_IMPLEMENTATION_COMMIT
    assert manifest["implementation_tree"] == builder.TARGET_IMPLEMENTATION_TREE
    assert manifest["entrypoint"] == builder.ENTRYPOINT_PATH
    assert manifest["files"]["file_count"] == 2
    assert manifest["files"]["byte_length"] == 144_115
    assert set(manifest["files"]["files"]) == {
        builder.BOOTSTRAP_PATH,
        builder.ENTRYPOINT_PATH,
    }
    assert manifest["files"]["inventory_sha256"] == (
        "fab6d8bce2966a6a5d9b06f620b225d9de7cbd565f488ff3378339be1487ed02"
    )
    assert manifest["manifest_sha256"] == (
        "d2ef3ec0bddfc329b4bf025da43f84558049dc388020f145bc638d33941aa522"
    )
    rendered = policy_engine.canonical_json_bytes(manifest, pretty=True)
    assert len(rendered) == 960
    assert hashlib.sha256(rendered).hexdigest() == (
        "48defab9d9730e56d383031e84191f03c26d3dbf5b5d8d2b96a5884a17cbc208"
    )
    policy_engine.validate_schema(manifest, "source_closure_manifest", POLICY)


def test_exact_source_exposes_only_fixed_review_attestation_denial() -> None:
    reader = builder.OfflineGitObjects(REPO)
    entries = reader.tree_entries(builder.TARGET_IMPLEMENTATION_TREE)
    exact_sources: dict[str, bytes] = {}
    for path, expected in builder.EXPECTED_SOURCES.items():
        entry = entries[path]
        assert entry.oid == expected.blob_sha1
        source = reader.object_bytes(entry.oid, "blob", expected.byte_length)
        assert _expected(source) == expected
        exact_sources[path] = source

    validator_tree = ast.parse(exact_sources[builder.ENTRYPOINT_PATH])
    validator_functions = {
        node.name: node
        for node in validator_tree.body
        if isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef))
    }
    denial = validator_functions["validate_review_attestation"]
    assert isinstance(denial, ast.FunctionDef)
    assert len(denial.body) == 1
    statement = denial.body[0]
    assert isinstance(statement, ast.Expr)
    call = statement.value
    assert isinstance(call, ast.Call)
    assert isinstance(call.func, ast.Name)
    assert call.func.id == "reject_unsupported_operation"
    assert len(call.args) == 1
    assert isinstance(call.args[0], ast.Constant)
    assert call.args[0].value == "review-attestation"
    assert call.keywords == []

    forbidden_functions = {
        f"{verb}_{noun}_attestation"
        for verb in (
            "authenticate", "build", "parse", "publish", "read", "sign",
            "verify", "write",
        )
        for noun in ("review", "reviewer")
    } | {
        "select_reviewer_root",
        "validate_review_attestation_signature",
    }
    assert forbidden_functions.isdisjoint(validator_functions)

    bootstrap_tree = ast.parse(exact_sources[builder.BOOTSTRAP_PATH])
    attestation_calls = [
        node
        for node in ast.walk(bootstrap_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "deny_review_attestation"
    ]
    assert len(attestation_calls) == 1
    assert attestation_calls[0].args == []
    assert attestation_calls[0].keywords == []

    forbidden_imports = {
        "cryptography",
        "http",
        "requests",
        "socket",
        "subprocess",
        "urllib",
    }
    for tree in (validator_tree, bootstrap_tree):
        imported_roots = {
            alias.name.split(".", 1)[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        } | {
            (node.module or "").split(".", 1)[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
        }
        assert forbidden_imports.isdisjoint(imported_roots)


def test_exact_source_hardens_attestation_and_pair_decision_denials() -> None:
    reader = builder.OfflineGitObjects(REPO)
    entries = reader.tree_entries(builder.TARGET_IMPLEMENTATION_TREE)
    expected = builder.EXPECTED_SOURCES[builder.BOOTSTRAP_PATH]
    entry = entries[builder.BOOTSTRAP_PATH]
    assert entry.oid == expected.blob_sha1
    source = reader.object_bytes(entry.oid, "blob", expected.byte_length)
    assert _expected(source) == expected

    bootstrap_tree = ast.parse(source)
    bootstrap_function = next(
        node
        for node in bootstrap_tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "bootstrap_validator"
    )
    expected_tries = {
        "deny_review_attestation": ast.parse(
            '''try:
    deny_review_attestation()
except Exception as exc:
    if type(exc) is not unsupported:
        raise
    if str(exc) != (
        "review-attestation rejected: V1 has no eligible reviewer "
        "root and governed reviewer-attestation validation is not "
        "implemented"
    ):
        raise BootstrapValidationError(
            "pinned validator reviewer-attestation denial text "
            "drifted"
        ) from exc
else:
    raise BootstrapValidationError(
        "pinned validator returned from reviewer-attestation denial"
    )
'''
        ).body[0],
        "deny_pair_decision": ast.parse(
            '''try:
    deny_pair_decision()
except Exception as exc:
    if type(exc) is not unsupported:
        raise
    if str(exc) != (
        "pair-decision rejected: V1 forbids positive review and "
        "governed pair-decision validation is not implemented"
    ):
        raise BootstrapValidationError(
            "pinned validator pair-decision denial text drifted"
        ) from exc
else:
    raise BootstrapValidationError(
        "pinned validator returned from pair-decision denial"
    )
'''
        ).body[0],
    }
    for function_name, expected_try in expected_tries.items():
        calls = [
            node
            for node in ast.walk(bootstrap_function)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == function_name
        ]
        assert len(calls) == 1
        assert calls[0].args == []
        assert calls[0].keywords == []
        enclosing_tries = [
            node
            for node in ast.walk(bootstrap_function)
            if isinstance(node, ast.Try) and calls[0] in ast.walk(node)
        ]
        assert len(enclosing_tries) == 1
        assert ast.dump(
            enclosing_tries[0], include_attributes=False
        ) == ast.dump(expected_try, include_attributes=False)


def test_exact_source_exposes_only_fixed_review_request_denial() -> None:
    reader = builder.OfflineGitObjects(REPO)
    entries = reader.tree_entries(builder.TARGET_IMPLEMENTATION_TREE)
    exact_sources: dict[str, bytes] = {}
    for path, expected in builder.EXPECTED_SOURCES.items():
        entry = entries[path]
        assert entry.oid == expected.blob_sha1
        source = reader.object_bytes(entry.oid, "blob", expected.byte_length)
        assert _expected(source) == expected
        exact_sources[path] = source

    validator_tree = ast.parse(exact_sources[builder.ENTRYPOINT_PATH])
    validator_functions = {
        node.name: node
        for node in validator_tree.body
        if isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef))
    }
    denial = validator_functions["validate_review_request"]
    assert isinstance(denial, ast.FunctionDef)
    assert len(denial.body) == 1
    statement = denial.body[0]
    assert isinstance(statement, ast.Expr)
    call = statement.value
    assert isinstance(call, ast.Call)
    assert isinstance(call.func, ast.Name)
    assert call.func.id == "reject_unsupported_operation"
    assert len(call.args) == 1
    assert isinstance(call.args[0], ast.Constant)
    assert call.args[0].value == "request"
    assert call.keywords == []

    forbidden_functions = {
        f"{verb}_{noun}"
        for verb in (
            "authenticate", "build", "parse", "publish", "read", "sign",
            "verify", "write",
        )
        for noun in ("request", "review_request", "request_publication")
    } | {
        "resolve_governance_root",
        "select_governance_root",
        "select_request_root",
        "validate_request_nonce_history",
        "validate_request_publication",
        "validate_request_signature",
        "validate_request_time_window",
        "validate_review_request_signature",
    }
    assert forbidden_functions.isdisjoint(validator_functions)

    bootstrap_tree = ast.parse(exact_sources[builder.BOOTSTRAP_PATH])
    request_calls = [
        node
        for node in ast.walk(bootstrap_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "deny_request"
    ]
    assert len(request_calls) == 1
    assert request_calls[0].args == []
    assert request_calls[0].keywords == []


def test_exact_source_exposes_only_fixed_governance_acceptance_denial() -> None:
    reader = builder.OfflineGitObjects(REPO)
    entries = reader.tree_entries(builder.TARGET_IMPLEMENTATION_TREE)
    exact_sources: dict[str, bytes] = {}
    for path, expected in builder.EXPECTED_SOURCES.items():
        entry = entries[path]
        assert entry.oid == expected.blob_sha1
        source = reader.object_bytes(entry.oid, "blob", expected.byte_length)
        assert _expected(source) == expected
        exact_sources[path] = source

    validator_tree = ast.parse(exact_sources[builder.ENTRYPOINT_PATH])
    validator_functions = {
        node.name: node
        for node in validator_tree.body
        if isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef))
    }
    denial = validator_functions["validate_governance_acceptance"]
    assert isinstance(denial, ast.FunctionDef)
    assert denial.decorator_list == []
    assert denial.args.posonlyargs == []
    assert denial.args.args == []
    assert denial.args.kwonlyargs == []
    assert denial.args.defaults == []
    assert denial.args.kw_defaults == []
    assert denial.args.vararg is not None
    assert denial.args.vararg.arg == "_"
    assert isinstance(denial.args.vararg.annotation, ast.Name)
    assert denial.args.vararg.annotation.id == "object"
    assert denial.args.kwarg is not None
    assert denial.args.kwarg.arg == "__"
    assert isinstance(denial.args.kwarg.annotation, ast.Name)
    assert denial.args.kwarg.annotation.id == "object"
    assert isinstance(denial.returns, ast.Name)
    assert denial.returns.id == "NoReturn"
    assert len(denial.body) == 1
    statement = denial.body[0]
    assert isinstance(statement, ast.Expr)
    call = statement.value
    assert isinstance(call, ast.Call)
    assert isinstance(call.func, ast.Name)
    assert call.func.id == "reject_unsupported_operation"
    assert len(call.args) == 1
    assert isinstance(call.args[0], ast.Constant)
    assert call.args[0].value == "governance-acceptance"
    assert call.keywords == []

    unsupported_assignment = next(
        node
        for node in validator_tree.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "_UNSUPPORTED_OPERATIONS"
    )
    unsupported = ast.literal_eval(unsupported_assignment.value)
    assert unsupported["governance-acceptance"] == (
        "V1 has no eligible governance root, the acceptance catalog must "
        "remain empty, and governed acceptance validation is not implemented"
    )

    forbidden_functions = {
        f"{verb}_{noun}"
        for verb in (
            "append", "apply", "authenticate", "build", "construct",
            "create", "derive", "emit", "load", "parse", "publish", "read",
            "sign", "verify", "write",
        )
        for noun in (
            "acceptance", "acceptance_catalog", "acceptance_entry",
            "acceptance_envelope", "acceptance_payload",
            "governance_acceptance", "governance_acceptance_envelope",
            "governance_acceptance_payload",
        )
    } | {
        "admit_positive_review",
        "resolve_acceptance_root",
        "select_acceptance_root",
        "validate_acceptance",
        "validate_acceptance_catalog",
        "validate_acceptance_chain",
        "validate_acceptance_entry",
        "validate_acceptance_history",
        "validate_acceptance_publication",
        "validate_acceptance_request_result_join",
        "validate_acceptance_signature",
        "validate_acceptance_time_window",
        "validate_governance_acceptance_history",
        "validate_governance_acceptance_signature",
    }
    assert forbidden_functions.isdisjoint(validator_functions)

    bootstrap_tree = ast.parse(exact_sources[builder.BOOTSTRAP_PATH])
    acceptance_calls = [
        node
        for node in ast.walk(bootstrap_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "deny_governance_acceptance"
    ]
    assert len(acceptance_calls) == 1
    assert acceptance_calls[0].args == []
    assert acceptance_calls[0].keywords == []
    posture_calls = [
        node
        for node in ast.walk(bootstrap_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_validate_denial_posture"
    ]
    request_calls = [
        node
        for node in ast.walk(bootstrap_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "deny_request"
    ]
    assert len(posture_calls) == 1
    assert len(request_calls) == 1
    assert (
        posture_calls[0].lineno
        < acceptance_calls[0].lineno
        < request_calls[0].lineno
    )

    validator_pin_assignment = next(
        node
        for node in bootstrap_tree.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "VALIDATOR_FILE_SHA256"
    )
    assert ast.literal_eval(validator_pin_assignment.value) == (
        "d11e3f915ae84fe85cd28ba9fc8722d2a10ccabb8d4843f10ba9162bb0bfc98a"
    )


def test_exact_source_exposes_only_fixed_fresh_remote_denial() -> None:
    reader = builder.OfflineGitObjects(REPO)
    entries = reader.tree_entries(builder.TARGET_IMPLEMENTATION_TREE)
    exact_sources: dict[str, bytes] = {}
    for path, expected in builder.EXPECTED_SOURCES.items():
        entry = entries[path]
        assert entry.oid == expected.blob_sha1
        source = reader.object_bytes(entry.oid, "blob", expected.byte_length)
        assert _expected(source) == expected
        exact_sources[path] = source

    validator_tree = ast.parse(exact_sources[builder.ENTRYPOINT_PATH])
    validator_functions = {
        node.name: node
        for node in validator_tree.body
        if isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef))
    }
    denial = validator_functions["validate_fresh_remote_authority"]
    assert isinstance(denial, ast.FunctionDef)
    assert denial.decorator_list == []
    assert denial.args.posonlyargs == []
    assert denial.args.args == []
    assert denial.args.kwonlyargs == []
    assert denial.args.defaults == []
    assert denial.args.kw_defaults == []
    assert denial.args.vararg is not None
    assert denial.args.vararg.arg == "_"
    assert isinstance(denial.args.vararg.annotation, ast.Name)
    assert denial.args.vararg.annotation.id == "object"
    assert denial.args.kwarg is not None
    assert denial.args.kwarg.arg == "__"
    assert isinstance(denial.args.kwarg.annotation, ast.Name)
    assert denial.args.kwarg.annotation.id == "object"
    assert isinstance(denial.returns, ast.Name)
    assert denial.returns.id == "NoReturn"
    assert len(denial.body) == 1
    statement = denial.body[0]
    assert isinstance(statement, ast.Expr)
    call = statement.value
    assert isinstance(call, ast.Call)
    assert isinstance(call.func, ast.Name)
    assert call.func.id == "reject_unsupported_operation"
    assert len(call.args) == 1
    assert isinstance(call.args[0], ast.Constant)
    assert call.args[0].value == "fresh-remote"
    assert call.keywords == []

    unsupported_assignment = next(
        node
        for node in validator_tree.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "_UNSUPPORTED_OPERATIONS"
    )
    unsupported = ast.literal_eval(unsupported_assignment.value)
    assert unsupported["fresh-remote"] == (
        "fresh remote authority and its ptrace-supervised Git/HTTPS closure "
        "are not implemented"
    )

    forbidden_functions = {
        "authenticate_remote_transport",
        "build_fresh_remote_authority",
        "build_remote_artifact",
        "build_remote_snapshot",
        "clone_remote",
        "construct_remote_snapshot",
        "create_private_bare_repository",
        "emit_remote_snapshot",
        "fetch_remote_ref",
        "load_ca_bundle",
        "load_remote_credential",
        "load_remote_snapshot",
        "parse_remote_snapshot",
        "publish_remote_snapshot",
        "read_remote_history",
        "read_remote_snapshot",
        "resolve_remote_ref",
        "run_git",
        "run_https",
        "select_remote_credential",
        "trace_remote_transport",
        "validate_fresh_remote_history",
        "validate_remote_history",
        "validate_remote_snapshot",
        "verify_remote_snapshot",
        "write_remote_snapshot",
    }

    bootstrap_tree = ast.parse(exact_sources[builder.BOOTSTRAP_PATH])
    bootstrap_functions = {
        node.name: node
        for node in bootstrap_tree.body
        if isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef))
    }
    assert forbidden_functions.isdisjoint(validator_functions)
    assert forbidden_functions.isdisjoint(bootstrap_functions)
    fresh_calls = [
        node
        for node in ast.walk(bootstrap_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "deny_fresh_remote"
    ]
    posture_calls = [
        node
        for node in ast.walk(bootstrap_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_validate_denial_posture"
    ]
    acceptance_calls = [
        node
        for node in ast.walk(bootstrap_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "deny_governance_acceptance"
    ]
    request_calls = [
        node
        for node in ast.walk(bootstrap_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "deny_request"
    ]
    assert len(fresh_calls) == 1
    assert fresh_calls[0].args == []
    assert fresh_calls[0].keywords == []
    assert len(posture_calls) == 1
    assert len(acceptance_calls) == 1
    assert len(request_calls) == 1
    assert (
        posture_calls[0].lineno
        < fresh_calls[0].lineno
        < acceptance_calls[0].lineno
        < request_calls[0].lineno
    )

    validator_pin_assignment = next(
        node
        for node in bootstrap_tree.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "VALIDATOR_FILE_SHA256"
    )
    assert ast.literal_eval(validator_pin_assignment.value) == (
        "d11e3f915ae84fe85cd28ba9fc8722d2a10ccabb8d4843f10ba9162bb0bfc98a"
    )

    forbidden_imports = {
        "cryptography",
        "http",
        "requests",
        "socket",
        "ssl",
        "subprocess",
        "urllib",
    }
    for tree in (validator_tree, bootstrap_tree):
        imported_roots = {
            alias.name.split(".", 1)[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        } | {
            (node.module or "").split(".", 1)[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
        }
        assert forbidden_imports.isdisjoint(imported_roots)


def test_exact_source_exposes_only_fixed_ptrace_runtime_denial() -> None:
    reader = builder.OfflineGitObjects(REPO)
    entries = reader.tree_entries(builder.TARGET_IMPLEMENTATION_TREE)
    exact_sources: dict[str, bytes] = {}
    for path, expected in builder.EXPECTED_SOURCES.items():
        entry = entries[path]
        assert entry.oid == expected.blob_sha1
        source = reader.object_bytes(entry.oid, "blob", expected.byte_length)
        assert _expected(source) == expected
        exact_sources[path] = source

    validator_tree = ast.parse(exact_sources[builder.ENTRYPOINT_PATH])
    validator_functions = {
        node.name: node
        for node in validator_tree.body
        if isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef))
    }
    denial = validator_functions["validate_ptrace_runtime"]
    assert isinstance(denial, ast.FunctionDef)
    assert denial.decorator_list == []
    assert denial.args.posonlyargs == []
    assert denial.args.args == []
    assert denial.args.kwonlyargs == []
    assert denial.args.defaults == []
    assert denial.args.kw_defaults == []
    assert denial.args.vararg is not None
    assert denial.args.vararg.arg == "_"
    assert isinstance(denial.args.vararg.annotation, ast.Name)
    assert denial.args.vararg.annotation.id == "object"
    assert denial.args.kwarg is not None
    assert denial.args.kwarg.arg == "__"
    assert isinstance(denial.args.kwarg.annotation, ast.Name)
    assert denial.args.kwarg.annotation.id == "object"
    assert isinstance(denial.returns, ast.Name)
    assert denial.returns.id == "NoReturn"
    assert len(denial.body) == 1
    statement = denial.body[0]
    assert isinstance(statement, ast.Expr)
    call = statement.value
    assert isinstance(call, ast.Call)
    assert isinstance(call.func, ast.Name)
    assert call.func.id == "reject_unsupported_operation"
    assert len(call.args) == 1
    assert isinstance(call.args[0], ast.Constant)
    assert call.args[0].value == "ptrace-runtime"
    assert call.keywords == []

    unsupported_assignment = next(
        node
        for node in validator_tree.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "_UNSUPPORTED_OPERATIONS"
    )
    unsupported = ast.literal_eval(unsupported_assignment.value)
    assert unsupported["ptrace-runtime"] == (
        "the governed ptrace runtime validator is not implemented"
    )
    ptrace_support_values = [
        value
        for node in ast.walk(validator_tree)
        if isinstance(node, ast.Dict)
        for key, value in zip(node.keys, node.values)
        if isinstance(key, ast.Constant)
        and key.value == "ptrace_runtime_validation_supported"
    ]
    assert len(ptrace_support_values) == 2
    assert all(
        isinstance(value, ast.Constant) and value.value is False
        for value in ptrace_support_values
    )
    operation_selector_calls = [
        node
        for node in ast.walk(validator_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "add_argument"
        and any(
            isinstance(argument, ast.Constant)
            and argument.value == "--operation"
            for argument in node.args
        )
    ]
    assert len(operation_selector_calls) == 1
    choices = next(
        keyword.value
        for keyword in operation_selector_calls[0].keywords
        if keyword.arg == "choices"
    )
    assert isinstance(choices, ast.Tuple)
    assert len(choices.elts) == 2
    assert isinstance(choices.elts[0], ast.Constant)
    assert choices.elts[0].value == "local-posture"
    assert isinstance(choices.elts[1], ast.Starred)
    assert isinstance(choices.elts[1].value, ast.Name)
    assert choices.elts[1].value.id == "_UNSUPPORTED_OPERATIONS"

    forbidden_functions = {
        "attach_ptrace",
        "authenticate_runtime_manifest",
        "build_ptrace_runtime_authority",
        "build_runtime_closure",
        "build_runtime_manifest",
        "capture_process_state",
        "close_file_descriptor",
        "clone_remote",
        "emit_runtime_manifest",
        "emit_output",
        "fetch_remote_ref",
        "inspect_elf",
        "inspect_file_descriptor",
        "inspect_process",
        "inspect_procfs",
        "invoke_syscall",
        "load_elf",
        "load_runtime_manifest",
        "open_fd",
        "open_output",
        "open_process_descriptor",
        "open_procfs",
        "parse_elf",
        "parse_runtime_manifest",
        "publish_output",
        "publish_runtime_manifest",
        "read_child_process",
        "read_fd",
        "read_file_descriptor",
        "read_output",
        "read_process_memory",
        "read_process_registers",
        "read_proc_maps",
        "read_remote_history",
        "resolve_child_process",
        "run_child_process",
        "run_git",
        "run_ptrace",
        "select_runtime_manifest",
        "spawn_child_process",
        "supervise_runtime",
        "trace_child_process",
        "trace_network",
        "trace_process",
        "trace_syscalls",
        "validate_elf",
        "validate_fd",
        "validate_file_descriptor",
        "validate_process",
        "validate_procfs",
        "validate_ptrace_runtime_manifest",
        "validate_remote_history",
        "validate_runtime_closure",
        "validate_runtime_manifest",
        "validate_syscall",
        "validate_syscall_abi",
        "verify_runtime_manifest",
        "wait_for_child_process",
        "write_fd",
        "write_file_descriptor",
        "write_output",
        "write_runtime_manifest",
    }

    bootstrap_tree = ast.parse(exact_sources[builder.BOOTSTRAP_PATH])
    bootstrap_ptrace_support_values = [
        value
        for node in ast.walk(bootstrap_tree)
        if isinstance(node, ast.Dict)
        for key, value in zip(node.keys, node.values)
        if isinstance(key, ast.Constant)
        and key.value == "ptrace_runtime_validation_supported"
    ]
    assert len(bootstrap_ptrace_support_values) == 1
    assert isinstance(bootstrap_ptrace_support_values[0], ast.Constant)
    assert bootstrap_ptrace_support_values[0].value is False
    validator_function_names = {
        node.name
        for node in ast.walk(validator_tree)
        if isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef))
    }
    bootstrap_function_names = {
        node.name
        for node in ast.walk(bootstrap_tree)
        if isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef))
    }
    assert forbidden_functions.isdisjoint(validator_function_names)
    assert forbidden_functions.isdisjoint(bootstrap_function_names)

    def calls_named(name: str) -> list[ast.Call]:
        return [
            node
            for node in ast.walk(bootstrap_tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == name
        ]

    posture_calls = calls_named("_validate_denial_posture")
    ptrace_calls = calls_named("deny_ptrace_runtime")
    fresh_calls = calls_named("deny_fresh_remote")
    acceptance_calls = calls_named("deny_governance_acceptance")
    request_calls = calls_named("deny_request")
    assert len(posture_calls) == 1
    assert len(ptrace_calls) == 1
    assert ptrace_calls[0].args == []
    assert ptrace_calls[0].keywords == []
    assert len(fresh_calls) == 1
    assert len(acceptance_calls) == 1
    assert len(request_calls) == 1
    assert (
        posture_calls[0].lineno
        < ptrace_calls[0].lineno
        < fresh_calls[0].lineno
        < acceptance_calls[0].lineno
        < request_calls[0].lineno
    )

    validator_pin_assignment = next(
        node
        for node in bootstrap_tree.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "VALIDATOR_FILE_SHA256"
    )
    assert ast.literal_eval(validator_pin_assignment.value) == (
        "d11e3f915ae84fe85cd28ba9fc8722d2a10ccabb8d4843f10ba9162bb0bfc98a"
    )

    forbidden_imports = {
        "ctypes",
        "dulwich",
        "elftools",
        "fcntl",
        "git",
        "http",
        "mmap",
        "multiprocessing",
        "psutil",
        "ptrace",
        "pygit2",
        "requests",
        "resource",
        "selectors",
        "signal",
        "socket",
        "ssl",
        "subprocess",
        "urllib",
    }
    # This prohibition is scoped to the two Git-bound policy sources.  The
    # outer source-closure builder deliberately retains its bounded
    # subprocess/signal/selectors mechanism for exact offline Git reads.
    for tree in (validator_tree, bootstrap_tree):
        imported_roots = {
            alias.name.split(".", 1)[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        } | {
            (node.module or "").split(".", 1)[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
        }
        assert forbidden_imports.isdisjoint(imported_roots)


def test_exact_source_exposes_only_fixed_positive_review_denial() -> None:
    reader = builder.OfflineGitObjects(REPO)
    entries = reader.tree_entries(builder.TARGET_IMPLEMENTATION_TREE)
    exact_sources: dict[str, bytes] = {}
    for path, expected in builder.EXPECTED_SOURCES.items():
        entry = entries[path]
        assert entry.oid == expected.blob_sha1
        source = reader.object_bytes(entry.oid, "blob", expected.byte_length)
        assert _expected(source) == expected
        exact_sources[path] = source

    validator_tree = ast.parse(exact_sources[builder.ENTRYPOINT_PATH])
    validator_functions = {
        node.name: node
        for node in validator_tree.body
        if isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef))
    }
    denial = validator_functions["validate_positive_review"]
    assert isinstance(denial, ast.FunctionDef)
    assert denial.decorator_list == []
    assert denial.args.posonlyargs == []
    assert denial.args.args == []
    assert denial.args.kwonlyargs == []
    assert denial.args.defaults == []
    assert denial.args.kw_defaults == []
    assert denial.args.vararg is not None
    assert denial.args.vararg.arg == "_"
    assert isinstance(denial.args.vararg.annotation, ast.Name)
    assert denial.args.vararg.annotation.id == "object"
    assert denial.args.kwarg is not None
    assert denial.args.kwarg.arg == "__"
    assert isinstance(denial.args.kwarg.annotation, ast.Name)
    assert denial.args.kwarg.annotation.id == "object"
    assert isinstance(denial.returns, ast.Name)
    assert denial.returns.id == "NoReturn"
    assert len(denial.body) == 1
    statement = denial.body[0]
    assert isinstance(statement, ast.Expr)
    call = statement.value
    assert isinstance(call, ast.Call)
    assert isinstance(call.func, ast.Name)
    assert call.func.id == "reject_unsupported_operation"
    assert len(call.args) == 1
    assert isinstance(call.args[0], ast.Constant)
    assert call.args[0].value == "positive-review"
    assert call.keywords == []

    unsupported_assignment = next(
        node
        for node in validator_tree.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "_UNSUPPORTED_OPERATIONS"
    )
    unsupported = ast.literal_eval(unsupported_assignment.value)
    assert unsupported["positive-review"] == (
        "V1 production activation and positive conversion review are forbidden"
    )

    def dict_values(function: ast.AST, field: str) -> list[ast.AST]:
        return [
            value
            for node in ast.walk(function)
            if isinstance(node, ast.Dict)
            for key, value in zip(node.keys, node.values)
            if isinstance(key, ast.Constant) and key.value == field
        ]

    for function_name in (
        "validate_local_fail_closed_state",
        "_emit_false_posture",
    ):
        positive_support = dict_values(
            validator_functions[function_name],
            "positive_conversion_review_supported",
        )
        assert len(positive_support) == 1
        assert isinstance(positive_support[0], ast.Constant)
        assert positive_support[0].value is False
    activation_allowed = dict_values(
        validator_functions["validate_local_fail_closed_state"],
        "production_activation_allowed",
    )
    assert len(activation_allowed) == 1
    assert isinstance(activation_allowed[0], ast.Constant)
    assert activation_allowed[0].value is False

    operation_selector_calls = [
        node
        for node in ast.walk(validator_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "add_argument"
        and any(
            isinstance(argument, ast.Constant)
            and argument.value == "--operation"
            for argument in node.args
        )
    ]
    assert len(operation_selector_calls) == 1
    choices = next(
        keyword.value
        for keyword in operation_selector_calls[0].keywords
        if keyword.arg == "choices"
    )
    assert isinstance(choices, ast.Tuple)
    assert len(choices.elts) == 2
    assert isinstance(choices.elts[0], ast.Constant)
    assert choices.elts[0].value == "local-posture"
    assert isinstance(choices.elts[1], ast.Starred)
    assert isinstance(choices.elts[1].value, ast.Name)
    assert choices.elts[1].value.id == "_UNSUPPORTED_OPERATIONS"

    bootstrap_tree = ast.parse(exact_sources[builder.BOOTSTRAP_PATH])
    bootstrap_functions = {
        node.name: node
        for node in bootstrap_tree.body
        if isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef))
    }
    bootstrap_positive_support = dict_values(
        bootstrap_functions["_validate_denial_posture"],
        "positive_conversion_review_supported",
    )
    assert len(bootstrap_positive_support) == 1
    assert isinstance(bootstrap_positive_support[0], ast.Constant)
    assert bootstrap_positive_support[0].value is False
    bootstrap_activation_allowed = dict_values(
        bootstrap_functions["_validate_denial_posture"],
        "production_activation_allowed",
    )
    assert len(bootstrap_activation_allowed) == 1
    assert isinstance(bootstrap_activation_allowed[0], ast.Constant)
    assert bootstrap_activation_allowed[0].value is False

    def calls_named(name: str) -> list[ast.Call]:
        return [
            node
            for node in ast.walk(bootstrap_tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == name
        ]

    ordered_call_names = (
        "_validate_denial_posture",
        "deny_positive_review",
        "deny_ptrace_runtime",
        "deny_fresh_remote",
        "deny_governance_acceptance",
        "deny_review_attestation",
        "deny_pair_decision",
        "deny_pair_result",
        "deny_request",
    )
    ordered_calls = [calls_named(name) for name in ordered_call_names]
    assert all(len(calls) == 1 for calls in ordered_calls)
    positive_call = ordered_calls[1][0]
    assert positive_call.args == []
    assert positive_call.keywords == []
    assert [calls[0].lineno for calls in ordered_calls] == sorted(
        calls[0].lineno for calls in ordered_calls
    )

    validator_pin_assignment = next(
        node
        for node in bootstrap_tree.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "VALIDATOR_FILE_SHA256"
    )
    assert ast.literal_eval(validator_pin_assignment.value) == (
        "d11e3f915ae84fe85cd28ba9fc8722d2a10ccabb8d4843f10ba9162bb0bfc98a"
    )

    forbidden_functions = {
        "activate_production",
        "admit_positive_review",
        "allow_positive_review",
        "approve_positive_review",
        "authorize_positive_review",
        "build_positive_review",
        "consume_protected_input",
        "consume_scored_input",
        "construct_positive_review",
        "create_positive_review",
        "grant_positive_review",
        "mint_positive_review",
        "promote_positive_review",
        "publish_activation",
        "publish_artifact",
        "publish_certificate",
        "publish_positive_review",
        "sign_positive_review",
        "validate_positive_review_authority",
        "verify_positive_review",
        "write_positive_review",
    }
    validator_function_names = set(validator_functions)
    bootstrap_function_names = {
        node.name
        for node in ast.walk(bootstrap_tree)
        if isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef))
    }
    assert forbidden_functions.isdisjoint(validator_function_names)
    assert forbidden_functions.isdisjoint(bootstrap_function_names)

    forbidden_imports = {
        "cryptography",
        "ctypes",
        "dulwich",
        "git",
        "http",
        "psutil",
        "ptrace",
        "pygit2",
        "requests",
        "selectors",
        "signal",
        "socket",
        "ssl",
        "subprocess",
        "urllib",
    }
    # This prohibition is scoped to the two Git-bound policy sources. The
    # outer source-closure builder deliberately retains bounded Git/process
    # mechanics for exact offline object reads.
    for tree in (validator_tree, bootstrap_tree):
        imported_roots = {
            alias.name.split(".", 1)[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        } | {
            (node.module or "").split(".", 1)[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
        }
        assert forbidden_imports.isdisjoint(imported_roots)


def test_exact_source_exposes_only_fixed_pair_result_denial() -> None:
    reader = builder.OfflineGitObjects(REPO)
    entries = reader.tree_entries(builder.TARGET_IMPLEMENTATION_TREE)
    exact_sources: dict[str, bytes] = {}
    for path, expected in builder.EXPECTED_SOURCES.items():
        entry = entries[path]
        assert entry.oid == expected.blob_sha1
        source = reader.object_bytes(entry.oid, "blob", expected.byte_length)
        assert _expected(source) == expected
        exact_sources[path] = source

    validator_tree = ast.parse(exact_sources[builder.ENTRYPOINT_PATH])
    validator_functions = {
        node.name: node
        for node in validator_tree.body
        if isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef))
    }
    denial = validator_functions["validate_pair_result"]
    assert isinstance(denial, ast.FunctionDef)
    assert denial.decorator_list == []
    assert denial.args.posonlyargs == []
    assert denial.args.args == []
    assert denial.args.kwonlyargs == []
    assert denial.args.defaults == []
    assert denial.args.kw_defaults == []
    assert denial.args.vararg is not None
    assert denial.args.vararg.arg == "_"
    assert isinstance(denial.args.vararg.annotation, ast.Name)
    assert denial.args.vararg.annotation.id == "object"
    assert denial.args.kwarg is not None
    assert denial.args.kwarg.arg == "__"
    assert isinstance(denial.args.kwarg.annotation, ast.Name)
    assert denial.args.kwarg.annotation.id == "object"
    assert isinstance(denial.returns, ast.Name)
    assert denial.returns.id == "NoReturn"
    assert len(denial.body) == 1
    statement = denial.body[0]
    assert isinstance(statement, ast.Expr)
    call = statement.value
    assert isinstance(call, ast.Call)
    assert isinstance(call.func, ast.Name)
    assert call.func.id == "reject_unsupported_operation"
    assert len(call.args) == 1
    assert isinstance(call.args[0], ast.Constant)
    assert call.args[0].value == "result"
    assert call.keywords == []

    unsupported_assignment = next(
        node
        for node in validator_tree.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "_UNSUPPORTED_OPERATIONS"
    )
    unsupported = ast.literal_eval(unsupported_assignment.value)
    assert unsupported["result"] == (
        "sealed pair-result validation and its authority joins are not "
        "implemented"
    )

    def dict_values(function: ast.AST, field: str) -> list[ast.AST]:
        return [
            value
            for node in ast.walk(function)
            if isinstance(node, ast.Dict)
            for key, value in zip(node.keys, node.values)
            if isinstance(key, ast.Constant) and key.value == field
        ]

    for function_name in (
        "validate_local_fail_closed_state",
        "_emit_false_posture",
    ):
        support_values = dict_values(
            validator_functions[function_name],
            "pair_result_validation_supported",
        )
        assert len(support_values) == 1
        assert isinstance(support_values[0], ast.Constant)
        assert support_values[0].value is False

    bootstrap_tree = ast.parse(exact_sources[builder.BOOTSTRAP_PATH])
    bootstrap_functions = {
        node.name: node
        for node in bootstrap_tree.body
        if isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef))
    }
    bootstrap_posture = bootstrap_functions["_validate_denial_posture"]
    bootstrap_support = dict_values(
        bootstrap_posture,
        "pair_result_validation_supported",
    )
    assert len(bootstrap_support) == 1
    assert isinstance(bootstrap_support[0], ast.Constant)
    assert bootstrap_support[0].value is False

    bootstrap_function = bootstrap_functions["bootstrap_validator"]
    pair_result_assignments = [
        node
        for node in ast.walk(bootstrap_function)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "deny_pair_result"
            for target in node.targets
        )
    ]
    assert len(pair_result_assignments) == 1
    expected_assignment = ast.parse(
        'deny_pair_result = getattr(module, "validate_pair_result", None)'
    ).body[0]
    assert ast.dump(pair_result_assignments[0], include_attributes=False) == (
        ast.dump(expected_assignment, include_attributes=False)
    )
    callable_checks = [
        node
        for node in ast.walk(bootstrap_function)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "callable"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id == "deny_pair_result"
        and node.keywords == []
    ]
    assert len(callable_checks) == 1

    def calls_named(name: str) -> list[ast.Call]:
        return [
            node
            for node in ast.walk(bootstrap_function)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == name
        ]

    ordered_call_names = (
        "_validate_denial_posture",
        "deny_positive_review",
        "deny_ptrace_runtime",
        "deny_fresh_remote",
        "deny_governance_acceptance",
        "deny_review_attestation",
        "deny_pair_decision",
        "deny_pair_result",
        "deny_request",
    )
    ordered_calls = [calls_named(name) for name in ordered_call_names]
    assert all(len(calls) == 1 for calls in ordered_calls)
    pair_result_call = ordered_calls[-2][0]
    assert pair_result_call.args == []
    assert pair_result_call.keywords == []
    assert [calls[0].lineno for calls in ordered_calls] == sorted(
        calls[0].lineno for calls in ordered_calls
    )

    pair_result_tries = [
        node
        for node in ast.walk(bootstrap_function)
        if isinstance(node, ast.Try)
        and pair_result_call in ast.walk(node)
    ]
    assert len(pair_result_tries) == 1
    expected_try = ast.parse(
        """try:
    deny_pair_result()
except Exception as exc:
    if type(exc) is not unsupported:
        raise
    if str(exc) != (
        "result rejected: sealed pair-result validation and its "
        "authority joins are not implemented"
    ):
        raise BootstrapValidationError(
            "pinned validator pair-result denial text drifted"
        ) from exc
else:
    raise BootstrapValidationError(
        "pinned validator returned from pair-result denial"
    )
"""
    ).body[0]
    assert ast.dump(pair_result_tries[0], include_attributes=False) == (
        ast.dump(expected_try, include_attributes=False)
    )

    validator_pin_assignment = next(
        node
        for node in bootstrap_tree.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "VALIDATOR_FILE_SHA256"
    )
    assert ast.literal_eval(validator_pin_assignment.value) == (
        "d11e3f915ae84fe85cd28ba9fc8722d2a10ccabb8d4843f10ba9162bb0bfc98a"
    )

    forbidden_functions = {
        "accept_pair_result",
        "admit_pair_result",
        "append_pair_result",
        "approve_pair_result",
        "authenticate_pair_result",
        "build_pair_result",
        "construct_pair_result",
        "create_pair_result",
        "emit_pair_result",
        "join_pair_result_authority",
        "load_pair_result",
        "mint_pair_result",
        "open_pair_result",
        "parse_pair_result",
        "publish_pair_result",
        "read_pair_result",
        "sign_pair_result",
        "validate_pair_result_authority",
        "verify_pair_result",
        "write_pair_result",
        "write_result",
    }
    for tree in (validator_tree, bootstrap_tree):
        function_names = {
            node.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef))
        }
        assert forbidden_functions.isdisjoint(function_names)

    forbidden_imports = {
        "cryptography",
        "ctypes",
        "dulwich",
        "git",
        "http",
        "psutil",
        "ptrace",
        "pygit2",
        "requests",
        "selectors",
        "signal",
        "socket",
        "ssl",
        "subprocess",
        "urllib",
    }
    # This prohibition is scoped to the two Git-bound policy sources. The
    # outer source-closure builder deliberately retains bounded Git/process
    # mechanics for exact offline object reads.
    for tree in (validator_tree, bootstrap_tree):
        imported_roots = {
            alias.name.split(".", 1)[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        } | {
            (node.module or "").split(".", 1)[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
        }
        assert forbidden_imports.isdisjoint(imported_roots)


def test_cli_is_stdout_only_and_explicitly_non_authoritative() -> None:
    completed = subprocess.run(
        (sys.executable, str(SCRIPTS / builder.__file__.split("/")[-1])),
        cwd=REPO,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=20,
    )
    assert completed.returncode == 0
    assert b"NON-AUTHORITATIVE" in completed.stderr
    assert (
        b"no positive-review or production-activation success, pair-result"
        in completed.stderr
    )
    parsed = policy_engine.parse_canonical_json(
        completed.stdout, label="source closure CLI", pretty=True)
    assert parsed["manifest_sha256"] == (
        "d2ef3ec0bddfc329b4bf025da43f84558049dc388020f145bc638d33941aa522"
    )


def test_git_runner_clears_environment_and_disables_replace_and_lazy_fetch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: dict[str, Any] = {}
    original = subprocess.Popen

    def capture(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
        observed["env"] = dict(kwargs["env"])
        observed["argv"] = tuple(args[0])
        return cast(Any, original(*args, **kwargs))

    monkeypatch.setattr(builder.subprocess, "Popen", capture)
    output = builder._run_bounded_git((builder.GIT_BINARY, "--version"), 128)
    assert output.startswith(b"git version ")
    assert observed["env"] == {
        "GIT_CONFIG_COUNT": "0",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_NO_LAZY_FETCH": "1",
        "GIT_NO_REPLACE_OBJECTS": "1",
        "GIT_OPTIONAL_LOCKS": "0",
        "GIT_TERMINAL_PROMPT": "0",
        "LANG": "C",
        "LC_ALL": "C",
    }
    assert observed["argv"] == (builder.GIT_BINARY, "--version")


def test_git_runner_enforces_output_bound() -> None:
    with pytest.raises(builder.SourceClosureError, match="output exceeded"):
        builder._run_bounded_git((builder.GIT_BINARY, "--version"), 1)


def test_git_runner_timeout_kills_without_unbounded_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(builder, "_COMMAND_TIMEOUT_SECONDS", 0.02)
    started = time.monotonic()
    with pytest.raises(builder.SourceClosureError, match="wall-time"):
        builder._run_bounded_git(
            (sys.executable, "-c", "import time; time.sleep(10)"), 1)
    assert time.monotonic() - started < 2.0


def test_git_runner_setup_exception_kills_and_reaps_child(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: dict[str, int] = {}
    original_popen = subprocess.Popen
    original_selector = selectors.DefaultSelector

    def capture(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
        process = cast(Any, original_popen(*args, **kwargs))
        observed["pid"] = process.pid
        return process

    class BrokenSelector(original_selector):  # type: ignore[misc, valid-type]
        def register(self, *args: Any, **kwargs: Any) -> Any:
            raise OSError("synthetic selector failure")

    monkeypatch.setattr(builder.subprocess, "Popen", capture)
    monkeypatch.setattr(builder.selectors, "DefaultSelector", BrokenSelector)
    started = time.monotonic()
    with pytest.raises(OSError, match="synthetic selector failure"):
        builder._run_bounded_git(
            (sys.executable, "-c", "import time; time.sleep(10)"), 1)
    assert time.monotonic() - started < 2.0
    with pytest.raises(ProcessLookupError):
        os.kill(observed["pid"], 0)


def test_git_runner_kills_group_after_leader_exits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed = {
        "group_signaled": False,
        "pgid": 0,
        "poll_count": 0,
    }
    original_popen = subprocess.Popen
    original_killpg = os.killpg

    def capture(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
        process = cast(Any, original_popen(*args, **kwargs))
        observed["pgid"] = process.pid
        original_poll = process.poll

        def guarded_poll() -> int | None:
            assert observed["group_signaled"], (
                "Git leader was polled before its process group was signaled"
            )
            observed["poll_count"] += 1
            return original_poll()

        process.poll = guarded_poll
        return process

    def observe_killpg(pgid: int, sent_signal: int) -> None:
        observed["group_signaled"] = True
        original_killpg(pgid, sent_signal)

    child_code = "import time; time.sleep(10)"
    leader_code = (
        "import subprocess, sys; "
        "subprocess.Popen([sys.executable, '-c', "
        f"{child_code!r}])"
    )
    monkeypatch.setattr(builder.subprocess, "Popen", capture)
    monkeypatch.setattr(builder.os, "killpg", observe_killpg)
    monkeypatch.setattr(builder, "_COMMAND_TIMEOUT_SECONDS", 0.05)
    with pytest.raises(builder.SourceClosureError, match="wall-time"):
        builder._run_bounded_git(
            (sys.executable, "-c", leader_code),
            128,
        )

    deadline = time.monotonic() + 1.0
    while True:
        try:
            os.killpg(observed["pgid"], 0)
        except ProcessLookupError:
            break
        if time.monotonic() >= deadline:
            pytest.fail("terminated Git process group remained live")
        time.sleep(0.01)
    assert observed["group_signaled"] is True
    assert observed["poll_count"] >= 1


def test_object_reader_rejects_non_object_or_network_subcommand(
    tmp_path: Path,
) -> None:
    reader = builder.OfflineGitObjects(
        tmp_path,
        runner=lambda _argv, _limit: pytest.fail("runner must not execute"),
    )
    with pytest.raises(builder.SourceClosureError, match="cat-file and ls-tree"):
        reader._git(("fetch", "https://example.invalid/repo"), 10)


@pytest.mark.parametrize(
    "listing, pattern",
    [
        (b"", "empty"),
        (b"100644 blob " + b"0" * 40 + b"\tbad", "truncated"),
        (b"100644 blob nope\tbad\0", "malformed"),
        (
            b"100644 blob " + b"0" * 40 + b"\ta.py\0"
            + b"100644 blob " + b"1" * 40 + b"\ta.py\0",
            "repeats",
        ),
        (b"100644 blob " + b"0" * 40 + b"\t../a.py\0", "canonical"),
    ],
)
def test_tree_listing_rejects_malformed_alias_or_duplicate(
    listing: bytes,
    pattern: str,
) -> None:
    with pytest.raises(builder.SourceClosureError, match=pattern):
        builder.parse_tree_listing(listing)


def test_commit_tree_drift_rejects_before_tree_use(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commit, _tree, expected = _make_repo(tmp_path / "repo")
    _retarget(monkeypatch, commit, "0" * 40, expected)
    with pytest.raises(builder.SourceClosureError, match="does not bind"):
        builder.build_source_closure(tmp_path / "repo", policy=POLICY)


def test_source_blob_drift_rejects(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    changed = BASE_VALIDATOR + b"\n# drift\n"
    commit, tree, _changed_expected = _make_repo(
        tmp_path / "repo", validator=changed)
    _retarget(monkeypatch, commit, tree, dict(builder.EXPECTED_SOURCES))
    with pytest.raises(builder.SourceClosureError, match="mode/type/blob"):
        builder.build_source_closure(tmp_path / "repo", policy=POLICY)


def test_policy_source_symlink_rejects_even_when_blob_is_pinned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commit, tree, expected = _make_repo(
        tmp_path / "repo", validator_symlink=True)
    _retarget(monkeypatch, commit, tree, expected)
    with pytest.raises(builder.SourceClosureError, match="mode/type/blob"):
        builder.build_source_closure(tmp_path / "repo", policy=POLICY)


def test_recursive_repo_local_import_is_discovered_then_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    validator = BASE_VALIDATOR + b"\nimport scripts.unapproved_source\n"
    commit, tree, expected = _make_repo(
        tmp_path / "repo",
        validator=validator,
        extra_files={"scripts/unapproved_source.py": b"VALUE = 1\n"},
    )
    _retarget(monkeypatch, commit, tree, expected)
    with pytest.raises(
        builder.SourceClosureError,
        match="normalized AST|gained repository-local",
    ):
        builder.build_source_closure(tmp_path / "repo", policy=POLICY)


@pytest.mark.parametrize(
    "original, replacement, pattern",
    [
        (
            b"loader.exec_module(module)",
            b"loader.exec_module(spec)",
            "shape/order",
        ),
        (
            b"scripts/validate_english_judge_conversion_review.py",
            b"scripts/other_conversion_review_validator.py",
            "exact policy entrypoint",
        ),
    ],
)
def test_bootstrap_dynamic_loader_exception_is_structurally_bound(
    original: bytes,
    replacement: bytes,
    pattern: str,
) -> None:
    assert BASE_BOOTSTRAP.count(original) == 1
    mutated = BASE_BOOTSTRAP.replace(original, replacement)
    with pytest.raises(builder.SourceClosureError, match=pattern):
        builder.analyze_source_safety(builder.BOOTSTRAP_PATH, mutated)


@pytest.mark.parametrize(
    "original, replacement",
    [
        (
            b"        loader = _HeldSourceLoader(\n"
            b"            _VALIDATOR_MODULE_NAME,\n"
            b"            source_path,\n"
            b"            source,\n"
            b"        )\n",
            b"        loader = _HeldSourceLoader(\n"
            b"            _VALIDATOR_MODULE_NAME,\n"
            b"            source_path,\n"
            b"            source,\n"
            b"        )\n"
            b"        loader = replacement_loader\n",
        ),
        (
            b"            loader.exec_module(module)\n",
            b"            loader.exec_module(module)\n"
            b"            run_loader = loader.exec_module\n"
            b"            run_loader(module)\n",
        ),
    ],
)
def test_bootstrap_loader_rebinding_or_alias_execution_rejects(
    original: bytes,
    replacement: bytes,
) -> None:
    assert BASE_BOOTSTRAP.count(original) == 1
    mutated = BASE_BOOTSTRAP.replace(original, replacement)
    with pytest.raises(builder.SourceClosureError, match="normalized AST"):
        builder.analyze_source_safety(builder.BOOTSTRAP_PATH, mutated)


@pytest.mark.parametrize(
    "suffix",
    [
        b"\nimport sys\nlist.append(sys.path, 'attacker')\n",
        b"\nimport sys\nsys.__dict__['path'].append('attacker')\n",
        b"\nimport builtins\nbuiltins.__dict__['eval']('1')\n",
        b"\nimport builtins\ngetattr(builtins, 'ev' + 'al')('1')\n",
        b"\nimport sys\np = identity(sys.path)\np.append('attacker')\n",
    ],
)
def test_indirect_dynamic_lookup_or_import_state_mutation_rejects(
    suffix: bytes,
) -> None:
    mutated = BASE_VALIDATOR + suffix
    with pytest.raises(builder.SourceClosureError, match="normalized AST"):
        builder.analyze_source_safety(builder.ENTRYPOINT_PATH, mutated)


@pytest.mark.parametrize(
    "suffix, pattern",
    [
        (b"\neval('1')\n", "forbidden dynamic"),
        (b"\nexec('x = 1')\n", "forbidden dynamic"),
        (b"\n__import__('os')\n", "forbidden dynamic"),
        (
            b"\nfrom importlib import import_module as hidden_import\n"
            b"hidden_import('os')\n",
            "dynamic|sensitive import state",
        ),
        (b"\nsys.path.append('attacker')\n", "mutates import state"),
        (b"\nsys.path = ['attacker']\n", "mutates import state"),
        (b"\nsys.meta_path.append(object())\n", "mutates import state"),
        (b"\nheld_path = sys.path\nheld_path.append('attacker')\n", "aliases mutable"),
        (
            b"\nimport sys as sensitive_sys\n"
            b"sensitive_sys.path.append('attacker')\n",
            "aliases a sensitive module",
        ),
        (
            b"\nos.environ.update({'PYTHONPATH': 'attacker'})\n",
            "mutates import state",
        ),
    ],
)
def test_dynamic_code_import_and_path_mutation_reject(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    suffix: bytes,
    pattern: str,
) -> None:
    validator = BASE_VALIDATOR + suffix
    commit, tree, expected = _make_repo(
        tmp_path / "repo", validator=validator)
    _retarget(monkeypatch, commit, tree, expected)
    with pytest.raises(builder.SourceClosureError, match=pattern):
        builder.build_source_closure(tmp_path / "repo", policy=POLICY)


def test_policy_fixed_bootstrap_and_entrypoint_drift_rejects() -> None:
    changed = copy.deepcopy(POLICY)
    changed["validator_constraints"]["bootstrap_path"] = "scripts/other.py"
    with pytest.raises(builder.SourceClosureError, match="exact pinned policy"):
        builder.build_source_closure(REPO, policy=changed)
