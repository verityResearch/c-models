import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


REPO = Path(__file__).resolve().parents[2]
WORKFLOW_PATH = REPO / ".github" / "workflows" / "ci.yml"
TRUSTED_RUNNER_LABELS = [
    "self-hosted", "Linux", "X64", "c-models-ci", "trusted-push", "on",
]
TRUSTED_MAPLE_RUNNER_LABELS = [
    *TRUSTED_RUNNER_LABELS, "maple", "maple-family", "c-models-linux-complete",
]
THINK_V1_TOKENIZER = REPO / "gem_pipeline/artifacts/tokenizer.think-v1.json"
THINK_V1_TOKENIZER_SHA256 = (
    "642f5854907ac758e47db9003e4f8bf460896eecf1d0edb8a90ca469f4205cf0"
)
STRICT_C_VERIFIER_IMAGE_ID = (
    "sha256:7f3b7743ecfe5b5ccdc1c7490ddc40b3547f7a230d5a3ad5e68a7f53c6ed79db"
)


@pytest.fixture(params=["active", "candidate"], autouse=True)
def workflow_variant(request, monkeypatch):
    path = REPO / (".github/workflows/ci.yml" if request.param == "active"
                   else ".github/ci/trusted-two-host-workflow.yml")
    monkeypatch.setitem(globals(), "WORKFLOW_PATH", path)


def _workflow():
    loaded = yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    assert isinstance(loaded.get("jobs"), dict)
    return loaded


def _job(name):
    job = _workflow()["jobs"].get(name)
    assert isinstance(job, dict), f"missing workflow job {name!r}"
    return job


def _steps(job_name):
    steps = _job(job_name).get("steps")
    assert isinstance(steps, list), f"job {job_name!r} has no steps"
    return steps


def _step(job_name, name):
    matches = [
        step for step in _steps(job_name)
        if isinstance(step, dict) and step.get("name") == name
    ]
    assert len(matches) == 1, (
        f"expected one {name!r} step in {job_name!r}, got {len(matches)}"
    )
    return matches[0]


def _run(job_name, name):
    run = _step(job_name, name).get("run")
    assert isinstance(run, str), f"step {job_name}/{name} has no run script"
    return run


def _condition_events(job_name):
    condition = _job(job_name).get("if", "")
    assert isinstance(condition, str)
    if not condition.strip():
        return set(_triggers())
    return set(re.findall(r"github\.event_name\s*==\s*'([^']+)'", condition))


def _triggers():
    workflow = _workflow()
    # PyYAML 1.1 treats the plain key ``on`` as boolean true.
    triggers = workflow.get("on", workflow.get(True))
    assert isinstance(triggers, dict)
    return triggers


def _portable():
    jobs = set(_workflow()["jobs"])
    shared = {"governance", "trusted-linux", "test-macos",
              "pull-request-static", "pull-request-shards", "pull-request-tests"}
    assert jobs in (shared | {"test", "trusted-family"}, shared | {"trusted-shard"}), jobs
    return jobs == shared | {"trusted-shard"}


def _compute_jobs():
    return ("trusted-shard",) if _portable() else ("test", "trusted-family")


def _source_contract(filename, function, *fragments):
    # Bind the relocated guard to the exact repository-owned function, not a
    # comment elsewhere in the file. Behavioral refusals are exercised by the
    # profile/driver/execution/bundle/Actions suites run with these contracts.
    import ast
    source = (REPO / "scripts" / filename).read_text()
    tree = ast.parse(source)
    matches = [node for node in ast.walk(tree)
               if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
               and node.name == function]
    assert len(matches) == 1, function
    body = ast.get_source_segment(source, matches[0])
    assert body is not None
    for fragment in fragments:
        assert fragment in body, (filename, function, fragment)
    return body


def _portable_driver():
    step = _step("trusted-shard", "Run complete trusted half")
    assert set(step) == {"name", "env", "run"}
    assert step["env"] == {"GH_TOKEN": "${{ github.token }}",
                           "CI_HALF": "${{ matrix.half }}"}
    assert step["run"].strip().splitlines() == [
        '.ci-venv/bin/python scripts/trusted_ci_actions.py run-half \\',
        '  --half "$CI_HALF" \\',
        '  --output "$RUNNER_TEMP/c-models-ci-r${GITHUB_RUN_ID}-a${GITHUB_RUN_ATTEMPT}-${CI_HALF}"',
    ]
    _source_contract("trusted_ci_actions.py", "produce",
                     "_source(repo,head)", "driver.run_half(",
                     'require(result["status"] == "passed"')
    return _source_contract("trusted_ci_half.py", "run_half",
                            "_profile(runner, prepare=True)",
                            "_profile(runner, prepare=False)",
                            "execution.execute(", "execution.validate_result(",
                            '"whole-half operations incomplete"')


def _portable_plan():
    import trusted_ci_shards as planning
    plan = planning.build_plan(REPO / ".github/ci/trusted-two-host-shards.json", REPO)
    assert tuple(plan["halves"]) == ("half-a", "half-b")
    assert planning.GROUPS == ("scripts-core", "scripts-family",
                              "gem_pipeline", "strict_c_pipeline", "english_meaning_pipeline")
    groups = {row["group"] for half in plan["halves"].values() for row in half["pytest"]}
    assert groups == set(planning.GROUPS)
    gates = [gate for half in plan["halves"].values() for gate in half["extra_gates"]]
    assert sorted(gates) == ["gem-smoke", "pyright", "strict-parity"]
    return plan


def _portable_profile():
    body = _portable_driver()
    assert body.index("_profile(runner, prepare=True)") < body.index("execution.execute(")
    assert body.index("_profile(runner, prepare=False)") > body.index("execution.execute(")
    assert 'result["profiles"].get("pre") == result["profiles"]["post"]' in body
    _source_contract("trusted_ci_half.py", "_profile",
                     "_hash(DPKG_STATUS)", 'runtime["version"][:2] == [3, 12]',
                     '"job-local .ci-venv required"', '"GCC 13 required"',
                     'resolved == "gcc-13"', '"Docker identity absent"',
                     'image == PINS["STRICT_C_VERIFIER_IMAGE_ID"]',
                     'tokenizer == PINS["THINK_V1_TOKENIZER_SHA256"]',
                     '"venv package census empty"', '"duplicate packages"',
                     'cstrict == PINS["CSTRICT_FORK_REF"]',
                     '"tracked private c-strict source changed"',
                     '"hidden private source index flags denied"')
    _source_contract("trusted_ci_half.py", "_environment",
                     '"host verifier fallback denied"', '"parity outage skip denied"',
                     'STRICT_C_SANDBOX="on"',
                     'STRICT_C_SANDBOX_IMAGE=PINS["STRICT_C_VERIFIER_IMAGE_ID"]')


def _portable_parity():
    _portable_driver()
    _portable_plan()
    _source_contract("trusted_ci_half.py", "_prepare_cstrict",
                     '["git", "-C", str(root), "fetch", "--depth", "1", "origin",',
                     'PINS["CSTRICT_FORK_REF"]',
                     'actual == PINS["CSTRICT_FORK_REF"]')
    _source_contract("trusted_ci_half.py", "command",
                     'code == 0 and not timed_out and not exceeded',
                     '_require(result["status"] == "passed"')
    _source_contract("trusted_ci_half.py", "_extra_gate",
                     'name == "strict-parity"',
                     'for mode in ("parity-collect", "parity")',
                     '"strict parity collection differs"',
                     '"parity library changed during test"')
    _source_contract("trusted_ci_half.py", "_environment",
                     'env.get("CSTRICT_PARITY_ALLOW_SKIP", "0") == "0"',
                     'CSTRICT_PARITY_ALLOW_SKIP="0"')


def _portable_matrix():
    assert _portable()
    job = _job("trusted-shard")
    assert set(job) == {"if", "needs", "strategy", "runs-on", "timeout-minutes", "permissions", "steps"}
    assert job["strategy"] == {"fail-fast": False, "max-parallel": 2,
                              "matrix": {"half": ["half-a", "half-b"]}}
    assert job["runs-on"] == [*TRUSTED_RUNNER_LABELS, "c-models-linux-complete"]
    assert _condition_events("trusted-shard") == {"push", "workflow_dispatch", "schedule"}
    assert "family_required" not in job["if"]
    _portable_driver()
    _portable_plan()


def _portable_aggregate():
    assert _portable()
    job = _job("trusted-linux")
    assert set(job) == {"if", "needs", "runs-on", "timeout-minutes", "permissions", "steps"}
    assert job["needs"] == ["governance", "trusted-shard"]
    step = _step("trusted-linux", "Require complete portable CI success")
    assert set(step) == {"name", "env", "run"}
    assert step["env"] == {"GH_TOKEN": "${{ github.token }}"}
    assert step["run"].strip().splitlines() == [
        'acceptance_root="$RUNNER_TEMP/c-models-ci-r${GITHUB_RUN_ID}-a${GITHUB_RUN_ATTEMPT}-accept"',
        'mkdir -m 700 -- "$acceptance_root"',
        '.ci-venv/bin/python scripts/trusted_ci_actions.py aggregate \\',
        '  --output "$acceptance_root/accepted.json"',
    ]
    _source_contract("trusted_ci_actions.py", "aggregate",
                     "_source(repo,head)", "jobs(api,before,completed=False)",
                     "for half in planning.HALF_IDS:",
                     "bundle.artifact_files(", "bundle.validate_half(",
                     "bundle.validate_pair(")
    for name, title, suffix in (
        ("trusted-shard", "Publish trusted half evidence", "/bundle.zip"),
        ("trusted-linux", "Publish portable CI acceptance", "/accepted.json"),
    ):
        upload = _step(name, title)
        assert upload["uses"] == "actions/upload-artifact@043fb46d1a93c77aae656e7c1c64a875d1fc6a0a"
        assert upload["with"]["if-no-files-found"] == "error"
        assert upload["with"]["overwrite"] is False
        assert upload["with"]["retention-days"] == 30
        assert "github.run_attempt" in upload["with"]["name"]
        assert upload["with"]["path"].endswith(suffix)
        assert "continue-on-error" not in upload
    assert _step("trusted-shard", "Publish trusted half evidence")["if"] == "always()"


def test_cstrict_parity_gate_fails_closed_unless_explicitly_overridden():
    if _portable():
        _portable_parity()
        return
    run = _run("test", "c-strict logit-parity gate (PV-1 — strict, self-hosted only)")
    branch_start = run.index('if ! git -C "$CSTRICT_ROOT" fetch')
    branch_end = run.index('git -C "$CSTRICT_ROOT" checkout', branch_start)
    body = run[branch_start:branch_end]
    assert body.rstrip().endswith("fi"), (
        "parity fetch is not guarded by a complete fail-closed branch"
    )
    assert "CSTRICT_PARITY_ALLOW_SKIP" in body
    assert "PV-1 parity gate FAILED" in body
    assert re.search(r"(^|\n)\s*exit 1\s*($|\n)", body)


def test_pull_requests_do_not_run_on_self_hosted_runners():
    workflow = _workflow()
    assert workflow.get("permissions") == {"contents": "read"}
    for job_name in ("pull-request-static", "pull-request-shards"):
        assert _condition_events(job_name) == {"pull_request"}
        assert _job(job_name).get("runs-on") == "ubuntu-latest"
        checkout = _steps(job_name)[0]
        assert checkout.get("uses") == "actions/checkout@v5"
        assert checkout.get("with", {}).get("persist-credentials") is False
    for job_name, job in workflow["jobs"].items():
        runner = job.get("runs-on") if isinstance(job, dict) else None
        if isinstance(runner, list) and "self-hosted" in runner:
            assert "pull_request" not in _condition_events(job_name)


def test_all_checkout_steps_use_node24_with_reviewed_inputs():
    expected_depths = {
        "pull-request-static": 0,
        "governance": 20000,
        "pull-request-shards": 0,
        "pull-request-tests": 0,
        "test": 20000,
        "trusted-family": 1,
        "test-macos": 1,
    }
    if _portable():
        expected_depths.pop("test")
        expected_depths.pop("trusted-family")
        expected_depths.update({"trusted-shard": 1, "trusted-linux": 1})
    checkouts = {
        job_name: [
            step for step in job.get("steps", [])
            if step.get("uses", "").startswith("actions/checkout@")
        ]
        for job_name, job in _workflow()["jobs"].items()
    }
    assert {name for name, steps in checkouts.items() if steps} == set(expected_depths)
    for job_name, fetch_depth in expected_depths.items():
        # Maintained v5 uses Node24 without v6's credential-storage migration.
        # D09 requires full PR history; retain exact inputs and no submodule/ref override.
        expected_inputs = {"persist-credentials": False, "fetch-depth": fetch_depth}
        if job_name in {"governance", "test"}:
            expected_inputs["fetch-tags"] = False
        if job_name in {"governance", "test", "trusted-family", "trusted-shard", "trusted-linux", "test-macos"}:
            expected_inputs["clean"] = False
        assert checkouts[job_name] == [{
            "uses": "actions/checkout@v5",
            "with": expected_inputs,
        }], job_name


def test_pull_requests_run_all_package_suites_and_hard_parity():
    expected = {
        "gem_pipeline (PR-safe unit tests)": ("gem_pipeline", "matrix.lane == 'gem'"),
        "strict_c_pipeline (PR Linux oracle suite)": ("strict_c_pipeline", "matrix.lane == 'strict-c'"),
        "english_meaning_pipeline (PR-safe unit tests)": ("english_meaning_pipeline", "matrix.lane == 'core'"),
        "scripts (shared SSOT contracts, no strict-C oracle)": (
            "scripts", "matrix.lane == 'core' || matrix.lane == 'family-a' || matrix.lane == 'family-b'"),
    }
    for step_name, (component, condition) in expected.items():
        step = _step("pull-request-shards", step_name)
        assert step["if"] == condition
        command = step["run"]
        assert f'--emit "$PR_LANE" --component {component}' in command
        assert 'mapfile -t files < "$RUNNER_TEMP/pr-files"' in command
        assert 'test "${#files[@]}" -gt 0' in command
        pythonpath = ".:.." if component == "scripts" else ".." if component == "tests" else "."
        assert f'cd {component}\n' in command
        assert f'PYTHONPATH={pythonpath} pytest -q --durations=20 -- "${{files[@]}}"' in command
    assert _step("pull-request-shards", "Repo-owned Pyright typecheck")["if"] == "matrix.lane == 'core'"
    assert _step("pull-request-shards", "c-strict logit-parity gate (PV-1 — strict, PR-safe)")["if"] == "matrix.lane == 'gem'"
    docker_name = "Build PR diagnostic strict-C image"
    docker_run = _run("pull-request-shards", docker_name)
    assert "docker build" in docker_run
    assert "cmodels-strict-c-verifier:ubuntu24" in docker_run
    names = [step.get("name") for step in _steps("pull-request-shards")]
    assert names.index(docker_name) < names.index("gem_pipeline (PR-safe unit tests)")
    parity = _run(
        "pull-request-shards",
        "c-strict logit-parity gate (PV-1 — strict, PR-safe)",
    )
    assert "CSTRICT_PARITY_STRICT=1 PYTHONPATH=." in parity
    assert "pytest -q tests/test_cstrict_verify.py" in parity
    assert "PR PV-1 parity gate FAILED" in parity
    assert re.search(r"(^|\n)\s*exit 1\s*($|\n)", parity)


def test_ci_hard_pins_gcc_oracle_and_cstrict_ref():
    workflow = _workflow()
    assert workflow.get("env", {}).get("STRICT_C_GCC_MAJOR") == "13"
    assert workflow.get("env", {}).get("STRICT_C_VERIFIER_IMAGE_ID") == (
        STRICT_C_VERIFIER_IMAGE_ID
    )
    assert workflow.get("env", {}).get("THINK_V1_TOKENIZER_SHA256") == (
        THINK_V1_TOKENIZER_SHA256
    )
    assert hashlib.sha256(THINK_V1_TOKENIZER.read_bytes()).hexdigest() == (
        THINK_V1_TOKENIZER_SHA256
    )
    assert workflow.get("env", {}).get("CSTRICT_FORK_REF") == (
        "afa60b4e0ec083d0592817e54dbda1e24c4b17aa"
    )
    if _portable():
        _portable_profile()
        _portable_parity()
        parity = _run("pull-request-shards", "c-strict logit-parity gate (PV-1 — strict, PR-safe)")
        assert 'fetch --depth 1 origin "$CSTRICT_FORK_REF"' in parity
        assert 'CSTRICT_DIR="$CSTRICT_ROOT/c-strict"' in parity
        return
    toolchain = _run("test", "Verify toolchain (gcc oracle + python)")
    assert 'command -v "gcc-${STRICT_C_GCC_MAJOR}"' in toolchain
    assert "engine._resolve_gcc()" in toolchain
    assert "sys.version_info[:2] != (3, 12)" in toolchain
    assert "Python 3.12 is required" in toolchain
    for job_name, step_name in (
        ("pull-request-shards", "c-strict logit-parity gate (PV-1 — strict, PR-safe)"),
        ("test", "c-strict logit-parity gate (PV-1 — strict, self-hosted only)"),
    ):
        parity = _run(job_name, step_name)
        assert 'git -C "$CSTRICT_ROOT" fetch --depth 1 origin "$CSTRICT_FORK_REF"' in parity
        assert 'CSTRICT_DIR="$CSTRICT_ROOT/c-strict"' in parity


def test_platform_divergence_gate_runs_in_relevant_ci_jobs():
    for job_name in ("pull-request-static", "governance" if _portable() else "test"):
        run = _run(job_name, "Platform-divergence CI backstop")
        assert run.strip() == "python3 scripts/check_platform_divergence_ci.py"
        assert "grep -v 'Blocks any push'" not in run


def test_trusted_ci_binds_stable_host_package_state():
    if _portable():
        _portable_profile()
        return
    bind_name = "Bind host package state"
    verify_name = "Verify host package state remained stable"
    terminal_steps = {
        "test": "c-strict logit-parity gate (PV-1 — strict, self-hosted only)",
        "trusted-family": "scripts family oracle",
    }
    for job_name, terminal_step in terminal_steps.items():
        names = [step.get("name") for step in _steps(job_name)]
        bind = _run(job_name, bind_name)
        verify = _run(job_name, verify_name)

        assert "dpkg_status=/var/lib/dpkg/status" in bind
        assert 'sha256sum "$dpkg_status"' in bind
        assert "HOST_DPKG_STATUS_SHA256" in bind
        assert '>> "$GITHUB_ENV"' in bind
        assert "grep -Eq '^[0-9a-f]{64}$'" in bind

        assert "dpkg_status=/var/lib/dpkg/status" in verify
        assert 'sha256sum "$dpkg_status"' in verify
        assert '"$actual_sha256" != "$HOST_DPKG_STATUS_SHA256"' in verify
        assert "host package state changed during trusted CI" in verify
        assert re.search(r"(^|\n)\s*exit 1\s*($|\n)", verify)
        assert names.index(bind_name) < names.index(terminal_step)
        assert names.index(verify_name) > names.index(terminal_step)

    for job_name in (
        "pull-request-static", "pull-request-shards", "test-macos", "trusted-linux",
    ):
        other_names = [step.get("name") for step in _steps(job_name)]
        assert bind_name not in other_names
        assert verify_name not in other_names


def test_ci_runs_relocated_repo_tests_in_scripts():
    import pr_ci_shards
    import trusted_ci_shards
    expected = {
        "scripts/tests/" + name for name in (
            "test_check_decisions_ledger.py", "test_check_docs_integrity_tree.py",
            "test_check_protected_paths.py", "test_check_staged_imports.py",
            "test_factory_student_imports.py", "test_protect_paths.py")
    }
    assert expected <= set(pr_ci_shards.build_plan()["core"])
    assert all(trusted_ci_shards._group(path) == "scripts-core" for path in expected)
    for job in _workflow()["jobs"].values():
        for step in job.get("steps", []):
            assert step.get("name") != "root tests (repo hooks + docs integrity)"
            assert "cd tests" not in step.get("run", "")


def test_typecheck_runs_exactly_once_for_pr_and_trusted_events():
    step_name = "Repo-owned Pyright typecheck"
    jobs = {
        "pull-request-shards": (
            {"pull_request"},
            "Create venv and install non-oracle dependencies",
        ),
        "test": (
            {"push", "workflow_dispatch", "schedule"},
            "Create venv and install dependencies",
        ),
    }
    if _portable():
        jobs.pop("test")
        _portable_driver()
        _portable_plan()
    for job_name, (events, install_step) in jobs.items():
        assert _condition_events(job_name) == events
        steps = _steps(job_name)
        names = [step.get("name") for step in steps if isinstance(step, dict)]
        assert names.index(install_step) < names.index(step_name)
        assert _run(job_name, step_name).strip().splitlines() == [
            ". .ci-venv/bin/activate",
            "python3 scripts/check_typecheck.py",
        ]

    workflow = _workflow()
    wired_jobs = {
        job_name
        for job_name, job in workflow["jobs"].items()
        if isinstance(job, dict)
        and any(
            isinstance(step, dict) and step.get("name") == step_name
            for step in job.get("steps", [])
        )
    }
    assert wired_jobs == set(jobs)
    for event in ("pull_request", "push", "workflow_dispatch", "schedule"):
        reachable_jobs = {
            job_name
            for job_name in workflow["jobs"]
            if event in _condition_events(job_name)
        }
        command_count = 0
        for job_name in reachable_jobs:
            for step in _steps(job_name):
                run = step.get("run") if isinstance(step, dict) else None
                if isinstance(run, str):
                    command_count += len(re.findall(
                        r"(?m)^\s*python3\s+(?:\./)?scripts/check_typecheck\.py(?:\s|$)",
                        run,
                    ))
        if _portable() and event != "pull_request":
            assert "trusted-shard" in reachable_jobs
            command_count += sum("pyright" in half["extra_gates"]
                                 for half in _portable_plan()["halves"].values())
        assert command_count == 1, (
            f"{event} reaches {command_count} typecheck commands in "
            f"{sorted(reachable_jobs)}"
        )


def test_dependency_installs_use_runner_disk_backed_temp():
    install_steps = (
        ("pull-request-shards", "Create venv and install non-oracle dependencies"),
        ("test", "Create venv and install dependencies"),
        ("trusted-family", "Create venv and install dependencies"),
        ("test-macos", "Create venv and install dependencies"),
    )
    if _portable():
        install_steps = (
            ("pull-request-shards", "Create venv and install non-oracle dependencies"),
            ("trusted-shard", "Create venv and install dependencies"),
            ("trusted-linux", "Prepare portable CI validator"),
            ("test-macos", "Create venv and install dependencies"),
        )
    for job_name, step_name in install_steps:
        assert _step(job_name, step_name).get("env", {}).get("TMPDIR") == (
            "${{ runner.temp }}"
        )


@pytest.mark.parametrize("failure", [None, "venv", "upgrade", "install", "check"])
def test_setup_resolves_all_dependencies_once_and_stops_on_failure(tmp_path, failure):
    requirements = (
        "gem_pipeline/requirements.txt",
        "strict_c_pipeline/requirements.txt",
        "english_meaning_pipeline/requirements.txt",
    )
    root = tmp_path / "workspace with spaces"
    root.mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "calls.jsonl"
    disk_tmp = tmp_path / "runner disk temp"
    disk_tmp.mkdir()
    fake_python = bin_dir / "python3"
    fake_python.write_text(
        f"#!{sys.executable}\n"
        + """import json
import os
import pathlib
import sys

args = sys.argv[1:]
if args[:2] == ["-m", "venv"]:
    phase = "venv"
elif args[:4] == ["-m", "pip", "install", "--upgrade"]:
    phase = "upgrade"
elif args[:3] == ["-m", "pip", "install"]:
    phase = "install"
elif args == ["-m", "pip", "check"]:
    phase = "check"
else:
    raise SystemExit(99)
with open(os.environ["CI_SETUP_TEST_LOG"], "a") as out:
    out.write(json.dumps({"phase": phase, "args": args,
                          "tmpdir": os.environ.get("TMPDIR"),
                          "executable": sys.argv[0]}) + "\\n")
if os.environ.get("CI_SETUP_TEST_FAILURE") == phase:
    raise SystemExit(23)
if phase == "venv":
    target = pathlib.Path(args[2]) / "bin" / "python"
    target.parent.mkdir(parents=True)
    target.write_text(pathlib.Path(__file__).read_text())
    target.chmod(0o755)
"""
    )
    fake_python.chmod(0o755)
    for relative in requirements:
        target = root / relative
        target.parent.mkdir()
        target.write_text("# fixture only; no downloads\n")
    env = {
        "PATH": str(bin_dir) + os.pathsep + "/usr/bin:/bin",
        "TMPDIR": str(disk_tmp),
        "CI_SETUP_TEST_LOG": str(log),
        "CI_SETUP_TEST_FAILURE": failure or "",
    }
    result = subprocess.run(
        ["bash", str(REPO / "scripts/setup_ci_venv.sh")], cwd=root, env=env,
        capture_output=True, text=True, timeout=10,
    )
    phases = ["venv", "upgrade", "install", "check"]
    wanted = phases if failure is None else phases[: phases.index(failure) + 1]
    assert result.returncode == (0 if failure is None else 23), result.stderr
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert [call["phase"] for call in calls] == wanted
    assert all(call["tmpdir"] == str(disk_tmp) for call in calls)
    expected = [
        ["-m", "venv", ".ci-venv"],
        ["-m", "pip", "install", "--upgrade", "pip"],
        ["-m", "pip", "install",
         "-r", requirements[0], "-r", requirements[1],
         "-r", requirements[2], "pytest", "pyyaml"],
        ["-m", "pip", "check"],
    ]
    assert [call["args"] for call in calls] == expected[:len(wanted)]
    assert all(call["executable"] == ".ci-venv/bin/python" for call in calls[1:])


def _dependency_setup_source():
    return (REPO / "scripts/setup_ci_venv.sh").read_text()


def test_trusted_dependency_resolution_uses_one_invocation():
    jobs = [(job, "Create venv and install dependencies") for job in _compute_jobs()]
    jobs.extend([
        ("pull-request-shards", "Create venv and install non-oracle dependencies"),
        ("test-macos", "Create venv and install dependencies"),
    ])
    for job_name, step_name in jobs:
        step = _step(job_name, step_name)
        assert step["run"].strip() == "bash scripts/setup_ci_venv.sh"
        assert not step.get("continue-on-error")
        assert not step.get("if")
    source = _dependency_setup_source()
    commands = [
        shlex.split(line) for line in source.replace("\\\n", " ").splitlines()
        if line.startswith(".ci-venv/bin/python")
    ]
    assert commands == [
        [".ci-venv/bin/python", "-m", "pip", "install", "--upgrade", "pip"],
        [".ci-venv/bin/python", "-m", "pip", "install",
         "-r", "gem_pipeline/requirements.txt",
         "-r", "strict_c_pipeline/requirements.txt",
         "-r", "english_meaning_pipeline/requirements.txt", "pytest", "pyyaml"],
        [".ci-venv/bin/python", "-m", "pip", "check"],
    ]


def test_typecheck_covers_high_cost_forward_edge_orchestrators():
    config = json.loads(
        (REPO / "pyrightconfig.json").read_text(encoding="utf-8")
    )
    assert set(config["include"]) >= {
        "scripts/trusted_ci_family_impact.py",
        "scripts/audits/forward_edge_g6i10l_rip_frontier_provenance.py",
        "scripts/audits/forward_edge_g6i10m_nonzero_addend_rip_slot_plan.py",
        "scripts/audits/forward_edge_g6i10n_nonzero_addend_terminal.py",
        "scripts/audits/forward_edge_g6i10p_glob_dat_terminal.py",
        "scripts/audits/forward_edge_g6i10q_startup_singleton.py",
        "scripts/audits/forward_edge_g6i10r_lazy_jump_slot.py",
    }


def test_macos_lane_has_real_finite_mps_smoke():
    run = _run("test-macos", "gem_pipeline MPS smoke (Spark)")
    assert "C_MODELS_DEVICE=mps PYTHONPATH=." in run
    assert 'trainer.device.type != "mps"' in run
    assert "torch.isfinite(loss)" in run
    assert "torch.isfinite(param.grad)" in run
    assert "MPS smoke produced non-finite loss" in run
    assert "MPS smoke produced non-finite gradients" in run


def test_linux_lane_fails_closed_if_grpo_docker_gate_is_unavailable():
    if _portable():
        _portable_profile()
        return
    steps = _steps("test")
    names = [step.get("name") for step in steps if isinstance(step, dict)]
    docker_name = "Verify GRPO Docker integration gate"
    gem_name = "gem_pipeline (training engine + model I/O)"
    assert names.index(docker_name) < names.index(gem_name)
    run = _run("test", docker_name)
    assert "docker info" in run
    assert "docker image inspect" in run
    assert "STRICT_C_VERIFIER_IMAGE_ID" in run
    assert "THINK_V1_TOKENIZER_SHA256" in run
    assert "missing Docker daemon" in run
    assert "Docker daemon unavailable" in run
    assert "immutable verifier unavailable" in run
    assert run.count("exit 1") >= 3


def test_push_dispatch_and_schedule_run_real_linux_suites():
    assert {"push", "pull_request", "workflow_dispatch", "schedule"} <= set(
        _triggers()
    )
    trusted_events = {"push", "workflow_dispatch", "schedule"}
    for name in _compute_jobs():
        assert _condition_events(name) == trusted_events
    assert _condition_events("trusted-linux") == trusted_events
    assert _condition_events("test-macos") == {"push", "workflow_dispatch"}
    if _portable():
        _portable_driver()
        _portable_plan()
        assert _step("test-macos", "gem_pipeline (training engine + model I/O)")
        assert _step("test-macos", "english_meaning_pipeline (English reasoning factory)")
        assert _step("test-macos", "scripts (shared SSOT contracts + cross-consumer tests + verify tooling)")
        return
    for job_name in ("test", "test-macos"):
        assert _step(job_name, "gem_pipeline (training engine + model I/O)")
        assert _step(job_name, "english_meaning_pipeline (English reasoning factory)")
    assert _step("test", "scripts core (shared contracts outside family oracle)")
    assert _step("test-macos", "scripts (shared SSOT contracts + cross-consumer tests + verify tooling)")
    assert _step("trusted-family", "scripts family oracle")


def test_policy_jobs_gate_every_execution_lane():
    if _portable():
        _portable_matrix()
        assert _job("trusted-shard")["needs"] == "governance"
        assert _job("trusted-linux")["needs"] == ["governance", "trusted-shard"]
        assert _job("test-macos")["needs"] == "governance"
        assert _job("pull-request-shards")["needs"] == "pull-request-static"
        return
    assert _job("test").get("needs") == "governance"
    family = _job("trusted-family")
    assert family.get("needs") == "governance"
    assert "needs.test.result" not in str(family.get("if"))
    assert _job("test").get("runs-on") == TRUSTED_MAPLE_RUNNER_LABELS
    assert _job("test-macos").get("needs") == "governance"
    assert _job("pull-request-shards").get("needs") == "pull-request-static"
    assert set(_job("trusted-linux").get("needs", [])) == {
        "governance", "test", "trusted-family",
    }


def test_trusted_core_runs_cheap_gates_before_component_suites():
    if _portable():
        import trusted_ci_shards as planning
        body = _portable_driver()
        assert body.index('if "pyright" in gates:') < body.index("for group in planning.GROUPS:")
        assert body.index('_extra_gate(runner, "pyright")') < body.index("execution.execute(")
        for early in ("scripts-core",):
            assert planning.GROUPS.index(early) < planning.GROUPS.index("gem_pipeline")
            assert planning.GROUPS.index(early) < planning.GROUPS.index("strict_c_pipeline")
        return
    names = [step.get("name") for step in _steps("test")]
    for early in ("Repo-owned Pyright typecheck",
                  "scripts core (shared contracts outside family oracle)"):
        assert names.index(early) < names.index("gem_pipeline (training engine + model I/O)")
        assert names.index(early) < names.index("strict_c_pipeline (C data factory + real-gcc oracle + reward)")


def test_trusted_pytest_steps_report_complete_durations():
    if _portable():
        _portable_driver()
        _source_contract("trusted_ci_execution.py", "make_request",
                         '"--durations=0"', '"--durations-min=0"')
        return
    for job_name in ("test", "trusted-family"):
        for step in _steps(job_name):
            run = step.get("run", "")
            if "pytest -q" in run:
                assert "--durations=0" in run, step.get("name")
                assert "--durations-min=0" in run, step.get("name")


def test_ci_jobs_have_finite_measured_timeouts():
    expected = {
        "pull-request-static": 15,
        "governance": 15,
        "pull-request-shards": 90,
        "pull-request-tests": 10,
        "test": 180,
        "trusted-family": 90,
        "trusted-linux": 15,
        "test-macos": 180,
    }
    if _portable():
        expected.pop("test")
        expected.pop("trusted-family")
        expected.update({"trusted-shard": 210, "trusted-linux": 20})
        import trusted_ci_execution as execution
        assert execution.MAX_SECONDS == 10800
    for job_name, timeout in expected.items():
        assert _job(job_name).get("timeout-minutes") == timeout


def test_pushes_coalesce_without_cancelling_active_trusted_work():
    concurrency = _workflow().get("concurrency")
    assert isinstance(concurrency, dict)
    group = concurrency.get("group")
    cancel = concurrency.get("cancel-in-progress")
    assert isinstance(group, str)
    assert "github.event_name == 'pull_request'" in group
    assert "github.event.pull_request.number" in group
    assert "github.run_id" in group
    assert "github.event_name == 'push'" in group
    assert "format('ci-push-{0}', github.ref)" in group
    assert cancel == "${{ github.event_name == 'pull_request' }}"


def test_weekly_schedule_forces_an_off_peak_full_replay():
    assert _triggers().get("schedule") == [{"cron": "17 5 * * 0"}]


def test_macos_lane_requires_explicit_availability_opt_in():
    dispatch = _triggers().get("workflow_dispatch")
    assert isinstance(dispatch, dict)
    inputs = dispatch.get("inputs")
    assert isinstance(inputs, dict)
    run_macos = inputs.get("run_macos")
    assert isinstance(run_macos, dict)
    assert run_macos.get("type") == "boolean"
    assert run_macos.get("required") is False
    assert run_macos.get("default") is False

    condition = _job("test-macos").get("if")
    assert isinstance(condition, str)
    assert "github.event_name == 'push'" in condition
    assert "vars.C_MODELS_MACOS_CI_ENABLED == 'true'" in condition
    assert "github.event_name == 'workflow_dispatch'" in condition
    assert "inputs.run_macos" in condition
    assert _job("test-macos").get("runs-on") == [
        "self-hosted", "macOS", "ARM64",
    ]


def test_trusted_governance_is_fail_closed_and_structural():
    assert _condition_events("governance") == {
        "push", "workflow_dispatch", "schedule",
    }
    assert _job("governance").get("runs-on") == TRUSTED_RUNNER_LABELS
    if _portable():
        _portable_matrix()
    else:
        assert _job("test").get("runs-on") == TRUSTED_MAPLE_RUNNER_LABELS
    checkout = _steps("governance")[0]
    assert checkout.get("uses") == "actions/checkout@v5"
    assert checkout.get("with", {}).get("fetch-depth") == 20000
    assert checkout.get("with", {}).get("fetch-tags") is False
    assert checkout.get("with", {}).get("clean") is False
    assert checkout.get("with", {}).get("persist-credentials") is False
    resolver = _run("governance", "Resolve governance comparison base")
    assert "scripts/trusted_ci_accepted_base.py" in resolver
    assert '--run-id "$GITHUB_RUN_ID"' in resolver
    assert '--run-attempt "$GITHUB_RUN_ATTEMPT"' in resolver
    assert "EVENT_BEFORE" not in resolver and "HEAD^" not in resolver
    docs = _run("governance", "Docs integrity and append-only decision ledger")
    assert "python3 scripts/check_docs_integrity.py" in docs
    assert "scripts/check_decisions_ledger.py" in docs
    assert "--require-base" in docs
    protected = _run("governance", "Protected-path decision binding")
    assert "scripts/check_protected_paths.py" in protected
    assert "--require-base" in protected


def test_staged_swan_partition_validation_is_unconditional():
    for job in ("governance", "pull-request-static"):
        step = next(
            step for step in _steps(job)
            if step.get("name") == "Validate staged Swan CI manifest")
        assert step["run"].splitlines() == [
            "python3 scripts/swan_ci_shards.py",
            "python3 scripts/trusted_ci_shards.py",
        ]
        assert "if" not in step
        assert "continue-on-error" not in step


def test_governance_exports_one_fail_closed_family_requirement():
    job = _job("governance")
    assert job.get("outputs") == {
        "governance_base": "${{ steps.accepted-base.outputs.base }}",
        "family_required": "${{ steps.family-impact.outputs.required }}",
        "family_reason": "${{ steps.family-impact.outputs.reason }}",
    }
    step = _step("governance", "Classify trusted family impact")
    assert step.get("id") == "family-impact"
    run = step.get("run")
    assert isinstance(run, str)
    assert "scripts/trusted_ci_family_impact.py" in run
    assert '--event "$GITHUB_EVENT_NAME"' in run
    assert '--base "$GOVERNANCE_BASE"' in run
    assert '--head "$GITHUB_SHA"' in run
    assert '--github-output "$GITHUB_OUTPUT"' in run


def test_trusted_family_matrix_is_exact_and_sequential():
    if _portable():
        _portable_matrix()
        return
    job = _job("trusted-family")
    condition = job.get("if")
    assert isinstance(condition, str)
    assert "needs.governance.outputs.family_required == 'true'" in condition
    assert job.get("runs-on") == TRUSTED_MAPLE_RUNNER_LABELS
    strategy = job.get("strategy")
    assert isinstance(strategy, dict)
    assert strategy.get("fail-fast") is False
    assert strategy.get("max-parallel") == 6
    assert strategy.get("matrix", {}).get("include") == [
        {"shard": "a", "runner": "maple-family"},
        {"shard": "b", "runner": "maple-family"},
        {"shard": "c", "runner": "maple-family"},
        {"shard": "d", "runner": "maple-family"},
        {"shard": "e", "runner": "maple-family"},
        {"shard": "f", "runner": "maple-family"},
    ]
    run = _run("trusted-family", "scripts family oracle")
    assert "trusted_ci_family_shards.py --emit \"$FAMILY_SHARD\"" in run
    assert 'pytest -q "${family_files[@]}"' in run
    assert "pytest-xdist" not in run
    assert " -n " not in run


def test_trusted_core_excludes_only_the_family_oracle_files():
    if _portable():
        _portable_driver()
        _portable_plan()  # Complete disjoint inventory includes core AND family.
        return
    run = _run("test", "scripts core (shared contracts outside family oracle)")
    assert "cd scripts" in run
    assert "PYTHONPATH=.:.. pytest -q" in run
    assert "--ignore-glob='tests/test_family_topic_*_gen_negatives.py'" in run


@pytest.mark.parametrize("exit_code", [0, 7])
def test_core_uses_distinct_short_pytest_bases_and_preserves_exit(tmp_path, exit_code):
    if _portable():
        return
    run = _run("test", "scripts core (shared contracts outside family oracle)")
    assert 'mktemp -d /tmp/cmodels-core.XXXXXX' in run
    assert '--basetemp="$core_tmp"' in run
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (tmp_path / "scripts").mkdir()
    activate = tmp_path / ".ci-venv/bin/activate"
    activate.parent.mkdir(parents=True)
    activate.write_text(":\n")
    stub = bin_dir / "pytest"
    stub.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$CAPTURE"\nexit "$PYTEST_EXIT"\n')
    stub.chmod(0o755)
    capture = tmp_path / "args"
    bases = []
    try:
        for _ in range(2):
            result = subprocess.run(
                ["bash", "-e", "-o", "pipefail", "-c", run], cwd=tmp_path,
                env={**os.environ, "PATH": str(bin_dir) + os.pathsep + os.environ["PATH"],
                     "CAPTURE": str(capture), "PYTEST_EXIT": str(exit_code)},
                capture_output=True, text=True, timeout=10,
            )
            args = capture.read_text().splitlines()
            base_args = [arg for arg in args if arg.startswith("--basetemp=")]
            assert len(base_args) == 1
            base = Path(base_args[0].split("=", 1)[1])
            bases.append(base)
            assert base.parent == Path("/tmp") and base.name.startswith("cmodels-core.")
            assert base.is_dir() and base.stat().st_mode & 0o777 == 0o700
            assert "--ignore-glob=tests/test_family_topic_*_gen_negatives.py" in args
            assert result.returncode == exit_code
        assert bases[0] != bases[1]
    finally:
        for base in bases:
            base.rmdir()


def test_each_family_shard_fails_closed_on_host_prerequisites():
    if _portable():
        _portable_profile()
        _portable_parity()
        return
    toolchain = _run("trusted-family", "Verify toolchain (gcc oracle + python)")
    assert "sys.version_info[:2] != (3, 12)" in toolchain
    assert 'command -v "gcc-${STRICT_C_GCC_MAJOR}"' in toolchain
    assert "engine._resolve_gcc()" in toolchain
    preflight = _run("trusted-family", "Verify trusted family prerequisites")
    assert "docker info" in preflight
    assert "docker image inspect" in preflight
    assert "STRICT_C_VERIFIER_IMAGE_ID" in preflight
    assert "THINK_V1_TOKENIZER_SHA256" in preflight
    assert 'fetch --filter=blob:none --depth 1 origin "$CSTRICT_FORK_REF"' in preflight
    assert "pinned c-strict source unavailable" in preflight
    assert preflight.count("exit 1") >= 4


def test_trusted_linux_aggregate_is_stable_and_fail_closed():
    job = _job("trusted-linux")
    assert job.get("runs-on") == TRUSTED_RUNNER_LABELS
    condition = job.get("if")
    assert isinstance(condition, str)
    assert "always()" in condition
    if _portable():
        _portable_aggregate()
        return
    step = _step("trusted-linux", "Require complete trusted Linux success")
    run = _run("trusted-linux", "Require complete trusted Linux success")
    env = step.get("env")
    assert isinstance(env, dict)
    assert "needs.governance.result" in str(env)
    assert "needs.test.result" in str(env)
    assert "needs['trusted-family'].result" in str(env)
    assert env.get("FAMILY_REQUIRED") == (
        "${{ needs.governance.outputs.family_required }}"
    )
    assert '"$GOVERNANCE_RESULT" != "success"' in run
    assert '"$CORE_RESULT" != "success"' in run
    assert re.search(r"(^|\n)\s*exit 1\s*($|\n)", run)

    accepted = {("true", "success")}
    for required in ("true", "false", "", "TRUE", "unexpected"):
        for result in ("success", "skipped", "failure", "cancelled", ""):
            completed = subprocess.run(
                ["bash", "-c", "set -euo pipefail\n" + run],
                check=False,
                capture_output=True,
                text=True,
                env={
                    **os.environ,
                    "GOVERNANCE_RESULT": "success",
                    "CORE_RESULT": "success",
                    "FAMILY_REQUIRED": required,
                    "FAMILY_REASON": "test",
                    "FAMILY_RESULT": result,
                },
            )
            assert (completed.returncode == 0) == (
                (required, result) in accepted
            ), (required, result, completed.stdout, completed.stderr)

    for governance, core in (("failure", "success"), ("success", "failure")):
        completed = subprocess.run(
            ["bash", "-c", "set -euo pipefail\n" + run],
            check=False,
            capture_output=True,
            text=True,
            env={
                **os.environ,
                "GOVERNANCE_RESULT": governance,
                "CORE_RESULT": core,
                "FAMILY_REQUIRED": "true",
                "FAMILY_REASON": "test",
                "FAMILY_RESULT": "success",
            },
        )
        assert completed.returncode != 0


def test_pull_request_static_checks_ledger_and_protected_paths_fail_closed():
    run = _run("pull-request-static", "Docs integrity and decision ledger")
    assert "scripts/check_docs_integrity.py" in run
    assert "scripts/check_decisions_ledger.py" in run
    assert "scripts/check_protected_paths.py" in run
    assert run.count("--require-base") == 2


def test_accepted_base_is_shared_by_every_trusted_platform_check():
    resolver = _step("governance", "Resolve governance comparison base")
    assert resolver["id"] == "accepted-base"
    assert resolver["env"] == {"GH_TOKEN": "${{ github.token }}"}
    assert _job("governance")["permissions"] == {"contents": "read", "actions": "read"}
    if _portable():
        assert _step("governance", "Platform-divergence CI backstop")["env"]["PLATFORM_DIVERGENCE_BASE"] == (
            "${{ steps.accepted-base.outputs.base }}"
        )
    else:
        assert _step("test", "Platform-divergence CI backstop")["env"]["PLATFORM_DIVERGENCE_BASE"] == (
            "${{ needs.governance.outputs.governance_base }}"
        )
    for name, job in _workflow()["jobs"].items():
        if _portable() and name in {"governance", "trusted-shard", "trusted-linux"}:
            assert job["permissions"] == {"contents": "read", "actions": "read"}
        elif name != "governance":
            assert "actions" not in job.get("permissions", {})
    assert "actions: write" not in WORKFLOW_PATH.read_text()


def test_base_resolver_is_in_the_configured_typecheck():
    config = json.loads((REPO / "pyrightconfig.json").read_text())
    assert "scripts/trusted_ci_accepted_base.py" in config["include"]


def test_local_model_server_is_in_the_configured_typecheck():
    config = json.loads((REPO / "pyrightconfig.json").read_text())
    assert "scripts/serve_strict_c_model.py" in config["include"]


def test_trusted_parity_cannot_use_the_outage_skip_escape():
    if _portable():
        _portable_parity()
        return
    step = _step("test", "c-strict logit-parity gate (PV-1 — strict, self-hosted only)")
    assert step.get("env", {}).get("CSTRICT_PARITY_ALLOW_SKIP") == "0"

@pytest.mark.parametrize("fault", [
    "unknown_job", "one_half", "duplicate_half", "serial_halves", "fail_fast",
    "missing_on", "pr_on_compute", "driver_bypass", "driver_failure_ignored",
    "wrong_half", "split_resolver", "missing_dependency", "missing_governance",
    "aggregate_bypass", "aggregate_failure_ignored", "overwrite_artifact",
    "missing_artifact_allowed", "unbounded_half", "actions_write",
])
def test_portable_contracts_reject_workflow_mutations(monkeypatch, fault):
    document = yaml.safe_load((REPO / ".github/ci/trusted-two-host-workflow.yml").read_text())
    monkeypatch.setitem(globals(), "_workflow", lambda: document)
    job = document["jobs"]["trusted-shard"]
    aggregate = document["jobs"]["trusted-linux"]
    driver = next(step for step in job["steps"] if step.get("name") == "Run complete trusted half")
    install = next(step for step in job["steps"] if step.get("name") == "Create venv and install dependencies")
    gate = next(step for step in aggregate["steps"] if step.get("name") == "Require complete portable CI success")
    upload = job["steps"][-1]
    check = _portable_matrix
    if fault == "unknown_job": document["jobs"]["rogue"] = {}
    elif fault == "one_half": job["strategy"]["matrix"]["half"] = ["half-a"]
    elif fault == "duplicate_half": job["strategy"]["matrix"]["half"] = ["half-a", "half-a"]
    elif fault == "serial_halves": job["strategy"]["max-parallel"] = 1
    elif fault == "fail_fast": job["strategy"]["fail-fast"] = True
    elif fault == "missing_on": job["runs-on"].remove("on")
    elif fault == "pr_on_compute": job["if"] += " || github.event_name == 'pull_request'"
    elif fault == "driver_bypass": driver["run"] = "true"
    elif fault == "driver_failure_ignored": driver["continue-on-error"] = True
    elif fault == "wrong_half": driver["env"]["CI_HALF"] = "half-a"
    elif fault == "split_resolver":
        install["run"] += "\npip install pyyaml\n"
        check = test_trusted_dependency_resolution_uses_one_invocation
    elif fault == "missing_dependency":
        source = _dependency_setup_source().replace("-r strict_c_pipeline/requirements.txt", "")
        monkeypatch.setitem(globals(), "_dependency_setup_source", lambda: source)
        check = test_trusted_dependency_resolution_uses_one_invocation
    elif fault == "missing_governance":
        aggregate["needs"] = ["trusted-shard"]
        check = _portable_aggregate
    elif fault == "aggregate_bypass":
        gate["run"] = "true"
        check = _portable_aggregate
    elif fault == "aggregate_failure_ignored":
        gate["continue-on-error"] = True
        check = _portable_aggregate
    elif fault == "overwrite_artifact":
        upload["with"]["overwrite"] = True
        check = _portable_aggregate
    elif fault == "missing_artifact_allowed":
        upload["with"]["if-no-files-found"] = "warn"
        check = _portable_aggregate
    elif fault == "unbounded_half":
        job.pop("timeout-minutes")
        check = test_ci_jobs_have_finite_measured_timeouts
    elif fault == "actions_write":
        job["permissions"]["actions"] = "write"
        check = test_accepted_base_is_shared_by_every_trusted_platform_check
    with pytest.raises(AssertionError):
        check()
