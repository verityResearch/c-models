import json
import os
import subprocess


REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPT = os.path.join(REPO, "scripts", "codex-sample-gen-audit.js")


def test_codex_sample_gen_audit_script_parses_under_node():
    subprocess.run(["node", "--check", SCRIPT], cwd=REPO, check=True)


def test_codex_sample_gen_audit_help_lists_model_and_effort_args():
    cp = subprocess.run(
        ["node", SCRIPT, "--help"],
        cwd=REPO,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )

    assert "--model <name>" in cp.stdout
    assert "--effort <level>" in cp.stdout


def test_codex_sample_gen_audit_respects_repo_rules_and_read_only_sandbox():
    with open(SCRIPT, "r", encoding="utf-8") as f:
        source = f.read()

    assert "'--ignore-rules'" not in source
    assert "'--sandbox', 'read-only'" in source


def test_codex_sample_gen_audit_finding_schema_requires_symbol():
    with open(SCRIPT, "r") as f:
        source = f.read()

    required_start = source.index("required: ['severity', 'file', 'line'")
    required_end = source.index("]", required_start)
    required_clause = source[required_start:required_end]
    assert "'symbol'" in required_clause


def test_codex_sample_gen_audit_mock_mode_returns_summary_json():
    cp = subprocess.run(
        [
            "node",
            SCRIPT,
            "--mock",
            "--pretty",
            "--concurrency",
            "2",
            "--model",
            "gpt-5-codex",
            "--effort",
            "xhigh",
        ],
        cwd=REPO,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )

    result = json.loads(cp.stdout)
    assert result["ok"] is True
    assert result["model"] == "gpt-5-codex"
    assert result["effort"] == "xhigh"
    assert result["candidate_count"] == 1
    assert result["confirmed_count"] == 1
    assert result["confirmed"][0]["file"] == "strict_c_pipeline/src/generation/teacher.py"
    assert "critic_net_new" in result


def _run_node_module_snippet(snippet):
    code = (
        f"const m = await import('file://' + {json.dumps(SCRIPT)});\n" + snippet
    )
    return subprocess.run(
        ["node", "--input-type=module", "-e", code],
        cwd=REPO,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )


def test_codex_sample_gen_audit_run_audit_rejects_invalid_effort():
    cp = _run_node_module_snippet(
        "try { await m.runAudit({ mock: true, effort: 'bogus' }); console.log('NO_THROW'); }"
        "catch (e) { console.log('THREW:' + e.message); }"
    )
    assert cp.stdout.startswith("THREW:")
    assert "effort" in cp.stdout


def test_codex_sample_gen_audit_run_audit_rejects_non_integer_max_verify():
    cp = _run_node_module_snippet(
        "try { await m.runAudit({ mock: true, maxVerify: Number('nope') }); console.log('NO_THROW'); }"
        "catch (e) { console.log('THREW:' + e.message); }"
    )
    assert cp.stdout.startswith("THREW:")
    assert "maxVerify" in cp.stdout


def test_codex_sample_gen_audit_filters_path_traversal_findings():
    with open(SCRIPT, "r") as f:
        source = f.read()

    assert "resolve(REPO, rel)" in source
    assert "abs.startsWith(`${REPO}/`)" in source
