"""Run one pinned Opus/low analyzer phase in an isolated workspace."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = Path("/tmp/c-models/parent-analyzer-closure-v12/probe-p4")
CLAUDE = Path("/home/user/.local/share/claude/versions/2.1.273")
PHASES = {
    "row-triage": "Read-only exact-source disposition review of selected residual rows.",
    "phase1-enum": "Implement block-scope enum constants and singleton-proved array extents.",
    "phase1-prefix": "Measure and soundly raise initialized-prefix path capacity in isolation.",
    "phase2-heap": "Implement calloc zeroing, typed heap elements, and conservative symbolic extents.",
    "phase3-pointer-spec": "Write the tests-first pointer, extent, initialization, alias and lifetime specification.",
    "phase3-pointer-implement": "Implement the reviewed pointer, extent and initialization model coherently.",
    "gap-resolution": "Coordinate two low-effort Sonnet gap investigations and synthesize a bounded closure plan.",
    "gap-resolution-solo": "Run the complete analyzer gap closure checks and prepare only evidence-backed closures.",
}
RESULT_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["status", "phase", "summary", "changed_files", "tests", "parity",
                 "newly_proved", "remaining_abstentions", "risks"],
    "properties": {
        "status": {"type": "string", "enum": ["complete", "incomplete", "blocked"]},
        "phase": {"type": "string", "enum": sorted(PHASES)},
        "summary": {"type": "string"},
        "changed_files": {"type": "array", "items": {"type": "string"}},
        "tests": {"type": "array", "items": {"type": "object"}},
        "parity": {"type": "object"},
        "newly_proved": {"type": "array", "items": {"type": "string"}},
        "remaining_abstentions": {"type": "array", "items": {"type": "string"}},
        "risks": {"type": "array", "items": {"type": "string"}},
    },
}
ROW_TRIAGE_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["status", "phase", "summary", "rows"],
    "properties": {
        "status": {"type": "string", "enum": ["complete", "incomplete", "blocked"]},
        "phase": {"type": "string", "enum": ["row-triage"]},
        "summary": {"type": "string"},
        "rows": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["row", "root", "candidate_code_sha256", "active_source_sha256",
                         "recommendation", "reason", "counterexample", "next_check"],
            "properties": {
                "row": {"type": "string"}, "root": {"type": ["string", "null"]},
                "candidate_code_sha256": {"type": "string"},
                "active_source_sha256": {"type": ["string", "null"]},
                "recommendation": {"type": "string", "enum": [
                    "candidate_sample_fault", "contract_abstention", "analyzer_gap", "insufficient_context"]},
                "reason": {"type": "string"}, "counterexample": {"type": ["string", "null"]},
                "next_check": {"type": "string"},
            },
        }},
    },
}


def result_schema(phase):
    return ROW_TRIAGE_SCHEMA if phase == "row-triage" else RESULT_SCHEMA


def validate_row_input(path):
    payload = json.loads(Path(path).read_text())
    rows = payload.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Row triage input must contain rows")
    seen = set()
    for item in rows:
        required = {"row", "root", "candidate_code_sha256", "active_source_sha256",
                    "instruction", "candidate_code", "testbench", "active_source"}
        if not isinstance(item, dict) or not required.issubset(item):
            raise ValueError("Row triage input is missing required source-bound fields")
        if not isinstance(item["row"], str) or item["row"] in seen:
            raise ValueError("Row triage input has an invalid or duplicate key")
        if item["root"] is not None and not isinstance(item["root"], str):
            raise ValueError("Row triage root must be a string or null")
        seen.add(item["row"])
        for field in ("instruction", "candidate_code", "testbench", "active_source"):
            if not isinstance(item[field], str):
                raise ValueError(f"Row triage input {field} must be text")
        for field, source_field in (("candidate_code_sha256", "candidate_code"),
                                    ("active_source_sha256", "active_source")):
            actual = hashlib.sha256(item[source_field].encode()).hexdigest()
            if item[field] != actual:
                raise ValueError(f"Row triage input hash mismatch: {field}")
    return payload


def encoded(value):
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"


def write_new(path, value):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(value)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tree_manifest(root):
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Regular source directory required")
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Symlink refused: {path}")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
            result[str(path.relative_to(root))] = digest(path)
    return result


def copy_tree(source, destination):
    tree_manifest(source)
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"))


def prepare(source, output, phase):
    source = Path(source).resolve(strict=True)
    output = Path(output).absolute()
    if phase == "row-triage":
        validate_row_input(source / "rows.json")
    if output.exists() or output.is_symlink():
        raise ValueError("Fresh output directory required")
    output.mkdir(mode=0o700, parents=True)
    write_new(output / "INCOMPLETE", "Unreviewed Opus output; never promote directly.\n")
    copy_tree(source, output / "baseline")
    context = output / "baseline" / "_workflow_context"
    context.mkdir()
    for relative in (
        "docs/roadmap/tracks/analyzer_closure_20260918/spec.md",
        "docs/roadmap/tracks/analyzer_closure_20260918/plan.md",
        "docs/reports/2026-09-18-parent-analyzer-closure.md",
        "docs/operations/SONNET_CONTINUATION_HANDOFF.md",
    ):
        path = ROOT / relative
        shutil.copy2(path, context / path.name)
    prior = ROOT / ".logs/analyzer-gap-resolution-20260927/result.json"
    if prior.exists():
        shutil.copy2(prior, context / "prior-gap-resolution-result.json")
    repair = context / "analyzer_repair"
    repair.mkdir()
    for path in sorted((ROOT / "scripts/analyzer_repair").glob("*.patch")):
        shutil.copy2(path, repair / path.name)
    copy_tree(output / "baseline", output / "working")
    manifest = {
        "kind": "c-models-opus-analyzer-closure-v1", "phase": phase,
        "model_requested": "opus", "agent": "sub", "effort": "low", "max_turns": 100,
        "source": str(source), "source_files": tree_manifest(source),
        "baseline_files": tree_manifest(output / "baseline"),
        "context_files": tree_manifest(context),
        "repo_head": subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "scope": "Isolated proposal only; no integration, admission, training, or publication.",
    }
    write_new(output / "manifest.json", encoded(manifest))
    return manifest


def prompt(output, phase):
    if phase == "gap-resolution-solo":
        return f"You are the Opus low-effort analyzer closure owner. Work only in {output / 'working'} and copied context. Read all prior reports, replay packets, plans, specs, patches, and prior results. Run every required analyzer test, focused regression, full 800-row parity on pinned pycparser 2.23, and current-root replay. For each proposed closure collect exact source hashes, commands, outputs, and before/after proof counts. Implement only sound fail-closed changes in working, never weaken guards, and preserve genuine overflow and unsupported cases. Commit no claims without evidence. Return strict JSON with status, changed_files, tests, parity, newly_proved, remaining_abstentions, and risks. If any required gate cannot run, mark incomplete and do not close rows."
    if phase == "gap-resolution":
        return f"You are the Opus low-effort analyzer-gap leader. Work only in {output / 'working'} and copied context. Read every copied prior-run context file, including the historical gap report, prior Opus result, replay packet, analyzer plan/spec, and repair patches. Dispatch exactly five parallel low-effort Sonnet workers named sonnet-worker-1 through sonnet-worker-5 on disjoint gap families. Have workers collaborate through agent messages: share refusal sites and fixture ideas, challenge each other's assumptions, and perform cross-reviews. Continue iterating until every gap is either soundly closed with positive/refutation evidence and required parity, or explicitly documented as unresolved with a concrete next check; never stop at a superficial inventory. Require refusal sites, positive fixture, refutation twin, affected files, prior-row relevance, and risks. Reconcile against pinned source. Return strict JSON as an unreviewed plan; do not edit, execute, or claim admission or closure without evidence."
    if phase == "row-triage":
        return f"""You are the c-models analyzer agent named sub, running Claude Opus at LOW effort.
Work only in {output / "working"}. Read _workflow_context/spec.md and plan.md, then
rows.json from the working directory. Read-only: do not edit anything, use Bash, delegate,
access network or inspect files outside this workspace.

For each supplied pending row, bind your review to its exact row key, candidate SHA-256,
and active-source SHA-256. Compare the exact instruction, candidate source, supplied
testbench, and compiler-active source. Recommend candidate_sample_fault only with a
concrete input and specific mismatch between the literal task and candidate; a weak
testbench, analyzer refusal, complexity, or unproved behavior is not a sample fault.
Recommend contract_abstention only for a named requirement the function cannot meet over
its declared domain, and cite that requirement. Otherwise use analyzer_gap or
insufficient_context. Do not claim any test was run or any row is closed. Suggest the
smallest next independent check that could verify the recommendation.

Return only strict JSON matching the supplied schema. Include every input row exactly
once; preserve row and root identities and hashes verbatim.
"""
    return f"""You are the c-models analyzer agent named sub, running Claude Opus at LOW effort.
Work only in {output / "working"}. Read context first from working/_workflow_context.
Baseline is read-only. Do not edit _workflow_context or the
repository, source workspace, live verifier, controller, logs, settings, or network state.
Do not delegate.

Resume the measured analyzer frontier, currently 711/800 proved. Read the copied spec,
plan, report, and patches first. Phase {phase}: {PHASES[phase]}

Optimize for justified coverage, never a zero gap count. Preserve oracle_fail, genuine
overflow/divisor, indeterminate reads, GNU extensions, and external-pointer abstentions.
Unsupported means abstain. Offline proof never means admission.

Lead PYTHONPATH with /tmp/c-models/analyzer-tool-qualification-5d608375/code_tools
to pin pycparser 2.23. Add positive tests and refutation twins before implementation.
For implementation changes, run the complete suite and full 800-row parity. Differences
must be exactly intended new proofs, with no lost proof, changed existing return bound,
or increased local-gap total. If sound completion is impossible, report incomplete and
leave evidence; never weaken guards or invent assumptions.

Return only strict JSON. changed_files are relative to working/. Record exact commands
and outcomes. Do not claim checks you did not run.
"""


def command(binary, output, phase):
    description = "Read-only exact-source row reviewer" if phase == "row-triage" else "Strict-C analyzer closure implementer"
    agent = ({f"sonnet-worker-{i}": {"description": f"Low-effort collaborative read-only Sonnet worker {i} for a disjoint analyzer gap family.", "prompt": "Read all copied prior-run context first. Collaborate with the other Sonnet workers through the Agent team channel: share evidence, challenge overlaps, and cross-review at least one peer finding. Review only your assigned gap family. Do not edit, execute, delegate, or claim closure. Return exact refusal sites, positive fixture, refutation twin, affected files, and prior-row relevance.", "model": "sonnet", "effort": "low", "tools": ["Read", "Glob", "Grep", "Agent"]} for i in range(1, 6)} if phase == "gap-resolution" else ({} if phase == "gap-resolution-solo" else {"sub": {"description": description, "prompt": "Work from tests and corpus evidence. Do not delegate. Preserve fail-closed contracts."}}))
    return [
        str(binary), "--print", "--restricted", "--no-session-persistence",
        "--setting-sources", "", "--disable-slash-commands",
        "--settings", '{"disableAllHooks":true}', "--strict-mcp-config",
        "--mcp-config", '{"mcpServers":{}}', "--agents",
        json.dumps(agent, separators=(",", ":")),
        *( ["--agent", "sub"] if phase not in ("gap-resolution", "gap-resolution-solo") else [] ),
        "--name", f"sub-analyzer-{phase}", "--model", "opus", "--effort", "low",
        "--max-turns", "100", "--tools", ("Read,Glob,Grep" if phase == "row-triage" else ("Read,Glob,Grep,Agent" if phase == "gap-resolution" else "Read,Glob,Grep,Edit,Write,Bash")),
        "--allowedTools", ("Read,Glob,Grep" if phase == "row-triage" else ("Read,Glob,Grep,Agent" if phase == "gap-resolution" else "Read,Glob,Grep,Edit,Write,Bash(*)")),
        "--permission-mode", "dontAsk", "--permission-prompts", "none",
        "--output-format", "json", "--json-schema",
        json.dumps(ROW_TRIAGE_SCHEMA if phase == "row-triage" else RESULT_SCHEMA, separators=(",", ":")),
    ]


def validate_envelope(envelope, phase):
    if (not isinstance(envelope, dict) or envelope.get("type") != "result"
            or envelope.get("subtype") != "success" or envelope.get("is_error") is not False):
        raise ValueError("Unsuccessful Opus envelope")
    usage = envelope.get("modelUsage")
    if not isinstance(usage, dict) or not usage:
        raise ValueError("Missing model usage")
    models = set(usage)
    if phase == "gap-resolution":
        if not all(re.fullmatch(r"claude-(?:opus|sonnet)-[0-9][a-z0-9-]*", model) for model in models):
            raise ValueError("Observed backend is not Opus plus Sonnet workers")
    elif len(models) != 1 or not re.fullmatch(r"claude-opus-[0-9][a-z0-9-]*", next(iter(models))):
        raise ValueError("Observed backend is not one Claude Opus model")
    turns = envelope.get("num_turns")
    if type(turns) is not int or not 1 <= turns <= 100:
        raise ValueError("Unknown or exceeded turn count")
    result = envelope.get("structured_output")
    if not isinstance(result, dict) or result.get("phase") != phase:
        raise ValueError("Missing or mismatched phase")
    return result


def validate_row_triage(result, rows_path):
    inputs = validate_row_input(rows_path)
    expected = {item["row"]: item for item in inputs["rows"]}
    observed = result.get("rows")
    if not isinstance(observed, list) or len(observed) != len(expected):
        raise ValueError("Row triage omitted or added rows")
    seen = set()
    required = {"row", "root", "candidate_code_sha256", "active_source_sha256",
                "recommendation", "reason", "counterexample", "next_check"}
    for item in observed:
        if not isinstance(item, dict) or set(item) != required:
            raise ValueError("Row triage result has invalid fields")
        key = item.get("row")
        if key not in expected or key in seen:
            raise ValueError("Row triage contains an unknown or duplicate row")
        source = expected[key]
        for field in ("root", "candidate_code_sha256", "active_source_sha256"):
            if item.get(field) != source.get(field):
                raise ValueError(f"Row triage changed bound identity field {field} for {key}")
        if item["recommendation"] not in {
                "candidate_sample_fault", "contract_abstention", "analyzer_gap", "insufficient_context"}:
            raise ValueError(f"Row triage has invalid recommendation for {key}")
        if not isinstance(item["reason"], str) or not isinstance(item["next_check"], str):
            raise ValueError(f"Row triage is missing review text for {key}")
        if item["counterexample"] is not None and not isinstance(item["counterexample"], str):
            raise ValueError(f"Row triage counterexample is invalid for {key}")
        seen.add(key)
    if seen != set(expected):
        raise ValueError("Row triage identity set differs from input")
    return result


def execute(output, binary):
    output, binary = Path(output), Path(binary)
    manifest = json.loads((output / "manifest.json").read_text())
    phase = manifest["phase"]
    if tree_manifest(output / "baseline") != manifest["baseline_files"]:
        raise ValueError("Baseline changed before launch")
    if binary.is_symlink() or not binary.is_file():
        raise ValueError("Pinned regular Claude binary required")
    cmd = command(binary, output, phase)
    write_new(output / "command.json", encoded(cmd))
    write_new(output / "prompt.txt", prompt(output, phase))
    write_new(output / "schema.json", encoded(result_schema(phase)))
    env = dict(os.environ)
    env.update(CLAUDE_CODE_EFFORT_LEVEL="low", CLAUDE_CODE_SAFE_MODE="0",
               CLAUDE_CODE_FORK_SUBAGENT="0", CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS=("1" if manifest["phase"] == "gap-resolution" else "0"),
               CLAUDE_CODE_ENABLE_PROMPT_SUGGESTION="false")
    with (output / "prompt.txt").open() as stdin, (output / "stdout.json").open("x") as stdout, \
            (output / "stderr.log").open("x") as stderr:
        completed = subprocess.run(cmd, cwd=output / "working", stdin=stdin, stdout=stdout,
            stderr=stderr, text=True, env=env, timeout=7200, check=False)
    if completed.returncode:
        raise RuntimeError(f"Opus exited {completed.returncode}; evidence retained")
    envelope = json.loads((output / "stdout.json").read_text())
    result = validate_envelope(envelope, phase)
    if phase == "row-triage":
        validate_row_triage(result, output / "working/rows.json")
    write_new(output / "result.json", encoded(result))
    if tree_manifest(output / "baseline") != manifest["baseline_files"]:
        raise ValueError("Baseline changed during run")
    diff = subprocess.run(["diff", "-ruN", str(output / "baseline"), str(output / "working")],
                          text=True, capture_output=True, check=False)
    if diff.returncode not in (0, 1):
        raise RuntimeError("Unable to create proposal patch")
    write_new(output / "proposal.patch", diff.stdout)
    receipt = {
        "status": "unreviewed_proposal", "phase": phase,
        "observed_model": next(iter(envelope["modelUsage"])), "turns": envelope["num_turns"],
        "binary_sha256": digest(binary), "result_sha256": digest(output / "result.json"),
        "patch_sha256": digest(output / "proposal.patch"),
        "next_action": "Sub reviews and independently reruns every qualification gate.",
    }
    write_new(output / "receipt.json", encoded(receipt))
    (output / "INCOMPLETE").unlink()
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=sorted(PHASES), required=True)
    parser.add_argument("--claude", type=Path, default=CLAUDE)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    manifest = prepare(args.source, args.output, args.phase)
    print(encoded(execute(args.output, args.claude) if args.execute else manifest))


if __name__ == "__main__":
    main()
