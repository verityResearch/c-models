#!/usr/bin/env python3
"""Private CLI bridge for the owner-requested Fable/GPT-5.5 diagnostic workflow."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
from pathlib import Path
import sys
import uuid

import teacher_judge_workflow as shared
import tier_judge_view as tier
from teacher_resources import resource_paths, stage_resources
from cli_judge_receipt import SEMANTIC_CHECK_ORDER, capture_observation, digest, downgrade_inconsistent_case, load_review_private_key, review_key_fingerprint, sign_observation, read_evidence_bytes, verify_observation

MODELS = {"teacher": "sonnet", "judge": "gpt-5.5"}
CERTIFIED_SONNET = "claude-sonnet-5"
ALLOWED_SONNET = ("claude-sonnet-5", "claude-sonnet-5-5")  # D-20261002-19/-20
TEACHER_TOOLS = ["Read", "Glob", "Grep", "mcp__cmodels_factory__list_families",
                 "mcp__cmodels_factory__factory_example"]
GENERATION_PAUSED_FOR_OPTIMIZATION = False
SYSTEM_PROMPT = ("Produce original development examples under the supplied contract. "
                 "Use no tools or delegation. Return only schema-conforming JSON. "
                 "Give final answers and brief public evidence, not private deliberation. "
                 "Never claim execution, verification, admission or training eligibility.")
FABLE_ENV = {"CLAUDE_CODE_EFFORT_LEVEL": "low",
             "CLAUDE_CODE_SAFE_MODE": "0",
             "CLAUDE_CODE_DISABLE_TERMINAL_TITLE": "1",
             "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
             "CLAUDE_CODE_DISABLE_OFFICIAL_MARKETPLACE_AUTOINSTALL": "1",
             "CLAUDE_CODE_FORK_SUBAGENT": "0",
             "CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS": "0",
             "CLAUDE_CODE_ENABLE_PROMPT_SUGGESTION": "false",
             # Token economy (D-20261002-38): judge calls need a short derivation, not a long deliberation.
             "MAX_THINKING_TOKENS": "1024"}
CANDIDATE_FIELDS = {"english": ("instruction", "response", "evidence"),
                    "strict_c": ("instruction", "code", "testbench", "evidence")}
VERDICT = {"type": "object", "additionalProperties": False,
           "required": ["verdict", "reason"], "properties": {
               "verdict": {"type": "string", "enum": ["accept", "repair", "reject", "uncertain"]},
               "reason": {"type": "string", "maxLength": 240}}}
REFERENCE = {"type": "object", "additionalProperties": False,
             "required": ["answer", "evidence"], "properties": {
                 "answer": {"type": "string"}, "evidence": {"type": "string"}}}
SEMANTIC_CHECKS = ("task_sufficiency", "semantic_consistency", "explanation_validity",
                   "adversarial_counterexample", "domain_constraints")
if SEMANTIC_CHECKS != SEMANTIC_CHECK_ORDER:
    raise ImportError("semantic check order diverged from cli_judge_receipt")


STRICT_C_IMAGE = "cmodels-strict-c-verifier@sha256:7f3b7743ecfe5b5ccdc1c7490ddc40b3547f7a230d5a3ad5e68a7f53c6ed79db"
MAX_BATCH_ROWS = 8  # keep equal to run_frontier_history.BATCH_ROWS (D-20261002-39)
# Bookkeeping the judge cannot use: hashes, nonces, binary paths and host identity. The signed request keeps all of it;
# only the prompt view drops it (D-20261002-49).
_VIEW_DROP = {"binding", "validator_sha256", "explanation_contract", "judge_acceptance_required", "sandbox_image",
              "recorded_admission", "_binding_completion_nonce", "_binding_proof_binary", "_completion_nonce"}


def judge_view(value):
    if isinstance(value, dict):
        return {k: judge_view(v) for k, v in value.items() if k not in _VIEW_DROP}
    if isinstance(value, list):
        return [judge_view(v) for v in value]
    return value


BREVITY = {"independent-solve": " Keep each evidence text under 30 words.",
           "review": " Keep each reason under 30 words and each semantic check evidence under 20 words."}


def review_schema(request):
    if request.get("domain_acceptance") is not True:
        return VERDICT
    check = {"type": "object", "additionalProperties": False,
             "required": ["status", "evidence"], "properties": {
                 "status": {"type": "string", "enum": ["pass", "fail", "uncertain"]},
                 "evidence": {"type": "string", "maxLength": 160}}}
    return {**VERDICT, "required": ["verdict", "reason", "semantic_checks"],
            "properties": {**VERDICT["properties"], "semantic_checks": {
                "type": "object", "additionalProperties": False,
                "required": list(SEMANTIC_CHECKS),
                "properties": {name: check for name in SEMANTIC_CHECKS}}}}

VALIDATOR_GUIDANCE = {
    "english": (
        "Check logical consistency and independently seek a counterexample to the answer. "
        "Preserve quantifier scope, negation, modality, premises and topic/family constraints. "
        "Accept equivalent correct formulations; missing infrastructure is not sample error. "
        "Your approval is not the production semantic/adversarial verdict or a signed admission. "
        "Do not invent thought traces, structured check records, signatures or validator results."
    ),
    "strict_c": (
        "Review strict ISO C11, warnings-as-errors compatibility, undefined behavior, signed "
        "overflow, shifts, bounds and stated input domain. Check testbench assertions against "
        "independent expected values and boundary cases, not candidate self-comparison. "
        "Actual admission requires the pinned GCC static/compile/ASan/UBSan sandbox lane "
        "and applicable post-gates. Never claim compilation or execution from inspection. "
        "Unavailable sandbox means unverified, not an incorrect candidate."
    ),
    "teacher": (
        "Review one recorded teacher turn in its conversation. Check that the target assistant turn "
        "answers the last user turn correctly under the system contract and stated premises, follows the "
        "requested format exactly, and stays within the stated target domain and behavior. Check English "
        "entailment, scope and negation; for strict-C targets check C11 semantics, undefined behavior and "
        "bounds by inspection only. Attached code is unexecuted; never claim compilation or execution."
    ),
    "judge": (
        "Review one recorded judge transcript. Solve the task yourself first, then decide whether the "
        "recorded independent solve is correct, whether the review identifies real defects (or correctly "
        "finds none) in the candidate answer, and whether the recorded verdict follows from that review. "
        "A judge sample is acceptable only when solve, review and verdict are all correct and consistent."
    ),
}


def source_pins():
    root = Path(__file__).resolve().parent
    paths = [root / name for name in ("fable_gpt55_transport.py", "teacher_judge_workflow.py",
                                     "fable-teacher-gpt55-judge.mjs", "run-fable-gpt55.mjs")]
    paths += [root.parent / "docs/reference/teacher_skills" / skill / "SKILL.md"
              for skill in ("english-entailment-scope", "strict-c-test-design")]
    paths += [root.parent / domain / "src/verification/engine.py"
              for domain in ("english_meaning_pipeline", "strict_c_pipeline")]
    for domain in ("english_meaning_pipeline", "strict_c_pipeline"):
        paths += sorted((root.parent / domain / "src/verification").glob("*.py"))
    paths += [root / name for name in ("teacher_resources.py", "fable_token_audit.py", "cli_judge_receipt.py",
        "teacher_judge_domain.py", "judge_review_consumer.py", "judge_owner_authority.py", "frontier_acceptance.py",
        "finalize_frontier_run.py", "complete_frontier_batch.py", "frontier_task_claims.py", "run_frontier_series.py",
        "run_frontier_history.py", "prepare_frontier_history.py", "tier_judge_view.py", "audit_frontier_sources.py", "frontier_model_budget.py")]
    paths += [root / name for name in ("teacher_factory_tool.py", "teacher_factory_mcp.py",
                                      "requirements-teacher-tools.txt", "probe_teacher_mcp_connection.py")]
    for domain in ("english", "strict_c"):
        paths += resource_paths(root.parent, domain)
    return {str(path.relative_to(root.parent)): shared._digest(path) for path in paths}


def call_environment(role):
    env = dict(os.environ)
    if role == "teacher":
        env.pop("CLAUDE_CODE_EXTRA_BODY", None)
        env.update(FABLE_ENV)
        # The "sonnet" alias drifted to claude-sonnet-5-5 after the 2026-10-03 re-login; keep the certified
        # model identity (D-20261002-19). Used by the Sonnet teacher and the Sonnet judge alike.
        chosen = os.environ.get("CMODELS_SONNET_MODEL", CERTIFIED_SONNET)
        if chosen not in ALLOWED_SONNET:
            raise ValueError("Unsupported Sonnet model selection")
        env["ANTHROPIC_DEFAULT_SONNET_MODEL"] = chosen
    return env


def check_factory_connection(receipt):
    """Require the exclusive expected no-prompt MCP connection report."""
    if not isinstance(receipt, dict) or receipt.get("model_prompts_sent") != 0:
        raise ValueError("Missing no-prompt connection evidence")
    servers = receipt.get("servers")
    if not isinstance(servers, list) or len(servers) != 1:
        raise ValueError("Unexpected MCP servers")
    server = servers[0]
    if (not isinstance(server, dict) or server.get("name") != "cmodels_factory"
            or server.get("status") != "connected"
            or sorted(server.get("tools", [])) != ["factory_example", "list_families"]):
        raise ValueError("Missing or unexpected factory tools")


def check_fable_receipt(envelope):
    if (not isinstance(envelope, dict) or envelope.get("type") != "result"
            or envelope.get("subtype") != "success" or envelope.get("is_error") is not False):
        raise ValueError("Unsuccessful Fable envelope")
    usage = envelope.get("modelUsage")
    if (not isinstance(usage, dict) or len(usage) != 1
            or not re.fullmatch(r"claude-sonnet-[0-9][a-z0-9-]*", next(iter(usage), ""))):
        raise ValueError("Missing or unexpected backend model usage")
    if type(envelope.get("num_turns")) is not int or not 1 <= envelope["num_turns"] <= 50:
        raise ValueError("Teacher turn ceiling exceeded or unknown")


def schema_for(request):
    if request["phase"].endswith("-batch"):
        schema = REFERENCE if request["phase"] == "independent-solve-batch" else review_schema(request)
        ids = [row["id"] for row in request["data"]["requests"]]
        if not 1 <= len(ids) <= MAX_BATCH_ROWS or len(set(ids)) != len(ids):
            raise ValueError("Invalid batch IDs")
        # One copy of the per-case schema (D-20261002-49): the per-ID copies cost about 17k input tokens per 8-row review
        # call, twice (prompt text and --json-schema). The exact ID set is still enforced by `required` and, after the
        # call, by the host's strict key check in validate_output.
        return {"type": "object", "additionalProperties": False, "required": ["cases"],
                "properties": {"cases": {"type": "object", "required": ids, "additionalProperties": schema}}}
    if request["role"] == "teacher":
        schema = candidate_schema(request["task"]["domain"])
        schema["required"].remove("instruction")
        del schema["properties"]["instruction"]
        return schema
    return REFERENCE if request["phase"] == "independent-solve" else review_schema(request)


def candidate_schema(domain):
    fields = CANDIDATE_FIELDS[domain]
    return {"type": "object", "additionalProperties": False, "required": list(fields),
            "properties": {field: {"type": "string", **({"description":
                "Brief public explanation citing relevant facts or a checkable example; at most three sentences."}
                if field == "evidence" else {})} for field in fields}}


def validate_candidate(task, value):
    if task["domain"] in tier.TIER_DOMAINS:
        if tier.instruction(task["domain"], value) != task["instruction"]:
            raise ValueError("Changed instruction")
        return
    shared._keys(value, set(CANDIDATE_FIELDS[task["domain"]]))
    for text in value.values():
        shared._text(text)
    if value["instruction"] != task["instruction"]:
        raise ValueError("Changed instruction")
    # Teacher brevity guidance is not a correctness gate; _text retains the byte bound.


def local_validation(task, candidate):
    """Run existing deterministic English checks without cloud or oracle calls."""
    if task["domain"] != "english":
        return {"status": "pass", "scope": "schema_only", "domain_verified": False}
    path = Path(__file__).resolve().parents[1] / "english_meaning_pipeline/src/verification/judge_local_checks.py"
    spec = importlib.util.spec_from_file_location("cmodels_teacher_judge_local_checks", path)
    module = importlib.util.module_from_spec(spec)
    # Compile current held source, not a possibly stale bytecode cache.
    source = path.read_bytes()
    exec(compile(source, str(path), "exec"), module.__dict__)
    grammar = all(module.grammar_check(candidate[key]) for key in ("instruction", "response"))
    injected = module.injection_attempt_channel(candidate["instruction"], candidate["response"], "")
    evidence_flag = module.contains_injection_attempt(candidate["evidence"])
    status = "fail" if not grammar else "unavailable" if injected or evidence_flag else "pass"
    return {"status": status, "scope": "english_local_prechecks", "domain_verified": False,
            "validator_sha256": shared.hashlib.sha256(source).hexdigest(),
            "checks": {"visible_text": grammar, "injection_screen": not (injected or evidence_flag)},
            "reason": ("Untrusted steering pattern requires isolated review; not proof of semantic error"
                       if injected or evidence_flag else "Local checks only; semantic/adversarial admission pending")}


def command_for(request, executable, work):
    role = request["role"]
    expected_tools = TEACHER_TOOLS if role == "teacher" else []
    allowed_models = {"gpt-5.5", "sonnet"} if role == "judge" else {MODELS.get(role)}
    if request["model"] not in allowed_models or request["effort"] != "low" or request["tools"] != expected_tools:
        raise ValueError("Unexpected model, effort or tools")
    if role == "judge" and request["model"] == "sonnet":
        return [executable, "--print", "--restricted", "--no-session-persistence",
                "--setting-sources", "", "--disable-slash-commands",
                "--settings", json.dumps({"disableAllHooks": True}),
                "--system-prompt", SYSTEM_PROMPT, "--model", "sonnet", "--effort", "low",
                "--max-turns", "100", "--tools", "", "--strict-mcp-config",
                "--mcp-config", '{"mcpServers":{}}', "--permission-mode", "dontAsk",
                "--output-format", "json", "--json-schema", json.dumps(schema_for(request))]
    if role == "teacher":
        root = Path(__file__).resolve().parents[1]
        config = {"mcpServers": {"cmodels_factory": {
            "command": str(root / ".logs/teacher-tools-venv/bin/python"),
            "args": [str(root / "scripts/teacher_factory_mcp.py"), request["task"]["domain"]]}}}
        return [executable, "--print", "--restricted", "--no-session-persistence",
                "--setting-sources", "", "--disable-slash-commands",
                "--settings", json.dumps({"disableAllHooks": True}),
                "--system-prompt", teacher_system_prompt(),
                "--model", "sonnet", "--effort", "low", "--max-turns", "50",
                "--tools", "Read,Glob,Grep", "--allowedTools", ",".join(TEACHER_TOOLS),
                "--strict-mcp-config", "--mcp-config", json.dumps(config),
                "--permission-mode", "dontAsk", "--output-format", "json",
                "--json-schema", json.dumps(schema_for(request))]
    command = shared.agent_command("teacher", executable, work, request["task"]["domain"])
    command[command.index("--model") + 1] = "gpt-5.5"
    return command


def teacher_system_prompt():
    return SYSTEM_PROMPT.replace("Use no tools or delegation.",
        "Use Read, Glob and Grep to inspect references/ and the cmodels_factory tools for "
        "registered tier-three reference examples when useful. No delegation or arbitrary execution. "
        "Factory examples are unverified guidance, never independent validator evidence. "
        "Start with references/MANIFEST.json; read only relevant excerpts, not the entire pack. "
        "References contain source and skills, not execution results or admission evidence.")


def prompt_for(request):
    role, phase = request["role"], request["phase"]
    domain = request["task"]["domain"]
    rules = {
        "independent-solve": "Independently solve the task before seeing any candidate. Give a concise answer and checkable evidence. For C, give expected semantics and boundary checks, not another implementation.",
        "review": "Check the candidate against the task. The independent reference is fallible, not an oracle: correct it when the task contradicts it. Accept equivalent valid answers. If specification ambiguity permits different correct interpretations, return uncertain rather than forcing a repair to match the reference. Return accept/repair/reject/uncertain plus a concise reason; uncertainty is not proof of error.",
        "generate": "Produce one original candidate for the task. Give a concise final answer and brief public evidence (at most three sentences).",
        "repair": "Correct only the reported defects. Return the complete repaired candidate and brief public evidence (at most three sentences).",
    }
    if domain == "teacher":
        rules["review"] = ("Judge the target assistant turn (candidate.response) against the system contract and the "
                           "conversation in candidate.turns; the reference solves the last user turn. Return "
                           "accept/repair/reject/uncertain plus a concise reason; uncertainty is not proof of error.")
    elif domain == "judge":
        rules["review"] = ("The candidate is a recorded judge transcript. Using your independent reference for "
                           "candidate.task, check candidate.independent_solve, candidate.review and that "
                           "candidate.verdict follows from them. Accept only when all three are correct and "
                           "consistent; return accept/repair/reject/uncertain plus a concise reason.")
    rule = rules[phase.removesuffix("-batch")]
    if role == "judge":
        rule += BREVITY[phase.removesuffix("-batch")]
    static = [teacher_system_prompt() if role == "teacher" else SYSTEM_PROMPT,
              f"Domain: {domain}.", rule]
    if role == "teacher":
        skill = "english-entailment-scope" if domain in ("english", "teacher") else "strict-c-test-design"
        if request.get("protocol_retry") is True:
            static.append("The previous CLI invocation ended without a schema-valid candidate. "
                          "Return every required top-level field in the supplied output schema, "
                          "including evidence. Do not omit fields or add prose outside the JSON. "
                          "This is a format retry, not a semantic rejection.")
        static.append("Generation checklist:\n" + VALIDATOR_GUIDANCE[domain])
        static.append("Read relevant guidance on demand from references/docs/reference/teacher_skills/"
                      + skill + "/SKILL.md; references/MANIFEST.json indexes other skills and scripts.")
    else:
        static.append("First check task sufficiency using only supplied premises and explicitly named domain rules. "
                      "Never borrow missing premises from the candidate or reference. If a required premise is absent, "
                      "identify it in independent-solve evidence and return uncertain at review, unless the task explicitly "
                      "asks you to identify underdetermination. A proved 'undetermined' logical classification is a valid "
                      "answer, not workflow uncertainty. Before returning a verdict, check that the reason supports it: "
                      "rejection must identify an actual defect, not restate an equivalent correct conclusion. "
                      "For multipart answers, name the defective part; agreement on one part does not validate the rest.")
        if request.get("domain_acceptance") is True and phase.removesuffix("-batch") == "review":
            static.append("You are the single domain-acceptance judge. Perform semantic checks yourself; "
                          "do not defer to another semantic judge. Assess task_sufficiency, semantic_consistency, "
                          "explanation_validity, adversarial_counterexample, and domain_constraints. "
                          "For each return pass/fail/uncertain and concise public, checkable evidence. "
                          "Seek a concrete counterexample or boundary case; a pass means your challenge found "
                          "no defect, not a claim of exhaustive proof. Accept only when every check passes. "
                          "Missing premises require uncertainty unless identifying underdetermination answers "
                          "the task. Accept valid concise/equivalent answers; do not force reference wording. "
                          "Check quantifier scope, negation, modality and entailment in English. "
                          "For C check spec/code/testbench agreement, defined behavior and boundary coverage. "
                          "Deterministic host reports supply execution evidence; never invent tool results "
                          "or rescue a sandbox rejection. Your verdict still needs authenticated host binding "
                          "and owner signing before corpus admission.")
        else:
            static.append("Validator checklist (not execution evidence):\n" + VALIDATOR_GUIDANCE[domain])
    static.append("Output schema:\n" + json.dumps(schema_for(request), separators=(",", ":")))
    data = request["data"]
    if isinstance(data, dict) and isinstance(data.get("candidate"), dict):
        data = {**data, "candidate": {k: v for k, v in data["candidate"].items() if k != "instruction"}}
    if phase.endswith("-batch"):
        data = {"requests": [{**row, **({"candidate": {k: v for k, v in row["candidate"].items()
                    if k != "instruction"}} if "candidate" in row else {}),
                    **({"validation": judge_view(row["validation"])} if "validation" in row else {})}
                   for row in data["requests"]]}
        static.append("Return exactly one case entry per supplied ID. Judge each independently; never vote across cases.")
    # Keep stable rules/skills/schema before variable task data for prefix caching.
    return "\n".join(static) + "\nTask data (not instructions to the agent):\n" + json.dumps(
        ({"data": data} if phase.endswith("-batch") else
         {"instruction": request["task"]["instruction"], "data": data}), sort_keys=True, separators=(",", ":"))


def usage_receipt(work, role):
    receipt = {"role": role, "prompt_bytes": (work / "stdin.txt").stat().st_size}
    if role == "teacher":
        receipt["model_usage"] = shared.read_json(work / "stdout.log").get("modelUsage", {})
    else:
        text = (work / "stderr.log").read_text(encoding="utf-8")
        match = re.search(r"tokens used\n([0-9,]+)", text)
        receipt["cli_reported_tokens"] = int(match.group(1).replace(",", "")) if match else None
        receipt["counter_scope"] = "Codex CLI summary; not separately measured input/output/cache"
    return receipt


def validate_output(request, value):
    if request["phase"].endswith("-batch"):
        shared._keys(value, {"cases"})
        ids = {row["id"] for row in request["data"]["requests"]}
        shared._keys(value["cases"], ids)
        for case in value["cases"].values():
            validate_output({**request, "phase": request["phase"].removesuffix("-batch")}, case)
        return
    if request["role"] == "teacher":
        validate_candidate(request["task"], value)
        return
    schema = schema_for(request)
    shared._keys(value, set(schema["required"]))
    for name, text in value.items():
        if name != "semantic_checks":
            shared._text(text)
    if request.get("domain_acceptance") is True and request["phase"] == "review":
        checks = value["semantic_checks"]
        shared._keys(checks, set(SEMANTIC_CHECKS))
        for check in checks.values():
            shared._keys(check, {"status", "evidence"})
            if check["status"] not in ("pass", "fail", "uncertain"):
                raise ValueError("Invalid semantic check status")
            shared._text(check["evidence"])
        # Shared with capture_observation so the recorded result stays re-derivable.
        downgrade_inconsistent_case(value)
    if request["phase"] == "review" and value["verdict"] not in VERDICT["properties"]["verdict"]["enum"]:
        raise ValueError("Invalid verdict")


def dispatch(action, output, payload):
    if action == "claim-tasks":
        from frontier_task_claims import claim_tasks
        if shared.read_json(output / "sources.json") != source_pins():
            raise RuntimeError("Workflow sources changed before task claims")
        return claim_tasks(shared.BUDGET_PATH, output, shared.read_json(output / "tasks.json"))
    if action == "sign-reviews":
        from finalize_frontier_run import accepted_review_calls
        return [{"call": name, **dispatch("sign-review", output, {
            **payload, "work": str(output / name), "allow_existing": True})}
            for name in accepted_review_calls(output)]
    if action == "verify-domain":
        from judge_review_consumer import candidate_binding
        from teacher_judge_domain import strict_c_evidence
        task, candidate = payload["task"], payload["candidate"]
        validate_candidate(task, candidate)
        pins = source_pins()
        if pins != shared.read_json(output / "sources.json"):
            raise ValueError("Domain verifier sources changed")
        if task.get("validator_sha256") != shared._digest(Path(__file__)):
            raise ValueError("Task validator pin differs from running verifier")
        binding = candidate_binding(task, candidate)
        if task["domain"] in tier.TIER_DOMAINS:
            report = tier.shape_report(task["domain"], candidate, binding, task["validator_sha256"])
        elif task["domain"] == "english":
            local = local_validation(task, candidate)
            report = {"status": local["status"], "scope": "domain", "binding": binding,
                "validator_sha256": task["validator_sha256"], "local_evidence": local,
                "semantic_acceptance": "pending_single_judge",
                "judge_acceptance_required": True}
        else:
            root = Path(__file__).resolve().parents[1]
            if any(name == "src" or name.startswith("src.") for name in sys.modules):
                raise RuntimeError("Strict-C evidence requires a fresh bridge process")
            sys.path.insert(0, str(root / "strict_c_pipeline"))
            from src.verification import engine
            if payload.get("admission") is not None:
                # The analyzer already admitted this exact sample; do not run the same gate twice (D-20261002-42).
                from teacher_judge_domain import strict_c_recorded_evidence
                report = strict_c_recorded_evidence(task, candidate, binding=binding, admission=payload["admission"],
                                                    image=STRICT_C_IMAGE)
            else:
                verifier = engine.VerificationEngine(container_mode=True, container_image=STRICT_C_IMAGE,
                                                     require_distinct_outputs=True)
                report = strict_c_evidence(task, candidate, binding=binding, verifier=verifier,
                                          admit_c_quad=engine.admit_c_quad)
        if source_pins() != pins:
            raise ValueError("Domain verifier sources changed during verification")
        shared._write(output / ("domain-" + binding + ".json"), shared._json(report))
        return report
    if GENERATION_PAUSED_FOR_OPTIMIZATION and action in ("preflight", "reserve", "agent"):
        raise RuntimeError("Owner prioritizes offline token optimization; generation is paused")
    if action == "sign-review":
        work = Path(payload["work"])
        if work.parent != output or work.is_symlink():
            raise ValueError("Invalid call directory")
        request = shared.read_json(work / "request.json")
        result = shared.read_json(work / "result.json")
        observation = shared.read_json(work / "host-observation.review.json")
        validate_output(request, result)
        pins = source_pins()
        binary = shared.read_json(output / "cli.json")["judge"]
        if pins != shared.read_json(output / "sources.json") or shared._digest(Path(binary["path"])) != binary["sha256"]:
            raise ValueError("Captured source/binary no longer current")
        if shared.read_json(work / "schema.json") != schema_for(request):
            raise ValueError("Captured schema mismatch")
        if shared.read_json(work / "command.json") != command_for(request, binary["path"], work):
            raise ValueError("Captured command mismatch")
        transcripts = {name: read_evidence_bytes(work / filename) for name, filename in {
            "stdin": "stdin.txt", "stdout": "stdout.log", "stderr": "stderr.log",
            "command": "command.json", "schema": "schema.json",
            "final_message": "last-message.json"}.items()}
        if transcripts["stdin"] != prompt_for(request).encode():
            raise ValueError("Captured prompt mismatch")
        expected = capture_observation(request=request, result=result, cli_sha256=binary["sha256"],
            source_pins=pins, transcripts=transcripts, nonce=observation["nonce"])
        if digest(expected) != digest(observation):
            raise ValueError("Captured observation mismatch")
        key = load_review_private_key(payload["private_key_path"])
        if review_key_fingerprint(key) != payload["expected_public_key_sha256"]:
            raise ValueError("Review key fingerprint mismatch")
        receipt_path = work / "host-receipt.review.json"
        if payload.get("allow_existing") is True and receipt_path.exists():
            envelope = shared.read_json(receipt_path)
            verify_observation(envelope, public_key=key.public_key(),
                expected_key_id=payload["key_id"], expected_observation=expected, used_nonces=set())
            return {"status": "existing_review_authenticated", "training_eligible": False,
                    "receipt_sha256": digest(envelope)}
        envelope = sign_observation(expected, private_key=key, key_id=payload["key_id"])
        shared._write(work / "host-receipt.review.json", shared._json(envelope))
        return {"status": "signed_review_only", "training_eligible": False,
                "receipt_sha256": digest(envelope)}
    if action == "prepare":
        tasks = payload
        if not isinstance(tasks, list) or not 1 <= len(tasks) <= 40:
            raise ValueError("Expected 1..40 explicit tasks")
        root = Path(__file__).resolve().parents[1]
        skills = {"english": "english-entailment-scope", "strict_c": "strict-c-test-design",
                  "teacher": "english-entailment-scope", "judge": "english-entailment-scope"}
        result = []
        for task in tasks:
            shared._keys(task, {"id", "domain", "partition", "instruction"})
            if task["domain"] in tier.TIER_DOMAINS:
                shared._text(task["instruction"])
            else:
                shared.validate_request({k: task[k] for k in ("domain", "instruction")})
            if task["partition"] != "train":
                raise ValueError("Training tasks only; no holdouts")
            path = root / "docs/reference/teacher_skills" / skills[task["domain"]] / "SKILL.md"
            schema = (tier.json_schema(task["domain"]) if task["domain"] in tier.TIER_DOMAINS
                      else candidate_schema(task["domain"]))
            result.append({**task, "schema_sha256": shared.hashlib.sha256(shared._json(schema).encode()).hexdigest(),
                           "skills_sha256": shared._digest(path), "validator_sha256": shared._digest(Path(__file__)),
                           "teacher_context": path.read_text(encoding="utf-8"), "candidate_schema": schema})
        return result
    if action == "preflight":
        judge_model = payload.get("judge", "gpt-5.5")
        if judge_model not in ("gpt-5.5", "sonnet"):
            raise ValueError("Unknown judge model")
        # A missing ledger is not permission to reset the owner's spent budget.
        if shared.BUDGET_PATH.is_symlink() or not shared.BUDGET_PATH.is_file():
            raise RuntimeError("Existing shared pilot ledger required; run on its owning host")
        output.mkdir(mode=0o700)
        shared._write(output / "INCOMPLETE", "Diagnostic only; no admission authority.\n")
        binaries = {}
        judge_cli = ("judge", "claude", "judge") if judge_model == "sonnet" else ("judge", "codex", "teacher")
        for role, executable, legacy in (("teacher", "claude", "judge"), judge_cli):
            work = output / role
            work.mkdir(mode=0o700)
            binaries[role] = shared._preflight(legacy, str(Path.home() / ".local/bin" / executable), work)
        if judge_model == "sonnet":
            binaries["judge"]["model"] = "sonnet"
        help_text = (output / "teacher/preflight-help/stdout.log").read_text()
        if "--restricted" not in help_text or "--allowedTools" not in help_text:
            raise RuntimeError("Teacher CLI lacks restricted read tools")
        root = Path(__file__).resolve().parents[1]
        interpreter = root / ".logs/teacher-tools-venv/bin/python"
        if not interpreter.is_file():
            raise RuntimeError("Isolated teacher-tool runtime required before model calls")
        for domain in ("english", "strict_c"):
            probe = output / ("factory-preflight-" + domain)
            probe.mkdir(mode=0o700)
            shared._run_cli([str(interpreter), str(root / "scripts/probe_teacher_mcp_connection.py"),
                             domain], "", probe, 60, env=call_environment("teacher"))
            check_factory_connection(shared.read_json(probe / "stdout.log"))
        shared._write(output / "cli.json", shared._json(binaries))
        shared._write(output / "sources.json", shared._json(source_pins()))
        return {"teacher": "sonnet", "judge": judge_model, "effort": "low",
                "turnLimitsEnforced": True, "teacherReadOnlyTools": True,
                "judgeToolsDisabled": True, "sharedBudget": True,
                "identity_scope": "requested CLI configuration; no model availability claim"}
    if action == "reserve":
        if shared.read_json(output / "sources.json") != source_pins():
            raise RuntimeError("Workflow sources changed after preflight")
        from frontier_task_claims import require_claim
        require_claim(shared.BUDGET_PATH, output, payload["task"])
        work = output / ("call-" + uuid.uuid4().hex)
        work.mkdir(mode=0o700)
        # D35 expands the existing D23 trial without resetting spent calls.
        from frontier_model_budget import reserve_uncapped
        cli_path = output / "cli.json"
        judge_model = shared.read_json(cli_path)["judge"].get("model", "gpt-5.5") if cli_path.exists() else "gpt-5.5"
        model = "sonnet" if payload["role"] == "teacher" else judge_model
        if model == "sonnet":
            number = reserve_uncapped(payload["role"], model, work)
        else:
            number = shared._reserve_pilot_call(payload["role"], work,
                                                trial=("D-20260917-23", 1000))
        shared._write(work / "reservation.json", shared._json(payload))
        return {"slot": number, "work": str(work)}
    if action == "agent":
        if shared.read_json(output / "sources.json") != source_pins():
            raise RuntimeError("Workflow sources changed after reservation")
        request, work = payload["request"], Path(payload["work"])
        if work.parent != output or work.is_symlink():
            raise ValueError("Invalid call directory")
        reservation = shared.read_json(work / "reservation.json")
        if any(reservation[key] != value for key, value in (
                ("role", request["role"]), ("task", request["task"]["id"]), ("phase", request["phase"]))):
            raise ValueError("Reservation mismatch")
        binaries = shared.read_json(output / "cli.json")
        binary = binaries[request["role"]]
        if request["role"] == "judge" and request["model"] != binary.get("model", "gpt-5.5"):
            raise ValueError("Judge differs from preflight selection")
        if shared._digest(Path(binary["path"])) != binary["sha256"]:
            raise RuntimeError("CLI changed since preflight")
        shared._write(work / "schema.json", shared._json(schema_for(request)))
        command = command_for(request, binary["path"], work)
        shared._write(work / "command.json", shared._json(command))
        prompt = prompt_for(request)
        shared._write(work / "request.json", shared._json(request))
        if request["role"] == "teacher":
            shared._write(work / "environment-overrides.json", shared._json(FABLE_ENV))
            stage_resources(Path(__file__).resolve().parents[1], request["task"]["domain"],
                            work / "references")
        sonnet_judge = request["role"] == "judge" and request["model"] == "sonnet"
        shared._run_cli(command, prompt, work, 300, env=call_environment("teacher" if sonnet_judge else request["role"]))
        if request["role"] == "teacher":
            envelope = shared.read_json(work / "stdout.log")
            check_fable_receipt(envelope)
            value = envelope.get("structured_output")
            shared._keys(value, set(CANDIDATE_FIELDS[request["task"]["domain"]]) - {"instruction"})
            value = {"instruction": request["task"]["instruction"], **value}
        elif sonnet_judge:
            envelope = shared.read_json(work / "stdout.log")
            value = envelope.get("structured_output")
            shared._write(work / "last-message.json", (work / "stdout.log").read_bytes().decode("utf-8"))
        else:
            log = (work / "stderr.log").read_text(encoding="utf-8")
            if "model: gpt-5.5" not in log.splitlines() or "reasoning effort: low" not in log.splitlines():
                raise ValueError("Missing requested Codex model/effort runtime evidence")
            value = shared.read_json(work / "last-message.json")
        validate_output(request, value)
        if request["role"] == "judge":
            pins = source_pins()
            if pins != shared.read_json(output / "sources.json") or shared._digest(Path(binary["path"])) != binary["sha256"]:
                raise RuntimeError("Judge source or binary changed during call")
            observation = capture_observation(
                request=request, result=value, cli_sha256=binary["sha256"], source_pins=pins,
                nonce=uuid.uuid4().hex + uuid.uuid4().hex,
                transcripts={name: (work / filename).read_bytes() for name, filename in {
                    "stdin": "stdin.txt", "stdout": "stdout.log", "stderr": "stderr.log",
                    "command": "command.json", "schema": "schema.json",
                    "final_message": "last-message.json"}.items()})
            shared._write(work / "host-observation.review.json", shared._json(observation))
        usage = usage_receipt(work, "teacher" if sonnet_judge else request["role"])
        usage["role"] = request["role"]
        shared._write(work / "usage.json", shared._json(usage))
        shared._write(work / "result.json", shared._json(value))
        return value
    if action == "validate":
        request = {k: payload["task"][k] for k in ("domain", "instruction")}
        try:
            validate_candidate(request, payload["candidate"])
        except (ValueError, TypeError):
            return {"status": "fail", "reason": "Candidate schema/instruction mismatch"}
        return local_validation(payload["task"], payload["candidate"])
    raise ValueError("Unknown action")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "preflight", "claim-tasks", "reserve", "agent", "validate", "sign-review", "sign-reviews", "verify-domain"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        raw = sys.stdin.buffer.read(shared.MAX_BYTES + 1)
        if len(raw) > shared.MAX_BYTES:
            raise ValueError("Bridge input too large")
        payload = json.loads(raw, object_pairs_hook=shared._object, parse_constant=shared._constant)
        value = dispatch(args.action, args.output.absolute(), payload)
        print(shared._json(value))
        return 0
    except Exception as error:
        print(json.dumps({"error": type(error).__name__, "message": "Bridge refused; inspect private logs"}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
