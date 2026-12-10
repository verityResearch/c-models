import dataclasses
import importlib.util
import json
import pathlib
import sys

path = pathlib.Path('/home/user/Documents/claude_audit_training_speed.py')
spec = importlib.util.spec_from_file_location('claude_audit_workflow', path)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
prompt = '''Audit c-models validators at main 004553cbea3e859e8f873691f803b05483650e49.
Owner explicitly requests Fable HIGH effort for this review, overriding the ordinary low effort convention for this invocation only. Do not delegate.
Read-only audit: only inspect tracked source/tests/docs within /home/user/c-models. Do not inspect credentials, .env, .mail, untracked reference PDFs, datasets or personal files. Do not run commands, edit files, call external endpoints, compile C, launch training/generation or touch remote hosts.
Workflow: (1) map validator entrypoints and authority flow; (2) inspect for false admissions AND false rejections of valid samples, equally important; (3) actively try to refute each finding by tracing callers, invariants and tests; (4) return prioritized findings with concrete counterexamples, exact file/line evidence and a proposed isolated regression test. Distinguish confirmed static evidence from unexecuted hypotheses. Report coverage gaps. Avoid generic advice and do not claim tests ran.
Scope: english_meaning_pipeline/src/verification, src/generation/orchestrator.py and converter.py; strict_c_pipeline/src/verification, src/audit/auditor.py and conversion/admission consumers; gem_pipeline judge authority and reasoning-format consumers; relevant scripts admission contracts and tests. Follow actual source paths as necessary.
Current known unresolved defects: finite C perturbation invariance does not prove parameter independence; quoted metalinguistic injection false positives; signed negative-verdict retry/preference authority absent; lossless think-json-v1 converter is opt-in but training intentionally not yet enabled. Do not rediscover intentional unsupported-format rejection as a new bug. Default literal reasoning-tag loss remains known. Recent fixes enforce exact boolean success, consistent error/layer contracts, preserve exhaustion diagnostics, exclude infrastructure failures from preference harvesting, and count performed retry attempts. Find missed paths or regressions as well as genuinely new defects. Infrastructure failures are not proof of incorrect candidate answers. Preserve fail-closed sandbox and signature gates.
Return JSON with keys summary, findings, coverage_gaps. Findings contain title, severity, confidence, file, line, detail, evidence, fix, proposed_test. Clearly label unexecuted claims.
'''
print('Starting Fable high read-only validator audit at 004553cb', flush=True)
result = module.run_claude_prompt(
    label='fable-high-validator-audit', prompt=prompt, schema=module.FINDINGS_SCHEMA,
    repo=pathlib.Path('/home/user/c-models'), claude_bin='claude',
    model='fable', effort='high', timeout=1200,
    allowed_tools='Read,Grep,Glob',
    disallowed_tools='Bash,Write,Edit,NotebookEdit,Agent,Task,WebFetch,WebSearch',
)
out = pathlib.Path('/home/user/c-models/.logs/fable-high-validator-audit-004553cb.json')
out.write_text(json.dumps(dataclasses.asdict(result), indent=2) + '\n')
print(json.dumps(dataclasses.asdict(result), indent=2), flush=True)
sys.exit(0 if result.ok else 1)
