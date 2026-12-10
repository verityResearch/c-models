#!/usr/bin/env node
import { spawn, spawnSync } from 'node:child_process'
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

export const meta = {
  name: 'validation-methods-audit',
  description: 'Extreme-detail per-method audit of the c-models sample-VALIDATION layer using Codex exec agents',
  phases: [
    { title: 'Find', detail: '10 method-cluster finders: deep-trace every named method, execute probes, log per-method sanity-check + outcome' },
    { title: 'Verify', detail: '3-vote adversarial per finding vs HEAD' },
    { title: 'Completeness', detail: 'critic checks every inventory method got a logged sanity-check' },
    { title: 'Synthesize', detail: 'per-method PASS/FAIL verdict table + net-new findings + admit-set soundness verdict' },
  ],
}

function repoRoot() {
  if (process.env.CODEX_AUDIT_REPO) return process.env.CODEX_AUDIT_REPO
  const found = spawnSync('git', ['rev-parse', '--show-toplevel'], {
    cwd: process.cwd(),
    encoding: 'utf8',
  })
  if (found.status === 0 && found.stdout.trim()) return found.stdout.trim()
  return process.cwd()
}

const REPO = repoRoot()
const E = 'strict_c_pipeline/src/verification/engine.py'
const MAX_VERIFY = 60
const envTimeout = Number(process.env.CODEX_AUDIT_TIMEOUT_MS)
const DEFAULT_TIMEOUT_MS = Number.isFinite(envTimeout) && envTimeout > 0 ? envTimeout : 3600000

const FOUT = {
  type: 'object',
  additionalProperties: false,
  properties: {
    methods: {
      type: 'array',
      items: {
        type: 'object',
        additionalProperties: false,
        properties: {
          name: { type: 'string' },
          check: { type: 'string' },
          outcome: { type: 'string', enum: ['PASS', 'FAIL', 'UNSAFE'] },
        },
        required: ['name', 'check', 'outcome'],
      },
    },
    findings: {
      type: 'array',
      items: {
        type: 'object',
        additionalProperties: false,
        properties: {
          id: { type: 'string' },
          severity: { type: 'string', enum: ['CRITICAL', 'HIGH', 'MEDIUM', 'LOW', 'INFO'] },
          file: { type: 'string' },
          function: { type: 'string' },
          line: { type: 'string' },
          claim: { type: 'string' },
          executed_evidence: { type: 'string' },
        },
        required: ['id', 'severity', 'file', 'function', 'line', 'claim', 'executed_evidence'],
      },
    },
  },
  required: ['methods', 'findings'],
}

const VERDICT = {
  type: 'object',
  additionalProperties: false,
  properties: {
    real: { type: 'boolean' },
    disposition: {
      type: 'string',
      enum: ['NET_NEW', 'ALREADY_FIXED_AT_HEAD', 'REFUTED_NOT_REAL', 'NON_SOUNDNESS_DOWNSTREAM_BOUNDED'],
    },
    reason: { type: 'string' },
  },
  required: ['real', 'disposition', 'reason'],
}

const CLUSTERS = [
  { k: 'admit-spine', p: `${E} -- the admission decision. Deep-trace EACH: admit_c_quad(886-1042: enumerate EVERY admitted:True exit + the full gate order oracle->adequacy->discrimination(rdo split)->inadequate->reasoning->F6; S1 floor unprobeable_target both rdo paths), verify_reasoning(368), _has_explicit_domain_narrowing(789), _forced_edge_targets(796), _forced_edge_overflow_check(825 -- tier-a/b routing + the judge dispatch H2 gate), reasoning_to_text(350). Hunt any path to admitted:True skipping a gate, or an inadequate=False that should be True.` },
  { k: 'verify-c-code', p: `${E} -- verify_c_code(1974-2216, the 4-layer oracle): trace L0 _run_quick_compile(1356) / L1 _run_static_analysis(1385) / strict compile / L3 execute; which layer failures short-circuit vs continue; the final all()/missing_required; timeouts. + _gcc_run(1477), _compile_container(1450), _run_quick_compile, _run_static_analysis. Any failure not blocking success? any unguarded subprocess?` },
  { k: 'discrimination', p: `${E} -- discrimination probe: verify_testbench_discriminates(1889-1972), _testbench_constants(472 -- execute int('017',0)/'0xFF'/'-5'), _distinct_expected_outputs(582), _const_stubs(673), _noop_stubs(709), _is_poisonable_return(652), _is_integral_scalar(610), _disables_runtime_asserts(634), _called_in_executable(547), _param_names(455), _param_type_strs(619). unprobeable_target on all-stub-fail? octal/hex/negative literal handling? poisonable-return classifier soundness?` },
  { k: 'collapse-trap', p: `${E} -- candidate-output collapse-trap: verify_testbench_discriminates_trap(1844-1887), _collapse_trap_passes(1695), _trap_targets(1671), _function_output_varies(1756), _checked_user_types(1824), _code_prototypes(1657). --wrap ld semantics with recursion; nullary-arity verdict soundness; param-ignoring detection; the empty-protos inconclusive-but-not-unprobeable residual (does it admit-on-trust?).` },
  { k: 'harness-types', p: `${E} -- testbench harness + type-sharing: verify_testbench_adequacy(740-761 fn-pointer-call evasion), _harness_src(259), _extract_code_type_defs(190 -- struct/enum/typedef extraction + fail-closed backstops), _rename_tb_main(116 static/inline/long int main), _strip_balanced_call(161), _extract_prototypes(437), extract_signatures(416), _defined_function_names(406), blank_noncode(69), _defines_main(65), _resolve_gcc(19), _strip_comments_and_strings(55). type-injection collision ladder; rename ABI gate.` },
  { k: 'f6', p: `strict_c_pipeline/src/verification/forced_edge_audit.py -- FULL (RECENTLY fixed: _probe now honors rc 134/-6 SIGABRT -- verify that fix is complete + correct; then hunt further). _probe, _run_probe_binary(container+host paths), _gen_inputs, _AMP/_SQRT_MAX(execute 46341 arithmetic), array path + RESULT_OVERFLOW_BOUNDARIES SSOT, _ubsan_runtime_error(execute forge tests), _read_ubsan_logs, _capped_communicate, forced_edge_audit(top). Any remaining container/host admit-fail-open? the log_path readback race?` },
  { k: 'spec-judge', p: `strict_c_pipeline/src/verification/spec_evidence_judge.py -- FULL. judge_spec_evidence (count ALL return paths -- exactly one admit, H1+H3 gated?), _normalize_url (RECENTLY fixed default-port -- verify), the F2 injection pre-filter over f6_findings, H1 env-parse, cross-component prompt_safety import. Any accidental admit / fail-open?` },
  { k: 'reward-kill-triage', p: `strict_c_pipeline/src/verification/{reward.py, mutation_kill_rate.py, triage.py}. reward.py: tier monotonicity (execute T0 density range) + F6 parity with admit_c_quad + infrastructure_timeout guard. mutation_kill_rate.py: the trap/mutator kill-rate computation soundness, trap_inconclusive/attempts accounting, any mutator that mislabels. triage.py: failure classification -- any misclassification that flips a reject to admit?` },
  { k: 'english', p: `english_meaning_pipeline/src/verification/{engine.py, thought_gate.py, adversarial.py, prompt_safety.py}. verify_english_response layer ordering + all(...if v is not None) None-vs-False; _judge_thought floor/gold (rule_used never vetoes); coerce_bool(execute NaN/None/""/"false"/0.999/-1); thought_gate _LOGIC_CITATION; _INJECTION_RE + fence + NFKC gap; adversarial fail-closed ({}.get). Any success=True without all non-None passing?` },
  { k: 'toolchain-sandbox', p: `${E} -- toolchain + sandbox + platform parity: _verdict_toolchain(1093 -- real-gcc-else-fail-closed, never clang-as-verdict), _resolve_gcc(19), _gcc_run(1477), _compile_container(1450), _docker_kill(1464), _sigkill_group(1135), _communicate_capped(1218 -- output caps), _execute_on_host(1218)/_execute_sandboxed(1270)/_safe_run_binary(1491)/_build_executable_isolated(1531), the container_mode host-fallback gate (untrusted code can't reach host gcc?). Any platform-conditional that changes a VERDICT? unbounded output? sandbox escape?` },
]

const INVENTORY = `engine.py: _resolve_gcc _strip_comments_and_strings _defines_main blank_noncode _rename_tb_main _strip_balanced_call _extract_code_type_defs _harness_src reasoning_to_text verify_reasoning _defined_function_names extract_signatures _extract_prototypes _param_names _testbench_constants _called_in_executable _distinct_expected_outputs _is_integral_scalar _param_type_strs _disables_runtime_asserts _is_poisonable_return _const_stubs _noop_stubs verify_testbench_adequacy _has_explicit_domain_narrowing _forced_edge_targets _run_judge_sync _forced_edge_overflow_check admit_c_quad _verdict_toolchain _sigkill_group _communicate_capped _execute_on_host _execute_sandboxed _run_quick_compile _run_static_analysis _compile_container _docker_kill _gcc_run _safe_run_binary _build_executable_isolated _code_prototypes _trap_targets _collapse_trap_passes _function_output_varies _checked_user_types verify_testbench_discriminates_trap verify_testbench_discriminates verify_c_code; forced_edge_audit.py + spec_evidence_judge.py + reward.py + mutation_kill_rate.py + triage.py + english engine/thought_gate/adversarial/prompt_safety + spec_markers.py`

function parseArgs(argv) {
  const opts = {
    head: 'HEAD',
    concurrency: Number(process.env.CODEX_AUDIT_CONCURRENCY || 3),
    maxVerify: Number(process.env.CODEX_AUDIT_MAX_VERIFY || MAX_VERIFY),
    mock: process.env.CODEX_AUDIT_MOCK === '1',
    json: true,
    output: '',
  }
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i]
    if (arg === '--head') opts.head = argv[++i] || opts.head
    else if (arg.startsWith('--head=')) opts.head = arg.slice('--head='.length)
    else if (arg === '--concurrency') opts.concurrency = Number(argv[++i] || opts.concurrency)
    else if (arg.startsWith('--concurrency=')) opts.concurrency = Number(arg.slice('--concurrency='.length))
    else if (arg === '--max-verify') opts.maxVerify = Number(argv[++i] || opts.maxVerify)
    else if (arg.startsWith('--max-verify=')) opts.maxVerify = Number(arg.slice('--max-verify='.length))
    else if (arg === '--mock') opts.mock = true
    else if (arg === '--output') opts.output = argv[++i] || ''
    else if (arg.startsWith('--output=')) opts.output = arg.slice('--output='.length)
    else if (arg === '--pretty') opts.json = false
    else if (arg === '--help' || arg === '-h') {
      printHelp()
      process.exit(0)
    }
    else throw new Error(`unknown argument: ${arg}`)
  }
  if (!Number.isInteger(opts.concurrency) || opts.concurrency < 1) {
    throw new Error('--concurrency must be a positive integer')
  }
  if (!Number.isInteger(opts.maxVerify) || opts.maxVerify < 0) {
    throw new Error('--max-verify must be a non-negative integer')
  }
  return opts
}

function printHelp() {
  console.log(`Usage: node scripts/validation-methods-audit.js [options]

Runs the validation-methods audit with Codex exec subagents.

Options:
  --head <sha>          Commit label passed into audit prompts (default: HEAD)
  --concurrency <n>     Max Codex exec children at once (default: 3)
  --max-verify <n>      Cap raw findings sent to 3-vote verify (default: 60)
  --output <path>       Write JSON result to file as well as stdout
  --mock                Use deterministic local agent stubs for smoke tests
  --pretty              Pretty-print JSON
  -h, --help            Show this help

Environment:
  CODEX_AUDIT_REPO      Override repo root; otherwise detected with git rev-parse
`)
}

function phase(name) {
  console.error(`\n== ${name} ==`)
}

function log(message) {
  console.error(message)
}

async function mapLimit(items, limit, worker) {
  const out = new Array(items.length)
  let next = 0
  const runners = Array.from({ length: Math.min(limit, items.length) }, async () => {
    while (next < items.length) {
      const index = next
      next += 1
      out[index] = await worker(items[index], index)
    }
  })
  await Promise.all(runners)
  return out
}

async function codexExec(prompt, { schema, phase: agentPhase = 'Audit', label = agentPhase, effort = 'high' } = {}) {
  const tmp = await mkdtemp(join(tmpdir(), 'validation-methods-audit-'))
  const outputPath = join(tmp, 'last-message.txt')
  const args = [
    'exec',
    '--ephemeral',
    '--cd', REPO,
    '--sandbox', 'read-only',
    '-c', 'approval_policy="never"',
    '-c', `model_reasoning_effort="${effort}"`,
    '--output-last-message', outputPath,
  ]
  let schemaPath = ''
  if (schema) {
    schemaPath = join(tmp, 'schema.json')
    await writeFile(schemaPath, JSON.stringify(schema), 'utf8')
    args.push('--output-schema', schemaPath)
  }
  args.push(prompt)

  try {
    await spawnChecked('codex', args, label, DEFAULT_TIMEOUT_MS)
    const text = (await readFile(outputPath, 'utf8')).trim()
    if (!schema) return text
    return JSON.parse(text)
  } finally {
    await rm(tmp, { recursive: true, force: true })
  }
}

function spawnChecked(cmd, args, label, timeoutMs = DEFAULT_TIMEOUT_MS) {
  return new Promise((resolve, reject) => {
    const child = spawn(cmd, args, {
      cwd: REPO,
      env: { ...process.env, NO_COLOR: '1' },
      stdio: ['ignore', 'pipe', 'pipe'],
    })
    let stderr = ''
    let timedOut = false
    const killTimer = setTimeout(() => {
      timedOut = true
      child.kill('SIGTERM')
      setTimeout(() => child.kill('SIGKILL'), 10000).unref()
    }, timeoutMs)
    child.stderr.on('data', chunk => {
      const text = chunk.toString()
      stderr += text
      process.stderr.write(`[${label}] ${text}`)
    })
    child.stdout.on('data', chunk => {
      process.stderr.write(`[${label}] ${chunk.toString()}`)
    })
    child.on('error', error => {
      clearTimeout(killTimer)
      reject(error)
    })
    child.on('close', (code, signal) => {
      clearTimeout(killTimer)
      if (code === 0) resolve()
      else if (timedOut) reject(new Error(`${cmd} ${args[0]} timed out for ${label} after ${timeoutMs}ms`))
      else {
        const how = signal ? `signal ${signal}` : `exit ${code}`
        reject(new Error(`${cmd} ${args[0]} failed for ${label} with ${how}: ${stderr.trim()}`))
      }
    })
  })
}

async function mockAgent(_prompt, { schema, phase: agentPhase = 'Audit', label = agentPhase } = {}) {
  if (schema === FOUT) {
    return {
      methods: [{ name: `mock:${label}`, check: 'mock smoke path executed', outcome: 'PASS' }],
      findings: label.startsWith('find:') && label.endsWith('admit-spine')
        ? [{
            id: 'MOCK-1',
            severity: 'LOW',
            file: 'mock.py',
            function: 'mock_fn',
            line: '1',
            claim: 'mock finding for verifier fan-out',
            executed_evidence: 'mock evidence',
          }]
        : [],
    }
  }
  if (schema === VERDICT) {
    return { real: true, disposition: 'NET_NEW', reason: 'mock verifier confirms net-new' }
  }
  return 'HEADLINE: mock synthesis complete\n\nADMIT-SET SOUNDNESS VERDICT: mock only.'
}

function buildRunDirective(head) {
  return `Run from ${REPO} against commit ${head} (first \`git rev-parse HEAD\`; if it != ${head} the tree moved under you -- say so in your output and proceed against actual HEAD). strict_c venv = strict_c_pipeline/.venv/bin/python. This is an EXTREME-DETAIL audit: for EVERY named method deep-trace the actual control flow AND execute the load-bearing checks (write throwaway python probes; run the regexes/arithmetic; monkeypatch + drive edge inputs). READ-ONLY POSTURE -- MANDATORY: write EVERY throwaway probe/artifact under a fresh tempfile.mkdtemp(); NEVER create, write, git-add, or modify ANY file under ${REPO} (it is a shared, concurrently-audited checkout); import the modules under test read-only and monkeypatch in-memory only. Reason-by-inspection is rejected. For EACH method return a sanity-check entry {name, check (what you verified), outcome: PASS|FAIL|UNSAFE}. A finding = a real defect with executed evidence; empty findings is valid for a hardened method (still log it PASS). Cite file+function+line. Severity CRITICAL(wrong sample admitted verified)/HIGH(gate bypass realistic input)/MEDIUM/LOW/INFO.`
}

export async function runAudit(opts = {}) {
  const options = { head: 'HEAD', concurrency: 3, maxVerify: MAX_VERIFY, mock: false, ...opts }
  const run = buildRunDirective(options.head)
  const agent = options.mock ? mockAgent : codexExec

  phase('Find')
  const raw = (await mapLimit(CLUSTERS, options.concurrency, async c => {
    const result = await agent(`${c.p}\n\n${run}`, {
      label: `find:${c.k}`,
      phase: 'Find',
      schema: FOUT,
      effort: 'low',
    })
    return result && { ...result, cluster: c.k }
  })).filter(Boolean)
  const allMethods = raw.flatMap(r => (r.methods || []).map(m => ({ ...m, cluster: r.cluster })))
  const found = raw.flatMap(r => (r.findings || []).map(f => ({ ...f, cluster: r.cluster })))
  log(`Find: ${found.length} raw findings; ${allMethods.length} methods sanity-checked across ${raw.length} clusters`)

  const toVerify = found.slice(0, options.maxVerify)
  const overflow = found.slice(options.maxVerify)
  if (overflow.length) log(`Verify: capped at ${options.maxVerify}; ${overflow.length} raw findings routed to provisional (unverified)`)

  phase('Verify')
  const verifyAll = async () => {
    return (await mapLimit(toVerify, options.concurrency, async f => {
      const votes = await mapLimit([0, 1, 2], 3, async i => agent(
        `Adversarially verify this validation-layer finding vs CURRENT HEAD of ${REPO}. READ the cited code + EXECUTE the check. REFUTE (real=false) if: not real on execution; OR already fixed at HEAD (many were fixed this session incl. the F6 rc-134 SIGABRT + H2 default-port); OR non-soundness + downstream-bounded (oracle/ASan/discrimination still gates it, can't admit wrong code). real=true + NET_NEW only if genuine, unfixed, soundness/security at HEAD. Default real=false if uncertain.\n\nFINDING: ${JSON.stringify(f)}\n\n${run}`,
        { label: `verify:${f.id}.${i}`, phase: 'Verify', schema: VERDICT, effort: 'low' },
      ))
      const v = votes.filter(Boolean)
      const netnew = v.filter(x => x.real && x.disposition === 'NET_NEW').length
      return { ...f, votesCast: v.length, netnew, survives: netnew >= 2, votes: v }
    })).filter(Boolean)
  }

  const critic = async () => agent(
    `Completeness critic for the validation-layer audit of ${REPO}. INVENTORY (methods that MUST each have a logged sanity-check): ${INVENTORY}. COVERED so far (methods the finders logged): ${allMethods.map(m => m.name).join(', ')}. List any inventory method with NO sanity-check entry (a coverage gap). For EACH uncovered method, deep-trace it yourself at HEAD (read + execute), give its {name, check, outcome}, and report any finding. ${run} Return the gap methods + your sanity-checks + any findings.`,
    { label: 'completeness', phase: 'Completeness', schema: FOUT, effort: 'low' },
  )

  const [judged, gapReport] = await Promise.all([verifyAll(), critic()])
  const judgedArr = judged || []
  const survivors = judgedArr.filter(x => x.survives)
  const verifyProvisional = judgedArr.filter(x => !x.survives && (x.netnew >= 1 || x.votesCast < 3))
  const gapFindings = gapReport ? (gapReport.findings || []) : []
  log(`Verify: ${survivors.length} NET_NEW survive, ${verifyProvisional.length} sub-quorum provisional (of ${judgedArr.length}); Completeness: ${(gapReport?.methods || []).length} gap methods, ${gapFindings.length} extra findings`)

  phase('Synthesize')
  const provisional = [
    ...gapFindings.map(f => ({ ...f, source: 'completeness-critic' })),
    ...verifyProvisional.map(s => ({
      id: s.id,
      severity: s.severity,
      file: s.file,
      function: s.function,
      line: s.line,
      claim: s.claim,
      source: s.netnew >= 1 ? `verify-subquorum(${s.netnew}/${s.votesCast})` : `verify-incomplete(${s.votesCast}/3)`,
    })),
    ...overflow.map(f => ({ ...f, source: 'verify-overflow-uncapped' })),
  ]
  const fallbackReport = `HEADLINE: synthesis agent unavailable; ${survivors.length} net-new confirmed, ${provisional.length} provisional needs-manual-run-down.\n\nNET-NEW: ${JSON.stringify(survivors.map(s => ({ id: s.id, severity: s.severity, file: s.file, function: s.function, line: s.line, claim: s.claim })))}\n\nPROVISIONAL: ${JSON.stringify(provisional)}\n\nADMIT-SET SOUNDNESS VERDICT: unavailable until synthesis agent completes; do not treat this fallback as the final audit report.`
  const report = await agent(
    `Write the EXTREME-DETAIL sample-validation audit report for ${REPO} (c-models) @ ${options.head}.\n\n` +
    `NET-NEW findings (2/3 adversarial skeptics confirmed real + unfixed at HEAD): ${JSON.stringify(survivors.map(s => ({ id: s.id, severity: s.severity, file: s.file, function: s.function, line: s.line, claim: s.claim, why: s.votes.filter(v => v.real).map(v => v.reason) })))}\n\n` +
    `PROVISIONAL findings (unverified, sub-quorum, or fan-out-overflow -- flag as needs-manual-run-down, do NOT assert as confirmed): ${JSON.stringify(provisional)}\n\n` +
    `PER-METHOD sanity-check log (union across finders + gap sweep; each carries .cluster): ${JSON.stringify(allMethods.concat(gapReport?.methods || []))}\n\n` +
    `Raw findings ${found.length}; verified ${toVerify.length}; killed as already-fixed/refuted/non-soundness ${Math.max(0, toVerify.length - survivors.length - verifyProvisional.length)}. CONTEXT: this session already fixed the F6 rc-134 SIGABRT container fail-open (d9ccbfa) + H2 default-port + grounding-injection HIGH + 10/10 gen backlog; do NOT re-flag those as new.\n\n` +
    `Produce: (1) HEADLINE (N net-new or "audit surface confirmed closed"); (2) a PER-METHOD verdict TABLE (method | outcome PASS/FAIL/UNSAFE | one-line check) GROUPED BY CLUSTER (each method now carries .cluster) -- this is the extreme-detail deliverable, include every method; (3) each NET-NEW finding ranked by severity w/ file:function:line + executed evidence + concrete fix; (4) PROVISIONAL findings to run down; (5) an explicit ADMIT-SET SOUNDNESS VERDICT. Terse, evidence-first. This text IS the deliverable.`,
    { label: 'synthesize', phase: 'Synthesize', effort: 'low' },
  ).catch(error => {
    log(`Synthesize failed; using fallback report: ${error.message}`)
    return fallbackReport
  })

  return {
    ok: true,
    head: options.head,
    raw_findings: found.length,
    verified: toVerify.length,
    net_new: survivors.length,
    provisional: provisional.length,
    methods_checked: allMethods.length,
    gap_swept: (gapReport?.methods || []).length,
    survivors: survivors.map(s => ({ id: s.id, severity: s.severity, file: s.file })),
    report: report || fallbackReport,
  }
}

async function main() {
  const options = parseArgs(process.argv.slice(2))
  const result = await runAudit(options)
  const text = options.json ? JSON.stringify(result) : JSON.stringify(result, null, 2)
  if (options.output) await writeFile(options.output, `${text}\n`, 'utf8')
  console.log(text)
}

if (import.meta.url === `file://${process.argv[1]}`) {
  main().catch(error => {
    console.error(error.stack || error.message)
    process.exit(1)
  })
}
