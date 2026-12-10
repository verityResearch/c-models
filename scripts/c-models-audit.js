#!/usr/bin/env node
import { spawn, spawnSync } from 'node:child_process'
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

export const meta = {
  name: 'c-models-audit',
  description: 'Full audit of c-models: 8 dimension finders, adversarial verify, completeness critic',
  phases: [
    { title: 'Review', detail: '8 parallel component/dimension finders' },
    { title: 'Verify', detail: 'adversarial verification of each finding' },
    { title: 'Critic', detail: 'completeness check' },
    { title: 'Synthesize', detail: 'report with confirmed, refuted, and critic findings' },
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
const DEFAULT_MAX_VERIFY = 80
const envTimeout = Number(process.env.CODEX_AUDIT_TIMEOUT_MS)
const DEFAULT_TIMEOUT_MS = Number.isFinite(envTimeout) && envTimeout > 0 ? envTimeout : 3600000

const FINDINGS = {
  type: 'object',
  additionalProperties: false,
  required: ['findings', 'summary'],
  properties: {
    summary: { type: 'string', description: '2-3 sentence health assessment of the area reviewed' },
    findings: {
      type: 'array',
      items: {
        type: 'object',
        additionalProperties: false,
        required: ['title', 'file', 'severity', 'detail'],
        properties: {
          title: { type: 'string' },
          file: { type: 'string', description: 'path:line' },
          severity: { type: 'string', enum: ['HIGH', 'MEDIUM', 'LOW'] },
          detail: { type: 'string', description: 'what is wrong, evidence, concrete fix' },
        },
      },
    },
  },
}

const VERDICT = {
  type: 'object',
  additionalProperties: false,
  required: ['isReal', 'confidence', 'note'],
  properties: {
    isReal: { type: 'boolean' },
    confidence: { type: 'string', enum: ['high', 'medium', 'low'] },
    note: { type: 'string', description: 'why confirmed or refuted, with file:line evidence' },
  },
}

const COMMON = `Repo: ${REPO} (read-only audit; do NOT modify anything).
Read CLAUDE.md first for conventions (run-from-root rule, sandbox fail-closed policy, platform-divergence policy).
Return REAL, evidenced findings only -- read the actual code, quote line numbers. No style nits.
Cap at your 8 most important findings, severity-ranked. If an area is genuinely clean, say so in summary.`

const DIMENSIONS = [
  { key: 'c-oracle', prompt: `${COMMON}
Area: strict_c_pipeline verification oracle -- the soundness-critical core. Files: strict_c_pipeline/src/verification/*.py (engine.py, forced_edge_audit.py, reward.py, triage.py, spec_evidence_judge.py, spec_markers.py, mutation_kill_rate.py) plus admit/gate logic they feed.
Hunt: ways a BAD sample can pass the gate (false admits) -- sanitizer output parsed wrongly, exit-code confusion, timeout treated as pass, tampered/truncated logs, TOCTOU on temp files, Docker-absent fallbacks, GCC-version drift; also fail-closed claims that are actually fail-open (env-var opt-outs defaulting wrong).` },
  { key: 'c-generation', prompt: `${COMMON}
Area: strict_c_pipeline generation + entrypoints. Files: strict_c_pipeline/src/generation/*.py, main.py, run_induction.py, run_mutation.py, evolve_dataset.py, star_loop.py, sanity_probe.py.
Hunt: prompt-injection from teacher output into shell/filesystem, dedup/coverage-count bugs that misreport dataset composition, async/concurrency races, resume-state or checkpoint corruption, silent exception swallowing that loses samples or admits unverified ones.` },
  { key: 'english', prompt: `${COMMON}
Area: english_meaning_pipeline (all of it -- src/, main.py, evolve_dataset.py, tests/).
Hunt: LLM-as-judge weaknesses (self-grading, verdict parsing accepting garbage, retry logic that eventually admits), API error paths that admit-by-default, dedup bugs, schema drift vs strict_c converter output, and whether coverage-targeting lists/tests stay tracked with the pipeline.` },
  { key: 'trainer', prompt: `${COMMON}
Area: gem_pipeline PyTorch trainer. Files: gem_pipeline/main.py, custom losses/optimizers, train_evolved_weights.py, dual_audit.py, run_grpo_reinforcement.py, tokenizer/data loading.
Hunt: loss/gradient math errors, silent NaN handling, checkpoint save/load mismatches, the cross-import sys.path patterns CLAUDE.md warns about (main.py shadowing), off-by-one in batching/masking, eval leaking into train, device/dtype bugs, GRPO reward wiring.` },
  { key: 'scripts-audits', prompt: `${COMMON}
Area: scripts/audits one-off audit scripts (bulk_maturity_audit.py, full_gate_audit.py, spec_inversion.py, poison_oases.py, topological_audit.py), scripts/ operational tools (resolve_gaps.py, purge_python_data.py, consolidate_snapshot.py), and recently modified generated-list/log housekeeping.
Hunt: scripts that MUTATE datasets in place without backup, destructive ops (purge_*) with weak guards, hardcoded paths to other machines, duplicated logic drifting from pipeline source-of-truth, anything importing dead modules. Assess whether scripts/ bulk is live tooling or should be flagged as unmaintained.` },
  { key: 'tests-ci', prompt: `${COMMON}
Area: test suites + CI + hooks. Files: each component's tests/, scripts/tests/, .github/workflows/ci.yml, .githooks/pre-commit + pre-push, pytest vs unittest collection issue documented in CLAUDE.md.
Hunt: tests that cannot fail (assert True patterns, mocked-to-tautology), collection gaps (module-level test_* fns vs TestCase), CI lanes that skip failures (|| true, continue-on-error), hook bypass paths, missing coverage for the admit/gate decision points specifically, flaky time/network-dependent tests.` },
  { key: 'security-config', prompt: `${COMMON}
Area: cross-cutting security + configuration. Sweep: every os.environ/getenv read across tracked code (grep), .env handling, STRICT_C_SANDBOX opt-out chain, STRICT_C_SPEC_JUDGE_* opt-in chain (H1/H2 fail-closed claims in CLAUDE.md -- verify code matches), Docker sandbox hardening flags in engine.py, subprocess calls with shell=True, secrets in tracked files/logs, pickle/torch.load usage, yaml.load vs safe_load.
Hunt: fail-open defaults contradicting documented fail-closed policy, key leakage into logs/artifacts, unsafe deserialization of model checkpoints or cached data.` },
]

const LENSES = [
  { name: 'code-accuracy', ask: 'Does the code at the cited location actually behave as the finding claims? Read the cited file:line and surrounding context yourself. Refute if the quote is wrong, out of context, or the claimed behavior cannot occur.' },
  { name: 'impact', ask: 'Even if technically accurate, does this actually matter for c-models correctness/security -- could a realistic path exploit it end-to-end, or is the path unreachable/mitigated upstream? Refute if there is no realistic project impact.' },
  { name: 'already-mitigated', ask: 'Is this already handled elsewhere -- another gate layer, a test, the orchestrator, docs or reports declaring it a known accepted tradeoff? Search the repo for mitigations. Refute if a concrete existing mechanism already covers it.' },
]

function parseArgs(argv) {
  const opts = {
    head: 'HEAD',
    concurrency: Number(process.env.CODEX_AUDIT_CONCURRENCY || 3),
    maxVerify: Number(process.env.CODEX_AUDIT_MAX_VERIFY || DEFAULT_MAX_VERIFY),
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
    else if (arg === '--output') opts.output = argv[++i] || ''
    else if (arg.startsWith('--output=')) opts.output = arg.slice('--output='.length)
    else if (arg === '--mock') opts.mock = true
    else if (arg === '--pretty') opts.json = false
    else if (arg === '--help' || arg === '-h') {
      printHelp()
      process.exit(0)
    } else {
      throw new Error(`unknown argument: ${arg}`)
    }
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
  console.log(`Usage: node scripts/c-models-audit.js [options]

Runs the full c-models audit with Codex exec subagents.

Options:
  --head <sha>          Commit label passed into audit prompts (default: HEAD)
  --concurrency <n>     Max Codex exec children at once (default: 3)
  --max-verify <n>      Cap raw findings sent to verifier agents (default: ${DEFAULT_MAX_VERIFY})
  --output <path>       Write JSON result to file as well as stdout
  --mock                Use deterministic local agent stubs for smoke tests
  --pretty              Pretty-print JSON
  -h, --help            Show this help

Environment:
  CODEX_AUDIT_REPO      Override repo root; otherwise detected with git rev-parse
  CODEX_AUDIT_MOCK=1    Same as --mock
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
  const tmp = await mkdtemp(join(tmpdir(), 'c-models-audit-'))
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
  if (schema) {
    const schemaPath = join(tmp, 'schema.json')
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
      detached: true,
    })
    let stderr = ''
    let timedOut = false
    const killTimer = setTimeout(() => {
      timedOut = true
      signalChildTree(child, 'SIGTERM')
      setTimeout(() => signalChildTree(child, 'SIGKILL'), 10000).unref()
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

function signalChildTree(child, signal) {
  if (!child.pid) return
  if (process.platform === 'win32') {
    child.kill(signal)
    return
  }
  try {
    process.kill(-child.pid, signal)
  } catch (error) {
    if (error?.code !== 'ESRCH') child.kill(signal)
  }
}

async function mockAgent(_prompt, { schema, label = 'mock' } = {}) {
  if (schema === FINDINGS) {
    if (label === 'completeness-critic') {
      return {
        summary: 'Mock critic checked uncovered areas and found no extra confirmed findings.',
        findings: [],
      }
    }
    return {
      summary: `Mock summary for ${label}`,
      findings: label === 'find:c-oracle'
        ? [{
            title: 'mock finding for verifier fan-out',
            file: 'mock.py:1',
            severity: 'LOW',
            detail: 'mock evidence; concrete fix would update mock.py',
          }]
        : [],
    }
  }
  if (schema === VERDICT) {
    return { isReal: true, confidence: 'high', note: 'mock verifier confirms finding' }
  }
  return 'HEADLINE: mock c-models audit complete\n\nCONFIRMED: mock finding for verifier fan-out.'
}

function verifyPrompt(f, lens) {
  return `${COMMON}
You are an adversarial verifier with the ${lens.name} lens. A finder claims the following finding. Try to REFUTE it. ${lens.ask}
If uncertain after reading the code, lean toward isReal=false for claims you could not reproduce, and isReal=true only when you independently confirmed the mechanism.

FINDING [severity=${f.severity}] ${f.title}
File: ${f.file}
Detail: ${f.detail}

Return your verdict via the schema; in note, cite the file:line you read.`
}

function currentHead() {
  const found = spawnSync('git', ['rev-parse', 'HEAD'], {
    cwd: REPO,
    encoding: 'utf8',
  })
  if (found.status === 0 && found.stdout.trim()) return found.stdout.trim()
  return ''
}

function runDirective(head) {
  const expectedHead = head === 'HEAD' ? currentHead() || head : head
  return `Run from ${REPO} against commit ${expectedHead}. First check \`git rev-parse HEAD\`; if it differs from ${expectedHead}, state the actual HEAD and proceed against actual HEAD. READ-ONLY POSTURE: write every throwaway probe/artifact under a fresh temp directory only; never modify, git-add, or create files under ${REPO}. Use concrete file:line evidence.`
}

export async function runAudit(opts = {}) {
  const options = {
    head: 'HEAD',
    concurrency: 3,
    maxVerify: DEFAULT_MAX_VERIFY,
    mock: false,
    ...opts,
  }
  const agent = options.mock ? mockAgent : codexExec
  const directive = runDirective(options.head)

  phase('Review')
  const reviews = (await mapLimit(DIMENSIONS, options.concurrency, async d => {
    const review = await agent(`${d.prompt}\n\n${directive}`, {
      label: `find:${d.key}`,
      phase: 'Review',
      schema: FINDINGS,
      effort: 'high',
    })
    return review && { ...review, dimension: d.key }
  })).filter(Boolean)

  const rawFindings = reviews.flatMap(r => (r.findings || []).map(f => ({ ...f, dimension: r.dimension })))
  const solid = reviews.map(r => ({ dimension: r.dimension, summary: r.summary }))
  log(`Review: ${rawFindings.length} raw findings across ${reviews.length} dimensions`)

  const toVerify = rawFindings.slice(0, options.maxVerify)
  const overflow = rawFindings.slice(options.maxVerify)
  if (overflow.length) log(`Verify: capped at ${options.maxVerify}; ${overflow.length} left provisional`)

  phase('Verify')
  const verified = (await mapLimit(toVerify, options.concurrency, async f => {
    const lenses = f.severity === 'HIGH' ? LENSES : [LENSES[0]]
    const votes = await mapLimit(lenses, Math.min(3, lenses.length), async lens => agent(
      verifyPrompt(f, lens),
      { label: `verify:${f.dimension}:${lens.name}`, phase: 'Verify', schema: VERDICT, effort: 'high' },
    ))
    const cleanVotes = votes.filter(Boolean)
    const realVotes = cleanVotes.filter(v => v.isReal).length
    const threshold = lenses.length === 1 ? 1 : 2
    return {
      ...f,
      confirmed: realVotes >= threshold,
      votesCast: cleanVotes.length,
      realVotes,
      verdicts: cleanVotes,
    }
  })).filter(Boolean)

  const confirmed = verified.filter(f => f.confirmed)
  const rejected = verified.filter(f => !f.confirmed)
  log(`Verify: ${confirmed.length} confirmed, ${rejected.length} refuted/inconclusive`)

  phase('Critic')
  const critic = await agent(`${COMMON}
Completeness critic for a full c-models audit. The audit dimensions and summaries were:
${solid.map(r => `## ${r.dimension}\n${r.summary}`).join('\n')}
Confirmed so far:
${confirmed.map(f => `[${f.severity}] ${f.title} (${f.file})`).join('\n') || 'none'}

Question: what did the audit miss? Check quickly: any tracked area not covered (git ls-files vs the dimension list -- e.g. docs/project, docs/roadmap, docs/operations, docs/reports/diff_summaries, .githooks details), repo hygiene (untracked files, stale logs tracked by accident, .gitignore gaps), and any obviously critical file none of the dimensions would have read. Return up to 5 additional findings with evidence, or fewer if genuinely nothing.

${directive}`, { label: 'completeness-critic', phase: 'Critic', schema: FINDINGS, effort: 'high' })

  phase('Synthesize')
  const provisional = [
    ...overflow.map(f => ({ ...f, source: 'verify-overflow-uncapped' })),
    ...((critic?.findings || []).map(f => ({ ...f, source: 'completeness-critic' }))),
  ]
  const fallbackReport = `HEADLINE: synthesis unavailable; ${confirmed.length} confirmed findings, ${provisional.length} provisional findings.\n\nCONFIRMED: ${JSON.stringify(confirmed.map(f => ({ severity: f.severity, title: f.title, file: f.file })))}\n\nPROVISIONAL: ${JSON.stringify(provisional.map(f => ({ severity: f.severity, title: f.title, file: f.file, source: f.source })))}`
  const report = await agent(`Write the final c-models audit report for ${REPO} @ ${options.head}.

DIMENSIONS: ${JSON.stringify(solid)}
CONFIRMED FINDINGS: ${JSON.stringify(confirmed.map(f => ({ dimension: f.dimension, title: f.title, file: f.file, severity: f.severity, detail: f.detail, verdicts: f.verdicts.map(v => v.note) })))}
REFUTED/INCONCLUSIVE: ${JSON.stringify(rejected.map(f => ({ dimension: f.dimension, title: f.title, file: f.file, severity: f.severity, why: f.verdicts.map(v => v.note).join(' | ') })))}
PROVISIONAL/CRITIC: ${JSON.stringify(provisional)}

Produce a terse evidence-first report: headline, confirmed findings ranked by severity, refuted/inconclusive list, critic/provisional findings, and verification summary.`, {
    label: 'synthesize',
    phase: 'Synthesize',
    effort: 'high',
  }).catch(error => {
    log(`Synthesize failed; using fallback report: ${error.message}`)
    return fallbackReport
  })

  return {
    ok: true,
    head: options.head,
    dimensions: solid,
    raw_findings: rawFindings.length,
    verified_count: verified.length,
    confirmed_count: confirmed.length,
    rejected_count: rejected.length,
    provisional_count: provisional.length,
    confirmed: confirmed.map(f => ({
      dimension: f.dimension,
      title: f.title,
      file: f.file,
      severity: f.severity,
      detail: f.detail,
      verdicts: f.verdicts.map(v => v.note),
    })),
    rejected: rejected.map(f => ({
      dimension: f.dimension,
      title: f.title,
      file: f.file,
      severity: f.severity,
      refutation: f.verdicts.filter(v => !v.isReal).map(v => v.note).join(' | '),
    })),
    critic: critic ? { summary: critic.summary, findings: critic.findings } : null,
    report: report || fallbackReport,
  }
}

async function main() {
  const options = parseArgs(process.argv.slice(2))
  const result = await runAudit(options)
  const text = options.json ? JSON.stringify(result) : JSON.stringify(result, null, 2)
  if (options.output) {
    await mkdir(dirname(options.output), { recursive: true })
    await writeFile(options.output, `${text}\n`, 'utf8')
  }
  console.log(text)
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch(error => {
    console.error(error.stack || error.message)
    process.exit(1)
  })
}
