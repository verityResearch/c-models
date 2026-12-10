#!/usr/bin/env node

import { spawn } from 'child_process';

const args = process.argv.slice(2);
let modelArg = 'Gemini 3.1 Pro (Low)';
const modelIndex = args.indexOf('--model');
if (modelIndex !== -1 && modelIndex + 1 < args.length) {
  modelArg = args[modelIndex + 1];
}

export const meta = {
  name: 'gen-audit',
  description: 'Line-level audit of c-models sample-generation methods + logic, adversarially verified (Ported for agy)',
  phases: [
    { title: 'Find', detail: 'line-level read per generation file-cluster' },
    { title: 'Verify', detail: '2 refute-by-default skeptics per finding vs HEAD' },
    { title: 'Critic', detail: 'completeness pass — what generation risk was missed' },
  ],
}

function log(msg) {
  console.log(`[LOG] ${msg}`);
}

function phase(name) {
  console.log(`\n=== Phase: ${name} ===\n`);
}

async function parallel(tasks) {
  const results = [];
  for (const t of tasks) {
    results.push(await t());
  }
  return results;
}

async function agent(prompt, options) {
  const schemaStr = JSON.stringify(options.schema, null, 2);
  const fullPrompt = `${prompt}\n\nYou MUST return your answer in valid JSON matching this schema:\n${schemaStr}\nDo not include markdown formatting or any other text, just the raw JSON.`;
  
  return new Promise((resolve) => {
    let cmdArgs = ['--print', fullPrompt];
    if (modelArg) {
      cmdArgs.push('--model', modelArg);
    }
    
    log(`[agent] Starting ${options.label} (model: ${modelArg || 'default'})`);
    const child = spawn('agy', cmdArgs, { stdio: ['ignore', 'pipe', 'pipe'] });
    
    let out = '';
    let err = '';
    child.stdout.on('data', d => { out += d; });
    child.stderr.on('data', d => { err += d; console.error(`[${options.label}] STDERR: ${d}`); });
    
    child.on('close', code => {
      if (code !== 0) {
        console.error(`[agent] ${options.label} failed with code ${code}. Error: ${err}`);
        resolve(null);
        return;
      }
      try {
        let cleanOut = out.trim();
        if (cleanOut.startsWith('```json')) {
          cleanOut = cleanOut.replace(/^```json\n?/, '');
          cleanOut = cleanOut.replace(/\n?```$/, '');
        } else if (cleanOut.startsWith('```')) {
          cleanOut = cleanOut.replace(/^```\n?/, '');
          cleanOut = cleanOut.replace(/\n?```$/, '');
        }
        cleanOut = cleanOut.trim();
        
        const parsed = JSON.parse(cleanOut);
        log(`[agent] ${options.label} completed successfully.`);
        resolve(parsed);
      } catch (e) {
        console.error(`[agent] ${options.label} JSON parse error: ${e.message}\nOutput was: ${out}`);
        resolve(null);
      }
    });
  });
}

const FINDING_SCHEMA = {
  type: 'object',
  properties: {
    findings: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          severity: { type: 'string', enum: ['HIGH', 'MEDIUM', 'LOW'] },
          file: { type: 'string' },
          line: { type: 'string', description: 'line number or range at HEAD' },
          symbol: { type: 'string', description: 'function/method' },
          issue: { type: 'string', description: 'the defect, concrete' },
          why: { type: 'string', description: 'why it is wrong / the impact on generated samples' },
          fix: { type: 'string', description: 'concrete suggested fix' },
        },
        required: ['severity', 'file', 'line', 'issue', 'why', 'fix'],
      },
    },
  },
  required: ['findings'],
}

const VERDICT_SCHEMA = {
  type: 'object',
  properties: {
    real: { type: 'boolean', description: 'true only if a genuine, still-open defect verified at the cited lines' },
    reason: { type: 'string' },
    corrected_severity: { type: 'string', enum: ['HIGH', 'MEDIUM', 'LOW', 'INVALID'] },
  },
  required: ['real', 'reason', 'corrected_severity'],
}

const ROOT = '/home/user/c-models'
const COMMON = `Repo: ${ROOT} at HEAD (git log -1). This is c-models: it generates VERIFIED synthetic training samples (strict-C quadruplets {instruction,reasoning,code,testbench}; English triplets {instruction,thought,response}) via an LLM "teacher", then filters each through a compiler/judge oracle before it can affect model weights. You are auditing the SAMPLE-GENERATION layer ONLY (not the verification gate — that was audited already, unless generation feeds the gate wrong data). Read the ACTUAL files with Read/Grep at line level. Report ONLY concrete, line-cited defects in generation methods/logic. Categories that matter: untrusted-LLM-output parsing robustness (fuzzy JSON, slip-repairs, key remap, markdown-fence extraction), prompt construction + prompt-injection handling of untrusted grounding/web text, citation/marker/thought integrity carried into the sample, self-correction + failure-harvest correctness (does the retry/preference-pair logic bake wrong labels or infra strings into training data?), dedup/uniqueness, concurrency/races on shared state, mutation/induction/evolve/STaR soundness (do they emit VALID, correctly-labeled pairs? can a mislabeled or trivial sample slip in?), coverage/topic selection correctness, grounding/retrieval. Ignore pure style. Cite file:line at HEAD. Be adversarial: assume the code is subtly wrong. If a cluster is clean, return an empty findings array.`

const CLUSTERS = [
  { key: 'sc-teacher', prompt: `${COMMON}\n\nCLUSTER: strict_c_pipeline/src/generation/teacher.py (~1202 lines). Line-level audit of the strict-C teacher: generate_quadruplet + generate_testbench, the /prompt vs /v1 (_is_openai_v1) prompt construction, _call_openai_completion / _call_llm / _call_gemini transports, the fuzzy JSON parse + key-remap + markdown-fence extraction + slip-repairs + include/const normalizers, citation/<invariant> stamping, grounding wrap (_v1_wrap_grounding / _strip_reference_markers / REFERENCE-DATA block) + _v1_grounding_budget, max_tokens/reasoning_effort handling. Hunt: a malformed/adversarial teacher response that silently produces an off-spec but accepted sample; a slip-repair that corrupts valid code; a normalizer that changes semantics; prompt-injection via grounding reaching either transport unhardened; truncation/empty-content mishandling.` },
  { key: 'sc-orch', prompt: `${COMMON}\n\nCLUSTER: strict_c_pipeline/src/generation/orchestrator.py (~602 lines) + strict_c_pipeline/main.py (~392) generation/selection paths. Line-level audit of: batch generation loop, self-correction / failure-harvest / batch-correction, preference-pair logging (does it bake an infra/transport error or a never-judged first attempt into DPO as "rejected"?), concurrency (semaphore, run_in_executor, shared mutable state races), fingerprint dedup wiring, coverage-targeted selection (with/without replacement, base-only counting), avoid-examples, telemetry. Hunt: wrong-label preference pairs, duplicate accumulation, a race that corrupts a sample or the dataset, overshoot/undershoot of targets, a harvested failure re-fed with stale context.` },
  { key: 'sc-mut-ind', prompt: `${COMMON}\n\nCLUSTER: strict_c_pipeline/src/generation/mutation.py (~271) + run_mutation.py (~120) + src/generation/induction.py (~52) + run_induction.py (~93). Line-level audit of bug-injection (mutation → buggy/clean debugging pairs) and Case2Code induction (I/O → code). Hunt: a mutation that does NOT actually change behavior (no-op mutant labeled buggy), a buggy/clean pair where original doesn't pass or buggy doesn't fail, mislabeled is_buggy, induction emitting code that doesn't match the I/O spec, an empty/degenerate run overwriting good data, multiline/syntax mutation errors.` },
  { key: 'sc-evolve-star', prompt: `${COMMON}\n\nCLUSTER: strict_c_pipeline/evolve_dataset.py (~121) + star_loop.py (~162) + src/generation/student_interface.py (~101). Line-level audit of Evol-Instruct evolution + STaR self-improvement loop + the student generator. Hunt: evolved/STaR samples admitted without the full gate, self-improvement selection pressure toward trivial/point-fit impls, load-and-append vs clobber, dedup, require_distinct_outputs usage, a student rollout parsed/labeled wrong, corpus-loss on empty runs, wrong checkpoint loaded.` },
  { key: 'sc-ground-sel', prompt: `${COMMON}\n\nCLUSTER: strict_c_pipeline/src/generation/{research.py(~237),retrieval.py(~68),overflow_taxonomy.py(~91),coverage.py(~117),topic_tree.py(~182),examples.py}. Line-level audit of grounding (WebSearch briefs / curate / anchors), RAG retrieval (keyword + semantic), the overflow taxonomy single-source shared with the gate, coverage counting, topic tree. Hunt: unsanitized external web text flowing into prompts, an anchor/curation filter that passes injected directives, overflow_taxonomy constants drifting from the gate's expectations, coverage miscount, a retrieval that returns wrong/empty grounding silently, topic dedup/skeleton state bugs.` },
  { key: 'eng-gen', prompt: `${COMMON}\n\nCLUSTER: english_meaning_pipeline/src/generation/{teacher.py(~202),orchestrator.py(~414),converter.py(~183)} + english_meaning_pipeline/{main.py,evolve_dataset.py}. Line-level audit of English triplet generation: teacher generate_sample, orchestrator self-correction + preference logging + thought-judge independence wiring, converter flatten-to-JSONL (<thought> wrapping), evolve. Hunt: self-grading (judge==generator) not caught, transport-error baked into DPO, thought/response mislabel, converter dropping or malforming <thought>, dedup missing, injection into the English judge prompt.` },
]

async function main() {
  phase('Find')

  const found = await parallel(CLUSTERS.map(c => () =>
    agent(c.prompt, { label: `find:${c.key}`, phase: 'Find', schema: FINDING_SCHEMA, effort: 'high' })
      .then(r => (r && r.findings ? r.findings.map(f => ({ ...f, cluster: c.key })) : []))
  ))

  const allFindings = found.filter(Boolean).flat()
  log(`Found ${allFindings.length} candidate findings across ${CLUSTERS.length} clusters`)

  phase('Verify')

  const verified = await parallel(allFindings.map((f, i) => () =>
    parallel([0, 1].map(v => () =>
      agent(`${COMMON}\n\nADVERSARIALLY VERIFY this generation-audit finding. Re-read the EXACT cited lines at HEAD and try to REFUTE it. Default to real=false unless you confirm a genuine, STILL-OPEN defect at ${f.file}:${f.line}. Refute if: the lines don't say what's claimed; a guard/comment elsewhere already handles it (grep for it); it's already fixed at HEAD; it's the verification gate not generation; it's pure style; the "bug" is actually correct behavior. Finding:\n${JSON.stringify(f, null, 2)}`,
        { label: `verify:${f.cluster}#${i}v${v}`, phase: 'Verify', schema: VERDICT_SCHEMA, effort: 'high' })
    )).then(votes => {
      const vs = votes.filter(Boolean)
      const realVotes = vs.filter(v => v.real).length
      return { ...f, verdict_real: realVotes >= 2, verifier_notes: vs.map(v => v.reason), verifier_severity: vs.map(v => v.corrected_severity) }
    })
  ))

  const confirmed = verified.filter(Boolean).filter(f => f.verdict_real)
  log(`Confirmed ${confirmed.length}/${allFindings.length} after 2-vote adversarial verify`)

  phase('Critic')

  const critique = await agent(`${COMMON}\n\nCOMPLETENESS CRITIC. Confirmed generation-audit findings so far:\n${JSON.stringify(confirmed.map(f => ({ sev: f.severity, at: f.file + ':' + f.line, issue: f.issue })), null, 2)}\n\nWhat generation-layer RISK was MISSED? Consider: a data path not read (a gen entrypoint, a helper), a whole failure mode (e.g. teacher returns valid-looking JSON with swapped fields; a race between concurrent gen workers writing the dataset; a harvested-failure loop feeding poisoned context; a sample that passes the gate but is mislabeled/trivial by construction of the GENERATOR). Read whatever you must. Return net-new confirmed findings only.`,
    { label: 'critic', phase: 'Critic', schema: FINDING_SCHEMA, effort: 'high' })

  const criticFindings = (critique && critique.findings ? critique.findings : []).map(f => ({ ...f, cluster: 'critic', verdict_real: true, verifier_notes: ['completeness critic'] }))

  const results = {
    confirmed_count: confirmed.length,
    candidate_count: allFindings.length,
    confirmed: confirmed.map(f => ({ severity: f.severity, file: f.file, line: f.line, symbol: f.symbol, issue: f.issue, why: f.why, fix: f.fix, cluster: f.cluster, verifier_severity: f.verifier_severity })),
    critic_net_new: criticFindings.map(f => ({ severity: f.severity, file: f.file, line: f.line, issue: f.issue, why: f.why, fix: f.fix })),
  };
  
  console.log(JSON.stringify(results, null, 2));
  return results;
}

if (process.argv[1] === new URL(import.meta.url).pathname) {
  main().catch(err => {
    console.error(err);
    process.exit(1);
  });
}
