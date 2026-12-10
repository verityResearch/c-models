export const meta = {
  name: 'coop-judge-c',
  description: 'Strict-C cooperative judge v2: one strict claim-checking judge pass over the judgeable rows, then a full blind re-judge of every accept. Proposes verdicts only; the GCC/sandbox oracle keeps admission authority.',
  phases: [
    { title: 'Judge', detail: 'strict claim-checking verdict per row (batches of 8); template buckets audited, never auto-accepted' },
    { title: 'Final', detail: 'blind re-judge of ALL accepts in shuffled batches; its agreement is the filing gate' },
  ],
}

// args: { dir, plan, effort?, model?, batch?, audit? }
//   dir  = coop_judge_c_prepare out dir (holds rows.jsonl). Agents READ rows themselves by id; the workflow only moves ids.
//   plan = the prepare plan, COMPACT allowed: residual / groups[] / classes[].buckets[] may each be an id array OR a range string
//          like "0-110,116-277" (rNNNN ids). `coop_judge_c_args.py <dir>` prints exactly this form.
// Token economy (D-20261002-130 add.5): deterministic claim checks, dedupe and the twin cap run BEFORE this workflow (prepare), so only
// rows no cheap rule can reject reach a model. Template-bucket rows are audited (AUDIT members) and can only become historical or
// reject, never accept: canned-prose families measured ~2% true accept and 40% false evidence claims. Accepts need two independent
// strict looks (Judge, then a blind Final over all accepts); the Final agreement is returned as spot_agreement for the 0.85 gate.
const { dir } = args
const plan = args.plan || {}
const MODEL = args.model, EFFORT = args.effort || 'low'
const BATCH = Math.max(1, args.batch || 8)          // 8 rows per agent: bigger batches measurably made the judges lenient
const AUDIT = Math.max(2, args.audit || 3)
const JMODEL = args.judgeModel || MODEL                // first-pass judge model (Final keeps MODEL): lets the cheaper tier do the first look; the blind Final agreement still gates filing
const opt = (p, phase, label) => { const m = phase === 'Judge' ? JMODEL : MODEL; return agent(p, { phase, schema: VERDICTS, label, ...(m ? { model: m } : {}), effort: EFFORT }) }

const expand = (x) => {
  if (Array.isArray(x)) return x
  const out = []
  for (const part of String(x || '').split(',').map(s => s.trim()).filter(Boolean)) {
    const [a, b] = part.split('-').map(Number)
    for (let i = a; i <= (Number.isNaN(b) ? a : b); i++) out.push('r' + String(i).padStart(4, '0'))
  }
  return out
}
const chunk = (a, n) => { const o = []; for (let i = 0; i < a.length; i += n) o.push(a.slice(i, i + n)); return o }

const VERDICTS = { type: 'object', required: ['verdicts'], properties: { verdicts: { type: 'array', items: {
  type: 'object', required: ['id', 'verdict'], properties: {
    id: { type: 'string' }, verdict: { type: 'string', enum: ['accept', 'historical', 'reject'] },
    reason: { type: 'string' } } } } } }

const RUBRIC = `You are a STRICT training-worthiness judge. The GCC/sandbox oracle already proved each row compiles and passes its testbench, and cheap deterministic checks already removed rows whose evidence is contradicted by its own testbench; do not re-litigate those. For each row, list the factual claims in EVIDENCE (what the code does, value ranges, what is allocated or freed, which mechanism is used, which UB or wrap occurs) and check EACH against CODE, INSTRUCTION and TESTBENCH. Also look for code that violates the instruction for inputs the testbench never exercises (domain narrowing), degenerate or constant behaviour, and instruction constraints the code breaks. accept = every claim true, the code meets the instruction, the task is non-trivial, and the evidence is specific to THIS code. Judge correctness, spec fit and triviality only; do not demote for phrasing style such as describing a change relative to an earlier version. historical = correct but thin, boilerplate, trivial. reject = any false or misleading claim, or a spec violation. A sentence like 'distinct inputs yield distinct results' is a claim about the TESTBENCH's own inputs (that it discriminates); it is false only if the testbench itself has two inputs with the same expected value, which cheap checks already ruled out, so do NOT demote or reject for it just because the function reduces its input modulo N. Default to historical when unsure. Give a reason (at most 20 words) ONLY for non-accept verdicts.`

const judgePrompt = (ids) => `Read the lines for ids ${ids.join(',')} from ${dir}/rows.jsonl (analyzer-admitted strict-C quads {id, instruction, code, testbench, evidence}). ${RUBRIC} One verdict per id.`
const finalPrompt = (ids) => `Read the lines for ids ${ids.join(',')} from ${dir}/rows.jsonl (analyzer-admitted strict-C quads). You know nothing else about these rows. ${RUBRIC} One verdict per id.`

phase('Judge')
const detList = Array.isArray(plan.det_rejects) ? plan.det_rejects.map(d => (typeof d === 'string' ? d : d.id)) : expand(plan.det_rejects)
const detReject = new Set(detList)
const buckets = []
for (const c of plan.classes || []) for (const b of c.buckets || []) buckets.push(expand(b))
for (const g of plan.groups || []) buckets.push(expand(Array.isArray(g) || typeof g === 'string' ? g : g.ids))
const residual = expand(plan.residual).filter(i => !detReject.has(i))

const auditRes = (await parallel(buckets.map((b, k) => () =>
  opt(judgePrompt(b.slice(0, AUDIT)), 'Judge', `audit-${k}`).then(r => ({ bucket: b, r }))))).filter(Boolean)
const resRes = (await parallel(chunk(residual, BATCH).map((ids, k) => () =>
  opt(judgePrompt(ids), 'Judge', `judge-${k}`).then(r => ({ r }))))).filter(Boolean)

const verdict = {}, reason = {}
for (const { bucket, r } of auditRes) {
  const v = (r && r.verdicts) || []
  const bad = v.find(x => x.verdict === 'reject')
  const state = bad ? 'reject' : 'historical'          // a template bucket is never accepted by propagation
  for (const id of bucket) { verdict[id] = state; reason[id] = bad ? `bucket: ${bad.reason || 'audited member rejected'}` : 'template bucket' }
}
for (const { r } of resRes) for (const x of (r && r.verdicts) || []) { verdict[x.id] = x.verdict; if (x.reason) reason[x.id] = x.reason }
const accept1 = residual.filter(i => verdict[i] === 'accept')

phase('Final')
// Blind re-judge of EVERY accept, in a shuffled order so each row is judged beside different neighbours than in the first pass.
const K = Math.max(2, Math.ceil(accept1.length / BATCH))
const mixed = accept1.map((id, i) => ({ id, k: (i % K) * 1e6 + i })).sort((a, b) => a.k - b.k).map(x => x.id)
const fv = {}
const finRes = (await parallel(chunk(mixed, BATCH).map((ids, k) => () => opt(finalPrompt(ids), 'Final', `final-${k}`).then(r => ({ r }))))).filter(Boolean)
for (const { r } of finRes) for (const x of (r && r.verdicts) || []) { fv[x.id] = x; }
const accept = accept1.filter(i => (fv[i] || {}).verdict === 'accept')
const unstable = accept1.filter(i => !accept.includes(i))
const agreement = accept1.length ? accept.length / accept1.length : 1

const all = [...buckets.flat(), ...residual]
return {
  accept,
  historical: all.filter(i => verdict[i] === 'historical' || unstable.includes(i)),
  reject: all.filter(i => verdict[i] === 'reject').map(id => ({ id, reason: reason[id] || 'reject' })),
  unstable: unstable.map(id => ({ id, reason: (fv[id] || {}).reason || 'not confirmed by blind final' })),
  det_rejects: detReject.size + (plan.det_rejects_extra || 0),
  spot_agreement: agreement,
  counts: { judged: all.length, first_pass_accepts: accept1.length, accept: accept.length, unstable: unstable.length,
            historical: all.filter(i => verdict[i] === 'historical').length, reject: all.filter(i => verdict[i] === 'reject').length },
}
