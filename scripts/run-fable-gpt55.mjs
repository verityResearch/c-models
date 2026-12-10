#!/usr/bin/env node
// Single semantic judge; signed corpus publication remains a separate host action.
import {spawnSync} from 'node:child_process';
import {readFileSync, writeFileSync, appendFileSync, unlinkSync, existsSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {fileURLToPath} from 'node:url';
import {resolve, dirname, join} from 'node:path';
import {run, policy, terminalTeacherSchemaFailure} from './fable-teacher-gpt55-judge.mjs';

const [tasksPath, outputPath, mode] = process.argv.slice(2);
if (!tasksPath || !outputPath || !['--preview', '--execute', '--preflight'].includes(mode)) {
  throw new Error('Usage: node scripts/run-fable-gpt55.mjs TASKS.json OUTPUT --preview|--preflight|--execute');
}
const inputTasks = JSON.parse(readFileSync(tasksPath, 'utf8'));
const output = resolve(outputPath);
const bridge = fileURLToPath(new URL('./fable_gpt55_transport.py', import.meta.url));
const repo = dirname(dirname(bridge));
const python = join(repo, '.ci-venv/bin/python');
const hash = x => createHash('sha256').update(x).digest('hex');
function invoke(action, payload) {
  const result = spawnSync(python, [bridge, action, output], {
    input: JSON.stringify(payload), encoding: 'utf8', timeout: 330000, maxBuffer: 8*1024*1024});
  if (result.error || result.status !== 0) {
    const error = new Error(`Bridge ${action} failed; private logs: ${output}`);
    // Only a completed synchronous teacher invocation can qualify, never a timeout.
    if (action === 'agent' && payload.request.role === 'teacher'
        && !existsSync(join(payload.work, 'result.json'))) {
      let envelope;
      try { envelope = JSON.parse(readFileSync(join(payload.work, 'stdout.log'), 'utf8')); }
      catch { /* Missing or partial output is not retry evidence. */ }
      if (terminalTeacherSchemaFailure(result, envelope)) error.code = 'TEACHER_SCHEMA_EXHAUSTED';
    }
    throw error;
  }
  return JSON.parse(result.stdout);
}
const tasks = invoke('prepare', inputTasks);
if (mode === '--preview') {
  console.log(JSON.stringify({policy, tasks: tasks.length, mode: 'single_judge_domain_review',
    verified: false, training_eligible: false, calls: 'zero; preview only'}, null, 2));
} else {
  if (existsSync(output)) throw new Error('Output already exists; choose a fresh directory');
  let reservation;
  const seen = new Set();
  const host = {
    domainAdmission: true,
    batchJudging: true,
    preflight: async () => {
      const ready=invoke('preflight', {});
      writeFileSync(join(output,'tasks.json'),JSON.stringify(tasks),{flag:'wx',mode:0o600});
      if (mode === '--execute') invoke('claim-tasks', {});
      return ready;
    },
    reserveCall: async request => {reservation=invoke('reserve', request);return reservation.slot;},
    agent: async request => invoke('agent', {request, work: reservation.work}),
    validate: async (task, candidate) => invoke('validate', {task, candidate}),
    verifyDomain: async (task, candidate) => invoke('verify-domain', {task, candidate}),
    deduplicate: async (task, candidate) => {
      const key=hash(JSON.stringify(candidate));if(seen.has(key))return false;seen.add(key);return true;
    },
    admit: async () => ({admitted:false, reason:'Domain review complete; authenticated owner-signed corpus publication pending'}),
    record: async event => appendFileSync(join(output,'events.jsonl'),
      JSON.stringify({at:new Date().toISOString(),sha256:hash(JSON.stringify(event)),event})+'\n', {mode:0o600}),
  };
  try {
    const result = mode === '--preflight' ? await host.preflight() : await run(tasks, host);
    writeFileSync(join(output,'result.json'),JSON.stringify({result, verified:false,
      training_eligible:false, dedup_scope:'exact within this run only',
      validation_scope:'Deterministic domain evidence and single semantic judge; unsigned results remain quarantined', policy},null,2)+'\n',{flag:'wx',mode:0o600});
    unlinkSync(join(output,'INCOMPLETE'));
    console.log(JSON.stringify({output,status:mode==='--preflight'?'preflight_complete':'diagnostic_complete'}));
  } catch(error) {
    if(existsSync(output))writeFileSync(join(output,'failure.json'),JSON.stringify({status:'failed',
      verified:false,error:String(error.message)}),{flag:'wx',mode:0o600});
    throw error;
  }
}
