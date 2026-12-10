import test from 'node:test';
import assert from 'node:assert/strict';
import {run, candidateBinding, terminalTeacherSchemaFailure} from '../fable-teacher-gpt55-judge.mjs';
const task = {id:'one', domain:'english', partition:'train', instruction:'Fresh finite task',
  schema_sha256:'a'.repeat(64), skills_sha256:'b'.repeat(64), validator_sha256:'c'.repeat(64)};

test('domain mode refuses absent validator before spending', async()=>{
  const h=fixture();h.domainAdmission=true;
  await assert.rejects(run([task],h), /domain validator adapter/);
  assert.equal(h.calls.length,0);
});
for (const grouped of [false,true]) {
  test(`domain evidence precedes final judge and admission (grouped=${grouped})`, async()=>{
    const h=fixture();h.domainAdmission=true;h.batchJudging=grouped;
    const events=[];
    h.verifyDomain=async(t,c,{binding})=>{
      events.push('validate:'+t.id);
      return {status:'pass',scope:'domain',binding,validator_sha256:t.validator_sha256};
    };
    h.agent=async r=>{
      h.calls.push(r);
      if(r.phase.startsWith('review')) {
        assert.equal(r.domain_acceptance,true);
        for(const row of r.data.requests ?? [r.data]) {
          assert.equal(row.validation.scope,'domain');
          assert.equal(row.validation.status,'pass');
        }
        events.push('judge');
      }
      return r.phase.endsWith('-batch') ? {cases:Object.fromEntries(r.data.requests.map(
        row=>[row.id,{verdict:'accept',reason:'checked'}]))} : {verdict:'accept',reason:'checked'};
    };
    h.admit=async(t,c,e)=>{
      assert.equal(e.verdict.verdict,'accept');
      assert.equal(e.validation.binding,candidateBinding(t,c));
      events.push('admit');return {admitted:true,binding:e.validation.binding};
    };
    const results=await run(grouped?[task,{...task,id:'two'}]:[task],h);
    assert.ok(results.every(r=>r.status==='admitted'));
    assert.ok(events.indexOf('judge')>events.indexOf('validate:one'));
    assert.ok(events.indexOf('admit')>events.indexOf('judge'));
  });
}
test('stale domain evidence cannot reach judge review or admission', async()=>{
  const h=fixture();h.domainAdmission=true;
  h.verifyDomain=async()=>({status:'pass',scope:'domain',binding:'stale',validator_sha256:task.validator_sha256});
  h.admit=async()=>{throw new Error('must not admit');};
  await assert.rejects(run([task],h), /Unbound/);
  assert.equal(h.calls.length,2);
});
test('unavailable domain evidence is not sent for model repair', async()=>{
  const h=fixture();h.domainAdmission=true;
  h.verifyDomain=async(t,c,{binding})=>({status:'unavailable',scope:'domain',binding,validator_sha256:t.validator_sha256});
  assert.equal((await run([task],h))[0].reason,'validator_unavailable');
  assert.equal(h.calls.length,2);
});
function fixture() {
  const calls=[]; let slot=0;
  return {calls, preflight:async()=>({teacher:'sonnet',judge:'gpt-5.5',effort:'low',
    turnLimitsEnforced:true,teacherReadOnlyTools:true,judgeToolsDisabled:true,sharedBudget:true}),
    reserveCall:async()=>++slot, agent:async r=>{calls.push(r);return {verdict:'accept',reason:'checked'};},
    validate:async()=>({status:'pass'}),deduplicate:async()=>true,
    admit:async()=>({admitted:false}),record:async()=>{}};
}
test('only completed schema-exhaustion errors qualify for teacher retry',()=>{
  const envelope={type:'result',is_error:true,subtype:'error_max_structured_output_retries',
    terminal_reason:'structured_output_retry_exhausted'};
  assert.equal(terminalTeacherSchemaFailure({status:1},envelope),true);
  for(const process of [{status:0},{status:null},{status:1,error:new Error('timeout')},{status:1,signal:'SIGTERM'}]) {
    assert.equal(terminalTeacherSchemaFailure(process,envelope),false);
  }
  for(const change of [{is_error:false},{type:'message'},{terminal_reason:'timeout'},
    {subtype:'other'},{structured_output:{response:'partial'}}]) {
    assert.equal(terminalTeacherSchemaFailure({status:1},{...envelope,...change}),false);
  }
});
test('one protocol retry preserves phase and reserves a fresh slot',async()=>{
  const h=fixture();let failed=false;const events=[];
  h.record=async e=>events.push(e);
  h.agent=async r=>{
    h.calls.push(r);
    if(r.role==='teacher'&&!failed){failed=true;throw Object.assign(new Error('schema'),{code:'TEACHER_SCHEMA_EXHAUSTED'});}
    return {verdict:'accept',reason:'checked'};
  };
  await run([task],h);
  assert.equal(h.calls.length,4);
  assert.equal(h.calls[2].phase,'generate');
  assert.equal(h.calls[2].protocol_retry,true);
  assert.equal(h.calls[2].data,null);
  assert.deepEqual(events.filter(e=>e.event==='reserved').map(e=>e.slot),[1,2,3,4]);
  assert.equal(events.filter(e=>e.event==='protocol_retry').length,1);
});
test('protocol retries bounded across the whole batch, including multiple teachers',async()=>{
  const h=fixture();h.batchJudging=true;let teachers=0;
  h.agent=async r=>{
    h.calls.push(r);
    if(r.role==='judge')return {cases:{one:{answer:'A'},two:{answer:'B'}}};
    if(++teachers!==2)throw Object.assign(new Error('schema'),{code:'TEACHER_SCHEMA_EXHAUSTED'});
    return {response:'candidate'};
  };
  await assert.rejects(run([task,{...task,id:'two'}],h),/schema/);
  assert.equal(teachers,3);
});
test('unknown errors and judge errors do not retry',async()=>{
  for(const role of ['teacher','judge']) {
    const h=fixture();
    h.agent=async r=>{
      h.calls.push(r);
      if(r.role===role)throw Object.assign(new Error('stop'),{code:role==='judge'?'TEACHER_SCHEMA_EXHAUSTED':'UNKNOWN'});
      return {};
    };
    await assert.rejects(run([task],h),/stop/);
    assert.equal(h.calls.filter(r=>r.role===role).length,1);
  }
});
test('uncapped Sonnet retry still stops after one protocol retry',async()=>{
  const h=fixture();let reserved=0;
  h.reserveCall=async()=>++reserved===3?1001:reserved;
  h.agent=async r=>{
    h.calls.push(r);
    if(r.role==='teacher')throw Object.assign(new Error('schema'),{code:'TEACHER_SCHEMA_EXHAUSTED'});
    return {};
  };
  await assert.rejects(run([task],h),/schema/);
  assert.equal(h.calls.filter(r=>r.role==='teacher').length,2);
  assert.equal(h.calls.length,3);
});
test('diagnostic approval cannot invoke an admission writer',async()=>{
  const h=fixture();let writes=0;
  h.admit=async()=>{writes++;return {admitted:true};};
  assert.equal((await run([task],h))[0].status,'quarantined');
  assert.equal(writes,0);
});
test('candidate mutation during judge review cannot reach admission',async()=>{
  const h=fixture();h.domainAdmission=true;
  h.verifyDomain=async(t,c,{binding})=>({status:'pass',scope:'domain',binding,validator_sha256:t.validator_sha256});
  h.agent=async r=>{
    if(r.phase==='review')r.data.candidate.response='changed after verification';
    return {verdict:'accept',reason:'ok'};
  };
  h.admit=async()=>{throw new Error('must not write');};
  await assert.rejects(run([task],h), /evidence changed/);
});
test('receipt must bind the admitted candidate',async()=>{
  const h=fixture();h.domainAdmission=true;
  h.verifyDomain=async(t,c,{binding})=>({status:'pass',scope:'domain',binding,validator_sha256:t.validator_sha256});
  h.admit=async()=>({admitted:true,binding:'wrong'});
  await assert.rejects(run([task],h), /another candidate/);
});
test('independent low-effort judge precedes teacher; admission stays separate', async()=>{
  const h=fixture(); const result=await run([task],h);
  assert.equal(result[0].status,'quarantined');
  assert.deepEqual(h.calls.map(x=>[x.model,x.phase,x.maxTurns]),[
    ['gpt-5.5','independent-solve',100],['sonnet','generate',50],['gpt-5.5','review',100]]);
  assert.ok(h.calls.every(x=>x.effort==='low'));
  assert.deepEqual(h.calls[1].tools,['Read','Glob','Grep','mcp__cmodels_factory__list_families','mcp__cmodels_factory__factory_example']);
  assert.ok(h.calls.filter(x=>x.role==='judge').every(x=>x.tools.length===0));
});
test('unknown effort fails before calls',async()=>{
  const h=fixture();h.preflight=async()=>({effort:'unknown'});
  await assert.rejects(run([task],h));assert.equal(h.calls.length,0);
});
test('budget exhausted fails before model call',async()=>{
  const h=fixture();h.reserveCall=async()=>1001;
  await assert.rejects(run([task],h));assert.equal(h.calls.length,0);
});
test('validator unavailable never calls review or admission',async()=>{
  const h=fixture();h.validate=async()=>({status:'unavailable'});
  assert.equal((await run([task],h))[0].reason,'validator_unavailable');assert.equal(h.calls.length,2);
});
test('repairs bounded to two',async()=>{
  const h=fixture();h.validate=async()=>({status:'fail'});
  await run([task],h);assert.equal(h.calls.filter(x=>x.phase==='repair').length,2);
});
test('holdouts rejected before calls',async()=>{
  const h=fixture();await assert.rejects(run([{...task,partition:'eval'}],h));
  assert.equal(h.calls.length,0);
});
test('four cases use six calls with independent references first',async()=>{
  const h=fixture();h.batchJudging=true;
  h.agent=async r=>{h.calls.push(r);return r.phase.endsWith('-batch')?
    {cases:Object.fromEntries(r.data.requests.map(x=>[x.id,{verdict:'accept',reason:'checked'}]))}:
    {response:'candidate'};};
  const result=await run([0,1,2,3].map(i=>({...task,id:String(i)})),h);
  assert.equal(result.length,4);assert.equal(h.calls.length,6);
  assert.equal(h.calls[0].phase,'independent-solve-batch');
  assert.equal(h.calls[5].phase,'review-batch');
  assert.ok(h.calls[0].data.requests.every(x=>!Object.hasOwn(x,'candidate')));
});
test('missing batch reference fails before teachers',async()=>{
  const h=fixture();h.batchJudging=true;h.agent=async r=>{h.calls.push(r);return {cases:{}};};
  await assert.rejects(run([{...task,id:'a'},{...task,id:'b'}],h));
  assert.equal(h.calls.length,1);
});
test('cross-domain batching refused before calls',async()=>{
  const h=fixture();h.batchJudging=true;
  await assert.rejects(run([task,{...task,id:'b',domain:'strict_c'}],h));assert.equal(h.calls.length,0);
});
test('group repair only repeats the affected teacher and review',async()=>{
  const h=fixture();h.batchJudging=true;
  h.agent=async r=>{
    h.calls.push(r);
    if(r.phase==='independent-solve-batch')return {cases:{a:{answer:'A'},b:{answer:'B'}}};
    if(r.phase==='review-batch')return {cases:{a:{verdict:'accept',reason:'ok'},b:{verdict:'repair',reason:'fix'}}};
    if(r.phase==='review')return {verdict:'accept',reason:'fixed'};
    return {response:'candidate'};
  };
  await run([{...task,id:'a'},{...task,id:'b'}],h);
  assert.equal(h.calls.length,6);
  assert.deepEqual(h.calls.slice(-2).map(x=>[x.phase,x.task.id]),[['repair','b'],['review','b']]);
  assert.deepEqual(h.calls.at(-1).data.reference,{answer:'B'});
});
