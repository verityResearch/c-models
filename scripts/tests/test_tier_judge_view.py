import pytest

import tier_judge_view as tier


def teacher(**over):
    c = {'target_domain': 'english', 'behavior': 'direct', 'system': 's',
         'turns': [{'role': 'user', 'content': 'Q'}], 'response': 'A'}
    c.update(over)
    return c


def judge(**over):
    c = {'system': 's', 'task': 'T', 'independent_solve': '42', 'candidate_answer': '42',
         'verdict': 'admit', 'review': 'ok'}
    c.update(over)
    return c


def test_instruction_and_solve_context_never_expose_target():
    c = teacher(turns=[{'role': 'user', 'content': 'Q1'}, {'role': 'assistant', 'content': 'A1'},
                       {'role': 'user', 'content': 'Q2'}], response='SECRET')
    assert tier.instruction('teacher', c) == 'Q2'
    assert 'SECRET' not in tier.solve_context('teacher', c) and 'Q1' in tier.solve_context('teacher', c)
    assert tier.instruction('judge', judge()) == 'T'


@pytest.mark.parametrize('bad', [
    teacher(turns=[]), teacher(turns=[{'role': 'assistant', 'content': 'x'}]),
    teacher(target_domain='rust'), teacher(extra='x'), teacher(response=' ')])
def test_teacher_shape_refused(bad):
    with pytest.raises(ValueError):
        tier.validate('teacher', bad)


def test_judge_verdict_vocabulary():
    with pytest.raises(ValueError):
        tier.validate('judge', judge(verdict='maybe'))
    tier.validate('judge', judge(verdict='insufficient_evidence'))


def test_shape_report_holds_executable_rows():
    assert tier.shape_report('teacher', teacher(), 'b', 'v')['status'] == 'pass'
    assert tier.shape_report('teacher', teacher(code='int x;'), 'b', 'v')['status'] == 'unavailable'


def test_bridge_validates_and_prompts_tier_review():
    import fable_gpt55_transport as bridge
    c = judge()
    bridge.validate_candidate({'domain': 'judge', 'instruction': 'T'}, c)
    with pytest.raises(ValueError):
        bridge.validate_candidate({'domain': 'judge', 'instruction': 'other'}, c)
    request = {'role': 'judge', 'phase': 'review-batch', 'domain_acceptance': True,
               'task': {'id': 'x', 'domain': 'judge', 'instruction': 'T'},
               'data': {'requests': [{'id': 'x', 'instruction': 'T', 'candidate': c,
                                      'reference': {'answer': '42', 'evidence': 'e'}, 'validation': {}}]}}
    text = bridge.prompt_for(request)
    assert 'recorded judge transcript' in text and 'independent_solve' in text


def test_plan_batches_tier_domains():
    from run_frontier_history import plan
    rows = [{'id': f'{d}{i}', 'domain': d, 'origins': [{}],
             'candidate': teacher(turns=[{'role': 'user', 'content': f'Q{i}'}]) if d == 'teacher'
             else judge(task=f'T{i}')} for d in ('teacher', 'judge') for i in range(5)]
    batches = plan({'records': rows})
    assert sum(map(len, batches)) == 10 and all(len({r['domain'] for r in b}) == 1 for b in batches)


def test_tool_trace_rows_keep_calls_and_results():
    from build_tier_acceptance import project_row
    call = [{'id': 'c1', 'type': 'function', 'function': {'name': 'lookup', 'arguments': {'key': 'k'}}}]
    row = {'domain': 'english', 'target': 'english-teacher', 'behavior': 'tool_trace', 'split': 'train',
           'messages': [{'role': 'system', 'content': 's'}, {'role': 'user', 'content': 'Get k'},
                        {'role': 'assistant', 'content': '', 'tool_calls': call},
                        {'role': 'tool', 'name': 'lookup', 'tool_call_id': 'c1', 'content': '{"v":1}'},
                        {'role': 'assistant', 'content': '{"v":1}'}], 'target_turn_indices': [2, 4]}
    first, second = project_row(row, 'f', 1)
    assert first['candidate']['tool_calls'] == call and first['candidate']['response'] == ''
    assert second['candidate']['turns'][-1] == {'role': 'tool', 'name': 'lookup', 'tool_call_id': 'c1',
                                                'content': '{"v":1}'}
    for item in (first, second):
        tier.validate('teacher', item['candidate'])
        assert tier.instruction('teacher', item['candidate']) == 'Get k'
    assert 'lookup' in tier.render('teacher', first['candidate'])


def test_tier_acceptance_dedupe_is_content_only():
    from frontier_acceptance import domain_dedupe_keys
    a = {'domain': 'teacher', 'structure_id': 'same', 'candidate': teacher(turns=[{'role': 'user', 'content': 'Q1'}])}
    b = {'domain': 'teacher', 'structure_id': 'same', 'candidate': teacher(turns=[{'role': 'user', 'content': 'Q2'}])}
    ka, kb = domain_dedupe_keys(a), domain_dedupe_keys(b)
    assert len(ka) == 1 and ka[0].startswith('content:') and set(ka).isdisjoint(kb)


def test_tier_chat_rendering_targets():
    from build_teacher_datasets_from_release import tier_chat
    call = [{'id': 'c', 'type': 'function', 'function': {'name': 'f', 'arguments': {}}}]
    msgs, targets = tier_chat('teacher', teacher(response='', tool_calls=call))
    assert targets == [2] and msgs[2] == {'role': 'assistant', 'content': '', 'tool_calls': call}
    msgs, targets = tier_chat('judge', judge(review='fine. Verdict: admit.'))
    assert targets == [2, 4] and [m['role'] for m in msgs] == ['system', 'user', 'assistant', 'user', 'assistant']
    assert msgs[4]['content'].endswith('Verdict: admit.')


def test_eval_overlap_detects_tier_leak(tmp_path):
    import json as _json
    from cmsamples_eval_overlap import main
    c = judge(task='Same task?', review='r. Verdict: reject.', verdict='reject')
    payload = _json.dumps({'candidate': c})
    (tmp_path / 'd.jsonl').write_text(_json.dumps({'payload': payload}) + '\n')
    (tmp_path / 'e.jsonl').write_text(_json.dumps({'id': 'e1', 'domain': 'judge', 'candidate': c}) + '\n')
    rc = main(['--dataset', str(tmp_path / 'd.jsonl'), '--eval', str(tmp_path / 'e.jsonl'), '--domain', 'judge',
               '--out', str(tmp_path / 'o.json')])
    report = _json.loads((tmp_path / 'o.json').read_text())
    assert rc == 1 and report['overlaps'][0]['on'] == ['task', 'pair']


def test_sonnet_roles_pin_the_certified_model_alias(monkeypatch):
    import fable_gpt55_transport as bridge
    monkeypatch.setenv("ANTHROPIC_DEFAULT_SONNET_MODEL", "claude-sonnet-5-5")
    assert bridge.call_environment("teacher")["ANTHROPIC_DEFAULT_SONNET_MODEL"] == "claude-sonnet-5"
    assert bridge.call_environment("judge")["ANTHROPIC_DEFAULT_SONNET_MODEL"] == "claude-sonnet-5-5"  # codex path untouched


def test_sonnet_model_is_chosen_per_run_and_limited_to_two_ids(monkeypatch):
    import fable_gpt55_transport as bridge
    monkeypatch.setenv("CMODELS_SONNET_MODEL", "claude-sonnet-5-5")
    assert bridge.call_environment("teacher")["ANTHROPIC_DEFAULT_SONNET_MODEL"] == "claude-sonnet-5-5"
    monkeypatch.setenv("CMODELS_SONNET_MODEL", "claude-sonnet-4-6")
    with pytest.raises(ValueError):
        bridge.call_environment("teacher")
    monkeypatch.delenv("CMODELS_SONNET_MODEL")
    assert bridge.call_environment("teacher")["ANTHROPIC_DEFAULT_SONNET_MODEL"] == "claude-sonnet-5"


def test_select_admitted_rederives_rows_from_source_lines(tmp_path):
    import hashlib, json as _json
    from cli_judge_receipt import digest
    from prepare_frontier_history import project_candidate
    from select_tier_candidates import select_admitted
    row = {'instruction': 'Do x', 'reasoning': 'Because.', 'code': 'int f(void){return 1;}',
           'testbench': 'int main(void){return 0;}', 'topic': 't'}
    src = tmp_path / 's.jsonl'
    raw = _json.dumps(row).encode()
    src.write_bytes(raw + b'\n')
    cand, mapping = project_candidate('strict_c', row)
    ident = digest({'domain': 'strict_c', 'candidate': cand})
    inv = {'rows': [{'id': ident, 'domain': 'strict_c', 'kind': 'strict_admitted', 'candidate': cand,
                     'origins': [{'source_file': str(src), 'line': 1, 'row_sha256': hashlib.sha256(raw).hexdigest(),
                                  'file_sha256': 'f' * 64, 'field_mapping': mapping}]}]}
    path = tmp_path / 'inv.json'
    path.write_text(_json.dumps(inv))
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    out = select_admitted(path, h, 10)
    assert [r['id'] for r in out['records']] == [ident] and out['records'][0]['origins'][0]['raw_json'] == raw.decode()
    src.write_bytes(raw.replace(b'Do x', b'Do y') + b'\n')
    with pytest.raises(ValueError):
        select_admitted(path, h, 10)
