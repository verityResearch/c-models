import json

import pytest

from build_tier_acceptance import build, project_row


def row(domain='english', split='train', target=None, **over):
    base = {'domain': domain, 'tier': 'T2V1', 'target': target or domain + '-teacher', 'split': split,
            'behavior': 'direct',
            'messages': [{'role': 'system', 'content': 's'}, {'role': 'user', 'content': 'Question'},
                         {'role': 'assistant', 'content': 'Answer'}], 'target_turn_indices': [2],
            'split_group': 'g', 'structure_id': 's'}
    base.update(over)
    return base


def judge_row(verdict='admit'):
    return row(target='judge', behavior='review', messages=[
        {'role': 'system', 'content': 'judge'}, {'role': 'user', 'content': 'Task?'},
        {'role': 'assistant', 'content': '[independent_solve] 42'},
        {'role': 'user', 'content': 'Candidate answer to review: 42'},
        {'role': 'assistant', 'content': f'Matches. Verdict: {verdict}.'}], target_turn_indices=[2, 4])


def test_project_preserves_coordinates_and_reasoning_label(tmp_path):
    path = tmp_path / 'T2V1' / 'strict-c-teacher' / 'train.jsonl'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(row('strict_c')) + '\n')
    result = build(tmp_path, tmp_path / 'inventory.json')
    item = result['rows'][0]
    assert item['domain'] == 'teacher' and item['candidate']['target_domain'] == 'strict_c'
    assert item['origins'][0]['line'] == 1
    assert item['candidate']['evidence_mode'] == 'reasoning_only'


def test_project_extracts_explicit_executable_fields():
    value = row('strict_c', code='int main(void){return 0;}', testbench='int main(void){return 0;}')
    [item] = project_row(value, 'fixture.jsonl', 4)
    assert item['candidate']['evidence_mode'] == 'sandbox_candidate'
    assert item['candidate']['code'].startswith('int main')


def test_teacher_multi_target_rows_split_and_keep_context():
    value = row(messages=[{'role': 'system', 'content': 's'}, {'role': 'user', 'content': 'Q1'},
                          {'role': 'assistant', 'content': 'A1'}, {'role': 'user', 'content': 'fix it'},
                          {'role': 'assistant', 'content': 'A2'}], target_turn_indices=[2, 4], behavior='repair')
    a, b = project_row(value, 'f', 1)
    assert a['candidate']['response'] == 'A1' and b['candidate']['response'] == 'A2'
    assert [t['content'] for t in b['candidate']['turns']] == ['Q1', 'A1', 'fix it']


def test_judge_rows_become_judge_domain_with_parsed_verdict():
    [item] = project_row(judge_row('reject'), 'f', 1)
    c = item['candidate']
    assert item['domain'] == 'judge' and c['verdict'] == 'reject'
    assert c['task'] == 'Task?' and c['candidate_answer'].endswith('42') and c['independent_solve'].endswith('42')


def test_judge_without_verdict_refused():
    bad = judge_row()
    bad['messages'][-1]['content'] = 'Looks fine.'
    with pytest.raises(ValueError):
        project_row(bad, 'f', 1)


def test_cmsamples_content_key_is_deduped(tmp_path):
    source = tmp_path / 'T2V1' / 'english-teacher' / 'train.jsonl'
    source.parent.mkdir(parents=True)
    value = row(id='same')
    source.write_text(json.dumps(value) + '\n')
    from frontier_acceptance import domain_content_key
    [candidate] = project_row(value, source, 1)
    key = domain_content_key(candidate)
    cm = tmp_path / 'cmSamples' / 'catalog'
    cm.mkdir(parents=True)
    (cm / 'catalog.jsonl').write_text(json.dumps({'content_key': key, 'family_key': 'f', 'domain': 'teacher'}) + '\n')
    result = build(tmp_path, tmp_path / 'out.json', cmsamples=tmp_path / 'cmSamples')
    assert result['rows'][0]['dedupe_of'] == 'cmSamples'


def test_family_is_recorded_not_capped_at_candidate_stage(tmp_path):
    source = tmp_path / 'T2V1' / 'english-teacher' / 'train.jsonl'
    source.parent.mkdir(parents=True)
    rows = [row(id=f'r{i}', messages=[{'role': 'system', 'content': 's'}, {'role': 'user', 'content': f'Q{i}'},
                                     {'role': 'assistant', 'content': f'A{i}'}]) for i in range(7)]
    source.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    result = build(tmp_path, tmp_path / 'out.json')
    unique = [r for r in result['rows'] if not r.get('dedupe_of')]
    assert len(unique) == 7 and len({r['family_key'] for r in unique}) == 1
