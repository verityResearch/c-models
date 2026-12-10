import hashlib
import json
import sqlite3

import pytest

import eval_output_scoring as eo


def case(i, mode='judge_required', expected=None):
    return {'sample_id': f's{i}', 'tier': 'T2V1', 'target_domain': 'english', 'behavior': 'direct', 'system': 'sys',
            'turns': [{'role': 'user', 'content': f'Q{i}'}], 'mode': mode, 'expected_json': expected}


def prepare(tmp_path, outputs):
    scorer = tmp_path / 'scorer.json'
    scorer.write_text(json.dumps({'eval_cases_sha256': 'e', 'cases': [case(1, 'exact_json', {'a': 1}), case(2)]}))
    out = tmp_path / 'o.jsonl'
    out.write_text(''.join(json.dumps(o) + '\n' for o in outputs))
    return scorer, out


def rec(sid, tag, output):
    return {'sample_id': sid, 'model_tag': tag, 'output': output}


def test_build_dedupes_identical_outputs_and_flags_empty(tmp_path):
    scorer, out = prepare(tmp_path, [rec('s1', 'base', '{"a":1}'), rec('s2', 'base', 'x'),
                                   rec('s1', 'ad', '{"a":1}'), rec('s2', 'ad', '  ')])
    inv = eo.build(out, scorer, tmp_path / 'inv.json')
    assert inv['scored_rows'] == 3 and inv['unique_judged_rows'] == 2 and inv['empty_outputs'] == [['s2', 'ad']]
    for row in inv['rows']:
        eo.verify_row(row)


def test_build_requires_every_case_per_tag_and_no_duplicates(tmp_path):
    scorer, out = prepare(tmp_path, [rec('s1', 'base', 'x')])
    with pytest.raises(ValueError):
        eo.build(out, scorer, tmp_path / 'inv.json')
    scorer, out = prepare(tmp_path, [rec('s1', 'base', 'x'), rec('s1', 'base', 'y')])
    with pytest.raises(ValueError):
        eo.build(out, scorer, tmp_path / 'inv.json')


def test_verify_row_detects_changed_source(tmp_path):
    scorer, out = prepare(tmp_path, [rec('s1', 'base', 'x'), rec('s2', 'base', 'y')])
    inv = eo.build(out, scorer, tmp_path / 'inv.json')
    out.write_text(out.read_text().replace('"x"', '"z"'))
    with pytest.raises(ValueError):
        eo.verify_row(inv['rows'][0])


def test_collate_reports_rates_exact_match_and_shared_verdicts(tmp_path):
    scorer, out = prepare(tmp_path, [rec('s1', 'base', '{"a":1}'), rec('s2', 'base', 'x'),
                                   rec('s1', 'ad', '{"a":2}'), rec('s2', 'ad', 'x')])
    inv_path = tmp_path / 'inv.json'
    inv = eo.build(out, scorer, inv_path)
    db = sqlite3.connect(tmp_path / 'q.sqlite3')
    db.execute('CREATE TABLE jobs (result TEXT)')
    ids = {(r['sample_id'], r['model_tag']): r['id'] for r in inv['rows']}
    status = {ids[('s1', 'base')]: 'judge_accept', ids[('s2', 'base')]: 'judge_reject', ids[('s1', 'ad')]: 'judge_reject'}
    db.execute('INSERT INTO jobs VALUES (?)', (json.dumps({'outcomes': [{'id': k, 'status': v} for k, v in status.items()]}),))
    db.commit()
    rep = eo.collate(inv_path, tmp_path / 'q.sqlite3', scorer, tmp_path / 'r.json')
    base, ad = rep['per_model']['base'], rep['per_model']['ad']
    assert base['correct_rate'] == 0.5 and base['exact_match_cases'] == {'match': 1}
    assert ad['correct_rate'] == 0.0 and ad['exact_match_cases'] == {'mismatch': 1}
    assert ad['judge_statuses']['judge_reject'] == 2  # s2 output equals base's and shares its verdict


def test_answer_candidates_reads_final_line_and_last_json_object():
    from eval_output_scoring import answer_candidates
    exp = {"missing": "m", "next_action": "n"}
    assert exp in answer_candidates('{"missing":"m","next_action":"n"}')
    assert exp in answer_candidates('Working: a\nFinal: {"missing":"m","next_action":"n"}')
    assert exp in answer_candidates('Thinking... {"x":1} then {"missing":"m","next_action":"n"}')
    assert 42 in answer_candidates("Step 1: 7\nFinal: 42")
    assert exp not in answer_candidates('I cannot say {"missing":"other","next_action":"n"}')
    assert answer_candidates("no answer here") == []
