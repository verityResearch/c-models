import json
import pytest
from audit_frontier_sources import sha256
from prepare_frontier_history import build_inventory, project_candidate


def recovered(peer, source, host='hp'):
    raw = json.dumps(source)
    return {'status': 'exact_source_recovered', 'peer_id': peer, 'domain': 'english',
            'raw_json': raw, 'origin': {'host': host, 'path': '/source', 'line': 1,
                                      'row_sha256': sha256(raw.encode())}}


def test_projection_preserves_text_and_names_evidence_origin():
    source = {'instruction': ' task ', 'response': ' 42\n'}
    candidate, fields = project_candidate('english', source)
    assert candidate == {**source, 'evidence': source['response']}
    assert fields['evidence'] == 'response'
    code = {'instruction': 'task', 'code': 'code', 'testbench': 'tests', 'reasoning': 'x'*2000}
    candidate, fields = project_candidate('strict_c', code)
    assert candidate['evidence'] == code['reasoning']
    assert fields['evidence'] == 'reasoning'


def test_nested_projection_and_conflicts():
    candidate, fields = project_candidate('english', {'candidate': {'instruction': 'task', 'response': 'ok', 'evidence': 'proof'}})
    assert fields['instruction'] == 'candidate.instruction'
    assert candidate['evidence'] == 'proof'
    with pytest.raises(ValueError, match='Conflicting'):
        project_candidate('english', {'instruction': 'task', 'response': 'ok', 'evidence': 'a', 'reasoning': 'b'})
    with pytest.raises(ValueError, match='domain conflicts'):
        project_candidate('english', {'domain': 'strict_c'})


def test_exact_dedup_keeps_origins_and_raw_source_metadata():
    a = recovered('a', {'instruction': 'task', 'response': 'ok', 'family': 'original'})
    b = recovered('b', {'instruction': 'task', 'response': 'ok', 'family': 'renamed'})
    report = {'manifest_sha256': 'a'*64, 'host': 'hp', 'errors': [], 'recovered': [a,b]}
    result = build_inventory([report])
    assert result['unique_candidates'] == 1
    assert len(result['records'][0]['origins']) == 2
    assert result['records'][0]['peer_ids'] == ['a', 'b']
    assert result['training_eligible'] is False
    assert not result['errors']


def test_report_pin_and_row_hash_are_required():
    with pytest.raises(ValueError, match='one exact manifest'):
        build_inventory([{'manifest_sha256':'a'}, {'manifest_sha256':'b'}])
    row = recovered('a', {'instruction': 'task', 'response': 'ok'})
    row['raw_json'] += ' '
    result = build_inventory([{'manifest_sha256':'a', 'host':'hp', 'errors':[], 'recovered':[row]}])
    assert result['unique_candidates'] == 0
    assert 'hash mismatch' in result['errors'][0]['error']


def test_peer_identity_conflict_visible_and_long_evidence_never_truncated():
    rows = [recovered('a', {'instruction':'task','response':text}) for text in ['ok','x'*1300]]
    result = build_inventory([{'manifest_sha256':'a', 'host':'hp', 'errors':[], 'recovered':rows}])
    assert len(result['peer_id_content_conflicts']['a']) == 2
    assert len(result['records'][1]['candidate']['evidence']) == 1300
    assert result['records'][1]['projection_issues']
