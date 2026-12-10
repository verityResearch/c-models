import pytest
from audit_frontier_sources import audit_sources, recover_origins, sha256, strict_json


def source(path, raw, host='hp'):
    path.write_bytes(raw)
    return {'host': host, 'path': str(path), 'sha256': sha256(raw)}


def test_hashes_exact_bytes_and_separates_parse_errors(tmp_path):
    raw = b'{"response":"ok"}\n\n{broken}\n[1]\n{"x":1,"x":2}\n{"x":NaN}\n'
    item = source(tmp_path/'rows.jsonl', raw)
    report = audit_sources({'source_files': [item]}, 'hp')
    assert report['parsed_objects'] == 1
    assert report['parse_errors'] == 4
    row = report['sources'][0]
    assert row['actual_sha256'] == sha256(raw)
    assert row['blank_lines'] == 1
    assert [e['line'] for e in row['parse_errors']] == [3, 4, 5, 6]
    assert report['calls_spent'] == 0
    assert report['training_eligible'] is False


def test_missing_mismatch_and_other_hosts_are_not_parsed(tmp_path):
    item = source(tmp_path/'rows.jsonl', b'{}\n')
    altered = {**item, 'sha256': '0'*64}
    missing = {**item, 'path': str(tmp_path/'missing')}
    other = {**missing, 'host': 'swan'}
    report = audit_sources({'source_files': [altered, missing, other]}, 'hp')
    assert report['counts'] == {'hash_mismatch': 1, 'missing_or_nonregular': 1, 'other_host_not_read': 1}
    assert report['parsed_objects'] == 0


def test_duplicate_source_identity_refused(tmp_path):
    item = source(tmp_path/'rows.jsonl', b'{}')
    with pytest.raises(ValueError, match='Repeated'):
        audit_sources({'source_files': [item, item]}, 'hp')


def test_symlink_refused(tmp_path):
    item = source(tmp_path/'rows.jsonl', b'{}')
    link = tmp_path/'link'
    link.symlink_to(tmp_path/'rows.jsonl')
    item['path'] = str(link)
    assert audit_sources({'source_files': [item]}, 'hp')['counts'] == {'missing_or_nonregular': 1}


def test_invalid_utf8_is_parse_error(tmp_path):
    item = source(tmp_path/'rows.jsonl', b'\xff\n')
    assert audit_sources({'source_files': [item]}, 'hp')['parse_errors'] == 1


def test_strict_json_rejects_duplicate_keys_and_constants():
    for raw in ['{"a":1,"a":2}', '{"a":Infinity}']:
        with pytest.raises(ValueError):
            strict_json(raw)


def recovery_fixture(tmp_path):
    raw = b'{"response": "original", "reasoning":"unchanged"}'
    item = source(tmp_path/'rows.jsonl', raw+b'\n')
    origin = {'host': 'hp', 'path': item['path'], 'line': 1,
              'file_sha256': item['sha256'], 'row_sha256': sha256(raw)}
    return {'results': [{'id': 'upstream-label', 'domain': 'english', 'origins': [origin]}]}, raw


def test_recovery_preserves_exact_bytes_and_origin(tmp_path):
    manifest, raw = recovery_fixture(tmp_path)
    report = recover_origins(manifest, 'hp')
    assert report['errors'] == []
    assert report['unique_peer_ids_recovered'] == 1
    assert report['recovered'][0]['raw_json'].encode() == raw
    assert report['recovered'][0]['origin'] == manifest['results'][0]['origins'][0]
    assert report['training_eligible'] is False


@pytest.mark.parametrize('change', [
    {'file_sha256': '0'*64}, {'row_sha256': '0'*64}, {'line': 0}, {'line': True}, {'line': 2}])
def test_recovery_refuses_stale_or_invalid_coordinates(tmp_path, change):
    manifest, _ = recovery_fixture(tmp_path)
    manifest['results'][0]['origins'][0].update(change)
    report = recover_origins(manifest, 'hp')
    assert not report['recovered']
    assert len(report['errors']) == 1


def test_recovery_does_not_read_other_host(tmp_path):
    manifest, _ = recovery_fixture(tmp_path)
    manifest['results'][0]['origins'][0].update(host='swan', path='/absent')
    report = recover_origins(manifest, 'hp')
    assert len(report['other_host_origins']) == 1
    assert not report['errors']
    assert not report['recovered']
