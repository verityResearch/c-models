import json
import sqlite3
import pytest
import export_frontier_training as exporter


def fixture(tmp_path, monkeypatch, **changes):
    candidate = {'instruction':'P is true. Is P true?', 'response':'Yes', 'evidence':'Premise P'}
    identity = exporter.digest(candidate)
    record = {'kind':exporter.NAMESPACE,'accepted':True,'judge_verdict':{'verdict':'accept'},
        'domain_report':{'status':'pass'},'task':{'domain':'english','historical_origins':[{'test':'origin'}]},
        'candidate':candidate,'sample_sha256':identity,'binding':'bound','training_eligible':False}
    record.update(changes)
    database=tmp_path/'accepted.sqlite3'
    with sqlite3.connect(database) as c:
        c.execute('CREATE TABLE accepted_samples (sample_sha256 TEXT,binding TEXT,record BLOB,owner_signature BLOB)')
        c.execute('INSERT INTO accepted_samples VALUES (?,?,?,?)',
                  (identity,'bound',json.dumps(record).encode(),b'signed'))
    checked=[]
    monkeypatch.setattr(exporter,'verify_owner_signature',lambda raw,sig:checked.append((raw,sig)))
    monkeypatch.setattr(exporter,'candidate_binding',lambda task,candidate:'bound')
    return database,checked


def test_original_unchanged_and_proof_preserved(tmp_path,monkeypatch):
    database,checked=fixture(tmp_path,monkeypatch)
    before=database.read_bytes()
    rows,proofs,aliases=exporter.collect(database)
    assert len(checked)==len(rows)==len(proofs)==1
    assert aliases == []
    assert rows[0]['training_eligible'] is True
    assert 'independent_evaluation_eligible' not in rows[0]
    assert database.read_bytes()==before
    import base64
    assert json.loads(base64.b64decode(proofs[0]['record_base64']))['training_eligible'] is False


def test_family_quota_keeps_five_and_preserves_every_proof(tmp_path, monkeypatch):
    database,_=fixture(tmp_path,monkeypatch)
    with sqlite3.connect(database) as connection:
        template=json.loads(connection.execute('SELECT record FROM accepted_samples').fetchone()[0])
        connection.execute('DELETE FROM accepted_samples')
        for index in range(7):
            record=json.loads(json.dumps(template))
            record['candidate']['instruction']=f'variant {index}'
            record['sample_sha256']=exporter.digest(record['candidate'])
            record['binding']=f'bound-{index}'
            connection.execute('INSERT INTO accepted_samples VALUES (?,?,?,?)',
                (record['sample_sha256'],record['binding'],json.dumps(record).encode(),b'signed'))
    monkeypatch.setattr(exporter,'candidate_binding',lambda task,candidate:
                        f"bound-{candidate['instruction'].split()[-1]}")
    monkeypatch.setattr(exporter,'domain_family_key',lambda record:'one-structure')
    rows,proofs,aliases=exporter.collect(database)
    assert len(rows)==exporter.FAMILY_QUOTA
    assert len(proofs)==7
    assert len(aliases)==2
    assert {alias['revocation_reason'] for alias in aliases}=={'family_quota_exceeded'}


@pytest.mark.parametrize('changes',[{'accepted':False},{'judge_verdict':{'verdict':'uncertain'}},
    {'domain_report':{'status':'unavailable'}},{'sample_sha256':'wrong'},{'binding':'wrong'}])
def test_reject_invalid_acceptance(tmp_path,monkeypatch,changes):
    database,_=fixture(tmp_path,monkeypatch,**changes)
    with pytest.raises(ValueError):exporter.collect(database)


def test_signature_failure_stops_release(tmp_path,monkeypatch):
    database,_=fixture(tmp_path,monkeypatch)
    def reject(*args):raise ValueError('invalid signature')
    monkeypatch.setattr(exporter,'verify_owner_signature',reject)
    with pytest.raises(ValueError):exporter.export(database,tmp_path/'output','key',exporter.DECISION)
    assert not (tmp_path/'output').exists()


def test_signing_failure_retains_incomplete(tmp_path,monkeypatch):
    database,_=fixture(tmp_path,monkeypatch)
    def reject(*args):raise ValueError('signing unavailable')
    monkeypatch.setattr(exporter,'_sign',reject)
    with pytest.raises(ValueError):exporter.export(database,tmp_path/'output','key',exporter.DECISION)
    assert (tmp_path/'output/INCOMPLETE').is_file()
    with pytest.raises(ValueError):exporter.export(database,tmp_path/'output','key',exporter.DECISION)


def test_success_binds_files_and_requires_decision(tmp_path,monkeypatch):
    database,_=fixture(tmp_path,monkeypatch)
    monkeypatch.setattr(exporter,'_sign',lambda value,key:(json.dumps(value).encode(),b'signature'))
    with pytest.raises(ValueError):exporter.export(database,tmp_path/'output','key','wrong-decision')
    result=exporter.export(database,tmp_path/'output','key',exporter.DECISION)
    assert result['rows']==1
    assert not (tmp_path/'output/INCOMPLETE').exists()
    manifest=json.loads((tmp_path/'output/manifest.json').read_bytes())
    for name,expected in manifest['files'].items():
        assert exporter.hashlib.sha256((tmp_path/'output'/name).read_bytes()).hexdigest()==expected
    assert (tmp_path/'output/manifest.json.sig').read_bytes()==b'signature'


def test_empty_store_refused(tmp_path,monkeypatch):
    database,_=fixture(tmp_path,monkeypatch)
    with sqlite3.connect(database) as c:c.execute('DELETE FROM accepted_samples')
    with pytest.raises(ValueError):exporter.collect(database)


def test_normalized_duplicate_is_exported_as_explicit_alias(tmp_path, monkeypatch):
    database,_=fixture(tmp_path,monkeypatch)
    with sqlite3.connect(database) as connection:
        raw = json.loads(connection.execute('SELECT record FROM accepted_samples').fetchone()[0])
        raw['candidate']['response'] = '  YES  '
        raw['candidate']['instruction'] = 'p IS true. is p TRUE?'
        raw['candidate']['evidence'] = 'premise   p'
        identity = exporter.digest(raw['candidate'])
        raw['sample_sha256'] = identity
        raw['binding'] = 'bound'
        connection.execute('INSERT INTO accepted_samples VALUES (?,?,?,?)',
                           (identity, 'bound', json.dumps(raw).encode(), b'signed'))
    rows, proofs, aliases = exporter.collect(database)
    assert len(rows) == 1
    assert len(proofs) == 2
    assert len(aliases) == 1
    with sqlite3.connect(database) as connection:
        identities = {row[0] for row in connection.execute('SELECT sample_sha256 FROM accepted_samples')}
    assert aliases[0]['representative_sample_sha256'] in identities
    assert aliases[0]['duplicate_sample_sha256'] in identities
    assert aliases[0]['duplicate_sample_sha256'] != aliases[0]['representative_sample_sha256']


def test_export_manifest_binds_deduplication_alias_ledger(tmp_path, monkeypatch):
    database,_=fixture(tmp_path,monkeypatch)
    monkeypatch.setattr(exporter,'_sign',lambda value,key:(json.dumps(value).encode(),b'signature'))
    result=exporter.export(database,tmp_path/'output','key',exporter.DECISION)
    manifest=json.loads((tmp_path/'output/manifest.json').read_bytes())
    assert manifest['deduplicated_aliases'] == 0
    assert manifest['revoked_rows'] == 0
    assert manifest['accepted_rows_considered'] == result['rows']
    assert 'deduplication-aliases.jsonl' in manifest['files']


def test_deduplicated_acceptance_is_explicitly_revoked(tmp_path, monkeypatch):
    database,_=fixture(tmp_path,monkeypatch)
    with sqlite3.connect(database) as connection:
        raw = connection.execute('SELECT record FROM accepted_samples').fetchone()[0]
        duplicate = json.loads(raw)
        duplicate['candidate'] = {**duplicate['candidate'], 'variant': 1}
        duplicate['sample_sha256'] = exporter.digest(duplicate['candidate'])
        duplicate['binding'] = 'duplicate-bound'
        connection.execute('INSERT INTO accepted_samples VALUES (?,?,?,?)',
            (duplicate['sample_sha256'], duplicate['binding'],
             json.dumps(duplicate).encode(), b'duplicate-signature'))
    monkeypatch.setattr(exporter, 'candidate_binding',
        lambda task,candidate: 'duplicate-bound' if candidate.get('variant') == 1 else 'bound')
    monkeypatch.setattr(exporter, 'domain_content_key', lambda record: 'same-content')
    monkeypatch.setattr(exporter, 'domain_family_key', lambda record: 'same-family')
    rows, proofs, aliases = exporter.collect(database)
    assert len(rows) == len(aliases) == 1
    assert len(proofs) == 2
    assert aliases[0]['revoked'] is True
    assert aliases[0]['revocation_reason'] == 'duplicate_content'
    assert aliases[0]['revocation_scope'] == 'training_projection'
    assert aliases[0]['training_eligible'] is False
