import copy
import json
import sqlite3
from contextlib import closing
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PrivateFormat, PublicFormat, NoEncryption
import frontier_acceptance as acceptance
from cli_judge_receipt import capture_observation, sign_observation
from fable_gpt55_transport import SEMANTIC_CHECKS
from judge_review_consumer import candidate_binding


@pytest.fixture
def bundle(tmp_path, monkeypatch, request):
    partition = getattr(request, 'param', 'train')
    judge, owner = Ed25519PrivateKey.generate(), Ed25519PrivateKey.generate()
    owner_path = tmp_path / "owner"
    owner_path.write_bytes(owner.private_bytes(Encoding.PEM, PrivateFormat.OpenSSH, NoEncryption()))
    owner_path.chmod(0o600)
    monkeypatch.setattr(acceptance, "OWNER_PUBLIC_KEY", owner.public_key().public_bytes(Encoding.OpenSSH, PublicFormat.OpenSSH).decode())
    monkeypatch.setattr(acceptance, "load_certified_judge_key", lambda *a, **k: judge.public_key())
    task = {"id": "one", "domain": "english", "partition": "train", "instruction": "Given P, does P follow?", "validator_sha256": "d" * 64}
    candidate = {"instruction": task["instruction"], "response": "Yes.", "evidence": "P is given."}
    if partition == 'review':
        task.update(partition='review', training_eligible=False,
                    historical_candidate_sha256=acceptance.digest(candidate),
                    historical_origins=[{'source':'test fixture'}])
    report = {"scope": "domain", "status": "pass", "binding": candidate_binding(task, candidate), "validator_sha256": "d" * 64}
    request = {"role": "judge", "phase": "review", "domain_acceptance": True, "task": task,
               "data": {"candidate": candidate, "validation": report}}
    result = {"verdict": "accept", "reason": "Direct premise.", "semantic_checks": {
        name: {"status": "pass", "evidence": "P is a premise."} for name in SEMANTIC_CHECKS}}
    transcripts = {name: b"fixture" for name in ("stdin", "stdout", "command", "schema")}
    transcripts.update(stderr=b"model: gpt-5.5\nreasoning effort: low\n", final_message=json.dumps(result).encode())
    observation = capture_observation(request=request, result=result, cli_sha256="a"*64,
        source_pins={"source": "b"*64}, transcripts=transcripts, nonce="c"*64)
    envelope = sign_observation(observation, private_key=judge, key_id="fixture")
    return owner_path, dict(record_path="fixture", signature_path="fixture", expected_key_id="fixture",
        expected_public_key_sha256="e"*64, expected_source_pins={"source": "b"*64}, expected_cli_sha256="a"*64,
        envelope=envelope, observation=observation, request=request, result=result,
        cases={"one": (task, candidate)}, domain_reports={"one": report})


def test_authenticated_retry_does_not_sign_or_write(tmp_path, bundle, monkeypatch):
    owner, evidence = bundle
    with closing(sqlite3.connect(tmp_path / 'accepted.sqlite')) as db:
        assert not acceptance.already_committed(database=db, **evidence)
        acceptance.commit_records(database=db, owner_key_path=owner, **evidence)
        monkeypatch.setattr(acceptance, '_sign', lambda *a: pytest.fail('Retry must not sign'))
        assert acceptance.already_committed(database=db, **evidence)
        assert not db.in_transaction
        assert db.execute('SELECT COUNT(*) FROM accepted_samples').fetchone() == (1,)


@pytest.mark.parametrize('bundle', ['review'], indirect=True)
def test_historical_acceptance_is_signed_but_not_training_eligibility(tmp_path,bundle):
    owner,evidence=bundle
    with closing(sqlite3.connect(tmp_path/'history.sqlite')) as db:
        result=acceptance.commit_records(database=db,owner_key_path=owner,**evidence)
        assert result['admitted'] is True
        raw,signature=db.execute('SELECT record,owner_signature FROM accepted_samples').fetchone()
        record=json.loads(raw)
        assert record['accepted'] is True
        assert record['training_eligible'] is False
        assert record['acceptance_scope']=='historical_review'
        acceptance.verify_owner_signature(raw,signature)
        assert acceptance.already_committed(database=db,**evidence)


@pytest.mark.parametrize('fault', ['signature', 'record', 'identity', 'missing', 'receipt'])
def test_retry_rejects_corrupted_existing_admission(tmp_path, bundle, fault):
    owner, evidence = bundle
    with closing(sqlite3.connect(tmp_path / 'accepted.sqlite')) as db:
        acceptance.commit_records(database=db, owner_key_path=owner, **evidence)
        sql = {'signature': "UPDATE accepted_samples SET owner_signature=x'00'",
               'record': "UPDATE accepted_samples SET record=x'00'",
               'identity': "UPDATE accepted_samples SET sample_sha256='wrong'",
               'missing': 'DELETE FROM accepted_samples',
               'receipt': "UPDATE accepted_reviews SET receipt_sha256='wrong'"}[fault]
        db.execute(sql)
        db.commit()
        with pytest.raises(ValueError):
            acceptance.already_committed(database=db, **evidence)
        assert not db.in_transaction


def test_retry_authenticates_incoming_evidence_even_when_stored(tmp_path, bundle):
    owner, evidence = bundle
    with closing(sqlite3.connect(tmp_path / 'accepted.sqlite')) as db:
        acceptance.commit_records(database=db, owner_key_path=owner, **evidence)
        evidence['result']['reason'] = 'tampered'
        with pytest.raises(ValueError):
            acceptance.already_committed(database=db, **evidence)


def test_sign_store_and_replay_rollback(tmp_path, bundle):
    owner, evidence = bundle
    with closing(sqlite3.connect(tmp_path / "accepted.sqlite")) as db:
        result = acceptance.commit_records(database=db, owner_key_path=owner, **evidence)
        assert result["admitted"] and result["count"] == 1
        raw, signature = db.execute("SELECT record, owner_signature FROM accepted_samples").fetchone()
        assert json.loads(raw)["candidate"]["response"] == "Yes."
        assert signature.startswith(b"-----BEGIN SSH SIGNATURE-----")
        with pytest.raises(sqlite3.IntegrityError):
            acceptance.commit_records(database=db, owner_key_path=owner, **evidence)
        assert db.execute("SELECT count(*) FROM accepted_samples").fetchone()[0] == 1
        assert db.execute("SELECT count(*) FROM accepted_reviews").fetchone()[0] == 1


def test_normalized_domain_duplicate_rolls_back_new_review(tmp_path, bundle):
    owner, evidence = bundle
    with closing(sqlite3.connect(tmp_path / "accepted.sqlite")) as db:
        acceptance.commit_records(database=db, owner_key_path=owner, **evidence)
        raw, signature = db.execute(
            "SELECT record,owner_signature FROM accepted_samples").fetchone()
        duplicate = json.loads(raw)
        duplicate["candidate"].update(response="  YES.  ",
            instruction="given p, does p follow?", evidence="p IS a premise.")
        duplicate["sample_sha256"] = acceptance.digest(duplicate["candidate"])
        duplicate["binding"] = "other"
        db.execute("DROP TABLE accepted_content_keys")
        db.execute("INSERT INTO accepted_samples VALUES (?,?,?,?,?)", (
            duplicate["sample_sha256"], "other", "other", json.dumps(duplicate).encode(), signature))
        db.commit()
        with pytest.raises(sqlite3.IntegrityError):
            acceptance.commit_records(database=db, owner_key_path=owner, **evidence)
        assert db.execute("SELECT count(*) FROM accepted_samples").fetchone()[0] == 2
        assert db.execute("SELECT count(*) FROM accepted_reviews").fetchone()[0] == 1


def test_new_duplicate_is_recorded_as_alias_without_resigning(tmp_path, bundle, monkeypatch):
    owner, evidence = bundle
    with closing(sqlite3.connect(tmp_path / 'accepted.sqlite')) as db:
        acceptance.commit_records(database=db, owner_key_path=owner, **evidence)
        original = json.loads(db.execute('SELECT record FROM accepted_samples').fetchone()[0])
        duplicate = copy.deepcopy(original)
        duplicate['candidate']['instruction'] = '  GIVEN p, DOES p FOLLOW? '
        duplicate['candidate']['response'] = ' YES. '
        duplicate['candidate']['evidence'] = ' p IS GIVEN. '
        duplicate['sample_sha256'] = acceptance.digest(duplicate['candidate'])
        duplicate['binding'] = 'duplicate-binding'
        monkeypatch.setattr(acceptance, 'prepare_records', lambda **kwargs: [duplicate])
        monkeypatch.setattr(acceptance, '_sign', lambda *args: pytest.fail('alias must not be signed'))
        retry = {'observation': {'nonce': 'f' * 64}, 'envelope': {'duplicate': True}}
        result = acceptance.commit_records(
            database=db, owner_key_path=owner, **retry)
        assert result['count'] == 0 and result['deduplicated'] == 1
        assert db.execute('SELECT count(*) FROM accepted_samples').fetchone()[0] == 1
        assert db.execute('SELECT count(*) FROM accepted_dedupe_aliases').fetchone()[0] == 1
        assert acceptance.already_committed(database=db, **retry)


def test_dedupe_index_rebuild_tolerates_historical_collisions(tmp_path, bundle, monkeypatch):
    owner, evidence = bundle
    with closing(sqlite3.connect(tmp_path / 'accepted.sqlite')) as db:
        acceptance.commit_records(database=db, owner_key_path=owner, **evidence)
        original = json.loads(db.execute('SELECT record FROM accepted_samples').fetchone()[0])
        historical = copy.deepcopy(original)
        historical['candidate']['instruction'] = '  GIVEN p, DOES p FOLLOW? '
        historical['sample_sha256'] = acceptance.digest(historical['candidate'])
        historical['binding'] = 'historical-binding'
        raw = json.dumps(historical, sort_keys=True, separators=(',', ':')).encode()
        signature = db.execute('SELECT owner_signature FROM accepted_samples').fetchone()[0]
        db.execute('INSERT INTO accepted_samples VALUES (?,?,?,?,?)', (
            historical['sample_sha256'], historical['binding'], 'historical', raw, signature))
        db.commit()

        fresh = copy.deepcopy(original)
        fresh['candidate']['instruction'] = 'given p, does p follow?'
        fresh['sample_sha256'] = acceptance.digest(fresh['candidate'])
        fresh['binding'] = 'fresh-binding'
        monkeypatch.setattr(acceptance, 'prepare_records', lambda **kwargs: [fresh])
        retry = {'observation': {'nonce': 'e' * 64}, 'envelope': {'duplicate': True}}

        result = acceptance.commit_records(database=db, owner_key_path=owner, **retry)

        assert result['count'] == 0 and result['deduplicated'] == 1
        representative = db.execute(
            'SELECT sample_sha256 FROM accepted_dedupe_keys'
        ).fetchone()[0]
        assert representative == min(original['sample_sha256'], historical['sample_sha256'])


def test_strict_c_dedup_preserves_case_significance():
    lower = {"task": {"domain": "strict_c"}, "candidate": {"code": "int value;"}}
    upper = {"task": {"domain": "strict_c"}, "candidate": {"code": "int Value;"}}
    assert acceptance.domain_content_key(lower) != acceptance.domain_content_key(upper)
    spaced = {"task": {"domain": "strict_c"}, "candidate": {"code": 'char *s = "a  b";'}}
    collapsed = {"task": {"domain": "strict_c"}, "candidate": {"code": 'char *s = "a b";'}}
    assert acceptance.domain_content_key(spaced) != acceptance.domain_content_key(collapsed)


def test_matching_scenario_envelopes_do_not_hide_english_duplicate():
    def record(frame):
        return {"task": {"domain": "english"}, "candidate": {
            "instruction": f"Scenario frame: {frame}. Identify the logical fallacy.",
            "response": f"Ad Hominem. This conclusion is stated for the {frame} scenario frame.",
            "evidence": f"It attacks the speaker. This conclusion is stated for the {frame} scenario frame."}}
    assert acceptance.domain_content_key(record("harbor glossary / editor")) == \
        acceptance.domain_content_key(record("forest ledger / reviewer"))


def test_unmatched_or_incidental_scenario_text_is_preserved():
    base = {"task": {"domain": "english"}, "candidate": {
        "instruction": "Scenario frame: alpha / beta. Is P true?",
        "response": "Yes. This conclusion is stated for the alpha / beta scenario frame.",
        "evidence": "P is given."}}
    mismatch = copy.deepcopy(base)
    mismatch["candidate"]["response"] = \
        "Yes. This conclusion is stated for the other / frame scenario frame."
    assert acceptance.domain_content_key(base) != acceptance.domain_content_key(mismatch)


def test_family_identity_recomputes_structure_instead_of_trusting_skeletons():
    def record(candidate, skeleton, frame):
        return {'domain':'english', 'candidate':candidate, 'origins':[{'raw_json':json.dumps({
            'source':'english_family_candidate_generator',
            '_check':{'kind':'syllogism','mood':'AOO','figure':2,'claim':True},
            'generation':{'format':'english-candidates-v1','skeleton_id':skeleton,
                          'context_frame':frame}})}]}
    first = record({'instruction':'Alpha', 'response':'A', 'evidence':'A'}, 'tainted-1', 'alpha')
    second = record({'instruction':'Beta', 'response':'B', 'evidence':'B'}, 'tainted-2', 'beta')
    other = copy.deepcopy(second)
    source = json.loads(other['origins'][0]['raw_json'])
    source['_check']['mood'] = 'AAA'
    other['origins'][0]['raw_json'] = json.dumps(source)
    assert acceptance.domain_family_key(first) == acceptance.domain_family_key(second)
    assert acceptance.domain_family_key(first) != acceptance.domain_family_key(other)


def test_family_identity_falls_back_without_one_trusted_family():
    candidate = {'instruction':'Alpha', 'response':'A', 'evidence':'A'}
    missing = {'domain':'english', 'candidate':candidate, 'origins':[]}
    conflicting = {'domain':'english', 'candidate':candidate, 'origins':[
        {'raw_json':json.dumps({'source':'generator','generation':{'skeleton_id':'one'}})},
        {'raw_json':json.dumps({'source':'generator','generation':{'skeleton_id':'two'}})}]}
    assert acceptance.domain_family_key(missing) == acceptance.domain_content_key(missing)
    assert acceptance.domain_family_key(conflicting) == acceptance.domain_content_key(conflicting)


def test_dedupe_keys_enforce_content_and_recomputed_family_as_independent_aliases():
    def record(instruction, mood):
        return {'domain':'english',
            'candidate':{'instruction':instruction,'response':'Yes','evidence':'P'},
            'origins':[{'raw_json':json.dumps({'source':'generator',
                '_check':{'kind':'syllogism','mood':mood,'figure':2,'claim':mood=='AOO'},
                'generation':{'format':'v1','skeleton_id':instruction}})}]}
    base = acceptance.domain_dedupe_keys(record('P?', 'AOO'))
    same_content = acceptance.domain_dedupe_keys(record('P?', 'AAA'))
    same_family = acceptance.domain_dedupe_keys(record('Q?', 'AOO'))
    assert set(base) & set(same_content)
    assert set(base) & set(same_family)


def test_family_identity_uses_declared_family_when_skeleton_is_absent():
    def record(text):
        return {'domain':'english', 'candidate':{'instruction':text}, 'origins':[{
            'raw_json':json.dumps({'family':'Binary-Unit-Conversion'})}]}
    assert acceptance.domain_family_key(record('first')) == \
        acceptance.domain_family_key(record('second'))




@pytest.mark.parametrize("fault", ["source", "verdict", "report", "key"])
def test_tampered_evidence_or_wrong_owner_never_stored(tmp_path, bundle, fault):
    owner, evidence = bundle
    evidence = copy.deepcopy(evidence)
    if fault == "source":
        evidence["expected_source_pins"] = {"source": "f"*64}
    elif fault == "verdict":
        evidence["result"]["reason"] = "substituted"
    elif fault == "report":
        evidence["domain_reports"]["one"]["status"] = "fail"
    else:
        owner.write_bytes(Ed25519PrivateKey.generate().private_bytes(Encoding.PEM, PrivateFormat.OpenSSH, NoEncryption()))
    with closing(sqlite3.connect(tmp_path / "accepted.sqlite")) as db:
        with pytest.raises(ValueError):
            acceptance.commit_records(database=db, owner_key_path=owner, **evidence)
        assert db.execute("SELECT name FROM sqlite_master WHERE name='accepted_samples'").fetchall() == []
