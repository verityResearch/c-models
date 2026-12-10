"""Export owner-authorized training allocation without rewriting signed acceptance."""
import argparse
import base64
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3

from cli_judge_receipt import digest
from frontier_acceptance import (NAMESPACE, _sign, domain_content_key,
                                 domain_family_key, verify_owner_signature)
from judge_review_consumer import candidate_binding

DECISION = 'D-20260918-01'
FAMILY_QUOTA = 5


def collect(database):
    database = Path(database).resolve(strict=True)
    with sqlite3.connect(database.as_uri()+'?mode=ro', uri=True) as connection:
        connection.execute('BEGIN')
        rows = connection.execute('SELECT sample_sha256,binding,record,owner_signature '
                                  'FROM accepted_samples ORDER BY sample_sha256').fetchall()
        connection.rollback()
    if not rows:
        raise ValueError('No accepted samples to release')
    released, proofs, aliases = [], [], []
    content_representatives, family_representatives = {}, {}
    for identity, binding, raw, signature in rows:
        verify_owner_signature(raw, signature)
        record = json.loads(raw)
        if (record.get('kind') != NAMESPACE or record.get('accepted') is not True
                or record.get('judge_verdict', {}).get('verdict') != 'accept'
                or record.get('domain_report', {}).get('status') != 'pass'):
            raise ValueError('Record is not full-domain accepted')
        candidate, task = record['candidate'], record['task']
        if (task['domain'] not in ('english', 'strict_c', 'teacher', 'judge')
                or digest(candidate) != identity or record['sample_sha256'] != identity
                or candidate_binding(task, candidate) != binding or record['binding'] != binding):
            raise ValueError('Stored candidate binding mismatch')
        content_key = domain_content_key(record)
        family_key = domain_family_key(record)
        proof = {'record_base64':base64.b64encode(raw).decode(),
                 'owner_signature_base64':base64.b64encode(signature).decode()}
        proofs.append(proof)
        family = family_representatives.setdefault(family_key, [])
        representative = content_representatives.get(content_key)
        family_over_quota = task['domain'] == 'english' and len(family) >= FAMILY_QUOTA
        if representative is None and family_over_quota:
            representative = family[0]
        if representative is not None:
            reason = ('duplicate_content' if content_key in content_representatives
                      else 'family_quota_exceeded')
            aliases.append({'domain':task['domain'], 'content_key':content_key,
                'family_key':family_key,
                'representative_sample_sha256':representative['sample_sha256'],
                'duplicate_sample_sha256':identity, 'duplicate_binding':binding,
                'duplicate_original_record_sha256':hashlib.sha256(raw).hexdigest(),
                'revoked':True, 'revocation_reason':reason,
                'revocation_scope':'training_projection', 'training_eligible':False})
            continue
        representative = {'sample_sha256':identity, 'binding':binding}
        content_representatives[content_key] = representative
        family.append(representative)
        released.append({'id':digest({'domain':task['domain'], 'candidate':candidate}),
            'domain':task['domain'], 'candidate':candidate,
            'training_eligible':True,
            'acceptance_binding':binding, 'original_record_sha256':hashlib.sha256(raw).hexdigest(),
            'historical_origins':task.get('historical_origins', [])})
    return released, proofs, aliases


def export(database, output, owner_key, decision):
    if decision != DECISION:
        raise ValueError('Explicit owner training-release decision required')
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise ValueError('Fresh release directory required')
    released, proofs, aliases = collect(database)
    output.mkdir(mode=0o700)
    (output/'INCOMPLETE').write_text('Not released until signed manifest is present.\n')
    for name, values in [('samples.jsonl', released), ('acceptance-proofs.jsonl', proofs),
                         ('deduplication-aliases.jsonl', aliases)]:
        with (output/name).open('x') as stream:
            for value in values:
                stream.write(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n')
    manifest = {'kind':'c-models-historical-training-release-v1', 'decision':decision,
        'rows':len(released), 'domains':dict(Counter(r['domain'] for r in released)),
        'accepted_rows_considered':len(released)+len(aliases),
        'deduplicated_aliases':len(aliases),
        'revoked_rows':len(aliases),
        'family_quota':FAMILY_QUOTA,
        'acceptance_proofs':len(proofs),
        'revocation_policy':'Every deduplicated alias is revoked from the training projection in favor of its named representative; original signed acceptance remains immutable.',
        'training_eligible':True,
        'deduplication':'English exact content uses core-v1 envelope normalization and structural families use recomputed english-structure-v2 identities capped at five released realizations. Strict-C remains exact. Signed originals and proofs remain unchanged; every omitted row is listed in deduplication-aliases.jsonl.',
        'original_acceptance_records_unchanged':True,
        'exporter_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'files':{name:hashlib.sha256((output/name).read_bytes()).hexdigest()
                 for name in ('samples.jsonl', 'acceptance-proofs.jsonl',
                              'deduplication-aliases.jsonl')}}
    raw, signature = _sign(manifest, Path(owner_key))
    (output/'manifest.json').write_bytes(raw)
    (output/'manifest.json.sig').write_bytes(signature)
    (output/'INCOMPLETE').unlink()
    return {'output':str(output), 'rows':len(released), 'domains':manifest['domains'],
            'manifest_sha256':hashlib.sha256(raw).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--owner-key', required=True, type=Path)
    parser.add_argument('--decision', required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.database, args.output, args.owner_key, args.decision)))


if __name__ == '__main__':
    main()
