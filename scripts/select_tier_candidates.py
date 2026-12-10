"""Pinned selection of tier candidates (build_tier_acceptance output) for the judge controller.

Each selected row is re-bound to its source line: the source file row must still hash to the
recorded row_sha256 and the row must project to the same candidate. Rows already in cmSamples
(dedupe_of) are never selected. Split is preserved: only `train` rows may later become
training-eligible; `eval` rows are judged to form a frozen evaluation set.
"""
import hashlib
import json
from pathlib import Path

from build_tier_acceptance import project_row
from cli_judge_receipt import digest
import tier_judge_view as tier


def _source_line(path, line):
    with Path(path).open('rb') as stream:
        for number, raw in enumerate(stream, 1):
            if number == line:
                return raw.rstrip(b'\r\n')
    raise ValueError('Tier origin line missing')


def select_tier(inventory, expected_hash, count, *, excluded=(), selection_ids=None):
    raw = Path(inventory).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_hash:
        raise ValueError('Tier inventory hash mismatch')
    if type(count) is not int or not 1 <= count <= 1000:
        raise ValueError('Sample count 1..1000 required')
    rows = {r['id']: r for r in json.loads(raw)['rows'] if not r.get('dedupe_of')}
    order = list(rows) if selection_ids is None else [i for i in selection_ids if i in rows]
    excluded, records = set(excluded), []
    for identity in order:
        if identity in excluded:
            continue
        row = rows[identity]
        if row['domain'] not in tier.TIER_DOMAINS or row['split'] not in ('train', 'eval'):
            raise ValueError('Unexpected tier row domain or split')
        tier.validate(row['domain'], row['candidate'])
        origin = row['origins'][0]
        source = _source_line(origin['source_file'], origin['line'])
        if hashlib.sha256(source).hexdigest() != origin['row_sha256']:
            raise ValueError('Tier source row changed')
        if row.get('kind') == 'eval_output':
            # Model-output evaluation record (D-20261002-18): re-derived from its outputs line, never filed.
            from eval_output_scoring import verify_row
            verify_row(row)
        else:
            projected = project_row(json.loads(source), origin['source_file'], origin['line'])
            if row['candidate'] not in [p['candidate'] for p in projected]:
                raise ValueError('Tier source no longer projects to the selected candidate')
        records.append({'id': identity, 'domain': row['domain'], 'candidate': row['candidate'],
                        'structure_id': row.get('structure_id'), 'tier': row['tier'], 'split': row['split'],
                        'origins': [{'origin': {'host': 'hp', 'path': origin['source_file'], 'line': origin['line'],
                                                'row_sha256': origin['row_sha256']},
                                     'field_mapping': 'build_tier_acceptance.project_row',
                                     'raw_json': source.decode('utf-8')}],
                        'candidate_sha256': digest(row['candidate']),
                        'training_eligible': False,
                        'prior_exposure': (f"Model output on frozen eval case {row['sample_id']} ({row['model_tag']}); evaluation only"
                                           if row.get('kind') == 'eval_output'
                                           else f"Authored tier dataset {row['tier']} split {row['split']}; review only")})
        if len(records) == count:
            break
    return {'schema_version': 1, 'manifest_sha256': expected_hash, 'source': str(Path(inventory).resolve()),
            'selection': 'Tier inventory order (or explicit selection_ids); dedupe_of rows excluded',
            'records': records, 'errors': [], 'training_eligible': False}


def select_admitted(inventory, expected_hash, count, *, excluded=(), selection_ids=None):
    """Select analyzer-admitted historic strict-C rows (build_strict_admitted_inventory) for judge review.

    Every selected row is re-derived from its source line: the line must still hash to the recorded value and
    project to the same candidate. Records carry the same origin shape as the historic selector.
    """
    from prepare_frontier_history import project_candidate
    raw = Path(inventory).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_hash:
        raise ValueError('Strict-C admitted inventory hash mismatch')
    if type(count) is not int or not 1 <= count <= 1000:
        raise ValueError('Sample count 1..1000 required')
    rows = {r['id']: r for r in json.loads(raw)['rows']}
    order = list(rows) if selection_ids is None else [i for i in selection_ids if i in rows]
    excluded, records = set(excluded), []
    for identity in order:
        if identity in excluded:
            continue
        row = rows[identity]
        if row['domain'] != 'strict_c' or row.get('kind') != 'strict_admitted':
            raise ValueError('Unexpected admitted-inventory row')
        origin = row['origins'][0]
        source = _source_line(origin['source_file'], origin['line'])
        if hashlib.sha256(source).hexdigest() != origin['row_sha256']:
            raise ValueError('Admitted source row changed')
        candidate, mapping = project_candidate('strict_c', json.loads(source))
        if candidate != row['candidate'] or digest({'domain': 'strict_c', 'candidate': candidate}) != identity:
            raise ValueError('Admitted source no longer projects to the selected candidate')
        admission = row.get('admission')
        if admission is not None:
            from teacher_judge_domain import candidate_quad_sha256
            if admission.get('quad_sha256') != candidate_quad_sha256(candidate):
                raise ValueError('Recorded admission is not bound to the selected candidate')
        records.append({'id': identity, 'domain': 'strict_c', 'candidate': candidate,
                        **({'admission': admission} if admission is not None else {}),
                        'origins': [{'origin': {'host': 'hp', 'path': origin['source_file'], 'line': origin['line'],
                                                'file_sha256': origin['file_sha256'], 'row_sha256': origin['row_sha256']},
                                     'field_mapping': mapping, 'raw_json': source.decode('utf-8')}],
                        'training_eligible': False,
                        'prior_exposure': 'Historic strict-C sample admitted by the pinned oracle re-run; judge review only'})
        if len(records) == count:
            break
    return {'schema_version': 1, 'manifest_sha256': expected_hash, 'source': str(Path(inventory).resolve()),
            'selection': 'Admitted inventory order (or explicit selection_ids)', 'records': records, 'errors': [],
            'training_eligible': False}
