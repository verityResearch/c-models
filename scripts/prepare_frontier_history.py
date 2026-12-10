"""Lossless field projection and exact-content deduplication for historical review."""
import argparse
import json
from pathlib import Path

from audit_frontier_sources import sha256, strict_json


def project_candidate(domain: str, source: dict) -> tuple[dict, dict]:
    """Map existing text fields only; response may carry English evidence itself."""
    if domain not in ('english', 'strict_c'):
        raise ValueError('Unknown domain')
    declared = source.get('domain', domain)
    if declared == 'strict-c':
        declared = 'strict_c'
    if declared != domain:
        raise ValueError('Source domain conflicts with inventory')
    nested = isinstance(source.get('candidate'), dict)
    row = source['candidate'] if nested else source
    prefix = 'candidate.' if nested else ''
    fields = ['instruction', 'response'] if domain == 'english' else ['instruction', 'code', 'testbench']
    candidate, mapping = {}, {}
    for field in fields:
        value = row.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'Missing or invalid {field}')
        candidate[field] = value
        mapping[field] = prefix + field
    if 'evidence' in row and 'reasoning' in row and row['evidence'] != row['reasoning']:
        raise ValueError('Conflicting evidence and reasoning fields')
    evidence_field = 'evidence' if 'evidence' in row else 'reasoning' if 'reasoning' in row else 'response'
    if evidence_field == 'response' and domain != 'english':
        raise ValueError('Missing C explanation')
    evidence = row.get(evidence_field)
    if not isinstance(evidence, str) or not evidence.strip():
        raise ValueError('Missing or invalid evidence')
    candidate['evidence'] = evidence
    mapping['evidence'] = prefix + evidence_field
    return candidate, mapping


def build_inventory(reports: list[dict]) -> dict:
    if not reports or len({r['manifest_sha256'] for r in reports}) != 1:
        raise ValueError('Recovery reports must share one exact manifest')
    records, errors = {}, []
    peer_contents = {}
    for report in reports:
        errors.extend(report['errors'])
        for recovered in report['recovered']:
            origin = recovered['origin']
            provenance = {'peer_id': recovered['peer_id'], 'origin': origin}
            try:
                if recovered['status'] != 'exact_source_recovered' or origin['host'] != report['host']:
                    raise ValueError('Invalid recovery status or host')
                raw = recovered['raw_json']
                if sha256(raw.encode('utf-8')) != origin['row_sha256']:
                    raise ValueError('Recovered source row hash mismatch')
                source = strict_json(raw)
                candidate, mapping = project_candidate(recovered['domain'], source)
                content = {'domain': recovered['domain'], 'candidate': candidate}
                identity = sha256(json.dumps(content, sort_keys=True, ensure_ascii=True,
                                              separators=(',', ':')).encode())
                peer_contents.setdefault(recovered['peer_id'], set()).add(identity)
                record = records.setdefault(identity, {'id': identity, **content, 'origins': [],
                    'peer_ids': [], 'projection_issues': [], 'training_eligible': False,
                    'prior_exposure': 'Historical generated candidate and local judge replay; not independent qualification'})
                if recovered['peer_id'] not in record['peer_ids']:
                    record['peer_ids'].append(recovered['peer_id'])
                provenance.update(field_mapping=mapping, raw_json=raw)
                if provenance not in record['origins']:
                    record['origins'].append(provenance)
                if len(candidate['evidence']) > 1200:
                    record['projection_issues'] = ['long_explanation_preserved_not_a_rejection']
            except (KeyError, TypeError, ValueError) as error:
                errors.append({**provenance, 'error': str(error)})
    conflicts = {peer: sorted(ids) for peer, ids in peer_contents.items() if len(ids) > 1}
    return {'schema_version': 1, 'manifest_sha256': reports[0]['manifest_sha256'],
            'records': list(records.values()), 'errors': errors, 'peer_id_content_conflicts': conflicts,
            'unique_candidates': len(records), 'calls_spent': 0, 'training_eligible': False,
            'scope': 'Exact projected-content dedup only; no whitespace cleanup, sample repairs, semantic dedup or domain acceptance'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', nargs=2, action='append', required=True, metavar=('PATH', 'SHA256'))
    args = parser.parse_args()
    reports = []
    for path, expected in args.report:
        raw = Path(path).read_bytes()
        if sha256(raw) != expected:
            parser.error('Recovery report hash mismatch')
        reports.append(strict_json(raw))
    print(json.dumps(build_inventory(reports), sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
