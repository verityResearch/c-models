"""Reproducible sampling from the exact-projected historical inventory."""
import argparse
from collections import Counter, defaultdict
import hashlib
import heapq
import json
from pathlib import Path
import sqlite3

from audit_frontier_sources import strict_json
from cli_judge_receipt import digest
from prepare_frontier_history import project_candidate
import teacher_judge_workflow as shared


def select(index, manifest, expected_hash, count, seed, *, excluded=(), allow_short=False,
           dedupe_catalog=None, domain=None, selection_ids=None):
    raw = Path(manifest).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_hash:
        raise ValueError('Inventory manifest hash mismatch')
    census = strict_json(raw)
    if not isinstance(seed, str) or not seed or type(count) is not int or not 1 <= count <= 1000:
        raise ValueError('Explicit seed and sample count1..1000 required')
    files = {f['path']: f for f in census['files']}
    records, requests = {}, defaultdict(dict)
    with sqlite3.connect(f'file:{Path(index).absolute()}?mode=ro', uri=True) as db:
        db.execute('BEGIN')
        counts = dict(db.execute('SELECT domain,count(*) FROM candidates GROUP BY domain'))
        if counts != census['unique_projected_candidates'] or (not allow_short and sum(counts.values()) < count):
            raise ValueError('Population count mismatch or insufficient candidates')
        source = 'candidates'
        population = counts
        if dedupe_catalog is not None:
            catalog = Path(dedupe_catalog).resolve(strict=True)
            db.execute('ATTACH DATABASE ? AS dedupe', (f'file:{catalog}?mode=ro',))
            metadata = {key: json.loads(value) for key, value in db.execute(
                'SELECT key,value FROM dedupe.metadata')}
            if (Path(metadata.get('source', '')).resolve() != Path(index).resolve()
                    or metadata.get('key_version') not in (
                        'english-core-v1', 'domain-dedupe-v2')):
                raise ValueError('Dedupe catalog does not match the selected inventory')
            source = ('candidates JOIN dedupe.candidate_keys k '
                      'ON k.candidate_id=candidates.id AND k.is_representative=1')
            population = dict(db.execute(
                f'SELECT candidates.domain,count(*) FROM {source} GROUP BY candidates.domain'))
            if not allow_short and sum(population.values()) < count:
                raise ValueError('Deduplicated population is too small')
        excluded = set(excluded)
        if domain not in (None, 'english', 'strict_c'):
            raise ValueError('Unknown domain selection')
        query = f'SELECT candidates.id,candidates.domain FROM {source}'
        params = ()
        if domain is not None:
            query += ' WHERE candidates.domain=?'
            params = (domain,)
        if selection_ids is None:
            selected = heapq.nsmallest(count, (row for row in db.execute(query, params)
                                               if row[0] not in excluded),
                key=lambda row: hashlib.sha256((seed+'\0'+row[0]).encode()).digest())
        else:
            if (not isinstance(selection_ids, list)
                    or any(not isinstance(identity, str) for identity in selection_ids)
                    or len(selection_ids) != len(set(selection_ids))):
                raise ValueError('selection_ids must be a unique JSON string list')
            selected = []
            for identity in selection_ids:
                if identity in excluded:
                    continue
                row = db.execute(query + ' AND candidates.id=?' if ' WHERE ' in query
                                 else query + ' WHERE candidates.id=?',
                                 params + (identity,)).fetchone()
                if row is not None:
                    selected.append(row)
                    if len(selected) == count:
                        break
        db.execute('CREATE TEMP TABLE selected_ids (id TEXT PRIMARY KEY)')
        db.executemany('INSERT INTO selected_ids VALUES (?)', ((r[0],) for r in selected))
        origins = {}
        for identity, path, line, row_hash in db.execute('SELECT o.candidate_id,o.path,o.line,o.row_sha256 '
                'FROM origins o JOIN selected_ids s ON s.id=o.candidate_id ORDER BY o.path,o.line'):
            origins.setdefault(identity, (path, line, row_hash))
        for identity, domain in selected:
            if identity not in origins:
                raise ValueError('Selected origin missing')
            path, line, row_hash = origins[identity]
            if path not in files or files[path]['domain'] != domain:
                raise ValueError('Origin outside manifest domain')
            requests[path][line] = (identity, domain, row_hash)
    for name, lines in requests.items():
        path = Path(name)
        if path.is_symlink() or path.resolve() != path:
            raise ValueError('Symlink source refused')
        file_hash = hashlib.sha256()
        with path.open('rb') as stream:
            for number, raw in enumerate(stream, 1):
                file_hash.update(raw)
                if number not in lines:
                    continue
                identity, domain, expected_row = lines[number]
                raw = raw.rstrip(b'\r\n')
                if hashlib.sha256(raw).hexdigest() != expected_row:
                    raise ValueError('Source row changed')
                candidate, mapping = project_candidate(domain, strict_json(raw))
                if digest({'domain': domain, 'candidate': candidate}) != identity:
                    raise ValueError('Source projection differs from selected identity')
                records[identity] = {'id': identity, 'domain': domain, 'candidate': candidate,
                    'origins': [{'origin': {'host': 'hp', 'path': name, 'line': number,
                        'file_sha256': files[name]['sha256'], 'row_sha256': expected_row},
                        'field_mapping': mapping, 'raw_json': raw.decode('utf-8')}],
                    'training_eligible': False, 'prior_exposure': 'Historical bulk corpus; exposure unknown; review only'}
        if file_hash.hexdigest() != files[name]['sha256']:
            raise ValueError('Source file changed')
    if len(records) != (len(selected) if allow_short else count):
        raise ValueError('Selected origins missing')
    return {'schema_version': 1, 'seed': seed, 'manifest_sha256': expected_hash,
            'selection': 'Lowest SHA256(seed NUL exact-candidate-id); no outcome filtering',
            'population': population, 'source_population': counts,
            'dedupe_catalog': str(Path(dedupe_catalog).resolve()) if dedupe_catalog else None,
            'selected_domains': dict(Counter(r['domain'] for r in records.values())),
            'scope': 'Exact-projectable archive only; unmapped objects remain pending format review',
            'records': [records[identity] for identity, _ in selected], 'errors': [],
            'training_eligible': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--count', type=int, required=True)
    parser.add_argument('--seed', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dedupe-catalog', type=Path)
    parser.add_argument('--domain', choices=('english', 'strict_c'))
    args = parser.parse_args()
    result = select(args.index, args.manifest, args.manifest_sha256, args.count, args.seed,
                    dedupe_catalog=args.dedupe_catalog, domain=args.domain)
    shared._write(args.output, shared._json(result))
    print(json.dumps({'output':str(args.output), 'sha256':shared._digest(args.output),
                      'selected_domains': result['selected_domains']}))


if __name__ == '__main__':
    main()
