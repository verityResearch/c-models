"""Read-only provenance audit of explicitly listed historical generation sources."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def strict_json(data):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f'Duplicate JSON key: {key}')
            result[key] = value
        return result

    def invalid(value):
        raise ValueError(f'Non-finite JSON constant: {value}')

    return json.loads(data, object_pairs_hook=pairs, parse_constant=invalid)


def audit_sources(manifest, host):
    """Report exact-byte availability and parsing; never claim domain validity."""
    sources = manifest['source_files']
    seen = set()
    reports = []
    for source in sources:
        identity = (source['host'], source['path'])
        if identity in seen:
            raise ValueError('Repeated source identity')
        seen.add(identity)
        report = {'host': identity[0], 'path': identity[1],
                  'expected_sha256': source['sha256']}
        reports.append(report)
        if identity[0] != host:
            report['status'] = 'other_host_not_read'
            continue
        path = Path(identity[1])
        if not path.is_absolute():
            raise ValueError('Absolute source path required')
        if not path.is_file() or path.is_symlink():
            report['status'] = 'missing_or_nonregular'
            continue
        try:
            data = path.read_bytes()
        except OSError as error:
            report.update(status='read_error', error=type(error).__name__)
            continue
        report.update(actual_sha256=sha256(data), bytes=len(data))
        if report['actual_sha256'] != source['sha256']:
            report['status'] = 'hash_mismatch'
            continue
        report.update(status='hash_verified', parsed_objects=0, blank_lines=0, parse_errors=[])
        # Parse the same hashed bytes, not a second potentially changed file read.
        for number, raw in enumerate(data.splitlines(), 1):
            if not raw.strip():
                report['blank_lines'] += 1
                continue
            try:
                row = strict_json(raw)
                if not isinstance(row, dict):
                    raise ValueError('Expected JSON object')
            except (ValueError, UnicodeError) as error:
                report['parse_errors'].append({'line': number, 'raw_line_sha256': sha256(raw),
                                               'error': str(error)})
            else:
                report['parsed_objects'] += 1
    return {'schema_version': 1, 'host': host, 'sources': reports,
            'counts': dict(Counter(row['status'] for row in reports)),
            'parsed_objects': sum(row.get('parsed_objects', 0) for row in reports),
            'parse_errors': sum(len(row.get('parse_errors', [])) for row in reports),
            'scope': 'Listed sources only; duplicate objects included; parsing is not schema or domain acceptance',
            'training_eligible': False, 'calls_spent': 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--host', choices=('hp', 'maple'), required=True)
    parser.add_argument('--recover-origins', action='store_true')
    args = parser.parse_args()
    raw = args.manifest.read_bytes()
    if sha256(raw) != args.manifest_sha256:
        parser.error('Manifest hash mismatch')
    operation = recover_origins if args.recover_origins else audit_sources
    result = operation(strict_json(raw), args.host)
    result['manifest_sha256'] = sha256(raw)
    print(json.dumps(result, sort_keys=True, indent=2))


def recover_origins(manifest: dict, host: str) -> dict:
    """Recover exact listed lines with both file and line digests; never repair."""
    recovered, errors, unread = [], [], []
    snapshots = {}
    for sample in manifest['results']:
        for origin in sample['origins']:
            base = {'peer_id': sample['id'], 'domain': sample['domain'], 'origin': origin}
            if origin['host'] != host:
                unread.append(base)
                continue
            try:
                path = Path(origin['path'])
                if not path.is_absolute() or path.is_symlink() or not path.is_file():
                    raise ValueError('Missing or nonregular absolute source')
                if path not in snapshots:
                    snapshots[path] = path.read_bytes()
                data = snapshots[path]
                if sha256(data) != origin['file_sha256']:
                    raise ValueError('Source file hash mismatch')
                line = origin['line']
                if type(line) is not int or line < 1:
                    raise ValueError('Invalid source line number')
                rows = data.splitlines()
                if line > len(rows):
                    raise ValueError('Source line absent')
                raw = rows[line - 1]
                if sha256(raw) != origin['row_sha256']:
                    raise ValueError('Source row hash mismatch')
                row = strict_json(raw)
                if not isinstance(row, dict):
                    raise ValueError('Expected source object')
                recovered.append({**base, 'raw_json': raw.decode('utf-8'),
                                  'status': 'exact_source_recovered'})
            except (OSError, ValueError, UnicodeError) as error:
                errors.append({**base, 'error': str(error)})
    return {'schema_version': 1, 'host': host, 'recovered': recovered, 'errors': errors,
            'other_host_origins': unread,
            'unique_peer_ids_recovered': len({row['peer_id'] for row in recovered}),
            'scope': 'Upstream IDs retained as labels; exact source bytes authenticated, no domain acceptance or semantic deduplication',
            'calls_spent': 0, 'training_eligible': False}


if __name__ == '__main__':
    main()
