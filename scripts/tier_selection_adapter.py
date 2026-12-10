"""Adapt tier candidates to the continuation controller's ordered selection input."""
import argparse, json
from pathlib import Path


def adapt(inventory: Path, output: Path):
    data = json.loads(inventory.read_text())
    rows = data.get('rows', [])
    ids = [row['id'] for row in rows if not row.get('dedupe_of')]
    if len(ids) != len(set(ids)):
        raise ValueError('tier candidate IDs are not unique')
    output.write_text(json.dumps(ids, indent=2) + '\n')
    return ids


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inventory', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); print(json.dumps({'selection_ids': len(adapt(a.inventory, a.output))}))


if __name__ == '__main__': main()
