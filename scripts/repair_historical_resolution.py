"""Repair one exact historical clause template; output still requires full judging."""
import argparse
from itertools import product
from pathlib import Path
import re

from cli_judge_receipt import digest
import teacher_judge_workflow as shared

PATTERN = re.compile(
    r"Scenario frame: [A-Za-z ]+ / [A-Za-z ]+\. In clause form, consider: "
    r"\(1\) either (?P<p>[A-Za-z ]+P) or (?P<q>[A-Za-z ]+Q); "
    r"\(2\) if not (?P=p), then (?P<r>[A-Za-z ]+R); "
    r"\(3\) if not (?P=q), then (?P=r)\. "
    r"Does this clause set ENTAIL '(?P=r)'\? Answer VALID or INVALID\."
)


def revise(candidate):
    match = PATTERN.fullmatch(candidate['instruction'])
    if not match or not candidate['response'].startswith('VALID -- '):
        raise ValueError('Not the exact defective historical template')
    names = [match[k] for k in ('p', 'q', 'r')]
    if len(set(names)) != 3 or any('not ' in n or ' or ' in n or ' and ' in n for n in names):
        raise ValueError('Ambiguous proposition names')
    witnesses = [(p, q, r) for p, q, r in product((False, True), repeat=3)
                 if (p or q) and (p or r) and (q or r) and not r]
    if witnesses != [(True, True, False)]:
        raise ValueError('Countermodel invariant failed')
    evidence = (f'Set {names[0]}=true, {names[1]}=true, {names[2]}=false. '
                'Clause 1 is true; clauses 2 and 3 have false antecedents and are true. '
                'All premises hold while the conclusion is false, so entailment fails.')
    return {'instruction': candidate['instruction'], 'response': 'INVALID', 'evidence': evidence}


def build(batches, excluded):
    records, seen = [], set()
    for batch in batches:
        batch = Path(batch).absolute()
        outcomes = {o['id']: o for o in shared.read_json(batch/'result.json')['outcomes']}
        for row in shared.read_json(batch/'historical-inventory.json'):
            identity = row['id']
            if identity in excluded or identity in seen or row['domain'] != 'english':
                continue
            if outcomes.get(identity, {}).get('status') != 'judge_reject':
                continue
            try:
                candidate = revise(row['candidate'])
            except ValueError:
                continue
            seen.add(identity)
            records.append({'id': digest({'domain':'english', 'candidate':candidate}),
                'domain':'english', 'candidate':candidate, 'parent_id':identity,
                'training_eligible':False, 'prior_exposure':'Linked historical deterministic repair',
                'origins':row['origins']+[{'kind':'deterministic_revision', 'parent_id':identity,
                    'rule':'historical-negated-antecedent-resolution-v1',
                    'source_sha256':shared._digest(Path(__file__)),
                    'parent_batch':str(batch), 'parent_result_sha256':shared._digest(batch/'result.json'),
                    'candidate_sha256':digest(candidate)}]})
    if not records:
        raise ValueError('No matching unrepaired rejections')
    return {'records':records, 'errors':[], 'training_eligible':False,
            'scope':'Unverified linked deterministic repairs; full domain judging required'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batches', nargs='+', type=Path)
    parser.add_argument('--exclude', action='append', default=[])
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    result = build(args.batches, set(args.exclude))
    shared._write(args.output, shared._json(result))
    print(shared._json({'count':len(result['records']), 'sha256':shared._digest(args.output)}))


if __name__ == '__main__':
    main()
