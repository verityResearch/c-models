import json
import sqlite3

import build_domain_dedupe_catalog as catalog


def test_catalog_dedupes_english_core_and_structural_c(tmp_path):
    source = tmp_path / 'source.sqlite3'
    with sqlite3.connect(source) as db:
        db.execute('CREATE TABLE candidates(id TEXT PRIMARY KEY,domain TEXT,candidate TEXT)')
        rows = [
            ('e1','english',{'instruction':'Scenario frame: a / b. Is P true?',
                'response':'Yes. This conclusion is stated for the a / b scenario frame.'}),
            ('e2','english',{'instruction':'Scenario frame: c / d. Is P true?',
                'response':'Yes. This conclusion is stated for the c / d scenario frame.'}),
            ('c1','strict_c',{'instruction':'x','code':'int f(void){return 1;}',
                'testbench':'int main(void){return 0;}'}),
            ('c2','strict_c',{'instruction':'X','code':'int f(void) { return 1; }',
                'testbench':'int main(void) { return 0; }'}),
        ]
        db.executemany('INSERT INTO candidates VALUES (?,?,?)',
            ((identity,domain,json.dumps(value)) for identity,domain,value in rows))
    result = catalog.build(source, tmp_path/'catalog.sqlite3', workers=2)
    assert result['aliases_by_domain'] == {'english':1,'strict_c':1}
    assert result['representatives_by_domain'] == {'english':1,'strict_c':1}
