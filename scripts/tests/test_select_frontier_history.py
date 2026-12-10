import hashlib
import json
import pytest
from inventory_frontier_bulk import inventory
from dedupe_frontier_history import build
from select_frontier_history import select


def test_selection_reproducible_and_binds_originals(tmp_path):
    root = tmp_path/'data'
    root.mkdir()
    source = root/'a.jsonl'
    source.write_text(''.join(json.dumps({'instruction':f'Given {i}', 'response':str(i)})+'\n' for i in range(8)))
    out = tmp_path/'index'
    inventory([('english', root)], out)
    manifest = out/'manifest.json'
    args = (out/'inventory.sqlite3', manifest, hashlib.sha256(manifest.read_bytes()).hexdigest(), 4, 'fixture')
    first = select(*args)
    assert first == select(*args)
    assert len({r['id'] for r in first['records']}) == 4
    assert all(r['origins'][0]['raw_json'] for r in first['records'])
    assert first['training_eligible'] is False
    source.write_text(source.read_text()+'{}\n')
    with pytest.raises(ValueError, match='file changed'): select(*args)


def test_selection_uses_only_full_catalog_representatives(tmp_path):
    root = tmp_path / 'data'
    root.mkdir()
    source = root / 'a.jsonl'
    def row(frame):
        return {'instruction': f'Scenario frame: {frame}. Is P true?',
                'response': f'Yes. This conclusion is stated for the {frame} scenario frame.',
                'evidence': 'P is given.'}
    source.write_text('\n'.join(json.dumps(row(frame)) for frame in
                      ('harbor / editor', 'forest / reviewer')) + '\n')
    out = tmp_path / 'index'
    inventory([('english', root)], out)
    catalog = tmp_path / 'dedupe.sqlite3'
    build(out / 'inventory.sqlite3', catalog)
    manifest = out / 'manifest.json'
    result = select(out / 'inventory.sqlite3', manifest,
                    hashlib.sha256(manifest.read_bytes()).hexdigest(), 2, 'fixture',
                    allow_short=True, dedupe_catalog=catalog)
    assert len(result['records']) == 1
    assert result['population'] == {'english': 1}
    assert result['source_population'] == {'english': 2}


def test_selection_filters_domain_before_ranking(tmp_path):
    english = tmp_path / 'english'
    strict_c = tmp_path / 'strict_c'
    english.mkdir()
    strict_c.mkdir()
    (english / 'rows.jsonl').write_text('\n'.join(json.dumps(
        {'instruction': f'Given E{i}', 'response': 'Yes'}) for i in range(3)) + '\n')
    (strict_c / 'rows.jsonl').write_text('\n'.join(json.dumps({
        'instruction': f'C{i}', 'code': 'int f(void){return 0;}',
        'testbench': 'int main(void){return f();}'}) for i in range(12)) + '\n')
    out = tmp_path / 'index'
    inventory([('english', english), ('strict_c', strict_c)], out)
    manifest = out / 'manifest.json'
    result = select(out / 'inventory.sqlite3', manifest,
                    hashlib.sha256(manifest.read_bytes()).hexdigest(), 1000, 'fixture',
                    allow_short=True, domain='english')
    assert len(result['records']) == 3
    assert result['selected_domains'] == {'english': 3}
