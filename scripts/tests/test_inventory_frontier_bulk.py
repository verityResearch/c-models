import json
import sqlite3

import pytest
from inventory_frontier_bulk import inventory


def test_inventory_counts_duplicates_and_unresolved_rows(tmp_path):
    root = tmp_path / 'data'
    root.mkdir()
    row = json.dumps({'instruction': 'Question', 'response': 'Answer'})
    (root / 'a.jsonl').write_text(row+'\n'+row+'\n{bad\n{}\n\n')
    output = tmp_path / 'out'
    result = inventory([('english', root)], output)
    assert result['unique_projected_candidates'] == {'english': 1}
    assert result['projected_judge_call_upper_bound'] == 2
    assert result['totals'] == {'projected_occurrences': 2, 'malformed_or_nonobject': 1,
                               'unprojectable_object': 1, 'blank': 1}
    assert result['training_eligible'] is False
    with sqlite3.connect(output / 'inventory.sqlite3') as db:
        assert db.execute('SELECT count(*) FROM origins').fetchone()[0] == 2
        assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
    with pytest.raises(FileExistsError):
        inventory([('english', root)], output)


def test_inventory_refuses_symlink_sources(tmp_path):
    root = tmp_path / 'data'
    root.mkdir()
    target = tmp_path / 'original'
    target.write_text('{}\n')
    (root / 'alias.jsonl').symlink_to(target)
    with pytest.raises(ValueError, match='Symlink'):
        inventory([('english', root)], tmp_path / 'out')
