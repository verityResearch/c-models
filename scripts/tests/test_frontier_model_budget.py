import sqlite3

import pytest
import frontier_model_budget as budget


def test_uncapped_models_record_calls_without_spending_capped_slots(tmp_path, monkeypatch):
    ledger = tmp_path / 'calls.sqlite3'
    with sqlite3.connect(ledger) as db:
        db.execute('CREATE TABLE calls (number INTEGER PRIMARY KEY)')
        db.execute('INSERT INTO calls VALUES (1)')
    monkeypatch.setattr(budget.shared, 'BUDGET_PATH', ledger)
    monkeypatch.setattr(budget.shared, 'CALL_LIMIT', 1)
    for index, model in enumerate(('sonnet', 'opus', 'sonnet'), 1):
        assert budget.reserve_uncapped('judge', model, tmp_path / str(index)) == index
    with sqlite3.connect(ledger) as db:
        assert db.execute('SELECT count(*) FROM calls').fetchone()[0] == 1
        assert db.execute('SELECT count(*) FROM uncapped_calls').fetchone()[0] == 3
    with pytest.raises(sqlite3.IntegrityError):
        budget.reserve_uncapped('judge', 'sonnet', tmp_path / '1')
    with pytest.raises(ValueError):
        budget.reserve_uncapped('judge', 'gpt-5.5', tmp_path / '4')


def test_missing_ledger_is_not_reset(tmp_path, monkeypatch):
    ledger = tmp_path / 'missing'
    monkeypatch.setattr(budget.shared, 'BUDGET_PATH', ledger)
    with pytest.raises(ValueError):
        budget.reserve_uncapped('teacher', 'sonnet', tmp_path / 'call')
    assert not ledger.exists()
