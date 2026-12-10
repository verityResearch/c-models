from concurrent.futures import ThreadPoolExecutor
import sqlite3
import pytest
from frontier_task_claims import claim_tasks, require_claim

def task(name='one', text='Task'):
    return {'id':name,'domain':'english','partition':'train','instruction':text}

@pytest.fixture
def ledger(tmp_path):
    path=tmp_path/'ledger.sqlite'
    sqlite3.connect(path).close()
    return path

def test_relabelled_task_refused_and_exact_retry_allowed(ledger,tmp_path):
    run=tmp_path/'run'
    assert not claim_tasks(ledger,run,[task()])['existing']
    assert claim_tasks(ledger,run,[task()])['existing']
    require_claim(ledger,run,'one')
    with pytest.raises(sqlite3.IntegrityError):
        claim_tasks(ledger,tmp_path/'other',[task('renamed')])
    with pytest.raises(ValueError):
        claim_tasks(ledger,run,[task(text='Changed')])

def test_batch_conflict_rolls_back_new_tasks(ledger,tmp_path):
    claim_tasks(ledger,tmp_path/'first',[task()])
    with pytest.raises(sqlite3.IntegrityError):
        claim_tasks(ledger,tmp_path/'second',[task('new','New'),task()])
    with pytest.raises(ValueError):
        require_claim(ledger,tmp_path/'second','new')

def test_concurrent_claims_have_one_winner(ledger,tmp_path):
    def attempt(i):
        try:
            claim_tasks(ledger,tmp_path/str(i),[task()])
            return True
        except sqlite3.IntegrityError:
            return False
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(attempt,range(4))) == 1

def test_duplicate_within_batch_refused_before_table_creation(ledger,tmp_path):
    with pytest.raises(ValueError,match='Duplicate'):
        claim_tasks(ledger,tmp_path/'run',[task(),task('two')])
    with sqlite3.connect(ledger) as db:
        assert not db.execute("SELECT name FROM sqlite_master").fetchall()

def test_historical_review_claims_bind_candidate_not_only_instruction(tmp_path):
    import sqlite3
    from frontier_task_claims import claim_tasks
    ledger=tmp_path/'ledger.sqlite'
    sqlite3.connect(ledger).close()
    tasks=[{'id':str(i), 'domain':'english', 'partition':'review', 'instruction':'same task',
            'training_eligible':False, 'historical_candidate_sha256':str(i)*64} for i in [1,2]]
    assert claim_tasks(ledger,tmp_path/'run',tasks)['claimed']==2
    with pytest.raises(sqlite3.IntegrityError):
        claim_tasks(ledger,tmp_path/'other',tasks)
    tasks[0]['training_eligible']=True
    with pytest.raises(ValueError,match='no training eligibility'):
        claim_tasks(ledger,tmp_path/'invalid',tasks)
