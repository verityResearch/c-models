from pathlib import Path

def test_one_current_snapshot_per_catalog_kind():
    d=Path(__file__).parents[2]/'docs/reference/catalog'
    for kind in ('import-graph','edge-contracts','module-allocations','layer-violations'):
        files=list(d.glob(f'cmrepo-{kind}.*.json'))
        assert len(files)==1, (kind,files)
