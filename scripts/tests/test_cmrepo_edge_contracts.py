import ast, json, subprocess
from pathlib import Path

def test_edge_contracts_are_allocated_and_layered():
    root=Path(__file__).parents[2]; snap=json.loads((root/'docs/reference/catalog/cmrepo-import-graph.a36ccfcb.json').read_text()); tab=json.loads((root/'docs/reference/catalog/cmrepo-edge-contracts.a36ccfcb.json').read_text()); alloc=json.loads((root/'docs/reference/catalog/cmrepo-module-allocations.a36ccfcb.json').read_text())['modules']
    def test(m): return '.tests.' in m or m.startswith('scripts.tests') or '.test_' in m
    roots={'strict_c_pipeline','english_meaning_pipeline','gem_pipeline','scripts'}
    top=lambda m:m.split('.')[0] if m.split('.')[0] in roots else None
    expected={(a,b) for a,bs in snap['edges'].items() if not test(a) for b in bs if top(a) and top(b) and top(a)!=top(b)}
    rows={(r['importer_module'],r['imported_module']):r for r in tab['edges']}
    assert set(rows)==expected and len(rows)==len(expected)
    assert tab['edge_count']==len(expected)
    allmods={m for m in snap['edges'] if not test(m)} | {b for bs in snap['edges'].values() for b in bs if not test(b)}
    assert allmods <= set(alloc)
    assert all(r['importer_module'] in alloc and r['imported_module'] in alloc for r in rows.values())
    h=rows[('gem_pipeline.harvest_checkpoint_errors','strict_c_pipeline.src.verification.engine')]
    assert 'VerificationEngine' in h['imported_names']
    for (a,b),r in rows.items():
        assert r['target_package']==alloc.get(b,r['target_package'])
        if r['imported_names']==['<whole-module>']: assert r['whole_module_justification']
    for scc in snap['strongly_connected_components']:
        if len(scc)>1 and all(m in alloc for m in scc): assert len({alloc.get(m) for m in scc})==1
