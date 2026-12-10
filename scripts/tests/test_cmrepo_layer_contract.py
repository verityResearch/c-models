import json
from pathlib import Path
ROOT=Path(__file__).parents[2]
ORDER={p:i for i,p in enumerate(['c_models_core','c_models_model','c_models_verification','c_models_analyzer_closure','c_models_generation','c_models_audit_reporting','c_models_judging_admission','c_models_corpus','c_models_training','c_models_evaluation_export','c_models_operations'])}
def load():
 d=json.loads((ROOT/'docs/reference/catalog/cmrepo-import-graph.a36ccfcb.json').read_text()); a=json.loads((ROOT/'docs/reference/catalog/cmrepo-module-allocations.a36ccfcb.json').read_text())['modules']; return d,a
def test_violation_catalog_is_mechanical():
 d,a=load(); cat=json.loads((ROOT/'docs/reference/catalog/cmrepo-layer-violations.a36ccfcb.json').read_text())
 expected=[]
 for src,targets in d['edges'].items():
  for dst in targets:
   if src in a and dst in a and ORDER[a[src]]<ORDER[a[dst]]: expected.append((src,dst))
 assert {(x['from'],x['to']) for x in cat['violations']}==set(expected)
 assert cat['count']==len(expected)
def test_sccs_single_package():
 d,a=load()
 for s in d['strongly_connected_components']:
  vals={a[x] for x in s if x in a}
  if len(s)>1: assert len(vals)==1

def test_operations_has_no_incoming_edges():
 d,a=load()
 for src,targets in d['edges'].items():
  for dst in targets:
   if a.get(dst)=='c_models_operations' and src in a: assert a.get(src)=='c_models_operations', (src,dst)

def test_package_dependency_graph_is_dag():
    d,a=load(); g={p:set() for p in set(a.values())}
    for src,targets in d['edges'].items():
        if src not in a: continue
        for dst in targets:
            if dst in a and a[src]!=a[dst]: g[a[src]].add(a[dst])
    seen=set(); active=set()
    def visit(v):
        if v in active:return False
        if v in seen:return True
        active.add(v)
        if not all(visit(w) for w in g[v]):return False
        active.remove(v);seen.add(v);return True
    assert all(visit(v) for v in g)


def test_no_package_owns_more_than_40_percent():
    d,a=load(); non_test=[m for m in a if '.tests.' not in m and not m.startswith('scripts.tests')]
    from collections import Counter
    counts=Counter(a[m] for m in non_test)
    assert max(counts.values()) <= len(non_test)*0.40, counts

def test_strict_order_has_no_violations():
    d,a=load(); cat=json.loads((ROOT/'docs/reference/catalog/cmrepo-layer-violations.a36ccfcb.json').read_text())
    assert cat['count']==0, cat['violations'][:5]
