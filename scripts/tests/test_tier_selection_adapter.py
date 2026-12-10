import json
from tier_selection_adapter import adapt

def test_adapter_preserves_order_and_drops_deduped(tmp_path):
 inv=tmp_path/'i.json'; out=tmp_path/'s.json'
 inv.write_text(json.dumps({'rows':[{'id':'b'},{'id':'a','dedupe_of':'cmSamples'},{'id':'c'}]}))
 assert adapt(inv,out)==['b','c']
 assert json.loads(out.read_text())==['b','c']
