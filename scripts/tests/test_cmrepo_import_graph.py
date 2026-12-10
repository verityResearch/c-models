from pathlib import Path
import json
from cmrepo_import_graph import build_graph

def write(root, name, text):
 p=root/name; p.parent.mkdir(parents=True,exist_ok=True); p.write_text(text)

def test_graph_resolves_relative_and_reports_cycle(tmp_path):
 write(tmp_path,'pkg/__init__.py','')
 write(tmp_path,'pkg/a.py','from . import b\n')
 write(tmp_path,'pkg/b.py','from . import c\n')
 write(tmp_path,'pkg/c.py','from . import a\n')
 out=build_graph(tmp_path)
 assert out['edges']['pkg.a']==['pkg.b']
 assert out['edges']['pkg.b']==['pkg.c']
 assert out['edges']['pkg.c']==['pkg.a']
 assert any(set(x)=={'pkg.a','pkg.b','pkg.c'} for x in out['strongly_connected_components'])
 assert out['source_manifest_sha256']

def test_graph_ignores_external_and_excluded(tmp_path):
 write(tmp_path,'main.py','import json\nimport missing_pkg\n')
 write(tmp_path,'__pycache__/ignored.py','import main\n')
 out=build_graph(tmp_path)
 assert out['edges']['main']==[]
 assert out['unresolved_imports']['main']==['missing_pkg']
 assert all('ignored.py' not in x['path'] for x in out['files'])

def test_pipeline_src_activation_and_future_are_resolved(tmp_path):
 write(tmp_path,'strict_c_pipeline/src/verification/engine.py','')
 write(tmp_path,'scripts/tool.py','from __future__ import annotations\nimport sys\nsys.path.insert(0, "strict_c_pipeline")\nfrom src.verification import engine\n')
 out=build_graph(tmp_path)
 assert 'strict_c_pipeline.src.verification.engine' in out['edges']['scripts.tool']
 assert '__future__.annotations' not in out['unresolved_imports'].get('scripts.tool', [])

def test_pipeline_local_src_binds_to_own_pipeline(tmp_path):
 write(tmp_path,'strict_c_pipeline/src/verification/engine.py','')
 write(tmp_path,'strict_c_pipeline/check.py','from src.verification import engine\n')
 out=build_graph(tmp_path)
 assert out['edges']['strict_c_pipeline.check']==['strict_c_pipeline.src.verification.engine']
 assert not out['ambiguous_edges'].get('strict_c_pipeline.check')

def test_single_pipeline_activation_excludes_other_src_roots(tmp_path):
    from cmrepo_import_graph import build_graph
    p=tmp_path/'scripts'; p.mkdir(); (p/'admit.py').write_text('''from pathlib import Path\nimport sys\nroot=Path(__file__).resolve().parents[1]/"strict_c_pipeline"\nsys.path.insert(0,str(root))\nfrom src.verification.engine import VerificationEngine\n''')
    out=build_graph(tmp_path)
    edges=out['edges']['scripts.admit']
    assert not any(x.startswith('english_meaning_pipeline.') for x in edges)

def test_activation_helper_and_candidate_filter(tmp_path):
    from cmrepo_import_graph import build_graph
    (tmp_path/'scripts').mkdir()
    (tmp_path/'strict_c_pipeline/src/verification').mkdir(parents=True)
    (tmp_path/'strict_c_pipeline/src/verification/forced_edge_graph.py').write_text('')
    (tmp_path/'english_meaning_pipeline/src/verification').mkdir(parents=True)
    (tmp_path/'english_meaning_pipeline/src/verification/engine.py').write_text('')
    (tmp_path/'scripts/family.py').write_text('activate_src_root("strict_c_pipeline")\nfrom src.verification.engine import X\n')
    (tmp_path/'scripts/tracing.py').write_text('from src.verification.forced_edge_graph import X\n')
    out=build_graph(tmp_path)
    assert not any(x.startswith('english_meaning_pipeline.') for x in out['edges']['scripts.family'])
    assert not any(x.startswith('english_meaning_pipeline.') for x in out['edges']['scripts.tracing'])

def test_golden_edges_survive_resolution():
    from cmrepo_import_graph import build_graph
    out=build_graph(__import__('pathlib').Path(__file__).parents[2], 'fc5f01e6')
    golden=[
      ('scripts.admit_output_candidates','strict_c_pipeline.src.verification.engine'),
      ('gem_pipeline.harvest_checkpoint_errors','strict_c_pipeline.src.verification.engine'),
      ('gem_pipeline.run_grpo_reinforcement','strict_c_pipeline.src.verification.reward'),
      ('strict_c_pipeline.src.generation.converter','strict_c_pipeline.src.verification.engine'),
      ('scripts.dedupe_candidates','scripts.admit_output_candidates'),
    ]
    for a,b in golden: assert b in out['edges'].get(a, set())

def test_bare_sibling_imports_in_scripts_are_edges():
    import ast, json, subprocess
    from pathlib import Path
    from cmrepo_import_graph import build_graph
    root=Path(__file__).parents[2]; sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(); out=build_graph(root,sha)
    modules=set(out['edges'])
    for mod,path in [(x['module'],x['path']) for x in json.loads(subprocess.check_output(['python3','-c','import json;print(json.dumps(json.load(open("docs/reference/catalog/cmrepo-import-graph.a36ccfcb.json"))["files"]))'],cwd=root,text=True))]:
        if not mod.startswith('scripts.') or '.tests.' in mod: continue
        try: tree=ast.parse(subprocess.check_output(['git','show',f'{sha}:{path}'],cwd=root,text=True))
        except Exception: continue
        for n in ast.walk(tree):
            vals=[]
            if isinstance(n,ast.Import): vals=[x.name for x in n.names]
            elif isinstance(n,ast.ImportFrom) and n.level==0: vals=[n.module or '']
            for v in vals:
                if '.' not in v and f'scripts.{v}' in modules:
                    assert f'scripts.{v}' in out['edges'].get(mod,[])
