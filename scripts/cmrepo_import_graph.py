#!/usr/bin/env python3
"""Build a commit-bound Python import graph using stdlib AST only."""
from __future__ import annotations
import argparse, ast, hashlib, json, subprocess, sys
from pathlib import Path
EXCLUDED={'.git','.logs','.venv','__pycache__','.claude'}
PIPELINES=('strict_c_pipeline','english_meaning_pipeline','gem_pipeline')

def module_name(rel:Path)->str:
 parts=list(rel.with_suffix('').parts)
 if parts[-1]=='__init__': parts.pop()
 return '.'.join(parts)
def resolve_relative(mod,level,current):
 if level == 0: return mod
 base=current.split('.')[:-1]
 if level>len(base)+1:return mod
 prefix=base[:len(base)-level+1] if level>1 else base
 return '.'.join([*prefix,mod]) if mod else '.'.join(prefix)
def _records(root,commit=None):
 if commit:
  entries=[x for x in subprocess.check_output(['git','ls-tree','-r','--name-only',commit],cwd=root,text=True).splitlines() if x.endswith('.py')]
  out=[]
  for name in entries:
   if any(x in Path(name).parts for x in EXCLUDED): continue
   data=subprocess.check_output(['git','show',f'{commit}:{name}'],cwd=root)
   out.append((Path(name),data))
  return out
 out=[]
 for p in sorted(root.rglob('*.py')):
  if any(x in p.relative_to(root).parts for x in EXCLUDED): continue
  out.append((p.relative_to(root),p.read_bytes()))
 return out

def _activated(tree):
 found=set(); vars={}
 for n in ast.walk(tree):
  if isinstance(n, ast.Assign):
   names=[x.id for t in n.targets for x in ([t] if isinstance(t,ast.Name) else [])]
   text=ast.unparse(n.value) if hasattr(ast,'unparse') else ''
   for p in PIPELINES:
    if p in text:
     for name in names: vars[name]=p
 for n in ast.walk(tree):
  if isinstance(n, ast.Call):
   fn = n.func.attr if isinstance(n.func, ast.Attribute) else (n.func.id if isinstance(n.func, ast.Name) else '')
   if fn in {'activate_src_root','activate_pipeline','use_pipeline_root'} and n.args:
    x=n.args[0]; val=x.value if isinstance(x,ast.Constant) else vars.get(x.id) if isinstance(x,ast.Name) else None
    if val:
     for p in PIPELINES:
      if p in str(val): found.add(p)
   if fn in {'insert','append'} and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Attribute) and n.func.value.attr=='path':
    for x in ast.walk(n):
     val=x.value if isinstance(x,ast.Constant) else vars.get(x.id) if isinstance(x,ast.Name) else None
     if val:
      for p in PIPELINES:
       if p in str(val): found.add(p)
 return found

def build_graph(root:Path,commit=None):
 root=root.resolve(); records=_records(root,commit); modules={module_name(p):p for p,_ in records}; data_by={module_name(p):d for p,d in records}; edges={m:set() for m in modules}; unresolved={m:set() for m in modules}; ambiguous={m:set() for m in modules}; errors=[]
 stdlib=set(getattr(sys,'stdlib_module_names',()))
 def add_name(owner,name,activated,owner_pipeline=None):
  candidates=[]
  # Level-0 bare imports resolve first against the importer's directory, as
  # scripts are executed with that directory on sys.path.
  base=name.split('.')[0]
  parts=owner.split('.')[:-1]
  local='.'.join([*parts,base]) if parts else base
  if local in modules: candidates=[local]
  elif f'scripts.{base}' in modules: candidates=[f'scripts.{base}']
  target=name
  while target and target not in modules: target=target.rsplit('.',1)[0] if '.' in target else ''
  if target and not candidates: candidates=[target]
  elif name.startswith('src.') or name=='src':
   suffix=name[4:] if name.startswith('src.') else ''
   roots = [p for p in activated if p != owner_pipeline] if owner_pipeline else list(activated)
   if owner_pipeline and not roots: roots=[owner_pipeline]
   for p in roots: 
    cand=f'{p}.src'+(f'.{suffix}' if suffix else '')
    while cand and cand not in modules: cand=cand.rsplit('.',1)[0] if '.' in cand else ''
    if cand and cand not in candidates: candidates.append(cand)
   if not candidates and not owner_pipeline:
    for p in PIPELINES:
     cand=f'{p}.src'+(f'.{suffix}' if suffix else '')
     while cand and cand not in modules: cand=cand.rsplit('.',1)[0] if '.' in cand else ''
    if cand and cand not in candidates: candidates.append(cand)
  elif name=='main':
   roots = [p for p in activated if p != owner_pipeline] if owner_pipeline else (sorted(activated) if activated else PIPELINES)
   if owner_pipeline and not roots: roots=[owner_pipeline]
   for p in roots:
    cand=f'{p}.main'
    if cand in modules:candidates.append(cand)
  if len(candidates)>1 and (name.startswith('src.') or name == 'src'):
   # Existence filtering is only for genuinely ambiguous src resolution. Own-
   # pipeline and single-root activation candidates are never filtered away.
   suffix=name[4:] if name.startswith('src.') else ''
   valid=[]
   for cand in candidates:
    exact=f"{cand}.src.{suffix}" if suffix else f"{cand}.src"
    if exact in modules or cand in modules: valid.append(cand)
   if valid: candidates=valid
  if len(candidates)>1: ambiguous[owner].update(candidates)
  if candidates: edges[owner].update(x for x in candidates if x!=owner)
  elif name.split('.')[0] not in stdlib and name not in {'typing','collections','dataclasses','pathlib','hashlib','json','argparse','os','sys','re','math','time','subprocess','abc','enum','functools','itertools','contextlib','tempfile','sqlite3','glob','shutil','signal','stat','secrets','base64','binascii','concurrent','urllib','threading','multiprocessing','warnings','traceback','inspect','types','weakref','copy','logging','random','string','textwrap','datetime','zoneinfo','platform','io'}:
   unresolved[owner].add(name)
 for mod,data in data_by.items():
  try: tree=ast.parse(data.decode(),filename=mod); activated=_activated(tree); owner_pipeline=mod.split('.')[0] if mod.split('.')[0] in PIPELINES else None
  except (SyntaxError,UnicodeDecodeError) as e: errors.append({'module':mod,'error':f'{type(e).__name__}: {e}'}); continue
  for n in ast.walk(tree):
   if isinstance(n,ast.Import):
    for a in n.names:add_name(mod,a.name,activated,owner_pipeline)
   elif isinstance(n,ast.ImportFrom):
    base=resolve_relative(n.module or '',n.level,mod)
    for a in n.names:add_name(mod,f'{base}.{a.name}' if base else a.name,activated,owner_pipeline)
   elif isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name) and n.func.value.id=='importlib' and n.func.attr=='import_module' and n.args and isinstance(n.args[0],ast.Constant) and isinstance(n.args[0].value,str): add_name(mod,n.args[0].value,activated,owner_pipeline)
   elif isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name) and n.func.value.id=='importlib.util' and n.func.attr=='spec_from_file_location':
    if n.args and isinstance(n.args[0],ast.Constant) and isinstance(n.args[0].value,str): add_name(mod,n.args[0].value,activated,owner_pipeline)
 def scc():
  idx={};low={};stack=[];on=set();out=[];i=0
  def visit(v):
   nonlocal i;i0=i;idx[v]=low[v]=i;i+=1;stack.append(v);on.add(v)
   for w in edges[v]:
    if w not in idx:visit(w);low[v]=min(low[v],low[w])
    elif w in on:low[v]=min(low[v],idx[w])
   if low[v]==idx[v]:
    c=[]
    while 1:
     w=stack.pop();on.remove(w);c.append(w)
     if w==v:break
    out.append(sorted(c))
  for v in sorted(edges):
   if v not in idx:visit(v)
  return sorted(out,key=lambda c:c[0])
 comps=scc();cid={m:i for i,c in enumerate(comps) for m in c};dag={i:set() for i in range(len(comps))}
 for a,bs in edges.items():
  for b in bs:
   if cid[a]!=cid[b]:dag[cid[a]].add(cid[b])
 indeg={i:0 for i in dag}
 for bs in dag.values():
  for b in bs:indeg[b]+=1
 order=[];ready=sorted(i for i,n in indeg.items() if n==0)
 while ready:
  i=ready.pop(0);order.append(i)
  for b in sorted(dag[i]):
   indeg[b]-=1
   if indeg[b]==0:ready.append(b);ready.sort()
 manifest=[{'path':str(p),'module':module_name(p),'sha256':hashlib.sha256(d).hexdigest()} for p,d in records]
 mh=hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest()
 return {'schema_version':2,'source_commit':commit,'source_manifest_sha256':mh,'files':manifest,'edges':{k:sorted(v) for k,v in sorted(edges.items())},'ambiguous_edges':{k:sorted(v) for k,v in sorted(ambiguous.items()) if v},'unresolved_imports':{k:sorted(v) for k,v in sorted(unresolved.items()) if v},'strongly_connected_components':comps,'dependency_order':[comps[i] for i in order],'errors':errors,'cross_pipeline_imports':[{'from':a,'to':b} for a,bs in sorted(edges.items()) if not any(x in a.split('.') for x in ('tests',)) for b in sorted(bs) if a.split('.')[0] in PIPELINES and b.split('.')[0] in PIPELINES and a.split('.')[0]!=b.split('.')[0]]}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--commit');ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();o=build_graph(a.root,a.commit);a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(o,indent=2,sort_keys=True)+'\n');print(json.dumps({'files':len(o['files']),'edges':sum(len(v) for v in o['edges'].values()),'ambiguous_edges':sum(len(v) for v in o['ambiguous_edges'].values()),'sccs':len(o['strongly_connected_components']),'cycles':sum(len(c)>1 for c in o['strongly_connected_components']),'errors':len(o['errors']),'source_commit':o['source_commit'],'source_manifest_sha256':o['source_manifest_sha256']},sort_keys=True))
if __name__=='__main__':main()
