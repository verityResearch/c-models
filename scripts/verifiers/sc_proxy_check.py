import json,re,os,sys
SIZES={"uint8":1,"uint16":2,"uint32":4,"uint64":8,"uint128":16,"uint256":32,"address":20,"bool":1,"bytes32":32}
VAR=re.compile(r'^\s*(uint\d+|address|bool|bytes32|mapping\([^)]*\)|uint\d+\[\])\s+(?:(?:public|private|internal)\s+)?(\w+);',re.M)
def layout(src):
    contracts={}
    for m in re.finditer(r'contract\s+(\w+)(?:\s+is\s+([\w\s,]+))?\s*\{([^}]*)\}',src):
        contracts[m.group(1)]=([b.strip() for b in m.group(2).split(',')] if m.group(2) else [],VAR.findall(m.group(3)))
    out={}
    for mn in [n for n in contracts if n[-2:] in('V1','V2')]:
        order=[]
        def lin(n):
            for b in contracts[n][0]: lin(b)
            if n not in order: order.append(n)
        lin(mn); slot=used=0; res={}
        for c in order:
            for t,n in contracts[c][1]:
                sz=SIZES.get(t,32)   # mappings and dynamic arrays take a whole slot
                if sz==32 or used+sz>32:
                    if used: slot,used=slot+1,0
                res[n]=(slot,used); used+=sz
                if sz==32: slot,used=slot+1,0
        out[mn[-2:]]=res
    return out
if __name__ == "__main__":
    d=sys.argv[1].rstrip('/')+'/'
    bad=n=0; coll=0
    for sp in('train','eval'):
      for l in open(d+sp+'.jsonl'):
        r=json.loads(l); n+=1
        v1,v2=r['prompt'].split('// V2')[0],'// V2'+r['prompt'].split('// V2')[1]
        L1=layout(v1)['V1']; L2=layout(v2)['V2']
        if r['answer'].startswith('incompatible: proxy slot collision'):
            # unstructured proxy: V2 must not inherit ProxyStorage yet put a var at slot 0 offset 0..20; check the named var overlaps slot 0
            var=r['answer'].split('with ')[1]
            ok = var in L2 and L2[var][0]==0 and '_impl' not in L2
            bad+= not ok; coll+=1; continue
        moved=[(k,L1[k],L2.get(k)) for k in L1 if L2.get(k)!=L1[k]]
        exp='compatible' if not moved else f"incompatible: {moved[0][0]} moves from slot {moved[0][1][0]} offset {moved[0][1][1]} to slot {moved[0][2][0]} offset {moved[0][2][1]}" if moved[0][2] else 'REMOVED'
        if exp!=r['answer']: bad+=1; print('MISMATCH',r['answer'],'|',exp)
    print('proxy independent check: mismatches',bad,'of',n,'(collision rows',coll,')')
