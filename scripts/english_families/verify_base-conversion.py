import json,re,collections,math
def baseconv(p):
    D="0123456789ABCDEF"
    def fmt(n,b):
        s=''
        if n==0: return '0'
        while n: s=D[n%b]+s; n//=b
        return s
    if (m:=re.match(r"Write the decimal number (\d+) in base (\d+)\.",p)): return fmt(int(m.group(1)),int(m.group(2)))
    if (m:=re.match(r"What is the decimal value of (\w+) written in base (\d+)\?",p)): return str(int(m.group(1),int(m.group(2))))
    if (m:=re.match(r"Convert (\w+) from base (\d+) to base (\d+)\.",p)): return fmt(int(m.group(1),int(m.group(2))),int(m.group(3)))
    raise ValueError(p)
def sortpass(p):
    m=re.match(r"The list (\[.*?\]) is sorted (smallest first \(ascending\)|largest first \(descending\)) with (bubble|insertion|selection) sort .*? after exactly (\d+) (?:pass|passes|step|steps)\?",p)
    a=json.loads(m.group(1)); desc='desc' in m.group(2); algo=m.group(3); k=int(m.group(4))
    key=lambda x:-x if desc else x
    if algo=='insertion':
        # after k insertion steps the first k+1 items are the sorted prefix, the rest untouched
        return str(sorted(a[:k+1],key=key)+a[k+1:])
    if algo=='selection':
        b=a[:]
        for i in range(k):
            j=min(range(i,len(b)),key=lambda t:(key(b[t]),t)); b[i],b[j]=b[j],b[i]   # first extreme item wins ties (values distinct anyway)
        return str(b)
    b=a[:]
    for _ in range(k):
        for i in range(len(b)-1):
            if key(b[i])>key(b[i+1]): b[i],b[i+1]=b[i+1],b[i]
    return str(b)
def modular(p):
    if (m:=re.match(r"What is the greatest common divisor of (\d+) and (\d+)\?",p)): return str(math.gcd(int(m.group(1)),int(m.group(2))))
    if (m:=re.match(r"What is the least common multiple of (\d+) and (\d+)\?",p)): return str(math.lcm(int(m.group(1)),int(m.group(2))))
    if (m:=re.match(r"What is the remainder when (\d+) is divided by (\d+)\?",p)): return str(int(m.group(1))%int(m.group(2)))
    if (m:=re.match(r"Find the modular inverse of (\d+) modulo (\d+)",p)): return str(pow(int(m.group(1)),-1,int(m.group(2))))
    if (m:=re.match(r"What is (\d+) raised to the power (\d+), taken modulo (\d+)\?",p)): return str(pow(int(m.group(1)),int(m.group(2)),int(m.group(3))))
    raise ValueError(p)
for d,fn in (('base-conversion',baseconv),('sort-passes',sortpass),('modular-arith',modular)):
    c=collections.Counter(); bad=[]
    for part in('train','eval'):
        for l in open(f'/tmp/cmqwen-families/train-{d}-1/{part}.jsonl'):
            r=json.loads(l)
            try: a=fn(r['prompt'])
            except Exception as e: c[(part,'err')]+=1; bad.append(repr(e)[:80]); continue
            ok=a==r['answer']; c[(part,ok)]+=1
            if not ok: bad.append((r['prompt'][-80:],r['answer'],a))
    print(d,dict(c),bad[:3])
