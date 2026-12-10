import json,re,collections,sys
from collections import deque
def solve(p):
    m=re.match(r'Start with an empty (stack|queue|deque)\. Apply these operations in order: (.*?)\. (How many|Which item would|Which item was)',p)
    kind=m.group(1); ops=m.group(2).split('; ')
    d=deque(); last=None
    for o in ops:
        parts=o.split(' ')
        if len(parts)==2: d.append(parts[1])           # push/enqueue/push_back <item>
        else:
            assert len(parts)==1
            last = d.pop() if kind=='stack' else d.popleft()
    tail=p[m.end(2)+2:]
    if tail.startswith('How many'): return str(len(d))
    if tail.startswith('Which item would'): return d[-1] if kind=='stack' else d[0]
    return last
c=collections.Counter(); bad=[]
for part in('train','eval'):
    for l in open(f'/tmp/cmqwen-families/train-stack-queue-1/{part}.jsonl'):
        r=json.loads(l); a=solve(r['prompt']); ok=a==r['answer']; c[(part,ok)]+=1
        if not ok: bad.append((r['id'][:8],r['answer'],a))
print(dict(c),bad[:3])
k=collections.Counter((json.loads(l)['kind'],json.loads(l)['question']) for l in open('train.jsonl')); print(k)
