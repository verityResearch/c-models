import json,re,collections,datetime
from collections import deque
DAYS="Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
base=datetime.datetime(2024,1,1)   # a Monday
def clock(p):
    m=re.match(r"The clock reads (\w+) (\d+):(\d+)(?: (am|pm))?\. What day and time is it (\d+) hours and (\d+) minutes (before that|later)\?",p)
    day,h,mi,ap,dh,dm,dirn=m.groups(); h=int(h); 
    if ap: h=h%12+(12 if ap=='pm' else 0)
    t=base+datetime.timedelta(days=DAYS.index(day),hours=h,minutes=int(mi))
    d=datetime.timedelta(hours=int(dh),minutes=int(dm)); t=t-d if dirn=='before that' else t+d
    t=base+(t-base)%datetime.timedelta(days=7)
    name=DAYS[t.weekday()]
    if ap: hh=t.hour%12 or 12; return f"{name} {hh}:{t.minute:02d} {'am' if t.hour<12 else 'pm'}"
    return f"{name} {t.hour:02d}:{t.minute:02d}"
def perm(p):
    m=re.match(r"A row has (\d+) slots, positions numbered from 1 on the left, holding in order: (.*?)\. Apply, in order: (.*?)\. (Which item is in position (\d+) at the end\?|In which position is (\w+) at the end\?)",p)
    n,items,ops,_,k,it=m.groups(); items=items.split(', '); dq=deque(items)
    for o in ops.split('; '):
        if o.startswith('swap positions'):
            a,b=map(int,re.findall(r'\d+',o)); a-=1;b-=1; dq[a],dq[b]=dq[b],dq[a]
        elif 'one place left' in o: dq.rotate(-1)
        elif 'one place right' in o: dq.rotate(1)
        elif o=='reverse the whole row': dq=deque(reversed(dq))
        else: raise ValueError(o)
    if k: return list(dq)[int(k)-1]
    return str(list(dq).index(it)+1)
def sedit(p):
    m=re.match(r"Start with the word '(\w+)'\. Apply, in order: (.*?)\. What is the final string\?",p)
    s=m.group(1)
    for o in m.group(2).split('; '):
        if o=='reverse the letters': s=''.join(reversed(s))
        elif o=='convert to capital letters': s=s.upper()
        elif (x:=re.match(r'delete the first (\d) letters?$',o)): s=s[int(x.group(1)):]
        elif (x:=re.match(r'delete the last (\d) letters?$',o)): s=s[:len(s)-int(x.group(1))]
        elif (x:=re.match(r"append '(\w+)' at the end",o)): s=s+(x.group(1).upper() if o.endswith('case)') else x.group(1))
        elif (x:=re.match(r"replace every '(\w)' with '(\w)'",o)): s=s.replace(x.group(1),x.group(2))
        elif o.startswith('remove all vowels'): s=re.sub('[aeiouAEIOU]','',s)
        elif o=='write the word twice in a row': s=s+s
        else: raise ValueError(o)
    return s
for d,fn in (('clock-arith',clock),('permutation-tracking',perm),('string-edit',sedit)):
    c=collections.Counter(); bad=[]
    for part in('train','eval'):
        for l in open(f'/tmp/cmqwen-families/train-{d}-1/{part}.jsonl'):
            r=json.loads(l)
            try: a=fn(r['prompt'])
            except Exception as e: c[(part,'err')]+=1; bad.append(repr(e)[:80]); continue
            ok=a==r['answer']; c[(part,ok)]+=1
            if not ok: bad.append((r['answer'],a))
    print(d,dict(c),bad[:3])
