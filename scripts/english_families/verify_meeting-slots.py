import json,re,collections,datetime
def ledger(p):
    m=re.match(r"Opening balances: (.*?)\. Transactions in order: (.*?)\. (Who holds the most money at the end\?|How much does (\w+) hold at the end\?)",p)
    bal={a:int(b) for a,b in re.findall(r'(\w+) (\d+)',m.group(1))}
    for t in m.group(2).split('; '):
        if (x:=re.match(r'(\w+) sends (\d+) to (\w+)$',t)): bal[x.group(1)]-=int(x.group(2)); bal[x.group(3)]+=int(x.group(2))
        elif (x:=re.match(r'(\w+) deposits (\d+)$',t)): bal[x.group(1)]+=int(x.group(2))
        elif (x:=re.match(r'(\w+) pays a fee of (\d+)$',t)): bal[x.group(1)]-=int(x.group(2))
        else: raise ValueError(t)
        assert min(bal.values())>=0
    if m.group(4): return str(bal[m.group(4)])
    return max(bal,key=bal.get)
MN="January February March April May June July August September October November December".split()
def dparse(s):
    d,mn,y=s.split(); return datetime.date(int(y),MN.index(mn)+1,int(d))
def dfmt(t): return f"{t.day} {MN[t.month-1]} {t.year}"
def dates(p):
    if (m:=re.match(r"What date is (\d+) days after (.*?)\? Answer",p)): return dfmt(dparse(m.group(2))+datetime.timedelta(days=int(m.group(1))))
    if (m:=re.match(r"Which day of the week was (.*?), given",p)): return dparse(m.group(1)).strftime('%A')
    if (m:=re.match(r"How many days are there from (.*?) to (.*?)\? Answer",p)): return str((dparse(m.group(2))-dparse(m.group(1))).days)
    raise ValueError(p)
def slots(p):
    m=re.match(r"(.*?)A meeting of (\d+) minutes must be held",p); need=int(m.group(2))
    busy=collections.defaultdict(lambda:[False]*1440)
    for nm,ivs in re.findall(r'(\w+) is busy ([\d:\-, ]+)\.',m.group(1)):
        for a,b in re.findall(r'(\d\d):(\d\d)-(\d\d):(\d\d)',ivs) and [((int(x[0])*60+int(x[1])),(int(x[2])*60+int(x[3]))) for x in re.findall(r'(\d\d):(\d\d)-(\d\d):(\d\d)',ivs)]:
            for t in range(a,b): busy[nm][t]=True
    for s in range(540,1020-need+1,15):
        if all(not any(arr[s:s+need]) for arr in busy.values()): return f"{s//60:02d}:{s%60:02d}"
    return None
for d,fn in (('ledger-balances',ledger),('date-arith',dates),('meeting-slots',slots)):
    c=collections.Counter(); bad=[]
    for part in('train','eval'):
        for l in open(f'/tmp/cmqwen-families/train-{d}-1/{part}.jsonl'):
            r=json.loads(l)
            try: a=fn(r['prompt'])
            except Exception as e: c[(part,'err')]+=1; bad.append(repr(e)[:80]); continue
            ok=a==r['answer']; c[(part,ok)]+=1
            if not ok: bad.append((r['prompt'][-70:],r['answer'],a))
    print(d,dict(c),bad[:3])
