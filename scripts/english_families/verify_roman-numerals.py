import json,re,collections,itertools
def bitops(p):
    m=re.match(r"An 8-bit register holds ([01]{8})\. Apply, in order: (.*?)\. What does the register hold",p)
    v=int(m.group(1),2)
    for o in m.group(2).split('; '):
        if o=='invert every bit': v=~v&255
        elif (x:=re.match(r'(AND|OR|XOR) with ([01]{8})$',o)):
            k=int(x.group(2),2); v={'AND':v&k,'OR':v|k,'XOR':v^k}[x.group(1)]
        elif (x:=re.match(r'shift (left|right) by (\d)',o)):
            n=int(x.group(2)); v=(v<<n)&255 if x.group(1)=='left' else v>>n
        elif o.startswith('rotate left by 1'): v=((v<<1)|(v>>7))&255
        elif o.startswith('rotate right by 1'): v=((v>>1)|((v&1)<<7))&255
        else: raise ValueError(o)
    return format(v,'08b')
ONES=["","I","II","III","IV","V","VI","VII","VIII","IX"]; TENS=["","X","XX","XXX","XL","L","LX","LXX","LXXX","XC"]; HUN=["","C","CC","CCC","CD","D","DC","DCC","DCCC","CM"]; TH=["","M","MM","MMM"]
def toR(n): return TH[n//1000]+HUN[n//100%10]+TENS[n//10%10]+ONES[n%10]
def fromR(s):
    val={'I':1,'V':5,'X':10,'L':50,'C':100,'D':500,'M':1000}; t=0
    for i,c in enumerate(s):
        t+= -val[c] if i+1<len(s) and val[s[i+1]]>val[c] else val[c]
    return t
def roman(p):
    if (m:=re.match(r"Write (\d+) as a Roman numeral",p)): return toR(int(m.group(1)))
    if (m:=re.match(r"What number does the Roman numeral ([IVXLCDM]+) stand for",p)): return str(fromR(m.group(1)))
    if (m:=re.match(r"Add the Roman numerals ([IVXLCDM]+) and ([IVXLCDM]+)\.",p)): return toR(fromR(m.group(1))+fromR(m.group(2)))
    if (m:=re.match(r"Subtract the Roman numeral ([IVXLCDM]+) from ([IVXLCDM]+)\.",p)): return toR(fromR(m.group(2))-fromR(m.group(1)))
    raise ValueError(p)
def rle(p):
    if (m:=re.match(r"Run-length encode the string (\w+) ",p)): return ''.join(f"{len(list(g))}{k}" for k,g in itertools.groupby(m.group(1)))
    if (m:=re.match(r"Decode the run-length string (\w+) ",p)): return ''.join(c*int(n) for n,c in re.findall(r'(\d+)([a-z])',m.group(1)))
    if (m:=re.match(r"The run-length string (\w+) encodes a word .*? letter (\w) appear",p)): return str(sum(int(n) for n,c in re.findall(r'(\d+)([a-z])',m.group(1)) if c==m.group(2)))
    raise ValueError(p)
for d,fn in (('bitops-8',bitops),('roman-numerals',roman),('run-length',rle)):
    c=collections.Counter(); bad=[]
    for part in('train','eval'):
        for l in open(f'/tmp/cmqwen-families/train-{d}-1/{part}.jsonl'):
            r=json.loads(l)
            try: a=fn(r['prompt'])
            except Exception as e: c[(part,'err')]+=1; bad.append(repr(e)[:80]); continue
            ok=a==r['answer']; c[(part,ok)]+=1
            if not ok: bad.append((r['answer'],a))
    print(d,dict(c),bad[:3])
