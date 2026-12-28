"""Sample balanced passage clusters with fresh human-written claims."""
import json,random,hashlib
from pathlib import Path
from collections import defaultdict,Counter
from r5_data import norm
SEED=12120713
def sha(s):return hashlib.sha256(norm(s).encode()).hexdigest()
def claims(matched='data/mnli.jsonl'):
    seen={norm(json.loads(s)['premise']) for s in open(matched,encoding='utf8')}
    src=Path('mnli_mismatch7.jsonl').read_bytes()
    assert hashlib.sha256(src).hexdigest()=='dd259184e0ce69f41beb226b10d4030dc7b04d451920c9c8c39d752ca787d759'
    g=defaultdict(dict)
    for r in map(json.loads,src.splitlines()):
        key=norm(r['premise'])
        if key in seen or r['label'] not in (0,2) or not norm(r['hypothesis']):continue
        g[key].setdefault(r['label'],r)
    groups=defaultdict(list)
    for k,v in g.items():
        if len(v)==2 and v[0]['genre']==v[2]['genre'] and norm(v[0]['hypothesis'])!=norm(v[2]['hypothesis']):
            groups[v[0]['genre']].append(k)
    rng=random.Random(SEED)
    a=[]
    for genre in sorted(groups):
        pool=sorted(groups[genre])
        rng.shuffle(pool)
        for k in pool[:32]:
            x,y=g[k][0],g[k][2]
            a.append(dict(id=x['row_idx'],ids=[x['row_idx'],y['row_idx']],genre=genre,task='n',
                p=x['premise'],q=[x['hypothesis'].strip(),y['hypothesis'].strip()],digest=sha(k),scores={}))
    rng.shuffle(a)
    assert len(a)==len({r['digest'] for r in a})==160
    return a
def bools(path='data/boolq.jsonl'):
    raw=list(map(json.loads,open(path,encoding='utf8')))
    order=list(range(len(raw)));random.Random(121201).shuffle(order)
    seen=set();a=[];n=Counter()
    for i in order:
        row=raw[i];key=sha(row['passage'])
        if key in seen:continue
        seen.add(key)
        y=int(not row['answer'])
        if len(seen)<=2744 or n[y]>=64:continue
        n[y]+=1
        a.append(dict(id=i,position=len(seen)-1,task='b',y=y,p=row['passage'],q=row['question'],digest=key,scores={}))
    assert len(a)==128 and len(seen)==2938
    return a
def panels(matched='data/mnli.jsonl',bp='data/boolq.jsonl'):
    a=[]
    for r in claims(matched):
        for j in (0,1):
            a.append(dict(r,id=r['ids'][j],y=j,q=r['q'][j],scores={}))
    b=bools(bp)
    assert len({r['digest'] for r in a+b})==288
    return a+b
if __name__=='__main__':
    rows=panels('data/mnli.jsonl','data/boolq.jsonl')
    print(Counter((r.get('genre','b'),r['y']) for r in rows))
