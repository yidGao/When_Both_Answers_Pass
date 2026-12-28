"""Deterministic MultiNLI sentence triplets. Keep original shuffled premise order."""
from collections import OrderedDict
import json,random,hashlib
def norm(s):return ' '.join(s.lower().split())
def triplets(path='data/mnli.jsonl'):
    raw=[json.loads(line) for line in open(path,encoding='utf-8')]
    order=list(range(len(raw)))
    random.Random(121201).shuffle(order)
    groups=OrderedDict()
    for i in order:
        r=raw[i]
        if r['label'] not in range(3):continue
        groups.setdefault(norm(r['premise']),{}).setdefault(r['label'],i)
    rows=[]
    for split,start,end,count in [('cal',0,1264,192),('test',2680,3334,320)]:
        rr=[]
        for pos,(key,labels) in enumerate(groups.items()):
            if not start<=pos<end or len(labels)!=3:continue
            ids=[labels[c] for c in (0,2,1)]
            a=[raw[i]['hypothesis'].strip() for i in ids]
            if len(set(map(norm,a)))<3 or any(not w for w in a):continue
            rr.append(dict(id=pos,task='natural',ids=ids,split=split,genre=raw[ids[0]]['genre'],
                digest=hashlib.sha256(key.encode()).hexdigest(),p=raw[ids[0]]['premise'].strip(),q=a,
                lengths=[len(w.split()) for w in a],scores={}))
            if len(rr)==count:break
        assert len(rr)==count
        rng=random.Random(12120501+start)
        first=[0,1]*(count//2)
        rng.shuffle(first)
        for r,j in zip(rr,first):r['observed']=j
        rows.extend(rr)
    assert len(set(r['digest'] for r in rows))==512
    return rows
if __name__=='__main__':
    import sys
    data=triplets(sys.argv[1])
    print('items',len(data),'last position',data[-1]['id'],'pairs',sum(x['observed'] for x in data))
