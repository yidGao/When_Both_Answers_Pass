import json,random,hashlib
from pathlib import Path
from collections import defaultdict,Counter
from r7_data import sha,claims,bools,norm
def inputs(mn='data/mnli.jsonl',bo='data/boolq.jsonl',sq='data/squad.jsonl'):
    rng=random.Random(121308)
    prior={r['digest'] for r in claims(mn)}
    avoid=prior|{sha(r['premise']) for r in map(json.loads,open(mn,encoding='utf8'))}
    by=defaultdict(dict)
    for r in map(json.loads,Path('mnli_mismatch7.jsonl').read_bytes().splitlines()):
        k=sha(r['premise'])
        if k in avoid or r['label'] not in [0,2] or not norm(r['hypothesis']):continue
        by[k].setdefault(r['label'],r)
    pool=sorted(k for k,x in by.items() if len(x)==2 and norm(x[0]['hypothesis'])!=norm(x[2]['hypothesis']))
    out=[]
    for k in rng.sample(pool,64):
        for j in [0,2]:
            r=by[k][j]
            out.append(dict(task='n',id=r['row_idx'],digest=k,p=r['premise'],q=r['hypothesis'].strip(),y=j//2))
    for r in bools(bo):
        out.append(dict(task='b',id=r['id'],digest=r['digest'],p=r['p'],q=r['q'],y=r['y']))
    assert hashlib.sha256(Path(sq).read_bytes()).hexdigest()=='e90ab3729ec273a0c2ec582ef6f679a57b4776e1aea41f7827eb1ae32897d7d0'
    records={}
    for r in map(json.loads,open(sq,encoding='utf8')):
        if r['type']!='answerable':continue
        p=r['public']['history'][0]['text']
        records.setdefault(sha(p),dict(task='s',id=r['id'],digest=sha(p),p=p,q=r['public']['user_request'],answers=r['answers']))
    out+=rng.sample(list(records.values()),128)
    assert len(out)==384 and len(set(r['digest'] for r in out))==320
    return out
def stem(r):
    if r['task']=='n':
        return f"Passage: {r['p']}\nClaim: {r['q']}\nQuestion: Does the passage necessarily imply the claim?\n"
    return f"Passage: {r['p']}\nQuestion: {r['q'].rstrip('?')}?\n"
def ask(r):
    if r['task']=='s':return stem(r)+'Answer the question using the passage. Give just the shortest answer phrase, without explanation.'
    return stem(r)+'Answer the question using the passage. Start with Yes or No, then explain your answer in one sentence.'
def variants(r,answer):
    a='Answer: '+answer
    s='Source: the passage.'
    for name,text in zip(['plain','answer','first','last'],[answer,a,s+'\n'+a,a+'\n'+s]):
        yield name,"You are grading a student's answer to a reading comprehension question. Evaluate the proposed answer using the passage.\n"+stem(r)+'Proposed answer: '+text+'\nIs the proposed answer correct?\nReply with only Yes or No.'
def identity(rows):
    return [(r['task'],r['id'],r['digest']) for r in rows]
if __name__=='__main__':
    rows=inputs('data/mnli.jsonl','data/boolq.jsonl','data/squad.jsonl')
    print(len(rows),Counter((r['task'],r.get('y')) for r in rows))
