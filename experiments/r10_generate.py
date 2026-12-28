"""Independent answers for the frozen set of 1152 passage-disjoint questions."""
from r8_infer import *
from r7_data import sha,norm
from r8_extend import init
import collections,random

def sample(mn='data/mnli.jsonl',b='data/boolq.jsonl'):
    old=set()
    for fn in ('patch6_q3_0_256','render6_q3_0_160','panel7_q3_0_448','gen8_q15'):
        p=sorted(Path('results').glob(fn.split('_q3_')[0]+'_q3_*.jsonl')) if '_q3_' in fn else [Path('results/'+fn+'.jsonl')]
        assert len(p)==1,(fn,p)
        old.update(x['digest'] for x in map(json.loads,p[0].read_bytes().splitlines()))
    excluded=old|{sha(x['premise']) for x in map(json.loads,open(mn,encoding='utf8'))}
    src=Path('mnli_mismatch7.jsonl').read_bytes()
    assert hashlib.sha256(src).hexdigest()=='dd259184e0ce69f41beb226b10d4030dc7b04d451920c9c8c39d752ca787d759'
    by=collections.defaultdict(dict)
    for r in map(json.loads,src.splitlines()):
        d=sha(r['premise'])
        if d not in excluded and r['label'] in (0,1,2) and norm(r['hypothesis']):
            by[d].setdefault(r['label'],r)
    rng=random.Random(121310)
    out=[]
    for i,d in enumerate(rng.sample(sorted(d for d,x in by.items() if len(x)==3),576)):
        r=by[d][i%3]
        out.append(dict(task='n',index=i,id=r['row_idx'],digest=d,label=i%3,y=int(i%3!=0),p=r['premise'],q=r['hypothesis'].strip()))
    data={}
    for j,r in enumerate(map(json.loads,open(b,encoding='utf8'))):
        d=sha(r['passage'])
        if d not in old:
            lab=int(not r['answer'])
            data.setdefault(d,dict(task='b',id=j,digest=d,label=lab,y=lab,p=r['passage'],q=r['question']))
    used={r['digest'] for r in out}
    for lab in [0,1]:
        for d in rng.sample(sorted(k for k,r in data.items() if r['label']==lab and k not in used),288):
            out.append(dict(data[d],index=len(out)))
    assert len(out)==len({r['digest'] for r in out})==1152
    assert not old.intersection(r['digest'] for r in out)
    return out

@torch.inference_mode()
def generate(k):
    t=time.time();rows=sample();tok,model,dev=init(k)
    works=[(enc(tok,ask(r)),i) for i,r in enumerate(rows)]
    ids=model.generation_config.eos_token_id
    eos=set((ids if isinstance(ids,list) else [ids])+[tok.eos_token_id])
    n=0
    print('start',k,len(rows),max(len(x[0]) for x in works),flush=True)
    for b in batches(works,19600,96):
        if Path('tmp/r4.stop').exists():raise SystemExit(2)
        xs=prepare(tok,b,dev)
        y=model.generate(**xs,do_sample=False,max_new_tokens=192,use_cache=True,pad_token_id=tok.eos_token_id)
        for (_,i),gen in zip(b,y[:,xs['input_ids'].shape[1]:].cpu().tolist()):
            length=next((j for j,w in enumerate(gen) if w in eos),len(gen))
            rows[i].update(text=tok.decode(gen[:length],skip_special_tokens=True,clean_up_tokenization_spaces=False),
                           count=length,truncated=length==192)
        n+=len(b)
        print(k,n,round(time.time()-t,1),flush=True)
    assert n==len(rows)
    dump('gen10_'+k,rows)
if __name__=='__main__':generate(sys.argv[2])
