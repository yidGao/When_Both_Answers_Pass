"""Factorial paired worlds. Remove one activation component at the final prompt position."""
from round2 import *
from collections import Counter
import random
LAYERS=(25,50,75,875)
OPS=('truth','candidate','match','sham')
NAMES="Anna Ben Claire David Emma Fred Grace Henry Iris James Kate Leo Mia Noah Olivia Paul".split()
FAMILIES=[
    ("{a} picked the {x} card and {b} picked the {y} card.",
     "Did {a} pick the {x} card", "red blue green orange purple yellow black white"),
    ("{a} traveled to {x} while {b} traveled to {y}.",
     "Did {a} travel to {x}", "Paris Berlin London Tokyo Rome Madrid Lisbon Boston"),
    ("The {x} belongs to {a} and the {y} belongs to {b}.",
     "Does the {x} belong to {a}", "book pen bag ticket hat jacket key bike"),
    ("{a} works on {x} and {b} works on {y}.",
     "Does {a} work on {x}", "Monday Tuesday Wednesday Thursday Friday Saturday Sunday")
]
def worlds(n):
    rng=random.Random(121207)
    seen=set()
    out=[]
    for i in range(n):
        f=i%len(FAMILIES)
        desc,ask,values=FAMILIES[f]
        while True:
            a,b=rng.sample(NAMES,2)
            x,y=rng.sample(values.split(),2)
            q=ask.format(a=a,x=x)
            if q not in seen:break
        seen.add(q)
        order=(i//4)%2
        pair=[]
        for r in range(2):
            names=[a,b][::1-2*order]
            vals=[x,y][::1-2*(order^r)]
            passage=desc.format(a=names[0],b=names[1],x=vals[0],y=vals[1])
            pair.append(dict(q=q,p=passage))
        assert Counter(pair[0]['p'].replace('.','').split())==Counter(pair[1]['p'].replace('.','').split())
        out.append((i,f,pair))
    return out

def capture(net,n):
    depth=len(net.model.layers)
    signs=torch.tensor([[1,1,-1,-1],[1,-1,1,-1],[1,-1,-1,1]],device='cuda',dtype=torch.float32)
    handles=[]
    locations=[]
    for j,frac in enumerate(LAYERS):
        loc=round(depth*(frac/100 if frac<100 else frac/1000))
        locations.append(loc)
        def intervene(module,args,j=j):
            # One identical quartet per condition. Each intervention receives unaltered activations.
            x=args[0]
            lo=4+16*j
            hi=lo+16
            z=x[lo:hi,-1,:].float().reshape(4,4,-1)
            co=signs[[0,1,2,0],:,None]
            delta=(z*co).mean(1,keepdim=True)*co
            delta[3]=torch.roll(delta[3],shifts=193,dims=-1)
            x[lo:hi,-1,:]=(z-delta).reshape(16,-1).to(x.dtype)
        handles.append(net.model.layers[loc].register_forward_pre_hook(intervene))
    print('layers',depth,locations,'per quartet',n)
    return handles,locations

def yn_tokens(tok):
    # Include the direct and space-prefixed surface forms, deduplicated by token id.
    a=[]
    for w in WORDS:
        ids=set()
        for prefix in ['Verdict:', 'Verdict: ']:
            base=tok.encode('Verdict:',add_special_tokens=False)
            full=tok.encode(prefix+w,add_special_tokens=False)
            assert full[:-1]==base
            ids.add(full[-1])
        a.append(sorted(ids))
    assert not set(a[0]).intersection(a[1])
    print('tokens',a)
    return a

def decode(out,ids):
    pair=torch.stack([out[:,ix].logsumexp(1) for ix in ids],dim=1)
    lm=pair.logsumexp(1)-out.logsumexp(1)
    mx=out.argmax(1)
    hit=[torch.isin(mx,torch.tensor(ix,device='cuda')).int() for ix in ids]
    return torch.stack([pair[:,0]-pair[:,1],lm,hit[0]-hit[1]],1).cpu().numpy()

def repair(net,tok,ids):
    for task,start,n in [('b',1248,256),('n',1264,192)]:
        path=Path(f'results/space_{p.MODEL}_{task}.jsonl')
        if path.exists():continue
        p.PHASE='r2'+task
        p.START=start
        p.N=n
        rows=get_rows()
        todo=[]
        for i,row in enumerate(rows):
            row['scores']={}
            for key,text,_,suffix in cases(row):
                if not key.startswith('prefix'): continue
                todo.append((encode(tok,text,suffix),i,key))
        todo.sort(key=lambda x:len(x[0]))
        pos=0
        top=Counter()
        while pos<len(todo):
            end=pos+1
            while end<min(len(todo),pos+80) and (end+1-pos)*len(todo[end][0])<=8192:end+=1
            batch=todo[pos:end]
            out=net(**batch_tensors(tok,[x[0] for x in batch])).logits[:,0].float()
            z=decode(out,ids)
            assert np.isfinite(z).all()
            top.update(out.argmax(-1).tolist())
            for (_,i,key),(v,l,g) in zip(batch,z):
                rows[i]['scores'][key]=[float(v),round(float(l),6),int(g)]
            pos=end
        print(path,'top words',[(tok.convert_ids_to_tokens(k),v) for k,v in top.most_common(4)])
        assert all(len(x['scores'])==4 for x in rows)
        with path.with_suffix('.partial').open('x') as f:
            for r in rows: print(json.dumps({k:r[k] for k in ['id','y','scores']}),file=f)
        path.with_suffix('.partial').rename(path)

@torch.inference_mode()
def experiment():
    device()
    tok=p.AutoTokenizer.from_pretrained(p.source,local_files_only=True)
    ids=yn_tokens(tok)
    net=netload()
    tag=p.TAG
    n=p.N
    repair(net,tok,ids)
    t=time.time()
    data=worlds(n)
    outcomes=[]
    direct=[encode(tok,next(p.verification(row))[1]) for _,_,world in data for row in world]
    res=[]
    for i in range(0,len(direct),64):
        res.extend(decode(net(**batch_tensors(tok,direct[i:i+64])).logits[:,0].float(),ids).tolist())
    modes=['base']+[op+str(frac) for frac in LAYERS for op in OPS]
    hooks,locations=capture(net,len(modes)*4)
    for i,f,world in data:
        seq=[]
        for row in world:
            for key,text,_ in p.verification(row):
                if key.startswith('grade'):seq.append(encode(tok,text))
        assert len(seq)==4 and len(set(map(len,seq)))==1
        x=net(**batch_tensors(tok,seq*len(modes))).logits[:,0].float()
        z=decode(x,ids).reshape(len(modes),4,3)
        assert np.isfinite(z).all()
        outcomes.append(dict(id=i,family=f,passages=[r['p'] for r in world],question=world[0]['q'],
                             locations=locations,solve=res[2*i:2*i+2],scores=dict(zip(modes,z.tolist()))))
        if i%20==0: print('world',i,n,round(time.time()-t,2))
    for hook in hooks:hook.remove()
    assert p.TAG==tag
    save(outcomes)
    print('complete',tag,n)
if __name__=='__main__':experiment()
