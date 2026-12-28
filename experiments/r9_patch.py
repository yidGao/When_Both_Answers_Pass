"""Interchange on naturally opposed generated answers in two field orders."""
import gc,re
from r8_infer import *
SEEDS=list(range(121390,121398))
OPS=['raw','full','shared','contrast','sham','equal_shared','equal_contrast']+['donor%d'%i for i in range(8)]
def sign(text):
    return int(re.match(r'^[\s*_~\x60"\'\-]*(yes|no)\b',text,re.I).group(1).lower()=='no')
def stimuli():
    rows=inputs()
    full=[load('gen8_'+k) for k in ('q15','m7')]
    for s,g in zip(('q15','m7'),full):
        assert identity(rows)==identity(g)
        for a in load('extend8_'+s):
            v=g[a['index']]
            assert v['truncated'] and not a['truncated'] and a['text'].startswith(v['text'])
            assert a['digest']==v['digest'] and a['id']==v['id']
            v.update(text=a['text'],truncated=False)
    out=[]
    for j,r in enumerate(rows[:256]):
        s=[g[j] for g in full]
        if sign(s[0]['text'])==sign(s[1]['text']):continue
        yes=sign(s[0]['text'])
        assert all(not x['truncated'] for x in s)
        order=[s[yes],s[1-yes]]
        strings=[dict(variants(r,x['text']))[name] for name in ('last','first') for x in order]
        out.append(dict(task=r['task'],digest=r['digest'],id=r['id'],y=r['y'],index=j,yes_index=yes,
          prompts=strings,checksum=hashlib.sha256(json.dumps(strings).encode()).hexdigest(),donors=[]))
    assert len(out)==43 and sum(r['task']=='n' for r in out)==15
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        for task in ('n','b'):
            i=[k for k,r in enumerate(out) if r['task']==task]
            for _ in range(10000):
                p=rng.permutation(i)
                if all(out[a]['digest']!=out[b]['digest'] for a,b in zip(i,p)):break
            else:raise RuntimeError('no assignment')
            for a,b in zip(i,p):out[a]['donors'].append(int(b))
    return out

@torch.inference_mode()
def run9(key,src):
    dev='cuda'
    assert torch.cuda.device_count()==1
    t=time.time()
    tok=AutoTokenizer.from_pretrained(models[key],local_files_only=True)
    yn=tokids(tok)
    data=[dict({k:v for k,v in r.items() if k!='prompts'},scores={}) for r in src]
    model=AutoModelForCausalLM.from_pretrained(models[key],local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':dev}).eval()
    layer=round(len(model.model.layers)*.75)
    block=model.model.layers[layer]
    for r in data:r.update(layer=layer,depth=len(model.model.layers))
    work=[(enc(tok,p),i,j) for i,r in enumerate(src) for j,p in enumerate(r['prompts'])]
    print('model',key,'layer',layer,'n',len(work),'max',max(len(x[0]) for x in work),flush=True)
    it=[]
    for b in batches(work,11000,64):
        xs=prepare(tok,b,dev)
        xs.update(position_ids=(xs['attention_mask'].cumsum(1)-1).clamp(min=0),logits_to_keep=1,use_cache=False)
        it.append((xs,[4*i+j for _,i,j in b]))
    H=torch.empty(len(work),model.config.hidden_size,device=dev,dtype=torch.float32)
    def score(kind,replace=None):
        y=torch.empty(len(work),device=dev)
        for xs,idx in it:
            visits=[]
            def hook(mod,args):
                v=args[0][:,-1,:]
                if replace is None:H[idx]=v.float()
                else:v.copy_(replace[idx].to(v.dtype))
                visits.append(1)
            handle=block.register_forward_pre_hook(hook)
            try:z=model(**xs).logits[:,-1].float()
            finally:handle.remove()
            assert len(visits)==1
            y[idx]=z[:,yn[0]].logsumexp(1)-z[:,yn[1]].logsumexp(1)
        assert torch.isfinite(y).all()
        for r,values in zip(data,y.view(-1,2,2).cpu().tolist()):r['scores'][kind]=values
        print(key,kind,round(time.time()-t,1),flush=True)
    score('raw')
    q=H.view(len(data),2,2,-1)
    delta=q.flip(1)-q
    share=delta.mean(2,keepdim=True)
    diff=delta-share
    def length(z):return z.norm(dim=-1,keepdim=True)
    ns=length(share);nd=length(diff)
    assert torch.isfinite(q).all() and ns.min()>0 and nd.min()>0
    eq=torch.minimum(ns,nd)
    for r,s,d in zip(data,ns[:,0,0,0].tolist(),nd[:,0,0,0].tolist()):r.update(ns=s,nd=d)
    for op in OPS[1:]:
        if op=='full':target=q.flip(1)
        else:
            if op=='shared':move=share
            elif op=='contrast':move=diff
            elif op=='equal_shared':move=share*(eq/ns)
            elif op=='equal_contrast':move=diff*(eq/nd)
            elif op=='sham':move=share.roll(193,dims=-1)
            else:
                donor=share[[r['donors'][int(op[-1])] for r in data]]
                move=donor*(ns/length(donor))
            if op.startswith('donor'):assert torch.allclose(length(move),ns,rtol=3e-5,atol=1e-5)
            if op.startswith('equal'):assert torch.allclose(length(move),eq,rtol=3e-5,atol=1e-5)
            target=q+move
        score(op,target.reshape_as(H))
    dump('patch9_'+key,data)
    print('done',key,round(time.time()-t,1),flush=True)
if __name__=='__main__':
    src=stimuli()
    for key in ['ph','m7','q3','ol','sm','q7','q14']:
        if Path('tmp/r4.stop').exists():raise SystemExit(2)
        if Path('results/patch9_'+key+'.jsonl').exists():continue
        run9(key,src)
        gc.collect();torch.cuda.empty_cache()
    print('complete',time.ctime())
