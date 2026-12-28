"""Per-judgment transfer with a task-specific fixed direction. No test pairing at the hook."""
from r6_render import (p,device,netload,yn_tokens,decode,encode,batch_tensors,groups,save_jsonl,
                       Path,torch,np,time,questions,render,judge)
KINDS=['raw','project','shift','roll','exchange','cross']
def make(tok,rows,switch=False):
    seqs=[]
    for i,r in enumerate(rows):
        t=int(r['task']=='b')
        style=['full','short'][t^int(switch)]
        for pos in ('end','front'):
            for j in (0,1):
                txt=judge(r,render(r,j,style,'prose',pos))
                seqs.append((encode(tok,txt),i,pos,j,t))
    return seqs
@torch.inference_mode()
def run():
    device()
    t0=time.time()
    tok=p.AutoTokenizer.from_pretrained(p.source,local_files_only=True)
    pairs=yn_tokens(tok)
    old=questions(True)
    test=questions(False)
    assert not {r['digest'] for r in old}&{r['digest'] for r in test}
    net=netload()
    loc=round(.75*len(net.model.layers))
    cache={}
    def collect(module,args):cache['h']=args[0][:,-1,:].clone().float()
    handle=net.model.layers[loc].register_forward_pre_hook(collect)
    X=np.empty((256,2,2,net.config.hidden_size),np.float32)
    Y=np.full((256,2,2),np.nan)
    for batch in groups(make(tok,old),cap=13312):
        logits=net(**batch_tensors(tok,[b[0] for b in batch])).logits[:,0].float()
        a=decode(logits,pairs)
        h=cache['h'].cpu().numpy()
        for idx,(_,i,pos,j,t) in enumerate(batch):
            assert i//128==t
            X[i,int(pos=='front'),j]=h[idx]
            Y[i,int(pos=='front'),j]=a[idx,0]
    handle.remove()
    assert np.isfinite(X).all() and np.isfinite(Y).all()
    mu=X.reshape(2,128,2,2,-1).mean((1,3),dtype=np.float64)
    delta=mu[:,1]-mu[:,0]
    norm=np.linalg.norm(delta,axis=1,keepdims=True)
    unit=delta/norm
    assert (norm>0).all()
    center=mu.mean(1)
    np.savez('results/'+p.TAG+'.npz',unit=unit,delta=delta,center=center,layer=loc,train=Y)
    w,d,c=[torch.tensor(a,device='cuda',dtype=torch.float32) for a in (unit,delta,center)]
    print('calibration',len(X),loc,norm.ravel(),float(w[0]@w[1]),round(time.time()-t0,1))
    def intervene(mod,args):
        x=args[0]
        base=x[:,-1,:].float()
        # Each row is modified independently. arm identifies a fixed test-time method.
        v=w[task]
        disp=((base-c[task])*v).sum(-1,keepdim=True)
        step=v*disp
        wrong=w[1-task]
        other=wrong*((base-c[1-task])*wrong).sum(-1,keepdim=True)
        next_h=base.clone()
        for k,off in enumerate((step,d[task]*direction*.5,step.roll(193,dims=1),d[task]*direction,other),1):
            mask=arm==k
            next_h[mask]-=off[mask]
        cache['coord']=disp[:,0]
        x[:,-1,:]=next_h.to(x.dtype)
    handle=net.model.layers[loc].register_forward_pre_hook(intervene)
    n=0
    for alt in (False,True):
        todo=make(tok,test,alt)
        tag='shifted' if alt else 'matched'
        for j0 in [0,1]:
            for batch in groups([x for x in todo if x[3]==j0],cap=13312//len(KINDS),max_n=16):
                m=len(KINDS)
                arm=torch.arange(m,device='cuda').repeat(len(batch))
                task=torch.tensor([b[4] for b in batch],device='cuda').repeat_interleave(m)
                direction=torch.tensor([1 if b[2]=='front' else -1 for b in batch],device='cuda').float().repeat_interleave(m).unsqueeze(-1)
                logits=net(**batch_tensors(tok,[b[0] for b in batch for _ in KINDS])).logits[:,0].float()
                out=decode(logits,pairs).reshape(len(batch),m,3)
                coord=cache['coord'].reshape(len(batch),m).cpu().numpy()
                assert np.isfinite(out).all()
                for idx,(_,i,pos,j,task_id) in enumerate(batch):
                    for k,kind in enumerate(KINDS):
                        z=out[idx,k]
                        test[i]['scores'][f'{tag}_{kind}_{pos}{j}']=[float(z[0]),round(float(z[1]),6),int(z[2]),float(coord[idx,k])]
                n+=len(batch)*m
                if n//750>(n-len(batch)*m)//750 or n==7680:print(n,7680,round(time.time()-t0,1),flush=True)
    handle.remove()
    assert all(len(r['scores'])==48 for r in test)
    save_jsonl(Path('results',p.TAG+'.jsonl'),test)
if __name__=='__main__':run()
