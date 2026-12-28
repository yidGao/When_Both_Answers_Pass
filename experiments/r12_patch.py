"""Whole-solution intervention test under the frozen rule."""
from r8_infer import *
from r8_extend import init
from r12_data import stimuli
OPS=['raw','shared','contrast','full','equal_shared','equal_contrast']
@torch.inference_mode()
def main(key):
    t=time.time()
    src=stimuli()
    tok,model,dev=init(key)
    yn=tokids(tok)
    data=[dict({k:v for k,v in r.items() if k!='prompts'},scores={},argmax={}) for r in src]
    depth=len(model.model.layers);layer=round(depth*.75)
    blocks=list(model.model.layers)[layer:]
    work=[]
    for i,r in enumerate(src):
        seqs=[enc(tok,p) for p in r['prompts']]
        work.append((max(seqs,key=len),i,seqs))
    print(key,'count',len(data),'layer',layer,depth,'max',max(len(x[0]) for x in work),flush=True)
    n=0
    for idx,group in enumerate(batches(work,3072,10)):
        if Path('tmp/r4.stop').exists():raise SystemExit(2)
        xs=prepare(tok,[(seq,) for _,_,seqs in group for seq in seqs],dev)
        xs.update(position_ids=(xs['attention_mask'].cumsum(1)-1).clamp(min=0),logits_to_keep=1,use_cache=False)
        saved=[];kwargs=[]
        def grab(mod,args,kw):
            if not saved:saved.append(args[0].clone())
            kwargs.append((args[1:],kw))
        hooks=[b.register_forward_pre_hook(grab,with_kwargs=True) for b in blocks]
        try:raw=model(**xs).logits[:,-1,:].float()
        finally:
            for h in hooks:h.remove()
        assert len(saved)==1 and len(kwargs)==len(blocks)
        h0=saved[0]
        def forward(state):
            h=h0.clone()
            h[:,-1,:]=state.reshape(len(h),-1).to(h.dtype)
            for b,(args,kw) in zip(blocks,kwargs):
                h=b(h,*args,**kw)
                if isinstance(h,tuple):h=h[0]
            return model.lm_head(model.model.norm(h)[:,-1:,:])[:,0,:].float()
        q=h0[:,-1,:].float().reshape(len(group),2,2,-1)
        replay=forward(q)
        assert torch.equal(raw,replay),(key,idx,'replay',float((raw-replay).abs().max()))
        delta=q.flip(1)-q
        s=delta.mean(2,keepdim=True);c=delta-s
        def norm(a):return a.norm(dim=-1,keepdim=True)
        ns,nc=norm(s),norm(c)
        assert min(ns.min(),nc.min())>0 and torch.isfinite(q).all()
        eq=torch.minimum(ns,nc)
        rms=(ns**2+nc**2).sqrt()
        assert torch.allclose(norm(delta).square().mean(2,keepdim=True).sqrt(),rms[:,:,:1],rtol=2e-5,atol=1e-5)
        for j,(_,i,_) in enumerate(group):
            data[i].update(layer=layer,depth=depth,batch=idx,ns=ns[j,0,0,0].item(),nd=nc[j,0,0,0].item(),replay=True)
        shifts={'raw':None,'shared':s,'contrast':c,'full':delta,'equal_shared':s*(eq/ns),'equal_contrast':c*(eq/nc)}
        assert list(shifts)==OPS
        for op,shift in shifts.items():
            if op=='raw':z=raw
            else:
                patch=q.flip(1) if op=='full' else q+shift
                z=forward(patch)
                if idx==0 and op=='shared':
                    def direct(mod,args):
                        args[0][:,-1,:].copy_(patch.reshape(len(q)*4,-1).to(h0.dtype))
                    handle=blocks[0].register_forward_pre_hook(direct)
                    try:check=model(**xs).logits[:,-1,:].float()
                    finally:handle.remove()
                    assert torch.equal(check,z),(key,'validation',(check-z).abs().max())
            scores=z[:,yn[0]].logsumexp(1)-z[:,yn[1]].logsumexp(1)
            assert torch.isfinite(scores).all()
            label=sum((1-2*j)*torch.isin(z.argmax(1),torch.tensor(k,device=dev)).int() for j,k in enumerate(yn))
            for (_,i,_),a,b in zip(group,scores.reshape(-1,2,2).tolist(),label.reshape(-1,2,2).tolist()):
                data[i]['scores'][op]=a
                data[i]['argmax'][op]=b
        assert all(list(data[i]['scores'])==OPS for _,i,_ in group)
        n+=len(group)
        if idx%4==0 or n==len(data):print(key,'scored',n,round(time.time()-t,1),flush=True)
    assert all(list(x['scores'])==OPS for x in data)
    dump('math12_'+key,data)
    print(key,'done',len(data),round(time.time()-t,1),flush=True)
if __name__=='__main__':main(sys.argv[2])
