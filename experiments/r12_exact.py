"""Recompute batches whose unmodified replay differed in the initial derivative pass.
Use one layer VJP at a time. Causal masking prevents earlier positions from
depending on any later token; keep only the final token's adjoint.
"""
from r8_infer import *
from r8_extend import init
from r11_patch import stimuli
PARTS=['early','attn','ff','omit_attn','omit_ff']
@torch.no_grad()
def main(key):
    t=time.time()
    pending=load('linear12_'+key)
    redo={x['batch'] for x in pending if x['readout_error'] or x['layer_error']}
    print('Repeat VJP for all affected batches',sorted(redo),flush=True)
    if not redo:
        dump('exact12_'+key,pending)
        return
    source=stimuli()
    prior=load('route11_'+key)
    assert len(prior)==len(source)==381
    tok,model,dev=init(key)
    model.requires_grad_(False)
    yn=tokids(tok)
    def score(z):
        z=z.float()
        return z[:,yn[0]].logsumexp(1)-z[:,yn[1]].logsumexp(1)
    layers=model.model.layers
    n=len(layers);left=round(n*.5);right=round(n*.75)
    rows=[];work=[]
    for i,(r,p) in enumerate(zip(source,prior)):
        assert all(p[k]==r[k] for k in ('digest','index','checksum'))
        assert left==p['layers']['mid'] and right==p['layers']['main']
        rows.append(dict(index=r['index'],digest=r['digest'],checksum=r['checksum'],batch=p['batch'],scores={},norms={}))
        seq=[enc(tok,s) for s in r['prompts']]
        work.append((max(seq,key=len),i,seq))
    print('start',key,left,right,n,len(rows),flush=True)
    count=0
    for batch,g in enumerate(batches(work,3328,12)):
        if Path('tmp/r4.stop').exists():raise SystemExit(2)
        assert all(prior[i]['batch']==batch for _,i,_ in g)
        if batch not in redo:continue
        inputs=prepare(tok,[(seq,) for _,_,seqs in g for seq in seqs],dev)
        inputs.update(position_ids=(inputs['attention_mask'].cumsum(1)-1).clamp(min=0),logits_to_keep=1,use_cache=False)
        tail={};pre={};post={};kw={};handles=[]
        def before(j):
            def hook(mod,args,kwargs):
                if j<=right:pre[j]=args[0][:,-1,:].float().clone()
                if j>=right:
                    tail[j]=args[0].detach()
                    kw[j]=(args[1:],kwargs)
            return hook
        def sub(j):
            def hook(mod,args,y):
                if key=='ol':
                    # OLMo 2 normalizes the attention branch before addition.
                    post[j]=(pre[j].to(y.dtype)+y[:,-1,:]).float()
                else:
                    post[j]=args[0][:,-1,:].float().clone()
            return hook
        for j in range(left,n):
            handles.append(layers[j].register_forward_pre_hook(before(j),with_kwargs=True))
            if j<right:handles.append(layers[j].post_attention_layernorm.register_forward_hook(sub(j)))
        def read_last(mod,args):tail[n]=args[0].detach()
        handles.append(model.model.norm.register_forward_pre_hook(read_last))
        try:
            anchor=model(**inputs).logits[:,0].detach()
            raw=score(anchor)
        finally:
            for h in handles:h.remove()
        def shape(z):return z.reshape(len(g),2,2,-1)
        def put(name,z):
            assert torch.isfinite(z).all()
            for (_,i,_),v in zip(g,z.reshape(-1,2,2).tolist()):
                rows[i]['scores'][name]=v
        def block(j,h):
            args,kwargs=kw[j]
            z=layers[j](h,*args,**kwargs)
            return z[0] if isinstance(z,tuple) else z
        def readout(h):return score(model.lm_head(model.model.norm(h)[:,-1:,:])[:,0])
        def replay(q):
            h=tail[right].clone()
            h[:,-1,:]=q.reshape(len(h),-1).to(h.dtype)
            for j in range(right,n):h=block(j,h)
            return readout(h)
        def vjp():
            # The final normalization and vocabulary projection only use this position.
            with torch.enable_grad():
                logits=anchor.detach().requires_grad_()
                # Use the exact baseline vocabulary probabilities to differentiate log odds.
                w=torch.autograd.grad(score(logits).sum(),logits)[0]
                h=tail[n].detach().requires_grad_()
                z=model.lm_head(model.model.norm(h)[:,-1:,:])[:,0]
                seed=torch.autograd.grad(z,h,w)[0][:,-1,:].detach().clone()
            dif=0.
            print('batch',batch,'head delta full shape',float((score(z.detach())-raw).abs().max()))
            del h,z,logits,w
            diffs=[]
            for j in reversed(range(right,n)):
                with torch.enable_grad():
                    h=tail[j].detach().requires_grad_()
                    z=block(j,h)[:,-1,:]
                    grad=torch.autograd.grad(z,h,seed)[0]
                diffs.append(float((z.detach()-tail[j+1][:,-1,:]).abs().max()))
                seed=grad[:,-1,:].detach().clone()
                del h,z,grad
            return shape(seed.float()),dif,max(diffs)
        put('raw',raw)
        for _,i,_ in g:assert rows[i]['scores']['raw']==prior[i]['scores']['raw'],(key,batch,i,'baseline')
        h=shape(pre[right])
        d=lambda z:shape(z).flip(1)-shape(z)
        delta=d(pre[right])
        early=d(pre[left])
        attn=d(sum((post[j]-pre[j]) for j in range(left,right)))
        ff=d(sum((pre[j+1]-post[j]) for j in range(left,right)))
        err=(early+attn+ff-delta).abs().max().item()
        assert torch.allclose(early+attn+ff,delta,atol=2e-4,rtol=1.e-5),err
        grad,herr,berr=vjp()
        assert torch.isfinite(grad).all()
        for (_,i,_) in g:
            rows[i].update(closure=err,readout_error=herr,layer_error=berr)
        def split(v):
            avg=v.mean(2,keepdim=True).expand_as(v)
            return avg,v-avg
        assert berr==0.0,berr
        def compare(name,v):
            for label,q in zip(['s','c'],split(v)):
                k=name+'_'+label
                for (_,i,_),l in zip(g,q[:,0,0].norm(dim=-1).tolist()):rows[i]['norms'][k]=l
                dot=(grad*q).sum(-1)
                put('local_'+k,raw.reshape(-1,2,2)+dot)
                if name=='native':
                    put('mean_'+label,raw.reshape(-1,2,2)+(grad.mean(2,keepdim=True)*q).sum(-1))
                    if batch==0:
                        z=replay(h+q).reshape(-1,2,2).tolist()
                        orig='main_shared' if label=='s' else 'main_contrast'
                        assert all(s==prior[i]['scores'][orig] for s,(_,i,_) in zip(z,g))
                else:
                    for _,i,_ in g:rows[i]['scores'][k]=pending[i]['scores'][k]
        compare('native',delta)
        put('local_full',raw.reshape(-1,2,2)+(grad*delta).sum(-1))
        put('mean_full',raw.reshape(-1,2,2)+(grad.mean(2,keepdim=True)*delta).sum(-1))
        for name,v in zip(PARTS,[early,attn,ff,delta-attn,delta-ff]):compare(name,v)
        count+=len(g)
        if batch%4==0 or count==len(rows):print(key,'scored',count,'max abs',err,herr,berr,round(time.time()-t,1),flush=True)
        del tail,kw
    for i,r in enumerate(rows):
        orig=pending[i]
        assert r['index']==orig['index'] and r['checksum']==orig['checksum']
        if r['batch'] not in redo:rows[i]=orig; continue
        assert orig['norms']==r['norms']
        assert all(orig['scores'][k]==v for k,v in r['scores'].items() if not k.startswith(('mean_','local_')))
    assert all(len(r['scores'])==27 and r['readout_error']==r['layer_error']==0 for r in rows)
    dump('exact12_'+key,rows)
if __name__=='__main__':main(sys.argv[2])
