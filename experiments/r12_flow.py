"""Rerun the middle layers with either input held fixed and a length control."""
from r8_infer import *
from r8_extend import init
from r11_patch import stimuli
PARTS=['early','attn','ff','omit_attn','omit_ff']
@torch.no_grad()
def main(key):
    t=time.time()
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
        inputs=prepare(tok,[(seq,) for _,_,seqs in g for seq in seqs],dev)
        inputs.update(position_ids=(inputs['attention_mask'].cumsum(1)-1).clamp(min=0),logits_to_keep=1,use_cache=False)
        attention={};tail={};pre={};post={};kw={};handles=[]
        def before(j):
            def hook(mod,args,kwargs):
                if j<=right:pre[j]=args[0][:,-1,:].float().clone()
                if j>=left:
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
        def capture(j):
            def hook(mod,args,y):
                z=y[0] if isinstance(y,tuple) else y
                attention[j]=z[:,-1,:].clone()
            return hook
        for j in range(left,n):
            if j<right:handles.append(layers[j].self_attn.register_forward_hook(capture(j)))
            handles.append(layers[j].register_forward_pre_hook(before(j),with_kwargs=True))
            if j<right:handles.append(layers[j].post_attention_layernorm.register_forward_hook(sub(j)))
        def read_last(mod,args):tail[n]=args[0].detach()
        handles.append(model.model.norm.register_forward_pre_hook(read_last))
        try:raw=score(model(**inputs).logits[:,0])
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
        def bridge(take_state,take_attn):
            state=tail[left].clone()
            if take_state:state[:,-1,:]=shape(tail[left][:,-1,:]).flip(1).flatten(0,2)
            for j in range(left,right):
                def swap(mod,args,y):
                    z=y[0] if isinstance(y,tuple) else y
                    val=attention[j]
                    if take_attn:val=shape(val).flip(1).flatten(0,2)
                    z=z.clone()
                    z[:,-1,:]=val
                    return (z,)+y[1:] if isinstance(y,tuple) else z
                handle=layers[j].self_attn.register_forward_hook(swap)
                try:state=block(j,state)
                finally:handle.remove()
            return shape(state[:,-1,:].float())-h
        check=bridge(True,True)
        assert torch.equal(check,delta),float((check-delta).abs().max())
        via_a=bridge(False,True)
        via_e=bridge(True,False)
        def patch(k,v):
            put(k,replay(h+v))
            for (_,i,_),l in zip(g,v[:,:,0].norm(dim=-1).tolist()):rows[i]['norms'][k]=l
        def split(v):
            a=v.mean(2,keepdim=True).expand_as(v)
            return a,v-a
        for l,a,f,x,y in zip(('s','c'),split(attn),split(ff),split(via_a),split(via_e)):
            na=a.norm(dim=-1,keepdim=True)
            nf=f.norm(dim=-1,keepdim=True)
            common=torch.minimum(na,nf)
            assert float(common.min())>0
            patch('equal_a_'+l,a*(common/na))
            patch('equal_f_'+l,f*(common/nf))
            patch('via_a_'+l,x)
            patch('via_e_'+l,y)
        for _,i,_ in g:rows[i]['matched']=True
        count+=len(g)
        if batch%4==0 or count==len(rows):print(key,'scored',count,round(time.time()-t,1),flush=True)
        del tail,kw
    assert all(len(r['scores'])==9 for r in rows)
    dump('flow12_'+key,rows)
if __name__=='__main__':main(sys.argv[2])
