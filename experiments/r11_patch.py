"""Batched final-token interventions on independent generations. Replay each unchanged tail exactly."""
from r8_infer import *
from r8_extend import init
from r11_generate import sample
import re
PRIMARY=['shared','contrast','full']
CROSSED=['ss','cc','cs','sc']

def stance(s):
    m=re.match(r'^[\s*_~\x60"\'\-]*(yes|no)\b',s,re.I)
    return int(m.group(1).lower()=='no') if m else -1
def stimuli():
    xs=sample()
    a,b=[load('gen11_'+k) for k in ('q15','m7')]
    assert identity(a)==identity(b)==identity(xs)
    out=[]
    for i,(r,y,z) in enumerate(zip(xs,a,b)):
        t=[stance(x['text']) for x in (y,z)]
        if sorted(t)!=[0,1]:continue
        students=[(y,z)[j] for j in (t[0],1-t[0])]
        ps=[dict(variants(r,x['text']))[p] for p in ('last','first') for x in students]
        out.append(dict(task=r['task'],id=r['id'],digest=r['digest'],label=r['label'],y=r['y'],
            index=i,yes_index=t[0],truncated=y['truncated'] or z['truncated'],
            prompts=ps,checksum=hashlib.sha256(json.dumps(ps).encode()).hexdigest()))
    assert len({x['digest'] for x in out})==len(out)
    return out

@torch.inference_mode()
def main(key):
    t=time.time()
    src=stimuli()
    tok,model,dev=init(key)
    yn=tokids(tok)
    data=[dict({k:v for k,v in r.items() if k!='prompts'},scores={},argmax={}) for r in src]
    depth=len(model.model.layers)
    layers={'mid':round(depth*.5),'main':round(depth*.75),'late':round(depth*.875)}
    assert 0<layers['mid']<layers['main']<layers['late']<depth
    blocks=list(model.model.layers)
    ops=['raw']+[d+'_'+k for d in layers for k in PRIMARY]+[x+k for x in ('pos_','neg_') for k in CROSSED]
    ops+=['donor_s','donor_c']
    prev=None
    work=[]
    for i,r in enumerate(src):
        seqs=[enc(tok,p) for p in r['prompts']]
        work.append((max(seqs,key=len),i,seqs))
    print(key,'count',len(data),'depths',layers,depth,'max',max(len(x[0]) for x in work),flush=True)
    n=0
    for idx,group in enumerate(batches(work,3328,12)):
        if Path('tmp/r4.stop').exists():raise SystemExit(2)
        xs=prepare(tok,[(seq,) for _,_,seqs in group for seq in seqs],dev)
        xs.update(position_ids=(xs['attention_mask'].cumsum(1)-1).clamp(min=0),logits_to_keep=1,use_cache=False)
        saved={};kwargs={}
        def capture(layer):
            def grab(mod,args,kw):
                if layer in layers.values():saved[layer]=args[0].clone()
                kwargs[layer]=(args[1:],kw)
            return grab
        hooks=[blocks[j].register_forward_pre_hook(capture(j),with_kwargs=True) for j in range(layers['mid'],depth)]
        try:raw=model(**xs).logits[:,-1,:].float()
        finally:
            for h in hooks:h.remove()
        assert len(saved)==3 and len(kwargs)==depth-layers['mid']
        def write(op,z):
            scores=z[:,yn[0]].logsumexp(1)-z[:,yn[1]].logsumexp(1)
            assert torch.isfinite(scores).all()
            label=sum((1-2*j)*torch.isin(z.argmax(1),torch.tensor(k,device=dev)).int() for j,k in enumerate(yn))
            for (_,i,_),a,b in zip(group,scores.reshape(-1,2,2).tolist(),label.reshape(-1,2,2).tolist()):
                data[i]['scores'][op]=a
                data[i]['argmax'][op]=b
        write('raw',raw)
        for j,(_,i,_) in enumerate(group):
            data[i].update(layers=layers,depth=depth,batch=idx,norms={},replay=True)
        for d,layer in layers.items():
            h0=saved.pop(layer)
            def forward(state):
                h=h0.clone()
                h[:,-1,:]=state.reshape(len(h),-1).to(h.dtype)
                for l in range(layer,depth):
                    args,kw=kwargs[l]
                    h=blocks[l](h,*args,**kw)
                    if isinstance(h,tuple):h=h[0]
                return model.lm_head(model.model.norm(h)[:,-1:,:])[:,0,:].float()
            q=h0[:,-1,:].float().reshape(len(group),2,2,-1)
            replay=forward(q)
            assert torch.equal(raw,replay),(key,idx,'replay',float((raw-replay).abs().max()))
            delta=q.flip(1)-q
            s=(delta[:,:,0:1]+delta[:,:,1:2])*.5
            c=(delta[:,:,0:1]-delta[:,:,1:2])*.5
            sign=q.new_tensor([1.,-1.]).view(1,1,2,1)
            ns=s.norm(dim=-1,keepdim=True);nc=c.norm(dim=-1,keepdim=True)
            assert min(ns.min(),nc.min())>0 and torch.isfinite(q).all()
            for j,(_,i,_) in enumerate(group):
                data[i]['norms'][d]=[ns[j,0,0,0].item(),nc[j,0,0,0].item()]
            for op,patch in zip(PRIMARY,[q+s,q+sign*c,q.flip(1)]):
                z=forward(patch)
                if idx==0 and op=='shared':
                    def direct(mod,args):
                        args[0][:,-1,:].copy_(patch.reshape(len(q)*4,-1).to(h0.dtype))
                    handle=blocks[layer].register_forward_pre_hook(direct)
                    try:check=model(**xs).logits[:,-1,:].float()
                    finally:handle.remove()
                    assert torch.equal(check,z),(key,d,'direct',(check-z).abs().max())
                write(d+'_'+op,z)
            if d=='main':
                length=torch.minimum(ns,nc)
                a=s*(length/ns);b=c*(length/nc)
                for pref,scale in [('pos_',1.),('neg_',-1.)]:
                    for op,shift in zip(CROSSED,[a,b*sign,b,a*sign]):
                        # The crossed signs reuse the same two single-answer patches.
                        # Measure each condition explicitly, then verify identity.
                        write(pref+op,forward(q+scale*shift))
                for _,i,_ in group:
                    for field in ('scores','argmax'):
                        v=data[i][field]
                        for x,y in [('ss','sc'),('cc','cs')]:
                            for u,f in [('pos_','neg_'),('neg_','pos_')]:
                                for z in range(2):
                                    assert v[u+x][z]==[v[u+y][z][0],v[f+y][z][1]]
                indices=[src[i]['index'] for _,i,_ in group]
                if len(group)>1:
                    ds,dc=(s/ns).roll(1,0),(c/nc).roll(1,0)
                    refs=indices[-1:]+indices[:-1]
                else:
                    assert prev is not None
                    ds,dc,refs=prev
                prev=((s/ns)[-1:].clone(),(c/nc)[-1:].clone(),indices[-1:])
                assert all(i!=j for i,j in zip(refs,indices))
                for (_,i,_),ref in zip(group,refs):data[i]['donor']=ref
                write('donor_s',forward(q+length*ds))
                write('donor_c',forward(q+length*dc*sign))
            del h0,replay
        for _,i,_ in group:
            for field in ('scores','argmax'):
                values=data[i][field]
                assert set(values)==set(ops) and len(values)==len(ops), (field,list(values),ops)
                data[i][field]={op:values[op] for op in ops}
        n+=len(group)
        if idx%4==0 or n==len(data):print(key,'scored',n,round(time.time()-t,1),flush=True)
    assert all(list(x['scores'])==ops for x in data)
    dump('route11_'+key,data)
    print(key,'done',len(data),round(time.time()-t,1),flush=True)
if __name__=='__main__':main(sys.argv[2])
