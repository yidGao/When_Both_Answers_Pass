"""Within-item, bidirectional activation swaps at the last prompt token.
Axes: item, intervention, rendering (end/front), student stance (yes/no), channel.
No patch reads a modified donor; untouched copies for all downstream comparisons.
"""
from r6_render import (p,device,netload,yn_tokens,decode,encode,batch_tensors,groups,save_jsonl,
                       Path,torch,np,time,questions,render,judge)
import json
from r7_data import panels
from r7_collect import natural
from r7_data import claims
OPS=['shared','contrast','full','sham','equal_shared','equal_contrast']
DEPTHS=[75]
def stimuli(r):
    style='full' if r['task']=='n' else 'short'
    return [judge(r,render(r,j,style,'prose',pos)) for pos in ('end','front') for j in (0,1)]
def attach(model,batches):
    handles=[]
    for level,ops in batches.items():
        loc=round(len(model.model.layers)*level/100)
        def patch(mod,args,ops=ops):
            x=args[0]
            a=x[:,-1,:].float().reshape(-1,num,2,2,x.shape[-1])
            src=a[:,0].clone()
            dest=src.flip(1)
            mean=src.mean(2,keepdim=True)
            common=mean.flip(1)-mean
            contrast=(dest-mean.flip(1))-(src-mean)
            ns=common.norm(dim=-1,keepdim=True)
            nc=contrast.norm(dim=-1,keepdim=True)
            scale=torch.minimum(ns,nc)
            es=common*(scale/ns.clamp_min(1e-12))
            ec=contrast*(scale/nc.clamp_min(1e-12))
            assert torch.allclose(es.norm(dim=-1),ec.norm(dim=-1),rtol=2e-5,atol=1e-5)
            for index,kind in ops:
                if kind=='shared':a[:,index]=src+common
                elif kind=='contrast':a[:,index]=src+contrast
                elif kind=='equal_shared':a[:,index]=src+es
                elif kind=='equal_contrast':a[:,index]=src+ec
                elif kind=='full':a[:,index]=dest
                elif kind=='sham':a[:,index]=src+common.roll(193,dims=-1)
            x[:,-1,:]=a.reshape(len(x),-1).to(x.dtype)
        handles.append(model.model.layers[loc].register_forward_pre_hook(patch))
    num=1+sum(len(o) for o in batches.values())
    return handles
@torch.inference_mode()
def run():
    device()
    t=time.time()
    tok=p.AutoTokenizer.from_pretrained(p.source,local_files_only=True)
    yn=yn_tokens(tok)
    data=panels()[:320]
    check=[json.loads(s) for s in Path(f'results/panel7_{p.MODEL}_0_448.jsonl').read_text().splitlines()]
    assert [(r['id'],r['digest'],r['y']) for r in data]==[(r['id'],r['digest'],r['y']) for r in check[:320]]
    items=[]
    for i,r in enumerate(data):
        seqs=[encode(tok,text) for text in stimuli(r)]
        items.append((max(seqs,key=len),i,seqs))
    print('maximum length',max(len(a[0]) for a in items),flush=True)
    model=netload()
    print('layers',[round(len(model.model.layers)*level/100) for level in DEPTHS])
    def forward(batch,arms):
        names=['raw']+[str(l)+'_'+kind for l,kind in arms]
        jobs={}
        for k,(level,op) in enumerate(arms,1):jobs.setdefault(level,[]).append((k,op))
        handles=attach(model,jobs)
        try:
            seqs=[s for _,_,quad in batch for _ in names for s in quad]
            z=decode(model(**batch_tensors(tok,seqs)).logits[:,0].float(),yn)
            z=z.reshape(len(batch),len(names),2,2,3)
            assert np.isfinite(z).all()
            for row,(_,idx,_) in zip(z,batch):
                record=data[idx]['scores']
                for name,block in zip(names,row):
                    for pos,duo in zip(('end','front'),block):
                        for j,res in enumerate(duo):
                            key=name+'_'+pos+str(j)
                            if key not in record:record[key]=[float(res[0]),round(float(res[1]),6),int(res[2])]
        finally:
            for h in handles:h.remove()
    arms=[(l,op) for l in DEPTHS for op in OPS]
    n=0
    for batch in groups(items,cap=10240//28,max_n=4):
        total=len(batch)*max(len(i[0]) for i in batch)
        if total*28<=11264:forward(batch,arms)
        else:
            forward(batch,arms[:3]);forward(batch,arms[3:])
        n+=len(batch)
        if n//24>(n-len(batch))//24 or n==320:print(n,320,round(time.time()-t,1),flush=True)
    assert len(data)==320 and all(len(r['scores'])==28 for r in data)
    if p.MODEL!='q14':
        # Independent GPU replay of the three CPU natural panels at matched batch sizes.
        replay=claims()
        for row in replay:row['device']='cuda'
        for side in [0,1]:
            todo=[(encode(tok,text),i,k) for i,r in enumerate(replay)
                  for k,text,j in natural(r) if side==j]
            for batch in groups(todo,cap=6144,max_n=48):
                zz=decode(model(**batch_tensors(tok,[a[0] for a in batch])).logits[:,0].float(),yn)
                assert np.isfinite(zz).all()
                for (_,i,k),v in zip(batch,zz):
                    replay[i]['scores'][k]=[float(v[0]),round(float(v[1]),6),int(v[2])]
        assert all(len(r['scores'])==8 for r in replay)
        replica=Path('results',f'replica7_{p.MODEL}_0_160.jsonl')
        if not replica.exists():save_jsonl(replica,replay)
        print('GPU replay complete',flush=True)
    save_jsonl(Path('results',p.TAG+'.jsonl'),data)
if __name__=='__main__':run()
