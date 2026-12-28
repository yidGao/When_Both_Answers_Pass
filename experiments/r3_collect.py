"""Collect candidate-blind and decision-position states without using labels."""
import numpy as np, time, json, sys
from pathlib import Path
import torch
from patch_states import p,device,netload,yn_tokens,decode,encode,batch_tensors,get_rows,stem,PRE,ASK

def blocks():
    # Prior round items used for calibration. No new evaluation query was seen in R1/R2.
    return [('b',1248,192,'cal'),('n',1264,192,'cal'),
            ('b',1760,320,'eval'),('n',1648,320,'eval')]

def load_rows():
    rows=[]
    for task,offset,n,split in blocks():
        p.PHASE='r2'+task
        p.START,p.N=offset,n
        for row in get_rows():
            row.update(split=split,task=task,scores={})
            rows.append(row)
    return rows

def prompts(tok,row,only_grade=False):
    out={}
    for name,text,_ in p.verification(row):
        if name.startswith('grade') or (not only_grade and (name.startswith('quote') or name=='solve')):
            out[name]=encode(tok,text)
    if not only_grade and row['split']=='eval':
        for k,w in enumerate(('affirmative','negative')):
            out['word'+str(k)]=encode(tok,PRE+stem(row)+f"Proposed answer: My answer is {w}.\n"+ASK)
    for name,ids in out.items():
        if name=='solve':
            yield name,ids,1
            continue
        comp=out[name[:-1]+str(1-int(name[-1]))]
        first=next(i for i,(a,b) in enumerate(zip(ids,comp)) if a!=b)
        assert first>1 and ids[:first]==comp[:first]
        yield name,ids,len(ids)-first+1

def groups(todo,cap=8192,max_n=80):
    todo.sort(key=lambda r:len(r[0]))
    i=0
    while i<len(todo):
        j=i+1
        while j<min(len(todo),i+max_n) and len(todo[j][0])*(j-i+1)<=cap:j+=1
        yield todo[i:j]
        i=j

def save_jsonl(path,rows):
    part=path.with_suffix('.part')
    assert not path.exists()
    with part.open('x') as f:
        for row in rows:
            out={k:v for k,v in row.items() if k not in ('p','q','perm')}
            print(json.dumps(out,separators=(',',':')),file=f)
    part.rename(path)

@torch.inference_mode()
def main():
    t0=time.time()
    device()
    tok=p.AutoTokenizer.from_pretrained(p.source,local_files_only=True)
    ids=yn_tokens(tok)
    data=load_rows()
    todo=[(seq,i,key,at) for i,row in enumerate(data) for key,seq,at in prompts(tok,row)]
    print('queries',len(todo),'tokens',sum(len(t[0]) for t in todo))
    net=netload()
    loc=round(.75*len(net.model.layers))
    feats={}
    def shot(module,args):
        x=args[0]
        feats['prefix']=x[idx,-at].clone()
        feats['decision']=x[:,-1].clone()
    net.model.layers[loc].register_forward_pre_hook(shot)
    def last(module,args):
        x=args[0]
        feats['prefix_norm']=x[idx,-at].clone()
    net.model.norm.register_forward_pre_hook(last)
    net.lm_head.register_forward_pre_hook(lambda mod,args: feats.update(final=args[0][:,-1].clone()))
    h={}
    pos=0
    for batch in groups(todo):
        idx=torch.arange(len(batch),device='cuda')
        at=torch.tensor([r[3] for r in batch],device='cuda')
        res=net(**batch_tensors(tok,[t[0] for t in batch])).logits[:,0].float()
        z=decode(res,ids)
        # Post-process the two-dimensional snapshot without invoking the capture hook again.
        pre=net.model.norm.forward(feats.pop('prefix_norm'))
        feats['pre_final']=pre
        prelog=torch.nn.functional.linear(pre,net.lm_head.weight[sum(ids,[])]).float()
        pred=(prelog[:,:len(ids[0])].logsumexp(1)-prelog[:,len(ids[0]):].logsumexp(1)).cpu().numpy()
        hs={k:v.float().cpu().numpy() for k,v in feats.items()}
        assert np.isfinite(z).all() and all(np.isfinite(x).all() for x in hs.values())
        for j,(_,i,key,back) in enumerate(batch):
            data[i]['scores'][key]=[float(z[j,0]),round(float(z[j,1]),5),int(z[j,2]),float(pred[j])]
            if key=='solve':continue
            for label,x in hs.items():
                if label in ['prefix','pre_final'] and key.endswith('1'):continue
                target=key[:-1] if label in ['prefix','pre_final'] else key
                slot=target+'_'+label
                if slot not in h:h[slot]=np.zeros((len(data),x.shape[1]),dtype=np.float32)
                h[slot][i]=x[j]
        pos+=len(batch)
        if pos//500!=(pos-len(batch))//500 or pos==len(todo):print('progress',pos,len(todo),round(time.time()-t0,1))
    assert all(len(x['scores'])==(5 if x['split']=='cal' else 7) for x in data)
    for key,x in h.items():
        active=x[384:] if key.startswith('word') else x
        assert np.isfinite(active).all() and np.all(np.linalg.norm(active,axis=1)>0)
    np.savez('results/'+p.TAG+'.npz',layer=loc,**h)
    save_jsonl(Path('results',p.TAG+'.jsonl'),data)
if __name__=='__main__':main()
