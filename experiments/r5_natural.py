"""R5. A single natural-language hypothesis per input, held-out counter-answer."""
from r3_collect import (p,device,netload,yn_tokens,encode,
                       PRE,ASK,groups,save_jsonl,Path,torch,np,time)
from r5_data import triplets
import os
cpu=os.getenv('R5_CPU')=='1'
dev='cpu' if cpu else 'cuda'
def decode(out,ids):
    pair=torch.stack([out[:,ix].logsumexp(1) for ix in ids],1)
    hit=[torch.isin(out.argmax(1),torch.tensor(ix,device=dev)).int() for ix in ids]
    z=torch.stack([pair[:,0]-pair[:,1],pair.logsumexp(1)-out.logsumexp(1),hit[0]-hit[1]],1)
    return z.cpu().numpy()
def batch_input(tok,batch):
    n=max(len(t[0]) for t in batch)
    x=torch.tensor([[tok.eos_token_id]*(n-len(t[0]))+t[0] for t in batch],device=dev)
    mask=(torch.arange(n,device=dev)[None,:]>=torch.tensor([n-len(t[0]) for t in batch],device=dev)[:,None]).long()
    return dict(input_ids=x,attention_mask=mask,position_ids=(mask.cumsum(1)-1).clamp(min=0),logits_to_keep=1,use_cache=False)
def inputs(tok,data):
    arms=[[],[],[],[]]
    for i,row in enumerate(data):
        base=PRE+f"Passage: {row['p']}\nQuestion: What is a fact that must be true based on the passage?\nProposed answer:"
        sentinel=encode(tok,base+'\n')
        for arm,j in enumerate([row['observed'],1-row['observed'],2]):
            ans=row['q'][j]
            ids=encode(tok,base+' '+ans+'\n'+ASK)
            k=next(p for p,(x,y) in enumerate(zip(sentinel,ids)) if x!=y)
            assert k>2
            if arm==0:where=k
            assert where==k
            arms[arm].append((ids,i,'s'+str(j),len(ids)-k+1))
            if row['split']=='test':
                text=f"Passage: {row['p']}\nClaim: {ans}\nDoes the passage necessarily imply the claim? Reply with only Yes or No."
                arms[3].append((encode(tok,text),i,'d'+str(j),1))
    return arms
@torch.inference_mode()
def main():
    if not cpu:device()
    else:assert not torch.cuda.is_available()
    t=time.time()
    data=triplets()
    tok=p.AutoTokenizer.from_pretrained(p.source,local_files_only=True)
    ids=yn_tokens(tok)
    arms=inputs(tok,data)
    print('inputs',[(len(a),sum(len(z[0]) for z in a)) for a in arms],dev,torch.get_num_threads())
    if cpu:
        net=p.AutoModelForCausalLM.from_pretrained(p.source,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).eval()
    else:net=netload()
    loc=round(.75*len(net.model.layers))
    hh={}
    def hook(mod,args):
        hh['h']=args[0][idx,-pos,:].clone()
    def norm(mod,args):
        hh['end']=args[0][idx,-pos,:].clone()
    def final(mod,args):
        hh['verdict']=args[0][:,-1,:].clone()
    hooks=[net.model.layers[loc].register_forward_pre_hook(hook),
        net.model.norm.register_forward_pre_hook(norm),
        net.lm_head.register_forward_pre_hook(final)]
    frozen=np.load('results/r3_heads.npz')
    assert int(frozen[p.MODEL+'_n_layer'])==loc
    w=frozen[p.MODEL+'_n_w'];b=float(frozen[p.MODEL+'_n_b'])
    states=np.zeros((len(data),3,len(w)),np.float32)
    verdict=np.zeros_like(states)
    done=0
    for arm,rows in enumerate(arms):
        if arm==3:
            for handle in hooks:handle.remove()
        for batch in groups(rows,cap=2048 if cpu else 14336,max_n=24 if cpu else 100):
            if cpu and Path('tmp/hand_over_'+p.MODEL).is_file():
                print('yielding to GPU worker',flush=True)
                raise SystemExit(6)
            idx=torch.arange(len(batch),device=dev)
            pos=torch.tensor([q[3] for q in batch],device=dev)
            logits=net(**batch_input(tok,batch)).logits[:,0].float()
            z=decode(logits,ids)
            if arm<3:
                h=hh['h'].float().cpu().numpy()
                final_h=hh['verdict'].float().cpu().numpy()
                pre=net.model.norm.forward(hh['end'])
                v=torch.nn.functional.linear(pre,net.lm_head.weight[sum(ids,[])]).float()
                hint=(v[:,:len(ids[0])].logsumexp(1)-v[:,len(ids[0]):].logsumexp(1)).cpu().numpy()
            for j,(seq,i,k,_) in enumerate(batch):
                val=[float(z[j,0]),round(float(z[j,1]),6),int(z[j,2])]
                if arm<3:
                    states[i,int(k[-1])]=h[j]
                    verdict[i,int(k[-1])]=final_h[j]
                    val.extend([float(h[j]@w+b),float(hint[j])])
                assert np.isfinite(val).all()
                data[i]['scores'][k]=val
                data[i]['device']=dev
            done+=len(batch)
            if done//100!=(done-len(batch))//100 or done==len(batch) or done==2496:
                print('progress',done,2496,round(time.time()-t,1),flush=True)
    assert done==2496 and all(len(r['scores'])==(3 if r['split']=='cal' else 6) for r in data)
    assert all(np.isfinite(a).all() and (np.linalg.norm(a,axis=-1)>0).all() for a in [states,verdict])
    np.savez('results/'+p.TAG+'.npz',h=states,v=verdict,layer=loc)
    save_jsonl(Path('results',p.TAG+'.jsonl'),data)
if __name__=='__main__':main()
