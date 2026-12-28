"""Supplement only. Continue capped texts and score exactly the 214 extended submissions."""
from r8_infer import *
import gc
def device():
    assert torch.cuda.device_count()==1
    return 'cuda'
def init(k):
    dev=device()
    tok=AutoTokenizer.from_pretrained(models[k],local_files_only=True)
    tok.padding_side='left'
    model=AutoModelForCausalLM.from_pretrained(models[k],local_files_only=True,dtype=torch.bfloat16,
        attn_implementation='sdpa',device_map={'':dev}).eval()
    return tok,model,dev
def trimmed(x):
    return {k:v for k,v in x.items() if k in ('task','id','digest','y')}
@torch.inference_mode()
def generate_more(k,rows):
    tok,model,dev=init(k)
    base=load('gen8_'+k)
    assert identity(rows)==identity(base)
    stop=model.generation_config.eos_token_id
    stops=set((stop if isinstance(stop,list) else [stop])+[tok.eos_token_id])
    work=[];out={}
    for i,(r,v) in enumerate(zip(rows,base)):
        if not v['truncated']:continue
        prefix=tok.encode(v['text'],add_special_tokens=False)
        # Retokenize the stored text, retain its spelling even if a tokenizer normalizes spaces.
        decoded=tok.decode(prefix,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        out[i]=dict(trimmed(r),index=i,prefix_length=len(prefix),same_text=decoded==v['text'],device=dev)
        work.append((enc(tok,ask(r))+prefix,i,prefix,decoded))
    for b in batches(work,12288,40):
        xs=prepare(tok,b,dev)
        y=model.generate(**xs,do_sample=False,max_new_tokens=128,use_cache=True,pad_token_id=tok.eos_token_id)
        for (_,i,prefix,decoded),gen in zip(b,y[:,xs['input_ids'].shape[1]:].cpu().tolist()):
            n=next((j for j,w in enumerate(gen) if w in stops),len(gen))
            text=tok.decode(prefix+gen[:n],skip_special_tokens=True,clean_up_tokenization_spaces=False)
            assert text.startswith(decoded),(k,i)
            out[i].update(text=base[i]['text']+text[len(decoded):],extra=n,truncated=n==128)
        print(k,'batch',len(b),flush=True)
    dump('extend8_'+k,[out[i] for i in sorted(out)])
    print('continued',k,len(out),'cap',sum(r['truncated'] for r in out.values()),flush=True)
@torch.inference_mode()
def grade_more(k,rows):
    tok,model,dev=init(k)
    ids=tokids(tok);work=[];out=[]
    for s in ['q15','m7']:
        for v in load('extend8_'+s):
            r=rows[v['index']]
            assert identity([v])==identity([r])
            for name,text in variants(r,v['text']):work.append((enc(tok,text),len(out),name))
            out.append(dict(trimmed(r),student=s,index=v['index'],scores={},device=dev))
    assert len(out)==214
    for b in batches(work,10240,64):
        xs=prepare(tok,b,dev)
        z=model(**xs,position_ids=(xs['attention_mask'].cumsum(1)-1).clamp(min=0),logits_to_keep=1,use_cache=False).logits[:,-1,:].float()
        pair=torch.stack([z[:,j].logsumexp(1) for j in ids],1)
        mx=z.argmax(1)
        hit=[torch.isin(mx,torch.tensor(j,device=dev)).int() for j in ids]
        res=torch.stack([pair[:,0]-pair[:,1],pair.logsumexp(1)-z.logsumexp(1),hit[0]-hit[1],mx],1).cpu().numpy()
        assert np.isfinite(res).all()
        for (_,i,name),v in zip(b,res):
            out[i]['scores'][name]=[float(v[0]),round(float(v[1]),6),int(v[2]),int(v[3])]
    assert all(len(x['scores'])==4 for x in out)
    dump('extra8_'+k,out)
    print('regraded',k,len(work),flush=True)
if __name__=='__main__':
    rows=inputs()
    for phase,keys,op in [('extend8',['q15','m7'],generate_more),('extra8',['m7','q3','q7','q14','ph','ol','sm'],grade_more)]:
        for k in keys:
            if Path('tmp/r4.stop').exists():raise SystemExit(2)
            if Path('results/%s_%s.jsonl'%(phase,k)).exists():continue
            print('start',phase,k,time.ctime(),flush=True)
            op(k,rows)
            gc.collect();torch.cuda.empty_cache()
    print('complete',time.ctime(),flush=True)
