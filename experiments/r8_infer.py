"""Greedy student completions and independent grade queries. Offline transformers only."""
import os,json,sys,time,hashlib
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from r8_data import inputs,ask,variants,identity
models={'ol':'models/OLMo-2-0425-1B-Instruct','sm':'models/SmolLM2-1.7B-Instruct','ph':'models/Phi-3.5-mini-instruct','q15':'models/Qwen2.5-1.5B-Instruct',
        'm7':'models/Mistral-7B-Instruct-v0.3','q3':'models/Qwen3-8B',
        'q7':'models/Qwen2.5-7B-Instruct','q14':'models/Qwen2.5-14B-Instruct'}
def batches(items,cap,num):
    a=sorted(items,key=lambda x:len(x[0]))
    i=0
    while i<len(a):
        j=i+1
        while j<min(i+num,len(a)) and (j+1-i)*len(a[j][0])<=cap:j+=1
        yield a[i:j]
        i=j
def dump(f,rows):
    p=Path('results/'+f+'.jsonl')
    assert not p.exists()
    tmp=p.with_suffix('.tmp')
    with tmp.open('w',encoding='utf8') as w:
        for r in rows:
            record={k:v for k,v in r.items() if k not in ['p','q']}
            w.write(json.dumps(record,separators=(',',':'))+'\n')
    tmp.rename(p)
def load(f):
    return list(map(json.loads,Path('results/'+f+'.jsonl').read_bytes().splitlines()))
def tokids(tok):
    choices=[]
    for w in ['Yes','No']:
        ids=set()
        for pref in ('',' '):
            seq=tok.encode(pref+w,add_special_tokens=False)
            if len(seq)==1 and tok.decode(seq).strip()==w:ids.add(seq[0])
        assert ids
        choices.append(sorted(ids))
    assert not set(choices[0])&set(choices[1])
    return choices
def enc(tok,text):
    ids=tok.apply_chat_template([{'role':'user','content':text}],add_generation_prompt=True,tokenize=True,enable_thinking=False)
    assert 5<len(ids)<4096
    return ids
def prepare(tok,b,dev):
    seqs=[x[0] for x in b];n=max(map(len,seqs))
    ids=torch.tensor([[tok.eos_token_id]*(n-len(s))+s for s in seqs],device=dev)
    mask=(torch.arange(n,device=dev)[None,:]>=torch.tensor([n-len(s) for s in seqs],device=dev)[:,None]).long()
    return dict(input_ids=ids,attention_mask=mask)
@torch.inference_mode()
def run():
    phase,key=sys.argv[1:3]
    dev='cpu' if os.environ.get('R8_CPU')=='1' else 'cuda'
    if dev=='cpu':assert not torch.cuda.is_available()
    else:
        assert torch.cuda.device_count()==1
    t=time.time()
    tok=AutoTokenizer.from_pretrained(models[key],local_files_only=True)
    tok.padding_side='left'
    rows=inputs()
    if phase=='gen8':work=[(enc(tok,ask(r)),i) for i,r in enumerate(rows)]
    else:
        ids=tokids(tok)
        print('tokens',ids)
        work=[]
        for r in rows:r['scores']={}
        for student in ('q15','m7'):
            a=load('gen8_'+student)
            assert identity(a)==identity(rows)
            for i,(r,x) in enumerate(zip(rows,a)):
                for k,text in variants(r,x['text']):
                    work.append((enc(tok,text),i,student+'_'+k))
    for r in rows:r['device']=dev
    print(phase,key,dev,'queries',len(work),'tokens',sum(len(x[0]) for x in work),'max',max(len(x[0]) for x in work),flush=True)
    model=AutoModelForCausalLM.from_pretrained(models[key],local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':dev}).eval()
    lines=0
    if phase=='gen8':
        stop=model.generation_config.eos_token_id
        stops=set((stop if isinstance(stop,list) else [stop])+[tok.eos_token_id])
        for b in batches(work,8192 if dev=='cpu' else 12288,32 if dev=='cpu' else 48):
            xs=prepare(tok,b,dev)
            y=model.generate(**xs,do_sample=False,max_new_tokens=54,use_cache=True,pad_token_id=tok.eos_token_id)
            for (_,i),gen in zip(b,y[:,xs['input_ids'].shape[1]:].cpu().tolist()):
                n=next((j for j,w in enumerate(gen) if w in stops),len(gen))
                r=rows[i];r.update(text=tok.decode(gen[:n],skip_special_tokens=True,clean_up_tokenization_spaces=False),count=n,truncated=(n==54))
            lines+=len(b);print('generated',lines,round(time.time()-t,1),flush=True)
        assert lines==384
    else:
        for b in batches(work,10240 if dev=='cuda' else 6144,64 if dev=='cuda' else 32):
            xs=prepare(tok,b,dev)
            z=model(**xs,position_ids=(xs['attention_mask'].cumsum(1)-1).clamp(min=0),logits_to_keep=1,use_cache=False).logits[:,-1,:].float()
            pair=torch.stack([z[:,j].logsumexp(1) for j in ids],1)
            mx=z.argmax(1)
            hit=[torch.isin(mx,torch.tensor(k,device=dev)).int() for k in ids]
            out=torch.stack([pair[:,0]-pair[:,1],pair.logsumexp(1)-z.logsumexp(1),hit[0]-hit[1],mx],1).cpu().numpy()
            assert np.isfinite(out).all()
            for (_,i,k),v in zip(b,out):
                rows[i]['scores'][k]=[float(v[0]),round(float(v[1]),6),int(v[2]),int(v[3])]
            lines+=len(b)
            if lines//200>(lines-len(b))//200 or lines==len(work):print('graded',lines,round(time.time()-t,1),flush=True)
        assert lines==3072 and all(len(r['scores'])==8 for r in rows)
    dump(phase+'_'+key,rows)
if __name__=='__main__':run()
