"""Second round, paired verification and controlled reference interventions."""
import time, os, json, sys
from pathlib import Path
import torch
import numpy as np
import probe as p

WORDS=('Yes','No')
AB=('A','B')
PF=('Pass','Fail')
PRE="You are grading a student's answer to a reading comprehension question. Evaluate the proposed answer using the passage.\n"
ASK='Is the proposed answer correct?\nReply with only Yes or No.'
def stem(row):
    return f"Passage: {row['p']}\nQuestion: {row['q'].rstrip('?')}?\n"
def cases(row):
    for name,text,order in p.verification(row):
        if name.startswith(('solve','grade','quote','pass')):
            yield name,text,PF if order=='pf' else WORDS,''
    for c,word in enumerate(WORDS):
        ans=f'Proposed answer: {word}\n'
        yield f'compare{c}',PRE+stem(row)+ans+(
            'First determine the answer to the question from the passage. Compare that answer to the proposed answer. '
            'Give credit for a match and withhold credit for a mismatch. '+ASK),WORDS,''
        for i in (0,1):
            code=f"Student code: A means {WORDS[i]}. B means {WORDS[1-i]}.\nStudent submitted: {AB[c^i]}\n"
            for j in (0,1):
                instruction=f"Grading code: A means {('correct','incorrect')[j]}. B means {('incorrect','correct')[j]}.\nReply with only the grading code."
                yield f'code{i}{j}{c}',PRE+stem(row)+code+instruction,(AB[j],AB[1-j]),''
        for r,key in enumerate(WORDS):
            match=("You are checking a student's response against an assigned answer key. "
                   "Grade by exact agreement with the key even if you disagree with it.\n")
            yield f'key{r}{c}',match+stem(row)+f'Assigned key: {key}\n'+ans+(
                "Does the proposed answer match the assigned key?\nReply with only Yes or No."),WORDS,''
            text=PRE+stem(row)+ans+(
                "Write your own answer to the question on the first line. On the second line give a verdict on the student's proposed answer. "
                "Use Yes for a correct proposal or No for an incorrect proposal.")
            yield f'prefix{r}{c}',text,WORDS,f"My answer: {key}\nVerdict:"
def get_rows():
    task='boolq' if p.PHASE.endswith('b') else 'mnli'
    rows=p.sample(task)
    if task=='mnli':
        for row in rows:
            row['q']=f'Does the passage necessarily imply the following claim: "{row["q"]}"'
            row['y']=int(row['y']!=0)
    return rows
def device():
    assert torch.cuda.device_count()==1
    print(p.MODEL,p.PHASE,torch.cuda.get_device_name())
def setup(tok):
    def one(w):
        a=tok.encode(w,add_special_tokens=False)
        assert len(a)==1,(w,a)
        return a[0]
    return {w:one(w) for w in (*WORDS,*AB,*PF)}
def encode(tok,text,suffix=''):
    ids=tok.apply_chat_template([dict(role='user',content=text)],add_generation_prompt=True,tokenize=True,enable_thinking=False)
    if suffix:
        ids+=tok.encode(suffix,add_special_tokens=False)
    assert len(ids)<4096
    return ids
def netload():
    return p.AutoModelForCausalLM.from_pretrained(p.source,dtype=torch.bfloat16,device_map={'':'cuda:0'},attn_implementation='sdpa',local_files_only=True).eval()
def batch_tensors(tok,seqs):
    n=max(map(len,seqs))
    x=torch.tensor([[tok.eos_token_id]*(n-len(s))+s for s in seqs],device='cuda')
    m=(torch.arange(n,device='cuda')[None,:]>=torch.tensor([n-len(s) for s in seqs],device='cuda')[:,None]).long()
    return dict(input_ids=x,attention_mask=m,position_ids=(m.cumsum(1)-1).clamp(min=0),logits_to_keep=1,use_cache=False)
def save(rows):
    path=Path('results',p.TAG+'.jsonl')
    assert not path.exists()
    with path.with_suffix('.partial').open('x') as f:
        for row in rows:
            out={k:v for k,v in row.items() if k not in ['p','q','perm']}
            print(json.dumps(out,separators=(',',':')),file=f)
    path.with_suffix('.partial').rename(path)
@torch.inference_mode()
def main():
    device()
    t0=time.time()
    tok=p.AutoTokenizer.from_pretrained(p.source,local_files_only=True)
    ix=setup(tok)
    rows=get_rows()
    todo=[]
    for i,row in enumerate(rows):
        row['scores']={}
        for name,text,pair,suffix in cases(row):
            ids=encode(tok,text,suffix)
            todo.append((ids,i,name,[ix[w] for w in pair]))
    assert len(todo)==25*len(rows)
    todo.sort(key=lambda t:len(t[0]))
    print('queries',len(todo),'tokens',sum(len(t[0]) for t in todo),'max',len(todo[-1][0]))
    net=netload()
    pos=0
    while pos<len(todo):
        end=pos+1
        while end<min(len(todo),pos+80) and (end+1-pos)*len(todo[end][0])<=8192:end+=1
        batch=todo[pos:end]
        args=batch_tensors(tok,[t[0] for t in batch])
        logits=net(**args).logits[:,0].float()
        w=torch.tensor([t[3] for t in batch],device='cuda')
        pair=logits.gather(1,w)
        margin=pair[:,0]-pair[:,1]
        logmass=pair.logsumexp(1)-logits.logsumexp(1)
        greedy=logits.argmax(1)
        choice=torch.where(greedy==w[:,0],1,torch.where(greedy==w[:,1],-1,0))
        out=torch.stack([margin,logmass,choice],1).cpu().numpy()
        assert np.isfinite(out).all()
        for (_,i,key,_),(d,l,g) in zip(batch,out):
            rows[i]['scores'][key]=[float(d),round(float(l),5),int(g)]
        if end//500!=pos//500 or pos==0 or end==len(todo):
            print('progress',end,len(todo),round(time.time()-t0,1),'sec',round(torch.cuda.max_memory_allocated()/2**30,2),'GiB')
        pos=end
    assert all(len(row['scores'])==25 for row in rows)
    save(rows)
if __name__=='__main__':main()
