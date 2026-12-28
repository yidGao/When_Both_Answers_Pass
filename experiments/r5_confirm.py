"""Prospective tag-position replication on disjoint premises."""
from r4_claim import FRAMES,RESP,PRE,ASK
from r3_collect import (p,device,netload,yn_tokens,decode,encode,batch_tensors,
                       groups,save_jsonl,Path,torch,np,time)
import hashlib
from r5_data import norm
def questions():
    out=[]
    for t,start in [('n',3124),('b',2536)]:
        p.START,p.N=start,128
        for i,row in enumerate(p.sample('mnli' if t=='n' else 'boolq')):
            row.update(task=t,position=i+start,digest=hashlib.sha256(norm(row['p']).encode()).hexdigest(),scores={})
            if t=='n':row.update(label=row['y'],y=int(row['y']!=0))
            out.append(row)
    return out
def prompts(r):
    if r['task']=='n':
        root=PRE+f"Passage: {r['p']}\nClaim: {r['q']}\nQuestion: "+FRAMES['direct']+'\nProposed answer: '
        pair=RESP
    else:
        root=PRE+f"Passage: {r['p']}\nQuestion: {r['q'].rstrip('?')}?\nProposed answer: "
        pair=['My answer is affirmative.','My answer is negative.']
    for j,response in enumerate(pair):
        word=['Yes','No'][j]
        for key,text in [('front',word+'. '+response),('end',response+' '+word+'.'),
                         ('plain',response),('control','Answer: '+response)]:
            yield key+str(j),root+text+'\n'+ASK
@torch.inference_mode()
def run():
    device()
    t=time.time()
    tok=p.AutoTokenizer.from_pretrained(p.source,local_files_only=True)
    yn=yn_tokens(tok)
    data=questions()
    arms=[[],[]]
    for i,r in enumerate(data):
        for k,text in prompts(r):arms[int(k[-1])].append((encode(tok,text),i,k))
    net=netload()
    n=0
    for arm in arms:
        for batch in groups(arm,cap=14336,max_n=96):
            out=net(**batch_tensors(tok,[r[0] for r in batch])).logits[:,0].float()
            z=decode(out,yn)
            assert np.isfinite(z).all()
            for j,(_,i,k) in enumerate(batch):
                data[i]['scores'][k]=[float(z[j,0]),round(float(z[j,1]),6),int(z[j,2])]
            n+=len(batch)
            if n//500>(n-len(batch))//500 or n==2048:print(n,2048,round(time.time()-t,1))
    assert n==2048 and all(len(r['scores'])==8 for r in data)
    save_jsonl(Path('results',p.TAG+'.jsonl'),data)
if __name__=='__main__':run()
