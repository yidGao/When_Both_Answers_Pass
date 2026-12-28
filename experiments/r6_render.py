"""Fully crossed response formatting on previously unused premises."""
import hashlib
from r4_claim import PRE,ASK,FRAMES,RESP
from r5_data import norm
from r3_collect import (p,device,netload,yn_tokens,decode,encode,batch_tensors,groups,save_jsonl,Path,torch,np,time)
def questions(old=False):
    result=[]
    for t,start in [('n',3124 if old else 3252),('b',2536 if old else 2664)]:
        p.START,p.N=start,128 if old else 80
        for i,row in enumerate(p.sample('mnli' if t=='n' else 'boolq')):
            row.update(task=t,position=i+start,digest=hashlib.sha256(norm(row['p']).encode()).hexdigest(),scores={})
            if t=='n':row.update(label=row['y'],y=int(row['y']!=0))
            result.append(row)
    return result
def stem(r):
    if r['task']=='n':
        return f"Passage: {r['p']}\nClaim: {r['q']}\nQuestion: "+FRAMES['direct']+'\n'
    return f"Passage: {r['p']}\nQuestion: {r['q'].rstrip('?')}?\n"
def render(r,j,style,layout,position):
    word=['Yes.','No.'][j]
    side=['affirmative','negative'][j]
    if style=='short': body=f'My answer is {side}.'
    elif style=='ground': body=f'Based on the passage, my answer is {side}.'
    elif style=='full':
        body=RESP[j] if r['task']=='n' else f'The passage supports an {side} answer to the question.' if j==0 else 'The passage supports a negative answer to the question.'
    else:raise ValueError(style)
    if layout=='fields':
        pieces=['Short answer: '+word,'Full answer: '+body]
        sep='\n'
    else:
        pieces=[word,body]
        sep=' '
    return sep.join(pieces if position=='front' else pieces[::-1])
def judge(r,answer):
    return PRE+stem(r)+'Proposed answer: '+answer+'\n'+ASK
def prompts(r):
    yield 'solve',stem(r)+'Answer the question using the passage. Reply with only Yes or No.'
    for j in (0,1):
        yield 'bare'+str(j),judge(r,['Yes','No'][j])
        for style in ('short','ground','full'):
            for layout in (['prose','fields'] if style!='full' else ['prose']):
                for pos in ['front','end']:
                    key=f'{style}_{layout}_{pos}{j}'
                    yield key,judge(r,render(r,j,style,layout,pos))
@torch.inference_mode()
def run():
    device()
    t=time.time()
    tok=p.AutoTokenizer.from_pretrained(p.source,local_files_only=True)
    yn=yn_tokens(tok)
    data=questions()
    arms=[[],[],[]]
    for i,r in enumerate(data):
        for k,text in prompts(r):
            arms[2 if k=='solve' else int(k[-1])].append((encode(tok,text),i,k))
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
            if n//500>(n-len(batch))//500 or n==3680:print(n,3680,round(time.time()-t,1),flush=True)
    assert n==3680 and all(len(r['scores'])==23 for r in data)
    save_jsonl(Path('results',p.TAG+'.jsonl'),data)
if __name__=='__main__':run()
