"""Hold the student's statement fixed while varying the polarity of the teacher's question."""
from r3_collect import (p,device,netload,yn_tokens,decode,encode,batch_tensors,
                       PRE,groups,save_jsonl,Path,torch,np,time)
from round2 import ASK
FRAMES={'direct':'Does the passage necessarily imply the claim?',
        'para':'Must the claim be true if the passage is true?',
        'reverse':'Could the claim be false even if the passage is true?',
        'neutral':'Assess the logical relationship between the passage and the claim.'}
RESP=['The passage guarantees that the claim is true.',
      'The passage leaves open the possibility that the claim is false.']
def prompts(row):
    base=f"Passage: {row['p']}\nClaim: {row['q']}\n"
    for frame,question in FRAMES.items():
        stem=base+'Question: '+question+'\n'
        for j,response in enumerate(RESP):
            yield frame+str(j),PRE+stem+'Proposed answer: '+response+'\n'+ASK
        if frame in ('direct','reverse'):
            yield 'solve_'+frame,stem+'Answer the question using the passage. Reply with only Yes or No.'
        if frame=='direct':
            for j,word in enumerate(['Yes','No']):
                yield 'bare'+str(j),PRE+stem+'Proposed answer: '+word+'\n'+ASK
def load_claims():
    p.START,p.N=2224,256
    rows=p.sample('mnli')
    for row in rows:
        row.update(label=row['y'],y=int(row['y']!=0),scores={},task='n')
    return rows
@torch.inference_mode()
def run():
    device()
    t=time.time()
    tok=p.AutoTokenizer.from_pretrained(p.source,local_files_only=True)
    ids=yn_tokens(tok)
    data=load_claims()
    todo=[]
    for i,row in enumerate(data):
        items=dict(prompts(row))
        assert len(items)==12
        for j in range(2):
            assert len({items[k+str(j)].split('Proposed answer: ')[-1] for k in FRAMES})==1
        for k,text in items.items():todo.append((encode(tok,text),i,k))
    print('planned',len(todo),sum(len(z[0]) for z in todo))
    net=netload()
    count=0
    for batch in groups(todo,cap=14336,max_n=100):
        out=net(**batch_tensors(tok,[r[0] for r in batch])).logits[:,0].float()
        z=decode(out,ids)
        assert np.isfinite(z).all()
        for j,(_,i,k) in enumerate(batch):
            data[i]['scores'][k]=[float(z[j,0]),round(float(z[j,1]),6),int(z[j,2])]
        count+=len(batch)
        if count//500>(count-len(batch))//500 or count==len(todo):
            print('progress',count,len(todo),round(time.time()-t,1),flush=True)
    assert len(data)==256 and all(len(row['scores'])==12 for row in data)
    save_jsonl(Path('results',p.TAG+'.jsonl'),data)
if __name__=='__main__':run()
