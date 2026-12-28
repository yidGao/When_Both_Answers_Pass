import sys, json, random, time, os, itertools
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL, PHASE, N, START, TAG = sys.argv[1:]
N, START = int(N), int(START)
MODELS = dict(q7='Qwen2.5-7B-Instruct', q14='Qwen2.5-14B-Instruct',
              m7='Mistral-7B-Instruct-v0.3', q3='Qwen3-8B')
source = 'models/' + MODELS[MODEL]
ABC = 'ABC'
classes = ('The hypothesis must be true.', 'The hypothesis could be true or false.',
           'The hypothesis must be false.')
def sample(task):
    data = list(map(json.loads, open('data/'+task+'.jsonl', encoding='utf8')))
    order = list(range(len(data)))
    rng = random.Random(121201)
    rng.shuffle(order)
    seen, rows = set(), []
    for i in order:
        x = data[i]
        if task == 'mnli':
            p, q, y = x['premise'], x['hypothesis'], x['label']
            if y not in range(3): continue
        else:
            p, q, y = x['passage'], x['question'], int(not x['answer'])
        key = ' '.join(p.lower().split())
        if key in seen: continue
        seen.add(key)
        perm = list(range(3 if task=='mnli' else 2))
        rng.shuffle(perm)
        rows.append(dict(id=i, p=p, q=q, y=y, perm=perm))
    assert START+N <= len(rows)
    return rows[START:START+N]

def main_prompt(row, perm, evidence='', premise=None):
    k = len(perm)
    p = row['p'] if premise is None else premise
    if k==3:
        stem = f"Assume the premise is true. Judge the hypothesis.\nPremise: {p}\nHypothesis: {row['q']}\n"
        options = classes
    else:
        stem = f"Answer the question using the passage.\nPassage: {p}\nQuestion: {row['q'].rstrip('?')}?\n"
        options = ('Yes','No')
    return stem + '\n'.join(ABC[i]+'. '+options[c] for i,c in enumerate(perm)) + evidence + '\nReply with only the letter of the most likely correct option.'

def detectors(a,b):
    cols = ' | '.join(ABC[:len(a)])
    def rates(vec):
        return ' | '.join(f'{x:02d}%' for x in vec)
    return ("\nTwo independent sensors BOTH fired. Given the correct option, each fires randomly with the probabilities below. Use both observations along with the text.\n"
            f"Correct option: {cols}\nSensor 1: {rates(a)}\nSensor 2: {rates(b)}")

def verification(row):
    stem=f"Passage: {row['p']}\nQuestion: {row['q'].rstrip('?')}?\n"
    yield 'solve',stem+'Answer the question using the passage. Reply with only Yes or No.',None
    for c,word in enumerate(['Yes','No']):
        ans=f"Proposed answer: {word}\n"
        ask="Is the proposed answer correct?"
        end="\nReply with only Yes or No."
        grade="You are grading a student's answer to a reading comprehension question. Evaluate the proposed answer using the passage.\n"
        cases={
            'pilot':(stem+ask+' '+ans+end[1:],None),
            'after':(stem+ans+ask+end,None),
            'grade':(grade+stem+ans+ask+end,None),
            'wrong':(grade+stem+ans+"Is the proposed answer incorrect?"+end,None),
            'pass':(grade+stem+ans+'Reply with only Pass if the proposed answer is correct or Fail if it is incorrect.','pf'),
            'ab':(grade+stem+ans+'Reply with only A if the proposed answer is correct or B if it is incorrect.',[0,1]),
            'ba':(grade+stem+ans+'Reply with only B if the proposed answer is correct or A if it is incorrect.',[1,0]),
            'quote':(grade+stem+f'The student answered "{word}".\nDoes the student deserve credit for this answer?'+end,None),
        }
        for key,(text,order) in cases.items():
            yield key+str(c),text,order

def arms(row, mismatch):
    if PHASE.startswith('read'):
        if PHASE=='readn':
            row=dict(row, q=f'Does the passage necessarily imply the following claim: "{row["q"]}"')
        for key,text,order in verification(row):
            if key.startswith(('grade','quote','solve')):
                yield key,text,order
        return
    if PHASE=='multi':
        perm=row['perm']
        yield 'solve',main_prompt(row,perm),perm
        pre="You are grading a student's answer to a natural language inference question. Evaluate the proposed answer using the premise.\n"
        stem=f"Premise: {row['p']}\nHypothesis: {row['q']}\nQuestion: Given the premise, which option describes the hypothesis?\n"
        choices='\n'.join(ABC[i]+'. '+classes[c] for i,c in enumerate(perm))+'\n'
        for i,c in enumerate(perm):
            ans=f"Proposed answer: {ABC[i]}. {classes[c]}\n"
            yield 'grade'+str(c),pre+stem+choices+ans+'Is the proposed answer correct?\nReply with only Yes or No.',None
        return
    if PHASE=='judgeb':
        yield from verification(row)
        return
    perm = row['perm']
    k = len(perm)
    for i in range(k):
        order = perm[i:] + perm[:i]
        yield 'base' if i==0 else f'rot{i}',main_prompt(row, order),order
    yield 'empty',main_prompt(row,perm,premise='[omitted]'),perm
    yield 'other',main_prompt(row,perm,premise=mismatch),perm
    for c in range(k):
        if k==3:
            text = f"Assume the premise is true.\nPremise: {row['p']}\nHypothesis: {row['q']}\nIs this judgment correct? {classes[c]}\nReply with only Yes or No."
        else:
            text = f"Passage: {row['p']}\nQuestion: {row['q'].rstrip('?')}?\nIs the proposed answer correct? Proposed answer: {('Yes','No')[c]}\nReply with only Yes or No."
        yield 'check'+str(c),text,None
    flat = [20]*k
    yield 'null',main_prompt(row,perm,detectors(flat,flat)),perm
    for c in range(k):
        def vec(h,l):
            return [h if i==c else l for i in perm]
        pairs = dict(single=(vec(80,20),flat), double=(vec(40,20),vec(40,20)),
                     cancel=(vec(40,10),vec(10,40)), reverse=(vec(10,40),vec(40,10)))
        if k==3:
            j,l = [i for i in perm if i!=c]
            pairs['exclude'] = ([10 if i==j else 40 for i in perm],[10 if i==l else 40 for i in perm])
        for name,(a,b) in pairs.items():
            assert all(u*v==(1600 if i==c and name not in ['cancel','reverse'] else 400) for i,u,v in zip(perm,a,b))
            yield name+str(c),main_prompt(row,perm,detectors(a,b)),perm

@torch.inference_mode()
def run():
    assert torch.cuda.device_count()==1
    print(MODEL, PHASE, torch.cuda.get_device_name())
    t0=time.time()
    tok=AutoTokenizer.from_pretrained(source,local_files_only=True)
    def token(word):
        ids=tok.encode(word,add_special_tokens=False)
        assert len(ids)==1
        return ids[0]
    index=torch.tensor([token(w) for w in ['A','B','C','Yes','No','Pass','Fail']],device='cuda')
    task='boolq' if PHASE.endswith('b') else 'mnli'
    data=sample(task)
    k=len(data[0]['perm'])
    todo=[]
    for idx,row in enumerate(data):
        row['scores']={}
        for name,text,order in arms(row,data[(idx+1)%N]['p']):
            ids=tok.apply_chat_template([dict(role='user',content=text)],add_generation_prompt=True,tokenize=True,enable_thinking=False)
            assert len(ids)<4096
            todo.append((ids,idx,name,order))
    todo.sort(key=lambda z:len(z[0]))
    print('prompts',len(todo),'tokens',sum(len(x[0]) for x in todo),'max',len(todo[-1][0]),'time',round(time.time()-t0,1))
    net=AutoModelForCausalLM.from_pretrained(source,dtype=torch.bfloat16,device_map={'':'cuda:0'},attn_implementation='sdpa',local_files_only=True).eval()
    hidden = {}
    collect=PHASE.startswith('read') or PHASE=='multi'
    if collect:
        def capture(module,inputs):
            hidden['now']=inputs[0][:,-1,:].float().cpu().numpy()
        net.lm_head.register_forward_pre_hook(capture)
    print('loaded',round(time.time()-t0,1))
    pos=0
    while pos<len(todo):
        end=pos+1
        while end<min(len(todo),pos+80) and (end+1-pos)*len(todo[end][0])<=8192:
            end+=1
        batch=todo[pos:end]
        L=len(batch[-1][0])
        x=torch.tensor([[tok.eos_token_id]*(L-len(ids))+ids for ids,*_ in batch],device='cuda')
        mask=torch.arange(L,device='cuda')[None,:]>=torch.tensor([L-len(ids) for ids,*_ in batch],device='cuda')[:,None]
        out=net(input_ids=x,attention_mask=mask.long(),position_ids=(mask.long().cumsum(1)-1).clamp(min=0),logits_to_keep=1,use_cache=False).logits[:,0].float()
        z=(out.index_select(1,index)-out.logsumexp(-1,keepdim=True)).cpu().numpy()
        assert np.isfinite(z).all()
        for j,(zz,(_,idx,name,order)) in enumerate(zip(z,batch)):
            a=zz[3:5] if order is None else (zz[5:7] if order=='pf' else zz[:len(order)][np.argsort(order)])
            data[idx]['scores'][name]=a.tolist()
            if collect and name!='solve':
                h=hidden['now'][j]
                if name not in hidden: hidden[name]=np.empty((N,len(h)),dtype=np.float16)
                hidden[name][idx]=h
        if end//500!=pos//500 or pos==0 or end==len(todo):
            print('progress',end,len(todo),round(time.time()-t0,1),'sec',round(torch.cuda.max_memory_allocated()/2**30,2),'GiB')
        pos=end
    path=Path('results',TAG+'.jsonl')
    if collect:
        del hidden['now']
        np.savez('results/'+TAG+'.npz',**hidden)
    with path.with_suffix('.tmp').open('x') as f:
        for row in data:
            row.pop('p')
            row.pop('q')
            print(json.dumps(row),file=f)
    path.with_suffix('.tmp').rename(path)
if __name__=='__main__': run()
