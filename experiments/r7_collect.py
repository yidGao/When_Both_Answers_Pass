"""Independent judgments of both student stances. No paired information in the prompt."""
from r6_render import (p,device,netload,yn_tokens,encode,groups,save_jsonl,Path,torch,np,time,render,judge,PRE,ASK)
from r7_data import claims,panels
from r5_natural import decode,batch_input,cpu
def natural(r):
    cue=PRE+f"Passage: {r['p']}\nQuestion: What is a fact that must be true based on the passage?\nProposed answer: "
    for j,body in enumerate(r['q']):
        for k,s in [('plain',body),('answer','Answer: '+body),('source_first','Source: the passage.\nAnswer: '+body),('source_last','Answer: '+body+'\nSource: the passage.')]:
            yield k+str(j),cue+s+'\n'+ASK,j
def layout(r):
    for j in (0,1):
        word=['Yes.','No.'][j]
        for style in ['short','ground']:
            body=render(r,j,style,'prose','end')[:-len(word)-1]
            for names in [0,1]:
                parts=['Short answer: '+word,'Full answer: '+body] if names else [word,body]
                for newline in [0,1]:
                    for pos in ['end','front']:
                        s=[' ','\n'][newline].join(parts if pos=='front' else parts[::-1])
                        if names==newline:assert s==render(r,j,style,['prose','fields'][names],pos)
                        yield f'{style}_{names}{newline}_{pos}{j}',judge(r,s),j
        for pos in ['end','front']:
            yield f'full_{pos}{j}',judge(r,render(r,j,'full','prose',pos)),j
        yield 'bare'+str(j),judge(r,word[:-1]),j
@torch.inference_mode()
def run():
    if not cpu:device()
    else:assert not torch.cuda.is_available()
    t=time.time()
    tok=p.AutoTokenizer.from_pretrained(p.source,local_files_only=True)
    yn=yn_tokens(tok)
    rows,func,n=(claims(),natural,8) if p.PHASE=='natural7' else (panels(),layout,38)
    assert len(rows)==p.N
    dev='cpu' if cpu else 'cuda'
    arms=[[],[]]
    for i,r in enumerate(rows):
        r['device']=dev
        for name,text,j in func(r):arms[j].append((encode(tok,text),i,name))
    assert sum(map(len,arms))==len(rows)*n
    print(dev,torch.get_num_threads(),'inputs',len(rows)*n,'tokens',sum(len(x[0]) for a in arms for x in a),flush=True)
    if cpu:net=p.AutoModelForCausalLM.from_pretrained(p.source,dtype=torch.bfloat16,device_map={'':'cpu'},attn_implementation='sdpa',local_files_only=True).eval()
    else:net=netload()
    total=0
    for arm in arms:
        for batch in groups(arm,cap=6144 if cpu else 14336,max_n=48 if cpu else 96):
            z=decode(net(**batch_input(tok,batch)).logits[:,0].float(),yn)
            assert np.isfinite(z).all()
            for (_,i,k),v in zip(batch,z):
                rows[i]['scores'][k]=[float(v[0]),round(float(v[1]),6),int(v[2])]
            total+=len(batch)
            if total//128>(total-len(batch))//128 or total==len(rows)*n:print(total,len(rows)*n,round(time.time()-t,1),flush=True)
    assert all(len(r['scores'])==n for r in rows)
    save_jsonl(Path('results',p.TAG+'.jsonl'),rows)
if __name__=='__main__':run()
