"""Independent answers for the frozen set of 1152 passage-disjoint questions."""
from r8_infer import *
from r8_extend import init
from reading_splits import sample_panel


def sample(mn='data/mnli.jsonl', b='data/boolq.jsonl'):
    return sample_panel(1, mn, b)


@torch.inference_mode()
def generate(k):
    t=time.time();rows=sample();tok,model,dev=init(k)
    works=[(enc(tok,ask(r)),i) for i,r in enumerate(rows)]
    ids=model.generation_config.eos_token_id
    eos=set((ids if isinstance(ids,list) else [ids])+[tok.eos_token_id])
    n=0
    print('start',k,len(rows),max(len(x[0]) for x in works),flush=True)
    for b in batches(works,19600,96):
        if Path('tmp/r4.stop').exists():raise SystemExit(2)
        xs=prepare(tok,b,dev)
        y=model.generate(**xs,do_sample=False,max_new_tokens=192,use_cache=True,pad_token_id=tok.eos_token_id)
        for (_,i),gen in zip(b,y[:,xs['input_ids'].shape[1]:].cpu().tolist()):
            length=next((j for j,w in enumerate(gen) if w in eos),len(gen))
            rows[i].update(text=tok.decode(gen[:length],skip_special_tokens=True,clean_up_tokenization_spaces=False),
                           count=length,truncated=length==192)
        n+=len(b)
        print(k,n,round(time.time()-t,1),flush=True)
    assert n==len(rows)
    dump('gen10_'+k,rows)
if __name__=='__main__':generate(sys.argv[2])
