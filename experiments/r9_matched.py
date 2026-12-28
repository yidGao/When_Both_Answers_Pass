"""Hold passages, questions, graders, stances and the outer wrapper fixed."""
import r9_patch as base
from r8_infer import inputs,variants,dump,torch,hashlib,Path,json
import gc,time
def panel():
    questions=inputs()
    src=base.stimuli()
    blocks=[]
    for arm in ('bare','template','position'):
        for r in src:
            q=questions[r['index']]
            assert q['digest']==r['digest']
            a=['Yes.','No.']
            b=['My answer is affirmative.','My answer is negative.']
            texts=a if arm=='bare' else [s+' '+t for s,t in zip(a,b)]
            if arm=='position':
                v=[t+' '+s for s,t in zip(a,b)]
                ps=[dict(variants(q,x))['last'] for x in v+texts]
            else:
                ps=[dict(variants(q,x))[k] for k in ('last','first') for x in texts]
            blocks.append(dict(r,arm=arm,prompts=ps,checksum=hashlib.sha256(json.dumps(ps).encode()).hexdigest(),donors=[]))
    assert len(blocks)==129
    for i in range(43):assert blocks[i+43]['prompts'][:2]==blocks[i+86]['prompts'][2:]
    return blocks
def save(name,rows):
    assert name.startswith('patch9_') and len(rows)==129
    dump(name.replace('patch9_','match9_'),rows)
if __name__=='__main__':
    src=panel()
    base.OPS=base.OPS[:7]
    base.dump=save
    for key in ['ph','m7','q3','ol','sm','q7','q14']:
        if Path('tmp/r4.stop').exists():raise SystemExit(2)
        if Path('results/match9_'+key+'.jsonl').exists():continue
        base.run9(key,src)
        gc.collect();torch.cuda.empty_cache()
    print('complete',time.ctime())
