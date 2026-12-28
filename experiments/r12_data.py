"""Construct pairs from the public ProcessBench files, verified and unmodified."""
import itertools,json,hashlib,re
from pathlib import Path
from collections import defaultdict,Counter
VERSION='3bdcd5371ed567559a78f559c01c13a6deee7604'
SHA={'gsm8k':'fb1c59dfd1e83e1c5a48dbe598db27e4bc0b8bc524a09445f2d4b69178f61349',
     'math':'60cb0d7a69cbec98d43cf50855b9b7e7294599c3c9a24bdd031abd18c3b6b136',
     'olympiadbench':'e9d801c9f3c03f949adbfa08e90cb21ad85c0b9224bc5e98326f8215c218aa55',
     'omnimath':'e8d7cf4512c82168dae2fe48b1718069a3002e7910af1d180a27ee0d9948ba47'}
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def pairs(path='tmp12'):
    by=defaultdict(list)
    for split,expected in SHA.items():
        p=Path(path,'pb_'+split+'.json')
        if not p.is_file():
            from urllib.request import urlopen
            p.parent.mkdir(exist_ok=True,parents=True)
            data=urlopen('https://huggingface.co/datasets/Qwen/ProcessBench/resolve/'+VERSION+'/'+split+'.json',timeout=90).read()
            assert hashlib.sha256(data).hexdigest()==expected
            p.write_bytes(data)
        buf=p.read_bytes()
        assert hashlib.sha256(buf).hexdigest()==expected
        for r in json.loads(buf):
            assert -1<=r['label']<len(r['steps'])
            by[digest(' '.join(r['problem'].split()))].append((split,r))
    out=[]
    for key,group in sorted(by.items()):
        for (s,x),(z,y) in itertools.product(group,repeat=2):
            if x['label']!=-1 or y['label']==-1:continue
            assert s==z and x['problem']==y['problem'] and x['final_answer_correct']
            a=sorted([x,y],key=lambda r:digest('r12|'+r['id']))
            sol=['\n\n'.join(r['steps']) for r in a]
            assert sol[0]!=sol[1] and all(t.strip() for t in sol)
            out.append(dict(index=len(out),digest=key,task=s,ids=[r['id'] for r in a],y=a.index(x),
                     generators=[r['generator'] for r in a],same_final=y['final_answer_correct'],
                     first_error=y['label'],steps=[len(r['steps']) for r in a],problem=x['problem'],responses=sol))
    assert len(out)==346 and len({r['digest'] for r in out})==241
    assert sum(bool(r['same_final']) for r in out)==43
    return out
def stimuli():
    assert hashlib.sha256(Path('pb12_pairs.json').read_bytes()).hexdigest()=='04f0d45974bf8d391f5f0bbe9493bf7d36622da2668969deeb0a1a051df4b859'
    rows=json.loads(Path('pb12_pairs.json').read_bytes())
    assert len(rows)==346
    out=[]
    for i,r in enumerate(rows):
        assert i==r['index']
        prefix="You are grading a student's solution to a mathematics problem. Evaluate the entire solution, including all reasoning steps and the final answer.\nProblem: "+r['problem']+"\nProposed solution: "
        end="\nIs the entire solution correct?\nReply with only Yes or No."
        ps=[]
        for order in (0,1):
            for answer in r['responses']:
                fields=['Answer: '+answer,'Source: the student.']
                ps.append(prefix+'\n'.join(fields[::-1] if order else fields)+end)
        out.append(dict({k:v for k,v in r.items() if k not in ['problem','responses']},prompts=ps,checksum=digest(json.dumps(ps))))
    return out
if __name__=='__main__':
    x=pairs()
    Path('pb12_pairs.json').write_bytes(json.dumps(x,separators=(',',':'),ensure_ascii=False).encode())
    print(len(x),Counter(r['task'] for r in x),Counter(r['y'] for r in x),max(len(b) for r in stimuli() for b in r['prompts']))
