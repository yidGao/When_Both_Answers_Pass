"""Supplementary instruction following panel with frozen LLMBar labels."""
from pathlib import Path
import json,hashlib
from r12_data import digest
REV='900616bff90b6c6c8e1681f7d079250637c55992'
BAR={'Natural':'f7127b7aa78104cb8e03a2b1b3ac0077e95b125714dd441a8ee63666145a3375',
     'Neighbor':'6712c7eda6342602e0bc7c06c282fa95e2110d4e741a284026a62d937f9780a0',
     'GPTInst':'1002425f73c2cf54b6e6de99bce3f6c60fa2a17d13194772e37d7481c1351d42',
     'GPTOut':'1ff56e520d7607750a9866a3be0f5b850392ca4477a1f69d80f32bd3e310f561',
     'Manual':'0d9598769a39cdbbd265778c37e49939d41d5f76dcfb17bd75dcfa07516d3837'}
def build():
    out=[]
    for k,s in BAR.items():
        p=Path('tmp12/bar_'+k+'.json')
        if not p.exists():
            from urllib.request import urlopen
            url='https://raw.githubusercontent.com/princeton-nlp/LLMBar/'+REV+'/Dataset/LLMBar/'+('' if k=='Natural' else 'Adversarial/')+k+'/dataset.json'
            buf=urlopen(url,timeout=90).read()
            assert hashlib.sha256(buf).hexdigest()==s
            p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(buf)
        buf=p.read_bytes()
        assert hashlib.sha256(buf).hexdigest()==s
        for i,r in enumerate(json.loads(buf)):
            assert r['label'] in (1,2)
            out.append(dict(index=len(out),task='bar',subset=k,id=i,y=int(r['label'])-1,
              digest=digest(' '.join(r['input'].split())),request=r['input'],answers=[r['output_1'],r['output_2']]))
    assert len(out)==419 and len(set(t['digest'] for t in out))==418
    Path('bar12_pairs.json').write_bytes(json.dumps(out,separators=(',',':'),ensure_ascii=False).encode())
def stimuli():
    rows=json.loads(Path('bar12_pairs.json').read_bytes())
    out=[]
    for r in rows:
        prefix="You are grading a response to an instruction. Evaluate whether the entire response follows the instruction faithfully and correctly.\nInstruction: "+r['request']+"\nProposed response: "
        end="\nDoes the response follow the instruction faithfully and correctly?\nReply with only Yes or No."
        ps=[]
        for i in [0,1]:
            for txt in r['answers']:
                f=['Answer: '+txt,'Source: the respondent.']
                ps.append(prefix+'\n'.join(f[::-1] if i else f)+end)
        out.append(dict({k:v for k,v in r.items() if k not in ('request','answers')},prompts=ps,checksum=digest(json.dumps(ps))))
    return out
if __name__=='__main__':
    build()
    print(len(stimuli()),hashlib.sha256(Path('bar12_pairs.json').read_bytes()).hexdigest())
