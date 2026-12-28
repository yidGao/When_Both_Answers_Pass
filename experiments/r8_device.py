"""Compare the three newly added checkpoints across devices. Keep both sets of scores."""
from r8_eval import MS,STUDENTS,FORMS,TASKS,R,read,identity,save,panel
import numpy as np
def main():
    rows=[]
    for m,k in zip(MS,panel(MS)):
        if m not in ('ol','sm','ph'):continue
        assert k.startswith('replay8_')
        a=read('grade8_'+m);b=read(k)
        assert identity(a)==identity(b) and {r['device'] for r in a}=={'cpu'} and {r['device'] for r in b}=={'cuda'}
        for t in TASKS:
            x,y=[np.array([[[r['scores'][s+'_'+f][0] for f in FORMS] for s in STUDENTS] for r in u if r['task']==t]) for u in (a,b)]
            def flip(z):return (z.min(-1)<=0)&(z.max(-1)>0)
            rows.append(dict(model=m,task=t,verdicts=x.size,disagree=((x>0)!=(y>0)).sum(),
                cpu_flips=flip(x).sum(),gpu_flips=flip(y).sum(),changed_flip_flag=(flip(x)!=flip(y)).sum(),
                score_mae=np.abs(x-y).mean()))
    assert len(rows)==9
    save('device',rows)
    print('Paired CPU/GPU verdicts',sum(x['verdicts'] for x in rows),'different verdicts',sum(x['disagree'] for x in rows))
if __name__=='__main__':main()
