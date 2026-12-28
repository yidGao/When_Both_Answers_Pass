"""Exploratory output-coordinate substitutions, followed by a separate check on layer patches."""
from r9_budget import write
from r8_eval import read,MS
import numpy as np
def main():
    events=[];groups=[]
    for cohort in ('controlled','generated'):
        for model in MS if cohort=='generated' else MS[:4]:
            seq=read('patch9_'+model if cohort=='generated' else 'match7_'+model+'_0_320')
            for i,r in enumerate(seq):
                s=r['scores']
                if cohort=='controlled':
                    x={k:np.array([[s[('raw_' if k=='raw' else '75_'+k+'_')+p+str(j)][0] for j in (0,1)] for p in ('end','front')]) for k in ('raw','shared','contrast')}
                else:
                    x={k:np.asarray(s[k]) for k in ('raw','shared','contrast')}
                for z in range(1 if cohort=='controlled' else 2):
                    a,b=x['raw'][z],x['raw'][1-z]
                    if min(a)>0 or min(b)<=0:continue
                    u,w=a.mean(),abs(a[0]-a[1])/2
                    y,t=b.mean(),abs(b[0]-b[1])/2
                    group={(True,False):'center',(False,True):'width',(True,True):'either',(False,False):'joint'}[y>w,u>t]
                    events.append(dict(cohort=cohort,model=model,task=r['task'],row=i,passage=r['digest'],source=z,
                        u0=u,w0=w,u1=y,w1=t,center_margin=y-w,width_margin=u-t,group=group,
                        shared=int(min(x['shared'][z])>0),contrast=int(min(x['contrast'][z])>0)))
        for g in ('center','width','either','joint','all'):
            e=[r for r in events if r['cohort']==cohort and (g=='all' or r['group']==g)]
            groups.append(dict(cohort=cohort,group=g,count=len(e),passages=len({r['passage'] for r in e}),
                shared=sum(r['shared'] for r in e),contrast=sum(r['contrast'] for r in e),
                joint_hits=sum(r['shared']*r['contrast'] for r in e),phi=sum(r['model']=='ph' for r in e)))
        row=groups[-1]
        assert (row['count'],row['shared'],row['contrast'])==((117,99,12) if cohort=='controlled' else (35,15,19))
    write('events',events);write('routes',groups)
if __name__=='__main__': main()
