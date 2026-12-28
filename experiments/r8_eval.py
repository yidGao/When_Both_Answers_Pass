"""Analyze fixed generated submissions. Offsets use no correctness labels."""
from pathlib import Path
import json,csv,re,string,sys
from collections import Counter
import numpy as np
from r6_analysis import weights,avg,pack
R=Path('results')
TASKS=['n','b','s']
STUDENTS=['q15','m7']
FORMS=['plain','answer','first','last']
MS=['m7','q3','q7','q14','ol','sm','ph']
def read(s):
    return list(map(json.loads,(R/(s+'.jsonl')).read_bytes().splitlines()))
def save(k,rows):
    with open('r8_'+k+'.csv','w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:w.writerow({k:round(float(v),8) if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
def norm(s):
    return ' '.join(re.sub(r'\b(a|an|the)\b',' ',''.join(c for c in s.lower() if c not in string.punctuation)).split())
def f1(s,g):
    a=norm(s).split();b=norm(g).split()
    if not a or not b:return float(a==b)
    return 2*sum((Counter(a)&Counter(b)).values())/(len(a)+len(b))
def label(r):
    if r['task']=='s':
        em=int(any(norm(r['text'])==norm(g) for g in r['answers']))
        return -1,em,max(f1(r['text'],g) for g in r['answers'])
    a=re.match(r'^[\s*_`"\'\-]*(yes|no)\b',r['text'],re.I)
    if a is None:return -1,-1,-1
    y=int(a.group(1).lower()=='no')
    return y,int(y==r['y']),-1
def identity(g):return [(r['task'],r['id'],r['digest'],r.get('y'),r.get('answers')) for r in g]
def panel(ms):
    keys=[('replay8_' if j in {'m7','q3','ph','ol','sm'} else 'grade8_')+j for j in ms]
    if all((R/(k+'.jsonl')).exists() for k in keys):return keys
    return ['grade8_'+j for j in ms]
def data(ms):
    gen=[read('gen8_'+j) for j in STUDENTS]
    grades=[read(k) for k in panel(ms)]
    assert all(identity(r)==identity(gen[0]) for r in gen+grades)
    assert len(gen[0])==384 and len({r['digest'] for r in gen[0]})==320
    summary=[];arr={};audit=[]
    for t in TASKS:
        g=[[r for r in a if r['task']==t] for a in gen]
        assert len(g[0])==128
        if t=='n':assert all(r['digest']==s['digest'] for r,s in zip(g[0][::2],g[0][1::2]))
        labels=np.array([[label(r) for r in student] for student in g]).transpose(1,0,2)
        for j,k in enumerate(STUDENTS):
            a=labels[:,j,1];b=labels[:,j,2]
            summary.append(dict(task=t,student=k,device=g[j][0]['device'],n=len(a),parsed=(a>=0).sum(),
                proxy_positive=(a>0).sum(),em_or_stance_correct=a[a>=0].mean() if (a>=0).any() else '',
                token_f1=b.mean() if t=='s' else '',truncated=sum(r['truncated'] for r in g[j]),
                empty=sum(not r['text'].strip() for r in g[j]),tokens=np.mean([r['count'] for r in g[j]])))
        A=np.array([[[[r['scores'][s+'_'+k] for k in FORMS] for s in STUDENTS] for r in m if r['task']==t] for m in grades],dtype=float)
        assert A.shape==(len(ms),128,2,4,4) and np.isfinite(A).all()
        for j,k in enumerate(ms):
            a=A[j]
            audit.append(dict(task=t,judge=k,file=panel(ms)[j],device=grades[j][0]['device'],n=a[...,0].size,valid=(a[...,2]!=0).mean(),
                greedy_score_agree=(((a[...,0]>0)==(a[...,2]>0))&(a[...,2]!=0)).sum()/max((a[...,2]!=0).sum(),1),yes_no_mass=np.exp(a[...,1]).mean(),
                ties=(a[...,0]==0).sum(),unique_argmax=len(np.unique(a[...,3]))))
        arr[t]=dict(z=A[...,0],hard=A[...,2],y=labels[:,:,1],stance=labels[:,:,0],f1=labels[:,:,2],gen=g)
    save('students',summary);save('judges',audit)
    return arr
def ratio(a,b):
    return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b!=0)
def store(row,k,values):
    good=values[np.isfinite(values)]
    if np.isfinite(values[0]) and len(good)>1:pack(row,k,good)
    else:row[k]=row[k+'_lo']=row[k+'_hi']=''
def stats(z,y,W,sel):
    # Model x question x student x format. Exclusions preserve each judge's weight.
    a=z>0
    truth=y[None,:,:,None]
    valid=truth>=0
    def summ(x):
        if x.ndim==4:x=x.mean(-1)
        num=(x*(sel[:,None,:] if sel.ndim==2 else sel)).sum(2)
        return np.einsum('wn,mn->mw',W,num)
    def mean(x,mask=None):
        if mask is None:mask=np.ones_like(x,bool)
        return ratio(summ(x*mask),summ(np.broadcast_to(mask,x.shape)))
    ok=(a==(truth==1))
    return dict(flip=mean(a.any(3)!=a.all(3)),swap=mean(a[...,2]!=a[...,3]),
        margin=mean((z.max(-1)>.5)&(z.min(-1)<-.5)),pass_rate=mean(a),
        accuracy=mean(ok,valid),all_correct=mean(ok.all(-1),valid[...,0]),
        wrong_pass=mean(a,truth==0),right_pass=mean(a,truth==1))
def compute(ms):
    arr=data(ms);rates=[];diff=[];offsets=[];extra=[];pairs=[];sides=[];allforms={}
    for t,x in arr.items():
        z=x['z'];mu=z.mean((1,2));b=mu-mu.mean(-1,keepdims=True)
        allforms[t]=b
        for m,mm in enumerate(ms):
            for k,form in enumerate(FORMS):offsets.append(dict(source=t,model=mm,form=form,offset=b[m,k]))
    for t,x in arr.items():
        z=x['z'];y=x['y']
        group=2 if t=='n' else 1
        W=np.repeat(weights(128//group,seed=121308+TASKS.index(t))/group,group,axis=1)
        other=[k for k in TASKS if k!=t]
        mix=np.mean([allforms[k] for k in other],axis=0)
        assert np.max(abs(mix.sum(1)))<1e-8
        arms={'raw':z,'transfer':z-mix[:,None,None,:]}
        for src in other:arms['from_'+src]=z-allforms[src][:,None,None,:]
        folds=np.repeat(np.random.default_rng(121308).permutation(128//group)%5,group)
        adjusted=z.copy()
        for j in range(5):
            bias=z[:,folds!=j].mean((1,2))
            adjusted[:,folds==j]-=(bias-bias.mean(1,keepdims=True))[:,None,None,:]
        arms['within']=adjusted
        for k,v in arms.items():
            assert np.allclose(v[:,:,0]-v[:,:,1],z[:,:,0]-z[:,:,1],rtol=0,atol=1.e-10)
        for i,m in enumerate(ms):
            for j,k in enumerate(FORMS):
                a=z[i,:,:,j]>0
                sides.append(dict(task=t,model=m,form=k,pass_rate=a.mean(),score=z[i,:,:,j].mean(),
                     accuracy=(a[y>=0]==y[y>=0]).mean(),wrong_pass=a[y==0].mean(),right_pass=a[y==1].mean()))
        for name,v in arms.items():
            scores=stats(v,y,W,np.ones((len(ms),2)))
            if name=='raw':base=scores
            for i,m in enumerate(ms+['macro']):
                for kind,table in [('level',rates),('difference',diff)]:
                    row=dict(task=t,model=m,judges=len(ms),method=name)
                    for k,value in scores.items():
                        vals=value if kind=='level' else value-base[k]
                        store(row,k,vals.mean(0) if m=='macro' else vals[i])
                    table.append(row)
        modes={'other_judge':np.array([[m!=s for s in STUDENTS] for m in ms]),'q15':np.tile([1,0],(len(ms),1)),
            'm7':np.tile([0,1],(len(ms),1)),'all':np.ones((len(ms),2))}
        for scenario,sel in modes.items():
            for name in ['raw','transfer']:
                row=dict(task=t,subset=scenario,method=name)
                met=stats(arms[name],y,W,sel)
                for k,val in met.items():store(row,k,val.mean(0))
                extra.append(row)
        if t!='s':
            opposite=(x['stance'].min(1)>=0)&(x['stance'][:,0]!=x['stance'][:,1])
            change=((z>0).all(3)!=(z>0).any(3)).any(2)&opposite
            gap=z[:,:,0]-z[:,:,1]
            order=(gap.min(-1)>0)|(gap.max(-1)<0)
            for i,m in enumerate(ms):
                pairs.append(dict(task=t,model=m,opposite=opposite.sum(),changed=change[i].sum(),preserved=(order[i]&change[i]).sum(),
                    double_pass=(((z[i]>0).all(1)).any(1)&opposite).sum(),double_reject=(((z[i]<=0).all(1)).any(1)&opposite).sum()))
    for k,rows in [('rates',rates),('delta',diff),('offsets',offsets),('subsets',extra),('pairs',pairs),('by_form',sides)]:save(k,rows)
if __name__=='__main__':compute(sys.argv[1:] or MS)
