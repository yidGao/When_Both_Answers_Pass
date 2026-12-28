"""Post-hoc calibration with held-out passage folds. Estimates condition on cross-fit predictions."""
import sys
from r7_analysis import np,load,effect,save,get,MS

def run(phase,ms):
    report=[];changes=[];bounds=[];budget=[]
    for task in ('n' if phase=='natural7' else 'nb'):
        d,y,W=load(phase,ms,task)
        if phase=='natural7':keys=['plain','answer','source_first','source_last']
        else:keys=[f'{s}_{k}_{p}' for s in ('short','ground') for k in (('fields','prose') if phase=='render6' else ('11','00')) for p in ('end','front')]
        z=np.stack([get(d,k) for k in keys],axis=2)
        m,n,f,_=z.shape
        truth=(np.arange(2)==y[:,None])[None,:,None,:]
        v=z[...,0]-z[...,1]
        def metrics(a):
            hit=a>0
            delta=a[...,0]-a[...,1]
            return dict(unstable=(hit.all(2)!=hit.any(2)).any(-1)*1.,
                        single=(hit.all(2)!=hit.any(2)).mean(-1),
                        accuracy=(hit==truth).mean((2,3)),
                        all_correct=(hit==truth).all((2,3))*1.,
                        wrong=(hit&~truth).sum(-1).mean(-1),
                        accept=hit.all(-1).mean(-1),reject=(~hit).all(-1).mean(-1),
                        reorder=(np.sign(v)!=np.sign(delta)).mean(-1),
                        rank=((np.sign(delta)*(1-2*y)[None,:,None]+1)/2).mean(-1))
        raw=metrics(z)
        # This stronger order check compares every pair of layouts independently.
        pos=z[...,0];neg=z[...,1]
        separate=(pos.min(-1)>neg.max(-1))|(neg.min(-1)>pos.max(-1))
        diff=v/2;u=z.mean(-1)
        uonly=np.stack([u+diff.mean(-1,keepdims=True),u-diff.mean(-1,keepdims=True)],-1)
        vonly=np.stack([u.mean(-1,keepdims=True)+diff,u.mean(-1,keepdims=True)-diff],-1)
        effect(bounds,ms,W,task,'envelope',dict(disjoint=separate*1.,changed=raw['unstable'],
            disjoint_changed=separate*raw['unstable'],u_sufficient=metrics(uonly)['unstable']*raw['unstable'],
            v_sufficient=metrics(vonly)['unstable']*raw['unstable']))
        pair=2 if phase=='panel7' and task=='n' else 1
        G=n//pair
        folds=np.repeat(np.random.default_rng(12120713).permutation(G)%5,pair)
        for j in range(5):
            assert not {r['digest'] for r,k in zip(d[0],folds) if k==j}&{r['digest'] for r,k in zip(d[0],folds) if k!=j}
        off=np.zeros_like(z)
        for j in range(5):
            ref=z[:,folds!=j].mean(1,keepdims=True)
            off[:,folds==j]=ref-ref.mean(2,keepdims=True)
        mean=off.mean(-1,keepdims=True)
        arms={'raw':0*off,'shared':mean}
        if phase!='natural7':
            arms.update(contrast=off-mean,per_stance=off)
        if phase=='panel7':
            for domain in ('n','b'):
                old,_,_=load('render6',ms,domain)
                assert not set(x['digest'] for x in old[0])&set(x['digest'] for x in d[0])
                src=np.stack([get(old,k.replace('11','fields').replace('00','prose')) for k in keys],2)
                avg=src.mean((1,3),keepdims=True)
                arms['frozen' if task==domain else 'cross_task']=avg-avg.mean(2,keepdims=True)
        for name,offset in arms.items():
            x=metrics(z-offset)
            if name in ('shared','frozen','cross_task'):assert np.max(x['reorder'])==0
            effect(report,ms,W,task,name,x)
            effect(changes,ms,W,task,name,{k:x[k]-raw[k] for k in x})
        # Vary the calibration budget within the training folds, 32 fixed random orders.
        train=z.mean(-1).reshape(m,G,pair,f).mean(2)
        rng=np.random.default_rng(120713)
        for size in [1,4,8,16,32,64]:
            vals=[]
            for _ in range(32):
                offset=np.empty((m,n,f,1))
                for j in range(5):
                    ix=rng.permutation(np.flatnonzero(folds[::pair]!=j))[:size]
                    assert len(ix)==size
                    a=train[:,ix].mean(1)
                    offset[:,folds==j]=(a-a.mean(1,keepdims=True))[:,None,:,None]
                vals.append(metrics(z-offset))
            effect(budget,ms,W,task,str(size),{k:np.mean([v[k] for v in vals],axis=0) for k in raw})
    for k,x in [('fit',report),('changes',changes),('bounds',bounds),('budget',budget)]:save(phase+'_'+k,x)
if __name__=='__main__':run(sys.argv[1],sys.argv[2:] or MS)
