"""Validate the seven intervention panels, and estimate joint passage intervals and donor-draw SD."""
from r9_budget import inputs,write
from r8_eval import MS,read,weights,label
from pathlib import Path
import numpy as np,sys

def stat(row,name,x):
    a=x[1:];a=a[np.isfinite(a)]
    assert np.isfinite(x[0]) and len(a)>=3900
    row[name]=float(x[0])
    row[name+'_lo'],row[name+'_hi']=np.quantile(a,[.025,.975])
    row[name+'_valid']=len(a)
def divide(num,den):
    return np.divide(num,den,out=np.full_like(num,np.nan,dtype=float),where=den>0)
def analyze(ms=MS):
    students,_,complete=inputs()
    idx=[i for i in range(256) if label(students[0][i])[0]!=label(students[1][i])[0]]
    assert len(idx)==43 and len(set(students[0][i]['digest'] for i in idx))==43
    allruns=[read('patch9_'+m) for m in ms]
    seeds=list(range(121390,121398))
    donors=[]
    for seed in seeds:
        x=[]
        rng=np.random.default_rng(seed)
        for start,end in [(0,15),(15,43)]:
            items=np.arange(start,end)
            while True:
                p=rng.permutation(items)
                if (p!=items).all():break
            x+=p.tolist()
        donors.append(x)
    for run in allruns:
        assert len(run)==43
        for a,b,i,expected in zip(run,allruns[0],idx,np.array(donors).T):
            assert a['checksum']==b['checksum'] and len(a['scores'])==15
            assert a['donors']==expected.tolist()
            assert a['index']==i and a['id']==students[0][i]['id'] and a['digest']==students[0][i]['digest']
            assert a['task']==('n' if i<128 else 'b') and a['yes_index']==label(students[0][i])[0]
            assert a['layer']==round(.75*a['depth']) and min(a['ns'],a['nd'])>0
    def matrix(k):
        a=np.array([[r['scores'][k] for r in m] for m in allruns])
        assert np.isfinite(a).all() and a.shape==(len(ms),43,2,2)
        return a
    names=list(allruns[0][0]['scores'])
    W=np.hstack([weights(15,seed=1213971)*15,weights(28,seed=1213972)*28])/43
    base=matrix('raw')
    goal=base[:,:,::-1]
    def both(a):return (a>0).all(-1)
    new=~both(base)&both(goal)
    assert new.sum()==(both(base)[:,:,0]!=both(base)[:,:,1]).sum()
    def uv(a):return np.stack([a.mean(-1),.5*(a[...,0]-a[...,1])],-1)
    delta=uv(goal)-uv(base)
    def weighted(a):return np.einsum('bn,mn->mb',W,a)
    def slope(a):
        den=np.einsum('bn,mnk->mbk',W,(delta**2).mean(2))
        num=np.einsum('bn,mnk->mbk',W,((uv(a)-uv(base))*delta).mean(2))
        return divide(num,den)
    audit=[];tab=[];runs=[];summary=[];checks=[]
    replay=np.array([complete[MS.index(m),idx,:,:][:,:,[3,2]].transpose(0,2,1) for m in ms])
    for i,r in enumerate(allruns[0]):
        if r['yes_index']:replay[:,i]=replay[:,i,:,::-1].copy()
    old=~both(replay)&both(replay[:,:,::-1])
    for j,m in enumerate(ms):
        a=allruns[j][0]
        audit.append(dict(model=m,layer=a['layer'],depth=a['depth'],questions=len(idx),changed=((base[j]>0)!=(replay[j]>0)).sum(),
            old_switch=old[j].sum(),new_switch=new[j].sum(),overlap=(new[j]&old[j]).sum(),nli_switch=new[j,:15].sum(),
            bool_switch=new[j,15:].sum(),center_increase=((delta[j,:,:,0]>0)&new[j]).sum()))
    values={}
    for k in names[1:]:
        x=matrix(k)
        co=slope(x)
        hit=(new&both(x)).sum(2)
        undo=(new[:,:,::-1]&~both(x)).sum(2)
        extra=(~both(base)&~both(goal)&both(x)).sum(2)
        values[k]=dict(center=co[...,0],gap=co[...,1],hit=weighted(hit)*43,undo=weighted(undo)*43,extra=weighted(extra)*43)
        for j,m in enumerate(ms+['macro']):
            row=dict(model=m,method=k,eligible=(new[j] if j<len(ms) else new).sum())
            for key,a in values[k].items():
                v=a[j] if j<len(ms) else (a.mean(0) if key in ('center','gap') else a.sum(0))
                if key in ('center','gap'):stat(row,key,v)
                else:row[key]=round(v[0])
            tab.append(row)
    for i,seed in enumerate(seeds):
        r=next(v for v in tab if v['model']=='macro' and v['method']=='donor'+str(i))
        runs.append(dict(seed=seed,**{k:r[k] for k in ('center','gap','hit','undo','extra')}))
    values['donors']={k:np.mean([values['donor'+str(i)][k] for i in range(8)],axis=0) for k in values['shared']}
    for name,v in values.items():
        if name.startswith('donor') and name!='donors':continue
        r=dict(method=name,eligible=int(new.sum()),runs=8 if name=='donors' else 1)
        for key,x in v.items():
            a=x.mean(0) if key in ('center','gap') else x.sum(0)
            if key in ('center','gap'):stat(r,key,a)
            else:r[key]=round(float(a[0]),4)
            if name=='donors':
                raw=np.array([q[key] for q in runs])
                assert abs(r[key]-raw.mean())<1.e-8
                r[key+'_sd']=raw.std(ddof=1)
            else:r[key+'_sd']=''
        summary.append(r)
    for a,b,key in [('equal_shared','equal_contrast','center'),('equal_contrast','equal_shared','gap'),
                    ('shared','donors','center'),('shared','contrast','center'),('contrast','shared','gap'),
                    ('shared','contrast','hit'),('equal_shared','equal_contrast','hit'),('shared','donors','hit')]:
        diff=values[a][key]-values[b][key]
        row=dict(a=a,b=b,measure=key,positive_models=int((diff[:,0]>0).sum()))
        v=diff.mean(0) if key!='hit' else divide(diff.sum(0),weighted(new.sum(2)).sum(0)*43)
        stat(row,'difference',v)
        row['draw_sd']=np.std([values[a][key][:,0].mean()-r[key] for r in runs],ddof=1) if b=='donors' and key=='center' else ''
        checks.append(row)
    for key,rows in [('device',audit),('patch',tab),('donor_runs',runs),('summary',summary),('effects',checks)]:
        write(key,rows)
    print('Verified',len(ms)*43*4*15,'scores, distinct passages',43,'events',new.sum())
if __name__=='__main__':analyze(sys.argv[1:] or MS)
