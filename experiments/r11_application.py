"""Downstream use of fixed, label-free offsets fitted on round 10.
The held-out panel in round 11 includes all opposed pairs.
"""
import numpy as np
from r11_analyze import MS, read, weights, interval, write, questions
def bootstrap(n,seed):
    s=np.rint(weights(n,seed)*n)
    assert (s.sum(1)==n).all()
    return s
def run(ms=MS,save=True):
    _,qs=questions()
    models=np.array(ms)
    panels=[[read(name+'_'+m) for m in ms] for name in ['route10','route11']]
    for runs in panels:
        ids=[[r['digest'] for r in run] for run in runs]
        assert all(a==ids[0] for a in ids)
    assert not set(r['digest'] for r in panels[0][0])&{r['digest'] for r in qs}
    assert [r['digest'] for r in panels[1][0]]==[r['digest'] for r in qs]
    train,raw=[np.array([[r['scores']['raw'] for r in run] for run in sets]) for sets in panels]
    assert train.shape==(len(ms),204,2,2) and raw.shape==(len(ms),381,2,2)
    y=np.array([q['y'] for q in qs])
    mask=np.arange(2)==y[:,None]
    idx=np.arange(len(qs))>=149
    assert all((r['task']=='n')==(i<82) for i,r in enumerate(panels[0][0]))
    train_diff=(train[:,:,0].mean(-1)-train[:,:,1].mean(-1))*.5
    test_w=np.hstack([bootstrap(149,1213111),bootstrap(232,1213112)])
    fit_n=bootstrap(82,1213113)@train_diff[:,:82].T/82
    fit_b=bootstrap(122,1213114)@train_diff[:,82:].T/122
    offsets=[];entries=[];detail=[]
    def performance(x):
        correct=((x>0)==mask[:,None,:])
        both=(x>0).all(-1)
        return dict(switch=both[...,0]!=both[...,1],flip=((x[...,0,:]>0)!=(x[...,1,:]>0)).any(-1),
            correct=correct.mean((-1,-2)),perfect=correct.all((-1,-2)),both=both.mean(-1),none=(x<=0).all(-1).mean(-1))
    prop=performance(raw)
    both=(raw>0).all(-1)
    for mode in ['same','cross','pooled']:
        if mode=='pooled':fn=fb=(82*fit_n+122*fit_b)/204
        elif mode=='cross':fn,fb=fit_b,fit_n
        else:fn,fb=fit_n,fit_b
        adjust=np.where(idx,fb[0,:,None],fn[0,:,None])
        cal=raw-adjust[:,:,None,None]*np.array([1.,-1.])[None,None,:,None]
        assert np.allclose(np.diff(raw,axis=-1),np.diff(cal,axis=-1))
        result=performance(cal)
        for i,m in enumerate(ms):offsets.append(dict(mode=mode,model=m,source_last_n=fn[0,i],source_last_b=fb[0,i]))
        for key,task,keep in [('all',True,True),('n',~idx,True),('b',idx,True),('no_phi',True,models!='ph')]+[(m,True,models==m) for m in ms]:
            sub=np.broadcast_to(task,(len(qs),))
            sel=np.broadcast_to(keep,(len(ms),))
            w=test_w[:,sub]/sub.sum()
            for metric,q in prop.items():
                r=result[metric]
                hi,lo=[v[sel][:,sub] for v in (q,r)]
                delta=(lo*1.-hi).mean(0)
                rec=dict(mode=mode,sample=key,metric=metric,n=hi.size,before=hi.mean(),after=lo.mean(),
                    removed=int((hi>lo).sum()),added=int((lo>hi).sum()))
                interval(rec,'delta',np.einsum('ij,j->i',w,delta))
                entries.append(rec)
        u=raw.mean(-1);w=np.abs(raw[...,0]-raw[...,1])/2
        for g,name in enumerate(('joint','center','gap','either')):
            # Carry the original and final order of each switch through to the calibrated scores.
            for scope,keep in [('all',np.ones(len(ms),bool)),('no_phi',models!='ph')]:
                c=(u[:,:,::-1]>w);d=(u>w[:,:,::-1])
                ok=(~both)&both[:,:,::-1]&(c.astype(int)+2*d==g)&keep[:,None,None]
                after=(cal>0).all(-1)
                rem=(ok&(after==after[:,:,::-1]))
                detail.append(dict(mode=mode,sample=scope,group=name,n=ok.sum(),removed=rem.sum(),
                    always_now=(rem&after).sum(),never_now=(rem&~after).sum(),direction_flips=(ok&after&~after[:,:,::-1]).sum()))
    # Jointly refit and evaluate the within-task offset in each bootstrap sample.
    # Work in small chunks so that the full run uses < 300 MB.
    rep={k:[] for k in prop}
    for l in range(0,len(fit_n),32):
        a=slice(l,l+32)
        adj=np.where(idx,fit_b[a,:,None],fit_n[a,:,None])
        vals=performance(raw[None]-adj[...,None,None]*np.array([1.,-1.])[None,None,None,:,None])
        for key,v0 in prop.items():
            rep[key].extend(np.einsum('ij,ij->i',test_w[a],(vals[key]*1.-v0).mean(1))/381)
    refit=[]
    for k,z in rep.items():
        rec=dict(metric=k)
        interval(rec,'delta',np.asarray(z))
        match=next(r for r in entries if r['mode']=='same' and r['sample']=='all' and r['metric']==k)
        assert abs(rec['delta']-match['delta'])<1e-9
        refit.append(rec)
        if k in ['switch','correct','flip','perfect']:
            print(k,match['removed'],match['added'],[round(100*v,3) for v in (match['before'],match['after'],match['delta'],match['delta_lo'],match['delta_hi'],rec['delta_lo'],rec['delta_hi'])])
    if save:
        assert list(ms)==MS
        for n,x in [('offsets',offsets),('downstream',entries),('cal_groups',detail),('refit',refit)]:write(n,x)
    return entries,detail
if __name__=='__main__':run()
