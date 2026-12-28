"""Round ten. Generate a passage audit, individual events, mechanism tables and resampling intervals.
No inference libraries are needed for replay. All A/B differences are computed before rounding.
"""
from pathlib import Path
from collections import Counter
import csv,json,sys
import numpy as np
from r8_eval import read,label,identity,MS,weights
OPS=['raw','shared','contrast','full','equal_shared','equal_contrast','half_shared','half_contrast',
     'minus_shared','minus_contrast','sham','rms_shared','rms_contrast']
GROUPS=['center','gap','either','joint','all']
def write(key,x):
    with Path('r10_'+key+'.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(x[0]));w.writeheader();w.writerows(x)
def interval(r,k,x):
    a=x[1:];a=a[np.isfinite(a)]
    q=np.quantile(a,[.0125,.025,.975,.9875]) if len(a) else [np.nan]*4
    r[k],r[k+'_lo'],r[k+'_hi'],r[k+'_adjlo'],r[k+'_adjhi'],r[k+'_draws']=x[0],q[1],q[2],q[0],q[3],len(a)
def rat(x,y):
    return np.divide(x,y,out=np.full_like(x,np.nan,dtype=float),where=y>0)
def student_audit():
    gen=[read('gen10_'+k) for k in ('q15','m7')]
    assert identity(gen[0])==identity(gen[1])
    assert len(gen[0])==len({r['digest'] for r in gen[0]})==1152
    prior=set()
    for key in ('patch6_q3_0_256','render6_q3_0_160','panel7_q3_0_448','gen8_q15'):
        prior.update(r['digest'] for r in read(key))
    assert not prior.intersection(r['digest'] for r in gen[0])
    assert Counter((r['task'],r['label']) for r in gen[0])=={('n',j):192 for j in range(3)}|{('b',j):288 for j in range(2)}
    entries=[];opposed=[]
    for i,(a,b) in enumerate(zip(*gen)):
        assert a['index']==b['index']==i and a['label']==b['label']
        assert a['y']==int(a['label']!=0)
        x,y=label(a)[0],label(b)[0]
        ok=sorted([x,y])==[0,1]
        if ok:opposed.append(i)
        entries.append(dict(index=i,id=a['id'],task=a['task'],digest=a['digest'],label=a['label'],y=a['y'],
           q15=x,m7=y,opposed=int(ok),q15_count=a['count'],m7_count=b['count'],cap=int(a['truncated'] or b['truncated'])))
    assert all(r['cap']==0 and min(r['q15'],r['m7'])>=0 for r in entries)
    assert Counter(entries[i]['task'] for i in opposed)=={'n':82,'b':122}
    return entries,opposed
def validate(ms,prefix='route10'):
    students,indices=student_audit()
    runs=[read(prefix+'_'+m) for m in ms]
    for run in runs:
        assert len(run)==204
        for q,r,base in zip(indices,run,runs[0]):
            a=students[q]
            assert all(a[k]==r[k] for k in ('index','task','id','digest','label','y'))
            assert r['yes_index']==a['q15'] and r['truncated']==bool(a['cap'])
            assert r['checksum']==base['checksum'] and list(r['scores'])==list(r['argmax'])==OPS
            assert r['replay'] and r['layer']==round(.75*r['depth']) and min(r['ns'],r['nd'])>0
    def matrix(f):
        return np.array([[[r[f][k] for r in run] for run in runs] for k in OPS])
    x,dec=matrix('scores'),matrix('argmax')
    assert x.shape==dec.shape==(len(OPS),len(ms),204,2,2) and np.isfinite(x).all() and np.isin(dec,[-1,0,1]).all()
    assert all((r['task']=='n')==(i<82) for i,r in enumerate(runs[0]))
    return students,indices,runs,x,dec
def analyze(ms=MS,save=True,prefix='route10'):
    students,indices,runs,x,dec=validate(ms,prefix)
    raw=x[0]
    def uv(z):return np.stack([z.mean(-1),.5*(z[...,0]-z[...,1])],-1)
    def both(z):return (z>0).all(-1)
    initial=uv(raw)
    target=initial[:,:,::-1]
    true=target-initial
    u0=initial[...,0];u1=target[...,0];w0=abs(initial[...,1]);w1=abs(target[...,1])
    switch=(~both(raw))&both(raw[:,:,::-1])
    assert np.array_equal(switch,(u0<=w0)&(u1>w1))
    assert np.max(switch.sum(-1))<=1
    center=u1>w0;gap=u0>w1
    groups=dict(center=switch&center&~gap,gap=switch&~center&gap,either=switch&center&gap,
                joint=switch&~center&~gap,all=switch)
    assert np.array_equal(sum(a.astype(int) for a in list(groups.values())[:4]),switch.astype(int))
    assert ((u1-u0)[groups['center']]>0).all() and ((w0-w1)[groups['gap']]>0).all()
    gold=np.array([r['y'] for r in runs[0]])
    stable=initial[...,1]*target[...,1]>0
    correct=stable&(initial[...,1]*(1-2*gold)[None,:,None]>0)
    assert (correct<=stable).all()
    hits={k:both(x[j]) for j,k in enumerate(OPS)}
    undo={k:~a[:,:,::-1] for k,a in hits.items()}
    agree=(dec[0]!=0).all((2,3))&((dec[0]>0)==(raw>0)).all((2,3))
    bootstrap=np.hstack([weights(82,seed=1213101)*82,weights(122,seed=1213102)*122])
    assert bootstrap.shape==(4001,204) and np.allclose(bootstrap.sum(1),204)
    def counts(mask):return bootstrap@mask.sum((0,2)).astype(float)
    eventrows=[];groupsummary=[];effects=[];dose=[];judges=[];slopes=[];continuous=[];audit=[]
    for i,j,k in zip(*np.where(switch)):
        r=runs[i][j];a=raw[i,j,k];b=raw[i,j,1-k]
        row=dict(model=ms[i],index=r['index'],task=r['task'],id=r['id'],digest=r['digest'],gold=r['y'],
            source=('last','first')[k],sY0=a[0],sN0=a[1],sY1=b[0],sN1=b[1],u0=u0[i,j,k],w0=w0[i,j,k],u1=u1[i,j,k],w1=w1[i,j,k],
            center_margin=u1[i,j,k]-w0[i,j,k],gap_margin=u0[i,j,k]-w1[i,j,k],stable=int(stable[i,j,k]),correct=int(correct[i,j,k]),
            group=next(g for g,v in groups.items() if v[i,j,k]))
        for op in OPS[1:]:row[op]=int(hits[op][i,j,k]);row['undo_'+op]=int(undo[op][i,j,k])
        eventrows.append(row)
    for g,q in groups.items():
        row=dict(group=g,n=int(q.sum()),passages=int(q.any((0,2)).sum()),stable=int((q&stable).sum()),gold=int((q&correct).sum()),
                 from_last=int(q[...,0].sum()),from_first=int(q[...,1].sum()),positive_center=int((q&(u0>0)).sum()))
        for op in OPS[1:]:
            row[op]=int((q&hits[op]).sum());row['undo_'+op]=int((q&undo[op]).sum())
        groupsummary.append(row)
        print(g,row['n'],row['stable'],row['shared'],row['contrast'],row['full'],row['rms_shared'],row['rms_contrast'])
        for i,m in enumerate(ms):
            judges.append(dict(model=m,group=g,n=q[i].sum(),stable=(q[i]&stable[i]).sum(),gold=(q[i]&correct[i]).sum(),
                         shared=(q[i]&hits['shared'][i]).sum(),contrast=(q[i]&hits['contrast'][i]).sum(),
                         full=(q[i]&hits['full'][i]).sum(),nli=q[i,:82].sum(),boolq=q[i,82:].sum()))
    tasks=np.arange(204)[None,:,None]<82
    keep=lambda m:np.array([i!=m for i in ms])[:,None,None]
    subsets={'all':True,'n':tasks,'b':~tasks,'stable':stable,'gold':correct,'positive':u0>0,'no_self':keep('m7'),
             'no_phi':keep('ph'),'no_self_phi':keep('m7')&keep('ph'),
             'margin':(abs(u0-w0)>.5)&(u1-w1>.5),'hard':(abs(u1-w0)>.5)&(abs(u0-w1)>.5),
             'argmax':agree[...,None],'last':np.array([True,False]),'first':np.array([False,True])}
    for m in ms:subsets['omit_'+m]=keep(m)
    def paired(name,prefix,keys,subset):
        avg=[]
        for group,a,b in [('center','shared','contrast'),('gap','contrast','shared')]:
            mask=groups[group]&subset
            n=counts(mask)
            match=mask&keys[prefix+a];other=mask&keys[prefix+b]
            diff=rat(counts(match)-counts(other),n)
            row=dict(sample=name,group=group,n=mask.sum(),matched=match.sum(),other=other.sum(),
                     only_matched=(match&~other).sum(),only_other=(other&~match).sum())
            interval(row,'adv',diff);effects.append(row);avg.append(diff)
        row=dict(sample=name,group='balanced',n='',matched='',other='',only_matched='',only_other='')
        interval(row,'adv',.5*(avg[0]+avg[1]));effects.append(row)
    for name,q in subsets.items():paired(name,'',hits,q)
    for arm in ['equal','half','minus','rms']:paired(arm,arm+'_',hits,True)
    paired('undo','',undo,True)
    paired('argmax_hit','',{k:(dec[j]==1).all(-1) for j,k in enumerate(OPS)},agree[...,None])
    for group,a in [('center','shared'),('gap','contrast'),('joint','full'),('either','full'),('all','full')]:
        q=groups[group];n=counts(q)
        for b in OPS[1:]:
            row=dict(group=group,op=a,comparator=b,n=int(n[0]),hit_a=int((q&hits[a]).sum()),hit_b=int((q&hits[b]).sum()))
            interval(row,'delta',rat(counts(q&hits[a])-counts(q&hits[b]),n));dose.append(row)
    # Each judge's through-origin slopes pool both directions. Generation tasks are resampled separately.
    def joint(v):return np.einsum('bn,mnc->mbc',bootstrap,v,optimize=True)
    den=joint(np.square(true).mean(2))
    slope={}
    for i,op in enumerate(OPS[1:],1):
        delta=uv(x[i])-initial
        coef=rat(joint((true*delta).mean(2)),den)
        assert np.isfinite(coef).all()
        slope[op]=coef
        for j,m in enumerate(ms+['macro']):
            t=coef[j] if j<len(ms) else coef.mean(0)
            row=dict(model=m,op=op)
            interval(row,'center',t[:,0]);interval(row,'gap',t[:,1])
            slopes.append(row)
    for p in ('','equal_','half_','rms_'):
        for k,ca,cb in [(0,'shared','contrast'),(1,'contrast','shared')]:
            delta=(slope[p+ca]-slope[p+cb])[...,k]
            row=dict(arm=p+'pair',target=['center','gap'][k],positive=int((delta[:,0]>0).sum()))
            interval(row,'adv',delta.mean(0));continuous.append(row)
    for j,m in enumerate(ms):
        q=switch[j]
        audit.append(dict(model=m,layer=runs[j][0]['layer'],depth=runs[j][0]['depth'],questions=len(runs[j]),
             baseline_flips=((raw[j,:,0]>0)!=(raw[j,:,1]>0)).sum(),
             invalid=(dec[0,j]==0).sum(),changed=((dec[0,j]!=0)&((dec[0,j]>0)!=(raw[j]>0))).sum(),
             any_both=both(raw[j]).any(1).sum(),always_both=both(raw[j]).all(1).sum(),switches=q.sum(),
             shared_extra=(~both(raw[j]).any(1)[:,None]&hits['shared'][j]).sum(),
             contrast_extra=(~both(raw[j]).any(1)[:,None]&hits['contrast'][j]).sum()))
    assert sum(x['any_both']-x['always_both'] for x in audit)==len(eventrows)
    print('scores',x.size,'passages',len(indices),'events',len(eventrows))
    if save:
        assert ms==MS
        for name,rows in [('students',students),('events',eventrows),('groups',groupsummary),('effects',effects),('dose',dose),
                          ('judges',judges),('slopes',slopes),('transfer',continuous),('audit',audit)]:
            write(('frame_' if prefix=='frame10' else '')+name,rows)
if __name__=='__main__':analyze(sys.argv[1:] or MS,len(sys.argv)==1)
