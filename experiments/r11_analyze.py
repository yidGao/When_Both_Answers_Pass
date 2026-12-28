"""Rebuild the round 11 passage, intervention, harm, and crossed-control tables.
Only Python and NumPy are needed to rerun from the saved logits differences.
"""
from collections import Counter
from pathlib import Path
import csv, re, json
import numpy as np
from r8_eval import MS, read, identity, weights
from r10_analyze import interval,rat
DEPTHS={'mid':.5,'main':.75,'late':.875}
CONDS=[d+'_'+k for d in DEPTHS for k in ('shared','contrast','full')]
OPS=['raw']+CONDS+[z+k for z in ('pos_','neg_') for k in ('ss','cc','cs','sc')]+['donor_s','donor_c']
GROUPS=['joint','center','gap','either']
def write(k,rows):
    with open('r11_'+k+'.csv','w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
def stance(text):
    s=re.match(r'^[\s*_~\x60"\'\-]*(yes|no)\b',text,re.I)
    return int(s[1].lower()=='no') if s else -1
def questions():
    a,b=[read('gen11_'+k) for k in ('q15','m7')]
    assert identity(a)==identity(b)
    assert len(a)==len({r['digest'] for r in a})==2304
    assert Counter((r['task'],r['label']) for r in a)=={('n',i):384 for i in range(3)}|{('b',i):576 for i in range(2)}
    past=set()
    for name in ['patch6_q3_0_256','render6_q3_0_160','panel7_q3_0_448','gen8_q15','gen10_q15']:
        past.update(r['digest'] for r in read(name))
    assert not past.intersection(r['digest'] for r in a)
    cases=[]; audit=[]
    for i,(x,y) in enumerate(zip(a,b)):
        assert i==x['index']==y['index'] and x['y']==int(x['label']!=0)
        u,v=stance(x['text']),stance(y['text'])
        assert min(u,v)>=0 and not (x['truncated'] or y['truncated'])
        r=dict(index=i,task=x['task'],id=x['id'],digest=x['digest'],label=x['label'],y=x['y'],
               q15=u,m7=v,q15_count=x['count'],m7_count=y['count'],opposed=int(u!=v))
        audit.append(r)
        if u!=v:cases.append(r)
    assert Counter(r['task'] for r in cases)=={'n':149,'b':232}
    assert all((r['task']=='n')==(i<149) for i,r in enumerate(cases))
    return audit,cases
def load(ms):
    audit,qs=questions()
    N=len(qs)
    runs=[read('route11_'+k) for k in ms]
    need={r['index'] for r in qs}
    for run in runs:
        assert len(run)==N
        for i,(q,r) in enumerate(zip(qs,run)):
            assert all(q[k]==r[k] for k in ('index','task','id','digest','label','y'))
            assert q['q15']==r['yes_index'] and not r['truncated']
            assert r['replay'] and r['checksum']==runs[0][i]['checksum'] and r['donor'] in need-{q['index']}
            assert r['layers']=={d:round(f*r['depth']) for d,f in DEPTHS.items()}
            assert list(r['scores'])==list(r['argmax'])==OPS
            assert min(sum(r['norms'].values(),[]))>0
    def cube(field):
        a=np.asarray([[[r[field][k] for r in run] for run in runs] for k in OPS])
        assert a.shape==(20,len(ms),N,2,2) and np.isfinite(a).all()
        v=dict(zip(OPS,a))
        for s,t in [('ss','sc'),('cc','cs')]:
            for f,g in [('pos_','neg_'),('neg_','pos_')]:
                assert np.array_equal(v[f+s][...,0],v[f+t][...,0])
                assert np.array_equal(v[f+s][...,1],v[g+t][...,1])
        return v
    x,labels=cube('scores'),cube('argmax')
    assert all(np.isin(v,[-1,0,1]).all() for v in labels.values())
    return audit,qs,runs,x,labels
def analysis(ms=MS,save=True):
    audit,qs,runs,x,labels=load(ms)
    out={}
    out['students']=audit
    raw=x['raw']
    both=(raw>0).all(-1)
    end=both.sum(-1)
    mi,qi=np.where(end==1)
    b=both[mi,qi,1].astype(int); a=1-b
    E=len(qi)
    take=lambda arr,which:arr[mi,qi,which]
    lo,hi=take(raw,a),take(raw,b)
    assert (lo.min(-1)<=0).all() and (hi.min(-1)>0).all()
    uv=lambda z:np.stack((z.mean(-1),(z[...,0]-z[...,1])*.5),axis=-1)
    u,v=uv(lo).T; t,f=uv(hi).T
    w=np.abs(v); z=np.abs(f)
    test_s=t>w;test_c=u>z
    grp=test_s.astype(int)+2*test_c
    assert np.allclose(hi.min(-1)-lo.min(-1),t-u+w-z)
    assert np.array_equal(t-u > -lo.min(-1),test_s)
    assert np.array_equal(w-z > -lo.min(-1),test_c)
    gold=np.array([r['y'] for r in qs])[qi]
    eq=np.arange(2)==gold[:,None]
    def success(dec):
        return (dec==eq).all(-1)
    good=success(lo>0)
    stable=v*f>0
    judge=np.array(ms)[mi]
    agree=((labels['raw']!=0)&((labels['raw']>0)==(raw>0))).all((-1,-2))[mi,qi]
    one=(grp==1)|(grp==2)
    which=grp==1
    rows=[]
    for i in range(E):
        r=qs[qi[i]]
        row=dict(model=ms[mi[i]],index=r['index'],task=r['task'],id=r['id'],digest=r['digest'],gold=r['y'],
                 source=['last','first'][a[i]],sY0=lo[i,0],sN0=lo[i,1],sY1=hi[i,0],sN1=hi[i,1],
                 center_rise=t[i]-u[i],half_gap_shrink=w[i]-z[i],deficit=-min(lo[i]),stable=int(stable[i]),
                 gold_only_before=int(good[i]),group=GROUPS[grp[i]],argmax=int(agree[i]))
        for k,arr in x.items():
            y0,y1=arr[mi[i],qi[i],a[i]],arr[mi[i],qi[i],b[i]]
            row[k+'_forward']=int(y0.min()>0)
            # 0 reject both, 1 gold only, 2 wrong only, 3 accept both.
            row[k+'_back']=int(y1[gold[i]]>0)+2*int(y1[1-gold[i]]>0)
        rows.append(row)
    out['events']=rows
    full=np.ones(E,bool)
    def metrics(arrs):
        ret={}
        for op,arr in arrs.items():
            aa,bb=take(arr,a)>0,take(arr,b)>0
            ret[op]=dict(forward=aa.all(-1),undo=~bb.all(-1),restore=success(bb),both=bb.all(-1),
                         wrong=success(~bb),neither=~bb.any(-1),loss=~(bb&eq).any(-1),
                         same=(bb==(lo>0)).all(-1))
        return {m:{op:r[m] for op,r in ret.items()} for m in ret['raw']}
    native=metrics(x);arg=metrics(labels)
    def breakdown(k,d,mask):
        s,c,h=[d[p] for p in k]
        return dict(s=int(s[mask].sum()),c=int(c[mask].sum()),full=int(h[mask].sum()),
                    both=int((s&c&mask).sum()),neither=int((~s&~c&mask).sum()))
    groups=[];judges=[]
    for j,m in [(-1,'all')]+list(enumerate(ms)):
        mm=full if j<0 else mi==j
        ends=end if j<0 else end[j]
        judges.append(dict(model=m,never=int((ends==0).sum()),always=int((ends==2).sum()),
            switches=int(mm.sum()),passages=len(set(qi[mm])),stable=int((mm&stable).sum()),gold=int((mm&good).sum()),
            rise_narrow=int((mm&(t>u)&(w>z)).sum()),primary=int((mm&one).sum()),clean=int((mm&one&good).sum()),
            depth=runs[j][0]['depth'] if j>=0 else '',layers='/'.join(str(v) for v in runs[j][0]['layers'].values()) if j>=0 else ''))
        for g,name in [(-1,'all')]+list(enumerate(GROUPS)):
            mask=mm&(grp==g) if g>=0 else mm
            for depth in DEPTHS:
                keys=[depth+'_'+q for q in ('shared','contrast','full')]
                for label in ['forward','undo','restore','same','loss']:
                    keep=mask&good if label in ['restore','loss'] else mask
                    groups.append(dict(judge=m,group=name,depth=depth,outcome=label,n=int(keep.sum()),passages=len(set(qi[keep])),
                              **breakdown(keys,native[label],keep)))
    out['groups']=groups;out['judges']=judges
    W=np.hstack([weights(149,1213111)*149,weights(232,1213112)*232])
    W=np.rint(W).astype(float)
    assert W.shape==(4001,len(qs)) and (W.sum(1)==381).all() and (W[0]==1).all()
    V=W[:,qi]
    def counts(q):return np.einsum('ij,j->i',V,np.asarray(q,float),optimize=False)
    def choice(d,yes,no):return np.where(which,d[yes],d[no])
    def pair(d,comp):
        if comp in DEPTHS:
            l,r=comp+'_shared',comp+'_contrast'
            return choice(d,l,r),choice(d,r,l)
        pick=choice(d,'main_shared','main_contrast')
        if comp in ('shared','contrast','full'):return pick,d['main_'+comp]
        equal=choice(d,'pos_ss','pos_cc')
        if comp=='equal':return equal,choice(d,'pos_cc','pos_ss')
        if comp=='donor':return equal,choice(d,'donor_s','donor_c')
        if comp=='reverse_sign':return equal,choice(d,'neg_ss','neg_cc')
        a1=choice(d,'pos_cs','pos_sc');a2=choice(d,'neg_cs','neg_sc')
        if comp=='cross_mean':return equal,(a1*1.+a2)*.5
        if comp=='cross_any':return equal,a1|a2
        if comp=='cross_symmetric':return equal|choice(d,'neg_ss','neg_cc'),a1|a2
        raise KeyError(comp)
    subsets=dict(all=full,n=qi<149,b=qi>=149,no_phi=judge!='ph',no_self=judge!='m7',
        no_phi_self=(judge!='ph')&(judge!='m7'),stable=stable,clear=(lo.min(-1)<-.5)&(hi.min(-1)>.5),
        substitutions=(abs(t-w)>.5)&(abs(u-z)>.5),argmax=agree)
    res=[];cost=[]
    for name,sel in subsets.items():
        panel=arg if name=='argmax' else native
        for target in ['undo','restore','forward','loss','same','restore_all']:
            if name!='all' and target not in ('undo','restore','forward'):continue
            d=panel['restore' if target=='restore_all' else target]
            keep=sel&one
            if target in ('restore','loss'):keep=keep&good
            comps=['main']
            if name=='all':
                comps+=['mid','late','equal','donor','cross_mean','cross_any','cross_symmetric','reverse_sign','shared','contrast','full']
            for comp in comps:
                p,o=pair(d,comp)
                vs=[]
                for g,k in [(1,'center'),(2,'gap'),(-1,'pooled'),(-2,'balanced')]:
                    sub=keep&(grp==g) if g>0 else keep
                    rr=dict(sample=name,outcome=target,comparison=comp,group=k,n=int(sub.sum()),passages=len(set(qi[sub])),
                        pick=float(p[sub].sum()) if g!=-2 else '',other=float(o[sub].sum()) if g!=-2 else '',
                        pick_only=int((sub&(p>o)).sum()) if g!=-2 else '',other_only=int((sub&(o>p)).sum()) if g!=-2 else '')
                    if g==-2:
                        diff=(vs[0]+vs[1])/2.
                    else:
                        diff=rat(counts(sub*(p.astype(float)-o)),counts(sub))
                        vs.append(diff)
                    interval(rr,'adv',diff)
                    res.append(rr)
    for pop,mask in [('exclusive',one),('clean',one&good),('other',one&~good)]:
        for g,sub in [('center',mask&which),('gap',mask&~which),('all',mask)]:
            for comp in ['mid','main','late','equal','donor','full']:
                for arm in [0,1]:
                    rec=dict(sample=pop,group=g,comparison=comp,arm=('pick','other')[arm],n=sub.sum())
                    for label,d in native.items():rec[label]=int((pair(d,comp)[arm]&sub).sum())
                    assert rec['n']==rec['restore']+rec['both']+rec['wrong']+rec['neither']
                    assert rec['loss']==rec['wrong']+rec['neither']
                    cost.append(rec)
    out['effects']=res;out['cost']=cost
    # Exploratory paired depth contrasts. Recompute the two rate differences
    # within each draw, using the same passages, judges and grouping at all depths.
    depth_rows=[]
    for outcome in ['undo','restore','forward']:
        panel=native[outcome]
        mask=one&good if outcome=='restore' else one
        curves={}
        for d in DEPTHS:
            p,o=pair(panel,d)
            rates=[rat(counts((mask&(grp==g))*(p*1.-o)),counts(mask&(grp==g))) for g in (1,2)]
            curves[d]=(rates[0]+rates[1])*.5
        for high,low in [('main','mid'),('late','main'),('late','mid')]:
            rr=dict(outcome=outcome,first=high,second=low,n=mask.sum(),
                    full_first=(mask&panel[high+'_full']).sum(),full_second=(mask&panel[low+'_full']).sum())
            interval(rr,'change',curves[high]-curves[low])
            depth_rows.append(rr)
    out['depth']=depth_rows
    # Independent questions supply paired measurements of the signed responses.
    # At fixed vector, switching the sign on N exchanges the two central differences.
    signed={k:.5*(x['pos_'+k]-x['neg_'+k]) for k in ('ss','cc','sc','cs')}
    cont=[]
    for left,right in [('ss','sc'),('cs','cc')]:
        pl,pr=uv(signed[left]),uv(signed[right])
        assert np.allclose(pl,pr[...,::-1])
        for i,m in [(-1,'all')]+list(enumerate(ms)):
            zz=pl if i<0 else pl[i:i+1]
            shared,gap=[abs(zz[...,k]).mean((0,2)) for k in range(2)]
            record=dict(model=m,vector=left[0],n=len(qs),u=shared.mean(),v=gap.mean())
            interval(record,'delta',np.einsum('ij,j->i',W,shared-gap)/len(qs))
            cont.append(record)
    out['signed']=cont
    joint=[]
    for depth in DEPTHS:
        for way in ['forward','undo']:
            r=native[way]
            p=(test_s,test_c) if way=='forward' else (~test_c,~test_s)
            sp,cp=(r[depth+'_'+k] for k in ['shared','contrast'])
            match=(p[0]==sp)&(p[1]==cp)
            for name,cond in [('all',full),('exclusive',one),('rest',~one),('no_phi',judge!='ph')]:
                rec=dict(depth=depth,outcome=way,sample=name,n=cond.sum(),matches=(match&cond).sum())
                interval(rec,'rate',rat(counts(match&cond),counts(cond)))
                joint.append(rec)
    out['joint']=joint
    # Full-population check: effects of the prespecified choice in every cell with
    # exactly one positive test, including both original positions outside switches.
    allrows=[]
    for direction in [0,1]:
        aa=raw[:,:,direction]; bb=raw[:,:,1-direction]
        c0,h0=uv(aa).transpose(2,0,1);c1,h1=uv(bb).transpose(2,0,1)
        choose_s=(c1>abs(h0));choose_c=(c0>abs(h1))
        sel=(choose_s!=choose_c)
        S=x['main_shared'][:,:,1-direction];C=x['main_contrast'][:,:,1-direction]
        dec=(bb>0).all(-1)
        right=np.array([q['y'] for q in qs])
        truth=(np.arange(2)==right[:,None])
        for cell,mask in [('all',sel),('both_positions',sel&dec&(aa>0).all(-1)),('switch',sel&dec&~(aa>0).all(-1))]:
            for pick,y in [('choice',np.where(choose_s[...,None],S,C)),('other',np.where(choose_s[...,None],C,S))]:
                allrows.append(dict(direction=direction,sample=cell,action=pick,n=mask.sum(),before=(mask&dec).sum(),
                 after=(mask&(y>0).all(-1)).sum(),correct_before=(mask&((bb>0)==truth).all(-1)).sum(),
                 correct_after=(mask&((y>0)==truth).all(-1)).sum()))
    out['outside']=allrows
    assert sum(r['n'] for r in allrows if r['sample']=='switch' and r['action']=='choice')==int(one.sum())
    print(len(ms),'judges',len(qs),'passages',len(OPS)*len(ms)*len(qs)*4,'scores',judges[0])
    for r in res:
        if r['sample']=='all' and r['outcome'] in ['undo','restore','forward'] and r['comparison']=='main' and r['group']!='pooled':
            print(r['outcome'],r['group'],r['n'],r['pick'],r['other'],np.round([r['adv'],r['adv_lo'],r['adv_hi']],4))
    if save:
        assert list(ms)==MS
        for k,v in out.items():write(k,v)
    return out
if __name__=='__main__':analysis()
