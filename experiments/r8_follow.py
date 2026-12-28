"""Substitute the extended completions and their scores without changing any primary results."""
from r8_eval import *
def check(z):
    return ((z.max(-1)>0)&(z.min(-1)<=0)).astype(float)
def events(z,stance,allowed,labels):
    opp=(stance[:,0]!=stance[:,1])&allowed
    flip=(check(z)>0).any(2)&opp[None,:]
    d=z[:,:,0]-z[:,:,1]
    preserve=((d.min(-1)>0)|(d.max(-1)<0))&flip
    accepted=(z>0).all(2)
    both=accepted.any(-1)&opp[None,:]
    switch=both&(~accepted.all(-1))
    assert not (switch&~flip).any()
    higher=(d*(2*labels[None,:,0,None]-1)>0).all(-1)
    return {'opposite':np.broadcast_to(opp,flip.shape),'flip':flip,'preserved':preserve,'double_pass':both,
            'correct_above':flip&higher,'always_both':both&~switch,'both_switch':switch,
            'both_kept':switch&preserve,'both_correct_above':switch&higher}
def main():
    A=data(MS)
    assert all(read(k)[0]['device']=='cuda' for k in panel(MS))
    assert len(A)==3
    gens=[read('gen8_'+s) for s in STUDENTS]
    changes={};out=[];detail=[];pairs=[];ag=[]
    for j,s in enumerate(STUDENTS):
        updates=read('extend8_'+s)
        expected=[i for i,g in enumerate(gens[j]) if g['truncated']]
        assert [x['index'] for x in updates]==expected
        for x in updates:
            i=x['index'];g=gens[j][i]
            assert x['text'].startswith(g['text'])
            assert (x['task'],x['id'],x['digest'],x['y'])==(g['task'],g['id'],g['digest'],g['y'])
            assert label(x)==label(g)
            changes[s,i]=x
        for t in TASKS[:2]:
            a=[x for x in updates if x['task']==t]
            detail.append(dict(task=t,student=s,n=len(a),same_text=sum(x['same_text'] for x in a),
                tokens54=sum(x['prefix_length']==54 for x in a),still_capped=sum(x['truncated'] for x in a),
                increased=sum(x['extra']>0 for x in a),mean_added=np.mean([x['extra'] for x in a])))
    assert len(changes)==214
    Z={t:x['z'].copy() for t,x in A.items()}
    for i,m in enumerate(MS):
        extra=read('extra8_'+m)
        assert len(extra)==len(changes) and set((x['student'],x['index']) for x in extra)==set(changes)
        for x in extra:
            s=x['student'];u=changes[s,x['index']]
            t=x['task'];idx=x['index']%128
            assert x['device']=='cuda' and x['digest']==u['digest'] and x['id']==u['id'] and t==u['task']
            assert set(x['scores'])==set(FORMS)
            Z[t][i,idx,STUDENTS.index(s)]=[x['scores'][f][0] for f in FORMS]
    assert all(np.isfinite(z).all() for z in Z.values())
    for ti,t in enumerate(TASKS):
        y=A[t]['y'];g=2 if t=='n' else 1
        W=np.repeat(weights(128//g,seed=121308+ti)/g,g,axis=1)
        orig=np.array([[not r['truncated'] for r in student] for student in A[t]['gen']]).T
        sel=np.ones((len(MS),2))
        def metric(src):
            z=src[t];other=[k for k in TASKS if k!=t]
            bias=np.mean([src[k].mean((1,2)) for k in other],axis=0)
            bias-=bias.mean(-1,keepdims=True)
            within=z.copy()
            folds=np.repeat(np.random.default_rng(121308).permutation(128//g)%5,g)
            for j in range(5):
                b=z[:,folds!=j].mean((1,2))
                within[:,folds==j]-=(b-b.mean(1,keepdims=True))[:,None,None,:]
            return {k:stats(v,y,W,sel) for k,v in [('raw',z),('transfer',z-bias[:,None,None,:]),('within',within)]}
        raw=metric({k:x['z'] for k,x in A.items()});refit=metric(Z)
        for method,mt in refit.items():
            r=dict(task=t,method=method)
            for key,v in mt.items():
                store(r,key,v.mean(0))
                store(r,'delta_'+key,(v-raw[method][key]).mean(0))
                store(r,'vs_raw_'+key,(v-refit['raw'][key]).mean(0))
            out.append(r)
        if t=='s':continue
        for label_,z,allowed in [('original',A[t]['z'],np.ones(128,bool)),('both_finished',A[t]['z'],orig.all(1)),('extended',Z[t],np.ones(128,bool))]:
            e=events(z,A[t]['stance'],allowed,A[t]['y'])
            for i,m in enumerate(MS):pairs.append(dict(task=t,scenario=label_,model=m,**{k:int(v[i].sum()) for k,v in e.items()}))
            ag.append((label_,{k:np.einsum('wn,n->w',W,v.sum(0))*128 for k,v in e.items()}))
    summary=[]
    for label_ in ('original','both_finished','extended'):
        a,b=[s for k,s in ag if k==label_]
        counts={k:a[k]+b[k] for k in a}
        r=dict(scenario=label_,**{k:round(x[0]) for k,x in counts.items()})
        for key,num,den in [('pass_rate','double_pass','opposite'),('flip_rate','flip','opposite'),('preserved_rate','preserved','flip'),
                            ('both_order','both_kept','both_switch'),('both_right','both_correct_above','both_switch')]:
            store(r,key,ratio(counts[num],counts[den]))
        summary.append(r)
    save('follow',out);save('lengths',detail);save('opposing',pairs);save('opposing_macro',summary)
if __name__=='__main__':main()
