"""Score accuracy of local projections and selective residual additions."""
from r12_analyze import *
from r11_analyze import DEPTHS
PARTS=['early','attn','ff','omit_attn','omit_ff']
def lin_panel(ms=MS,save=True,flows=True):
    base=readpanel('route11_',ms)
    orig=readpanel('linear12_',ms)
    measures=readpanel('exact12_',ms)
    for src,tgt in zip(orig,measures):
        for a,b in zip(src,tgt):
            assert b['layer_error']==b['readout_error']==0
            if not a['layer_error'] and not a['readout_error']:assert a==b
            assert all(a[k]==b[k] for k in ('index','digest','checksum','norms','batch','closure'))
            assert all(b['scores'][k]==v for k,v in a['scores'].items() if not k.startswith(('mean_','local_')))
    x=arrays(base);v=arrays(measures)
    assert np.array_equal(x['raw'],v['raw'])
    p=Panel(ms,base,x['raw'],['n','b'])
    if len(ms)==7:assert (len(p.i),p.one.sum(),(p.good&p.one).sum())==(312,123,66)
    assert np.allclose(v['local_full']-v['raw'],v['local_native_s']+v['local_native_c']-2*v['raw'],atol=1e-4,rtol=2.e-5)
    diag=[]
    for m,b,other in zip(ms,base,measures):
        for a,c in zip(b,other):
            assert all(a[k]==c[k] for k in ('index','checksum','digest','batch'))
            assert len(c['scores'])==27
            assert np.allclose(c['norms']['native_s'],a['norms']['main'][0],rtol=1e-5)
            assert np.allclose(c['norms']['native_c'],a['norms']['main'][1],rtol=1e-5)
        prior=orig[list(ms).index(m)]
        diag.append(dict(judge=m,n=len(b),initial_head=max(r["readout_error"] for r in prior),batches_rerun=len(set(r["batch"] for r in prior if r["readout_error"] or r["layer_error"])),depth=b[0]['depth'],start=b[0]['layers']['mid'],end=b[0]['layers']['main'],
          closure=max(r['closure'] for r in other),layer_error=max(r['layer_error'] for r in other),readout_error=max(r['readout_error'] for r in other)))
    q=v['raw']
    targets={'s':x['main_shared'],'c':x['main_contrast'],'full':x['main_full']}
    suites={'actual':targets,'identity':{k:q for k in targets},'local':{'s':v['local_native_s'],'c':v['local_native_c'],'full':v['local_full']},
       'common':{k:v['mean_'+k] for k in targets},'empirical':{'full':targets['s']+targets['c']-q}}
    # Contrast the signed displacement prediction with a no-movement baseline.
    fitrows=[]
    for k,observed in targets.items():
        for label,predictions in suites.items():
            if label=='actual' or k not in predictions:continue
            for name,sl in [('all',slice(None))]+[(m,slice(j,j+1)) for j,m in enumerate(ms)]:
                y,pred,pref=observed[sl],predictions[k][sl],q[sl]
                changed=(pref>0)!=(y>0);calls=(pref>0)!=(pred>0)
                a=pred-pref;b=y-pref
                resid=pred-y
                den=(b*b).sum()
                row=dict(sample=name,component=k,model=label,n=y.size,mae=np.abs(resid).mean(),
                         rmse=np.sqrt((resid**2).mean()),agreement=((pred>0)==(y>0)).mean(),
                         moved=changed.sum(),called=calls.sum(),true_moves=(changed&calls).sum(),
                         recall=(calls&changed).sum()/max(1,changed.sum()),precision=(calls&changed).sum()/max(1,calls.sum()),
                         r2zero=1-(resid**2).sum()/den if den else np.nan)
                fitrows.append(row)
    # Compare a frozen Taylor score with each measured patch for the same questions.
    diffrows=[]
    for m in PARTS:suites[m]={k:v[m+'_'+k] for k in ('s','c')}
    if flows:
        rerun=readpanel('flow12_',ms)
        fv=arrays(rerun)
        assert np.array_equal(fv['raw'],x['raw'])
        for jj,rr in enumerate(rerun):
            for t,r in enumerate(rr):
                assert r['matched'] and all(r[k]==base[jj][t][k] for k in ('digest','checksum','batch','index'))
                for l in ('s','c'):
                    assert np.allclose(r['norms']['equal_a_'+l],r['norms']['equal_f_'+l],rtol=2e-6)
        for m in ('equal_a','equal_f','via_a','via_e'):
            suites[m]={k:fv[m+'_'+k] for k in ('s','c')}
    results={k:summary(p,z) for k,z in suites.items()}
    outcome=[];predictions=[]
    for name,d in results.items():
        if 'c' not in d:continue
        for metric in ['restore','undo','forward']:
            s,c=d['s'][metric],d['c'][metric]
            for subset,m in [('all',p.all),('no_phi',p.m!='ph')]+[(m,p.m==m) for m in ms]:
                if subset!='all' and metric!='restore':continue
                outcome.extend(p.compare(s,c,m,metric,subset,mode=name))
            sel=p.one&(p.good if metric=='restore' else True)
            for mask,part in [(sel,'all'),(sel&p.pick,'center'),(sel&~p.pick,'gap')]:
                for arm,ind in [('pred',p.pick),('alt',~p.pick)]:
                    v0=np.where(ind,results['actual']['s'][metric],results['actual']['c'][metric])
                    v1=np.where(ind,s,c)
                    qn=lambda z:(mask&z).sum()
                    predictions.append(dict(approach=name,measure=metric,arm=arm,part=part,
                        n=mask.sum(),actual=qn(v0),predicted=qn(v1),true_pos=qn(v0&v1),false_pos=qn(~v0&v1),
                        false_neg=qn(v0&~v1),true_neg=qn(~v0&~v1),same=qn(v0==v1)))
    for metric in ['restore','undo','forward']:
        for first,second in [('actual','local'),('actual','common'),('attn','ff'),('omit_ff','omit_attn'),('actual','omit_attn'),('actual','omit_ff')]+([('equal_f','equal_a'),('via_a','attn'),('via_a','via_e'),('actual','via_a')] if flows else []):
            vals=[]
            for k in [first,second]:
                s,c=results[k]['s'][metric],results[k]['c'][metric]
                vals.append((np.where(p.pick,s,c),np.where(p.pick,c,s)))
            for name,keep in [('all',p.all),('no_phi',p.m!='ph')]:
                sel=p.one&keep
                if metric=='restore':sel=sel&p.good
                for target in ['chosen','advantage']:
                    r=dict(metric=metric,sample=name,first=first,second=second,target=target,n=sel.sum())
                    ds=[]
                    for sp in [p.pick,~p.pick]:
                        m=sel&sp
                        a,b=[c*1.-(f if target=='advantage' else 0) for c,f in vals]
                        ds.append(rat(p.count(m*(a-b)),p.count(m)))
                    interval(r,'change',(ds[0]+ds[1])*.5)
                    diffrows.append(r)
    normdata=[]
    for op in ['native']+PARTS:
        for label,ii in [('s',p.g==1),('c',p.g==2)]:
            key=op+'_'+label
            nrm=np.array([[r['norms'][key] for r in run] for run in measures])
            base_norm=np.array([[r['norms']['native_'+label] for r in run] for run in measures])
            ratio=nrm/base_norm
            for tag,subset in [('all',None),('restored_target',ii&p.good)]:
                a=ratio if subset is None else ratio[p.i,p.j][subset]
                normdata.append(dict(sample=tag,component=label,part=op,n=a.size,mean=a.mean() if a.size else np.nan,median=np.median(a) if a.size else np.nan))
    events=[]
    for j in p.idx:
        row=p.record(j)
        for label,d in results.items():
            if 'c' not in d:continue
            for way in ('s','c'):
                row[label+'_'+way+'_restore']=int(d[way]['restore'][j])
                row[label+'_'+way+'_undo']=int(d[way]['undo'][j])
        events.append(row)
    out=dict(linear=fitrows,linear_audit=diag,residual_events=events,residual_effects=outcome,agreement=predictions,depth_contrasts=diffrows,norms=normdata)
    for r in outcome:
        if r['sample']=='all' and r['measure']=='restore' and r['group']=='balanced':
            print(r['reference'],r['n'],r['pred'],r['alt'],[round(float(r['adv'+k])*100,2) for k in ('','_lo','_hi')])
    if save:
        assert list(ms)==MS
        for k,vv in out.items():write(k,vv)
    return out
if __name__=='__main__':lin_panel()
