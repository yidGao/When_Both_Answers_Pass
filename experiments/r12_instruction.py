"""LLMBar is a separate, supplementary task, clustered on the original instruction."""
from r12_analyze import *
from r12_bar import BAR
def instruction(ms=MS,save=True):
    runs=readpanel('bar12_',ms)
    ref=runs[0];x=arrays(runs)
    assert list(x)==['raw','shared','contrast','full','equal_shared','equal_contrast']
    assert len(ref)==419 and Counter(r['subset'] for r in ref)==dict(Natural=100,Neighbor=134,GPTInst=92,GPTOut=47,Manual=46)
    for run in runs:
        for i,(r,b) in enumerate(zip(run,ref)):
            assert all(r[k]==b[k] for k in ('y','subset','id','checksum','index','task'))
            assert r['replay'] and r['layer']==round(r['depth']*.75) and r['index']==i
    p=Panel(ms,runs,x['raw'],['bar'])
    assert p.size==418
    z=summary(p,x)
    events=[];effects=[];groups=[];byjudge=[];cost=[]
    subsets=np.array([a['subset'] for a in ref])
    for k in p.idx:
        rec=p.record(k);rec.update(subset=p.rows[k]['subset'],id=p.rows[k]['id'])
        for op in z:
            for metric in ('restore','undo','forward','loss'):rec[op+'_'+metric]=int(z[op][metric][k])
        events.append(rec)
    for key in ['all','no_phi','Adversarial','stable','gold_leads']+list(BAR)+list(ms):
        im=np.ones(len(ms),bool);iq=np.ones(len(ref),bool)
        if key in ms:im=np.asarray(ms)==key
        if key=='no_phi':im=np.asarray(ms)!='ph'
        if key in BAR:iq=subsets==key
        if key=='Adversarial':iq=subsets!='Natural'
        subset=im[p.i]&iq[p.j]
        if key in ['stable','gold_leads']:subset&=getattr(p,key)
        else:
            t=p.passcount[im][:,iq]
            byjudge.append(dict(sample=key,pairs=iq.sum(),unique_items=len(set(p.qids[iq])),scoresets=t.size,
                       never=(t==0).sum(),always=(t==2).sum(),**grouping(p,subset)))
        for j,name in [(i,t) for i,t in enumerate(GROUPS)]+[(-1,'all')]:
            m=subset if j<0 else subset&(p.g==j)
            rr=dict(sample=key,group=name,**grouping(p,m))
            for target in ['forward','undo','restore']:
                mt=m&p.good if target=='restore' else m
                for op,t in z.items():rr[target+'_'+op]=(mt&t[target]).sum()
            groups.append(rr)
        for metric in ('restore','undo','forward'):
            s,c=z['shared'][metric],z['contrast'][metric]
            effects.extend(p.compare(s,c,subset,metric,key))
            if key=='all':
                for base in ('shared','contrast','full'):effects.extend(p.compare(s,c,subset,metric,key,z[base][metric],base))
                effects.extend(p.compare(z['equal_shared'][metric],z['equal_contrast'][metric],subset,metric,key,mode='equal'))
    for name,mask in [('eligible',p.one&p.good),('all_exclusive',p.one)]:
        for a in ('pred','alt','full','equal','other_equal','shared','contrast'):
            row=dict(sample=name,action=a,n=mask.sum())
            for metric in ('restore','both','neither','wrong','loss','undo','forward'):
                if a in ('full','shared','contrast'):v=z[a][metric]
                else:
                    k='equal_' if 'equal' in a else ''
                    s,c=z[k+'shared'][metric],z[k+'contrast'][metric]
                    v=np.where(p.pick,s,c) if a in ('pred','equal') else np.where(p.pick,c,s)
                row[metric]=(v&mask).sum()
            assert row['n']==sum(row[k] for k in ('restore','both','neither','wrong'))
            cost.append(row)
    print('bar',byjudge[0])
    for r in effects:
        if r['sample']=='all' and r['reference']=='other' and r['group']!='pooled':
            print(r['measure'],r['group'],r['n'],r['pred'],r['alt'],[round(float(100*r['adv'+s]),2) for s in ('','_lo','_hi')])
    out=dict(bar_panel=byjudge,bar_groups=groups,bar_effects=effects,bar_cost=cost,bar_events=events)
    if save:
        assert list(ms)==MS
        for k,v in out.items():write(k,v)
    return out
if __name__=='__main__':instruction()
