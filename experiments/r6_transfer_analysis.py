"""Evaluate the fixed 75%-depth position intervention without using test labels for fitting."""
from r6_analysis import R,MS,data,get,identity,read,weights,grade,combine,effect_rows,write,np,subtract
def main():
    reports=[];details=[];effects=[];audit=[]
    for t in 'nb':
        W=weights(80)
        d,y=data('transfer6',t)
        render,ry=data('render6',t)
        prior,py=data('patch6',t)
        assert np.array_equal(y,ry)
        axes=[np.load(R/f'transfer6_{m}_0_160.npz') for m in MS]
        tix=int(t=='b')
        train=np.stack([a['train'][tix*128:(tix+1)*128] for a in axes])
        offset=train.mean(axis=(1,3))
        offset=offset-offset.mean(1,keepdims=True)
        for i,m in enumerate(MS):
            assert identity(render[i])==identity(d[i])
            assert not {r['digest'] for r in d[i]}&{r['digest'] for r in prior[i]}
            assert np.isfinite(train[i]).all() and np.allclose(np.linalg.norm(axes[i]['unit'],axis=1),1.)
        for style in ['matched','shifted']:
            fmt='full_prose' if ((t=='n')==(style=='matched')) else 'short_prose'
            def pair(method,field=0):
                return [get(d,style+'_'+method+'_'+k,field) for k in ['end','front']]
            z=pair('raw')
            s=pair('raw',3)
            for i,m in enumerate(MS):
                u=axes[i]['unit']
                r=np.array([get(render,fmt+'_'+name)[i] for name in ['end','front']])
                audit.append(dict(task=t,model=m,style=style,
                     raw_sign_replay_changes=((np.array([a[i] for a in z])>0)!=(r>0)).sum(),
                     unit_cosine=u[0]@u[1],trained_score_gap=offset[i,1]-offset[i,0],
                     layout_readout=((s[0][i]<0).mean()+(s[1][i]>0).mean())/2,
                     raw_score_gap=(z[1][i]-z[0][i]).mean(),
                     greedy_valid=np.mean([v[2]!=0 for r in d[i] for k,v in r['scores'].items() if k.startswith(style)])))
            arms={m:pair(m) for m in ['raw','project','shift','roll','exchange','cross']}
            arms['score']=[v-offset[:,j,None,None] for j,v in enumerate(z)]
            # Post hoc controls: remove the calibration set grand mean per task and model.
            grand=train.mean(axis=(1,2,3))[:,None,None]
            for name,source in [('mean','raw'),('both','score'),('project_center','project')]:
                arms[name]=[v-grand for v in arms[source]]
            vals={}
            for name,(a,b) in arms.items():
                g,h=grade(a,y),grade(b,y)
                both=combine([g,h])
                both.update(flip=((a>0)!=(b>0)).mean(2),order_change=(np.sign(g['v'])!=np.sign(h['v']))*1.,
                  abs_du=np.abs(g['u']-h['u']),abs_dv=np.abs(g['v']-h['v']),
                  gap=(h['u']-g['u']),stable_correct=((g['full']>0)&(h['full']>0))*1.,
                  pp_gap=h['accept']-g['accept'],nn_gap=h['reject']-g['reject'])
                vals[name]=both
                effect_rows(dict(task=t,style=style,method=name),both,W,reports)
                for i,m in enumerate(MS):
                    for loc,met in [('end',g),('front',h)]:
                        details.append(dict(task=t,style=style,model=m,method=name,position=loc,**{k:v[i].mean() for k,v in met.items()}))
            for name in arms:
                if name=='raw':continue
                refs={'project':['raw','score','roll','cross'],'shift':['raw','score','roll','cross'],
                      'both':['raw','mean','score'],'project_center':['raw','mean','project','both']}
                for ref in refs.get(name,['raw']):
                    effect_rows(dict(task=t,style=style,method=name,ref=ref),subtract(vals[name],vals[ref]),W,effects)
    write('transfer',reports);write('transfer_by_side',details);write('transfer_effects',effects);write('transfer_audit',audit)
if __name__=='__main__':main()
