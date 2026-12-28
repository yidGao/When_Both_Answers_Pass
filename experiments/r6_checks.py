"""Additional post-hoc sensitivity checks. No re-fitting to evaluation labels."""
from r6_analysis import *

def layout_checks():
    out=[]
    for t in 'nb':
        d,y=data('render6',t)
        W=weights(len(y))
        # model x question x wording x layout x position x response
        c=np.stack([get(d,f+'_'+p) for f in COMMON for p in ['end','front']],axis=2)
        c=c.reshape(4,len(y),2,2,2,2).swapaxes(2,3)
        assert np.array_equal(c[:,:,0,1,0],get(d,'short_fields_end'))
        diff=(c[...,0]-c[...,1]).reshape(4,len(y),-1)
        strict=(diff.min(-1)>0)|(diff.max(-1)<0)
        stable=np.ptp(np.sign(diff),axis=2)==0
        for threshold in [-.5,-.25,0.,.25,.5]:
            z=c>threshold
            pp=z.all(-1)
            change=(pp[...,1]*1.-pp[...,0]).mean(2)
            interaction=change[:,:,1]-change[:,:,0]
            flip=(z.any((2,3,4))!=z.all((2,3,4))).any(-1)
            for drop in ['none']+MS:
                sel=[i for i,m in enumerate(MS) if m!=drop]
                row=dict(task=t,threshold=threshold,exclude=drop,pairs=flip[sel].size,
                         flipped=flip[sel].sum(),stable_flipped=(flip&stable)[sel].sum(),
                         strict_flipped=(flip&strict)[sel].sum())
                pack(row,'interaction',avg(W,interaction[sel].mean(0)))
                den=avg(W,flip[sel].mean(0))
                pack(row,'stable_given_flip',avg(W,(flip&stable)[sel].mean(0))/den)
                out.append(row)
    write('layout_checks',out)

def replay():
    summary=[];cases=[]
    for t in 'nb':
        for fresh in (False,True):
            a,y=data('match6' if fresh else 'patch6',t)
            if fresh:
                ref,ry=data('render6',t)
                pref='full_prose_' if t=='n' else 'short_prose_'
            else:
                ref=[[r for r in read(R/f'confirm5_{m}_0_256.jsonl') if r['task']==t] for m in MS]
                pref=''
            assert all(identity(b)==identity(c) for b,c in zip(a,ref))
            names=['shared','contrast','sham','full']+(['equal_shared','equal_contrast'] if fresh else [])
            for source,dest in [('end','front'),('front','end')]:
                oldsrc=get(ref,pref+source);olddst=get(ref,pref+dest)
                x=get(a,'raw_'+source);z=get(a,'raw_'+dest)
                def pp(v):return (v>0).all(-1)
                anch=~pp(oldsrc)&pp(olddst)
                now=~pp(x)&pp(z)
                both=now&anch
                same=(np.sign(x[...,0]-x[...,1])==np.sign(z[...,0]-z[...,1]))
                cond=dict(task=t,split='new' if fresh else 'prior',source=source)
                methods={k:get(a,'75_'+k+'_'+source) for k in names}
                for k,v in methods.items():
                    r=pp(v)
                    summary.append(dict(**cond,arm=k,reference=anch.sum(),replay=now.sum(),
                        unique_passages=now.any(0).sum(),stable_order=(same&now).sum(),
                        common_events=both.sum(),reproduced=(now&r).sum(),
                        reproduced_common=(both&r).sum(),
                        extra=(~pp(x)&~pp(z)&r).sum(),
                        fully_correct_to_pp=((~pp(x)&~pp(z)&r)&(grade(x,y)['full']==1)).sum()))
                for i,j in zip(*np.where(now|anch)):
                    item=a[i][j]
                    row=dict(**cond,model=MS[i],id=item['id'],position=item['position'],
                             digest=item['digest'],gold='Yes' if y[j]==0 else 'No',
                             reference_event=int(anch[i,j]),replay_event=int(now[i,j]),
                             same_order=int(same[i,j]))
                    for k,v in [('source',x),('target',z)]+[(k,methods.get(k)) for k in ['shared','contrast','sham','full','equal_shared','equal_contrast']]:
                        for side,num in [('yes',0),('no',1)]:
                            row[k+'_'+side]='' if v is None else v[i,j,num]
                    cases.append(row)
    write('replay_checks',summary);write('cases',cases)

def by_gold():
    out=[]
    for t in 'nb':
        for phase in ('render6','patch6','match6'):
            d,y=data(phase,t)
            def calc(name):
                a,b=[get(d,name+'_'+pos) for pos in ('end','front')]
                r=modifications(a,b,y)
                for pos,x in [('end',a),('front',b)]:
                    g=grade(x,y)
                    for k in ('accept','verify','reject','rank','wrong_pass','right_pass'):
                        r[pos+'_'+k]=g[k]
                return r
            if phase=='render6':
                effects={name:calc(name) for name in ('full_prose','short_prose')}
                for layout in ('fields','prose'):
                    effects[layout]=combine([calc(k+'_'+layout) for k in ('short','ground')])
                effects['fields_minus_prose']=subtract(effects['fields'],effects['prose'])
            else:effects={'raw':calc('raw')}
            for name,eff in effects.items():
                for label in ['yes','no','balanced']:
                    row=dict(task=t,phase=phase,condition=name,gold=label,n_yes=int((y==0).sum()),n_no=int((y==1).sum()))
                    groups=[0,1] if label=='balanced' else [int(label=='no')]
                    # Independent resampling in each stratum for the equal-weight estimate.
                    W={j:weights((y==j).sum(),12120617+j) for j in groups}
                    for k,x in eff.items():
                        pack(row,k,np.mean([avg(W[j],x[:,y==j].mean(0)) for j in groups],axis=0))
                    out.append(row)
    write('gold',out)

if __name__=='__main__':layout_checks();replay();by_gold()
