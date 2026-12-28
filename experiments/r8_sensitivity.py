"""Follow-up diagnostics with refitting, plus a joint source/target passage bootstrap."""
from r8_eval import MS,STUDENTS,TASKS,stats,weights,store,save,data
import numpy as np
import sys

def experiment(ms):
    A=data(ms)
    W={}; Z={}; mask={}; boot={}; hard=[]
    for i,(t,x) in enumerate(A.items()):
        z=Z[t]=x['z']
        g=2 if t=='n' else 1
        W[t]=np.repeat(weights(128//g,seed=121308+i)/g,g,axis=1)
        done=np.array([[not r['truncated'] for r in s] for s in x['gen']]).T
        self_free=np.array([[m!=s for s in STUDENTS] for m in ms])
        mask[t]={'all':np.ones(z.shape[:-1],bool),
                 'finished':np.broadcast_to(done,z.shape[:-1]),
                 'nonself':np.broadcast_to(self_free[:,None,:],z.shape[:-1])}
        if len(ms)>=4:
            for key,group in [('new',{'ph','ol','sm'}),('original',{'m7','q3','q7','q14'})]:
                if any(m in group for m in ms):mask[t][key]=np.ones(z.shape[:-1],bool)
        b=np.einsum('wn,mnf->wmf',W[t],z.mean(2))
        boot[t]=b-b.mean(-1,keepdims=True)
        for j,m in enumerate(ms):
            h=x['hard'][j];keep=(h!=0).all(-1)
            f=(h.min(-1)<0)&(h.max(-1)>0)
            hard.append(dict(task=t,judge=m,all_valid=keep.sum(),unique_argmax_flips=(f&keep).sum(),
                     sign_flips=(((z[j].min(-1)<=0)&(z[j].max(-1)>0))&keep).sum(),
                     exact_sign_ties=(z[j]==0).any(-1).sum()))
    save('decoding',hard)
    out=[];joint=[];risk=[]
    for t,x in A.items():
        z=Z[t];other=[k for k in TASKS if k!=t]
        for scheme,sel in mask[t].items():
            def offset(s):
                q=mask[s][scheme]
                u=(Z[s]*q[...,None]).sum((1,2))/q.sum((1,2))[:,None]
                return u-u.mean(-1,keepdims=True)
            b=np.mean([offset(s) for s in other],axis=0)
            sub=z-b[:,None,None,:]
            if scheme=='all':
                assert np.allclose(b,np.mean([boot[k][0] for k in other],axis=0))
                for i,m in enumerate(ms):
                    v0=z[i].var(-1).mean();v1=sub[i].var(-1).mean()
                    pred=np.mean(2*b[i]*offset(t)[i]-b[i]**2)
                    assert abs(v0-v1-pred)<1e-8
                    risk.append(dict(task=t,model=m,before=v0,after=v1,explained=pred))
            take=np.array([scheme not in ['original','new'] or (m in ['ph','sm','ol'])==(scheme=='new') for m in ms])
            r=stats(z,x['y'],W[t],sel)
            c=stats(sub,x['y'],W[t],sel)
            for k,src in [('raw',r),('transfer',c),('difference',{key:c[key]-r[key] for key in r})]:
                row=dict(task=t,subset=scheme,judges=take.sum(),responses_times_judges=sel[take].sum(),method=k)
                for key,val in src.items():store(row,key,val[take].mean(0))
                out.append(row)
        # Draws are independent across datasets, paired across methods, students and judges.
        src=np.mean([boot[k] for k in other],axis=0)
        raw=(z.min(-1)<=0)&(z.max(-1)>0)
        changes=[];swaps=[]
        for i in range(0,len(src),32):
            v=z[None,...]-src[i:i+32,:,None,None,:]
            a=v>0
            d=(a.any(-1)!=a.all(-1))*1.-raw[None,...]
            f=(a[...,2]!=a[...,3])*1.-((z[...,2]>0)!=(z[...,3]>0))[None,...]
            changes.extend(np.sum(W[t][i:i+32]*d.mean((1,3)),axis=1))
            swaps.extend(np.sum(W[t][i:i+32]*f.mean((1,3)),axis=1))
        joint.append((t,np.array(changes),np.array(swaps)))
    joint.append(('equal_tasks',np.mean([x[1] for x in joint],axis=0),np.mean([x[2] for x in joint],axis=0)))
    rows=[]
    for t,d,f in joint:
        row={'target':t,'judges':len(ms)}
        store(row,'delta_flip',d);store(row,'delta_swap',f);rows.append(row)
        if t in TASKS:
            assert abs(d[0]-next(x['flip'] for x in out if x['task']==t and x['subset']=='all' and x['method']=='difference'))<1.e-9
    save('joint',rows);save('sensitivity',out);save('variance',risk)
if __name__=='__main__':experiment(sys.argv[1:] or MS)
