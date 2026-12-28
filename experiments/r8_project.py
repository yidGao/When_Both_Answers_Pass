"""Exploratory minimax transfer with independent source/target passage resampling."""
from r8_eval import *
def project(a,b):
    d=b-a
    w=np.sum(-a*d,axis=-1,keepdims=True)
    v=np.sum(d**2,axis=-1,keepdims=True)
    lam=np.clip(np.divide(w,v,out=np.zeros_like(w),where=v>0),0.,1.)
    c=a+lam*d
    for u in (a,b):
        assert np.min(np.sum(c*(u-c),axis=-1))>=-1.e-7
    return c,lam[...,0]

def arrays(ms,extended):
    A=data(ms)
    if extended:
        for j,m in enumerate(ms):
            for x in read('extra8_'+m):
                a=A[x['task']]['z']
                a[j,x['index']%128,STUDENTS.index(x['student'])]=[x['scores'][f][0] for f in FORMS]
    return A
def run(ms,extended):
    A=arrays(ms,extended);W={};B={};result={};coef=[];rows=[]
    for i,(t,x) in enumerate(A.items()):
        group=2 if t=='n' else 1
        W[t]=np.repeat(weights(128//group,seed=121308+i)/group,group,axis=1)
        m=np.einsum('wn,jnk->wjk',W[t],x['z'].mean(2))
        B[t]=m-m.mean(-1,keepdims=True)
    for t,x in A.items():
        z=x['z'];y=x['y'];w=W[t]
        other=[k for k in TASKS if k!=t]
        a,b=[B[k] for k in other]
        mid=(a+b)*.5
        c,blend=project(a,b)
        tvar=np.einsum('wn,mn->wm',w,z.var(-1).mean(-1))
        result[t]={}
        for j,model in enumerate(ms):
            coef.append(dict(task=t,model=model,first=other[0],second=other[1],second_weight=blend[0,j],
                norm_away=np.linalg.norm(mid[0,j]),norm_proj=np.linalg.norm(c[0,j]),norm_target=np.linalg.norm(B[t][0,j])))
        for method,off in [('raw',np.zeros_like(c)),('transfer',mid),('minimax',c)]:
            vals={'var':tvar+np.mean(off**2-2*off*B[t],axis=-1)}
            assert np.allclose(vals['var'][0],(z-off[0,:,None,None,:]).var(-1).mean((1,2)))
            if method=='raw':
                rr=stats(z,y,w,np.ones((len(ms),2)))
                vals.update({k:rr[k].T for k in ('flip','swap','accuracy','wrong_pass','right_pass')})
            else:
                for k in ('flip','swap','accuracy','wrong_pass','right_pass'):vals[k]=np.empty_like(tvar)
                for i in range(0,len(c),64):
                    sl=slice(i,i+64)
                    h=z[None,...]>off[sl,:,None,None,:]
                    def avgq(v):
                        return np.einsum('wn,wmn->wm',w[sl],v)
                    vals['flip'][sl]=avgq((h.any(-1)!=h.all(-1)).mean(-1))
                    vals['swap'][sl]=avgq((h[...,2]!=h[...,3]).mean(-1))
                    passed=h.mean(-1)
                    vals['accuracy'][sl]=avgq(np.where(y==1,passed,1-passed).mean(-1))
                    for key,value in [('wrong_pass',0),('right_pass',1)]:
                        num=avgq((passed*(y==value)).sum(-1))
                        den=np.einsum('wn,n->w',w[sl],(y==value).sum(-1))
                        vals[key][sl]=ratio(num,den[:,None])
            result[t][method]=vals
    groups={m:[j] for j,m in enumerate(ms)}
    groups.update(all=list(range(len(ms))),pilot=[j for j,m in enumerate(ms) if m in ('ol','sm','q7','q14')],
                  later=[j for j,m in enumerate(ms) if m in ('ph','m7','q3')])
    for t in TASKS+['equal_tasks']:
        for g,idx in groups.items():
            if not idx:continue
            for method,base in [('raw',None),('transfer',None),('minimax',None),('transfer','raw'),('minimax','raw'),('minimax','transfer')]:
                row=dict(target=t,model=g,method=method,minus=base or 'level')
                for key in result['n']['raw']:
                    def vals(n):
                        v=result[n][method][key][:,idx]
                        if base:v=v-result[n][base][key][:,idx]
                        return v.mean(1)
                    store(row,key,vals(t) if t in TASKS else np.mean([vals(n) for n in TASKS],axis=0))
                rows.append(row)
    save('proj_coef'+('_long' if extended else ''),coef)
    save('proj'+('_long' if extended else ''),rows)
if __name__=='__main__':
    ms=sys.argv[1:] or MS
    run(ms,False)
    if not sys.argv[1:]:run(ms,True)
