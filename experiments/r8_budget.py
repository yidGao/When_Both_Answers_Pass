"""Exploratory passage budget curves. One random submission per calibration passage."""
from r8_eval import MS,TASKS,weights,store,save,data,ratio
import numpy as np
import sys

def experiment(ms):
    A=data(ms)
    rows=[];covered=[]
    for ti,t in enumerate(TASKS):
        z=A[t]['z'];y=A[t]['y'];m=len(ms)
        g=2 if t=='n' else 1
        n=128//g
        fold=np.random.default_rng(121308).permutation(n)%5
        rng=np.random.default_rng(121309+ti)
        W=np.repeat(weights(n,seed=121308+ti)/g,g,axis=1)
        src=np.mean([v['z'].mean((1,2)) for k,v in A.items() if k!=t],axis=0)
        src-=src.mean(-1,keepdims=True)
        budgets=[4,8,16,32]
        raw={};est={}
        for k in range(5):
            test=np.flatnonzero(np.repeat(fold,g)==k)
            idx=np.array([rng.permutation(np.flatnonzero(fold!=k))[:32] for _ in range(32)])
            assert np.all(fold[idx]!=k)
            q=idx*g+rng.integers(g,size=idx.shape)
            s=rng.integers(2,size=idx.shape)
            shifts=z[:,q,s,:]
            shifts-=shifts.mean(-1,keepdims=True)
            for b in budgets:
                mu=shifts[:,:,:b].mean(2)
                for key,c in [('target',mu),('pooled',(b*mu+4*src[:,None,:])/(b+4))]:
                    est.setdefault((b,key),np.zeros((m,32,128,4)))[:,:,test,:]=c[:,:,None,:]
        est={(0,'raw'):np.zeros((m,1,1,4)),(0,'transfer'):src[:,None,None,:],**est}
        for (budget,method),shift in est.items():
            a=z[:,None,:,:,:]>shift[:,:,:,None,:]
            covered_i=(A[t]['hard']!=0).all(-1)
            flipped=(a.any(-1)!=a.all(-1)).mean(1)
            for j,name in enumerate(ms):
                keep=covered_i[j]
                covered.append(dict(task=t,model=name,method=method,budget=budget,n=keep.sum(),
                                  flip=flipped[j][keep].mean() if keep.any() else ''))
            def reduce(v,keep=None):
                if v.ndim==5:v=v.mean(-1)
                if keep is None:keep=np.ones(y.shape,bool)
                num=(v.mean(1)*keep).sum(-1)
                return ratio(np.einsum('wn,mn->mw',W,num),np.einsum('wn,n->w',W,keep.sum(-1)))
            met=dict(flip=reduce(a.any(-1)!=a.all(-1)),swap=reduce(a[...,2]!=a[...,3]),
                 accuracy=reduce(a==(y[None,None,:,:,None]==1),y>=0),
                 wrong_pass=reduce(a,y==0),right_pass=reduce(a,y==1))
            if method=='raw':raw=met
            for j,model in enumerate(ms+['macro']):
                row=dict(task=t,model=model,judges=len(ms),budget=budget,method=method)
                for key,v in met.items():
                    for name,val in [(key,v),('delta_'+key,v-raw[key])]:
                        store(row,name,val.mean(0) if model=='macro' else val[j])
                rows.append(row)
    save('budget',rows)
    save('covered',covered)
if __name__=='__main__':experiment(sys.argv[1:] or MS)
