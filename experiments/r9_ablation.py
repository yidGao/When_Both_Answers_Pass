"""Matched question comparison of answer forms and field order on the R9 sample."""
from r9_budget import write
from r9_analyze import stat,divide
from r8_eval import read,MS,weights
import numpy as np
import sys

def main(ms=MS,save=True):
    cases=['generated','bare','template','position']
    original=[read('patch9_'+m) for m in ms]
    runs=[read('match9_'+m) for m in ms]
    ops=list(original[0][0]['scores'])[:7]
    assert ops==['raw','full','shared','contrast','sham','equal_shared','equal_contrast']
    assert all(len(run)==129 for run in runs)
    for j,run in enumerate(runs):
        for i,r in enumerate(run):
            ref=original[j][i%43]
            assert list(r['scores'])==ops and r['arm']==cases[1+i//43]
            assert all(ref[k]==r[k] for k in ['id','index','task','digest','layer','depth','yes_index','y'])
            assert r['checksum']==runs[0][i]['checksum'] and min(r['ns'],r['nd'])>0
    z=np.array([[[r['scores'][k] for k in ops] for r in x+y] for x,y in zip(original,runs)])
    assert z.shape==(len(ms),172,7,2,2) and np.isfinite(z).all()
    z=z.reshape(len(ms),4,43,7,2,2).transpose(1,0,2,3,4,5)
    raw=z[:,:,:,0]
    def uv(x):return np.stack((x.mean(-1),(x[...,0]-x[...,1])/2),-1)
    def both(x):return (x>0).all(-1)
    # (arm,judge,passage,coordinate)
    diff=uv(raw[:,:,:,1])-uv(raw[:,:,:,0])
    squared=diff**2
    assert np.allclose(squared.sum(-1),((raw[:,:,:,1]-raw[:,:,:,0])**2).mean(-1))
    w=np.hstack([weights(15,seed=1213931)*15,weights(28,seed=1213932)*28])/43
    def joint(a):return np.einsum('bn,amnc->ambc',w,a)
    ss=joint(squared)
    share=divide(ss[...,0],ss.sum(-1))
    assert np.isfinite(share).all()
    switch=~both(raw)&both(raw[:,:,:,::-1])
    hits={k:(switch&both(z[:,:,:,i])).sum((2,3)) for i,k in enumerate(ops[1:],1)}
    ties=(raw[...,0]==raw[...,1]).any(-1)
    order=((raw[...,0]-raw[...,1])>0)
    keep=(order[...,0]==order[...,1])&~ties
    eq=[]
    for j in [5,6]:
        d=uv(z[:,:,:,j])-uv(raw)
        dot=(d[:,:,:,0]-d[:,:,:,1])*.5*diff
        eq.append(divide(joint(dot),ss))
    tu=eq[0][...,0]-eq[1][...,0]
    tv=eq[1][...,1]-eq[0][...,1]
    checks=[];rows=[];comp=[]
    for j,m in enumerate(ms):
        a=raw[2,j,:,0];b=raw[3,j,:,1]
        checks.append(dict(model=m,common=a.size,changed=((a>0)!=(b>0)).sum(),scores_changed=(a!=b).sum(),max_abs=np.max(abs(a-b))))
    for i,k in enumerate(cases):
        for j,m in enumerate(ms+['macro']):
            all_=j==len(ms)
            def count(x):return int(x[i].sum() if all_ else x[i,j].sum())
            r=dict(model=m,case=k,n=43*(len(ms) if all_ else 1),switch=count(switch),keep=count(switch&keep[...,None]),
                   flips=count((raw[:,:,:,0]>0)!=(raw[:,:,:,1]>0)),**{x:count(hits[x]) for x in hits})
            for key,v in [('share',share),('tu_diff',tu),('tv_diff',tv)]:
                stat(r,key,v[i].mean(0) if all_ else v[i,j])
            rows.append(r)
            if all_:print(k,r['switch'],r['shared'],r['contrast'],round(r['share'],4),round(r['tu_diff'],4),round(r['tv_diff'],4))
    for i,j in [(2,0),(1,0),(3,2)]:
        delta=share[i]-share[j]
        row=dict(case=cases[i],ref=cases[j],positive=int((delta[:,0]>0).sum()))
        stat(row,'delta',delta.mean(0))
        comp.append(row)
        print(row)
    assert sum(a['common'] for a in checks)==86*len(ms)
    if save:
        assert ms==MS
        assert (rows[7]['switch'],rows[7]['shared'],rows[7]['contrast'])==(35,15,19)
        for name,records in [('ablation',rows),('matched_delta',comp),('same_input',checks)]:
            write(name,records)
    print('Verified',len(ms)*129*7*4,'matched scores.')
if __name__=='__main__':main(sys.argv[1:] or MS,len(sys.argv)==1)
