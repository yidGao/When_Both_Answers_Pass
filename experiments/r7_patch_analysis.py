"""Matched interchange replication, clustering both hypotheses and all judges by passage."""
from r7_analysis import MS,np,read,load,save,get,pack,avg,R
OPS=['shared','contrast','equal_shared','equal_contrast','sham','full']
def run():
    d,y,W=load('panel7',MS,'n')
    inp=[read(R/f'match7_{m}_0_320.jsonl') for m in MS]
    def ident(g):return [(r['id'],r['y'],r['digest'],r['ids']) for r in g]
    for a,b in zip(inp,d):
        assert ident(a)==ident(b)
        assert all(len(r['scores'])==28 and np.isfinite(list(r['scores'].values())).all() for r in a)
    def both(data,k):return np.stack([get(data,k+'_'+p) for p in ['end','front']],2)
    def uv(v):return np.stack([v.mean(-1),(v[...,0]-v[...,1])/2],-1)
    raw=both(inp,'raw');orig=both(d,'full')
    goal=raw[:,:,::-1]
    target=uv(goal)-uv(raw)
    def db(v):return (v>0).all(-1)
    new=~db(raw)&db(goal)
    before=~db(orig)&db(orig[:,:,::-1])
    same=np.sign(uv(goal)[...,1])==np.sign(uv(raw)[...,1])
    def indices(m):return range(len(MS)) if m=='macro' else [MS.index(m)]
    results=[];events=[];effects=[];checks=[];cases=[];slopes={};rates={}
    for i,m in enumerate(MS):
        checks.append(dict(model=m,n=raw[i].size,sign_change=((raw[i]>0)!=(orig[i]>0)).sum(),
                          greedy_valid=np.mean([v[2]!=0 for r in inp[i] for v in r['scores'].values()])))
    def fit(x):
        change=uv(x)-uv(raw)
        def sums(z):return np.einsum('bn,mnk->mbk',W,z.mean(2))
        return sums(change*target)/sums(target**2)
    values={arm:both(inp,'75_'+arm) for arm in OPS}
    for arm,x in values.items():
        slope=slopes[arm]=fit(x)
        for m in MS+['macro']:
            ix=list(indices(m))
            row=dict(model=m,method=arm)
            for k,z in enumerate(('u','v')):pack(row,z,slope[ix,:,k].mean(0))
            results.append(row)
            for j,src in enumerate(['end','front']):
                g=new[ix,:,j];c=db(x)[ix,:,j];r=db(raw)[ix,:,j];b=db(goal)[ix,:,j]
                back=new[ix,:,1-j]
                events.append(dict(model=m,method=arm,source=src,n=g.size,
                    base=r.sum(),dest=b.sum(),after=c.sum(),new=g.sum(),new_questions=g.any(0).sum(),
                    new_passages=g.any(0).reshape(-1,2).any(1).sum(),new_yes=(g&(y==0)).sum(),
                    preserved=(same[ix,:,j]&g).sum(),original=before[ix,:,j].sum(),
                    overlap=(g&before[ix,:,j]).sum(),hit=(g&c).sum(),hit_overlap=(g&before[ix,:,j]&c).sum(),
                    extra=(~r&~b&c).sum(),removed=back.sum(),removed_hit=(back&~c).sum()))
        rates[arm]=avg(W,(new[:,:,0]&db(x)[:,:,0]).mean(0))
    denom=avg(W,new[:,:,0].mean(0))
    for prefix in ('','equal_'):
        a=prefix+'shared';b=prefix+'contrast'
        diff=(slopes[a]-slopes[b]).mean(0)
        r=dict(method=prefix+'shared_minus_contrast')
        pack(r,'u_advantage',diff[:,0]);pack(r,'v_advantage',-diff[:,1])
        valid=denom>0
        if valid[0] and valid.sum()>1:
            pack(r,'recover_advantage',(rates[a]-rates[b])[valid]/denom[valid])
        effects.append(r)
    for i,j in zip(*np.where(new[:,:,0]|before[:,:,0])):
        r=inp[i][j]
        c=dict(model=MS[i],id=r['id'],digest=r['digest'],genre=r['genre'],gold=r['y'],
               new=int(new[i,j,0]),initial=int(before[i,j,0]),preserved=int(same[i,j,0]))
        for name,v in dict(source=raw,target=goal,**values).items():
            for side in [0,1]:c[name+str(side)]=v[i,j,0,side]
        cases.append(c)
    for key,rows in [('transfer',results),('events',events),('differences',effects),('audit',checks),('cases',cases)]:
        if rows:save('match7_'+key,rows)
if __name__=='__main__':run()
