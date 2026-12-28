"""Full transition audit for fixed offsets in the existing second panel."""
from r12_analyze import Panel,readpanel,arrays,MS,write,Counter,np,interval
def run(save=True):
    fit=readpanel('route10_',MS)
    test=readpanel('route11_',MS)
    u=arrays(fit)['raw'].mean(-1)
    tasks=np.array([r['task'] for r in test[0]])
    cal_tasks=np.array([r['task'] for r in fit[0]])
    x=arrays(test)['raw']
    y=np.array([r['y'] for r in test[0]])
    adj=x.copy()
    for subset in ('n','b'):
        offset=(u[:,cal_tasks==subset,0]-u[:,cal_tasks==subset,1]).mean(1)*.5
        adj[:,tasks==subset]-=offset[:,None,None,None]*np.array([1.,-1.])[None,None,:,None]
    assert np.allclose(np.diff(adj,axis=-1),np.diff(x,axis=-1))
    def code(s):
        vals=(s>0)
        v=(np.arange(2)==y[:,None])[None,:,None,:]
        z=((vals&v).any(-1)).astype(int)+2*(vals&~v).any(-1)
        return np.minimum(z[:,:,0],z[:,:,1])*4+np.maximum(z[:,:,0],z[:,:,1])
    a,b=code(x),code(adj)
    def states(z):
        lo=z//4;hi=z%4
        # 0 no pass, 1 gold only, 2 wrong only, 3 both
        return dict(accept_change=(lo<3)&(hi==3),flip=lo!=hi,always=lo==3,never=hi==0,
            both_stances_right=(lo==1)&(hi==1),only_wrong=(lo==2)&(hi==2),
            disagreement_without_both=(lo!=hi)&(hi<3),wrong_accept=(np.maximum(lo,hi)>=2),
            correct_lost=np.isin(lo,[0,2])|np.isin(hi,[0,2]))
    old,new=states(a),states(b)
    pairs=Counter(zip(a.ravel(),b.ravel()))
    rows=[]
    names=['neither','gold','wrong','both']
    order=lambda k:names[int(k)//4]+' / '+names[int(k)%4]
    for (i,j),n in sorted(pairs.items()):
        rows.append(dict(before=order(i),after=order(j),n=n))
    p=Panel(MS,test,x,('n','b'))
    W=p.w[:,p.qids]
    vals=[]
    for k in old:
        r=dict(outcome=k,before=old[k].sum(),after=new[k].sum(),removed=(old[k]&~new[k]).sum(),added=(~old[k]&new[k]).sum())
        interval(r,'diff',np.einsum('ij,j->i',W,(new[k]*1.-old[k]).mean(0))/381)
        vals.append(r)
    assert sum(v['n'] for v in rows)==2667
    gone=old['accept_change']&~new['accept_change']
    extra=~old['accept_change']&new['accept_change']
    assert gone.sum()==83 and extra.sum()==36
    assert new['always'][gone].sum()==31
    assert old['flip'].sum()+30==new['flip'].sum()
    assert (new['disagreement_without_both'].sum()-old['disagreement_without_both'].sum())==77
    groups=[]
    for k,selector in [('removed',gone),('introduced',extra)]:
        for j,n in enumerate([0,1,2,3,5,6,7,10,11,15]):
            groups.append(dict(subset=k,status=order(n),before=((a==n)&selector).sum(),after=((b==n)&selector).sum()))
    if save:
        for k,v in [('stability',vals),('transitions',rows),('reclassified',groups)]:write(k,v)
    print('Switch decomposition',[(r['outcome'],int(r['before']),int(r['after'])) for r in vals])
if __name__=='__main__':run()
