"""Exploratory readout and margin checks, without relabeling or reselection by patch outcomes."""
from r12_analyze import *
def audit():
    results=[]
    for name,domains in [('math',list(SHA)),('bar',['bar'])]:
        r=readpanel(name+'12_',MS)
        score=arrays(r);tok=arrays(r,'argmax')
        x=score['raw']
        p=Panel(MS,r,x,domains)
        kval=p.one&p.good
        valid=p.y
        slot=np.arange(2)[None,:]==valid[:,None]
        agree=(tok['raw']==np.where(x>0,1,-1)).all(axis=(-1,-2))
        lhs=p.take(tok['raw'],False)
        rhs=p.take(tok['raw'])
        consistent=agree[p.i,p.j]
        assert np.array_equal(consistent[kval],((lhs==np.where(slot,1,-1)).all(-1)&(rhs==1).all(-1))[kval])
        agreeall=(tok['raw']!=0).all((-1,-2))
        scores=[p.metrics(score[k])['restore'] for k in ('shared','contrast')]
        greedies=[(p.take(tok[k])==np.where(slot,1,-1)).all(-1) for k in ('shared','contrast')]
        for label,m,arr in [('primary',p.all,scores),('argmax',p.all,greedies),('consistent',consistent,greedies)]+[
            ('margin_'+str(a),(p.X.min(-1)<-a)&(p.Y.min(-1)>a),scores) for a in (0,.05,.1,.25,.5,1.)]+[('all_margins_'+str(a),(np.abs(p.X).min(-1)>a)&(p.Y.min(-1)>a),scores) for a in (.1,.25,.5)]:
            s,c=arr
            for g,subset in [('all',p.all),('center',p.pick),('gap',~p.pick)]:
                k=m&kval&subset
                pred=np.where(p.pick,s,c);alt=np.where(p.pick,c,s)
                row=dict(task=name,check=label,group=g,all_scores=x.size,nonverdict=(tok['raw']==0).sum(),all_valid=agreeall.sum(),
                 same=agree.sum(),n=k.sum(),problems=len(set(p.q[k])),pred=(k&pred).sum(),alt=(k&alt).sum())
                results.append(row)
                if g=='all':print(name,label,row['n'],row['pred'],row['alt'])
    write('audit',results)
if __name__=='__main__':audit()
