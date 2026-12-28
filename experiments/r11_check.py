"""Independent, scalar verification of the event definition and both primary outcomes."""
from collections import Counter
from pathlib import Path
import csv,json,math
from r8_eval import MS
def table(s):
    with Path('r11_'+s+'.csv').open(encoding='utf8') as f:return list(csv.DictReader(f))
def records(k):
    return list(map(json.loads,Path('results/route11_'+k+'.jsonl').read_bytes().splitlines()))
def item(rows,**query):
    x=[r for r in rows if all(r[k]==v for k,v in query.items())]
    assert len(x)==1,query
    return x[0]
def check():
    costs=table('cost')
    effects=table('effects')
    events=table('events')
    lookup={(r['model'],int(r['index'])):r for r in events}
    assert len(lookup)==len(events)
    count=Counter();verified=0
    for m in MS:
        records_m=records(m)
        assert len(records_m)==381
        for rec in records_m:
            key=(m,rec['index']);g=rec['y']
            x=rec['scores']
            u,v=x['raw']
            if (min(u)>0)==(min(v)>0):
                assert key not in lookup
                continue
            verified+=1
            r=lookup[key]
            i=int(min(u)>0);j=1-i
            assert r['source']==('last','first')[i]
            a,b=x['raw'][i],x['raw'][j]
            assert min(a)<=0<min(b)
            rise=(sum(b)-sum(a))*.5
            gain=(abs(a[0]-a[1])-abs(b[0]-b[1]))*.5
            assert math.isclose(min(a)+rise+gain,min(b),abs_tol=1e-6)
            cs=(min(a)+rise>0);gs=(min(a)+gain>0)
            mode={ (False,False):'joint',(True,False):'center',(False,True):'gap',(True,True):'either'}[(cs,gs)]
            assert mode==r['group']
            assert (min(b)-rise<=0)==(not gs) and (min(b)-gain<=0)==(not cs)
            strict=(a[g]>0>=a[1-g])
            assert int(strict)==int(r['gold_only_before'])
            for op,p in x.items():
                assert int(r[op+'_forward'])==int(min(p[i])>0)
                assert int(r[op+'_back'])==int(p[j][g]>0)+2*int(p[j][1-g]>0)
            if cs==gs:continue
            for layer in ('mid','main','late'):
                pair=[layer+'_shared',layer+'_contrast']
                if gs:pair.reverse()
                for arm,k in zip(('pick','other'),pair):
                    bb=x[k][j]
                    undo=min(bb)<=0
                    restored=bb[g]>0>=bb[1-g]
                    for endpoint,success,eligible in [('undo',undo,True),('restore',restored,strict),('forward',min(x[k][i])>0,True),('loss',bb[g]<=0,strict)]:
                        if not eligible:continue
                        count[mode,endpoint,layer,arm,'n']+=1
                        count[mode,endpoint,layer,arm,'hit']+=int(success)
    assert verified==len(events)
    for endpoint in ('undo','restore','forward','loss'):
        for layer in ('mid','main','late'):
            adv=[]
            for mode in ('center','gap'):
                r=item(effects,sample='all',outcome=endpoint,comparison=layer,group=mode)
                for arm in ('pick','other'):
                    n=count[mode,endpoint,layer,arm,'n']
                    val=count[mode,endpoint,layer,arm,'hit']
                    assert int(r['n'])==n and float(r[arm])==val
                    cost=item(costs,sample='clean' if endpoint in ('restore','loss') else 'exclusive',group=mode,comparison=layer,arm=arm)
                    assert int(cost[endpoint])==val
                adv.append((float(r['pick'])-float(r['other']))/n)
            summary=item(effects,sample='all',outcome=endpoint,comparison=layer,group='balanced')
            assert math.isclose(float(summary['adv']),sum(adv)/2,abs_tol=1e-10)
    print('Independent audit complete',verified,'switches in',len(MS)*381,'judge/question pairs.')
if __name__=='__main__':check()
