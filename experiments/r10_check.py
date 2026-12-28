"""Independent scalar audit and exploratory joint prediction of the two binary outcomes."""
import csv,math
import numpy as np
from collections import Counter
from r10_analyze import MS,OPS,read,write,rat,interval,weights
def table(k):
    with open('r10_'+k+'.csv',encoding='utf8') as f:return list(csv.DictReader(f))
def run():
    metrics=[];confusion=[];predictions=[]
    boot=np.hstack([weights(82,seed=1213101)*82,weights(122,seed=1213102)*122])
    for frame,p in [('route10',''),('frame10','frame_')]:
        records=table(p+'events')
        base=table(p+'groups')
        tab={(r['model'],int(r['index'])):r for r in records}
        assert len(tab)==len(records)
        n=0;rowlist=[]
        for m in MS:
            for j,r in enumerate(read(frame+'_'+m)):
                score=r['scores']
                minima=list(map(min,score['raw']))
                if min(minima)>0 or max(minima)<=0:
                    assert (m,r['index']) not in tab
                    continue
                n+=1
                k=minima.index(min(minima))
                v=tab[m,r['index']]
                assert v['source']==('last','first')[k]
                s=score['raw'][k];t=score['raw'][1-k]
                lift=(sum(t)-sum(s))/2
                shrink=(abs(s[0]-s[1])-abs(t[0]-t[1]))/2
                deficit=-min(s)
                assert abs(lift+shrink-(max(minima)-min(minima)))<1.e-7
                a=lift>deficit;b=shrink>deficit
                pred=int(a)+2*int(b)
                names=['joint','center','gap','either']
                assert names[pred]==v['group']
                actual=int(min(score['shared'][k])>0)+2*int(min(score['contrast'][k])>0)
                for op in OPS[1:]:
                    assert int(v[op])==int(min(score[op][k])>0)
                    assert int(v['undo_'+op])==int(min(score[op][1-k])<=0)
                rowlist.append(dict(frame=frame,model=m,j=j,index=r['index'],lift=lift,shrink=shrink,deficit=deficit,pred=pred,
                              observed=actual,exact=int(pred==actual),both_positive=int(min(lift,shrink)>0)))
        assert n==len(records)
        predictions+=rowlist
        for g,expected in enumerate(names):
            cnt=Counter(r['observed'] for r in rowlist if r['pred']==g)
            z=next(r for r in base if r['group']==expected)
            assert sum(cnt.values())==int(z['n']) and cnt[1]+cnt[3]==int(z['shared']) and cnt[2]+cnt[3]==int(z['contrast'])
            confusion.append(dict(frame=frame,group=expected,neither=cnt[0],s_only=cnt[1],c_only=cnt[2],both=cnt[3],correct=cnt[g]))
        for subset in ['all','no_phi','exclusive','either_joint']:
            a=[z for z in rowlist if (subset!='no_phi' or z['model']!='ph') and (subset!='exclusive' or z['pred'] in [1,2])
               and (subset!='either_joint' or z['pred'] in [0,3])]
            w=boot[:,[v['j'] for v in a]]
            p1=rat(w@np.array([v['exact'] for v in a]),w.sum(1))
            cnt=Counter(v['observed'] for v in a)
            largest=max(cnt,key=cnt.get)
            common=rat(w@np.array([v['observed']==largest for v in a],float),w.sum(1))
            row=dict(frame=frame,subset=subset,n=len(a),exact=sum(v['exact'] for v in a),modal=cnt[largest],
                     passages=len({v['j'] for v in a}),positive=sum(v['both_positive'] for v in a))
            interval(row,'agreement',p1)
            interval(row,'over_modal',p1-common)
            metrics.append(row)
        print('Audit',frame,'observations:',n,'exact joint predictions:',sum(r['exact'] for r in rowlist))
    write('confusion',confusion);write('agreement',metrics);write('decomposition',predictions)
if __name__=='__main__':run()
