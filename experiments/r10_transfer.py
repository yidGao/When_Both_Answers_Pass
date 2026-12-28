"""Apply group and direction choices from the original field names, with no B filtering."""
from r10_analyze import *
def run():
    _,_,first,x,_=validate(MS)
    _,_,second,y,_=validate(MS,'frame10')
    assert all(u['checksum']!=v['checksum'] and u['index']==v['index'] for u,v in zip(first[0],second[0]))
    index={r['index']:i for i,r in enumerate(first[0])}
    events=list(csv.DictReader(open('r10_events.csv',encoding='utf8')))
    boot=np.hstack([weights(82,seed=1213101)*82,weights(122,seed=1213102)*122])
    tab=[];summary=[]
    for r in events:
        i=MS.index(r['model']);j=index[int(r['index'])];k=int(r['source']=='first')
        item=dict(model=MS[i],index=int(r['index']),passage=j,group=r['group'],task=r['task'],direction=k)
        for frame,z in [('a',x),('b',y)]:
            a,b=z[0,i,j,[k,1-k]]
            u=a.mean();v=b.mean();w=abs(a[0]-a[1])/2;t=abs(b[0]-b[1])/2
            g={(True,False):'center',(False,True):'gap',(True,True):'either',(False,False):'joint'}[v>w,u>t]
            if frame=='a':assert g==r['group'] and min(a)<=0 and min(b)>0
            item[frame+'_group']=g if min(a)<=0 and min(b)>0 else 'no_forward_event'
            item[frame+'_src']=int(min(a)>0)
            item[frame+'_tar']=int(min(b)>0)
            for h,op in enumerate(OPS[1:],1):item[frame+'_'+op]=int(min(z[h,i,j,k])>0)
        tab.append(item)
    assert len(tab)==176
    write('locked',tab)
    for sample in ['all','no_phi','stable']:
        for key,prefix in [('original','a_'),('changed','b_'),('changed_equal','b_equal_'),('gain','b_')]:
            avg=[]
            for g,good,bad in [('center','shared','contrast'),('gap','contrast','shared')]:
                rows=[a for a,r in zip(tab,events) if a['group']==g and (sample!='no_phi' or a['model']!='ph') and (sample!='stable' or int(r['stable']))]
                J=np.array([r['passage'] for r in rows])
                w=boot[:,J]
                s=np.array([r[prefix[0]+'_src'] for r in rows])
                p=np.array([r[prefix+good] for r in rows])
                q=np.array([r[prefix+bad] for r in rows])
                if key=='gain':p*=1-s;q*=1-s
                v=rat(w@(p-q),w.sum(1))
                row=dict(sample=sample,comparison=key,group=g,n=len(rows),src=s.sum(),
                   forward=sum(r[prefix[0]+'_group']!='no_forward_event' for r in rows),
                   same_group=sum(r[prefix[0]+'_group']==g for r in rows),
                   chosen=p.sum(),other=q.sum(),chosen_only=(p*(1-q)).sum(),other_only=(q*(1-p)).sum())
                interval(row,'adv',v);summary.append(row);avg.append(v)
            row={k:'' for k in summary[0]};row.update(sample=sample,comparison=key,group='balanced')
            interval(row,'adv',np.mean(avg,0));summary.append(row)
    write('transport',summary)
    print('Locked transfer checked on',len(events),'events including',sum(r['group'] in ('center','gap') for r in tab),'exclusive events.')
if __name__=='__main__':run()
