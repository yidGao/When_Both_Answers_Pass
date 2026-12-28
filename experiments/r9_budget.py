"""Preserve each complete out-of-fold run. Run SD and passage uncertainty are different estimands."""
import numpy as np,csv,json
from pathlib import Path
from r8_eval import MS,STUDENTS,TASKS,read,weights,pack,identity,panel
def write(k,rows):
    with open('r9_'+k+'.csv','w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def inputs():
    students=[read('gen8_'+s) for s in STUDENTS]
    vals=[read(k) for k in panel(MS)]
    assert all(identity(a)==identity(students[0]) for a in students+vals)
    forms=['plain','answer','first','last']
    raw=np.array([[[[r['scores'][s+'_'+f][0] for f in forms] for s in STUDENTS] for r in a] for a in vals])
    complete=raw.copy()
    for j,m in enumerate(MS):
        extra=read('extra8_'+m)
        assert len(extra)==214
        for v in extra:
            i=v['index'];k=STUDENTS.index(v['student'])
            assert students[k][i]['digest']==v['digest'] and students[k][i]['truncated']
            complete[j,i,k]=[v['scores'][f][0] for f in forms]
    return students,raw,complete
def estimate(t,z,out,summary,selection,version):
    ti=TASKS.index(t);g=2 if t=='n' else 1
    fold=np.random.default_rng(121308).permutation(128//g)%5
    rng=np.random.default_rng(121309+ti)
    W=np.repeat(weights(128//g,seed=121308+ti)/g,g,axis=1)
    src=np.mean([z[:,128*i:128*(i+1)].mean((1,2)) for i in range(3) if i!=ti],axis=0)
    src-=src.mean(-1,keepdims=True)
    z=z[:,128*ti:128*(ti+1)]
    shifts={}
    def place(name,test,c):
        d=shifts.setdefault(name,np.full((len(MS),32,128,2,4),np.nan))
        d[:,:,test]=c[:,:,None,:,:]
    for k in range(5):
        test=np.flatnonzero(np.repeat(fold,g)==k)
        idx=np.array([rng.permutation(np.flatnonzero(fold!=k))[:32] for _ in range(32)])
        q=idx*g+rng.integers(g,size=idx.shape)
        s=rng.integers(2,size=idx.shape)
        assert not np.isin(q//g,test//g).any()
        if version=='original':
            for j in range(32):
                selection.append(dict(task=t,fold=k,run=j+1,local_questions=json.dumps(q[j].tolist()),student_ids=json.dumps(s[j].tolist())))
        d=z[:,q,s,:]
        d-=d.mean(-1,keepdims=True)
        for b in [4,8,16,32]:
            u=d[:,:,:b].mean(2)
            place('b'+str(b),test,u[:,:,None,:])
            if b==8:place('mix8',test,((b*u+4*src[:,None,:])/(b+4))[:,:,None,:])
        each=z[:,q[:,:8],:,:].mean(2)
        each-=each.mean(-1,keepdims=True)
        place('same',test,each)
        place('other',test,each[:,:,::-1,:])
    def metric(a):
        return {'flip':(a.any(-1)!=a.all(-1)).astype(float),'swap':(a[...,2]!=a[...,3]).astype(float)}
    truth=metric(z[:,None,...]>0)
    measured={}
    for arm,offset in shifts.items():
        assert np.isfinite(offset).all() and np.max(abs(offset.sum(-1)))<1.e-10
        a=(z[:,None,...]-offset)>0
        measured[arm]=metric(a)
    measured['other_minus_same']={k:measured['other'][k]-measured['same'][k] for k in truth}
    for arm,res in measured.items():
        tmp=[dict(version=version,task=t,method=arm,run=r+1) for r in range(32)]
        row=dict(version=version,task=t,method=arm,runs=32)
        for k,v in res.items():
            for key,part in [(k,v),(k+'_q15',v[:,:,:,0:1]),(k+'_m7',v[:,:,:,1:])]:
                byrun=part.mean((0,2,3))
                for i,m in enumerate(byrun):tmp[i][key]=float(m)
                pack(row,key,W@part.mean((0,1,3)))
                row[key+'_sd']=float(np.std(byrun,ddof=1))
                assert abs(byrun.mean()-row[key])<1.e-10
            if arm!='other_minus_same':
                diff=v-truth[k]
                pack(row,'delta_'+k,W@diff.mean((0,1,3)))
                for i,m in enumerate(diff.mean((0,2,3))):tmp[i]['delta_'+k]=float(m)
            else:
                for r in tmp:r['delta_'+k]=''
                for suffix in ('','_lo','_hi'):row['delta_'+k+suffix]=''
        out.extend(tmp);summary.append(row)
def main():
    students,raw,complete=inputs()
    out=[];summary=[];selection=[]
    for t in TASKS:
        for version,z in [('original',raw),('extended',complete)]:
            estimate(t,z,out,summary,selection,version)
    baseline=list(csv.DictReader(open('r8_budget.csv',encoding='utf8')))
    for row in summary:
        if row['version']!='original' or row['method'] in ('same','other','other_minus_same'):continue
        arm=row['method'];target=arm[1:] if arm.startswith('b') else '8'
        method='target' if arm.startswith('b') else 'pooled'
        ref=next(r for r in baseline if r['model']=='macro' and r['method']==method and r['task']==row['task'] and r['budget']==target)
        for f in ['flip','swap','delta_flip','delta_flip_lo','delta_flip_hi']:
            assert abs(float(ref[f])-row[f])<1.0e-8,(f,row['task'],arm,ref[f],row[f])
    assert len(out)==1536 and len(selection)==480
    write('cal_runs',out);write('cal_summary',summary);write('cal_selection',selection)
    print('Replayed R8 means and intervals. Verified 32 complete runs per cell.')
if __name__=='__main__':main()
