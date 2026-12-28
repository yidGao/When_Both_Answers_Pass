"""Question-clustered reanalysis of all scores. No model or network calls."""
from pathlib import Path
from collections import Counter
import csv,json
import numpy as np
from r8_eval import MS,read,weights
from r10_analyze import interval,rat
from r12_data import SHA
GROUPS=['joint','center','gap','either']
def write(k,rows):
    with open('r12_'+k+'.csv','w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def table(k):
    with open('r12_'+k+'.csv',encoding='utf8') as f:return list(csv.DictReader(f))
def readpanel(prefix,ms):
    runs=[read(prefix+m) for m in ms]
    first=runs[0]
    for run in runs:
        assert len(run)==len(first)
        for a,b in zip(first,run):assert (a['index'],a['digest'],a['checksum'])==(b['index'],b['digest'],b['checksum'])
    return runs
def arrays(runs,field='scores'):
    keys=list(runs[0][0][field])
    assert all(list(r[field])==keys for m in runs for r in m)
    ar=np.asarray([[[r[field][k] for r in m] for m in runs] for k in keys])
    assert np.isfinite(ar).all() and ar.shape[1:]==(len(runs),len(runs[0]),2,2)
    return dict(zip(keys,ar))
class Panel:
    def __init__(self,ms,runs,raw,domains):
        ref=runs[0];D=[r['digest'] for r in ref]; self.ref=ref
        by={};W=[]
        for j,task in enumerate(domains):
            keys=list(dict.fromkeys(r['digest'] for r in ref if r['task']==task))
            assert not set(keys).intersection(by)
            by.update({d:k+len(by) for k,d in enumerate(keys)})
            n=len(keys)
            W.append(np.rint(weights(n,(1213111 if tuple(domains)==('n','b') else 121320)+j)*n))
        self.w=np.hstack(W);self.size=len(by)
        self.qids=np.array([by[d] for d in D])
        assert len(by)==len(set(D)) and np.all(self.w.sum(1)==len(by)) and (self.w[0]==1).all()
        self.raw=raw
        self.passcount=bc=(raw>0).all(-1).sum(-1)
        self.i,self.j=np.where(bc==1)
        self.q=self.qids[self.j]
        self.m=np.array(ms)[self.i]
        self.rows=[ref[j] for j in self.j];self.dataset=np.array([r['task'] for r in self.rows])
        self.y=np.asarray([r['y'] for r in self.rows])
        self.idx=np.arange(len(self.y))
        self.b=(raw[self.i,self.j,1]>0).all(-1).astype(int)
        self.a=1-self.b
        self.X=x=self.take(raw,False);self.Y=y=self.take(raw)
        assert np.all(x.min(-1)<=0) and np.all(y.min(-1)>0)
        self.stable=np.diff(x,axis=1).ravel()*np.diff(y,axis=1).ravel()>0
        self.good=self.gold(x)
        self.gold_leads=self.stable&(x[self.idx,self.y]>x[self.idx,1-self.y])
        self.center=y.mean(-1)>np.abs(x[:,0]-x[:,1])/2
        self.gap=x.mean(-1)>np.abs(y[:,0]-y[:,1])/2
        self.g=self.center.astype(int)+2*self.gap
        self.pick=self.g==1
        self.one=(self.g==1)|(self.g==2)
        self.all=np.ones_like(self.good)
        self.W=self.w[:,self.q]
    def take(self,arr,reverse=True):return arr[self.i,self.j,(self.b if reverse else self.a)]
    def gold(self,s):
        return (s[self.idx,self.y]>0)&(s[self.idx,1-self.y]<=0)
    def metrics(self,z):
        v=self.take(z)
        return {'restore':self.gold(v),'undo':v.min(-1)<=0,'forward':self.take(z,False).min(-1)>0,
            'both':v.min(-1)>0,'neither':v.max(-1)<=0,'wrong':(v[self.idx,self.y]<=0)&(v[self.idx,1-self.y]>0),
            'loss':v[self.idx,self.y]<=0}
    def count(self,values):
        return np.einsum('ij,j->i',self.W,np.asarray(values,float))
    def compare(self,s,c,mask,metric,label,base=None,mode='other',perq=False):
        # base None means the alternative component, otherwise use a fixed reference.
        use=mask&self.one
        if metric in ('restore','loss'):use=use&self.good
        pred=np.where(self.pick,s,c)
        alt=np.where(self.pick,c,s) if base is None else base
        rows=[];diffs=[]
        for i,name in [(1,'center'),(2,'gap'),(-1,'pooled'),(-2,'balanced')]:
            m=use if i<0 else use&(self.g==i)
            sel=m.astype(float)
            if perq:sel=sel/np.maximum(1,np.bincount(self.q,sel,minlength=self.size)[self.q])
            row=dict(sample=label,measure=metric,reference=mode,group=name,
                     n=m.sum(),questions=len(set(self.q[m])),pred=(m&pred).sum(),alt=(m&alt).sum(),
                     pred_only=(m&pred&~alt).sum(),alt_only=(m&alt&~pred).sum())
            if i!=-2:
                d=rat(self.count(sel*(pred.astype(float)-alt)),self.count(sel))
                diffs.append(d)
            else:d=(diffs[0]+diffs[1])/2.
            interval(row,'adv',d)
            rows.append(row)
        return rows
    def record(self,r):
        x=self.X[r];y=self.Y[r]
        return dict(model=self.m[r],index=self.rows[r]['index'],task=self.dataset[r],digest=self.rows[r]['digest'],
              valid_slot=self.y[r],A=self.a[r],a0=x[0],a1=x[1],b0=y[0],b1=y[1],group=GROUPS[self.g[r]],
              stable=int(self.stable[r]),valid_higher=int(self.gold_leads[r]),eligible=int(self.good[r]))
def summary(p,x):
    return {k:p.metrics(v) for k,v in x.items()}
def grouping(p,ind):
    return dict(n=int(ind.sum()),questions=len(set(p.q[ind])),stable=int((ind&p.stable).sum()),gold_leads=int((ind&p.gold_leads).sum()),
            eligible=int((ind&p.good).sum()),unique=int((ind&p.one).sum()),strict=int((ind&p.one&p.good).sum()))
def math_panel(ms=MS,save=True):
    runs=readpanel('math12_',ms);ref=runs[0];x=arrays(runs)
    assert list(x)==['raw','shared','contrast','full','equal_shared','equal_contrast']
    assert len(ref)==346 and all(r['index']==k for k,r in enumerate(ref))
    for group in runs:
        for r,b in zip(group,ref):
            assert r['layer']==round(.75*r['depth']) and r['replay'] and min(r['ns'],r['nd'])>0
            assert all(b[k]==r[k] for k in ('ids','task','y','same_final','generators','first_error'))
            assert 0<=r['first_error']<r['steps'][1-r['y']]
    p=Panel(ms,runs,x['raw'],list(SHA)); assert p.size==241
    assert len(set(tuple(r['ids']) for r in ref))==346 and sum(r['same_final'] for r in ref)==43
    z=summary(p,x)
    events=[];effects=[];groups=[];byjudge=[];cost=[];quality=[]
    keep_one=set();seen=set()
    for r in ref:
        if r['digest'] not in seen:keep_one.add(r['index']);seen.add(r['digest'])
    finalgood=np.asarray([b['same_final'] for b in p.rows],bool)
    first=np.array([r['index'] in keep_one for r in p.rows])
    no_old=np.array(['Qwen2.5-1.5B-Instruct' not in r['generators'] for r in p.rows])
    no_self=np.array([m!='q7' or 'Qwen2.5-7B-Instruct' not in r['generators'] for m,r in zip(p.m,p.rows)])
    for k in p.idx:
        rec=p.record(k);r=p.rows[k]
        rec.update(valid_id=r['ids'][r['y']],error_id=r['ids'][1-r['y']],valid_generator=r['generators'][r['y']],
                   error_generator=r['generators'][1-r['y']],error_step=r['first_error'],both_final=int(finalgood[k]))
        for op in z:
            for target in ('restore','undo','forward','loss'):rec[op+'_'+target]=int(z[op][target][k])
        events.append(rec)
    for key in ['all']+list(ms)+list(SHA)+['both_final','wrong_final']:
        im=np.ones(len(ms),bool) if key not in ms else np.array(ms)==key
        iq=np.ones(len(ref),bool)
        if key in SHA:iq=np.array([r['task']==key for r in ref])
        if key in ('both_final','wrong_final'):iq=np.array([r['same_final']==(key=='both_final') for r in ref])
        subset=im[p.i]&iq[p.j]
        total=p.passcount[im][:,iq]
        byjudge.append(dict(sample=key,pairs=iq.sum(),unique_items=len(set(p.qids[iq])),scoresets=total.size,
                       never=(total==0).sum(),always=(total==2).sum(),**grouping(p,subset)))
        for j,name in [(i,t) for i,t in enumerate(GROUPS)]+[(-1,'all')]:
            m=subset if j<0 else subset&(p.g==j)
            rr=dict(sample=key,group=name,**grouping(p,m))
            for target in ['forward','undo','restore']:
                mt=m&p.good if target=='restore' else m
                for op,t in z.items():rr[target+'_'+op]=(mt&t[target]).sum()
            groups.append(rr)
    for label,subset in [('all',p.all),('equal_questions',p.all),('first',first),('no_phi',p.m!='ph'),('new_students',no_old),
             ('no_sm',p.m!='sm'),('no_sm_ol',~np.isin(p.m,['sm','ol'])),
             ('no_self',no_self),('both_final',finalgood),('wrong_final',~finalgood),('stable',p.stable),('gold_leads',p.gold_leads),
             ('margin',(p.X.min(-1)<-.5)&(p.Y.min(-1)>.5)),('no_olympiad',p.dataset!='olympiadbench')]+[(k,p.dataset==k) for k in SHA]+[(m,p.m==m) for m in ms]:
        for metric in ['restore','undo','forward']:
            s,c=[z[op][metric] for op in ('shared','contrast')]
            effects.extend(p.compare(s,c,subset,metric,label,perq=label=='equal_questions'))
            if label=='all':
                for base in ('shared','contrast','full'):
                    effects.extend(p.compare(s,c,subset,metric,label,z[base][metric],base))
                effects.extend(p.compare(z['equal_shared'][metric],z['equal_contrast'][metric],subset,metric,label,mode='equal'))
    for label,m in [('eligible',p.one&p.good),('all_exclusive',p.one),('final',p.one&p.good&finalgood)]:
        for a in ('pred','alt','full','equal','other_equal','shared','contrast'):
            row=dict(sample=label,action=a,n=m.sum())
            for metric in ('restore','both','neither','wrong','loss','undo','forward'):
                if a in ('full','shared','contrast'):v=z[a][metric]
                else:
                    k='equal_' if 'equal' in a else ''
                    s,c=z[k+'shared'][metric],z[k+'contrast'][metric]
                    v=np.where(p.pick,s,c) if a in ('pred','equal') else np.where(p.pick,c,s)
                row[metric]=(v&m).sum()
            assert row['n']==sum(row[k] for k in ('restore','both','neither','wrong'))
            cost.append(row)
    # Same-final subset: whole-solution errors invisible when only the answer is graded.
    y=np.array([r['y'] for r in ref])
    slot=np.arange(2)==y[:,None]
    for label,ii in [('all',np.ones(346,bool)),('both_final',np.array([t['same_final'] for t in ref])),('wrong_final',np.array([not t['same_final'] for t in ref]))]:
        base=x['raw'][:,ii];right=slot[ii][None,:,None,:]
        for m,i in [('all',slice(None))]+[(m,slice(j,j+1)) for j,m in enumerate(ms)]:
            vals=base[i];correct=((vals>0)==right)
            quality.append(dict(sample=label,judge=m,n=correct.size//2,correct=correct.sum(),full=correct.all(-1).sum(),
                error_granted=((vals>0)&~right).sum(),valid_granted=((vals>0)&right).sum(),both=(vals>0).all(-1).sum()))
    print('math',byjudge[0])
    for r in effects:
        if r['sample']=='all' and r['reference']=='other' and r['group']!='pooled':
            print(r['measure'],r['group'],r['n'],r['pred'],r['alt'],[round(100*r['adv'+s],2) for s in ('','_lo','_hi')])
    out=dict(math_events=events,math_effects=effects,math_groups=groups,math_panel=byjudge,math_cost=cost,math_accuracy=quality)
    if save:
        assert list(ms)==MS
        for k,v in out.items():write(k,v)
    return out
if __name__=='__main__':math_panel()
