"""Question-clustered analysis of layout perturbations and interchange interventions."""
import json,csv
from pathlib import Path
import numpy as np
R=Path('results')
MS=['m7','q3','q7','q14']
COMMON=['short_prose','ground_prose','short_fields','ground_fields']
def write(name,rows):
    with open('r6_'+name+'.csv','w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:w.writerow({k:round(float(v),8) if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
def read(f):
    return [json.loads(x) for x in f.read_text().splitlines()]
def data(phase,t):
    n=256 if phase=='patch6' else 160
    count={'patch6':36,'render6':23,'transfer6':48,'match6':28}[phase]
    result=[]
    for m in MS:
        records=read(R/f'{phase}_{m}_0_{n}.jsonl')
        assert len(records)==len(set(r['digest'] for r in records))==n
        arr=[r for r in records if r['task']==t]
        assert len(arr)==n//2 and all(len(r['scores'])==count and np.isfinite([v[0] for v in r['scores'].values()]).all() for r in records)
        if result:assert identity(arr)==identity(result[0])
        result.append(arr)
    return result,np.array([r['y'] for r in result[0]])
def identity(rows):return [(r['digest'],r['id'],r['y'],r['position']) for r in rows]
def get(rows,k,field=0):
    return np.array([[[r['scores'][k+str(j)][field] for j in range(2)] for r in model] for model in rows],float)
def pack(row,key,v):
    assert np.isfinite(v).all(),key
    row[key]=v[0]
    row[key+'_lo'],row[key+'_hi']=np.quantile(v[1:],[.025,.975])
def weights(n,seed=12120617):
    s=np.random.default_rng(seed).integers(n,size=(4000,n))
    return np.vstack((np.ones(n),np.bincount((s+np.arange(4000)[:,None]*n).ravel(),minlength=4000*n).reshape(4000,n)))/n
def avg(W,x):return np.einsum('ij,j->i',W,x)
def grade(z,y):
    # Model x item x candidate. Candidate 0 is Yes; positive means accept.
    a=z>0
    pos=np.arange(2)==y[:,None]
    v=(z[...,0]-z[...,1])/2
    return dict(accept=a.all(-1)*1.,reject=(~a).all(-1)*1.,verify=(a==pos).mean(-1),
         wrong_pass=(a*~pos).sum(-1),right_pass=(a*pos).sum(-1),full=(a==pos).all(-1)*1.,
         rank=(np.sign(v)*(1-2*y)+1)/2,u=z.mean(-1),v=v,width=abs(v))
def modifications(end,front,y):
    e=grade(end,y);f=grade(front,y)
    du=f['u']-e['u'];dv=f['v']-e['v']
    return {**{k:f[k]-e[k] for k in e},
           'flip':((front>0)!=(end>0)).mean(-1),'order_change':(np.sign(e['v'])!=np.sign(f['v']))*1.,
           'same_shift':(abs(du)>abs(dv))*1.,'abs_du':abs(du),'abs_dv':abs(dv),
           'new_pp':(1-e['accept'])*f['accept'],'lost_pp':e['accept']*(1-f['accept']),
           'new_by_center':(1-e['accept'])*f['accept']*(f['u']>e['width']),
           'new_by_width':(1-e['accept'])*f['accept']*(e['u']>f['width'])}
def combine(items):
    return {c:np.mean([item[c] for item in items],axis=0) for c in items[0]}
def subtract(a,b):return {k:a[k]-b[k] for k in a}
def effect_rows(meta,vals,W,table):
    for i,m in enumerate(MS+['macro']):
        row=dict(**meta,model=m)
        for k,x in vals.items():
            if m=='macro':pack(row,k,avg(W,x.mean(0)))
            else:
                row[k]=x[i].mean();row[k+'_lo']=row[k+'_hi']=''
        table.append(row)
def render():
    rates=[];effects=[];robust=[];diagnostics=[]
    for t in 'nb':
        d,y=data('render6',t)
        W=weights(len(y))
        assert [r['position'] for r in d[0]]==list(range(3252 if t=='n' else 2664,3332 if t=='n' else 2744))
        cells={};deltas={}
        for form in COMMON+['full_prose']:
            e=get(d,form+'_end');f=get(d,form+'_front')
            cells[form+'_end']=e;cells[form+'_front']=f
            deltas[form]=modifications(e,f,y)
        for layout in ['prose','fields']:
            deltas[layout]=combine([deltas[k+'_'+layout] for k in ('short','ground')])
        deltas['fields_minus_prose']=subtract(deltas['fields'],deltas['prose'])
        deltas['ground_minus_short']=combine([subtract(deltas['ground_'+k],deltas['short_'+k]) for k in ('prose','fields')])
        deltas['all_core']=combine([deltas[k] for k in COMMON])
        for form,effect in deltas.items():
            effect_rows(dict(task=t,condition=form),effect,W,effects)
        c=np.stack([cells[f+'_'+k] for f in COMMON for k in ('end','front')],axis=2)
        a=c>0
        truth=(np.arange(2)==y[:,None])[None,:,None,:]
        comp=np.sign(c[...,0]-c[...,1])
        vals=dict(any_verdict_flip=(a.any(2)!=a.all(2)).any(2)*1.,
            student_flip=(a.any(2)!=a.all(2)).mean(2),
            any_order_change=(np.ptp(comp,axis=2)>0)*1.,
            stable_order_and_flip=((np.ptp(comp,axis=2)==0)&(a.any(2)!=a.all(2)).any(2))*1.,
            both_correct_always=(a==truth).all((2,3))*1.,
            exists_double_pass=a.all(3).any(2)*1.,exists_double_reject=(~a).all(3).any(2)*1.,
            both_error_types=(a.all(3).any(2)&(~a).all(3).any(2))*1.)
        effect_rows(dict(task=t),vals,W,robust)
        cells['bare']=get(d,'bare')
        cells['direct']=np.array([[r['scores']['solve'][0] for r in l] for l in d])[:,:,None]*[1.,-1.]
        for k,x in cells.items():effect_rows(dict(task=t,condition=k),grade(x,y),W,rates)
        for i,m in enumerate(MS):
            diagnostics.append(dict(task=t,model=m,n=len(y),gold_yes=(y==0).sum(),
                greedy_valid=np.mean([v[2]!=0 for r in d[i] for v in r['scores'].values()])))
    write('render',rates);write('sensitivity',effects);write('robust',robust);write('render_audit',diagnostics)
def patch(fresh=False):
    results=[];events=[];deltas=[];audit=[]
    prefix='fresh_' if fresh else ''
    levels=[75] if fresh else [50,75]
    arms=['shared','contrast','full','sham']+(['equal_shared','equal_contrast'] if fresh else [])
    for t in 'nb':
        d,y=data('match6' if fresh else 'patch6',t)
        W=weights(len(y))
        for i,m in enumerate(MS):
            src=f'render6_{m}_0_160.jsonl' if fresh else f'confirm5_{m}_0_256.jsonl'
            old=[r for r in read(R/src) if r['task']==t]
            assert identity(old)==identity(d[i])
            key=('full_prose_' if t=='n' else 'short_prose_') if fresh else ''
            prior=np.array([[[r['scores'][key+pos+str(j)][0] for j in (0,1)] for pos in ('end','front')] for r in old])
            raw=np.stack([get(d,'raw_'+pos)[i] for pos in ('end','front')],axis=1)
            audit.append(dict(task=t,model=m,n=len(y),changes=((raw>0)!=(prior>0)).sum(),
                 greedy_valid=np.mean([v[2]!=0 for r in d[i] for v in r['scores'].values()])))
        def field(key):return np.stack([get(d,key+'_'+pos) for pos in ('end','front')],axis=2)
        base=field('raw');dest=base[:,:,::-1,:]
        def components(a):return a.mean(3),(a[:,:,:,0]-a[:,:,:,1])/2
        u0,v0=components(base);u1,v1=components(dest)
        def calc(a):
            u,v=components(a)
            r={}
            for name,ab,delta in [('u',u-u0,u1-u0),('v',v-v0,v1-v0)]:
                numer=(ab*delta).mean(2);den=(delta**2).mean(2)
                r[name+'_transfer']=np.stack([avg(W,p)/avg(W,q) for p,q in zip(numer,den)])
            changed=(base>0)!=(dest>0)
            moved=(a>0)!=(base>0)
            miss=(a>0)!=(dest>0)
            truth=(np.arange(2)==y[:,None])[None,:,None,:]
            for k,x in [('moved',moved),('disagree_target',miss),('right',(a>0)==truth),
                        ('to_target',changed&moved),('off_target',~changed&moved),
                        ('damage',~changed&moved&((base>0)==truth))]:
                r[k]=np.stack([avg(W,q) for q in x.mean((2,3))])
            return r
        blocks={}
        for tag in ['raw']+[str(l)+'_'+op for l in levels for op in arms]:
            x=field(tag)
            est=calc(x);blocks[tag]=est
            for idx,m in enumerate(MS+['macro']):
                row=dict(task=t,model=m,intervention=tag)
                for k,xstat in est.items():pack(row,k,xstat.mean(0) if m=='macro' else xstat[idx])
                results.append(row)
            for j,source in enumerate(['end','front']):
                source_pair=base[:,:,j];target_pair=dest[:,:,j];after=x[:,:,j]
                for i,m in enumerate(MS):
                    a=(source_pair[i]>0).all(1);b=(target_pair[i]>0).all(1);c=(after[i]>0).all(1)
                    changed=(target_pair[i]>0)!=(source_pair[i]>0)
                    moved=(after[i]>0)!=(source_pair[i]>0)
                    truth=np.arange(2)==y[:,None]
                    events.append(dict(task=t,model=m,source=source,intervention=tag,
                        source_pp=a.sum(),target_pp=b.sum(),after_pp=c.sum(),new_pp=(~a&b).sum(),
                        replicated_pp=(~a&b&c).sum(),extra_pp=(~a&~b&c).sum(),
                        removed_pp=(a&~b).sum(),replicated_removal=(a&~b&~c).sum(),
                        target_flips=changed.sum(),reproduced=(changed&moved).sum(),collateral=(~changed&moved).sum(),
                        damaged=(~changed&moved&((source_pair[i]>0)==truth)).sum()))
        for l in map(str,levels):
            comparisons=[('shared','contrast'),('shared','sham'),('contrast','sham'),('full','raw')]
            if fresh:comparisons.append(('equal_shared','equal_contrast'))
            for a,b in comparisons:
                row=dict(task=t,level=l,treatment=a,control=b)
                for k,x in blocks[l+'_'+a].items():
                    base_stat=blocks['raw' if b=='raw' else l+'_'+b][k]
                    pack(row,k,(x-base_stat).mean(0))
                deltas.append(row)
    write(prefix+'intervention',results);write(prefix+'events',events)
    write(prefix+'intervention_effects',deltas);write(prefix+'patch_audit',audit)
if __name__=='__main__':render();patch();patch(True)
