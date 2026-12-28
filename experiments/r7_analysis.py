"""Reproduce round 7. Each bootstrap draw retains all models and claims sharing a passage."""
import csv,json,sys
from pathlib import Path
from r6_analysis import np,MS,read,grade,combine,subtract,modifications,get,weights,avg,R,pack
def save(k,rows):
    path=Path('r7_'+k+'.csv')
    with path.open('w',newline='',encoding='utf8') as f:
        wr=csv.DictWriter(f,list(rows[0]))
        wr.writeheader()
        for r in rows:
            wr.writerow({k:round(float(v),8) if isinstance(v,(float,np.floating)) else v for k,v in r.items()})
def load(phase,ms,t):
    size,count={'natural7':(160,8),'panel7':(448,38),'render6':(160,23)}[phase]
    all_rows=[]
    for m in ms:
        rows=read(R/f'{phase}_{m}_0_{size}.jsonl')
        assert len(rows)==size and len(set((r['task'],r['id']) for r in rows))==size
        assert all(len(r['scores'])==count and np.isfinite(list(r['scores'].values())).all() for r in rows)
        inp=[r for r in rows if r['task']==t]
        def ident(x):return [(r['digest'],r['id'],r.get('ids'),r.get('y',0)) for r in x]
        if all_rows:assert ident(all_rows[0])==ident(inp)
        all_rows.append(inp)
    y=np.array([r.get('y',0) for r in inp])
    pair=2 if phase=='panel7' and t=='n' else 1
    if pair==2:
        assert len(inp)==320 and all(a['ids']==b['ids'] and a['digest']==b['digest'] and (a['y'],b['y'])==(0,1) for a,b in zip(inp[::2],inp[1::2]))
    if phase=='panel7':assert y.sum()==len(inp)//2
    n=len(inp)//pair
    assert n==len(set(r['digest'] for r in inp))
    return all_rows,y,np.repeat(weights(n,12120713)/pair,pair,axis=1)
def effect(out,ms,W,t,label,vals):
    for i,m in enumerate(ms+['macro']):
        r=dict(task=t,condition=label,model=m,models=len(ms),questions=W.shape[1])
        for k,z in vals.items():
            if m=='macro':pack(r,k,avg(W,z.mean(0)))
            else:r[k]=z[i].mean();r[k+'_lo']=r[k+'_hi']=''
        out.append(r)
def robust(out,ms,W,t,tag,V,y,greedy):
    # model x question x writing x answer
    z=np.stack(V,axis=2)
    diff=z[...,0]-z[...,1]
    strict=(diff.min(-1)>0)|(diff.max(-1)<0)
    correct=(diff*(1-2*y)[None,:,None]>0).all(-1)
    def flipped(a):return (a.any(2)!=a.all(2)).any(2)
    changed=flipped(z>0)
    def robust_flip(q):return ((z.min(2)<-q)&(z.max(2)>q)).any(-1)
    f=flipped(np.stack(greedy,axis=2)>0)
    for i,m in enumerate(ms+['macro']):
        sel=[i] if m!='macro' else list(range(len(ms)))
        r=dict(task=t,condition=tag,model=m,models=len(ms),pairs=changed[sel].size,
               changed=changed[sel].sum(),preserved=(changed&strict)[sel].sum(),
               correct=(changed&correct)[sel].sum(),flipped_greedy=f[sel].sum(),
               changed_margin_half=robust_flip(.5)[sel].sum())
        def stat(v):return avg(W,v[sel].mean(0))
        for k,zv in [('any',changed),('preserved_rate',strict&changed),('strict',strict),
                     ('order_change',np.ptp(np.sign(diff),axis=2)>0),('any_greedy',f),('any_margin_half',robust_flip(.5))]:
            pack(r,k,stat(zv))
        for k,num,den in [('conditional',changed&strict,changed),('conditional_correct',changed&correct,changed),
                           ('conditional_margin_half',robust_flip(.5)&strict,robust_flip(.5))]:
            d=stat(den)
            if d[0]:
                v=stat(num)[d>0]/d[d>0]
                if len(v)>1:pack(r,k,v);continue
            r[k]=r[k+'_lo']=r[k+'_hi']=''
        out.append(r)
def audits(ms,t,d):
    out=[]
    for m,rows in zip(ms,d):
        a=np.array([v for r in rows for v in r['scores'].values()])
        out.append(dict(task=t,model=m,device=rows[0].get('device','cuda'),n=len(a),valid=(a[:,2]!=0).mean(),
                        sign_agree=((a[:,0]>0)==(a[:,2]>0)).mean(),ties=(a[:,0]==0).sum()))
    return out
def behavior(ms,phase):
    out=[];delta=[];rb=[];audit=[];tr=[];trd=[];split=[]
    for t in ('n' if phase=='natural7' else 'nb'):
        d,y,W=load(phase,ms,t)
        audit+=audits(ms,t,d)
        def check(tag,keys):robust(rb,ms,W,t,tag,[get(d,k) for k in keys],y,[get(d,k,2) for k in keys])
        if phase=='natural7':
            names=['plain','answer','source_first','source_last']
            check('four',names);check('swap',names[-2:])
            for k in names:effect(out,ms,W,t,k,grade(get(d,k),y))
            for a,b in [('plain','answer'),('plain','source_first'),('plain','source_last'),('source_last','source_first')]:
                effect(delta,ms,W,t,a+'_to_'+b,modifications(get(d,a),get(d,b),y))
            continue
        if phase=='render6':
            check('eight',[f'{s}_{k}_{p}' for s in ('short','ground') for k in ('fields','prose') for p in ('end','front')])
            continue
        keys=[f'{s}_{k}_{p}' for s in ('short','ground') for k in ('00','11') for p in ('end','front')]
        check('eight',keys)
        check('sixteen',keys+[k.replace('00','01').replace('11','10') for k in keys])
        effect(out,ms,W,t,'bare',grade(get(d,'bare'),y))
        mod={}
        for name in ['full']+[f'{s}_{k}' for s in ('short','ground') for k in ('00','01','10','11')]:
            a,b=[get(d,name+'_'+pos) for pos in ['end','front']]
            for pos,x in [('end',a),('front',b)]:effect(out,ms,W,t,name+'_'+pos,grade(x,y))
            mod[name]=modifications(a,b,y)
        for k in ('00','01','10','11'):mod[k]=combine([mod[s+'_'+k] for s in ('short','ground')])
        def sub(i,j):return subtract(mod[i],mod[j])
        mod['joint']=sub('11','00')
        mod['headers']=combine([sub('10','00'),sub('11','01')])
        mod['newline']=combine([sub('01','00'),sub('11','10')])
        mod['interaction']=subtract(sub('11','01'),sub('10','00'))
        for name,x in mod.items():
            effect(delta,ms,W,t,name,x)
            if name in ('joint','headers','newline','full','short_00'):
                for j in [0,1]:
                    mask=y==j
                    effect(split,ms,weights(mask.sum(),12120713+j),t,name+['_yes','_no'][j],{k:z[:,mask] for k,z in x.items()})
        train=np.stack([np.load(R/f'transfer6_{m}_0_160.npz')['train'].reshape(2,128,2,2)[int(t=='b')] for m in ms])
        mu=train.mean((1,3))
        offset=mu-mu.mean(1,keepdims=True)
        for style,name in [('matched','full' if t=='n' else 'short_00'),('other','short_00' if t=='n' else 'full')]:
            raw=[get(d,name+'_'+pos) for pos in ('end','front')]
            results={}
            for method,delta_mu in [('raw',0*mu),('offset',offset),('center',mu)]:
                a,b=[z-delta_mu[:,j,None,None] for j,z in enumerate(raw)]
                vals=combine([grade(a,y),grade(b,y)])
                vals.update(flip=((a>0)!=(b>0)).mean(-1))
                results[method]=vals
                effect(tr,ms,W,t,style+'_'+method,vals)
                if method!='raw':effect(trd,ms,W,t,style+'_'+method,subtract(vals,results['raw']))
    for tag,rows in [('rates',out),('effects',delta),('robust',rb),('audit',audit),('calibration',tr),('calibration_delta',trd),('by_gold',split)]:
        if rows:save(phase+'_'+tag,rows)
if __name__=='__main__':
    phase=sys.argv[1]
    ms=sys.argv[2:] or MS
    assert phase in ('render6','natural7','panel7') and set(ms)<=set(MS)
    behavior(ms,phase)
