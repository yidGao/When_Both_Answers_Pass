"""Generate single-run effect sizes, paired intervals and dose counts from audited CSVs."""
from pathlib import Path
from r10_check import table
from r8_paper import pick,line
from r8_eval import MS,read

def main():
    t=table('effects');f=table('frame_effects');locked=table('transport')
    summary=table('groups');changed=table('frame_groups')
    models=table('judges');trans=table('slopes')
    names=['Mistral-7B','Qwen3-8B','Qwen2.5-7B','Qwen2.5-14B','OLMo 2','SmolLM2','Phi-3.5']
    out=[]
    def emit(name,rows):out.append('\\newcommand{\\'+name+'}{'+'\n'.join(rows)+'}')
    def fmt(v,key='adv',d=2,scale=100,adjust=False):
        def num(k):return f'{float(v[key+k])*scale:.{d}f}'
        k='adj' if adjust else ''
        return ['$'+num('')+'$',r'$['+num('_'+k+'lo')+','+num('_'+k+'hi')+']$']
    primary=[]
    for z,k in [(t,'all'),(t,'equal'),(locked,'changed')]:
        for g,h in [('center','Center'),('gap','Gap')]:
            if z is locked:
                r=pick(z,sample='all',comparison=k,group=g)
                a=r['chosen']
            else:
                r=pick(z,sample=k,group=g)
                a=r['matched']
            primary.append(line([h,r['n'],a,r['other']]+fmt(r)))
    emit('CoreRows',primary[:2]);emit('EqRows',primary[2:4]);emit('LockedRows',primary[4:])
    checks=[]
    for key,label in [('all','All'),('stable','Same rank'),('gold','Gold leads'),('positive','Positive center'),('margin','Clear cutoff'),('hard','Clear substitutions'),
                      ('no_phi','Exclude Phi'),('no_self','Exclude Mistral'),('argmax_hit','Argmax'),('n','MultiNLI'),('b','BoolQ'),('undo','Reverse')]:
        a,b,c=(pick(t,group=g,sample=key) for g in ['center','gap','balanced'])
        checks.append(line([label,a['n'],a['matched'],a['other']]+fmt(a)+[b['n'],b['matched'],b['other']]+fmt(b)+fmt(c)))
    emit('CheckRows',checks)
    layers=[]
    for m,name in zip(MS,names):
        a,b,c=(pick(models,group=g,model=m) for g in ['center','gap','all'])
        s,d=(pick(trans,model=m,op=k) for k in ('equal_shared','equal_contrast'))
        layers.append(line([name,c['n'],c['stable']]+[x[k] for x in (a,b) for k in ('n','shared','contrast')]+
                ['%.3f'%(float(s['center'])-float(d['center'])),'%.3f'%(float(d['gap'])-float(s['gap']))]))
    emit('ModelTenRows',layers)
    for data,cmd in [(summary,'OriginalTen'),(changed,'ChangedTen')]:
        raw=[]
        for g,label in [('center','Center only'),('gap','Gap only'),('either','Either'),('joint','Both needed'),('all','Total')]:
            r=pick(data,group=g)
            raw.append(line([label]+[r[k] for k in ('n','stable','shared','contrast','full','equal_shared','equal_contrast','rms_shared','rms_contrast','undo_shared','undo_contrast','sham')]))
        emit(cmd,raw)
    rows=[]
    for label,key in [('Original','original'),('Relabeled','changed'),('Relabeled, equal length','changed_equal'),('Relabeled, new passes','gain')]:
        a,b,c=(pick(locked,group=g,sample='all',comparison=key) for g in ['center','gap','balanced'])
        rows.append(line([label,a['chosen'],a['other']]+fmt(a)+[b['chosen'],b['other']]+fmt(b)+fmt(c)))
    emit('TransferTenRows',rows)
    assert len(table('events'))==176 and len(table('frame_events'))==187
    r=next(r for r in read('route10_q7') if r['index']==481)
    assert (r['id'],r['label'],r['y'])==(3699,1,1)
    assert [[round(x,2) for x in r['scores'][key][0]] for key in ['raw','shared','contrast']]==[[-1,10.25],[-.5,10.75],[1,7]]
    assert [round(x,2) for x in r['scores']['raw'][1]]==[2.25,7.5]
    Path('tables/generated/numbers10.tex').write_bytes(('\n'.join(out)+'\n').encode('ascii'))
if __name__=='__main__':main()
