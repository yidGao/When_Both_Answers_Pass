"""Generate table bodies directly from paired estimates. Counts are single-run results."""
from r11_check import table,item
from r8_eval import MS
from pathlib import Path
names=['Mistral-7B','Qwen3-8B','Qwen2.5-7B','Qwen2.5-14B','OLMo 2','SmolLM2','Phi-3.5']
def vals(r,k='adv'):
    mu,l,h=[100*float(r[k+suffix]) for suffix in ('','_lo','_hi')]
    return [f'$'+f'{mu:.2f}'+'$',f'$[{l:.2f},{h:.2f}]$']
def num(x):return str(int(float(x)))
def main():
    fx=table('effects');groups=table('groups');cost=table('cost')
    judges=table('judges');down=table('downstream')
    macros=[]
    def emit(name,lines):
        rows=[' & '.join(map(str,z))+r'\\' for z in lines]
        macros.append('\\newcommand{\\'+name+'}{'+'\n'.join(rows)+'}')
    def row(what,comp='main',sample='all',group='balanced'):
        return item(fx,sample=sample,comparison=comp,outcome=what,group=group)
    for what,tag in [('undo','UndoEleven'),('restore','RestoreEleven')]:
        out=[]
        for g,l in [('center','Center'),('gap','Gap'),('balanced','Equal wt.')]:
            v=row(what,group=g)
            if g=='balanced':
                out.append([l,'','','',*vals(v)])
            else:
                out.append([l,v['n'],num(v['pick']),num(v['other']),*vals(v)])
        emit(tag,out)
    rows=[]
    for key,title in zip(MS+['all'],names+['Total']):
        def rr(g,o):return item(groups,judge=key,group=g,depth='main',outcome=o)
        j=item(judges,model=key)
        r=[title,j['switches'],j['stable']]
        for g in ('center','gap'):
            v=rr(g,'undo')
            r+=[v['n'],v['s'],v['c']]
        strict=[rr(g,'restore') for g in ('center','gap')]
        r+=[sum(int(t['n']) for t in strict),int(strict[0]['s'])+int(strict[1]['c']),
            int(strict[0]['c'])+int(strict[1]['s']),sum(int(t['full']) for t in strict)]
        rows.append(r)
    emit('JudgesEleven',rows)
    rows=[]
    for g,l in [('center','Center only'),('gap','Gap only'),('either','Either'),('joint','Both needed'),('all','All')]:
        r=[l]
        for outcome in ('forward','undo','restore'):
            q=item(groups,judge='all',group=g,depth='main',outcome=outcome)
            if outcome!='undo':r.append(q['n'])
            r+=[q['s'],q['c'],q['full']]
        rows.append(r)
    emit('GroupsEleven',rows)
    rows=[]
    for title,cond,sample in [('50\\%','mid','all'),('75\\%','main','all'),('87.5\\%','late','all'),
            ('Equal lengths','equal','all'),('Other passage','donor','all'),('Cross, mean','cross_mean','all'),
            ('Cross, either sign','cross_any','all'),('Both signs','cross_symmetric','all'),('Reverse sign','reverse_sign','all'),
            ('Always shared','shared','all'),('Always contrast','contrast','all'),('Full vector','full','all'),
            ('No Phi','main','no_phi'),('No Mistral','main','no_self'),('No Phi or Mistral','main','no_phi_self'),
            ('Stable rank','main','stable'),('Cutoff margin','main','clear'),('Test margin','main','substitutions'),
            ('Argmax','main','argmax'),('MultiNLI','main','n'),('BoolQ','main','b')]:
        r=[title]
        for out in ['undo','restore']:
            q=row(out,cond,sample,'pooled')
            fmt=(lambda z:f'{float(z):.1f}') if cond=='cross_mean' else num
            r+=[q['n'],fmt(q['pick']),fmt(q['other']),*vals(row(out,cond,sample))]
        rows.append(r)
    emit('ChecksEleven',rows)
    rows=[]
    for k,n in [('main','75\\%'),('mid','50\\%'),('late','87.5\\%'),('equal','Equal'),('donor','Donor'),('full','Full')]:
        for arm,label in [('pick','Pick'),('other','Alt.')]:
            if k in ('donor','full') and arm=='pick':continue
            q=item(cost,sample='clean',group='all',comparison=k,arm=arm)
            rows.append([n+' '+label if k not in ('donor','full') else n]+[q[l] for l in ('restore','both','neither','wrong')])
    emit('CostEleven',rows)
    rows=[]
    for metric,title in [('switch','Switch'),('flip','Flip'),('correct','Accuracy'),('perfect','All correct')]:
        for key,title2 in [('all','All'),('no_phi','No Phi'),('n','MultiNLI'),('b','BoolQ')]:
            q=item(down,mode='same',sample=key,metric=metric)
            r=[title,title2,q['n']]+[f'{float(q[t])*100:.2f}' for t in ('before','after')]+vals(q,'delta')
            rows.append(r)
    emit('CalEleven',rows)
    Path('tables/generated/numbers11.tex').write_bytes(('\n'.join(macros)+'\n').encode('utf8'))
if __name__=='__main__':main()
