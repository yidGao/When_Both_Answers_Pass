"""Recompute every mean +/- SD from all run-level measurements, and keep CIs separate."""
import csv, statistics as st
from pathlib import Path
from r8_paper import read as older, pick, line

def read(name):
    with open('r9_'+name+'.csv',encoding='utf8') as f:return list(csv.DictReader(f))
def fmt(x,d=2):return f'{float(x):.{d}f}'
def pct(x):return fmt(100*float(x))
def repeat(rows,key,summary,scale=100,d=2,sign=False):
    v=[float(r[key]) for r in rows]
    assert len(v)==int(summary['runs']) and abs(st.mean(v)-float(summary[key]))<1e-9
    assert abs(st.stdev(v)-float(summary[key+'_sd']))<1e-9
    mean=fmt(st.mean(v)*scale,d)
    if sign and st.mean(v)>0:mean='+'+mean
    return r'\meanstd{'+mean+'}{'+fmt(st.stdev(v)*scale,d)+'}'
def ci(r,key):
    return r'$['+pct(r[key+'_lo'])+','+pct(r[key+'_hi'])+']$'
def main():
    rows=[];srcs=[];transfer=[[],[]];effects=[];patch=[];checks=[];out=[]
    def macro(name,lines):
        cmd='renewcommand' if name.startswith('Gen') else 'newcommand'
        out.append('\\'+cmd+'{\\'+name+'}{'+'\n'.join(lines)+'}')
    rates=older('rates')
    cal=read('cal_runs');summary=read('cal_summary')
    for t,title in [('n','MultiNLI'),('b','BoolQ'),('s','SQuAD')]:
        def rate(m):return pct(pick(rates,model='macro',task=t,method=m)['flip'])
        def sel(m,v='original'):
            r=pick(summary,task=t,method=m,version=v)
            a=[row for row in cal if row['task']==t and row['version']==v and row['method']==m]
            assert [int(row['run']) for row in a]==list(range(1,33))
            return repeat(a,'flip',r,sign=m=='other_minus_same')
        rows.append(line([title,rate('raw'),rate('transfer'),sel('b8'),rate('within')]))
        srcs.append(line([title]+['--' if k==t else rate('from_'+k) for k in 'nbs']+[sel(key) for key in ('mix8','b4','b8','b16','b32')]))
        for j,v in enumerate(('original','extended')):
            res=pick(summary,task=t,version=v,method='other_minus_same')
            for k in range(1,33):
                def f(m):return float(pick(cal,task=t,version=v,run=str(k),method=m)['flip'])
                assert abs(f('other')-f('same')-f('other_minus_same'))<1e-10
            base=rate('raw') if not j else pct(pick(older('follow'),method='raw',task=t)['flip'])
            transfer[j].append(line([title,base,sel('b8',v),sel('same',v),sel('other',v),sel('other_minus_same',v),ci(res,'flip')]))
    donors=read('donor_runs')
    assert len(set(x['seed'] for x in donors))==8
    labels={'full':'Full','sham':'Shifted','shared':'Shared','contrast':'Contrast','equal_shared':'Shared (eq.)','equal_contrast':'Contrast (eq.)','donors':'Other passage'}
    for r in read('summary'):
        if r['method']=='donors':vals=[repeat(donors,k,r,1,3 if k!='hit' else 2) for k in ('center','gap','hit')]
        else:vals=[r'\plainstat{'+fmt(r[k],3)+'}' for k in ('center','gap')]+[str(int(float(r['hit'])))]
        patch.append(line([labels[r['method']]]+vals))
    for r in read('routes')[:5]:
        s=pick(read('routes'),cohort='generated',group=r['group'])
        label={'center':'Center only','width':'Gap only','either':'Either','joint':'Both needed','all':'All'}[r['group']]
        if label=='All':effects.append(r'\midrule')
        effects.append(line([label]+[x[k] for x in (r,s) for k in ('count','shared','contrast')]))
    tab=read('patch')
    for r,model in zip(read('device'),['Mistral-7B','Qwen3-8B','Qwen2.5-7B','Qwen2.5-14B','OLMo 2','SmolLM2','Phi-3.5']):
        def stat(m):return pick(tab,model=r['model'],method=m)
        checks.append(line([model,r['layer']+'/'+r['depth'],r['new_switch']]+
                        [stat(m)['hit'] for m in ('shared','contrast')]+
                        ['$'+fmt(stat(m)[x],3)+'$' for x in ('center','gap') for m in ('equal_shared','equal_contrast')]))
    arms=read('ablation')
    diffs=read('matched_delta')
    display={'generated':'Generated','template':'Template','bare':'One word','position':'Template'}
    matched=[]
    for name in ['generated','bare','template','position']:
        r=pick(arms,case=name,model='macro')
        assert int(r['n'])==301
        if name=='generated':d=['--','--']
        else:
            cmp=pick(diffs,case=name)
            assert cmp['ref']==('template' if name=='position' else 'generated')
            d=['$%+.2f$'%(100*float(cmp['delta'])),ci(cmp,'delta')]
        matched.append(line([display[name],'Short answer' if name=='position' else 'Source',pct(r['share'])]+d+
                            [r['switch'],r['shared'],r['contrast']]+[fmt(r[k],3) for k in ('tu_diff','tv_diff')]))
    macro('AblationRows',matched)
    audit=read('same_input')
    macro('RebatchCount',[str(sum(int(r['changed']) for r in audit))])
    for key,lines in [('GenRows',rows),('GenSourceRows',srcs),('SwapRows',transfer[0]),('MoreRows',transfer[1]),
                       ('PatchRows',patch),('RouteRows',effects),('JudgeRows',checks)]:macro(key,lines)
    Path('tables/generated/numbers9.tex').write_bytes(('\n'.join(out)+'\n').encode('ascii'))
if __name__=='__main__':main()
