"""Typeset generated-answer tables from CSV files, including all judges in the current analysis."""
import csv
from pathlib import Path
def read(k):
    with open('r8_'+k+'.csv',encoding='utf8') as f:return list(csv.DictReader(f))
def pick(a,**kw):
    x=[r for r in a if all(r[k]==v for k,v in kw.items())]
    assert len(x)==1,(kw,len(x))
    return x[0]
def pct(x):return '%.1f'%(100*float(x))
def pp(x):return r'$0.0$' if abs(float(x))<1e-10 else r'$%+.1f$'%(100*float(x))
def ci(r,k):return '[$%.1f,%.1f$]'%(100*float(r[k+'_lo']),100*float(r[k+'_hi']))
def line(cols):return ' & '.join(cols)+r'\\'
def main():
    rates=read('rates');joint=read('joint');budget=read('budget');audit=read('judges');pairs=read('pairs')
    proj=read('proj')
    sens=read('sensitivity');hard=read('decoding')
    models=[x['judge'] for x in audit if x['task']=='n']
    names={'q14':'Qwen2.5-14B','q7':'Qwen2.5-7B','q3':'Qwen3-8B','m7':'Mistral-7B','ol':'OLMo 2','sm':'SmolLM2','ph':'Phi-3.5'}
    tasks={'n':'MultiNLI','b':'BoolQ','s':'SQuAD'}
    rows=[];detail=[];srcs=[];out=[]
    def macro(name,value):out.append('\\newcommand{\\'+name+'}{'+str(value)+'}')
    macro('judgecount',len(models));macro('ngraded',format(3072*len(models),','))
    for col,name in [('preserved','oppKeep'),('changed','oppFlip'),('double_pass','oppBoth'),('opposite','oppTotal')]:
        macro(name,sum(int(r[col]) for r in pairs))
    macro('validTokens',format(sum(round(float(r['valid'])*1024) for r in audit),','))
    macro('fullTokens',format(sum(int(r['all_valid']) for r in hard),','))
    macro('decodedFlips',sum(int(r['unique_argmax_flips']) for r in hard))
    macro('pairedSign',sum(int(r['sign_flips']) for r in hard))
    for t,k in tasks.items():
        group=[r for r in rates if r['task']==t and r['model']=='macro']
        raw,other,within=[pick(group,method=m) for m in ['raw','transfer','within']]
        c=pick(joint,target=t)
        small=pick(budget,task=t,model='macro',method='target',budget='8')
        mixed=pick(budget,task=t,model='macro',method='pooled',budget='8')
        for a in [raw,other]:
            b=pick(budget,task=t,model='macro',method=a['method'],budget='0')
            for test in ['flip','swap','accuracy','wrong_pass','right_pass']:
                assert a[test]==b[test],(t,a['method'],test)
        assert abs(float(c['delta_flip'])-float(other['flip'])+float(raw['flip']))<2.e-8
        mini=pick(proj,target=t,model='all',method='minimax',minus='level')
        rows.append(line([k]+[pct(r['flip']) for r in [raw,other,mini,small,within]]+[pct(raw['swap'])]))
        detail.append(line([k,pp(c['delta_flip']),ci(c,'delta_flip'),pp(c['delta_swap']),ci(c,'delta_swap'),
                     pct(raw['accuracy']),pct(other['accuracy']),pct(raw['wrong_pass']),pct(other['wrong_pass']),
                     pct(raw['right_pass']),pct(other['right_pass'])]))
        srcs.append(line([k]+[pct(pick(group,method='from_'+other)['flip']) if other!=t else '--' for other in tasks]+
                 [pct(mixed['flip'])]+[pct(pick(budget,task=t,model='macro',method='target',budget=str(b))['flip']) for b in (4,8,16,32)]))
    modelrows=[]
    for m in models:
        group=[r for r in rates if r['model']==m]
        pair=[r for r in pairs if r['model']==m]
        modelrows.append(line([names[m]]+[pct(pick(group,task=t,method=k)['flip']) for t in tasks for k in ['raw','transfer','within']]+
                 [str(sum(int(r[key]) for r in pair)) for key in ('double_pass','changed','preserved')]))
    for key,rows in [('GenRows',rows),('GenModelRows',modelrows),('GenDetailRows',detail),('GenSourceRows',srcs)]:
        macro(key,'\n'.join(rows))
    prows=[]
    for model,title in [('pilot','Initial four'),('later','Later three'),('all','All judges')]:
        if not any(r['model']==model for r in proj):continue
        r=[pick(proj,target='equal_tasks',model=model,method=m,minus='level') for m in ('raw','transfer','minimax')]
        d=pick(proj,target='equal_tasks',model=model,method='minimax',minus='transfer')
        prows.append(line([title]+['%.2f'%float(h['var']) for h in r]+[pct(h['flip']) for h in r]+[pp(d['flip']),ci(d,'flip')]))
    macro('ProjectionRows','\n'.join(prows))
    if len(models)==7 and Path('r8_follow.csv').exists():
        dev=read('device');follow=read('follow')
        macro('pairedDevices',format(sum(int(x['verdicts']) for x in dev),','))
        macro('deviceErrors',sum(int(x['disagree']) for x in dev))
        macro('deviceModels',len(set(x['model'] for x in dev)))
        macro('secondCap',sum(int(x['still_capped']) for x in read('lengths')))
        checks=[]
        for t,title in tasks.items():
            flat=[]
            for mode in ('finished','nonself','extended'):
                src=follow if mode=='extended' else [r for r in sens if r['subset']==mode]
                flat.extend([pct(pick(src,task=t,method=k)['flip']) for k in ('raw','transfer')])
            checks.append(line([title]+flat))
        macro('FollowRows','\n'.join(checks))
    Path('tables/generated/generated_numbers.tex').write_bytes(('\n'.join(out)+'\n').encode('ascii'))
if __name__=='__main__':main()
