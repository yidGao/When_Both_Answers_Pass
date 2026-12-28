"""Rebuild tables from original scores. Local Python and NumPy are sufficient."""
from pathlib import Path
import csv,math,json,hashlib
import r8_eval,r8_sensitivity,r8_budget,r8_project,r8_follow,r8_device,r8_paper
def check():
    def read(k):
        with open('r8_'+k+'.csv',encoding='utf8') as f:return list(csv.DictReader(f))
    def get(k,**kw):
        sel=[x for x in read(k) if all(x[a]==b for a,b in kw.items())]
        assert len(sel)==1,(k,kw)
        return sel[0]
    for k in ('n','b','s','equal_tasks'):
        x=get('proj',target=k,method='transfer',minus='raw',model='all')
        y=get('joint',target=k)
        for f in ('flip','swap'):
            for suffix in ('','_lo','_hi'):
                assert abs(float(x[f+suffix])-float(y['delta_'+f+suffix]))<2.e-8
        if k in r8_eval.TASKS:
            for method in ('raw','transfer'):
                z=get('rates',task=k,model='macro',method=method)
                u=get('proj',target=k,model='all',method=method,minus='level')
                for field in ['flip','accuracy','wrong_pass','right_pass','swap']:
                    assert abs(float(z[field])-float(u[field]))<=1.1e-8
            for method in ['raw','transfer','within']:
                for field in ('flip','swap','accuracy'):
                    base=get('rates',task=k,model='macro',method=method)
                    ext=get('follow',task=k,method=method)
                    assert abs(float(ext[field])-float(base[field])-float(ext['delta_'+field]))<2e-8
    assert len(read('judges'))==21 and all(r['device']=='cuda' for r in read('judges'))
    pairs=read('pairs')
    orig=get('opposing_macro',scenario='original')
    for a,b in [('opposite','opposite'),('flip','changed'),('preserved','preserved'),('double_pass','double_pass')]:
        assert sum(int(r[b]) for r in pairs)==int(orig[a])
    assert int(orig['opposite'])==301
    assert sum(int(r['n']) for r in read('lengths'))==214
    assert int(get('opposing_macro',scenario='both_finished')['opposite'])==84
    # Score examples in the text, including the reference position comparison.
    r=r8_eval.read('grade8_q7')[186]
    assert r['id']==603 and r['task']=='b' and r['y']==0
    assert [round(r['scores'][k][0],3) for k in ['q15_last','q15_first','m7_last','m7_first']]==[-1.,3.,14.75,12.625]
    print('All cross-checks passed')
def main():
    ms=r8_eval.MS
    print('Reading GPU scores',r8_eval.panel(ms),flush=True)
    r8_eval.compute(ms)
    r8_sensitivity.experiment(ms)
    r8_budget.experiment(ms)
    r8_device.main()
    r8_follow.main()
    for ext in (False,True):r8_project.run(ms,ext)
    check()
    r8_paper.main()
if __name__=='__main__':main()
