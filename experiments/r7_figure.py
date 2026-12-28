"""Regenerate the data lines of the embedded ACL figure from the four-model panel."""
import csv
from pathlib import Path
data=[r for r in csv.DictReader(open('r7_panel7_effects.csv')) if r['model']=='macro' and r['condition'] in ['00','01','10','11']]
assert len(data)==8 and all(r['models']=='4' for r in data)
lines=[]
for r in data:
    idx=['00','01','10','11'].index(r['condition'])
    p,l,h=[float(r['accept'+s])*100 for s in ('','_lo','_hi')]
    assert -21<l<=p<=h<17
    y=3-idx+(.15 if r['task']=='n' else -.15)
    color='marine' if r['task']=='n' else 'oxide'
    lines.append(r'\draw[%s,thick,|-|] (%.4f,%.2f) -- (%.4f,%.2f);'%(color,l,y,h,y))
    mark='circle[radius=2.0pt]' if r['task']=='b' else '++(-2.1pt,-2.1pt) rectangle ++(4.2pt,4.2pt)'
    lines.append(r'\fill[%s] (%.4f,%.2f) %s;'%(color,p,y,mark))
Path('tables/generated/layout_points.tex').write_bytes(('\n'.join(lines)+'\n').encode('ascii'))
