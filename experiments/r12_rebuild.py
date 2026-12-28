"""Recreate all round 12 data tables from archived scores, without GPU or network."""
from r12_analyze import math_panel,table
from r12_instruction import instruction
from r12_sites import lin_panel
from r12_stability import run
from r12_audit import audit
from r12_paper import main,one
def check():
    for task,n,p,a in [('math',112,88,6),('bar',55,32,7)]:
        r=one(table(task+'_effects'),sample='all',measure='restore',reference='other',group='balanced')
        assert tuple(int(r[k]) for k in ['n','pred','alt'])==(n,p,a)
        assert int(r['adv_draws'])==4000
        c=one(table(task+'_cost'),sample='eligible',action='pred')
        assert c['restore']==r['pred']
        assert sum(int(c[k]) for k in ('both','neither','wrong','restore'))==n
    for name,p,a in [('actual',40,8),('local',37,6),('via_a',37,7),('via_e',3,1),('equal_f',17,6),('equal_a',6,2)]:
        r=one(table('residual_effects'),sample='all',measure='restore',group='balanced',reference=name)
        assert (int(r['n']),int(r['pred']),int(r['alt']))==(66,p,a)
    assert sum(int(r['batches_rerun']) for r in table('linear_audit'))==20
    assert sum(int(r['after']) for r in table('reclassified') if r['subset']=='removed')==83
if __name__=='__main__':
    math_panel()
    instruction()
    lin_panel()
    run()
    audit()
    check()
    main()
    print('Round 12 replay succeeded.')
