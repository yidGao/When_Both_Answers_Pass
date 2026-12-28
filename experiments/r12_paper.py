"""Produce the new LaTeX rows exclusively from the released CSV tables."""
from r12_analyze import table,MS,Path
def one(rows,**f):
    z=[r for r in rows if all(r[k]==v for k,v in f.items())]
    assert len(z)==1,f
    return z[0]
def fmt(r,key='adv'):
    return ['$%.2f$'%(100*float(r[key])), '$[%.2f,%.2f]$'%(100*float(r[key+'_lo']),100*float(r[key+'_hi']))]
def main(flow=True):
    tex=[]
    def macro(name,data):
        lines=[' & '.join(str(a) for a in row)+r'\\' for row in data]
        tex.append('\\newcommand{\\'+name+'}{'+'\n'.join(lines)+'}')
    effects={task:table(task+'_effects') for task in ['math','bar']}
    def effect(task,measure='restore',sample='all',reference='other',group='balanced'):
        return one(effects[task],sample=sample,measure=measure,reference=reference,group=group)
    for task,tag in [('math','MathRestored'),('bar','BarRestored')]:
        rows=[]
        for group,title in [('center','Center'),('gap','Gap'),('balanced','Equal wt.')]:
            r=effect(task,group=group)
            assert int(r['adv_draws'])==4000
            rows.append([title]+([r[k] for k in ('n','pred','alt')] if group!='balanced' else ['','',''])+fmt(r))
        macro(tag,rows)
    names=['Mistral-7B','Qwen3-8B','Qwen2.5-7B','Qwen2.5-14B','OLMo 2','SmolLM2','Phi-3.5','All']
    rows=[]
    for m,name in zip(list(MS)+['all'],names):
        row=[name]
        for task in effects:
            r=one(table(task+'_panel'),sample=m)
            x=effect(task,sample=m)
            row.extend([r['n'],r['stable'],r['gold_leads'],r['unique'],r['strict'],x['pred'],x['alt']])
        rows.append(row)
    macro('ExternalJudges',rows)
    for task,tag,items in [
        ('math','MathChecks',[('Fixed shared','all','shared'),('Fixed contrast','all','contrast'),('Full change','all','full'),('Matched lengths','all','equal'),('One pair per problem','first','other'),('Omit earlier student','new_students','other'),('Omit Phi','no_phi','other'),('Omit SmolLM2 and OLMo 2','no_sm_ol','other'),('Outside OlympiadBench','no_olympiad','other'),('Valid solution leads','gold_leads','other')]),
        ('bar','BarChecks',[('Fixed shared','all','shared'),('Fixed contrast','all','contrast'),('Full change','all','full'),('Matched lengths','all','equal'),('Omit Phi','no_phi','other'),('Adversarial','Adversarial','other'),('Reference leads','gold_leads','other')])]:
        rows=[]
        for title,sample,ref in items:
            r=effect(task,sample=sample,reference=ref)
            assert int(r['adv_draws'])>3900
            rows.append([title]+[r[k] for k in ('questions','n','pred','alt')]+fmt(r)+[r['adv_draws']])
        macro(tag,rows)
    rows=[]
    for task in ['math','bar']:
        for measure in ['forward','undo','restore']:
            r=effect(task,measure)
            rows.append([{'math':'Math','bar':'Instructions'}[task],measure.capitalize(),r['n'],r['pred'],r['alt'],r['pred_only'],r['alt_only']]+fmt(r)+['$[%.2f,%.2f]$'%(100*float(r['adv_adjlo']),100*float(r['adv_adjhi']))])
    macro('ExternalSummary',rows)
    rows=[]
    for c,lab in [('s','Shared'),('c','Contrast'),('full','Full')]:
        for m,title in [('identity','No change'),('common','Mean slope'),('local','Local slope'),('empirical','Sum')]:
            if m=='empirical' and c!='full':continue
            r=one(table('linear'),component=c,sample='all',model=m)
            rows.append([lab,title,'%.3f'%float(r['mae']),'%.3f'%float(r['r2zero']),'%.2f'%(100*float(r['agreement'])),r['moved'],r['called'],r['true_moves']])
    macro('LinearChecks',rows)
    if flow:
        rows=[]
        for k,lab in [('actual','Original'),('local','Local slope'),('common','Mean slope'),('early','$E$'),('attn','$A$'),('ff','$F$'),('omit_ff','$E+A$'),('omit_attn','$E+F$'),('equal_a','Matched $A$'),('equal_f','Matched $F$'),('via_a','Swap attention'),('via_e','Swap state')]:
            r=one(table('residual_effects'),sample='all',reference=k,measure='restore',group='balanced')
            a=one(table('agreement'),approach=k,measure='restore',part='all',arm='pred')
            assert r['pred']==a['predicted']
            no=one(table('residual_effects'),sample='no_phi',reference=k,measure='restore',group='balanced')
            rows.append([lab,r['pred'],r['alt'],a['true_pos'],a['false_pos'],a['false_neg']]+fmt(r)+[no['pred'],no['alt']])
        macro('FlowChecks',rows)
        rows=[]
        for key,title in [('actual','Original'),('local','Local slope'),('attn','Attention sum'),('ff','Feed-forward sum'),('via_e','Swap state'),('via_a','Swap attention')]:
            row=[title]
            for group in ['center','gap']:
                r=one(table('residual_effects'),sample='all',measure='restore',reference=key,group=group)
                row.extend([r['pred'],r['alt']])
            rows.append(row)
        macro('FlowMain',rows)
    Path('tables/generated/numbers12.tex').write_bytes(('\n'.join(tex)+'\n').encode())
if __name__=='__main__':main()
