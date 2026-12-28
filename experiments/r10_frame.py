"""Repeat the fixed interventions after changing the two field labels and source wording."""
import r10_patch as core
from r8_data import stem
from r8_infer import dump,load,sys

def alternate(r,answer):
    a='Response: '+answer
    s='Evidence: the supplied passage.'
    for k,t in [('first',s+'\n'+a),('last',a+'\n'+s)]:
        yield k,"You are grading a student's answer to a reading comprehension question. Evaluate the proposed answer using the passage.\n"+stem(r)+'Proposed answer: '+t+'\nIs the proposed answer correct?\nReply with only Yes or No.'
def save(name,rows):
    orig=load(name)
    assert name.startswith('route10_') and len(orig)==len(rows)==204
    assert all(x['index']==y['index'] and x['digest']==y['digest'] and x['checksum']!=y['checksum'] for x,y in zip(orig,rows))
    dump(name.replace('route10_','frame10_'),rows)
if __name__=='__main__':
    core.variants=alternate
    core.dump=save
    core.main(sys.argv[2])
