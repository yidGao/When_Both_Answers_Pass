"""Reuse the frozen math intervention and batching routine for a new prompt."""
from r12_bar import stimuli
from r8_infer import dump,sys,Path,hashlib
import r12_patch as core
def finish(name,rows):
    assert len(rows)==419 and name.startswith('math12_')
    dump(name.replace('math12_','bar12_'),rows)
if __name__=='__main__':
    assert hashlib.sha256(Path('bar12_pairs.json').read_bytes()).hexdigest()=='ad4452ece12d7f3ca4d12194b8a9caa5507ae95591293f289cf490de5d719c91'
    core.stimuli=stimuli
    core.dump=finish
    core.main(sys.argv[2])
