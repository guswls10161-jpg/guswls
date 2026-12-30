"""Generate separate, seed-locked medium HEM boards from the official templates.

Uses V23's own physical lab only for input construction. No test data or
external-search output enters any actor update.
"""
from pathlib import Path
import os,sys,json,time
from concurrent.futures import ProcessPoolExecutor
HERE=Path(__file__).resolve().parent
LAB=HERE.parents[1]
V=HERE.parent
sys.path.insert(0,str(V))
os.environ.update(TEMP=str(HERE),TMP=str(HERE),TMPDIR=str(HERE),
                  OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
import cohort23,lab22,boards22,run

# All outputs, paths and temporary files are confined here.
lab22.H=boards22.H=cohort23.H=run.HOME=HERE
base=boards22.source
def source(root,board):
    return base(LAB if root==HERE.parent else root,board)
boards22.source=source
CONFIG=[
    ('checker', [1,2,3,2,0,1], 'medium_2'),
    ('islands', [2,2,1,2,0,2], 'medium_1'),
    ('bands', [2,1,2,1,1,1], 'medium_2'),
    ('checker', [3,1,1,1,0,0], 'medium_1'),
    ('checker', [1,1,1,2,0,0], 'medium_1'),
    ('islands', [3,1,0,1,0,1], 'medium_1'),
    ('checker', [2,2,1,2,0,1], 'medium_2'),
    ('bands', [2,2,2,3,0,0], 'medium_2'),
]

def one(j):
    k='hm%02d'%j
    k=boards22.layout(k,238000+j,*CONFIG[j])
    root,m,f=lab22.paths(k)
    assert root.is_relative_to(HERE)
    out=cohort23.solve_cohort(k)
    if out['status']=='routed':
        lab22.configure(k)
        pair=run.certificate.estimate(run.get(f/'plan_0.json'))
        proof=run.get(f/'physical.json')['witness']
        assert pair==(proof['objective_n'],proof['objective_q'])
        if not (f/'target.json').exists():run.save(f/'target.json',dict(pair=pair))
        assert run.get(f/'target.json')['pair']==list(pair)
    print(k,out,flush=True)
    return out

if __name__=='__main__':
    ids=[int(j) for j in sys.argv[1:]] or list(range(4))
    assert len(ids)<=4 and min(ids)>=0 and max(ids)<len(CONFIG)
    with ProcessPoolExecutor(max_workers=len(ids)) as pool:
        list(pool.map(one,ids))
