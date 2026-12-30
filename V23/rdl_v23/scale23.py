"""Secondary size sensitivity panel, triggered by difficult original medium cohort.
Keep separate from primary z000..z029. No training, model or rule selection on these examples.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inputs23 import locked,layout
from cohort23 import solve_cohort
from evaluate23 import plan,frozen
from contest23 import *
config=[('checker',[1,2,1,1,0,1],'medium_1'),('islands',[2,1,1,1,0,0],'medium_1'),
        ('checker',[2,1,2,1,0,1],'medium_2'),('islands',[1,2,1,2,0,1],'medium_3')]
if __name__=='__main__':
    if sys.argv[1]=='prepare':
        pin(H/'lists/scale_config.json',[dict(key=f'm{i:03}',seed=239330+i,kind=t,genes=g,alias=b) for i,(t,g,b) in enumerate(config)])
        keys=[layout(f'm{i:03}',239330+i,*parts) for i,parts in enumerate(config)]
        locked('scale',keys)
        parallel(solve_cohort,keys,3)
    elif sys.argv[1]=='panel':
        plan('scale',suite('scale'),frozen())
    else:raise ValueError(sys.argv)
