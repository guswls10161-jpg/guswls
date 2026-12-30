"""Independent post-study raw source transfer. No changes to the primary study or to weights."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import boards22
from inputs23 import locked
from cohort23 import solve_cohort
from evaluate23 import plan, frozen
from contest23 import *
def fresh_profiles():
    path=H/'external/followup/profiles.json'
    data=get(path)['profiles']
    dedup=set()
    kept=[]
    for row in sorted(data,key=lambda q:(q['arm']!='gemma',q['id'])):
        if row['arm'] not in ('gemma','fixed') or row['sha256'] in dedup:continue
        assert len(row['points'])>=20 and 0<=np.min(row['points'])<=np.max(row['points'])<=1
        dedup.add(row['sha256'])
        kept.append(dict(row,split='transfer'))
    return kept
def setup():
    # An isolated provider is restricted to x* IDs and excluded from training.
    pool=fresh_profiles()
    assert [x['arm'] for x in pool]==['gemma']*3+['fixed']*3
    boards22.external=lambda:pool
    keys=[]
    src=H/'external/followup/profiles.json'
    pin(H/'lists/transfer_sources.json',dict(role='external-evaluation-only',file=sha(src),profiles=[
        dict(id=r['id'],source=r['source'],sha256=r['sha256'],arm=r['arm']) for r in pool]))
    for j in range(2):
        for i in range(12):
            r=random.Random(239701+i)
            genes=[r.randrange(6) for _ in range(6)]
            keys.append(boards22.layout(f'x{100*j+i:03}',230791+i,'external',genes,'small_'+str(1+i%3),(i+i//3)%3+3*j))
    locked('transfer',keys)
    parallel(solve_cohort,keys,4)
if __name__=='__main__':
    if sys.argv[1]=='prepare':setup()
    elif sys.argv[1]=='panel':plan('transfer',suite('transfer'),frozen())
    else:raise ValueError(sys.argv)
