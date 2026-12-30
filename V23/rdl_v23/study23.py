from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inputs23 import layout, locked, work
from contest23 import *
from statistics import median
from itertools import combinations
Q=H/'qwen'
NQ=Q/'nogemma'

def setup_train(n,ctrl,lo=0,hi=24):
    model=NQ if ctrl else Q
    genes=get(model/f'design{n-1}.json')
    ids=list(range(1,9)) if ctrl else get(H/'external/decision.json')['cases']
    assert len(ids)==len(set(ids)) and all(1<=i<=8 for i in ids)
    keys=[]
    for i in range(lo,hi):
        k=f't{n-1}{i+50*ctrl:02}'
        j=(i+3*(n-1))%len(genes)
        case=ids[(i+2*(n-1))%len(ids)]
        assert i<50
        g=genes[j]['genes']
        alias=['small_1','small_2','small_3'][(i+n)%3]
        key=layout(k,232000+100*n+i,'external',g,alias,case-1,parent=dict(
            generation=n-1,id=genes[j]['id'],policy='blind' if ctrl else 'retrieval',pair=i))
        keys.append(key)
    tag='c' if ctrl else 'g'
    return locked(f'{tag}{n}_{lo}',keys)

def arms4(n,ctrl,i):
    base=NQ if ctrl else Q
    pool=get(base/f'gen{n-1}.json')
    x,y=pool[i%len(pool)],pool[(i+3)%len(pool)]
    # Two direct and two controlled interventions, unique even if a parent already requests that count.
    src=[x['code'],y['code']]
    for digit in ['0','4']:
        for p in [x,y,*pool]:
            c=p['code'][:7]+digit+p['code'][8:]
            if c not in src:
                src.append(c)
                break
    assert len(set(src))==4
    return [candidate(id,c) for id,c in zip(('first','second','lim2','lim8'),src)]

def series(n,ctrl,starts):
    ks=sum((suite(('c' if ctrl else 'g')+str(n)+'_'+str(i)) for i in starts),[])
    return [dict(key=k,arms=arms4(n,ctrl,int(k[2:])%50)) for k in ks if good(k) and get(paths(k)[0]/'result.json')['active']>0]
def possible(row):
    return row['status']=='certified' and row['guided']==0 and row['full']
def better(a,b):
    return (possible(a) and possible(b) and a['proof_s']<b['proof_s'] and
       a['proof_lp']<b['proof_lp'] and a['children']<=b['children'])
def initial(rs):
    return [(a,b) for a in rs for b in rs if better(a,b)]
def matches(n,ctrl,offset):
    phase='train'+str(n)
    tag=('c' if ctrl else 'g')+str(n)+'_'+str(offset)
    groups=series(n,ctrl,[offset])
    pin(H/'races'/phase/(tag+'.schedule.json'),groups)
    # Do not share a comparison process across interventions.
    with ProcessPoolExecutor(4,initializer=init23,initargs=(mp.Barrier(4),)) as pool:
        for g in groups:
            k=g['key']
            for j,p in enumerate([phase,phase+'b',phase+'c']):
                path=evidence(p,k)
                if not path.exists():
                    tasks=[(p,k,a) for a in g['arms']]
                    random.Random(23189+j+int(k[1:])).shuffle(tasks)
                    table=list(pool.map(run23,tasks))
                    pin(path,sorted(table,key=lambda a:a['id']))
                r=get(path)
                print(tag,k,p,[round(t.get('proof_s',-1),2) for t in r],[t.get('proof_lp') for t in r],len(initial(r)),flush=True)
                if j==0 and not initial(r):break

def feedback(n,ctrl,offsets):
    phase='train'+str(n)
    groups=series(n,ctrl,offsets)
    pairs=[]
    for g in groups:
        k=g['key']
        rows=get(evidence(phase,k))
        local=[]
        for a,b in initial(rows):
            hist=[{r['id']:r for r in get(evidence(phase+suffix,k))} for suffix in ['','b','c']]
            fast,slow=[[r[p['id']] for r in hist] for p in [a,b]]
            if not all(map(possible,fast+slow)):continue
            if not all(len({(r['proof_lp'],r['children'],r['objective'],r['code'],r['route']) for r in seq})==1 for seq in [fast,slow]):continue
            ratio=median(r['proof_s'] for r in slow)/median(r['proof_s'] for r in fast)
            wins=sum(x['proof_s']<y['proof_s'] for x,y in zip(fast,slow))
            if wins>=2 and ratio>=1.03:
                local.append(dict(board=k,chosen=a['code'],rejected=b['code'],split='train',
                    fast_s=a['proof_s'],slow_s=b['proof_s'],wins=wins,ratio=ratio,
                    times=[[r['proof_s'] for r in seq] for seq in [fast,slow]],lp=[a['proof_lp'],b['proof_lp']],
                    nodes=[a['children'],b['children']],source=get(paths(k)[0]/'meta.json')['external']['id']))
        pairs+=sorted(local,key=lambda p:-p['ratio'])[:3]
    return pairs

def generate(n,ctrl,jobs):
    offsets=[]
    for lo,hi in [(0,24),(24,36),(36,48)]:
        offsets.append(lo)
        work(setup_train(n,ctrl,lo,hi),jobs)
        matches(n,ctrl,lo)
        ps=feedback(n,ctrl,offsets)
        print('training',n,ctrl,offsets,'pairs',len(ps),'distinct',len(set(p['board'] for p in ps)),flush=True)
        if len({p['board'] for p in ps})>=3:break
    assert ps,'No reliable preference'
    pin((NQ if ctrl else Q)/f'feedback{n}.json',ps)
if __name__=='__main__':
    generate(int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
