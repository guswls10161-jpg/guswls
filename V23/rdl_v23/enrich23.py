"""Training amendment after zero labels in the initial blind run. Never uses V22 public or test.
Replace one active micro bump with a dummy site selected by a held-in ATPlace local sample.
Prefer equal-distance reflections or one-pitch moves. Resolve every assignment and verify anew.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study23 import *
from boards22 import external,template,digest,rows,source,active,xy,originals
from cohort23 import solve_cohort
import io,csv
ANCHORS={1:['n059','n000','n059','n037','n000'],2:['n071','n067','n071','n055','n067']}
def variant(n,ctrl,i,seen,pre):
    anchor=ANCHORS[n][i%5]
    tag='t'+str(n-1)+str(200+50*ctrl+i)
    prev=H.parent/'rdl_v22/corpus'/anchor
    pm=get(prev/'meta.json')
    b=pm['alias']
    assert anchor in {r['key'] for r in get(H.parent/'rdl_v22/lists/fit.json')}
    seed=239100+n*100+i
    model=NQ if ctrl else Q
    ids=list(range(1,9)) if ctrl else get(H/'external/decision.json')['cases']
    case=ids[(i+2*(n-1))%len(ids)]
    prof=external()[case-1]
    assert prof['split']=='train'
    genes=get(model/f'design{n-1}.json')[i%12]['genes']
    rng=random.Random(seed+sum(x*6**j for j,x in enumerate(genes)))
    sample=rng.randrange(len(prof['points']))
    target=np.array(prof['points'][sample])*template(b)[0]*48
    src=source(prev,b)
    t=rows(src);live=active(t)
    assert digest(t)==pm['signature']
    free={xy(r):j for j,r in enumerate(t) if r['group']=='dummy'}
    plan=get(prev/'inputs'/b/'plan_0.json')
    opts=[]
    for j,r in enumerate(live):
        x,y=xy(r);u,v=plan['site'][j]
        assert xy(t[j])==(x,y)
        for x1,y1 in [(2*u-x,y),(x,2*v-y),(x+48,y),(x-48,y),(x,y+48),(x,y-48)]:
            if (x1,y1) not in free:continue
            preserve=int((abs(x-u),abs(y-v))==(abs(x1-u),abs(y1-v)))
            loss=np.linalg.norm(target-[x1,y1])-.65*np.linalg.norm(target-[x,y])-800*preserve
            opts.append((loss,j,free[x1,y1],preserve))
    for loss,j,r,mirror in sorted(opts):
        was,now=xy(t[j]),xy(t[r])
        for col in ('micro_x','micro_y'):t[j][col],t[r][col]=t[r][col],t[j][col]
        sig=digest(t)
        other=f't{n-1}{200+50*(1-ctrl)+i}'
        if sig not in seen and (sig not in pre or pre[sig]==other):break
        for col in ('micro_x','micro_y'):t[j][col],t[r][col]=t[r][col],t[j][col]
    else:raise RuntimeError('No legal perturbation')
    seen.add(sig)
    out=H/'corpus'/tag
    dst=source(out,b);dst.mkdir(exist_ok=True,parents=True)
    raw={}
    s=io.StringIO(newline='')
    w=csv.DictWriter(s,fieldnames=list(t[0]),lineterminator='\n');w.writeheader();w.writerows(t)
    for name in pm['raw']:
        data=s.getvalue().encode() if name=='micro_bump.csv' else (src/name).read_bytes()
        if not (dst/name).exists():(dst/name).write_bytes(data)
        assert (dst/name).read_bytes()==data
        raw[name]=sha(dst/name)
    meta=dict(key=tag,seed=seed,kind='perturb',genes=genes,alias=b,n=len(live),raw=raw,signature=sig,
        parent=anchor,ext=case-1,external={k:prof[k] for k in ('id','sha256','source')},
        change=dict(row=j,prior=list(was),new=list(now),mirror=mirror,offset_index=sample,goal=target.tolist()))
    pin(out/'meta.json',meta)
    return tag
def create(n,ctrl):
    seen=set(originals())
    seen.update(get(x)['signature'] for x in (H.parent/'rdl_v22/corpus').glob('*/meta.json'))
    pre={}
    for p in (H/'corpus').glob('t*/meta.json'):
        r=get(p)
        if r['key'] not in {f't{n-1}{200+50*ctrl+i}' for i in range(20)}:
            pre[r['signature']]=r['key']
    keys=[variant(n,ctrl,i,seen,pre) for i in range(20)]
    return locked(('c' if ctrl else 'g')+str(n)+'_200',keys)
def run_all(n,ctrl,jobs):
    # Equal 48+20 trial budget for each treatment. Existing runs are read, never overwritten.
    for lo,hi in [(0,24),(24,36),(36,48)]:
        tag=('c' if ctrl else 'g')+str(n)+'_'+str(lo)
        if not (H/'lists'/f'{tag}.json').exists() or any(not (paths(k)[0]/'result.json').exists() for k in suite(tag)):
            work(setup_train(n,ctrl,lo,hi),jobs)
        matches(n,ctrl,lo)
    keys=create(n,ctrl)
    parallel(solve_cohort,keys,jobs)
    matches(n,ctrl,200)
    ps=feedback(n,ctrl,[0,24,36,200])
    print('validated',n,ctrl,len(ps),len(set(p['board'] for p in ps)),flush=True)
    if not ps:raise RuntimeError('No labels, refuse update')
    pin((NQ if ctrl else Q)/f'feedback{n}.json',ps)
if __name__=='__main__':run_all(int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
