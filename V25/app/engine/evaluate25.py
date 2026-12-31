"""Execute frozen decisions, then evaluate cached paired alternatives; never fit from a new outcome."""
from pathlib import Path
import sys,itertools,time,csv,json,hashlib,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
from engine25 import *
def run_only(k,plan,regs,b,box):
    primary=b.obj;rows=[]
    for i,arm in plan:
        assert 0<=i<6 and arm in ('A','B','C')
        if arm=='A':continue
        tic=time.perf_counter()
        s=box/f'{i}_{arm}'
        if not (s/'result.json').exists():
            common,cg=b.columns(regs[i],'R')
            extra,g=b.columns(regs[i],arm)
            dump(s/'pool.json',common+extra)
            b.solve(common+extra,s,regs[i]['nets'] if arm=='C' else [],[cg,g])
        result=get(s/'result.json')
        rows.append(dict(i=i,arm=arm,objective=result['objective'],seconds=time.perf_counter()-tic,
                         pool_sha=sha(s/'pool.json'),route_sha=result['route_sha']))
        primary=min(primary,result['objective'])
    return dict(id=k,anchor=b.obj,primary=primary,plan=plan,rows=rows)
def original(k):
    folder=root(k)/'final'
    vals={a:get(folder/a/'result.json')['objective'] for a in ['A','AD']}
    best=min(vals,key=vals.get)
    return (folder/best/'route.json'),vals[best]
def combine(k,files,out):
    """Recombine whole paths. No cost regression relative to the cheapest input."""
    folder=work(k);dst=folder/'picks'/out
    if (dst/'result.json').exists():
        cached=get(dst/'result.json')
        assert cached['inputs']==[sha(p) for p in files]
        return cached
    t=time.perf_counter()
    meta=get(folder/'meta.json');alias=meta['alias']
    mod=rx._load('_flex24_rules',H.parent/'research/verify.py')
    case=mod.Case(root(k),False)
    names=list(case.term)
    pool=[]; owner=[]; seen={}; options=[]
    for f in files:
        byname={r['netname']:r for r in get(f)}
        idx=[]
        for j,nm in enumerate(names):
            r=byname[nm];s=(j,routekey(r))
            if s not in seen:
                seen[s]=len(pool);pool.append(r);owner.append(j)
            idx.append(seen[s])
        options.append(np.array(idx))
    data=[bl.parts(r) for r in pool];net=np.array(owner)
    prices=np.array([a+d*2**.5 for a,d,_,_ in data])
    best=min(options,key=lambda x:prices[x].sum())
    log={};sel=bl.solve(case,pool,net,np.array([p[2] for p in data]),np.array([p[3] for p in data]),best,log)
    if prices[sel].sum()>=prices[best].sum()-1e-6:sel=best
    rows=[pool[i] for i in sel]
    m=mod.verify(case,rows)
    dump(dst/'route.json',rows);check=AUD.audit(case.folder,dst/'route.json')
    assert abs(float(check['objective'])-m['objective'])<1e-5 and m['objective']<=prices[best].sum()+1e-6
    entry=dict(objective=m['objective'],gain=meta['base']-m['objective'],lowest_input=prices[best].sum(),
               beyond_best=prices[best].sum()-m['objective'],solver=log,route_sha=sha(dst/'route.json'),
               inputs=[sha(p) for p in files],columns=len(pool),seconds=time.perf_counter()-t)
    dump(dst/'result.json',entry)
    return entry
