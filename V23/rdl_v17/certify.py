"""Produce/verify conditional lower bounds for one V17 solve. Verification never reads neural guidance."""
from pathlib import Path
import sys,os,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from proof15 import *
from arcs.strict15 import audit
from steering import BranchGuide

def estimate(q):
    # Recover the integer pair of the proposed endpoint result. No archive or reference.
    y=np.array(q['cost'])
    vals=np.arange(401)
    r=y[:,None]-np.sqrt(32.)*vals
    tick=np.argmin(abs(r-np.rint(r)),axis=1)
    a=r[np.arange(len(y)),tick]
    assert abs(a-np.rint(a)).max()<1e-6
    return int(np.rint(a).sum()),int(tick.sum())
def upper(n,q):
    return n*T+math.isqrt(32*(q*T)**2)+1
def folder(b):
    return ROOT14/'data/ASK_competition'/b.split('_')[0]/('instance_'+b)
def audit_path(f):
    return audit(folder(f.parent.name),f)
@lru_cache(maxsize=2)
def ctx(b):
    d=setup(b)
    return d,Tight(d)
def init(f):
    b=f.name;d,g=ctx(b)
    c=get(f/'partition.z')
    assert c['board']==b and c['datasets']==d.data and c['groups']==d.groups and c['scale']==T
    c['ub']=upper(*get(f/'target.json')['pair'])
    return d,c,g

def attempt(f,k,mode='first',budget=0):
    tic=time.perf_counter()
    COUNT.clear()
    d,c,g=init(f)
    rec=c['leaves'][k]
    def tighten(allow_guide):
        # Always restart from the pre-branch file. A fallback cannot reuse a
        # partially explored guided basis, its cuts, or any previous solution.
        item=get(f/'proof'/f'{k}.z')
        assert 'cg' in item['tree']
        z=instance(d,c,k,g)
        A,h=base(z)
        if mode=='pool':
            proofs=get(f/'union.z')['proofs']
            cg=join(z,proofs)
        else:cg=item['tree']['cg']
        B,cap=verifycuts(z,cg,(A,h))
        A=sparse.vstack([A,B],format='csr');h=np.r_[h,cap]
        lp=plainLP(A,h,d.n,z.x/S)
        for i in range(36):
            y,bad=run(lp)
            if bad or i==35 or mode!='pool' or z.ub/T-lp.getObjectiveValue()<1e-6:break
            got=half(lp,A,h,z.i,d.n,limit=14,tries=12,rnd=251+i*13)
            if not got:got=cuts(lp,A,h,10,120)
            if not got:break
            A,h=push(lp,A,h,got)
            cg.append([w for w,_,_ in got])
        p=price14(y,d.n)
        lb=duel(z,A,h,p)
        tree=dict(cg=cg,p=encode(p),v=lb)
        guide=None
        if budget and lb<threshold(z.ub) and not bad:
            if allow_guide and (f/'guide.json').is_file():
                guide=BranchGuide(z,A,(f/'guide.json').read_bytes())
            tree,lb=solve_tree(lp,z,A,h,tree,p,lb,threshold(z.ub),budget,guide=guide)
        return tree,lb,guide
    guided=None
    if mode in ('first','extra'):
        tree,lb=recurse(d,c,k,g,rec['intervals'],45,budget)
    else:
        tree,lb,guide=tighten(True)
        if guide is not None:
            guided=guide.log
            if lb<threshold(c['ub']):
                # Retain all actual work in trace.counts, also identify the
                # portion incurred on the deterministic backup pass.
                pre=COUNT.copy()
                guided['first_lb']=lb
                backup,b,_=tighten(False)
                COUNT['proof_fallbacks']+=1
                COUNT['fallback_lp']+=COUNT['proof_lp']-pre['proof_lp']
                COUNT['fallback_children']+=COUNT['children']-pre['children']
                if b>=lb:tree,lb=backup,b
    secs=time.perf_counter()-tic
    path=f/'proof'/f'{k}.z'
    old=get(path) if mode!='first' else None
    tr=dict(mode=mode,seconds=secs,counts=dict(COUNT),lb=lb)
    if guided is not None:tr['steering']=guided
    history=(old['trace'] if old else [])+[tr]
    result=dict(k=k,lb=lb,tree=tree,trace=history)
    if old and old['lb']>lb:result.update(tree=old['tree'],lb=old['lb'])
    save(path,result)
    print(f.parent.name,d.b,k,mode,'open' if result['lb']<threshold(c['ub']) else 'done',round((c['ub']*K-result['lb'])/S,7),dict(COUNT),round(secs,2),flush=True)
    return result['lb']
def audit_cert(f,write=True):
    tic=time.perf_counter()
    d=setup(f.name);g=Tight(d);c=get(f/'partition.z')
    assert c['board']==d.b and c['scale']==T and c['datasets']==d.data and c['groups']==d.groups
    witness=audit_path(f/'route.json')
    pair=[witness['objective_n'],witness['objective_q']]
    assert get(f/'target.json')['pair']==pair
    target=c['ub']=upper(*pair)
    t=minima();covered=[];nreg=0;low=target*K
    stats=dict(regions=0,endpoints=0,channels=0,cuts=0,branches=0)
    counters=Counter()
    missing=[]
    for k,rec in enumerate(c['leaves']):
        reg=rec['intervals']
        assert len(reg)==len(d.groups)
        assert all(type(a)==type(b)==int and 0<=a<=b<len(t) for a,b in reg)
        assert all(any(b<u or v<a for (a,b),(u,v) in zip(reg,other)) for other in covered)
        nreg+=math.prod(b-a+1 for a,b in reg)
        covered.append(reg)
        box=boxof(rec)
        lb,_=d.evaluate(d.costs(box),unpack(d,c['prices'][rec['price']]),box)
        assert lb==rec['bound']
        if lb>=target:continue
        file=f/'proof'/f'{k}.z'
        if file.exists():
            obj=get(file)
            assert k==obj['k']
            v=checkregion(d,c,g,k,reg,obj['tree'],stats)
            for trace in obj['trace']:counters.update(trace['counts'])
        else:v=lb*K
        if v<threshold(target):missing.append(k)
        low=min(low,v)
    assert nreg==len(t)**len(d.groups)
    report=dict(b=d.b,full=not missing,raw_lb=low,upper=target,threshold=threshold(target),witness=witness,unresolved=missing,
                proof_stats=stats,counts=dict(counters),check_s=time.perf_counter()-tic)
    if write:save(f/'audit.json',report)
    return report
def todo(f):
    c=get(f/'partition.z')
    cutoff=upper(*get(f/'target.json')['pair'])
    return [k for k,x in enumerate(c['leaves']) if x['bound']<cutoff]
def unclosed(f):
    bound=threshold(upper(*get(f/'target.json')['pair']))
    return [k for k in todo(f) if not (f/'proof'/f'{k}.z').exists() or get(f/'proof'/f'{k}.z')['lb']<bound]
def poolrows(f):
    d,c,geo=init(f);lst=[]
    for k in todo(f):
        obj=get(f/'proof'/f'{k}.z')
        if obj['tree'].get('cg'):
            z=instance(d,c,k,geo)
            lst.append([obj['tree']['cg'],d.n+d.m+d.w+len(z.extra)])
    save(f/'union.z',dict(proofs=lst))
    return len(lst)
def batch(basepath,boards,mode,workers=7,budget=0):
    basepath=Path(basepath);work=[]
    for b in boards:
        f=basepath/b
        if not (f/'target.json').exists():
            q=get(f/'plan_0.json')
            save(f/'target.json',dict(pair=estimate(q)))
        if mode=='pool':poolrows(f)
        for k in (todo(f) if mode=='first' else unclosed(f)):
            work.append((f,k,mode,budget))
    work=sorted(work,key=lambda t:(t[1],t[0].name))
    print('active',len(work),flush=True)
    with ProcessPoolExecutor(workers) as ex:
        for future in as_completed([ex.submit(attempt,*j) for j in work]):
            try:future.result()
            except Exception:
                import traceback;traceback.print_exc()
    for b in boards:print(b,'remain',unclosed(basepath/b),flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('mode');p.add_argument('boards',nargs='*');p.add_argument('--root',default='pilot')
    p.add_argument('--workers',type=int,default=7);p.add_argument('--budget',type=int,default=0)
    a=p.parse_args()
    batch(V15/a.root,a.boards or BOARDS,a.mode,a.workers,a.budget)
