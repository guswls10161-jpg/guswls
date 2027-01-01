"""Physical feedback for raw projected assignments. No read access to any route archive."""
import sys,os,time,ctypes as ct,importlib.util,subprocess,json,math,threading
from pathlib import Path
from functools import lru_cache
import numpy as np
P=Path(__file__).resolve().parent
if __package__:
    from .tie import uncross,divert
else:
    sys.path.insert(0,str(P))
    from tie import uncross,divert
ROOT=Path.cwd().resolve()
spec=importlib.util.spec_from_file_location('_geom_r15',P.parent/'validation.py')
rules=importlib.util.module_from_spec(spec)
spec.loader.exec_module(rules)
LOCK=threading.Lock()

@lru_cache(maxsize=1)
def native():
    src=P/'exchange.c';dst=P/('exchange.dll' if os.name=='nt' else 'exchange.so')
    stamp=max(src.stat().st_mtime,(P/'rays15.c').stat().st_mtime,(P/'repair.c').stat().st_mtime)
    if not dst.exists():
        args=[sys.executable,'-B','-m','ziglang','cc'] if os.name=='nt' else ['cc','-fPIC']
        out=P/(str(os.getpid())+dst.name)
        env=dict(os.environ,TEMP=str(P),TMP=str(P),TMPDIR=str(P),ZIG_GLOBAL_CACHE_DIR=str(P/'tmp/zig_global'),ZIG_LOCAL_CACHE_DIR=str(P/'tmp/zig_local'))
        subprocess.run(args+['-O3','-shared','-o',str(out),str(src)],cwd=P,check=True,env=env)
        if not dst.exists():out.replace(dst)
    lib=ct.CDLL(str(dst))
    lib.route_pass.argtypes=[ct.c_void_p]+3*[ct.c_int]+7*[ct.c_void_p]
    lib.route_pass.restype=ct.c_int
    lib.repair_pass.argtypes=lib.route_pass.argtypes+[ct.c_int,ct.c_void_p]
    lib.repair_pass.restype=ct.c_int
    lib.exchange_pass.argtypes=lib.repair_pass.argtypes+[ct.c_void_p]
    lib.exchange_pass.restype=ct.c_int
    lib.remove_routes.argtypes=[ct.c_void_p]+3*[ct.c_int]+2*[ct.c_void_p]
    lib.remove_routes.restype=None
    return lib

@lru_cache(maxsize=2)
def board(b):
    folder=ROOT/'data/ASK_competition'/b.split('_')[0]/('instance_'+b)
    case=rules.Case(folder,False)
    w,h=case.width//4,case.height//4
    grid=np.zeros((4,h+19,w+19,2),np.uint16)
    for layer,pts,rv,rw in [(0,case.c4,28,26),(3,case.micro,20,18)]:
        x,y=(np.asarray(pts)//4+9).T
        for dx in range(-rv//4,rv//4+1):
            for dy in range(-rv//4,rv//4+1):
                dist=16*(dx*dx+dy*dy)
                if dist<rv*rv:grid[layer,y+dy,x+dx,1]=32768
                if dist<rw*rw:grid[layer,y+dy,x+dx,0]=32768
    return case,grid

def unpack_jobs(site,micro,cost):
    job=np.empty((len(site),7),np.int32)
    job[:,0:2]=site//4;job[:,2:4]=micro//4
    q=np.arange(1+int(np.ceil(np.max(cost)/np.sqrt(32))))
    delta=cost[:,None]-q[None,:]*np.sqrt(32)
    diag=np.argmin(abs(delta-np.rint(delta)),axis=1)
    axial=np.rint(cost-diag*np.sqrt(32)).astype(int)
    turns=axial%4
    job[:,4]=(axial-25*turns)//4;job[:,5]=diag;job[:,6]=turns
    return job,cost-25*turns

def pack(names,out):
    net=[]
    for i,name in enumerate(names):
        z=(out[i,:12]*4).reshape(6,2).tolist()
        layers={f'm{j+1}':[z[j],z[j+1]] for j in range(4)}
        if out[i,12]>=0:layers['m'+str(1+out[i,12])].insert(1,z[5])
        net.append(dict(netname=name,**layers))
    return net

def lift(b,site,cost,strategy=0,rank=None,seed=0,max_attempts=40,replan=None,blocked=None):
    start=time.perf_counter()
    info=dict(attempts=0,wire_calls=0,history=[],failed=[],strategy=int(strategy),seed=int(seed),status='pending')
    def finish(reason,routes=None):
        info.update(status=reason,elapsed=time.perf_counter()-start)
        return routes,info
    case,obs=board(b);lib=native()
    site=np.asarray(site);cost=np.asarray(cost,float);micro=np.array(list(case.term.values()))
    n=len(micro)
    assert site.shape==micro.shape and cost.shape==(n,) and np.all(site%4==0)
    assert np.all(np.isfinite(cost)) and int(max(cost))<4000
    assert len(set(map(tuple,site)))==n and set(map(tuple,site))<=set(case.c4)
    jobs,length=unpack_jobs(site,micro,cost)
    group=np.array([s.split('_')[0] for s in case.term])
    info['skew']={g:float((x:=length[group==g]).max()-(1+f)*x.min()) for g,f in case.sigma.items()}
    if max(info['skew'].values(),default=0)>1.e-6:return finish('skew')
    if (jobs[:,4]<0).any() or (jobs[:,6]>1).any():return finish('unsupported_bend')
    assert max(jobs[:,4]+jobs[:,5])<2000
    def priorities(strategy,rank):
        scores=np.zeros(n)
        if strategy==1:scores=length/max(length)
        if strategy==2:
            diff=np.abs(site-micro)//4
            thin=diff.min(axis=1)==0
            q=jobs[:,5];a=jobs[:,4]
            scores=.35*thin+.35*((q==0)|(a==0))+.2*(np.minimum(q,a)<6)+.2*(length<110)+.1*length/max(length)
        assert strategy in (0,1,2)
        if rank is not None:
            pred=np.asarray(rank,float)
            assert pred.shape==(n,) and np.isfinite(pred).all()
            scores=scores*.5+pred
        return scores
    scores=priorities(strategy,rank)
    w,h=case.width//4,case.height//4
    rng=np.random.default_rng(seed)
    out=np.zeros((n,13),np.int32);active=np.zeros(n,np.int32);bad=np.zeros(n,np.int32)
    ids=np.arange(n,dtype=np.int32)
    scratch=np.empty((16384,5),np.int32)
    def ptr(x):return x.ctypes.data
    with LOCK:
        try:
            for t in range(max_attempts):
                if t==1:
                    if replan is not None:
                        strategy,rank=replan(ids.tolist(),strategy,rank)
                        info['retry_strategy']=int(strategy)
                        scores=priorities(strategy,rank)
                    info['exchanges']=uncross(jobs,group,case.sigma)
                    info['detours']=divert(jobs,group,case.sigma)
                    ids=np.arange(n,dtype=np.int32)
                if t and t%80==0:ids=np.arange(n,dtype=np.int32)
                noise=(.02 if t==0 else .08+min(.5,.02*t)) if strategy or rank is not None else 1.
                value=scores+rng.random(n)*noise
                order=ids[np.argsort(-value[ids],kind='stable')]
                if len(order)==n:
                    mode='full'
                    seeds=rng.integers(0,1024,len(order),dtype=np.int32)
                    count=lib.route_pass(ptr(obs),w,h,len(order),ptr(jobs),ptr(order),ptr(seeds),ptr(out),ptr(active),ptr(bad),ptr(scratch))
                    calls=n
                else:
                    seeds=rng.integers(0,2**31-1,len(order),dtype=np.int32)
                    work=ct.c_int()
                    args=(ptr(obs),w,h,n,ptr(jobs),ptr(order),ptr(seeds),ptr(out),ptr(active),ptr(bad),ptr(scratch),len(order),ct.byref(work))
                    if t%9==0:
                        mode='swap'
                        changes=np.empty(len(order),np.int32)
                        count=lib.exchange_pass(*args,ptr(changes))
                        info['exchanges'].extend([[int(i),int(j)] for i,j in zip(order,changes) if j>=0])
                    else:
                        mode='repair'
                        count=lib.repair_pass(*args)
                    if count<0:raise MemoryError('Local repair')
                    calls=work.value
                info['attempts']+=1;info['wire_calls']+=calls;info['failed']=bad[:count].tolist()
                info['history'].append(dict(attempt=t+1,mode=mode,strategy=int(strategy),order=order.tolist(),failed=info['failed'],calls=calls))
                if blocked is not None:
                    ids_blocked=blocked(jobs,t+1,info['failed'])
                    if count and ids_blocked:
                        info['fixed_triplet']=ids_blocked
                        return finish('fixed_triplet')
                if count:
                    ids=bad[:count].copy()
                    continue
                assert active.all()
                routes=pack(case.term,out)
                try:metrics=rules.verify(case,routes)
                except ValueError as exc:
                    info['history'][-1]['rejection']=str(exc)
                    ids=np.arange(n,dtype=np.int32)
                    continue
                if abs(metrics['objective']-cost.sum())>1.e-4:return finish('cost_mismatch')
                info['metrics']=metrics
                return finish('valid',routes)
            return finish('not_lifted')
        finally:lib.remove_routes(ptr(obs),w,h,n,ptr(out),ptr(active))

if __name__=='__main__':
    native()
    for f in sorted((P.parent/'pilot').glob('*/plan_0.json')):
        plan=json.loads(f.read_text(encoding='utf-8-sig'))
        b=plan['board']
        for i in (0,1,2):
            route,stats=lift(b,plan['site'],plan['cost'],i,seed=151,max_attempts=10)
            print(b,i,stats['status'],stats['attempts'],stats['failed'][:8],round(stats['elapsed'],3),stats['history'][-1].get('rejection','') if stats['history'] else '',flush=True)
