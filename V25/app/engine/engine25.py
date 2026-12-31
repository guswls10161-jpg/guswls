"""RDL V25. Paired interventions on a single verified anchor. No write access needed to prior runs."""
from pathlib import Path
import json, hashlib, time, sys, ctypes as ct, itertools, os, shutil
import numpy as np
from scipy.spatial import cKDTree
from concurrent.futures import ProcessPoolExecutor, as_completed
H=Path(__file__).resolve().parent
V=H.parent/'solver'
sys.path.insert(0,str(V))
from flex import repair24 as rx, blend24 as bl
AUD=rx._load('_v25_exact',H.parent/'solver/arcs/strict15.py')
def get(f):
    return json.loads(Path(f).read_text(encoding='utf-8-sig'))
def dump(f,o):
    f.parent.mkdir(exist_ok=True,parents=True)
    tmp=f.with_suffix('.temp')
    tmp.write_text(json.dumps(o,allow_nan=False,ensure_ascii=False,separators=(',',':'),default=lambda v:v.tolist()),encoding='utf8')
    tmp.replace(f)
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def root(k):
    return H.parent/'cases'/k
def train(k):return k[0] in 'abuv'
def work(k):return H/'work'/k
def inputs(k):
    d=root(k)
    if not train(k):
        route=d/'final/base/route.json'
        return route if route.exists() else None
    # Take a verified, non-optimized alternative when available as a real
    # training perturbation. No costs used for choosing these initial states.
    start=d/'start/route.json'
    choices=[r for a in 'DCBA' for r in sorted((d/'alternatives'/a).glob('*/route.json'))]
    if start.exists() and int(k[1:])%3==0:return start
    return choices[0] if choices else start if start.exists() else None
def cost(r):
    a,d,_,_=bl.parts(r)
    return a+d*2**.5
def arr(routes):
    v=np.zeros((len(routes),13),np.int32);v[:,12]=-1
    for i,r in enumerate(routes):
        v[i,:2]=r['m1'][0]
        for j,l in enumerate(bl.LAYERS):
            pts=r[l]
            v[i,2*j+2:2*j+4]=pts[-1]
            if len(pts)>2:
                assert v[i,12]==-1 and len(pts)==3
                v[i,12]=j;v[i,10:12]=pts[1]
    assert (v[:,:12]%4==0).all()
    v[:,:12]//=4
    return v
def native():
    from prepare import probe_library
    lib=ct.CDLL(str(probe_library()));p=ct.c_void_p;i=ct.c_int;d=ct.c_double
    lib.place.argtypes=[p,i,i,p,i];lib.place.restype=None
    lib.probe.argtypes=[p,i,i,p,p,p,i,d,d,d];lib.probe.restype=i
    return lib
def octile(delta):return delta.max(-1)+(.4142135623730951)*delta.min(-1)
def routekey(r):return tuple(tuple(tuple(p) for p in r[l]) for l in bl.LAYERS)
def edge_matrix(rows):
    # Physical graph -- proximity between four layer segments. Off-diagonal
    # weights plus self-loops, independent of all counterfactual outcomes.
    import shapely as sh
    dm=np.full((len(rows),len(rows)),np.inf)
    for key in bl.LAYERS:
        lines=np.array([sh.LineString(r[key]) for r in rows])
        dm=np.minimum(dm,sh.distance(lines[:,None],lines[None,:]))
    W=np.exp(-dm/65.)*(dm<=152)
    return W,dm

class Board:
    def __init__(self,k):
        t=time.perf_counter()
        self.root=d=root(k);self.k=k;self.out=work(k)

        m=get(d/'meta.json');self.alias=m['alias']
        from prepare import make_grid
        make_grid(d)
        self.rules,self.case,self.grid=rx._board(d,self.alias)
        case=self.case; self.names=list(case.term);self.n=n=len(self.names)
        src=inputs(k); assert src is not None
        rows={r['netname']:r for r in get(src)}
        self.rows=[rows[nm] for nm in self.names]
        self.init=get(d/'start/state.json')
        self.base=np.array([cost(r) for r in self.rows]);self.obj=self.base.sum()
        self.length=np.array([sum(bl.parts(r)[2]) for r in self.rows])
        self.l1=np.array([bl.parts(r)[2][0] for r in self.rows])
        self.site=np.array([r['m1'][0] for r in self.rows]);self.micro=np.array(list(case.term.values()))
        self.c4=np.array(case.c4);self.occupied={tuple(x):i for i,x in enumerate(self.site)}
        self.oct=octile(abs(self.site-self.micro));self.mid=(self.site+self.micro)*.5
        self.lo=np.zeros(n);self.hi=self.base+75.
        groups=np.array([nm.split('_')[0] for nm in self.names])
        for g,sigma in case.sigma.items():
            mask=groups==g
            self.lo[mask]=self.length[mask].max()/(1+sigma)
            self.hi[mask]=self.length[mask].min()*(1+sigma)
        self.target=np.array(get(d/'start/plan.json')['cost'],float)
        self.surplus=np.maximum(self.base-self.target,0)
        self.detour=np.maximum(self.base-np.maximum(self.oct,self.lo),0)
        self.native=native()
        self.boardargs=(self.grid.ctypes.data,case.width//4,case.height//4)
        self.rays=arr(self.rows);self.scratch=np.empty((16384,5),np.int32)
        self.job=np.zeros(7,np.int32);self.route=np.zeros((1,13),np.int32)
        self.seed=25000+int(hashlib.sha256(k.encode()).hexdigest()[:6],16)
        for i in range(n):self.place(i,1)
        self.prep=time.perf_counter()-t
    def place(self,i,v):self.native.place(*self.boardargs,self.rays[i].ctypes.data,v)
    def probe(self,i,site,seed,lam):
        self.job[:2]=site//4;self.job[2:4]=self.micro[i]//4
        ok=self.native.probe(*self.boardargs,self.job.ctypes.data,self.route.ctypes.data,self.scratch.ctypes.data,
                            int(seed%4096),self.lo[i],self.hi[i],lam)
        if not ok:return None
        row=rx._pack([self.names[i]],self.route)[0]
        assert row['m1'][0]==site.tolist() and row['m4'][-1]==self.micro[i].tolist()
        return row
    def alternatives(self,i,opened):
        dd=octile(abs(self.c4-self.micro[i]))
        ids=np.flatnonzero(dd<=self.hi[i]+1e-7)
        cand=[]
        for j in ids:
            x=self.c4[j];u=self.occupied.get(tuple(x))
            if u is not None and (u not in opened or u==i):continue
            pred=max(dd[j],self.lo[i])-self.base[i]
            if u is not None:
                swap=max(octile(abs(self.site[i]-self.micro[u])),self.lo[u])-self.base[u]
                pred+=min(100.,swap)
            cand.append((pred,dd[j],int(j)))
        return sorted(cand)[:6]
    def setup(self):
        t=time.perf_counter()
        dst=self.out/'anchor.json';dump(dst,self.rows)
        metrics=self.rules.verify(self.case,self.rows);check=AUD.audit(self.case.folder,dst)
        assert abs(float(check['objective'])-self.obj)<1e-5 and abs(metrics['objective']-self.obj)<1e-5
        rng=np.random.default_rng(self.seed);n=self.n
        repeat=np.asarray(self.init['repeat'],float)
        risk=repeat/max(1,repeat.max())
        congestion=cKDTree(self.mid).query_ball_point(self.mid,152,return_length=True)-1
        priority=self.surplus+.65*self.detour+5*risk+congestion*.15
        distance=np.full(n,np.inf);regions=[];size=min(32,n//4)
        for index in range(6):
            # Spatially separated hot spots, plus one random control.
            if index==5:center=int(rng.integers(n))
            else:
                score=(priority+1.)*np.minimum(1,distance/375.)**2
                center=int(np.argmax(score))
            dd=np.linalg.norm(self.mid-self.mid[center],axis=1);distance=np.minimum(dd,distance)
            ids=np.argsort(dd,kind='stable')[:size]
            opened=set(ids.tolist())
            alternatives=[self.alternatives(i,opened) for i in ids]
            lb=np.array([min((x[0] for x in a),default=0) for a in alternatives])
            options=np.array([len(a) for a in alternatives])
            W,D=edge_matrix([self.rows[i] for i in ids])
            linked=((D<=24).sum(1)-1)
            high=self.surplus[ids];det=self.detour[ids]
            feat=np.column_stack([self.base[ids]/400,self.oct[ids]/400, np.log1p(high)/4,np.log1p(det)/4,
                self.l1[ids]/100,(self.base[ids]-self.length[ids])/25,risk[ids],congestion[ids]/5,
                (self.lo[ids]>0)*1., np.clip(-lb/60,-2,2),options/6,linked/4,dd[ids]/500,
                (self.init['valid']*1.)*np.ones(size)])
            state=(f"Repair: {self.init['kind'][:64]}. {n} nets; initial success={int(self.init['valid'])}. "
                   f"Patch of {size}: extra cost {high.sum():.1f}, max {high.max():.1f}, detour {det.sum():.1f}, "
                   f"bends {int(round(feat[:,5].sum()))}, short-clearance pairs {int(linked.sum()/2)}, "
                   f"skew-limited {int(feat[:,8].sum())}, M1 slack {self.case.rho*self.length.sum()-self.l1.sum():.1f}. "
                   f"C4 alternatives {options.sum()}, favorable estimates {int((lb<-.01).sum())}, best delta {min(0.,lb.min()):.1f}.")
            regions.append(dict(index=index,nets=ids,center=center,candidates=[[a[2] for a in x] for x in alternatives],
                               rank=float(high.sum()+det.sum()),state=state,X=feat.round(6),W=W.round(6)))
        dump(self.out/'regions.json',regions)
        dump(self.out/'meta.json',dict(k=self.k,alias=self.alias,n=n,base=self.obj,valid_initial=self.init['valid'],
             path=inputs(self.k).relative_to(H.parent).as_posix(),anchor_sha=sha(dst),source_sha=sha(inputs(self.k)),
             signature=get(self.root/'meta.json')['signature'],seconds=self.prep+time.perf_counter()-t))
        return regions


    def columns(self,reg,mode):
        """R common pool, B extra fixed probes, C same count released.
        Reroute neighbors against the frozen complement. The solver resolves
        conflicts in the neighborhood and global capacity/skew/ratio limits."""
        t=time.perf_counter();idx=int(reg['index']);ids=[int(i) for i in reg['nets']]
        cols=[];calls=hits=mobile=0
        seed=self.seed+idx*871
        if mode=='R':
            for i in ids:
                self.place(i,-1)
                r=self.probe(i,self.site[i],seed+59*i,0.)
                self.place(i,1);calls+=1
                if r:cols.append((i,r));hits+=1
        for i in ids:self.place(i,-1)
        try:
            rates=[0.,.18] if mode=='R' else [0.,.05,.15,.3,.6,1.]
            for pos,i in enumerate(ids):
                sites=reg['candidates'][pos]
                for s,lam in enumerate(rates):
                    u=self.site[i]
                    if mode=='C' and sites:
                        u=self.c4[sites[s%len(sites)]];mobile+=1
                    r=self.probe(i,u,seed+59*i+199*(s+1)+(2309 if mode!='R' else 0),lam)
                    calls+=1
                    if r:cols.append((i,r));hits+=1
        finally:
            for i in ids:self.place(i,1)
        return cols,dict(attempts=calls,found=hits,unlocked_calls=mobile,seconds=time.perf_counter()-t)
    def solve(self,cols,dest,allowed,gen,full=True):
        t=time.perf_counter()
        pool=self.rows.copy();owner=list(range(self.n)); seen={routekey(r) for r in pool}
        for i,r in cols:
            key=routekey(r)
            if key not in seen:
                pool.append(r);owner.append(i);seen.add(key)
        data=[bl.parts(r) for r in pool];net=np.array(owner)
        log={};act=bl.solve(self.case,pool,net,np.array([p[2] for p in data]),np.array([p[3] for p in data]),np.arange(self.n),log)
        sel=[pool[i] for i in act]
        diff=self.base-np.array([cost(r) for r in sel])
        if diff.sum()<=1.e-6:sel=self.rows;diff[:]=0.
        old=np.array([self.rows[i]!=r for i,r in enumerate(sel)])
        moved=np.array([self.rows[i]['m1'][0]!=r['m1'][0] for i,r in enumerate(sel)])
        assert set(np.flatnonzero(moved))<=set(allowed)
        assert all(r['netname']==self.names[i] for i,r in enumerate(sel))
        gain=float(diff.sum())
        dst=dest/'route.json'
        if gain>0:
            metrics=self.rules.verify(self.case,sel)
            assert abs(metrics['objective']-self.obj+gain)<1.e-5
            dump(dst,sel)
            audit=AUD.audit(self.case.folder,dst)
            assert abs(float(audit['objective'])-metrics['objective'])<1.e-5
        else:assert not dst.exists()
        trace=dict(objective=self.obj-gain,gain=gain,changed=int(old.sum()),changed_c4=int(moved.sum()),
            direct=float(diff[moved].sum()),other=float(diff[~moved].sum()),
            delta={str(i):float(diff[i]) for i in np.flatnonzero(old)},moved=np.flatnonzero(moved),
            cols=len(pool)-self.n,solver=log,gen=gen,seconds=time.perf_counter()-t,
            route_sha=sha(dst if gain else self.out/'anchor.json'))
        dump(dest/'result.json',trace)
        return trace
