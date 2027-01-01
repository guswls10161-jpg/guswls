from pathlib import Path
import sys,os,time,math,json,csv,zlib,hashlib
from fractions import Fraction
from types import SimpleNamespace
from functools import lru_cache
V14=Path(__file__).resolve().parent
ROOT14=Path.cwd().resolve()
OLD=V14/'core'
sys.path[:0]=[str(V14),str(OLD)]
from geometry import *
from build import Search,sparse_price
S=10**11
K=S//T
def save(file,obj):
    assert file.resolve().is_relative_to(V14)
    file.parent.mkdir(parents=True,exist_ok=True)
    tmp=file.with_suffix('.tmp')
    b=json.dumps(obj,allow_nan=False,separators=(',',':'),default=lambda x:x.tolist()).encode()
    tmp.write_bytes(zlib.compress(b,2) if file.suffix=='.z' else b)
    tmp.replace(file)
def get(file):
    return json.loads(zlib.decompress(file.read_bytes())) if file.suffix=='.z' else read(file)
def boxof(rec):
    t=minima()
    return tuple((int(t[u]),int(t[v])) for u,v in rec['intervals'])
def unpack(d,w):
    p=np.zeros(d.m+d.w,dtype=np.int64)
    for j,v in w:
        assert type(j)==type(v)==int and 0<=j<len(p) and not p[j] and 0<v<10**15
        p[j]=v
    return p
def domain(d,rec,cert,ub):
    box=boxof(rec);c=d.costs(box)
    price=unpack(d,cert['prices'][rec['price']])
    lb,pi=d.evaluate(c,price,box)
    assert lb==rec['bound']
    rc=c+d.penalty(price)[d.j]-pi[d.i]
    assert rc.min()>=0
    gap=ub-lb
    omit=np.full(d.n,d.cut,np.int64)
    for g,ids,(a,b) in zip(d.groups,d.gnets,box):
        ratio=d.sigma[g]
        if (b+1)*ratio.numerator<d.cut*ratio.denominator:omit[ids]=10**16
    if np.any(omit-pi<gap):
        # Missing pairs are explicitly bounded by their actual octile distance and price.
        p=d.penalty(price)[:d.m]
        for i in np.flatnonzero(omit-pi<gap):
            x,y=np.abs(d.net[i]-d.site).T//4
            r=np.maximum(x,y)*A+np.minimum(x,y)*(D-A)
            if getattr(d,'recovery_sparse',False):
                # Recovery adds non-contiguous candidates. A larger scalar
                # radius cannot prove every omitted arc was screened.
                present=np.zeros(d.m,dtype=bool)
                end=d.begin[i+1] if i+1<d.n else len(d.i)
                present[d.j[d.begin[i]:end]]=True
            else:
                present=r<getattr(d,'radius14',d.cut)
            assert np.all(((r+p-pi[i])>=gap)|present),(d.b,i,pi[i]/T,gap/T)
    idx=np.flatnonzero((rc<gap)&(c<M))
    return SimpleNamespace(d=d,box=box,c=c,idx=idx,i=d.i[idx],j=d.j[idx],cost=c[idx],lb=lb,pi=pi,
        price=price,rc=rc[idx],ub=ub,gap=gap,rec=rec)
def setup(b):
    d=Problem(b)
    if b=='large_3':
        d.radius14=1550*T
        rows=[]
        for u in range(0,d.n,48):
            delta=np.abs(d.net[u:u+48,None,:]-d.site[None,:,:])//4
            x=np.maximum(*delta.transpose(2,0,1));y=np.minimum(*delta.transpose(2,0,1))
            val=(x-y)*A+y*D
            i,j=np.where((val>=d.cut)&(val<d.radius14))
            rows.append((i+u,j,x[i,j],y[i,j],val[i,j]))
        arrays=[np.concatenate([old]+[r[k] for r in rows]) for k,old in enumerate((d.i,d.j,d.x,d.y,d.raw))]
        perm=np.lexsort((arrays[1],arrays[0]))
        d.i,d.j,d.x,d.y,d.raw=[a[perm] for a in arrays]
        d.begin=np.searchsorted(d.i,np.arange(d.n))
        d.gidx=[np.where(d.g[d.i]==g)[0] for g in d.groups]
        base=straight(d.full)
        d.zero=np.maximum(d.raw,base[np.minimum(d.x,R),np.minimum(d.y,R)])
    d.init_reach()
    return d

V15=V14
from arcs.geometry14 import Tight,refined
from cuts.cg14 import rootcuts,plainLP,original,sparse
from physical.channel14 import cliques

def instance(d,cert,k,geo,region=None,ub=None):
    z=domain(d,cert['leaves'][k],cert,ub if ub is not None else cert["ub"])
    if region is not None:
        z.box=boxof(dict(intervals=region))
        z.c=d.costs(z.box)
        z.cost=z.c[z.idx]
    z.orig=z.cost
    z.cost=geo.tighten(z.box,z.idx,z.c)
    x=refined(z.cost)
    d.micro=d.net
    cuts=cliques(d.b,d,z.i,z.j)
    ext=np.array(sorted({a for *_,arcs in cuts for a in arcs}),np.int64)
    z.i=np.r_[z.i,z.i[ext]];z.j=np.r_[z.j,z.j[ext]]
    z.cost=np.r_[z.cost,np.maximum(z.cost[ext],d.raw[z.idx[ext]]+math.isqrt(2048*T*T)-32*T)]
    z.extra=cuts;z.x=refined(z.cost);z.ext=ext
    return z
from scipy.optimize import linear_sum_assignment
import highspy as hs
def project(d,A,r,j,x):
    n=len(j)
    r0=d.n
    r1=r0+d.m
    r2=r1+d.w
    D=A[:r0]
    Y=A[r0:r1]
    Y0=np.unique(j)
    Y=Y[Y0]
    C=A[r2:]
    col=np.arange(d.m)
    yx,yy=col//d.shape[1],col%d.shape[1]
    views=[]
    for u in range(3):
        for v in range(3):
            t,w=yx-u,yy-v
            ids=np.flatnonzero((t>=0)&(t<d.shape[0]-2)&(w>=0)&(w<d.shape[1]-2))
            views.append((t[ids]*(d.shape[1]-2)+w[ids],ids))
    a,b=[np.concatenate(x) for x in zip(*views)]
    W=sparse.csr_matrix((np.ones(len(a)),(a,b)),shape=(d.w,d.m))[:,Y0]
    assert (W@Y-A[r1:r2]).nnz==0
    m=len(Y0)
    Z=sparse.bmat([[D,None],[Y,-sparse.eye(m)],[None,W],[C,None]],format='csr')
    upper=np.r_[np.ones(d.n),np.zeros(m),r[r1:]]
    lower=np.r_[np.ones(d.n),np.zeros(m),np.full(len(r)-r1,-np.inf)]
    binary=np.r_[np.unique(C.indices),n+np.arange(m)].astype('int32')
    costs=np.r_[x,np.zeros(m)]
    h=hs.Highs()
    for key,val in dict(output_flag=False,threads=1,time_limit=80.,random_seed=41,mip_rel_gap=1.e-10,mip_abs_gap=1.e-6).items():
        assert h.setOptionValue(key,val)==hs.HighsStatus.kOk
    h.addCols(n+m,costs,np.zeros(n+m),np.ones(n+m),0,np.zeros(n+m+1,np.int32),np.zeros(0,np.int32),np.zeros(0))
    h.addRows(len(lower),lower,upper,Z.nnz,Z.indptr,Z.indices,Z.data)
    h.changeColsIntegrality(len(binary),binary,np.ones(len(binary),np.uint8))
    return h,Z,C,Y0,lower,upper,binary

def extract(h,d,i,j,x,Y0,C):
    n=len(i)
    if h.getInfo().primal_solution_status==2:
        var=np.asarray(h.getSolution().col_value)
        use=Y0[var[n:]>.5]
        assert len(use)==d.n
        selected=np.unique(C.indices)
        force=selected[var[selected]>.5]
        costs=np.full((d.n,d.m),np.inf)
        valid=np.setdiff1d(np.arange(n),selected)
        np.minimum.at(costs,(i[valid],j[valid]),x[valid])
        costs[i[force]]=np.inf
        costs[i[force],j[force]]=x[force]
        ids,take=linear_sum_assignment(costs[:,use])
        sites=use[take]
        return sites,costs[ids,sites]

def base(z):
    A,h=original(z)
    if z.extra:
        E=sparse.lil_matrix((len(z.extra),len(z.i)),dtype=np.int64)
        for e,(*_,li) in enumerate(z.extra):E[e,list(li)]=1
        A=sparse.vstack([A,E],format='csr');h=np.r_[h,np.full(len(z.extra),2)]
    return A,h


