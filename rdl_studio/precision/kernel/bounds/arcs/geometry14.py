"""Tighten arbitrary net--C4 lower bounds in 1e-8 um ticks. No MIP or candidate input."""
from pathlib import Path
from functools import lru_cache
from hashlib import sha256
from fractions import Fraction
import os,sys,math,ctypes,subprocess
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=Path.cwd().resolve()
T=10**8
AX=4*T
CUT=1300*T
FEE=25*T
HUGE=12000*T
DIAG=np.array([math.isqrt(32*(k*T)**2) for k in range(25001)],dtype=np.int64)
lattice=np.unique((np.arange(502)[:,None]*AX+DIAG[:356][None,:]).ravel())
dirs=((1,0),(1,1),(0,1),(-1,1),(-1,0),(-1,-1),(0,-1),(1,-1))
@lru_cache(maxsize=1)
def lib():
    abc=HERE/'arc14.c'
    dst=HERE/('arc14_'+sha256(abc.read_bytes()).hexdigest()[:12]+('.dll' if os.name=='nt' else '.so'))
    if not dst.exists():
        args=[sys.executable,'-B','-m','ziglang','cc'] if os.name=='nt' else ['cc','-fPIC']
        partial=dst.with_name(str(os.getpid())+'_'+dst.name)
        env=dict(os.environ,TEMP=str(HERE),TMP=str(HERE),TMPDIR=str(HERE),
                 ZIG_GLOBAL_CACHE_DIR=str(HERE/'tmp/zig_global'),ZIG_LOCAL_CACHE_DIR=str(HERE/'tmp/zig_local'))
        subprocess.run(args+['-O3','-shared','-o',str(partial),str(abc)],check=True,cwd=HERE,env=env)
        if not dst.exists():
            try:partial.replace(dst)
            except PermissionError:
                if not dst.exists():raise
    dll=ctypes.CDLL(str(dst))
    dll.compute.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*8
    dll.compute.restype=None
    return dll
def read_ends(pos,bumps,w,h,seq,via):
    xs=pos[:,0]//4;ys=pos[:,1]//4
    assert np.all(pos%4==0) and np.all(bumps%4==0)
    pp=bumps//4
    assert np.all((pp-pp[:1])%seq==0)
    assert ((0<=pp)&(pp<=[w,h])).all()
    grid=np.zeros((w+1,h+1),np.bool_);grid[tuple(pp.T)]=True
    assert grid[xs,ys].all()
    ends=[]
    for t,(u,v) in enumerate(dirs):
        limit=np.full(len(xs),max(w,h))
        if u:limit=np.minimum(limit,w-xs if u>0 else xs)
        if v:limit=np.minimum(limit,h-ys if v>0 else ys)
        reach=limit.copy()
        ids=np.arange(len(xs))
        for step in range(seq,int(limit.max())+1,seq):
            ids=ids[limit[ids]>=step]
            hit=grid[xs[ids]+step*u,ys[ids]+step*v]
            gap=math.isqrt((via*via-1)//(2 if t&1 else 1))+1
            reach[ids[hit]]=step-gap
            ids=ids[~hit]
            if not len(ids):break
        ends.append(reach)
    return np.ascontiguousarray(np.column_stack([xs,ys,*ends]),np.int32)
@lru_cache(maxsize=3)
def refined_fractions(S):
    # Every path with cost <= 2000 um has integer objective part + 4*q*sqrt(2),
    # q < 400. Above 2000 um retain the existing lower bound instead.
    assert T<=S<=10**14 and S%T==0
    order=np.argsort(DIAG[:401]%T)
    fracT=DIAG[:401][order]%T
    fracS=np.array([math.isqrt(32*(int(k)*S)**2)%S for k in order],np.int64)
    assert np.all(np.diff(fracT)>0) and np.all(np.diff(fracS)>0)
    return np.r_[fracT,T],np.r_[fracS,S]
def refined(cost,S=10**11):
    ft,fs=refined_fractions(S)
    cost=np.asarray(cost,np.int64)
    cut=cost>=2000*T
    n,f=np.divmod(cost,T)
    return np.where(cut,cost*(S//T),n*S+fs[np.searchsorted(ft,f)])
class Tight:
    def __init__(self,d):
        from geometry import params,points
        self.d=d
        home=ROOT/'data/ASK_competition'/d.b.split('_')[0]/('instance_'+d.b)/'problem'
        cfg=params(home/('input_'+d.b+'.yaml'))
        w,h=self.w,self.h=int(cfg['layout.W'])//4,int(cfg['layout.H'])//4
        assert 0<w<=2500 and 0<h<=2500
        micro,_=points(home/'micro_bump.csv','micro')
        self.ends4=read_ends(d.net,micro,w,h,12,5)
        self.ends1=read_ends(d.site,d.site,w,h,38,7)
        self.count=0
        self.masks=[d.g==g for g in d.groups]
    def limits(self,box):
        d=self.d
        lo=np.zeros(d.n,np.int64);hi=np.full(d.n,HUGE,np.int64)
        for k,(g,(a,b)) in enumerate(zip(d.groups,box)):
            ratio=d.sigma[g]
            lo[self.masks[k]]=a
            if b!=CUT:hi[self.masks[k]]=((int(b)+1)*ratio.numerator)//ratio.denominator
        return lo,hi
    def tighten(self,box,idx,c,witness=False):
        d=self.d
        idx=np.asarray(idx,dtype=np.int64)
        lo,hi=self.limits(box)
        i=d.i[idx];j=d.j[idx]
        return self.pairs(i,j,lo[i],hi[i],c[idx],witness)
    def precise(self,box,idx,c,S=10**11):
        return refined(self.tighten(box,idx,c),S)
    def pairs(self,i,j,lo,hi,lb,witness=False):
        # lb is a lower bound on any admissible pair under this interval.
        self.count+=len(i)
        lo=np.ascontiguousarray(lo,np.int64);hi=np.ascontiguousarray(hi,np.int64)
        lb=np.ascontiguousarray(lb,np.int64)
        a=np.ascontiguousarray(self.ends1[j],np.int32);b=np.ascontiguousarray(self.ends4[i],np.int32)
        assert lo.shape==hi.shape==lb.shape==(len(i),) and a.shape==b.shape==(len(i),10)
        # HUGE serves as a finite lower bound even if a path extends beyond
        # the numerical upper limit of an unconstrained group. Keep the bent
        # fallback below that limit for all arcs used in the proof.
        assert np.all((lo>=0)&(lo<=HUGE-FEE)&(hi>=lo)&(lb>=0)&(lb<=HUGE))
        assert np.all((np.abs(a[:,:2]-b[:,:2]).sum(axis=1,dtype=np.int64)*AX)<=HUGE-FEE)
        target=lattice[np.searchsorted(lattice,np.minimum(lb,2000*T))]
        out=np.empty_like(lo);vias=np.full((len(i),3,2),-1,np.int32)
        lib().compute(self.w,self.h,len(i),*[q.ctypes.data for q in (a,b,DIAG,lo,hi,target,out,vias)])
        out=np.maximum(lb,out)
        return (out,vias) if witness else out
if __name__=='__main__':
    print(lib())
