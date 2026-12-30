"""Produce density-price certificates. Solver output is never trusted by verify.py."""
from pathlib import Path
import sys,time,json,heapq,itertools
sys.path.insert(0,str(Path(__file__).resolve().parent))
from geometry import *
import highspy as hs
from scipy import sparse
def sparse_price(price):
    return [[int(k),int(price[k])] for k in np.flatnonzero(price)]
class Search:
    def __init__(self,d):
        self.d=d;n,m=d.n,d.m
        r,c=d.shape
        wi=np.arange(d.w).reshape((r-2,c-2))
        ss=np.arange(m).reshape((r,c))
        ix=np.stack([ss[a:a+r-2,b:b+c-2].ravel() for a in range(3) for b in range(3)])
        windows=sparse.coo_matrix((np.ones(ix.size),(np.tile(wi.ravel(),9),ix.ravel())),shape=(d.w,m))
        self.windows=windows.tocsc()
        self.indices=np.flatnonzero(d.raw<430*T)
        self.used=np.zeros(len(d.i),bool)
        self.used[self.indices]=True
        self.h=hs.Highs()
        for k,v in dict(output_flag=False,threads=1,random_seed=13,presolve='off',solver='simplex',simplex_strategy=4).items():
            assert self.h.setOptionValue(k,v)==hs.HighsStatus.kOk
        right=np.r_[np.ones(n+m),np.full(d.w,6.)]
        assert self.h.addRows(len(right),np.r_[np.ones(n),np.full(m+d.w,-np.inf)],right,0,np.zeros(len(right)+1,np.int32),np.zeros(0,np.int32),np.zeros(0))==hs.HighsStatus.kOk
        # Artificial unpriced destinations make every restricted subproblem feasible.
        assert self.h.addCols(n,np.full(n,M/T),np.zeros(n),np.full(n,np.inf),n,np.arange(n+1,dtype=np.int32),np.arange(n,dtype=np.int32),np.ones(n))==hs.HighsStatus.kOk
        self.add(self.indices,d.lin)
        self.cur=d.lin.copy()
        self.runs=0
    def add(self,idx,cost):
        d=self.d
        i,j=d.i[idx],d.j[idx]
        k=np.arange(len(i))
        X=sparse.coo_matrix((np.ones(len(i)),(i,k)),shape=(d.n,len(i)))
        Y=sparse.coo_matrix((np.ones(len(i)),(j,k)),shape=(d.m,len(i)))
        Z=sparse.vstack([X,Y,self.windows[:,j]],format='csc')
        assert self.h.addCols(len(i),cost[idx]/T,np.zeros(len(i)),np.full(len(i),np.inf),Z.nnz,Z.indptr,Z.indices,Z.data)==hs.HighsStatus.kOk
    def solve(self,box,limit=10):
        d=self.d;h=self.h
        c=d.costs(box)
        changed=np.flatnonzero((self.cur!=c)[self.indices]).astype(np.int32)
        if len(changed):assert h.changeColsCost(len(changed),changed+d.n,c[self.indices[changed]]/T)==hs.HighsStatus.kOk
        self.cur=c
        best=-10**18
        for loop in range(limit):
            h.run();self.runs+=1
            assert h.getModelStatus()==hs.HighsModelStatus.kOptimal
            y=np.asarray(h.getSolution().row_dual)
            price=np.maximum(0,np.rint(-T*y[d.n:]).astype(np.int64))
            val,pi=d.evaluate(c,price,box)
            if val>best:best=val;P=price
            if h.getObjectiveValue()-val/T<.0001:break
            rc=c+d.penalty(price)[d.j]-(T*y[:d.n])[d.i]
            idx=np.flatnonzero((rc<-1e3)&(~self.used))
            if not len(idx):break
            idx=idx[np.argsort(rc[idx])[:max(600,d.n*3)]]
            self.add(idx,c)
            self.used[idx]=True
            self.indices=np.r_[self.indices,idx]
        return best,P

