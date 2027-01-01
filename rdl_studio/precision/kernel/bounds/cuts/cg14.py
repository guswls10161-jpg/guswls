"""Generate and verify CG rows on the conditionally feasible endpoint domain."""
from pathlib import Path
from fractions import Fraction
import json,sys,math,time
import numpy as np
from scipy import sparse
LIMIT=10000
def original(z):
    d=z.d;n=len(z.i)
    start=np.arange(n,dtype=np.int32)
    i=z.i;j=z.j
    rows=[i,d.n+j];cols=[start,start]
    r,c=d.shape
    for u in range(3):
        for v in range(3):
            x=j//c-u;y=j%c-v
            ok=(0<=x)&(x<r-2)&(0<=y)&(y<c-2)
            rows.append(d.n+d.m+(x[ok]*(c-2)+y[ok]));cols.append(start[ok])
    m=d.n+d.m+d.w
    col=np.concatenate(cols)
    A=sparse.csr_matrix((np.ones(len(col),dtype=np.int64),(np.concatenate(rows),col)),shape=(m,n))
    rhs=np.ones(m,dtype=np.int64);rhs[-d.w:]=6
    return A,rhs
def empty(z):
    return sparse.csr_matrix((0,len(z.i)),dtype=np.int64),np.zeros(0,dtype=np.int64),[]
def verifycuts(z,proof,base=None):
    """Integer-only cut coefficients. No reliance on numerical solver results."""
    if not proof:return empty(z)[:2]
    A,rhs=original(z) if base is None else base
    batches=[];limits=[]
    assert len(proof)<=500
    for batch in proof:
        assert type(batch)==list and 1<=len(batch)<=100
        rowind=[];colind=[];values=[];dens=[]
        for k,(den,inds,coef) in enumerate(batch):
            assert type(den)==int and 2<=den<=4096 and 1<=len(inds)==len(coef)<=1000
            assert all(type(i)==int and 0<=i<len(rhs) for i in inds)
            assert len(set(inds))==len(inds)
            assert all(type(i)==int and 0<i<den for i in coef)
            rowind.extend([k]*len(inds));colind.extend(inds);values.extend(coef)
            dens.append(den)
        F=sparse.csr_matrix((np.array(values,np.int64),(rowind,colind)),shape=(len(batch),len(rhs)))
        B=F@A
        d=np.array(dens,np.int64)
        B.data//=np.repeat(d,np.diff(B.indptr))
        B.eliminate_zeros();B.sort_indices()
        b=(F@rhs)//d
        assert B.nnz and B.data.min()>=1 and B.data.max()<=LIMIT and min(b)>=0 and max(b)<=10**7
        batches.append(B);limits.append(b)
        A=sparse.vstack([A,B],format='csr');rhs=np.r_[rhs,b]
    return sparse.vstack(batches,format='csr'),np.concatenate(limits)
def plainLP(A,rhs,n,c):
    import highspy as hs
    h=hs.Highs()
    for k,v in dict(output_flag=False,threads=1,random_seed=47,presolve='off',solver='simplex',simplex_strategy=1).items():
        assert h.setOptionValue(k,v)==hs.HighsStatus.kOk
    assert h.addCols(A.shape[1],c,np.zeros(A.shape[1]),np.full(A.shape[1],np.inf),0,np.zeros(A.shape[1]+1,np.int32),np.zeros(0,np.int32),np.zeros(0))==hs.HighsStatus.kOk
    assert h.addRows(len(rhs),np.r_[np.ones(n),np.full(len(rhs)-n,-np.inf)],rhs,A.nnz,A.indptr,A.indices,A.data)==hs.HighsStatus.kOk
    return h
def cuts(h,A,rhs,limit=10,maxrows=180):
    import highspy as hs
    sol=h.getSolution()
    basis=h.getBasicVariables()[1]
    x=np.array(sol.col_value)
    y=np.array(sol.row_value)
    full=np.r_[x,y[::-1]]
    z=full[basis]
    mask=np.flatnonzero(np.abs(z-np.rint(z))>1.e-6)
    pool={};seen=set()
    for idx in mask[np.argsort(np.abs((z[mask] % 1.)-.5))][:maxrows]:
        st,w=h.getBasisInverseRow(int(idx))
        if st!=hs.HighsStatus.kOk:continue
        p=np.flatnonzero(np.abs(w-np.rint(w))>1.e-7)
        if not len(p) or len(p)>700:continue
        r=Fraction(float(z[idx])).limit_denominator(512)
        choices=[r.denominator*k for k in range(1,17) if 2<=r.denominator*k<=4096]
        for den in choices:
            if np.max(abs(w[p]*den-np.rint(w[p]*den)))<1e-5:break
        else:den=0
        for div in ([den] if den else [2,3]):
            for sign in (1,-1):
                coeff=np.rint(sign*div*w[p]).astype(np.int64)%div
                inds=p[coeff>0];coeff=coeff[coeff>0]
                if not len(inds):continue
                key=(div,inds.tobytes(),coeff.tobytes())
                if key in seen:continue
                seen.add(key)
                mul=np.zeros(A.shape[0],np.int64);mul[inds]=coeff
                row=(mul@A)//div;lim=int(mul@rhs)//div
                if not 0<=lim<=10**7 or row.max()>LIMIT:continue
                gap=float(row@x)-lim
                if gap<=.0001:continue
                den2=float(np.dot(row,row))
                if den2<=0:continue
                sig=(row.tobytes(),lim)
                if sig in pool:continue
                pool[sig]=(gap/den2**.5,row,lim,[int(div),inds.tolist(),coeff.tolist()])
    taken=[]
    for quality,row,lim,word in sorted(pool.values(),key=lambda z:-z[0]):
        if quality<=1e-7:break
        if any(float(np.dot(other,row))**2>.93*float(np.dot(other,other))*float(np.dot(row,row)) for _,other,_ in taken):continue
        taken.append((word,row,lim))
        if len(taken)>=limit:break
    return taken
def rootcuts(z,rounds=8,limit=10,verbose=False,maxrows=180):
    """B, b, proof for sparse inequalities B @ x <= b over domain z.i, z.j."""
    if not len(z.i) or len(np.unique(z.i))!=z.d.n:return empty(z)
    import highspy as hs
    A,rhs=original(z)
    h=plainLP(A,rhs,z.d.n,z.cost/1.e8)
    begin=time.perf_counter();proof=[]
    for k in range(rounds+1):
        h.run()
        if h.getModelStatus()!=hs.HighsModelStatus.kOptimal:break
        val=h.getObjectiveValue()
        if verbose:
            sol=np.asarray(h.getSolution().col_value)
            print('round',k,'nfrac',((sol>1.e-7)&(sol<1.-1.e-7)).sum(),'residual',round(z.ub/1.e8-val,7),'time',round(time.perf_counter()-begin,3),flush=True)
        if k==rounds or val>z.ub/1.e8+.0001:break
        got=cuts(h,A,rhs,limit,maxrows)
        if not got:break
        B=sparse.csr_matrix(np.array([v for _,v,l in got]))
        cap=np.array([l for _,v,l in got],np.int64)
        A=sparse.vstack([A,B],format='csr');rhs=np.r_[rhs,cap]
        assert h.addRows(len(cap),np.full(len(cap),-np.inf),cap,B.nnz,B.indptr,B.indices,B.data)==hs.HighsStatus.kOk
        proof.append([w for w,_,_ in got])
    B,lim=verifycuts(z,proof)
    assert (B!=A[z.d.n+z.d.m+z.d.w:]).nnz==0 and np.array_equal(lim,rhs[z.d.n+z.d.m+z.d.w:])
    return B,lim,proof
if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from problem14 import setup,domain,upper
    name=sys.argv[1];d,cert=setup(name)
    z=domain(d,cert['leaves'][int(sys.argv[2])],cert,upper(name))
    B,rhs,proof=rootcuts(z,rounds=int(sys.argv[3]),verbose=True)
    print('Cuts verified',B.shape,B.nnz,np.max(rhs) if len(rhs) else 0)
