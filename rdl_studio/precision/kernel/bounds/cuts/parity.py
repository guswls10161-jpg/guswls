"""Sparse half-integral CG candidates via row reduction over GF(2)."""
import numpy as np
import math,time
from scipy import sparse
def bitvals(mask):
    a=[]
    while mask:
        v=mask&-mask;a.append(v.bit_length()-1);mask^=v
    return np.asarray(a,dtype=np.int64)
def half(h,A,rhs,nets,n,limit=16,tries=8,rnd=123):
    sol=h.getSolution()
    x=np.asarray(sol.col_value)
    y=np.asarray(sol.row_value)
    dual=np.asarray(sol.row_dual)
    frac=np.flatnonzero((x>1.e-7)&(x<1.-1.e-7))
    if not len(frac):return []
    full=np.flatnonzero(x>=1.-1.e-7)
    frac=frac[np.argsort(x[frac])]
    active=np.flatnonzero((y>=rhs-1.e-6)&(y<=rhs+1.e-6))
    F=A[active][:,frac].tocoo()
    ok=(F.data%2)>0
    rows=active[F.row[ok]]
    cols=F.col[ok]
    red,idx=np.unique(rows,return_inverse=True)
    masks=[0]*len(red)
    for i,j in zip(idx.tolist(),cols.tolist()):masks[i]|=1<<j
    R=A[red]
    rhs2=(rhs[red]-np.asarray(R[:,full].sum(axis=1)).ravel())%2
    degree=np.asarray([m.bit_count() for m in masks])
    base=np.log(degree)+.15*np.log(1+np.diff(R.indptr))-.05*np.log(1.e-4+abs(dual[red]))
    rng=np.random.default_rng(rnd)
    seen=set();candidates=[]
    pi=[1<<i for i in range(len(red))]
    maskrhs=list(map(int,rhs2))
    for k in range(tries):
        basis={}
        order=np.argsort(base+(rng.random(len(red))-.5)*(k%5))
        for i in order:
            a=masks[i];w=pi[i];b=maskrhs[i]
            while a:
                j=a.bit_length()
                if j not in basis:
                    basis[j]=(a,w,b);break
                a1,w1,b1=basis[j]
                if w.bit_count()<w1.bit_count():basis[j]=(a,w,b)
                a^=a1;w^=w1;b^=b1
            if b and a.bit_count()<6 and w.bit_count()<=500 and w not in seen:
                seen.add(w)
                loss=x[frac[bitvals(a)]].sum()
                if loss<.99:candidates.append((w,(1-loss)/(w.bit_count()**.5)))
    candidates.sort(key=lambda p:-p[1])
    terms=[];grp=[]
    for k,(w,_) in enumerate(candidates[:200]):
        ids=red[bitvals(w)]
        terms.extend(ids);grp.extend([k]*len(ids))
    if not terms:return []
    F=sparse.csr_matrix((np.ones(len(terms),np.int64),(grp,terms)),shape=(grp[-1]+1,len(rhs)))
    G=F@A
    # Complement columns with x=1 by activating the corresponding net row.
    carry=G[:,full].tocoo()
    odd=(carry.data%2)>0
    H=sparse.csr_matrix((np.ones(sum(odd),np.int64),(carry.row[odd],nets[full[carry.col[odd]]])),shape=F.shape)
    F=F+H
    G=G+H@A
    G.data//=2;G.eliminate_zeros();G.sort_indices()
    b=(F@rhs)//2
    viol=G@x-b
    norms=G.multiply(G).sum(axis=1).A1
    chosen=[]
    for j in np.argsort(-viol/np.sqrt(np.maximum(1,norms))):
        if viol[j]<1.e-5 or b[j]>10**7:continue
        if F.indptr[j+1]-F.indptr[j]>1000:continue
        row=G[j].toarray().ravel()
        if row.max()>10000:continue
        if any(float(row@other)**2>.93*float(other@other)*float(norms[j]) for w,other,s in chosen):continue
        ids=F.indices[F.indptr[j]:F.indptr[j+1]].tolist()
        assert len(set(ids))==len(ids) and F[j].data.max()==1
        chosen.append(([2,ids,[1]*len(ids)],row,int(b[j])))
        if len(chosen)>=limit:break
    return chosen
