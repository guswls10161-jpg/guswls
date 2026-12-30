"""V18 nets/graph.py geometry, with float32 SciPy CSR instead of torch COO."""
import hashlib
from functools import lru_cache
import numpy as np
from scipy.sparse import csr_matrix

FEATURES = ('axis','diag','length','target','extra','thin_axis','thin_diag','axial','diagonal',
            'turn','log_choices','inverse_choice','modes','close_micro','same_channel',
            'crossings','tight','collinear','near','conflict','pads','micro_load')
def arrays(plan):
    m,s,t = [np.ascontiguousarray(plan[k],dtype=np.float64) for k in ('micro','site','cost')]
    if t.ndim!=1 or not len(t) or m.shape!=(len(t),2) or s.shape!=m.shape:
        raise ValueError('Wrong plan dimensions')
    if not all(np.isfinite(d).all() for d in (m,s,t)) or np.any(t<=0):
        raise ValueError('Non-finite or invalid routing targets')
    h=hashlib.sha256()
    for field in (m,s,t):h.update(field.tobytes())
    return h.hexdigest(),m,s,t

@lru_cache(maxsize=1)
def compositions():
    # Approximate routing flexibility by legal layer-length compositions for
    # each of the 16 axial/diagonal layer sequences. This never excludes a route.
    ticks=np.arange(513)
    options=[]
    limits=(((7,31),(3,512),(3,512),(5,7)),((5,33),(3,512),(3,512),(4,8)))
    for mode in range(16):
        table=np.zeros((2,len(ticks)));table[:,0]=1.
        for layer in range(4):
            kind=(mode>>layer)&1
            lo,hi=limits[kind][layer]
            table[kind]=np.convolve(table[kind],((ticks>=lo)&(ticks<=hi)).astype(float))[:len(ticks)]
        options.append(table)
    return np.asarray(options)

def sq(a):return (a*a).sum(1)
def cross(a,b):return a[:,0]*b[:,1]-b[:,0]*a[:,1]
def distance(p,a,b):
    v=b-a
    alpha=np.clip(((p-a)*v).sum(1)/np.maximum(sq(v),1.),0.,1.)
    return np.sqrt(sq(p-a-alpha[:,None]*v))

def graph(m,s,t):
    n=len(t)
    v=m-s
    near_axis,long_axis=np.sort(np.abs(v),axis=1).T
    axis=long_axis-near_axis
    core=axis+np.sqrt(2.)*near_axis
    extra=np.maximum(0,t-core)
    chord=np.sqrt(sq(v))
    mid=(m+s)*.5
    # Bounding-circle filter before pairwise point/segment distances.
    i,j=np.triu_indices(n,1)
    local=sq(mid[i]-mid[j])<=(120.+.5*(chord[i]+chord[j]))**2
    i,j=i[local],j[local]
    a,b,c,d=s[i],m[i],s[j],m[j]
    hit=(cross(b-a,c-a)*cross(b-a,d-a)<0)&(cross(d-c,a-c)*cross(d-c,b-c)<0)
    gap=np.minimum.reduce([distance(a,c,d),distance(b,c,d),distance(c,a,b),distance(d,a,b)])
    gap[hit]=0.
    orth=np.abs(cross(v[i],v[j]))/np.maximum(chord[i]*chord[j],1.)
    dm,ds=np.sqrt(sq(b-d)),np.sqrt(sq(a-c))
    crowd=np.exp(-gap/48)+.4*np.exp(-dm/75)
    collinear=(orth<1e-8)&(gap<2)
    conflict=np.exp(-gap/12)*(1+(.6-orth)**2)+.8*hit+2*collinear
    def totals(w):
        return np.bincount(i,weights=w,minlength=n)+np.bincount(j,weights=w,minlength=n)
    def relation(w):
        w=np.where(w<.01,0.,w)
        keep=w>0
        src,dst=i[keep],j[keep]
        idx=np.stack((np.r_[src,dst],np.r_[dst,src]))
        vals=np.tile(w[keep],2)/(1.+totals(w)[idx[0]])**.8
        return csr_matrix((vals.astype('f4'),(idx[0],idx[1])),shape=(n,n))
    parts=compositions()
    counts=parts[:,0,np.minimum(512,np.rint(axis/4).astype(int))]*parts[:,1,np.minimum(512,np.rint(near_axis/4).astype(int))]
    flexibility=np.log1p(counts.sum(0))
    features=np.column_stack((axis/240,near_axis/160,chord/320,t/320,np.log1p(extra)/4,
        np.exp(-axis/20),np.exp(-near_axis/20),near_axis==0,axis==0,np.isclose(extra,25.,atol=1e-5),
        flexibility/10,1/(1+flexibility),np.count_nonzero(counts,axis=0)/6,
        np.log1p(totals(dm<50)),np.log1p(totals((orth<.08)&(gap<20))),np.log1p(totals(hit)),
        np.log1p(totals(gap<12)),np.log1p(totals(collinear)),np.log1p(totals(crowd))/2,
        np.log1p(totals(conflict))/2,np.log1p(totals(ds<=216))/2,np.log1p(totals(dm<90))/2))
    assert features.shape==(n,len(FEATURES))
    return np.clip(features,0,6).astype('f4'),relation(crowd),relation(conflict)

def failed_ids(x,n):
    ids=np.asarray(x).reshape(-1)
    if len(ids) and (ids.dtype.kind not in 'iu' or len(ids)!=len(set(ids.tolist())) or ids.min()<0 or ids.max()>=n):
        raise ValueError('Invalid failure IDs')
    return ids.astype('i8')
def observation(g,risk,failed,qwen,step):
    x=g[0]
    n=len(x)
    risk=np.asarray(risk,float)
    if risk.shape!=(n,) or not np.all(np.isfinite(risk)&(risk>=0.)&(risk<=1.)):
        raise ValueError('GNN risk shape/range mismatch')
    ids=failed_ids(failed,n)
    if step not in (0,1) or qwen not in range(4):raise ValueError('Invalid step/strategy')
    f=x[ids] if len(ids) else np.zeros((1,x.shape[1]))
    z=risk[ids] if len(ids) else np.zeros(1)
    # Board-level, failed-neighbourhood geometry, GNN scores and Qwen context.
    features=[n/1000,x[:,3].mean(),x[:,3].std(),x[:,7].mean(),x[:,8].mean(),
              x[:,11].mean(),x[:,18].mean(),x[:,19].mean(),x[:,15].mean(),
              risk.mean(),risk.std(),risk.max(),
              len(ids)*12/n,np.log1p(len(ids))/4,f[:,3].mean(),f[:,7].mean(),
              f[:,18].mean(),f[:,19].mean(),z.mean(),z.max(),z.std(),float(step),
              *[float(qwen==a) for a in range(4)]]
    assert len(features)==26
    return np.asarray(features,'f4')
