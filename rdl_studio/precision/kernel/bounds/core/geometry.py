"""All-pair lower bounds in 10^-8 um units. Solver-independent certificate evaluator."""
from pathlib import Path
from fractions import Fraction
from functools import lru_cache
from collections import Counter
import math, json, csv, hashlib
import numpy as np
V=Path(__file__).resolve().parent
ROOT=Path.cwd().resolve()
T=100_000_000
A=4*T
D=math.isqrt(32*T*T)
R=168
INF=10**16
M=12000*T
BOARDS=[f'{s}_{i}' for s in ('small','medium','large') for i in (1,2,3)]
@lru_cache(maxsize=1)
def minima():
    # All possible floored minimum lengths, clamped at 1300 um.
    cut=1300*T
    return np.array(sorted({a*A+math.isqrt(32*(k*T)**2) for a in range(326) for k in range(231)
                           if 72*T<=a*A+math.isqrt(32*(k*T)**2)<=cut}),np.int64)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def params(path):
    stack=[];fields={}
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        s=line.split('#')[0].rstrip()
        if not s or s.strip().startswith('-'):continue
        indent=len(s)-len(s.lstrip())
        k,v=s.strip().split(':',1)
        while stack and stack[-1][0]>=indent:stack.pop()
        if not v.strip():stack.append((indent,k))
        else:fields['.'.join([x[1] for x in stack]+[k])]=v.strip()
    for key,val in {'layout.L':4,'spec.delta':4,'eta':25,'spec.sc_via.micro':20,'spec.sc_via.C4':28,'spec.sc_via.via':12,
                    'spec.sc_wire.micro':18,'spec.sc_wire.C4':26,'spec.sc.micro':48,'spec.sc.C4':152,'placement.q':3,'placement.p':6}.items():
        assert int(fields[key])==val
    return fields
def points(file,prefix):
    with file.open(encoding='utf-8-sig') as fh:
        data=list(csv.DictReader(fh))
    p=np.array([[int(d[prefix+'_x']),int(d[prefix+'_y'])] for d in data],np.int64)
    assert np.all(p%4==0) and len(np.unique(p,axis=0))==len(p)
    return p,data
@lru_cache(maxsize=2)
def straight(full):
    # Obstacle-free four-ray lower bound. Order M1,M4,M2,M3 preserves total displacement.
    n=2*R+1
    src=np.full((n,n),INF,np.int64);src[R,R]=0
    for step,diag,limit in [(7,5,None),(5,4,(7,8) if full else None),(3,3,None),(3,3,None)]:
        dst=np.full_like(src,INF)
        if limit is not None:
            for k in range(step,limit[0]+1):
                np.minimum(dst[k:,:],src[:-k,:]+A*k,out=dst[k:,:])
            for k in range(diag,limit[1]+1):
                np.minimum(dst[k:,k:],src[:-k,:-k]+D*k,out=dst[k:,k:])
        else:
            pos=A*np.arange(n,dtype=np.int64)[:,None]
            dst[step:,:]=np.minimum.accumulate(src-pos,axis=0)[:-step]+pos[step:]
            ray=np.full_like(src,INF)
            ray[diag:,diag:]=src[:-diag,:-diag]+D*diag
            for y in range(diag+1,n):
                np.minimum(ray[y,diag+1:],ray[y-1,diag:-1]+D,out=ray[y,diag+1:])
            dst=np.minimum(dst,ray)
        src=np.minimum.reduce([np.rot90(dst,k) for k in range(4)])
    return np.minimum(src[R:,R:],(R+1)*A)
class Problem:
    def __init__(self,b):
        assert b in BOARDS and __debug__
        self.b=b
        p=ROOT/'data/ASK_competition'/b.split('_')[0]/('instance_'+b)
        files=[p/'problem'/x for x in ('input_'+b+'.yaml','micro_bump.csv','C4_candidate.csv')]
        self.data=[sha(x) for x in files]

        cfg=params(files[0])
        W,H=int(cfg['layout.W']),int(cfg['layout.H'])
        micro,mr=points(files[1],'micro');site,_=points(files[2],'C4')
        self.full=len(micro)==(W//48+1)*(H//48+1) and np.all(micro%48==0) and np.all((micro>=0)&(micro<=[W,H]))
        # At a missing neighbour beyond the boundary the outermost center could have 
        # up to 47 um of unobstructed room. Check actual boundary margin before capping.
        self.full=bool(self.full and W%48<=28 and H%48<=28)
        dims=[np.unique(q) for q in site.T]
        r,c=map(len,dims)
        assert r*c==len(site) and all(np.all(np.diff(z)==152) for z in dims)
        assert all(0<=q[0]<152 and 0<=end-q[-1]<152 for q,end in zip(dims,(W,H)))
        self.site=np.array([(x,y) for x in dims[0] for y in dims[1]])
        self.shape=(r,c)
        words=np.array([q['group'] for q in mr])
        live=words!='dummy'
        self.net=micro[live];self.g=words[live]
        self.n=len(self.net);self.m=len(self.site)
        ms={tuple(p) for p in micro.tolist()}
        self.dense=np.array([self.full or all((x+48*k,y+48*l) in ms for k in (-1,0,1) for l in (-1,0,1)) for x,y in self.net.tolist()])
        self.interior=((self.site[:,0]>dims[0][0]) & (self.site[:,1]>dims[1][0]) &
                       (self.site[:,0]<dims[0][-1]) & (self.site[:,1]<dims[1][-1]))
        assert self.n==int(cfg['signal.N'])
        self.sigma={}
        for group,count in sorted(Counter(self.g).items()):
            assert count==int(cfg['signal.'+group])
            val=cfg.get('routing.sigma.'+group,'null')
            if val not in ('null','~'):self.sigma[group]=1+Fraction(val)
        self.w=(r-2)*(c-2)
        # Geometric truncation is exact on the certificate side: every omitted
        # pair costs at least leftover[i] even when its dual price is zero.
        self.cut=1300*T
        base=straight(self.full)
        parts=[]
        for u in range(0,self.n,48):
            delta=np.abs(self.net[u:u+48,None,:]-self.site[None,:,:])//4
            x=np.maximum(*delta.transpose(2,0,1));y=np.minimum(*delta.transpose(2,0,1))
            val=np.maximum(72*T,(x-y)*A+y*D)
            ii,jj=np.where(val<self.cut)
            parts.append((ii+u,jj,x[ii,jj],y[ii,jj],val[ii,jj]))
        self.i,self.j,self.x,self.y,self.raw=[np.concatenate(z) for z in zip(*parts)]
        self.zero=np.maximum(self.raw,base[np.minimum(self.x,R),np.minimum(self.y,R)])
        self.lin=np.minimum(self.zero,self.raw+25*T)
        self.groups=list(self.sigma)
        self.gidx=[np.where(self.g[self.i]==g)[0] for g in self.groups]
        self.gnets=[np.where(self.g==g)[0] for g in self.groups]
        self.begin=np.searchsorted(self.i,np.arange(self.n))
        assert np.array_equal(self.i[self.begin],np.arange(self.n))
        self.root=tuple((72*T,self.cut) for _ in self.groups)
        self.reach=False
    def init_reach(self):
        from reach import table
        self.reach=True
        stride=600*T
        mode=2*self.dense[self.i].astype(np.int64)+self.interior[self.j].astype(np.int64)
        self.reach_table={}
        arc=self.raw<520*T
        shift=(131*self.x+self.y)*stride
        for flag in np.unique(mode[arc]):
            tab=table(bool(flag&2),bool(flag&1))
            tabledata=np.concatenate([np.append(np.asarray(tab[x][y],np.int64),520*T)+stride*(131*x+y) for x in range(131) for y in range(x+1)])
            assert np.all(np.diff(tabledata)>=0)
            self.reach_table[flag]=tabledata
            select=np.where(arc & (mode==flag))[0]
            h=shift[select]
            self.zero[select]=np.maximum(self.zero[select],tabledata[np.searchsorted(tabledata,h)]-h)
        self.lin=np.minimum(self.zero,self.raw+25*T)
        self.reach_indices=[]
        for idx in self.gidx:
            ids=idx[self.raw[idx]<520*T]
            assert self.x[ids].max()<=130
            bymode=[]
            for flag in np.unique(mode[ids]):
                select=ids[mode[ids]==flag]
                bymode.append((select,shift[select],flag))
            self.reach_indices.append(bymode)
    def costs(self,box):
        c=self.lin.copy()
        for k,(g,idx,(a,b)) in enumerate(zip(self.groups,self.gidx,box)):
            ratio=self.sigma[g]
            H=((b+1)*ratio.numerator)//ratio.denominator if b!=self.cut else INF
            z=np.maximum(self.zero[idx],a)
            l=np.maximum(self.raw[idx],a)
            c[idx]=np.minimum(np.where(z<=H,z,M),np.where(l<=H,l+25*T,M))
            if self.reach and a<520*T:
                for ids,shift,flag in self.reach_indices[k]:
                    tabledata=self.reach_table[flag]
                    adj=tabledata[np.searchsorted(tabledata,shift+(a-130))]-shift
                    z=np.maximum(np.maximum(adj,self.zero[ids]),a)
                    l=np.maximum(self.raw[ids],a)
                    c[ids]=np.minimum(np.where(z<=H,z,M),np.where(l<=H,l+25*T,M))
        return c
    def penalty(self,price):
        assert price.shape==(self.m+self.w,) and price.dtype==np.int64
        assert np.min(price)>=0 and np.max(price)<10**15
        p=price[:self.m].copy().reshape(self.shape)
        weights=price[self.m:].reshape(self.shape[0]-2,self.shape[1]-2)
        for u in range(3):
            for v in range(3):p[u:u+weights.shape[0],v:v+weights.shape[1]]+=weights
        return p.ravel()
    def evaluate(self,c,price,box):
        cost=c+self.penalty(price)[self.j]
        cap=np.full(self.n,self.cut,dtype=np.int64)
        for g,idx,(a,b) in zip(self.groups,self.gnets,box):
            ratio=self.sigma[g]
            if (b+1)*ratio.numerator<self.cut*ratio.denominator:cap[idx]=M
        pi=np.minimum(np.minimum.reduceat(cost,self.begin),cap)
        lhs=int(pi.sum())-sum(map(int,price[:self.m]))-6*sum(map(int,price[self.m:]))
        return lhs,pi


