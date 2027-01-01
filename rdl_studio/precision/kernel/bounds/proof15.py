"""Integer proof for raw V17 runs. Algorithms ported from V15, all numerical evidence is regenerated."""
from pathlib import Path
import sys,os,time,heapq,itertools
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cold import *
from cuts.cg14 import verifycuts,plainLP,cuts
from cuts.parity import half
from collections import Counter
COUNT=Counter()

@lru_cache(maxsize=128)
def threshold(ub):
    # Feasible objective is n+q*sqrt(32), n,q>=0 integers. For any two
    # feasible values <= ub/T, enumerate ALL possible nonzero |q1-q2|.
    # Distance to the nearest integer, rounded down on both sides, is
    # a lower bound on any strictly positive difference (equal q gives >=1).
    cap=math.isqrt(ub*ub//(32*T*T))
    delta=S
    for i in range(1,cap+1):
        r=math.isqrt(32*(i*S)**2)%S
        delta=min(delta,r,S-1-r)
    assert delta>0
    return ub*K-delta+1
def duel(z,A,h,price,rows=()):
    """Recompute net prices after rounding capacity multipliers. All arithmetic is integer."""
    n=z.d.n
    assert len(price)==len(h)-n and price.dtype==np.int64
    assert int(price.max())<=10**17 and int(price.min())>=-10**17
    caps=h[n:].copy()
    if rows:
        for i,low,high in rows:
            assert n<=i<n+z.d.m+z.d.w
            caps[i-n]=low if price[i-n]<0 else high
    signed={i-n for i,_,_ in rows}
    assert all(int(i) in signed for i in np.flatnonzero(price<0))
    sub=A[n:,:]
    assert sub.data.min()>=0 and sub.data.max()<=10000
    # A column touches <= 11 physical capacity rows plus the cutting planes.
    r=z.d.m+z.d.w
    worst=10*int(np.max(abs(price[:r])))+sum(int(abs(p))*int(v) for p,v in zip(price[r:],sub[r:].max(axis=1).toarray().ravel())) if len(price)>r else 10*int(np.max(abs(price)))
    assert worst+int(z.x.max())<9*10**18
    cost=z.x+price@sub
    pi=np.full(n,np.iinfo(np.int64).max,np.int64)
    np.minimum.at(pi,z.i,cost)
    assert np.all(pi<np.iinfo(np.int64).max)
    return sum(map(int,pi))-sum(int(a)*int(b) for a,b in zip(caps,price))

def decode(price,word):
    used=set()
    for i,x in word:
        assert type(i)==type(x)==int and i not in used and 0<=i<len(price) and abs(x)<=10**17
        used.add(i);price[i]=x
    return price
def encode(p,old=None):
    return [[int(i),int(p[i])] for i in np.flatnonzero(p if old is None else p-old)]
def split(region,t):
    a,p=t
    assert type(a)==type(p)==int and 0<=a<len(region)
    l,h=region[a]
    assert l<=p<h
    return [region[:a]+[new]+region[a+1:] for new in ([l,p],[p+1,h])]
def branchcheck(z,A,rhs,tree,price,lb,rows):
    if 'p' in tree:
        p=decode(price.copy(),tree['p'])
        val=duel(z,A,rhs,p,rows)
        assert val==tree['v']
        lb=max(lb,val)
    else:p=price
    if 'row' not in tree:return lb
    i=tree['row'];k=tree['at']
    assert type(i)==type(k)==int and z.d.n<=i<z.d.n+z.d.m+z.d.w
    low,high=next(((l,u) for a,l,u in reversed(rows) if a==i),(0,int(rhs[i])))
    assert low<=k<high
    return min(branchcheck(z,A,rhs,tree[side],p,lb,rows+[(i,l,u)]) for side,l,u in (('no',low,k),('yes',k+1,high)))
def checkregion(d,cert,geo,k,reg,tree,stats):
    old=cert['leaves'][k]['bound']*K
    if 'split' in tree:
        sub=split(reg,tree['split'])
        return min(checkregion(d,cert,geo,k,s,tree[name],stats) for s,name in zip(sub,('no','yes')))
    z=instance(d,cert,k,geo,reg)
    stats['regions']+=1;stats['endpoints']+=len(z.idx);stats['channels']+=len(z.extra)
    if len(np.unique(z.i))<d.n:return cert['ub']*K
    A,rhs=base(z)
    B,b=verifycuts(z,tree['cg'],(A,rhs))
    stats['cuts']+=len(b)
    if len(b):
        A=sparse.vstack([A,B],format='csr');rhs=np.r_[rhs,b]
    if 'bb' in tree:
        stats['branches']+=json.dumps(tree['bb']).count('"row"')
        return branchcheck(z,A,rhs,tree['bb'],np.zeros(len(rhs)-d.n,np.int64),old,[])
    price=decode(np.zeros(len(rhs)-d.n,np.int64),tree['p'])
    v=duel(z,A,rhs,price)
    assert v==tree['v']
    return max(old,v)
def run(h):
    COUNT['proof_lp']+=1;h.run()
    status=h.getModelStatus()
    if status==hs.HighsModelStatus.kInfeasible:
        ok,has,ray=h.getDualRay()
        assert has
        return np.asarray(ray)*50000,True
    assert status==hs.HighsModelStatus.kOptimal,status
    return np.asarray(h.getSolution().row_dual),False

def price14(y,n):
    return np.rint(np.maximum(-y[n:],0)*S).astype(np.int64)

def push(h,A,rhs,got):
    COUNT['cuts']+=len(got);B=sparse.csr_matrix(np.array([v for _,v,l in got],np.int64))
    cap=np.array([l for _,v,l in got],np.int64)
    A=sparse.vstack([A,B],format='csr');rhs=np.r_[rhs,cap]
    assert h.addRows(len(cap),np.full(len(cap),-np.inf),cap,B.nnz,B.indptr,B.indices,B.data)==hs.HighsStatus.kOk
    return A,rhs

def search(z,iters=40,budget=0,verbose=False):
    d=z.d
    A,rhs=base(z)
    if len(np.unique(z.i))<d.n:return dict(empty=True),z.ub*K
    h=plainLP(A,rhs,d.n,z.x/S)
    cg=[];goal=threshold(z.ub)
    for k in range(iters+1):
        y,bad=run(h)
        delta=z.ub/T-h.getObjectiveValue()
        if verbose and k%5==0:print('round',k,'gap',delta,flush=True)
        if bad or k>=iters or delta<1e-6:break
        got=cuts(h,A,rhs,10,60)
        if not got:got=cuts(h,A,rhs,10,500)
        if not got:break
        A,rhs=push(h,A,rhs,got)
        cg.append([w for w,_,_ in got])
    p=price14(y,d.n)
    lb=duel(z,A,rhs,p)
    tree=dict(cg=cg,p=encode(p),v=lb,frac=int(sum((a>.00001 and a<.99999) for a in h.getSolution().col_value)))
    if budget and lb<goal and not bad:

        tree,lb=solve_tree(h,z,A,rhs,tree,p,lb,goal,budget)
    return tree,lb

def recurse(d,cert,k,geo,reg,rounds,budget,depth=0):
    COUNT['boxes']+=1;z=instance(d,cert,k,geo,reg)
    widths=[(j-i)/T for i,j in z.box]
    broad=max(widths)>3.0
    tree,lb=search(z,0 if broad else rounds,0 if broad else budget)
    if lb<threshold(z.ub) and (broad or (not tree.get('frac',1) and max(widths)>0.3)) and depth<5:
        a=int(np.argmax(widths));i,j=reg[a]
        cut=[a,(i+j)//2]
        sub=split(reg,cut)
        (left,lo),(right,hi)=[recurse(d,cert,k,geo,r,rounds,budget,depth+1) for r in sub]
        if min(lo,hi)>lb:
            tree=dict(split=cut,no=left,yes=right)
            lb=min(lo,hi)
    return tree,lb

def solve_tree(h,z,A,rhs,tree,p,lb,goal,budget,verbose=False,guide=None):
    tic=time.time();d=z.d;n=d.n;r=d.m+d.w
    work=[];counter=itertools.count()
    top=dict(p=encode(p),v=int(lb))
    root=lb
    take=0;minfinish=goal
    unbranched=0
    ntried=np.zeros((r,2));scores=np.zeros((r,2))
    def collect(cur,currows,curp,v):
        nonlocal minfinish,unbranched
        if v>=goal:return
        sol=h.getSolution()
        Y=np.array(sol.row_value)[n:n+r]
        frac=abs(Y-np.rint(Y))
        ids=np.flatnonzero(frac>1.e-6)
        if not len(ids):
            minfinish=min(minfinish,v);unbranched+=1;return
        quality=np.where(ids<d.m,1.,.7)*frac[ids]
        if ntried.sum()>10:
            means=(scores.sum(axis=0)+1)/(ntried.sum(axis=0)+1)
            predict=(scores[ids]+means)/(ntried[ids]+1.)
            dx=Y[ids]%1
            quality=quality**.3*np.sqrt(predict[:,0]*predict[:,1]*dx*(1-dx))
        top_idx=np.argsort(-quality)[:10]
        idx=ids[top_idx]
        decision=None
        if guide is not None:
            selected,decision=guide.choose(idx,quality[top_idx],sol.col_value)
            idx=idx[selected:selected+1]
        choices=[(int(i+n),int(math.floor(Y[i])),float(Y[i]%1)) for i in idx]
        heapq.heappush(work,(v,next(counter),cur,currows,curp,choices,decision))
    collect(top,[],p,lb)
    current=[]
    h.setOptionValue("simplex_dual_edge_weight_strategy",1)
    def solve(rows):
        nonlocal take,current
        COUNT['children']+=1;take+=1
        upd={i:(-np.inf,float(rhs[i])) for i,_,_ in current}
        for i,l,u in rows:upd[i]=(l,u)
        lo,hi=zip(*upd.values())
        h.changeRowsBounds(len(upd),np.array(list(upd),np.int32),np.asarray(lo,float),np.asarray(hi,float))
        current=rows
        y,bad=run(h)
        vals=price14(y,n)
        for i,l,u in rows:vals[i-n]=int(round(-y[i]*S))
        v=duel(z,A,rhs,vals,rows)
        return vals,v,bad
    while work and take<budget:
        v,t,cur,rows,parent,choices,decision=heapq.heappop(work)
        if v>=minfinish:break
        i,k,x=choices[0]
        if guide is not None:guide.record(i,decision,COUNT)
        lo,hi=next(((l,u) for a,l,u in reversed(rows) if a==i),(0,int(rhs[i])))
        cur.update(row=i,at=k)
        for a,(name,l,u,wt) in enumerate((('no',lo,k,x),('yes',k+1,hi,1-x))):
            child={};cur[name]=child
            detail=rows+[(i,l,u)]
            price,b,bad=solve(detail)
            ntried[i-n,a]+=1;scores[i-n,a]+=min(100,max(0,(b-v)/S)/max(wt,.01))
            if b>v:
                child.update(p=encode(price,parent),v=b)
            else:price=parent
            if bad:minfinish=min(minfinish,max(b,v))
            else:collect(child,detail,price,max(b,v))
        if verbose and take%50==0:
            print(d.b,take,'remain',len(work),'gap',round((goal-min([minfinish]+[t[0] for t in work]))/S,6),'secs',round(time.time()-tic,2),flush=True)
    lb=min([minfinish]+[t[0] for t in work])
    tree=dict(cg=tree['cg'],bb=top,lp_runs=take,integral=unbranched)
    return tree,lb

def join(z,proofs):
    n=z.d.n+z.d.m+z.d.w
    m=n+len(z.extra)
    pool={};order=[];levels=[]
    for words,basecount in proofs:
        lookup=list(range(n))+[-1]*(basecount-n)
        for batch in words:
            for den,inds,coeff in batch:
                use=[(lookup[i],c) for i,c in zip(inds,coeff)]
                if any(i<0 for i,c in use) or len({i for i,c in use})!=len(use):
                    lookup.append(-1);continue
                items=tuple(sorted(use))
                key=(den,items)
                if key not in pool:
                    pool[key]=m+len(order)
                    order.append([den,[i for i,c in items],[c for i,c in items]])
                    levels.append(1+max([levels[i-m] for i,c in items if i>=m]+[0]))
                lookup.append(pool[key])
    result=[];new=list(range(m))+[-1]*len(order)
    j=m
    for level in sorted(set(levels)):
        group=[]
        for i,l in enumerate(levels):
            if l!=level:continue
            den,ind,coef=order[i]
            group.append([den,[new[t] for t in ind],coef])
            new[m+i]=j;j+=1
        for p in range(0,len(group),95):result.append(group[p:p+95])
    return result

