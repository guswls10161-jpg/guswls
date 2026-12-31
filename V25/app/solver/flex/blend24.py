"""Column-pool MILP for verified complete four-layer routes of one board.

No new route is synthesized here. A column is always the entire m1..m4
polyline of one net from one input. Optimality applies to this finite pool
only. The cheapest input is a warm start and the independent fallback.
"""
from collections import defaultdict
from pathlib import Path
import json,hashlib,time

import highspy as hs
import numpy as np
from scipy.sparse import coo_matrix
import shapely as sh

if __package__:
    from .repair24 import _load,LAB,V17
else:
    from repair24 import _load,LAB,V17

LAYERS=('m1','m2','m3','m4')
def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def parts(row):
    """Lengths as x+y*sqrt(2) where x,y are integer micrometres."""
    lens=[]
    bends=axis=diag=0
    for layer in LAYERS:
        x=y=0
        last=None
        pts=row[layer]
        for p,q in zip(pts,pts[1:]):
            dx,dy=q[0]-p[0],q[1]-p[1]
            direction=((dx>0)-(dx<0),(dy>0)-(dy<0))
            bends+=int(last is not None and direction!=last)
            last=direction
            if dx and dy:
                assert abs(dx)==abs(dy)
                y+=abs(dx)
            else:x+=abs(dx)+abs(dy)
        axis+=x
        diag+=y
        lens.append(x+y*2**.5)
    return axis+25*bends,diag,lens,bends

def conflicts(pool,net):
    """Pairs sharing a layer that fail any inter-net clearance test."""
    edges=set()
    cols=np.arange(len(net))
    def check(tree,objects,radius,owners,query_ids):
        a,b=tree.query(objects,predicate='dwithin',distance=radius-1e-8)
        i,j=query_ids[a],owners[b]
        ok=net[i]!=net[j]
        low,high=np.minimum(i[ok],j[ok]),np.maximum(i[ok],j[ok])
        edges.update(zip(low.tolist(),high.tolist()))
    for l,key in enumerate(LAYERS):
        wires=np.array([sh.LineString(r[key]) for r in pool])
        adjacent=[k for k in (l-1,l) if 0<=k<3]
        vias=sh.points([r[LAYERS[k]][-1] for k in adjacent for r in pool])
        owners=np.tile(cols,len(adjacent))
        w,v=sh.STRtree(wires),sh.STRtree(vias)
        check(w,wires,8,cols,cols)
        check(v,vias,12,owners,owners)
        check(v,wires,10,owners,cols)
    return sorted(edges)

def solve(case,pool,net,layer,bends,incumbent,log):
    n=len(case.term)
    m=len(pool)
    groups=list(case.sigma)
    ncols=m+len(groups)
    lengths=layer.sum(axis=1)
    cost=lengths+25*bends
    floor=np.full(n,np.inf)
    np.minimum.at(floor,net,cost)
    log['unconstrained_sum']=float(floor.sum())
    if len(pool)==n or cost[incumbent].sum()-floor.sum()<1.e-8:
        log['status']='no cheaper per-net combination'
        return incumbent
    # One binary per distinct route, one continuous lower bound per
    # constrained group. No big-M is needed because every net chooses once.
    bynet=[[] for _ in range(n)]
    sites=defaultdict(list)
    windows=defaultdict(list)
    for j,(r,i) in enumerate(zip(pool,net)):
        bynet[i].append(j)
        x,y=r['m1'][0]
        sites[x,y].append(j)
        for u in (0,152,304):
            for v in (0,152,304):
                windows[x-u,y-v].append(j)
    idx=[];col=[];val=[];lo=[];hi=[]
    def row(js,limit,values=None,lb=-np.inf):
        idx.extend([len(lo)]*len(js))
        col.extend(js)
        val.extend([1.]*len(js) if values is None else values)
        lo.append(lb)
        hi.append(limit)
    names=list(case.term)
    for js in bynet:row(js,1.,lb=1.)
    for js in sites.values():
        if len(js)>1:row(js,1.)
    for js in windows.values():
        if len(js)>6:row(js,6.)
    for i,nm in enumerate(names):
        g=nm.split('_')[0]
        if g not in case.sigma:continue
        j=m+groups.index(g)
        js=bynet[i]
        row(js+[j],np.inf,list(lengths[js])+[-1.],0.)
        row(js+[j],0.,list(lengths[js])+[-(1+case.sigma[g])])
    for l,key in enumerate(LAYERS):
        limit=case.cfg['routing']['rho'][key.upper()]
        if limit is not None:row(range(m),0.,layer[:,l]-limit*lengths)
    tic=time.perf_counter()
    pairs=conflicts(pool,net)
    log.update(pair_conflicts=len(pairs),geometry_seconds=time.perf_counter()-tic)
    for pair in pairs:row(pair,1.)
    Z=coo_matrix((val,(idx,col)),shape=(len(lo),ncols)).tocsr()
    # Per-net shifts leave the ranking unchanged and avoid relative tolerances
    # scaling with the absolute board cost.
    obj=np.r_[cost-floor[net],np.zeros(len(groups))]
    warm=np.zeros(ncols)
    warm[incumbent]=1.
    for k,g in enumerate(groups):
        warm[m+k]=min(lengths[incumbent[i]] for i,nm in enumerate(names) if nm.split('_')[0]==g)
    test=Z@warm
    assert (test>=np.asarray(lo)-1.e-6).all() and (test<=np.asarray(hi)+1.e-6).all()
    h=hs.Highs()
    cap=1. if n<200 else 1.5 if n<750 else 4.
    for k,v in dict(output_flag=False,threads=1,random_seed=2402,time_limit=cap,
                    mip_max_nodes=2048,mip_abs_gap=1.e-7,mip_rel_gap=1.e-9).items():
        assert h.setOptionValue(k,v)==hs.HighsStatus.kOk
    upper=np.r_[np.ones(m),np.full(len(groups),np.inf)]
    h.addCols(ncols,obj,np.zeros(ncols),upper,0,np.zeros(ncols+1,np.int32),np.zeros(0,np.int32),np.zeros(0))
    h.addRows(len(lo),np.array(lo),np.array(hi),Z.nnz,Z.indptr,Z.indices,Z.data)
    h.changeColsIntegrality(m,np.arange(m,dtype=np.int32),np.ones(m,np.uint8))
    assert h.getNumCol()==ncols and h.getNumRow()==len(lo)
    h.setSolution(ncols,np.arange(ncols,dtype=np.int32),warm)
    tic=time.perf_counter()
    h.run()
    info=h.getInfo()
    log.update(status=h.modelStatusToString(h.getModelStatus()),solver_seconds=time.perf_counter()-tic,
               solver_limit_s=cap,rows=len(lo),binary=m,continuous=len(groups),nodes=int(info.mip_node_count))
    if info.primal_solution_status!=2:return incumbent
    sel=np.flatnonzero(np.asarray(h.getSolution().col_value)[:m]>.5)
    if len(sel)!=n:return incumbent
    take=sel[np.argsort(net[sel])]
    if not np.array_equal(net[take],np.arange(n)):return incumbent
    return take

