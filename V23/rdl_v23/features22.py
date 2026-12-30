"""Freeze a five-arm portfolio and train regularized routing-context selectors on matched cases."""
from pathlib import Path
import sys
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
from race22 import *
from scipy.spatial import cKDTree
import copy
FIELDS22=['intercept','logGap','active','logNodes','binary','arcs/net','tight','lowPressure','overlap','anisotropy',
        'neighbourMean','neighbourCV','meanCost','spanCV','sameSiteDemand','diagonal','logSimplex']
def context(k):
    root,m,f=paths(k)
    p=get(f/'plan_0.json')
    part=get(f/'partition.z')
    return dict(plan=p,prefix=get(f/'prefix.json'),active=sum(a['bound']/part['scale']<p['candidate']-1e-7 for a in part['leaves']))
def features(ctx):
    p=ctx['plan'];n=len(p['cost']);z=np.asarray(p['micro'],float)
    sites=np.asarray(p['site'],float)
    costs=np.asarray(p['cost'])
    near=cKDTree(z).query_ball_point(z,152,return_length=True)-1
    v=np.abs(sites-z)
    family=np.ptp(z,axis=0)
    delta=max(0,p['candidate']-p['lb'])
    site_ids=cKDTree(sites).query(z)[1]
    x=[1.,math.log1p(delta)/2,math.log1p(ctx['active'])/2,math.log1p(p['nodes'])/3,
        p['binary']/p['arcs']*3,p['arcs']/n/10,int(delta<1e-4),int(ctx['active']<=2),
        1-len(set(map(tuple,(z/152).astype(int))))/n,np.log(max(family)/max(1,min(family))),
        near.mean()/10,near.std()/max(.5,near.mean()),costs.mean()/250,costs.std()/costs.mean(),
        1-len(set(site_ids))/n,np.mean(v.min(axis=1)/np.maximum(1,v.max(axis=1))),np.log1p(p['mip_lp_iters'])/6]
    assert np.isfinite(x).all() and len(x)==len(FIELDS22)
    return np.clip(x,-3,3)
def decide(model,x,ucb=0):
    scores={}
    for id,a in model['arms'].items():
        z=np.linalg.solve(a['A'],x)
        scores[id]=float(z@a['b']+ucb*math.sqrt(max(0.,z@x)))
    return max(scores,key=scores.get),scores

