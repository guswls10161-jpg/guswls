"""Each arm starts at the raw problem and builds its own bounds and endpoint assignment."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from certify import *
clock=time.perf_counter
def order(b):
    return ('math','ai') if BOARDS.index(b)%2==0 else ('ai','math')
def work(f):
    b=f.name
    assert not (f/'prefix.json').exists(),f
    tic=clock()
    d=setup(b)
    start=clock()
    c=partition(d)
    end=clock()
    save(f/'partition.z',c)
    q=solve_plan(d,c,Tight(d))
    assert 'candidate' in q,q
    save(f/'plan_0.json',q)
    result=dict(b=b,arm=f.parent.name,load_s=start-tic,lp_s=end-start,mip_s=q['seconds'],prefix_s=clock()-tic,
        lp=c['lp_runs'],mip=q['nodes'],simplex=q['mip_lp_iters'],boxes=len(c['leaves']),arcs=q['arcs'],
        value=q['candidate'],status=q['status'],plan_sha=hashlib.sha256(json.dumps([q['site'].tolist(),q['cost'].tolist()]).encode()).hexdigest())
    save(f/'prefix.json',result)
    print('raw',b,f.parent.name,'secs',round(result['prefix_s'],3),'objective',q['candidate'],'lp',c['lp_runs'],'mip',q['nodes'],flush=True)
    return result
def pair(base,b):
    a,b2=[work(base/arm/b) for arm in order(b)]
    assert a['plan_sha']==b2['plan_sha']
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='sessions')
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        jobs=[pool.submit(pair,V15/a.root,BOARDS[i]) for i in [8,6,3,4,7,5,0,1,2]]
        for x in as_completed(jobs): x.result()
