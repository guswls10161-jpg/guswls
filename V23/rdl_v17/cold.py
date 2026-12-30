"""From-scratch raw-input LP partition and integer endpoint proposals."""
import sys,os,heapq
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from concurrent.futures import ProcessPoolExecutor,as_completed

def partition(d):
    start=time.perf_counter()
    widths=[len(ids) for ids in d.gnets];t=minima()
    s=Search(d)
    root=tuple((0,len(t)-1) for _ in d.groups)
    def coords(box):
        return tuple((int(t[u]),int(t[v])) for u,v in box)
    prices=[];work=[]
    def insert(box,k):
        b=coords(box)
        lb=d.evaluate(d.costs(b),prices[k],b)[0]
        heapq.heappush(work,(lb,box,k,False))
    val,p=s.solve(coords(root));prices.append(p)
    heapq.heappush(work,(val,root,0,True))
    while True:
        v,box,k,done=heapq.heappop(work)
        if not done:
            better,price=s.solve(coords(box),limit=6)
            if better>v:
                v=better;k=len(prices);prices.append(price)
            if work and v>work[0][0]:
                heapq.heappush(work,(v,box,k,True))
                continue
        if all(x==y for x,y in box) or len(work)>390:
            heapq.heappush(work,(v,box,k,True))
            break
        g=max(range(len(box)),key=lambda j:widths[j]*(int(t[box[j][1]])-int(t[box[j][0]])))
        l,r=box[g]
        mid=int(np.searchsorted(t,(int(t[l])+int(t[r]))//2))
        if r==len(t)-1 and t[l]<600*T:mid=int(np.searchsorted(t,int(t[l])+80*T))
        if r-l<8:mid=(l+r+1)//2
        mid=max(l+1,min(r,mid))
        for portion in [(l,mid-1),(mid,r)]:
            insert(tuple(portion if u==g else b for u,b in enumerate(box)),k)
        if len(work)%60==0:print('region',d.b,len(work),s.runs,round(v/T,5),flush=True)
    used=sorted({row[2] for row in work})
    remap={k:j for j,k in enumerate(used)}
    leaves=[dict(intervals=box,price=remap[k],bound=v) for v,box,k,_ in sorted(work)]
    return dict(board=d.b,datasets=d.data,groups=d.groups,scale=T,prices=[sparse_price(prices[k]) for k in used],
                leaves=leaves,lower=leaves[0]['bound'],lp_runs=s.runs,seconds=time.perf_counter()-start)
def solve_plan(d,c,geo,k=0,limit=90,band=50):
    tic=time.perf_counter()
    # Only used for candidate generation. Proof always re-screens against the actual feasible upper.
    rec=c['leaves'][k]
    z=instance(d,c,k,geo,ub=rec['bound']+int(band*T))
    A,r=base(z)
    h,Z,C,Y0,lo,hi,binary=project(d,A,r,z.j,z.x/S)
    for key,val in dict(time_limit=float(limit),mip_abs_gap=1.e-7,mip_rel_gap=0.,mip_feasibility_tolerance=1.e-9).items():h.setOptionValue(key,val)
    h.run()
    info=h.getInfo()
    sol=dict(board=d.b,k=k,box=z.box,lb=rec['bound']/T,arcs=len(z.i),binary=len(binary),domain=band,
        nodes=int(info.mip_node_count),status=h.modelStatusToString(h.getModelStatus()),mip_lp_iters=int(info.simplex_iteration_count))
    if info.primal_solution_status==2:
        jj,x=extract(h,d,z.i,z.j,z.x/S,Y0,C)
        sol.update(micro=d.net,site=d.site[jj],cost=x,candidate=float(x.sum()),solver_value=h.getObjectiveValue())
    sol['seconds']=time.perf_counter()-tic
    return sol
def pilot(b):
    dest=V15/'pilot'/b
    tic=time.time();d=setup(b)
    c=partition(d)
    save(dest/'partition.z',c)
    print('LP',b,len(c['leaves']),c['lp_runs'],c['lower']/T,boxof(c['leaves'][0]),round(time.time()-tic,2),flush=True)
    geo=Tight(d)
    for k in [0]:
        q=solve_plan(d,c,geo,k)
        save(dest/f'plan_{k}.json',q)
        print('plan',b,k,q['status'],q.get('candidate'),q['nodes'],round(time.time()-tic,2),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(7) as pool:
        fs=[pool.submit(pilot,b) for b in (sys.argv[1:] or [BOARDS[j] for j in (3,4,8,6,0,1,2,5,7)])]
        for f in as_completed(fs):
            try:f.result()
            except Exception:
                import traceback;traceback.print_exc()
