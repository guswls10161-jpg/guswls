from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inputs23 import *
def solve_cohort(key):
    root,m,f=paths(key)
    dest=root/'result.json'
    if dest.exists():return get(dest)
    lite=configure(key,True)
    import route17
    c=run.certificate
    start=time.perf_counter()
    b=m['alias']
    d=c.setup(b)
    load_s=time.perf_counter()-start
    p=run.prefix.partition(d)
    assert p['datasets']==list(m['raw'].values())
    save(f/'partition.z',p)
    g=c.Tight(d)
    items=[]
    attempts=[]
    t0=time.perf_counter()
    for j,row in enumerate(p['leaves'][:32 if b.startswith('small') else 6]):
        ub=min([r['candidate'] for r in items],default=float('inf'))
        diff=ub-row['bound']/p['scale']
        if j and diff<.0001:break
        if j and time.perf_counter()-t0>110:break
        try:
            q=run.prefix.solve_plan(d,p,g,k=j,band=max(1.,min(50.,diff+.001)),limit=65 if not j else 18)
        except (AssertionError,ValueError,IndexError) as exc:
            attempts.append(dict(k=j,error=repr(exc),trace=traceback.format_exc()[-600:]))
            continue
        attempts.append({k:x for k,x in q.items() if k not in ['site','micro','cost']})
        if 'candidate' in q and q['status']=='Optimal':items.append(q)
    save(root/'plans.json',attempts)
    def finish(status,**kw):
        r=dict(board=key,status=status,elapsed=time.perf_counter()-start,plans=len(attempts),**kw)
        save(dest,r)
        return r
    if not items:return finish('no_candidate')
    items.sort(key=lambda r:r['candidate'])
    before=time.perf_counter()-start
    mistakes=[]
    for q in items[:4]:
        assert q['micro'].tolist()==[list(xy(r)) for r in active(rows(source(root,b)))]
        save(f/'plan_0.json',q)
        record=dict(b=b,arm='inputs',load_s=load_s,lp_s=p['seconds'],mip_s=sum(a.get('seconds',0) for a in attempts),
            prefix_s=time.perf_counter()-start,lp=p['lp_runs'],mip=sum(max(0,a.get('nodes',0)) for a in attempts),
            simplex=sum(max(0,a.get('mip_lp_iters',0)) for a in attempts),boxes=len(p['leaves']),arcs=q['arcs'],value=q['candidate'],
            status=q['status'],plan_sha=hashlib.sha256(run.json.dumps([q['site'].tolist(),q['cost'].tolist()]).encode()).hexdigest())
        save(f/'prefix.json',record)
        original=route17.play
        ev={}
        def observed(*args,**kwargs):
            w,x=original(*args,**kwargs);ev.update(x);return w,x
        try:
            route17.play=observed
            lite.play(f,seed=151,arm='inputs')
        except RuntimeError:
            if not ev or ev.get('valid',True):raise
            mistakes.append(dict(k=q['k'],**ev))
            save(root/'failed.json',mistakes)
            continue
        finally:route17.play=original
        ph=get(f/'physical.json')
        assert ph['strict'] and ph['valid'] and sha(f/'route.json')==ph['route_sha']
        assert c.audit_path(f/'route.json')==ph['witness']
        return finish('routed',obj=ph['objective'],gap=ph['objective']-p['lower']/p['scale'],
            prefix_s=record['prefix_s'],physical_s=ph['physical_s'],active=sum(a['bound']/p['scale']<ph['objective']-1e-7 for a in p['leaves']),
            calls=ph['wire_calls']+sum(i['wire_calls'] for i in mistakes),failed=len(mistakes),selected=q['k'],
            first=attempts[0].get('candidate'),mip=record['mip'])
    return finish('not_lifted',calls=sum(i['wire_calls'] for i in mistakes),failed=len(mistakes))
if __name__=="__main__":
    ks=tests() if sys.argv[1]=="test" else get(H/f"lists/{sys.argv[1]}.json")
    parallel(solve_cohort,list(reversed(ks)),int(sys.argv[2]))

