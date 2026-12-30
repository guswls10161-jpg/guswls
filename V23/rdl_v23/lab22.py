from pathlib import Path
import sys
H=Path(__file__).resolve().parent
sys.path[:0]=[str(H),str(H/'engine')]
from boards22 import *
import importlib,shutil,time,traceback
from concurrent.futures import ProcessPoolExecutor,as_completed

def paths(k):
    root=H/'corpus'/k
    meta=get(root/'meta.json')
    return root,meta,root/'inputs'/meta['alias']
def configure(k,physical=False):
    root,m,f=paths(k)
    run.init_worker()
    import geometry,arcs.geometry14 as arcs,physical.channel14 as channel
    assert geometry.Problem is run.certificate.Problem and arcs.Tight is run.certificate.Tight
    geometry.ROOT=arcs.ROOT=run.certificate.ROOT14=root
    run.certificate.ctx.cache_clear()
    @lru_cache(None)
    def micros(b):return set(map(xy,rows(source(root,b))))
    channel._micros=micros
    if physical:
        import lite
        lite.startup()
        import route17
        lift=importlib.import_module('routing.lift')
        route17.ROOT=lift.ROOT=root
        lift.board.cache_clear()
        lite.HOME=lite.files.HOME=H
        assert route17.DIRECT and route17.board is lift.board
        route17.MAX_ATTEMPTS=1500 if m['kind']=='public' else 20
        return lite
def prepare(k):
    root,m,f=paths(k)
    out=root/'result.json'
    if out.exists():return get(out)
    result=dict(board=k,status='error')
    try:
        lite=configure(k,True)
        if not (f/'prefix.json').exists():run.prefix.work(f)
        plan=get(f/'plan_0.json')
        part=get(f/'partition.z')
        assert part['datasets']==list(m['raw'].values())
        assert plan['micro']==[list(xy(r)) for r in active(rows(source(root,m['alias'])))]
        result.update(active=sum(a['bound']/part['scale']<plan['candidate']-1e-7 for a in part['leaves']),
            gap=plan['candidate']-plan['lb'],prefix_s=get(f/'prefix.json')['prefix_s'],obj=plan['candidate'])
        if plan['status']!='Optimal':
            result['status']='mip_limit'
        else:
            import route17
            # Public preparation includes only the short pilot used on synthetic cases.
            # Final matched public routes are recomputed in routers23 with the 1500 cap.
            route17.MAX_ATTEMPTS=20
            event={}
            original=route17.play
            def observed(*args,**kwargs):
                w,x=original(*args,**kwargs);event.update(x);return w,x
            try:
                route17.play=observed
                if not (f/'physical.json').exists():lite.play(f,seed=151,arm='inputs')
                p=get(f/'physical.json')
                assert p['strict'] and p['valid'] and sha(f/'route.json')==p['route_sha']
                assert run.certificate.audit_path(f/'route.json')==p['witness']
                result.update(status='routed',physical_s=p['physical_s'],calls=p['wire_calls'])
            except RuntimeError:
                if event.get('status')!='not_lifted':raise
                result.update(status='not_lifted',calls=event['wire_calls'])
                save(root/'failed.json',event)
            finally:route17.play=original
    except Exception as e:
        result.update(error=traceback.format_exc())
        save(root/'screen_error.json',result)
        print(result,flush=True)
    if result['status']!='error':save(out,result)
    return result
def parallel(fn,items,jobs):
    with ProcessPoolExecutor(jobs) as pool:
        futs=[pool.submit(fn,i) for i in items]
        for f in as_completed(futs):
            r=f.result()
            print(r if not isinstance(r,dict) else {k:v for k,v in r.items() if k!='error'},flush=True)
def pilot():
    for j in range(12):
        kind=['islands','bands','external','border'][j%4]
        yield layout('p%02d'%j,223400+j,kind,[3,3,3,2,3,2],['small_1','small_2','small_3'][j//4],1 if kind=='external' else None)
if __name__=='__main__':
    parallel(prepare,list(pilot()) if sys.argv[1]=='pilot' else sys.argv[2:],int(sys.argv[1]) if sys.argv[1]!='pilot' else 8)
