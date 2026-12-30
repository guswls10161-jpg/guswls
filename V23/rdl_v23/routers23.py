from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inputs23 import *
from lite.graph import arrays,graph

def route_control(k):
    root,m,f=paths(k)
    if not (f/'plan_0.json').exists():return k+' no plan'
    if (root/'controls.json').exists():return k+' complete'
    lite=configure(k,True)
    router,policies,init=lite._runtime()
    model=policies[int(f.name[-1])]
    assert router.DIRECT
    plan=get(f/'plan_0.json')
    assert plan['status']=='Optimal'
    out={}
    flags=['math','full','noGNN','noPPO','neither']
    random.Random(23066+int(m['signature'][:6],16)).shuffle(flags)
    for arm in flags:
        g=root/'router'/arm/f.name
        g.mkdir(parents=True,exist_ok=True)
        for name in ('plan_0.json','partition.z','prefix.json'):
            shutil.copyfile(f/name,g/name)
        start=time.perf_counter()
        q=lite.read_plan(g)
        action=model.global_choice()
        recs=[]
        if arm=='math':
            w,r=router.play(q,151,verify=True)
        else:
            ppo=arm in ['full','noGNN']
            gnn=arm in ['full','noPPO']
            if gnn:key,data,risk=model.rank(q)
            else:
                key,xy1,xy2,cost=arrays(q)
                data=graph(xy1,xy2,cost) if ppo else None
                risk=np.full(len(q['micro']),.5,dtype='f')
            def decide(step,failed):
                if not ppo:return 0
                rec=model.act(key,data,risk,failed,action,step)
                recs.append(rec)
                return rec['action']
            w,r=router.play(q,151,action,risk,decide,verify=True)
        if w:
            save(g/'route.json',w)
            assert r['strict'] and r['valid'] and sha(g/'route.json')==r['route_sha']
        elapsed=time.perf_counter()-start
        if w:
            assert run.certificate.audit_path(g/'route.json')==r['witness']
            if arm!='math':
                save(g/'guide.json',dict(risk=risk,qwen=action,ppo=r['ppo_actions'][-1],fold=int(f.name[-1]),
                    plan_sha=sha(g/'plan_0.json'),route_sha=r['route_sha']))
        d=dict(history=r.pop('history'),records=recs)
        save(g/'details.json',d)
        save(g/'physical.json',dict(r,arm=arm,board=f.name,main=True,physical_s=elapsed))
        out[arm]=dict(valid=r['valid'],calls=r['wire_calls'],attempts=r['attempts'],seconds=elapsed,
            actions=Counter(r['ppo_actions']),route=r.get('route_sha'),objective=r['objective'])
    if m['kind']=='public':
        assert out['full']['valid'] and out['math']['valid']
        for arm,prev in [('full','fixed'),('math','math')]:
            assert out[arm]['route']==sha(H.parent/'rdl_v22/public/inputs'/prev/f.name/'route.json')
    save(root/'controls.json',dict(key=k,attempt_limit=router.MAX_ATTEMPTS,sequence=flags,rows=out))
    return (k,[(a,r['valid'],r['calls']) for a,r in out.items()])
if __name__=='__main__':
    ks=get(H/f'lists/{sys.argv[1]}.json')
    parallel(route_control,[k for k in reversed(ks) if (paths(k)[2]/'plan_0.json').exists() and get(paths(k)[2]/'plan_0.json')['status']=='Optimal'],int(sys.argv[2]))
