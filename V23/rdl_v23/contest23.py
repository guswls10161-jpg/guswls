"""Full branch-and-cut comparisons. Each job owns one output tree. No label shortcuts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from features22 import *
from contextlib import nullcontext
import json
sys.path.insert(0,str(H/'hem'))
BATCH=[2,3,4,6,8,10]
def program(code):
    p=rule("p",code)['policy']
    return dict(p,limit=BATCH[int(code[7])])
def candidate(id,code,mode='off'):
    return dict(id=id,code=code,policy=program(code),mode=mode)
def references(k):
    fixed=old(int(paths(k)[1]['alias'][-1]))[0]
    model=get(H.parent/'rdl_v22/models/lock.json')['models']['mixed_high']
    feat=features(context(k))
    arm,scores=decide(model,feat)
    p=(model['portfolio'][arm] or fixed)['policy']
    if k.startswith('p'):
        for tag,pol in [('fixed',fixed['policy']),('v22',p)]:
            assert pol==get(H.parent/'rdl_v22/public/inputs'/tag/k[1:]/'policy.json')
    return [MATH,fixed,dict(id='v22',policy=p,code='',winner=arm),dict(id='v22lim8',policy=dict(p,limit=8),code='')]
def srcfolder(k,arm):
    root,m,f=paths(k)
    if m['kind']=='public':return root/'router'/('math' if arm=='math' else 'full')/f.name
    return f
def dest(phase,k,arm):
    root,m,f=paths(k)
    return root/phase/arm/f.name
def evidence(phase,k):return H/'races'/phase/(k+'.json')
def good(k):
    return (paths(k)[0]/'controls.json').exists() if k.startswith('p') else get(paths(k)[0]/'result.json')['status']=='routed'
def init23(bar):
    global gate
    gate=bar
    run.init_worker()
    import cuts20
    cuts20.HOME=H
    from reach import table
    for flag in (True,False):
        for v in (True,False):table(flag,v)
def run23(args):
    phase,k,pol=args
    arm=pol['id']
    mode=pol.get('mode','off')
    assert all(re.fullmatch('[A-Za-z0-9_]+',x) for x in (k,phase,arm))
    f=srcfolder(k,arm)
    g=dest(phase,k,arm)
    done=g/'result.json'
    rec=dict(key=k,id=arm,mode=mode,code=pol['code'],policy=pol['policy'],status='error')
    try:
        configure(k)
        if done.exists():
            cached=get(done)
            for key in ('id','mode','policy','key','code'):assert cached[key]==rec[key]
            if gate:gate.wait(timeout=240)
            return cached
        if g.exists():
            backup=g.with_name(g.name+'~incomplete'+str(time.time_ns()))
            assert g.resolve().is_relative_to(H/'corpus') and backup.resolve().is_relative_to(H/'corpus')
            g.rename(backup)
        g.mkdir(parents=True)
        for fn in ['plan_0.json','prefix.json','partition.z','route.json','details.json']+([] if arm=='math' else ['guide.json']):
            shutil.copyfile(f/fn,g/fn)
        save(g/'physical.json',dict(get(f/'physical.json'),arm=arm,main=False))
        if pol['policy'] is not None:save(g/'policy.json',pol['policy'])
        if mode!='off':
            from hem23 import activate
            controller=activate(mode)
        else:controller=nullcontext({})
        if gate:gate.wait(timeout=240)
        rec['start_ns']=time.perf_counter_ns()
        with controller as trace:
            tick=time.perf_counter_ns()
            y=run.train_one(g)
            assert y['guided']==0 and y['full']
        rec.update(y,status='certified',route=sha(g/'route.json'),trace=dict(trace),controller_load_s=(tick-rec['start_ns'])/1e9)
        assert rec['route']==sha(f/'route.json')
    except Exception as exc:
        if 'start_ns' not in rec:
            if gate:gate.abort()
            raise
        if isinstance(exc,RuntimeError) and 'Unresolved regions' in str(exc):
            rec.update(status='open',detail=str(exc),failed_s=(time.perf_counter_ns()-rec['start_ns'])/1e9)
        else:
            save(g/'error.json',dict(rec,error=traceback.format_exc()))
            raise
    save(done,rec)
    return rec
def pin(path,obj):
    if path.exists():assert get(path)==obj,path
    else:save(path,obj)
def comp(name,groups,workers=0):
    pin(H/'races'/name/'schedule.json',groups)
    if not groups:return
    sync=workers==0
    width=workers or len(groups[0]['arms'])
    rng=random.Random(23011)
    def do(group):
        return [(name,group['key'],a) for a in group['arms']]
    def finish(batch):
        for group in batch:
            k=group['key']
            rows=[get(dest(name,k,a['id'])/'result.json') for a in group['arms']]
            assert all(r['key']==k for r in rows)
            assert len(set(a['id'] for a in rows))==len(rows)
            assert len(set(r['objective'] for r in rows if r['status']=='certified'))<=1
            pin(evidence(name,k),rows)
            print(name,k,'s',[round(r.get('proof_s',-1),3) for r in rows],'LP',[r.get('proof_lp') for r in rows],flush=True)
    with ProcessPoolExecutor(width,initializer=init23,initargs=(mp.Barrier(width) if sync else None,)) as pool:
        pending=[g for g in groups if not evidence(name,g['key']).exists()]
        block=1 if sync else 4
        for i in range(0,len(pending),block):
            wave=pending[i:i+block]
            tasks=sum(map(do,wave),[])
            rng.shuffle(tasks)
            if sync:assert len(tasks)==width
            list(pool.map(run23,tasks))
            finish(wave)
def suite(phase):
    return get(H/f'lists/{phase}.json')
if __name__=='__main__':
    comp('controls',[dict(key=k,arms=references(k)) for k in reversed(suite('public'))])
