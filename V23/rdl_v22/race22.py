"""Paired competitions. No timing from one policy is reused as another run."""
from pathlib import Path
import sys
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
from lab22 import *
import multiprocessing as mp
from collections import Counter
sys.path.insert(0,str(H.parent/'rdl_v21/qwen'))
from grammar21 import compile_policy,encode_original
V=H.parent/'rdl_v21'
def rule(id,code):
    return dict(id=id,code=code,policy={k:v for k,v in compile_policy(code).items() if k not in ['branch','cap']})
def old(f=1):
    out=[]
    for name,p in zip(('fixed','founder','dpo'),get(V/'locked.json')['models'][str(f)]['policies']):
        code=encode_original(p) if len(p['code'])!=12 else p['code']
        r=rule(name,code)
        assert r['policy']==p['policy']
        out.append(r)
    return out
MATH={'id':'math','code':'','policy':None}
def init(bar):
    global barrier
    barrier=bar
    run.init_worker()
    import cuts20
    cuts20.HOME=H
    from reach import table
    for flag in (True,False):
        for interior in (True,False):table(flag,interior)
def evaluate(args):
    phase,k,r=args
    root,m,f=paths(k)
    arm=r['id']
    g=root/phase/arm/f.name
    rec=dict(key=k,id=arm,code=r['code'],status='error')
    try:
        assert re.fullmatch('[A-Za-z0-9_]+',arm)
        configure(k)
        g.mkdir(parents=True,exist_ok=False)
        for name in ('partition.z','plan_0.json','guide.json','details.json','route.json','prefix.json'):
            shutil.copyfile(f/name,g/name)
        save(g/'physical.json',dict(get(f/'physical.json'),arm=arm,main=False))
        if r['policy'] is not None:
            expected=rule(arm,r['code'])['policy']
            if r.get('v22'):
                expected['limit']=[1,2,3,4,6,10][int(r['code'][7])]
            assert expected==r['policy']
            save(g/'policy.json',r['policy'])
        barrier.wait(timeout=300)
        rec['start_ns']=time.perf_counter_ns()
        y=run.train_one(g)
        assert y['guided']==0
        rec.update(y,status='certified',route=sha(g/'route.json'))
    except BaseException:
        rec.update(error=traceback.format_exc())
        if 'start_ns' in rec:
            rec['failed_s']=(time.perf_counter_ns()-rec['start_ns'])*1e-9
        if 'start_ns' not in rec:barrier.abort()
    save(g/'result.json',rec)
    return rec
def race(name,groups,batch=1):
    # Each wave starts all policies simultaneously, with shuffled board and worker order.
    rng=random.Random(2266)
    out=H/f'races/{name}'
    out.mkdir(parents=True,exist_ok=True)
    dst=out/'schedule.json'
    if dst.exists():assert get(dst)==groups
    else:save(dst,groups)
    n=len(groups[0]['arms'])
    assert all(len(a['arms'])==n for a in groups)
    pool=None
    width=None
    try:
        for offset in range(0,len(groups),batch):
            wave=groups[offset:offset+batch]
            todo=[]
            for d in wave:
                if not (out/(d['key']+'.json')).exists():
                    todo.extend((name,d['key'],a) for a in d['arms'])
            if not todo:continue
            if len(todo)!=width:
                if pool:pool.shutdown()
                width=len(todo)
                pool=ProcessPoolExecutor(width,initializer=init,initargs=(mp.Barrier(width),))
            rng.shuffle(todo)
            results=list(pool.map(evaluate,todo))
            for d in wave:
                rows=[r for r in results if r['key']==d['key']]
                if not rows:continue
                assert len(rows)==n
                save(out/(d['key']+'.json'),rows)
                print(name,d['key'],len(rows),sum(r['status']=='certified' for r in rows),
                    'LP',[r.get('proof_lp') for r in rows],'seconds',[round(r.get('proof_s',0),2) for r in rows],flush=True)
                for r in rows:
                    if 'error' in r:print(r['error'][-360:],flush=True)
    finally:
        if pool:pool.shutdown()
def read_race(name):
    out=H/f'races/{name}'
    return {a['key']:get(out/(a['key']+'.json')) for a in get(out/'schedule.json')}
def complete(rows):
    return all(r['status']=='certified' for r in rows)
def circuit(phase,ks,pol,batch=1):
    race(phase,[dict(key=k,arms=pol) for k in ks],batch)
if __name__=='__main__':
    circuit('trial',['p05','p10','e0058','e0015','e0023','e0021','e0001','e0047' ][:6],[MATH,*old(),*get(H/'qwen/gen0.json')[:2]],2)
