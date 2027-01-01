"""V17 two-stage physical feedback. No incumbent, route archive or labels as inputs."""
import atexit, hashlib, json, os, subprocess, sys, threading, time, traceback
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=Path.cwd().resolve()
CPU=Path(sys.executable)
BOARDS=tuple(f'{size}_{i}' for size in ('small','medium','large') for i in (1,2,3))
ACTIONS=('Conservative GNN, prioritize failures','High GNN weight, prioritize failures',
         'GNN plus local congestion, recover clusters','GNN plus long spans, diversify retry')
MAX_ATTEMPTS=1500
DIRECT=Path(sys.executable).resolve()==CPU.resolve() or (__name__=='__main__' and '--worker' in sys.argv)
_lock=threading.RLock()
_child=None
if DIRECT:
    sys.path.insert(0,str(HERE))
    from routing.lift import lift,board,native,unpack_jobs
    from arcs.strict15 import audit
    from scipy.spatial import cKDTree


def close():
    global _child
    with _lock:
        proc,_child=_child,None
        if proc is not None:
            try:proc.stdin.close()
            except BrokenPipeError:pass
            proc.wait(timeout=30)
            proc.stdout.close()
atexit.register(close)


def warmup():
    """Load the native library, without touching any board, assignment or model."""
    global _child
    with _lock:
        if DIRECT:
            native()
            return
        if _child is None:
            env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',
                     MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
            env.pop('PYTHONPATH',None)
            _child=subprocess.Popen([str(CPU),'-B','-X','utf8','-u',str(HERE/'route17.py'),'--worker'],
                   stdin=subprocess.PIPE,stdout=subprocess.PIPE,encoding='utf8',cwd=str(ROOT),env=env,
                   creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            if _child.stdout.readline().strip()!='ready':
                close()
                raise RuntimeError('RDL geometry worker failed to start')


class _Buffer:
    def __init__(self,b):self.b=b
    def read_bytes(self):return self.b


def _policy(q,risk,mode):
    m=np.asarray(q['micro']);s=np.asarray(q['site'])
    c=np.asarray(q['cost'],float)
    risk=np.asarray(risk,float)
    if not(risk.shape==c.shape and np.isfinite(risk).all() and risk.min()>=0 and risk.max()<=1):
        raise ValueError('Expected one finite risk probability per wire')
    # The local pressure of a midpoint counts nearby failures, not their board IDs.
    mid=cKDTree((m+s)/2)
    near=mid.query_ball_tree(mid,152.)
    density=np.asarray([len(v)-1 for v in near],float)
    density/=max(1.,density.max())
    span=c/max(1.,c.max())
    def choose(action,failed):
        ids=np.asarray(failed,dtype=int)
        bonus=np.zeros(len(m));bonus[ids]=1.
        hot=np.zeros(len(m))
        for i in ids:hot[near[i]]+=1
        hot/=max(1.,hot.max())
        if mode==0:rank=.18*risk+1.1*bonus
        elif mode==1:rank=1.35*risk+.9*bonus
        elif mode==2:rank=.55*risk+.35*density+.30*bonus+.8*hot
        elif mode==3:rank=.42*risk+.40*span+.45*bonus-.25*hot
        else:raise ValueError('Qwen action')
        # PPO controls the local ordering. Shuffle uses a seed-tied noisy rank
        # while retaining global Qwen and GNN influence.
        if action==1:rank*=.12
        if action==3:rank+=.50*density+.90*hot
        return (2,0,1,2)[action],rank
    return choose


def _play(q,seed,global_action,risk,decide,verify,blocked=None):
    tic=time.perf_counter()
    b=q['board']
    if b not in BOARDS:raise ValueError('Board')
    if verify:board.cache_clear()
    case=board(b)[0]
    if not np.array_equal(q['micro'],list(case.term.values())):raise ValueError('Wrong net order')
    ai=global_action is not None
    choose=_policy(q,risk,global_action) if ai else None
    actions=[]
    def policy(step,ids):
        a=int(decide(step,ids))
        if a not in range(4):raise ValueError('PPO action')
        actions.append(a)
        return choose(a,ids)
    def numerical(ids,*_):
        bonus=np.zeros(len(q['cost']));bonus[ids]=1.
        return 2,bonus
    strategy,rank=policy(0,[]) if ai else (2,None)
    def retry(ids,*_):
        return policy(1,ids)
    routes,j=lift(b,q['site'],q['cost'],strategy=strategy,rank=rank,seed=seed,
        max_attempts=MAX_ATTEMPTS,replan=retry if ai else numerical,blocked=blocked)
    logs=[j]
    if not routes and j['status']!='fixed_triplet':
        routes,k=lift(b,q['site'],q['cost'],strategy=2,seed=9151,
                      max_attempts=MAX_ATTEMPTS,replan=numerical,blocked=blocked)
        logs.append(k)
    hist=[]
    for idx,run in enumerate(logs):
        for item in run['history']:
            rec=dict(run=idx,attempt=item['attempt'],mode=item['mode'],calls=item['calls'],
                     failed=item['failed'],strategy=item['strategy'])
            if item['attempt']<=2:
                rec['order_sha']=hashlib.sha256(np.asarray(item['order'],dtype='<i4').tobytes()).hexdigest()
            hist.append(rec)
    assert sum(x['calls'] for x in hist)==sum(x['wire_calls'] for x in logs)
    assert len(hist)==sum(x['attempts'] for x in logs)
    early=j['history']+[dict(calls=0,failed=[])]*2
    full=sum(x['mode']=='full' for x in hist)
    valid=bool(routes)
    last=logs[-1]
    objective=float(last['metrics']['objective']) if valid else None
    witness=None;sha=None
    if valid and verify:
        path=ROOT/'data/ASK_competition'/b.split('_')[0]/('instance_'+b)
        content=json.dumps(routes,allow_nan=False,separators=(',',':')).encode()
        sha=hashlib.sha256(content).hexdigest()
        witness=audit(path,_Buffer(content))
        jobs,_=unpack_jobs(np.asarray(q['site']),np.asarray(q['micro']),np.asarray(q['cost']))
        axis=4*jobs[:,4].astype(np.int64)+25*jobs[:,6]
        diag=jobs[:,5]
        if (not np.allclose(axis+np.sqrt(32)*diag,q['cost'],rtol=0,atol=1e-6)
            or (int(axis.sum()),int(diag.sum()))!=(witness['objective_n'],witness['objective_q'])):
            raise RuntimeError('Exact objective changed during physical routing')
        objective=float(witness['objective'])
    stats=dict(valid=valid,objective=objective,attempts=len(hist),status=last['status'],
        wire_calls=sum(x['calls'] for x in hist),first_calls=early[0]['calls'],second_calls=early[1]['calls'],
        first_failed=early[0]['failed'],second_failed=early[1]['failed'],full_passes=full,
        local_passes=len(hist)-full,history=hist,fallback=len(logs)-1,primary_status=j['status'],
        global_action=global_action,ppo_actions=actions,seed=seed,strict=bool(witness),witness=witness,
        route_sha=sha,worker_s=time.perf_counter()-tic)
    if 'fixed_triplet' in last:
        stats['fixed_triplet']=last['fixed_triplet']
    return routes or [],stats


def play(q,seed,global_action=None,risk=None,decide=None,verify=True,blocked=None):
    """decide(step, previous_failures) runs in the caller, including across IPC."""
    if blocked is not None and not DIRECT:
        raise ValueError('The live-job guard requires the local routing worker')
    if global_action is None:
        if risk is not None or decide is not None:raise ValueError('Pure numerical mode takes no model inputs')
    elif global_action not in range(4) or risk is None or not callable(decide):
        raise ValueError('Need Qwen action, risk and PPO callback together')
    else:global_action=int(global_action)
    with _lock:
        tic=time.perf_counter()
        warmup()
        if DIRECT:
            routes,stats=_play(q,int(seed),global_action,risk,decide,verify,blocked=blocked)
        else:
            request=dict(q={k:q[k] for k in ('board','micro','site','cost')},
                seed=int(seed),global_action=global_action,risk=risk,verify=verify)
            line=json.dumps(request,allow_nan=False,separators=(',',':'),default=lambda v:v.tolist())
            _child.stdin.write(line+'\n');_child.stdin.flush()
            while True:
                line=_child.stdout.readline()
                if not line:
                    close();raise RuntimeError('RDL geometry worker terminated')
                msg=json.loads(line)
                if 'error' in msg:raise RuntimeError(msg['error'])
                if 'step' not in msg:
                    routes,stats=msg['routes'],msg['stats'];break
                try:answer=int(decide(msg['step'],msg['failed']))
                except BaseException:
                    _child.stdin.write('null\n');_child.stdin.flush()
                    _child.stdout.readline()
                    raise
                _child.stdin.write(str(answer)+'\n');_child.stdin.flush()
        stats['elapsed_s']=time.perf_counter()-tic
        return routes,stats


def _remote(step,failed):
    print(json.dumps(dict(step=step,failed=failed)),flush=True)
    answer=json.loads(sys.stdin.readline())
    if answer is None:raise ValueError('PPO callback aborted')
    return answer

if __name__=='__main__' and '--worker' in sys.argv:
    warmup()
    print('ready',flush=True)
    for line in sys.stdin:
        try:
            routes,stats=_play(**json.loads(line),decide=_remote)
            output=json.dumps(dict(routes=routes,stats=stats),allow_nan=False,separators=(',',':'))
        except Exception:
            output=json.dumps(dict(error=traceback.format_exc()))
        print(output,flush=True)
