"""V17 continual learning: on-policy PPO, supervised graph risk and Qwen preference updates.
One model per held-out suffix. Neither selection scores nor memory see that suffix.
"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import json,time,math,random,hashlib,os,contextlib,argparse
import numpy as np
import route17
from feedback17 import proof_bonus
from policy import Policy,CONFIG
from brain import Brain
BOARDS=[f'{size}_{i}' for size in ('small','medium','large') for i in (1,2,3)]
FOLDS=[1,2,3]
SETTINGS=dict(rounds=24,eval_every=4,gate_seeds=[171491,171709],final_seed=151,storage=128,replay=6)
def read(file):return json.loads(file.read_bytes())
def write(file,obj):
    file.parent.mkdir(exist_ok=True,parents=True)
    tmp=file.with_suffix('.part')
    tmp.write_text(json.dumps(obj,allow_nan=False,ensure_ascii=False,default=lambda x:x.tolist(),separators=(',',':')),encoding='utf8')
    tmp.replace(file)
def sha(file):return hashlib.sha256(file.read_bytes()).hexdigest()
def key(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,default=lambda x:x.tolist()).encode()).hexdigest()
def train_boards(fold):return [b for b in BOARDS if int(b[-1])!=fold]
def read_plan(file):
    q=read(file)
    assert q['board']==file.parent.name and q['status']=='Optimal'
    assert abs(sum(q['cost'])-q['candidate'])<1e-4
    return {k:q[k] for k in ['board','micro','site','cost','arcs','binary']}
def summary(q,risk):
    x=np.asarray(q['micro']);y=np.asarray(q['site']);c=np.asarray(q['cost'])
    d=np.abs(y-x)
    return dict(nets=len(c),mean=round(float(c.mean())),p90=round(float(np.percentile(c,90))),
        maximum=round(float(c.max())),narrow=round(float(100*(d.min(axis=1)<24).mean()),1),
        arcs_per_net=round(q['arcs']/len(c),2),gnn_mean=round(100*float(np.mean(risk)),1),
        gnn_p90=round(100*float(np.percentile(risk,90)),1))
def prompt(q,risk,mem,fold):
    st=summary(q,risk)
    scale=dict(nets=500,mean=120,p90=200,maximum=250,narrow=25,arcs_per_net=12,gnn_mean=20,gnn_p90=20)
    def dist(r):
        y=r['input']['state']
        return sum(((v-y[k])/scale[k])**2 for k,v in st.items())
    hints=[];seen={q['board']}
    for r in sorted(reversed(mem),key=dist):
        assert int(r['b'][-1])!=fold
        if r['b'] in seen:continue
        seen.add(r['b'])
        y=r['input']['state']
        hints.append(dict(nets=y['nets'],narrow_pct=y['narrow'],best='ABCD'[r['win']],avoid='ABCD'[r['lose']]))
        if len(hints)==2:break
    return dict(state=st,hints=hints)
def reward(s,n):
    # Strong penalties for a failed run or a full baseline rescue.
    return -math.log1p(s['wire_calls']/n)-.25*math.log1p(s['attempts'])-2*s['fallback']-10*int(not s['valid'])
def rollout(brain,q,risk,a,seed,sample,verify=False,dec_seed=None):
    recs=[]
    if sample:brain.seed_actions(dec_seed)
    def act(step,failed):
        assert step==len(recs)
        move,record=brain.act(q,risk,list(failed),int(a),step,sample)
        recs.append(record)
        return int(move)
    routes,s=route17.play(q,seed,int(a),risk,act,verify)
    n=len(risk)
    s['reward']=reward(s,n)
    assert len(recs)==len(s['ppo_actions']) in (1,2)
    steps=[]
    for j,record in enumerate(recs):
        ids=s['second_failed' if j else 'first_failed']
        r=s['reward'] if j==len(recs)-1 else -10.*len(ids)/n
        steps.append(dict(record=record,reward=r,failed=list(ids)))
    return routes,s,dict(plan=q,steps=steps)
def short(s):
    return {k:s[k] for k in ('valid','objective','attempts','wire_calls','first_failed','second_failed',
        'fallback','global_action','ppo_actions','seed','reward','status','elapsed_s')}
def compare(results):
    if not any(s['valid'] for s in results):return None
    idx=sorted(range(4),key=lambda i:results[i]['reward'],reverse=True)
    if results[idx[0]]['reward']-results[idx[-1]]['reward']<1e-6:return None
    return idx[0],idx[-1]
def train_batch(p,brain,plans,fold,cycle,mem):
    exp=[];events=[];trajectories=[]
    for q in plans:
        b=q['board']
        assert int(b[-1])!=fold
        seed=180000+cycle*193+BOARDS.index(b)*7+fold
        risk=brain.rank(q)
        inp=prompt(q,risk,mem+exp,fold)
        proposal=p.act(inp);a=int(proposal['action'])
        order=[a]+[k for k in range(4) if k!=a]
        returns=[None]*4
        # Balanced exploration of four global contexts. Every PPO trajectory is
        # freshly sampled from the current conditional policy before an update.
        for action in order:
            _,s,episode=rollout(brain,q,risk,action,seed,True,dec_seed=seed*7)
            bonus,calibration_sha=proof_bonus(fold,b,action,s['ppo_actions'][-1],cycle)
            if calibration_sha:
                s['reward']+=bonus
                episode['steps'][-1]['reward']=s['reward']
            returns[action]=dict(**short(s),proof_bonus=bonus,calibration_sha=calibration_sha)
            trajectories.append(episode)
        pair=compare(returns)
        evt=dict(b=b,seed=seed,input=inp,qwen=proposal,order=order,results=returns,risk_hash=key(risk))
        if pair:
            ex=dict(b=b,seed=seed,input=inp,win=pair[0],lose=pair[1],cycle=cycle)
            evt.update(win=pair[0],lose=pair[1])
            exp.append(ex)
        events.append(evt)
    return exp,events,trajectories
def evaluate(p,brain,plans,fold,memory):
    rows=[]
    for q in plans:
        assert int(q['board'][-1])!=fold
        risk=brain.rank(q)
        inp=prompt(q,risk,memory,fold)
        a=p.act(inp)
        for seed in SETTINGS['gate_seeds']:
            _,s,_=rollout(brain,q,risk,a['action'],seed,False,verify=True)
            rows.append(dict(b=q['board'],**short(s),route_sha=s['route_sha']))
    metrics=dict(invalid=sum(not r['valid'] for r in rows),rescues=sum(r['fallback'] for r in rows),
        calls=sum(r['wire_calls'] for r in rows),tail=max(r['wire_calls'] for r in rows),
        attempts=sum(r['attempts'] for r in rows))
    return metrics,rows
def selection(m):
    return (m['invalid'],m['rescues'],m['calls']+.25*m['tail'],m['attempts'])
def stamp(folder):
    return {str(f.relative_to(folder)):sha(f) for f in sorted(folder.rglob('*')) if f.is_file() and f.name not in ('stamp.json','progress.json')}
def snapshot(dest,p,brain,memory):
    dest.mkdir(parents=True,exist_ok=True)
    digest=p.snapshot(dest/'qwen')
    brain.save(dest/'brain')
    write(dest/'memory.json',memory)
    return digest
def restore(dest,p):
    assert read(dest/'stamp.json')==stamp(dest),str(dest)
    digest=p.restore(dest/'qwen')
    brain=Brain.load(dest/'brain')
    return digest,brain,read(dest/'memory.json')
def fit(p,home,fold,count):
    base=home/f'fold{fold}'
    plans=[read_plan(ROOT/'training'/b/'plan_0.json') for b in train_boards(fold)]
    path=base/'progress.json'
    if path.exists():
        cur=read(path);last=cur['last']
        digest,brain,mem=restore(base/f'r{last:03}',p)
        assert cur['sha']==digest and cur['boards']==train_boards(fold) and cur['protocol']==key(SETTINGS)
        print('resumed',fold,last,digest[:12],flush=True)
    else:
        digest=p.restore(home/'initial')
        brain=Brain(17000+fold)
        mem=[];last=0
        cur=dict(last=0,fold=fold,sha=digest,selected=None,protocol=key(SETTINGS),boards=train_boards(fold),
            excluded=[b for b in BOARDS if b not in train_boards(fold)],metrics=None,seconds=0.)
    for cycle in range(last+1,count+1):
        t=time.perf_counter()
        dest=base/f'r{cycle:03}'
        fresh,events,trajectories=train_batch(p,brain,plans,fold,cycle,mem)
        write(dest/'events.json',events)
        replay=random.Random(9100*fold+cycle).sample(mem,min(len(mem),len(fresh),SETTINGS['replay']))
        write(dest/'preferences.json',fresh+replay)
        metrics=brain.update(trajectories)
        q_update=p.update(fresh+replay,cycle) if fresh else None
        mem=(mem+fresh)[-SETTINGS['storage']:]
        new=snapshot(dest,p,brain,mem)
        if q_update:assert new!=cur['sha']
        evaluation=None
        if cycle%SETTINGS['eval_every']==0 or cycle==count:
            evaluation,samples=evaluate(p,brain,plans,fold,mem)
            write(dest/'selection.json',samples)
            if cur['metrics'] is None or selection(evaluation)<selection(cur['metrics']):
                cur.update(metrics=evaluation,selected=cycle)
        seconds=time.perf_counter()-t
        log=dict(cycle=cycle,fold=fold,parent=cur['sha'],sha=new,brain=metrics,qwen=q_update,new=len(fresh),
          replay=len(replay),selection=evaluation,selected=cur['selected'],rollouts=len(trajectories),
          decisions=sum(len(ep['steps']) for ep in trajectories),seconds=seconds)
        write(dest/'log.json',log)
        write(dest/'stamp.json',stamp(dest))
        cur.update(sha=new,last=cycle,seconds=cur['seconds']+seconds)
        write(path,cur)
        print('fold',fold,'cycle',cycle,'seconds',round(seconds,2),'DPO',len(fresh),'+',len(replay),
          'PPO',log['decisions'],'selected',cur['selected'],'gate',evaluation,flush=True)
    return cur
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--home',default='train')
    parser.add_argument('--cycles',type=int,default=SETTINGS['rounds'])
    parser.add_argument('--folds',nargs='+',type=int,default=FOLDS)
    args=parser.parse_args()
    assert args.home.replace('_','').isalnum() and set(args.folds)<=set(FOLDS)
    home=ROOT/args.home
    home.mkdir(exist_ok=True)
    # Single writer. Windows releases this lock if the training process is interrupted.
    with (home/'lock').open('a+b') as lock:
        if not lock.tell():lock.write(b'1');lock.flush()
        if os.name=='nt':
            import msvcrt
            lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        p=Policy()
        print('model',p.info,flush=True)
        if not (home/'init.json').exists():
            sha0=p.snapshot(home/'initial')
            write(home/'init.json',dict(sha=sha0,settings=SETTINGS,model=p.info))
        assert p.restore(home/'initial')==read(home/'init.json')['sha']
        route17.warmup()
        try:
            for f in args.folds:fit(p,home,f,args.cycles)
        finally:route17.close()
        print('completed',args.folds,args.cycles,flush=True)
if __name__=='__main__':main()
