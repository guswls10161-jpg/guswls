"""Retrain HEM actors on the existing V22 training corpus only. CPU, no network."""
from __future__ import annotations
import argparse, hashlib, json, math, os, random, sys, time
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SRC=ROOT/'rdl_v22'
sys.path[:0]=[str(HERE),str(SRC)]
os.environ.update(TEMP=str(HERE),TMP=str(HERE),TMPDIR=str(HERE),
                  OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
import race22 as lab
import cuts20
import numpy as np
from hem23 import HIGH, LOW, N, SCHEMA, activate, digest
SEED=230126
REPS=4
EPOCHS=4
CHILDREN=64
ROUNDS=25
LR=.08
get=lab.get

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(p,obj):
    assert p.resolve().is_relative_to(HERE) and not p.exists()
    temp=p.with_suffix('.part')
    temp.write_text(json.dumps(obj,allow_nan=False,ensure_ascii=False,separators=(',',':')),encoding='utf8')
    temp.replace(p)

def groups():
    roots={}
    boards=[]
    for t in range(4):
        for row in get(SRC/'lists'/f'e{t}.json'):
            name=row['key']
            roots[name]=roots[row['parent']] if row['parent'] else name
            base,m,folder=lab.paths(name)
            a=base/'arena.json'
            if not a.exists():continue
            assert (folder/'target.json').exists() and get(base/'result.json')['status']=='routed'
            kept=[int(i) for i,sc in get(a)['scores'].items()
                  if max(r[0]['cut_candidates'] for r in sc.values())>=3]
            if not kept:continue
            root=roots[name]
            dev=int(hashlib.sha256(root.encode()).hexdigest(),16)%5==0
            boards.append(dict(name=name,root=root,stage=t,dev=dev,regions=kept,arena=sha(a),
                               partition=sha(folder/'partition.z'),target=sha(folder/'target.json')))
    assert not {b['root'] for b in boards if b['dev']} & {b['root'] for b in boards if not b['dev']}
    return boards

def policy(board,i,e):
    # Rotate between V21 and different Qwen-generated V22 rules. All candidates from e0..3.
    _,_,folder=lab.paths(board['name'])
    source=get(folder.parents[1]/'arena.json')['arms']
    candidates=[lab.old()[0]]+[r for r in source if r['id'].startswith('q')]
    seed=SEED+10000*int(board['name'][1:])+i
    j=0 if e%2==0 else 1+((seed+e//2)%(len(candidates)-1))
    return candidates[j]

def roll(board,folder,i,e,theta,mode,rep,train):
    arm=policy(board,i,e)
    seed=SEED+int(board['name'][1:])*10**7+i*10000+e*100+rep
    grad=np.zeros(N)
    kwargs=dict(gradient=grad,rng=np.random.default_rng(seed)) if train else {}
    with activate(mode,theta=theta,**kwargs) as trace:
        r=cuts20.probe(folder,arm['policy'],k=i,rounds=ROUNDS,children=CHILDREN)
    assert not r['guided_branches']
    cost=math.log(r['proof_lp']+.04*r['cuts']+.20*r['children'])+3*int(not r['closed'])+r['residual']
    return dict(board=board['name'],k=i,id=arm['id'],mode=mode,seed=seed,
                sec=r['seconds']+r['check_s'],lp=r['proof_lp'],cuts=r['cuts'],
                iters=r['root_iterations'],children=r['children'],closed=r['closed'],
                remaining=r['residual'],bound=r['bound'],threshold=r['threshold'],
                cost=cost,actions=trace,**({'grad':grad.tolist()} if train else {}))

def solve(arg):
    board,e,theta,train,modes=arg
    _,_,folder=lab.paths(board['name'])
    lab.configure(board['name'])
    cuts20.HOME=HERE
    records=[]
    for i in board['regions']:
        for m in modes:
            for rep in range(REPS if train else 1):
                records.append(roll(board,folder,i,e,theta,m,rep,train))
    return records

def step(records):
    # Leave-one-out baseline shared only among trajectories of the identical
    # board, integer partition and Qwen proposal. Deterministic ties stay ties.
    strata=defaultdict(list)
    for r in records:
        strata[r['board'],r['k'],r['id']].append(r)
    grads=[]
    for sc in strata.values():
        assert len(sc)==REPS
        clocks=defaultdict(list)
        for r in sc:
            key=tuple(r[k] for k in ('lp','children','cuts','iters','bound'))
            clocks[key].append(r['sec'])
        logtimes=np.log([np.median(clocks[tuple(r[k] for k in ('lp','children','cuts','iters','bound'))]) for r in sc])
        loss=np.array([r['cost'] for r in sc])+.25*np.clip(logtimes-logtimes.mean(),-1,1)
        adv=(loss.mean()-loss)*REPS/(REPS-1)
        if np.ptp(adv)<1e-10:adv.fill(0)
        adv=np.clip(adv,-1.,1.)
        if np.any(adv):
            grads.append(np.mean([np.asarray(r['grad'])*w for r,w in zip(sc,adv)],axis=0))
        for r,v in zip(sc,adv):r['advantage']=float(v)
    return np.mean(grads,axis=0) if grads else np.zeros(N),len(grads)

def summary(rs):
    counts=Counter()
    for r in rs: counts.update(r['actions'])
    return dict(rollouts=len(rs),closed=sum(r['closed'] for r in rs),
                lp=sum(r['lp'] for r in rs),children=sum(r['children'] for r in rs),
                cuts=sum(r['cuts'] for r in rs),cost=np.mean([r['cost'] for r in rs]),
                measured_s=sum(r['sec'] for r in rs),actions=counts)

def checkpoint(theta,**info):
    return dict(schema=SCHEMA,high=HIGH,low=LOW,weights=theta.tolist(),sha256=digest(theta),**info)

def main(out,workers):
    out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    data=groups()
    train=[r for r in data if not r['dev']]
    dev=[r for r in data if r['dev']]
    cut_count=lambda group:sum(len(r['regions']) for r in group)
    spec=dict(boards=data,train_boards=len(train),train_regions=cut_count(train),
              dev_boards=len(dev),dev_regions=cut_count(dev),epochs=EPOCHS,reps=REPS,lr=LR,
              seed=SEED,rounds=ROUNDS,children=CHILDREN,
              files={p.name:sha(p) for p in [HERE/'hem23.py',HERE/'train.py',
                    ROOT/'rdl_v20'/'cuts20'/'__init__.py',ROOT/'rdl_v17'/'proof15.py']})
    save(out/'split.json',spec)
    print('train',len(train),cut_count(train),'dev',len(dev),cut_count(dev),flush=True)
    m=np.zeros(N);v=m.copy();theta=m.copy();it=0
    history=[]
    rng=random.Random(SEED)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        def collect(group,e,train_mode,theta,modes=('full',)):
            return [r for batch in pool.map(solve,[(b,e,theta,train_mode,modes) for b in group]) for r in batch]
        for e in range(EPOCHS):
            rng.shuffle(train)
            batches=[]
            for j in range(0,len(train),8):
                rs=collect(train[j:j+8],e,True,theta)
                grad,strata=step(rs)
                if strata:
                    it+=1
                    reg=grad-.008*theta
                    m=.9*m+.1*reg
                    v=.999*v+.001*reg*reg
                    theta+=LR*(m/(1-.9**it))/(np.sqrt(v/(1-.999**it))+1e-8)
                batches.append(dict(strata=strata,after=theta.tolist(),grad=grad.tolist(),metrics=summary(rs)))
                save(out/f'epoch{e}_batch{j//8}.json',rs)
                print('epoch',e,'batch',j//8,'pairs',strata,'steps',it,
                      'high',round(np.linalg.norm(theta[:len(HIGH)]),3),
                      'low',round(np.linalg.norm(theta[len(HIGH):]),3),flush=True)
            # All validation candidates have exactly the same rollout caps and base policy.
            test=collect(dev,0,False,theta)
            save(out/f'dev{e}.json',test)
            result=summary(test)
            history.append(dict(epoch=e,batches=batches,adam_steps=it,dev=result,
                          model=checkpoint(theta,adam_m=m.tolist(),adam_v=v.tolist())))
            save(out/f'checkpoint{e}.json',history[-1])
            print('dev',e,result,flush=True)
        best=min(history,key=lambda x:(-x['dev']['closed'],x['dev']['cost'],x['epoch']))
        theta=np.array(best['model']['weights'])
        assert np.linalg.norm(theta[:len(HIGH)])>0 and np.linalg.norm(theta[len(HIGH):])>0
        comparisons=collect(dev,0,False,theta,('pool','prior','high','low','full'))
        save(out/'dev_modes.json',comparisons)
        stats={mode:summary([r for r in comparisons if r['mode']==mode]) for mode in
                         ('pool','prior','high','low','full')}
        assert stats['full']['lp']==best['dev']['lp'] and stats['full']['closed']==best['dev']['closed']
    totals=Counter()
    for row in history:
        for b in row['batches']:
            totals.update({k:b['metrics'][k] for k in ('rollouts','closed','lp','children','cuts','measured_s')})
            totals['informative_groups']+=b['strata']
    final=checkpoint(theta,epoch=best['epoch'],adam_steps=best['adam_steps'],
                     split=sha(out/'split.json'),epochs=EPOCHS)
    save(out/'final.json',final)
    save(out/'summary.json',dict(training=totals,dev=stats,selected=final,total_s=time.perf_counter()-start))
    print('training',totals,'best epoch',best['epoch'],'check',stats['full'],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',default='fit')
    parser.add_argument('--workers',type=int,default=4,choices=[1,2,3,4])
    args=parser.parse_args()
    if not args.out.isalnum(): raise ValueError('Output directory must be new and alphanumeric')
    main(HERE/args.out,args.workers)
