"""Short medium-size adaptation using live integrated HiGHS and math branching.

Input and output roots are local to hem/. No official solution or test arm enters
this calibration. Fine-tuning candidates compete with the small-only actor.
"""
from pathlib import Path
import os,time,json,math,sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from train import (ROOT,SRC,HERE,lab,get,save,sha,checkpoint,step,summary,REPS,cuts20)
import lab22
from hem23 import HIGH,LOW,N,read_weights,digest,activate,DEFAULT
M=HERE/'adaptation'
BASE=HERE/'trainA'
EPOCHS=3
LR=.075
ROUNDS=25
CHILDREN=48

def board_record(k):
    folder=HERE/'corpus'/k
    meta=get(folder/'meta.json')
    assert meta['kind']!='external' and meta['external'] is None and 238000<=meta['seed']<238008
    assert meta['alias'] in ('medium_1','medium_2')
    result=get(folder/'result.json')
    row=dict(name=k,meta=sha(folder/'meta.json'),status=result['status'])
    if row['status']=='routed':
        f=folder/'inputs'/meta['alias']
        target=lab.run.certificate.upper(*get(f/'target.json')['pair'])
        regions=[i for i,r in enumerate(get(f/'partition.z')['leaves']) if r['bound'] < target]
        row.update(active=regions,partition=sha(f/'partition.z'),target=sha(f/'target.json'))
    return row

def actor_policy(epoch):
    if epoch==0:return lab.old()[0]
    a=get(SRC/'qwen'/'gen2.json')[2-epoch]
    p=lab.rule(a['id'],a['code'])
    p['policy']['limit']=[2,3,4,6,8,10][int(p['code'][7])]
    return p

def sample(args):
    k,i,e,theta,mode,reps=args
    lab22.H=HERE
    lab.configure(k)
    cuts20.HOME=HERE
    _,_,f=lab.paths(k)
    arm=actor_policy(e)
    rows=[]
    for rep in range(reps):
        seed=238000+int(k[2:])*1000000+i*1000+e*100+rep
        grad=np.zeros(N)
        kwargs=dict(gradient=grad,rng=np.random.default_rng(seed)) if reps>1 else {}
        with activate(mode,theta=theta,**kwargs) as trace:
            r=cuts20.probe(f,arm['policy'],k=i,rounds=ROUNDS,children=CHILDREN)
        assert r['guided_branches']==0
        score=math.log(r['proof_lp']+.04*r['cuts']+.2*r['children'])+3*int(not r['closed'])+r['residual']
        rows.append(dict(board=k,k=i,id=arm['id'],mode=mode,seed=seed,
                sec=r['seconds']+r['check_s'],lp=r['proof_lp'],cuts=r['cuts'],
                iters=r['root_iterations'],children=r['children'],closed=r['closed'],
                remaining=r['residual'],bound=r['bound'],threshold=r['threshold'],
                cost=score,actions=trace,**({'grad':grad.tolist()} if reps>1 else {})))
    return rows

def transition(theta,anchor,m,v,grad,t):
    g=grad-.02*(theta-anchor)
    m=.9*m+.1*g
    v=.999*v+.001*g*g
    theta=theta+LR*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
    return theta,m,v

def index(candidates):
    # Use the earlier, cheaper model on a tie. Child count is included in cost.
    return min(range(len(candidates)),key=lambda j:(-candidates[j]['closed'],candidates[j]['cost'],j))

def main():
    M.mkdir(exist_ok=False)
    begin=time.perf_counter()
    lab.run.init_worker()
    records=[board_record(p.parent.name) for p in sorted((HERE/'corpus').glob('hm*/result.json'))]
    eligible=[r for r in records if r.get('active')][:5]
    assert len(eligible)>=3
    keys=lambda r:[(r['name'],i) for i in r['active'][:5]]
    train=[p for board in eligible[:-1] for p in keys(board)]
    dev=keys(eligible[-1])
    spec=dict(start=sha(BASE/'final.json'),boards=records,train=train,dev=dev,
              proposals=[actor_policy(e) for e in range(3)],lr=LR,epochs=EPOCHS,
              children=CHILDREN,rounds=ROUNDS,reps=REPS,script=sha(Path(__file__)))
    save(M/'split.json',spec)
    print('split',train,dev,flush=True)
    base=read_weights(BASE/'final.json')
    theta=base.copy()
    weights=[base]
    m=np.zeros(N);v=np.zeros(N);t=0
    labels=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        def run(pairs,proposals,w,mode='full',reps=1):
            items=[(k,i,e,w,mode,reps) for e in proposals for k,i in pairs]
            return [z for part in pool.map(sample,items) for z in part]
        for e in range(EPOCHS):
            rs=run(train,[e],theta,reps=REPS)
            grad,q=step(rs)
            if q:
                t+=1
                theta,m,v=transition(theta,base,m,v,grad,t)
            weights.append(theta)
            metrics=summary(rs)
            labels.append(dict(metrics=metrics,useful=q))
            save(M/f'epoch{e}.json',dict(measurements=rs,grad=grad.tolist(),
                    useful=q,adam_steps=t,checkpoint=checkpoint(theta),metrics=metrics))
            print('update',e,q,t,metrics,flush=True)
        scores=[]
        for i,w in enumerate(weights):
            rows=run(dev,[0,1],w)
            scores.append(summary(rows))
            save(M/f'dev{i}.json',rows)
            print('validation',i,scores[-1],flush=True)
        selected=index(scores)
        final=weights[selected]
        modes={}
        for mode in ('pool','prior','high','low','full'):
            rows=run(dev,[0,1],final,mode)
            modes[mode]=summary(rows)
            save(M/f'heads_{mode}.json',rows)
            print('heads',mode,modes[mode],flush=True)
    assert scores[selected]['lp']==modes['full']['lp']
    rec=checkpoint(final,base=sha(BASE/'final.json'),base_epoch=get(BASE/'final.json')['epoch'],
                   split=sha(M/'split.json'),adaptation=selected,stage='small' if not selected else 'medium')
    save(M/'final.json',rec)
    save(M/'summary.json',dict(training=labels,dev=scores,chosen=selected,heads=modes,selected=rec,total_s=time.perf_counter()-begin))
    print('selected',selected,rec['sha256'],flush=True)

if __name__=='__main__':main()
