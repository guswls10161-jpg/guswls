"""Independent checkpoint replay, optional publication and full-solver smoke test."""
import argparse,sys,json,shutil
from pathlib import Path
from collections import Counter,defaultdict
from functools import lru_cache
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from train import (HERE,ROOT,SRC,SEED,REPS,LR,ROUNDS,CHILDREN,EPOCHS,get,save,sha,
                   summary,step,groups,policy,lab,cuts20)
from hem23 import HIGH,LOW,N,MODES,activate,DEFAULT,read_weights,digest,decide

def audit(base):
    spec=get(base/'split.json')
    assert spec['boards']==groups()
    assert all(spec[k]==v for k,v in dict(seed=SEED,reps=REPS,lr=LR,epochs=EPOCHS,
                                        rounds=ROUNDS,children=CHILDREN).items())
    for p in [HERE/'hem23.py',HERE/'train.py',ROOT/'rdl_v20'/'cuts20'/'__init__.py',ROOT/'rdl_v17'/'proof15.py']:
        assert spec['files'][p.name]==sha(p)
    train={b['name']:b for b in spec['boards'] if not b['dev']}
    test={b['name']:b for b in spec['boards'] if b['dev']}
    @lru_cache(maxsize=None)
    def arm_id(board,i,e):
        return policy(train[board],i,e)['id']
    combos=lambda table:{(k,i) for k,b in table.items() for i in b['regions']}
    assert not set(train)&set(test)
    adam=0; theta=np.zeros(N); m=theta.copy(); v=theta.copy()
    ck=[]; totals=Counter(); high_actions=low_actions=0
    for epoch in range(EPOCHS):
        rec=get(base/f'checkpoint{epoch}.json')
        alltrain=[]
        for j,b in enumerate(rec['batches']):
            rs=get(base/f'epoch{epoch}_batch{j}.json')
            assert summary(rs)==b['metrics']
            alltrain.extend(rs)
            for r in rs:
                assert r['closed']==(r['bound']>=r['threshold'])
                assert r['lp']>=1 and r['children']<=CHILDREN and r['children']%2==0
                assert r['actions'].get('taken',0)==r['cuts']
                assert r['mode']=='full'
                assert r['id']==arm_id(r['board'],r['k'],epoch)
                grad=np.asarray(r['grad'])
                high_actions+=int(np.linalg.norm(grad[:len(HIGH)])>0)
                low_actions+=int(np.linalg.norm(grad[len(HIGH):])>0)
                cost=np.log(r['lp']+.04*r['cuts']+.2*r['children'])+3*int(not r['closed'])+r['remaining']
                assert abs(cost-r['cost'])<1e-12
            old=[r['advantage'] for r in rs]
            grad,s=step(rs)
            assert s==b['strata']
            np.testing.assert_allclose(old,[r['advantage'] for r in rs],rtol=1e-12,atol=1e-12)
            np.testing.assert_allclose(grad,b['grad'],rtol=1e-12,atol=1e-12)
            if s:
                adam+=1
                g=grad-.008*theta
                m=.9*m+.1*g
                v=.999*v+.001*g*g
                theta+=LR*(m/(1-.9**adam))/(np.sqrt(v/(1-.999**adam))+1e-8)
            np.testing.assert_allclose(theta,b['after'],rtol=1e-12,atol=1e-12)
            totals.update({n:b['metrics'][n] for n in ('rollouts','closed','lp','children','cuts','measured_s')})
            totals['informative_groups']+=s
        assert Counter((r['board'],r['k']) for r in alltrain)=={k:REPS for k in combos(train)}
        assert len({r['seed'] for r in alltrain})==len(alltrain)
        assert adv_nonzero(alltrain)
        assert rec['model']['sha256']==digest(theta) and rec['adam_steps']==adam
        for key,value in [('weights',theta),('adam_m',m),('adam_v',v)]:
            np.testing.assert_allclose(value,rec['model'][key],rtol=1e-12,atol=1e-12)
        dv=get(base/f'dev{epoch}.json')
        assert {(r['board'],r['k']) for r in dv}==combos(test)
        assert rec['dev']==summary(dv)
        ck.append(rec)
    best=min(ck,key=lambda x:(-x['dev']['closed'],x['dev']['cost'],x['epoch']))
    final=get(base/'final.json')
    assert final['sha256']==best['model']['sha256']
    assert final['epoch']==best['epoch'] and final['split']==sha(base/'split.json')
    summary0=get(base/'summary.json')
    assert summary0['selected']==final and summary0['training']==dict(totals)
    modes=get(base/'dev_modes.json')
    for md in MODES[1:]:
        rs=[r for r in modes if r['mode']==md]
        assert len(rs)==len(combos(test)) and {(r['board'],r['k']) for r in rs}==combos(test)
        assert summary0['dev'][md]==summary(rs)
    assert high_actions>0 and low_actions>0
    return dict(status='PASS',sha256=final['sha256'],selected=final['epoch'],adam_steps=adam,
                rollouts_with_high_gradient=high_actions,rollouts_with_low_gradient=low_actions,**totals)

def adv_nonzero(rs):
    return any(abs(r['advantage'])>1e-10 for r in rs)

def audit_medium():
    import adapt as a
    lab.run.init_worker()
    spec=get(a.M/'split.json')
    assert spec['start']==sha(a.BASE/'final.json') and spec['script']==sha(a.HERE/'adapt.py')
    assert spec['proposals']==[a.actor_policy(i) for i in range(3)]
    assert (spec['children'],spec['rounds'],spec['lr'])==(a.CHILDREN,a.ROUNDS,a.LR)
    assert spec['boards']==[a.board_record(b['name']) for b in spec['boards']]
    train={tuple(p) for p in spec['train']}
    test={tuple(p) for p in spec['dev']}
    assert not {b for b,k in train}&{b for b,k in test}
    assert len({b for b,k in train})>=2
    base=read_weights(a.BASE/'final.json')
    w=base.copy();m=w*0;v=w*0;t=0
    weights=[base]
    stats=get(a.M/'summary.json')
    train_totals=Counter()
    for e in range(a.EPOCHS):
        rec=get(a.M/f'epoch{e}.json')
        rs=rec['measurements']
        assert Counter((r['board'],r['k']) for r in rs)=={k:REPS for k in train}
        assert rec['metrics']==summary(rs) and stats['training'][e]['metrics']==summary(rs)
        for r in rs:
            assert r['id']==a.actor_policy(e)['id']
            assert r['closed']==(r['bound']>=r['threshold'])
            assert r['actions'].get('taken',0)==r['cuts']
            assert abs(r['cost']-(np.log(r['lp']+.04*r['cuts']+.2*r['children'])+
                                  3*int(not r['closed'])+r['remaining']))<1e-12
            assert r['children']<=a.CHILDREN
        old=[r['advantage'] for r in rs]
        grad,q=step(rs)
        assert q==rec['useful'] and stats['training'][e]['useful']==q
        np.testing.assert_allclose(old,[r['advantage'] for r in rs])
        np.testing.assert_allclose(rec['grad'],grad)
        if q:
            t+=1
            w,m,v=a.transition(w,base,m,v,grad,t)
        weights.append(w)
        assert rec['checkpoint']['sha256']==digest(w)
        train_totals.update({name:rec['metrics'][name] for name in
                             ['rollouts','closed','lp','children','cuts','measured_s']})
        train_totals['informative_groups']+=q
    scores=[]
    def devcheck(rs):
        assert Counter((r['board'],r['k']) for r in rs)=={k:2 for k in test}
        assert all(r['closed']==(r['bound']>=r['threshold']) for r in rs)
        return summary(rs)
    for i in range(len(weights)):
        scores.append(devcheck(get(a.M/f'dev{i}.json')))
    assert stats['dev']==scores
    best=a.index(scores)
    assert stats['chosen']==best
    for md in MODES[1:]:
        assert stats['heads'][md]==devcheck(get(a.M/f'heads_{md}.json'))
    final=get(a.M/'final.json')
    assert final==stats['selected'] and final['adaptation']==best
    assert final['sha256']==digest(weights[best]) and final['split']==sha(a.M/'split.json')
    return dict(status='PASS',sha256=final['sha256'],selected=best,adam_steps=t,**train_totals)

def test_full(base):
    board='e1042'
    root,m,f=lab.paths(board)
    lab.configure(board)
    lab.run.HOME=HERE
    out={}
    for md in MODES:
        g=base/md/f.name
        g.mkdir(parents=True,exist_ok=False)
        for name in ('partition.z','plan_0.json','guide.json','details.json','route.json','prefix.json'):
            shutil.copyfile(f/name,g/name)
        save(g/'physical.json',dict(get(f/'physical.json'),arm=md,main=False))
        rule=policy(dict(name=board),0,1)
        save(g/'policy.json',rule['policy'])
        original=cuts20.Session,cuts20.replay
        with activate(md) as trace:
            entry=lab.run.train_one(g)
            assert entry['full'] and not entry['guided']
            record=lab.run.certificate.audit_cert(g,write=False)
            assert record['full'] and record['witness']==get(g/'physical.json')['witness']
            assert entry['objective']==record['witness']['objective']
            assert not record['unresolved'] and record['raw_lb']>=record['threshold']
        assert (cuts20.Session,cuts20.replay)==original
        out[md]=dict(entry,hem=trace)
    assert len({str(r['objective']) for r in out.values()})==1
    assert out['full']['hem']['taken']==out['full']['proof_cuts']
    save(base/'results.json',dict(training_board=board,outputs=out))
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',default='trainA')
    ap.add_argument('--publish',action='store_true')
    ap.add_argument('--small-only',action='store_true')
    ap.add_argument('--smoke')
    args=ap.parse_args()
    assert args.out.isalnum()
    base=HERE/args.out
    result=audit(base)
    print('checkpoint',result)
    if args.small_only:
        assert not args.publish and not args.smoke
        sys.exit(0)
    medium=audit_medium()
    print('medium adaptation',medium)
    if args.publish:
        save(base/'verified.json',result)
        save(HERE/'adaptation'/'verified.json',medium)
        save(DEFAULT,get(HERE/'adaptation'/'final.json'))
    assert medium['sha256']==digest(read_weights(DEFAULT))
    if args.smoke:
        assert args.smoke.isalnum()
        for k,r in test_full(HERE/args.smoke).items():
            print(k,r['objective'],r['proof_lp'],r['children'],r['hem'])
