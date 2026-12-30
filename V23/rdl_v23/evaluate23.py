"""Freeze the deployment rule BEFORE evaluating. No ranking by public or held-out proof measurements."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from contest23 import *
Q=H/'qwen'
C=Q/'nogemma'
ROOT=H/'models'
def options():
    codes=sorted({r['code'] for p in (Q,C) for n in (0,1,2) for r in get(p/f'gen{n}.json')})
    pin(Q/'options.json',codes)
    print('union',len(codes),flush=True)

def frozen():
    records={}
    src=[H/'study.json',H/'amendment.json',H/'ablation.json',H/'hem/model.json',H/'hem/hem23.py',H/'external/decision.json',
        H/'atplace/index.json',H/'lists/test.json',H/'lists/public.json',H/'contest23.py',H/'evaluate23.py',
        H.parent/'rdl_v22/models/lock.json',H.parent/'rdl_v21/locked.json']
    src+=[H/x for x in ['engine/run.py','features22.py','routers23.py','inputs23.py','lab22.py','boards22.py',
        'race22.py','study23.py','enrich23.py','source23.py','cohort23.py','metrics23.py','verify23.py',
        'qwen/run23.py','qwen/protocol23.py','qwen/extend23.py','qwen/audit23.py','qwen/holdout_protocol.json','qwen/options.json',
        'transfer23.py','scale23.py','lists/transfer_sources.json','lists/transfer.json','lists/scale.json','external/followup/profiles.json']]
    for k in [*suite('public'),*suite('test')]:
        r,m,f=paths(k)
        src.append(r/'meta.json')
        assert all(sha(source(r,m['alias'])/fn)==digest for fn,digest in m['raw'].items())
    for lineage,p in [('retrieval',Q),('blind',C)]:
        for stage in (1,2):
            adapter=p/f'adapters/stage{stage}'
            for fn in ['adapter_model.safetensors','adam.pt','fit.json']:
                src.append(adapter/fn)
        src+=[p/'rank.json',p/'protocol.json',p/'feedback1.json',p/'feedback2.json']
        rank=get(p/'rank.json')
        for n in [0,1,2]:
            f=p/f'gen{n}.json'
            src+=[f,p/f'audit{n}.json']
            candidates=get(f)
            own={c['code'] for c in candidates}
            assert len(own)==8
            evaluated=[r for r in rank['gen'+str(n)] if r['code'] in own]
            assert len(evaluated)==8
            best=evaluated[0]
            assert best['policy']==program(best['code'])
            records[lineage+str(n)]=dict(selected=best,order=evaluated)
    def dia(p):
        r=get(p/'rank.json')
        first=[a['code'] for a in get(p/'gen0.json')]
        return dict(initial=first,top_from_initial={key:next(x['code'] for x in rows if x['code'] in first) for key,rows in r.items()},
          l1=sum(abs(x['logp']-y['logp']) for x,y in zip(*[sorted(r[mode],key=lambda x:x['code']) for mode in ['gen0','gen2']]))/len(r['gen0']))
    data=dict(stages=records,contrast=dict(retrieval=dia(Q),blind=dia(C)),sha256={
        f.relative_to(H.parent).as_posix():sha(f) for f in src})
    pin(ROOT/'locked23.json',data)
    print({k:r['selected']['code'] for k,r in records.items()},flush=True)
    return data
def choices(k,lock):
    fixed=references(k)[1]
    def use(id,rank='retrieval2',mode='full'):
        return candidate(id,lock['stages'][rank]['selected']['code'],mode)
    arms=[*references(k)[:3],use('full'),use('noGemma','blind2'),use('frozen','retrieval0'),
        use('noHEM',mode='off'),use('prior',mode='prior'),use('high',mode='high'),
        dict(fixed,id='noQwen',mode='full')]
    assert [a['id'] for a in arms][1:]==get(H/'study.json')['arms']
    arms.extend([use('low',mode='low'),use('pool',mode='pool')])
    # Neutralize the raw Qwen score without disabling the rest of the hierarchy.
    # Zero raw contributes no tanh term. The base efficacy and learned terms remain.
    cfg=get(H/'ablation.json')
    for name,base in [('neutral',arms[3]['policy']),('hand',cfg['controls'])]:
        arms.append(dict(id=name,code='',mode='full',policy=dict(base,cut='(e-e)')))
    return arms
def plan(name,keys,lock):
    groups=[]
    for k in keys:
        if good(k):groups.append(dict(key=k,arms=choices(k,lock)))
    comp(name,groups)
def panel(which):
    lock=frozen()
    if which=='official':
        ks=suite('public')
        # Make the fixed-selection and math rows concurrent with every treatment.
        plan('official',sorted(ks,key=lambda k:(0 if k in ('pmedium_1','plarge_3','plarge_1') else 1,k)),lock)
    elif which=='test':
        ks=suite('test')
        for j in ['a','b','c']:
            plan('fresh'+j,[k for k in ks if j=='a' or paths(k)[1]['alias'].startswith('small')],lock)
    else:raise ValueError(which)
if __name__=='__main__':
    if sys.argv[1]=='options':options()
    elif sys.argv[1]=='freeze':frozen()
    else:panel(sys.argv[1])
