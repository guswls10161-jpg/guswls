"""Replay V23 full-arm choices, comparing each head on the exact same states.

An action disagreement is not a change in whole-proof cost. Only the paired
reruns in the parent racing harness estimate cost. Unsupported arms are listed,
not decoded as if they were deployed hierarchical policies.
"""
from __future__ import annotations
from collections import Counter
import argparse,hashlib,json,os,sys,re
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
V=HERE.parent
sys.path[:0]=[str(HERE),str(V.parent/'rdl_v20/cuts20')]
from hem23 import read_weights,digest,decide,N
from rules import Policy

FIELDS=('rounds','eligible','eligible8','taken8','candidates','taken',
        'count_vs_prior','count_vs_qwen','rank_changed','subset_changed',
        'decision_changed','learned_change','count_over_prior','count_under_prior',
        'order_only','prior_vs_qwen','parity','pool')
def load(p):
    return json.loads(p.read_bytes())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def fields():
    return Counter(dict.fromkeys(FIELDS,0))

def check_policy(policy):
    if not isinstance(policy,dict) or not set(policy)<={
            'limit','scan','rounds','patience','switch','cut','legacy_branch'}:
        return False
    try:
        r=Policy.from_json(policy)
    except (ValueError,TypeError):
        return False
    return r.cut is not None and r.branch is None

def replay(folder,theta):
    path=folder/'cuts20.json'
    log=load(path)
    policy=load(folder/'policy.json')
    assert policy==log['policy'] and folder.name==log['board'] and check_policy(policy)
    rule=Policy.from_json(policy)
    tag=digest(theta)
    counts=fields()
    choices=Counter()
    for ev in log['events']:
        assert ev['hem']=='full' and ev['model']==tag
        assert ev['stage'] in ('first_basis','first_parity','pool_basis','pool_parity')
        parity=ev['stage']=='first_parity'
        limit=min(3,rule.limit) if parity else rule.limit
        assert ev['qwen_limit']==limit
        assert ev['limit']==(3 if parity else max(8,rule.limit))
        f={k:np.asarray(a) for k,a in ev['features'].items()}
        assert set(f)==set('evsdtrgf')
        raw=rule.cut(f)
        n=len(raw)
        assert n>0 and all(v.shape==raw.shape and np.all((v>=0)&(v<=1)) for v in f.values())
        np.testing.assert_array_equal(raw,ev['raw'])
        actual,qwen,_=decide(f,raw,limit,ev['stalled'],parity,theta)
        high_only,_,_=decide(f,raw,limit,ev['stalled'],parity,theta,'high')
        prior,_,_=decide(f,raw,limit,ev['stalled'],parity,np.zeros(N),'prior')
        a,b,c,d=map(len,(actual,qwen,high_only,prior))
        assert a==c and d==min(n,3 if parity else 8)
        assert actual.tolist()==ev['selected'] and qwen.tolist()==ev['qwen_only']
        assert high_only.tolist()==ev['qwen_same_count']
        assert len(set(actual))==a and min(actual)>=0 and max(actual)<n
        same_amount_change=not np.array_equal(actual,high_only)
        subset=set(actual)!=set(high_only)
        counts.update(dict(rounds=1,eligible=int(n>1),eligible8=int(n>=8 and not parity),
                    candidates=n,taken=a,taken8=int(a==8),count_vs_prior=int(a!=d),
                    count_vs_qwen=int(a!=b),rank_changed=int(same_amount_change),
                    subset_changed=int(subset),decision_changed=int(not np.array_equal(actual,qwen)),
                    learned_change=int(a!=d or same_amount_change),
                    count_over_prior=int(a>d),count_under_prior=int(a<d),
                    order_only=int(same_amount_change and not subset),prior_vs_qwen=int(d!=b),
                    parity=int(ev['stage'].endswith('parity')),pool=int(ev['stage'].startswith('pool'))))
        choices[str(a)]+=1
    assert counts['rounds']==log['cut_rounds'] and counts['taken']==log['cuts']
    assert counts['candidates']==log['cut_candidates']
    assert counts['taken']==log['parity_rows']+log['basis_rows']
    assert log['guided_branches']==0 and log['branch_program_splits']==0
    return counts,choices

def phase(name,suite,theta):
    expected=load(V/'lists'/f'{suite}.json')
    schedule=V/'races'/name/'schedule.json'
    groups=load(schedule) if schedule.exists() else []
    bykey={r['key']:r['arms'] for r in groups}
    assert len(bykey)==len(groups) and set(bykey)<=set(expected)
    out=dict(expected=len(expected),scheduled=0,measured=0,complete=False,total=fields(),
             cases={},missing=[],excluded=[],unsupported=[],taken_hist=Counter(),
             certified=0,open=0,restarted=0)
    for key in expected:
        if key not in bykey:
            out['excluded' if schedule.exists() else 'missing'].append(key)
            continue
        arms=[p for p in bykey[key] if p.get('id')=='full']
        if not arms:
            out['excluded'].append(key)
            continue
        assert len(arms)==1
        out['scheduled']+=1
        arm=arms[0]
        if arm.get('mode')!='full' or not check_policy(arm.get('policy')):
            out['unsupported'].append(key)
            continue
        root=V/'corpus'/key
        alias=load(root/'meta.json')['alias']
        folder=root/name/'full'/alias
        assert folder.resolve().is_relative_to(V/'corpus')
        if not all((folder/p).is_file() for p in ('result.json','cuts20.json','policy.json')):
            out['missing'].append(key)
            continue
        r=load(folder/'result.json')
        if (r.get('mode'),r.get('id'),r.get('key'))!=('full','full',key) or r.get('status') not in ('open','certified'):
            out['unsupported'].append(key)
            continue
        assert r['policy']==arm['policy']==load(folder/'policy.json')
        counts,hist=replay(folder,theta)
        if r['status']=='certified':
            assert r['full'] and not r['guided']
            assert r['cut_rounds']==counts['rounds']
            for k in ('rank_changed','subset_changed','decision_changed','eligible','candidates','taken','rounds'):
                assert counts[k]==r['trace'].get(k,0)
            assert counts['count_vs_qwen']==r['trace'].get('count_changed',0)
        restart=int((folder/'abandoned').exists())
        if 'board_restarts' in r:assert restart==r['board_restarts']
        out['cases'][key]=dict(status=r['status'],restarted=restart,trace_sha256=sha(folder/'cuts20.json'),
                                taken_hist=hist,**counts)
        out['measured']+=1
        out[r['status']]+=1
        out['restarted']+=restart
        out['total'].update(counts)
        out['taken_hist'].update(hist)
    out['complete']=schedule.exists() and out['scheduled']>0 and not out['missing'] and not out['unsupported']
    if name=='official' and out['measured']!=out['expected']:out['complete']=False
    return out

def build():
    theta=read_weights()
    return dict(schema='hem23-visited-v1',model=digest(theta),
        official=phase('official','public',theta),fresha=phase('fresha','test',theta))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--check',action='store_true',help='Require saved report and all scheduled traces')
    ap.add_argument('--self-test',action='store_true',help='Check the training integration board only')
    args=ap.parse_args()
    if args.self_test:
        counts,h=replay(HERE/'integration/full/small_3',read_weights())
        print('training integration',counts,h)
        return
    report=build()
    dest=HERE/'report23.json'
    if args.check:
        assert report==load(dest)
        assert all(report[k]['complete'] for k in ('official','fresha'))
    else:
        tmp=dest.with_name(f'report23.{os.getpid()}.tmp')
        tmp.write_text(json.dumps(report,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
        tmp.replace(dest)
    for name in ('official','fresha'):
        rec=report[name]
        print(name,rec['complete'],rec['measured'],'of',rec['scheduled'],dict(rec['total']))

if __name__=='__main__':main()
