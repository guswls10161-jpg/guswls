"""CPU-only, outcome-blind Qwen likelihood check. No imports of the GPU model."""
import argparse, hashlib, json, math, subprocess, sys
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import median

Q=Path(__file__).resolve().parent
V=Q.parent
sys.path.insert(0,str(V))
PROTO=Q/'holdout_protocol.json'
SUMMARY=Q/'holdout_summary.json'
TRIALS=['qheldA','qheldB','qheldC']
IDS=[f'z{i:03d}' for i in range(25)]


def get(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def lock(path,obj,write):
    if write and not path.exists():
        with path.open('x',encoding='utf8') as f:
            json.dump(obj,f,ensure_ascii=False,allow_nan=False,indent=2)
    if get(path)!=obj:raise ValueError(('different snapshot',path))


def plan():
    # This function never consults the fresh inputs, routes, outcomes or other generations.
    src=Q/'nogemma/gen0.json'
    pool=get(src)
    cases=[next(p for p in pool if p['policy']['limit']==k) for k in [2,4,8,10]]
    assert len(pool)==8 and len({p['code'] for p in cases})==4
    return dict(version=1,source=src.relative_to(V).as_posix(),source_sha=sha(src),
                proposals=cases,ids=IDS,phases=TRIALS,hem=False,
                rationale='First frozen no-Gemma stage0 proposal for each of four distinct limits 2,4,8,10. '
                    'This panel tests ranking among different complete policies, not the isolated effect of the limit.',
                denominator='All 25 predeclared small z keys. Run only physically solved keys. '
                    'Compute totals on all-policy, all-repeat verified boards. Per-pair evidence needs both complete.',
                eligibility='Three certified runs per arm on one physical path and matching objective. '
                    'Same reproducible counts per arm across repetitions. Require fewer LPs, no more children, '
                    'first proof faster and at least 2 of 3 wins, slower-to-faster median ratio >=1.03. '
                    'Retain every qualifying unordered pair, use a board-balanced accuracy estimate.',
                score='Highest frozen constrained log probability among these four only. '
                    'No model decisions, thresholds or selection adjusted with this test.')


def model_lock():
    f=V/'models/locked23.json'
    if not f.exists():raise RuntimeError('Freeze all deployment choices first')
    manifest=get(f)
    for rel,h in manifest['sha256'].items():
        path=V.parent/rel
        assert path.resolve().is_relative_to(V.parent) and sha(path)==h,rel
    assert all(x in manifest['stages'] for x in
               ['retrieval0','retrieval1','retrieval2','blind0','blind1','blind2'])
    return sha(f)


def score_grid(codes):
    # Each score must be present in the frozen ranking. No held-out model execution.
    scores={}; hashes={}
    for name,path in [('main',Q),('blind',Q/'nogemma')]:
        rank=get(path/'rank.json')
        hashes[name]=sha(path/'rank.json')
        for mode,data in rank.items():
            keep=[r for r in data if r['code'] in codes]
            assert len(keep)==4 and set(r['code'] for r in keep)==set(codes)
            scores[name+'_'+mode]={r['code']:r['logp'] for r in keep}
    return scores,hashes


def validate(rows):
    if not all(row['status']=='certified' for row in rows):return 'uncertified'
    assert all(t['full'] and t['guided']==0 and t['mode']=='off' and t['proof_s']>0
               and t['proof_s']==t['gen_s']+t['check_s'] for t in rows)
    if len({(t['proof_lp'],t['children'],t['proof_cuts'],t['board_restarts']) for t in rows})!=1:
        return 'unstable_counts'
    return 'ok'


def candidate_pair(k,left,right):
    for seq in [left,right]:
        fail=validate(seq)
        if fail!='ok':return None,fail
    if left[0]['proof_lp']==right[0]['proof_lp']:return None,'equal_lp'
    if left[0]['proof_lp']>right[0]['proof_lp']:left,right=right,left
    if left[0]['children']>right[0]['children']:return None,'more_children'
    times=[[p['proof_s'] for p in seq] for seq in (left,right)]
    wins=sum(x<y for x,y in zip(*times,strict=True))
    if not times[0][0]<times[1][0]:return None,'first_repeat'
    if wins<2:return None,'wins'
    fast,slow=map(median,times)
    if slow/fast<1.03:return None,'below_margin'
    return dict(board=k,split='holdout',chosen=left[0]['code'],rejected=right[0]['code'],
        fast_s=fast,slow_s=slow,times=times,wins=wins,ratio=slow/fast,route=left[0]['route'],
        objective=left[0]['objective'],lp=[left[0]['proof_lp'],right[0]['proof_lp']],
        nodes=[left[0]['children'],right[0]['children']]),'kept'


def summarize(r,groups,arms,scores,hashes,frozen):
    codes=[t['code'] for t in arms]
    panels={};times={};work={};pairs=[];reasons=Counter();runs={}
    for g in groups:
        k=g['key']; root,m,folder=r.paths(k)
        assert m['alias'].startswith('small_') and m['kind']!='public'
        route=sha(folder/'route.json')
        trial={code:[] for code in codes}
        for phase in TRIALS:
            f=r.evidence(phase,k)
            runs[f.relative_to(V).as_posix()]=sha(f)
            rows=get(f)
            assert len(rows)==4 and {row['id']:row['code'] for row in rows}=={a['id']:a['code'] for a in arms}
            for row in rows:
                assert row['key']==k and row['mode']=='off' and row['policy']==r.program(row['code'])
                target=r.dest(phase,k,row['id'])
                assert row==get(target/'result.json')
                if row['status']=='certified':
                    assert row['route']==route==sha(target/'route.json')
                    assert row['audit_sha']==sha(target/'audit.json')
                trial[row['code']].append(row)
        assert len({x['objective'] for t in trial.values() for x in t if x['status']=='certified'})<=1
        panels[k]={p:validate(v) for p,v in trial.items()}
        if all(v=='ok' for v in panels[k].values()):
            times[k]={c:median(x['proof_s'] for x in t) for c,t in trial.items()}
            work[k]={c:[t[0][f] for f in ('proof_lp','children','proof_cuts','board_restarts')]
                     for c,t in trial.items()}
        for a,b in combinations(codes,2):
            pair,why=candidate_pair(k,trial[a],trial[b])
            reasons[why]+=1
            if pair:pairs.append(pair)
    assert sum(reasons.values())==len(groups)*6
    results={}
    for key,m in scores.items():
        choice=min(codes,key=lambda c:(-m[c],c))
        hits=Counter();den=Counter();correct=0;ties=0
        for t in pairs:
            k=t['board']
            delta=m[t['chosen']]-m[t['rejected']]
            den[k]+=1
            hits[k]+=float(delta>0)+.5*float(delta==0)
            correct+=int(delta>0);ties+=int(delta==0)
        results[key]=dict(choice=choice,correct=correct,ties=ties,
            board_accuracy=sum(hits[k]/den[k] for k in den)/len(den) if den else None,
            common_proof_s=sum(values[choice] for values in times.values()) if times else None,
            common_lp=sum(values[choice][0] for values in work.values()) if work else None,
            common_children=sum(values[choice][1] for values in work.values()) if work else None)
    screened=[k for k in IDS if k not in panels]
    return dict(protocol_sha=sha(PROTO),deployment_sha=frozen,rank_hashes=hashes,races=runs,
        total=len(IDS),physical=len(groups),excluded_physical=screened,
        common_certified_stable=len(times),
        algebraically_different=sum(len(set(tuple(v) for v in x.values()))>1 for x in work.values()),
        pairs=len(pairs),pair_boards=len(set(t['board'] for t in pairs)),reasons=dict(reasons),
        policies=results,panels=panels,median_s=times,counts=work,
        note='Conditional proof times on shared valid routes. Results are diagnostic only. '
             'Small numbers of eligible boards cannot establish out-of-distribution generalization.'),pairs


def process(run):
    p=plan()
    lock(PROTO,p,False)
    frozen=model_lock()
    codes=[item['code'] for item in p['proposals']]
    scores,hashes=score_grid(codes)
    import contest23 as r
    assert set(IDS)<=set(r.suite('test'))
    arms=[r.candidate('hold'+str(i),code,mode='off') for i,code in enumerate(codes)]
    assert all(a['policy']==b['policy'] for a,b in zip(arms,p['proposals'],strict=True))
    groups=[dict(key=k,arms=arms) for k in IDS if r.good(k)]
    if run:
        for trial in TRIALS:r.comp(trial,groups)
    for trial in TRIALS:lock(V/'races'/trial/'schedule.json',groups,False)
    report,pairs=summarize(r,groups,arms,scores,hashes,frozen)
    if pairs:
        lock(Q/'holdout.json',pairs,run)
        for arm in ([],['--nogemma']):
            args=['held'] if run else ['2','--audit']
            subprocess.run([sys.executable,'-B','-X','utf8',str(Q/'extend23.py'),*args,*arm],check=True)
            folder=Q/'nogemma' if arm else Q
            group='blind' if arm else 'main'
            for key,values in get(folder/'held.json')['summary'].items():
                rec=report['policies'][group+'_'+key]
                assert values['preferred']==rec['correct'] and values['ties']==rec['ties']
                assert math.isclose(values['board_accuracy'],rec['board_accuracy'])
    else:assert not (Q/'holdout.json').exists()
    lock(SUMMARY,report,run)
    assert model_lock()==frozen
    print('Qwen conditional rankings', {k:report[k] for k in ['total','physical','common_certified_stable',
          'algebraically_different','pairs','pair_boards','reasons']},flush=True)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_mutually_exclusive_group(required=True)
    for key in ('plan','run','verify'):modes.add_argument('--'+key,action='store_true')
    opt=p.parse_args()
    if opt.plan:
        x=plan()
        lock(PROTO,x,True)
        print('fixed, no test inputs read',[(p['id'],p['code']) for p in x['proposals']])
    else:process(opt.run)
