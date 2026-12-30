"""HEM-inspired online cut controller. Never generates rows or controls branching.

Use in the process that already initialized V17/V20 paths.
    with activate('full') as trace:
        metrics = run.train_one(folder)
The original exact verifier is unchanged. activate also checks event replay.
"""
from __future__ import annotations
from contextlib import contextmanager
from collections import Counter
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT = HERE / "model.json"
HIGH = ('fraction','abs_size','qwen_match','fraction*eff','fraction*stalled',
        'fraction*gap','fraction*round','fraction*fractional','fraction*parity',
        'fraction*n','cover','cover*gap','fraction*qwen_limit','fraction*dispersion')
LOW = ('eff','violation','sparsity','inv_den','inv_terms','qwen','novelty',
       'eff*quota','violation*quota','sparsity*quota','qwen*quota','eff*gap',
       'novelty*step','eff*step','qwen*step','violation*gap')
N = len(HIGH)+len(LOW)
SCHEMA = 'rdl-hem23-v1'
MODES = ('off','prior','pool','high','low','full')

def baseline(features, raw, limit):
    count = min(len(raw),max(1,math.ceil(limit*(.8+.2*np.tanh(np.mean(raw))))))
    score = .4*features['e']+np.tanh(raw)
    return np.argsort(-score, kind='stable')[:count]

def _pick(logits, X, rng):
    if rng is None:
        return int(logits.argmax()), None
    p = np.exp(logits - logits.max())
    p /= p.sum()
    i = min(int(np.searchsorted(p.cumsum(), rng.random(),side='right')),len(p)-1)
    return i, X[i] - p @ X

def decide(features, raw, limit, stalled, parity, theta, mode='full', rng=None):
    """Return selected order, Qwen-only order and rollout score-function gradient.

    Discrete high-level policy plus a masked low-level autoregressive pointer.
    theta=0 gives a fixed count prior and the Qwen-only ranking.
    """
    n = len(raw)
    grad = np.zeros(N)
    old = baseline(features, raw, limit)
    if n==1 or mode=='pool':
        return old,old,grad
    e,v,s,d,t,r,g,f = (features[k] for k in "evsdtrgf")
    q = np.tanh(raw)
    score = .4*e+q
    count = len(old)
    if mode!='low':
        # All choices are actual legal counts (no multiple actions mapped to the same count).
        # First parity passes keep the original restriction to <=3 rows.
        maximum = min(n,10 if not parity else 3)
        sizes = np.array(sorted({j for j in (1,2,4,6,8,10,maximum) if j<=maximum}))
        z = sizes / maximum
        val = np.maximum(0,e)
        cover = np.sort(val)[::-1].cumsum()[sizes-1] / max(1e-9,val.sum())
        X = np.stack((z,sizes/8,-np.abs(sizes-count)/maximum,
              z*e.mean(), z*min(1.,stalled/4), z*g[0], z*r[0], z*min(1.,20*f[0]),
              z*parity, z*min(1.,n/12),cover,cover*g[0],z*limit/10,z*score.std()),axis=1)
        prior = -.36*np.abs(sizes-min(8,maximum)) / np.sqrt(maximum)
        i,delta = _pick(prior + X @ theta[:len(HIGH)], X, rng)
        count = int(sizes[i])
        if delta is not None:
            grad[:len(HIGH)] += delta
    if mode=='high':
        return np.argsort(-score,kind='stable')[:count],old,grad
    # Every step selects an unmasked index. Similarity is computed in cut-feature
    # space, not the original coefficient space. This makes exact trace replay cheap.
    if mode=='prior':
        return np.argsort(-score,kind='stable')[:count],old,grad
    tau = count/n
    dist = np.zeros(n)
    ids = np.arange(n)
    selected = []
    coords = np.stack((e,v,s,d,t),axis=1)
    base = np.stack((e,v,s,d,t,q,dist,e*tau,v*tau,s*tau,q*tau,e*g[0],
                     dist,e*0,q*0,v*g[0]),axis=1)
    for j in range(count):
        if len(ids)==1:
            selected.append(int(ids[0]))
            break
        step = j/max(1,count-1)
        X = base[ids]
        if j:
            X[:,6] = dist[ids]
            X[:,12] = step * dist[ids]
            X[:,13] = step * e[ids]
            X[:,14] = step * q[ids]
        pos,delta = _pick(2*score[ids]+X @ theta[len(HIGH):], X, rng)
        ix = int(ids[pos])
        selected.append(ix)
        if delta is not None:
            grad[len(HIGH):] += delta
        if j+1<count:
            dists = np.sum(np.abs(coords-coords[ix]),axis=1)
            dist = dists if not j else np.minimum(dist,dists)
            ids = ids[ids!=ix]
    return np.asarray(selected),old,grad

def digest(theta):
    return hashlib.sha256(np.asarray(theta, dtype='<f8').tobytes()).hexdigest()

def read_weights(path=DEFAULT):
    obj=json.loads(Path(path).read_bytes())
    assert (obj['schema'],obj['high'],obj['low'])==(SCHEMA,list(HIGH),list(LOW))
    theta=np.asarray(obj['weights'],float)
    assert theta.shape==(N,) and np.isfinite(theta).all() and digest(theta)==obj['sha256']
    return theta

def _bump(trace, old, sel, n):
    trace['rounds'] += 1
    trace['eligible'] += int(n>1)
    trace['candidates'] += n
    trace['taken'] += len(sel)
    trace['count_changed'] += int(len(old)!=len(sel))
    trace['decision_changed'] += int(old!=sel)
    trace['selected_'+str(len(sel))] += 1

def _make_session(c, base_class, trace, mode, theta, rng, acc):
    class Session(base_class):
        def __init__(self, folder, policy):
            super().__init__(folder, policy)
            assert self.rule.branch is None and self.rule.cut is not None
            self.original=self.rule
            self.rule=replace(self.rule,limit=max(8,self.rule.limit))

        def guide(self, *args, **kwargs):
            # cuts20.probe normally builds a V17 guide. Keep mathematical branching.
            return None

        def rank(self,lp,candidates,progress,stage,limit):
            if not candidates:
                return []
            # Reuse the V20 extraction so all eight feature definitions and
            # all generated integer rows match the existing solver.
            super().rank(lp,candidates,progress,stage,limit)
            ev=self.events[-1]
            parity = stage=='first_parity'
            actual = min(3,self.original.limit) if parity else self.original.limit
            f={k:np.asarray(v) for k,v in ev['features'].items()}
            raw=np.asarray(ev['raw'])
            sel,old,delta = decide(f,raw,actual,progress.stalled,parity,theta,mode,rng)
            if acc is not None:
                acc[:] += delta
            ids = sel.tolist()
            assert len(ids)==len(set(ids)) and max(ids)<len(candidates) and min(ids)>=0
            rule_order=np.argsort(-(.4*f['e']+np.tanh(raw)),kind='stable')[:len(sel)].tolist()
            previous=ev['selected']
            ref=np.argsort(-f['e'],kind='stable')[:len(sel)].tolist()
            diff=len(set(ids)-set(ref))
            c.COUNT['changed_rounds']+=int(ids!=ref)-int(previous!=ev['efficacy_only'])
            c.COUNT['changed_cuts']+=diff-ev['changed']
            c.COUNT['parity_rows' if stage.endswith('parity') else 'basis_rows']+=len(ids)-len(previous)
            selected=[candidates[idx] for idx in ids]
            ev.update(hem=mode,model=digest(theta),qwen_limit=actual,qwen_only=old.tolist(),
                      qwen_same_count=rule_order,selected=ids,efficacy_only=ref,changed=diff,
                      batch_sha256=c.digest([w for w,_,_ in selected]))
            _bump(trace,old.tolist(),ids,len(candidates))
            trace['rank_changed']+=int(ids!=rule_order)
            trace['subset_changed']+=int(set(ids)!=set(rule_order))
            return selected
    return Session

def _replay(c, folder, mode, theta):
    """Recompute hierarchy from candidates and Qwen policy; retain V20 counter checks.
    Proof and cut arithmetic is separately revalidated by the original V17 verifier.
    """
    folder=Path(folder).resolve()
    info=c.cert.get(folder/'cuts20.json')
    rule=c.Policy.from_json(info['policy'])
    assert rule.branch is None and rule.cut is not None and info['board']==folder.name
    assert c.cert.get(folder/'policy.json')==info['policy']
    seen=Counter()
    for ev in info['events']:
        assert (ev['hem'],ev['model'])==(mode,digest(theta))
        stage=ev['stage']
        assert stage in ('first_basis','first_parity','pool_basis','pool_parity')
        parity=stage=='first_parity'
        limit=min(3,rule.limit) if parity else rule.limit
        assert ev['limit']==(3 if parity else max(8,rule.limit))
        assert ev['qwen_limit']==limit
        f={k:np.asarray(v) for k,v in ev['features'].items()}
        raw=rule.cut(f)
        np.testing.assert_array_equal(ev['raw'],raw)
        assert set(f)==set('evsdtrgf')
        assert all(a.shape==raw.shape and np.all((a>=0.)&(a<=1.)) for a in f.values())
        sel,old,_=decide(f,raw,limit,ev['stalled'],parity,theta,mode)
        ref=np.argsort(-f['e'],kind='stable')[:len(sel)].tolist()
        seq=np.argsort(-(.4*f['e']+np.tanh(raw)),kind='stable')[:len(sel)].tolist()
        assert ev['qwen_only']==old.tolist() and ev['qwen_same_count']==seq
        assert sel.tolist()==ev['selected'] and ev['efficacy_only']==ref
        assert ev['changed']==len(set(sel)-set(ref))
        seen['changed_rounds']+=int(sel.tolist()!=ref)
        seen['cut_rounds']+=1
        seen['cut_candidates']+=len(raw)
        seen['changed_cuts']+=ev['changed']
        seen['pool_rounds']+=int(stage.startswith('pool'))
        seen['parity_rows' if stage.endswith('parity') else 'basis_rows']+=len(sel)
    archived=folder/'abandoned'/'proof'
    proof=archived if archived.is_dir() else folder/'proof'
    totals=Counter()
    for k in c.cert.todo(folder):
        record=c.cert.get(proof/f'{k}.z')
        assert k==record['k']
        for t in record['trace']:
            totals.update(t['counts'])
    assert all(info[key]==totals[key] for key in c.TRACE_KEYS)
    fields='cut_rounds changed_rounds changed_cuts cut_candidates pool_rounds basis_rows parity_rows branch_program_splits branch_program_changes'.split()
    assert all(info[k]==seen[k] for k in fields)
    assert totals['cuts']==seen['basis_rows']+seen['parity_rows'] and not totals['guided_branches']
    return {k:seen[k] for k in fields}

@contextmanager
def activate(mode='full',path=DEFAULT,*,theta=None,rng=None,gradient=None):
    """One worker, one controller; actor sampling is allowed only for training probes."""
    if mode not in MODES: raise ValueError(mode)
    trace=Counter()
    if mode=='off':
        yield trace
        return
    import cuts20 as c
    if mode in ('prior','pool'): theta=np.zeros(N)
    if theta is None: theta=read_weights(path)
    assert len(theta)==N and np.isfinite(theta).all()
    assert (rng is None)==(gradient is None)
    old=c.Session,c.replay
    try:
        c.Session=_make_session(c,c.Session,trace,mode,theta,rng,gradient)
        c.replay=lambda folder:_replay(c,folder,mode,theta)
        yield trace
    finally:
        c.Session,c.replay=old
