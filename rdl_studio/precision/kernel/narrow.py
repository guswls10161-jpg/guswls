"""Fallback endpoint search in a single skew box. Never an optimality proof.

The only inputs are a fresh Problem from the current three files and the
solver configuration. No checkpoint, reference objective or route is read.
"""
import hashlib
import json
import time

import numpy as np
import common
import cold
import geometry
from common import A, D, M, T, Search, minima, sparse_price
from phases import get, save

BANDS = (50, 200, 1100)
MIP_SECONDS = 60


def shortlist(d):
    """Choose a local length interval using LP feasibility and cost."""
    start = time.perf_counter()
    search = Search(d)
    ticks = minima()
    trials = []
    best = None

    def probe(ceiling):
        nonlocal best
        indexes = [int(np.searchsorted(ticks, int(ceiling*T/d.sigma[g]))) for g in d.groups]
        box = tuple((int(ticks[i]), int(ticks[i])) for i in indexes)
        lower, price = search.solve(box, limit=10)
        values = np.asarray(search.h.getSolution().col_value)
        available = values[d.n:]
        active = search.indices[:len(available)][available > 1.e-7]
        # Artificial unassigned columns are LP scaffolding only.
        feasible = bool(np.max(values[:d.n]) < 1.e-7 and np.all(d.costs(box)[active] < M))
        objective = search.h.getObjectiveValue()
        trials.append(dict(ceiling=ceiling, lp=objective, feasible=feasible,
                           seconds=time.perf_counter()-start))
        if feasible and (best is None or objective < best[0]):
            best = (objective, indexes, price, lower, ceiling)
        return feasible

    for ceiling in (328, 400, 480, 576, 672, 768):
        if probe(ceiling) or time.perf_counter()-start > 85:
            break
    if best is None:
        return None, trials
    if d.groups:
        for step in (48, 24, 12):
            base = best[-1]
            for alt in (base-step, base+step):
                if time.perf_counter()-start > 85 or any(a['ceiling'] == alt for a in trials):
                    continue
                probe(alt)
    _, indexes, price, lower, ceiling = best
    leaf = dict(intervals=[(i, i) for i in indexes], price=0, bound=lower)
    box = dict(board=d.b, datasets=d.data, groups=d.groups, scale=T,
               prices=[sparse_price(price)], leaves=[leaf], lower=lower, lp_runs=search.runs,
               seconds=time.perf_counter()-start, restricted_only=True, selected_ceiling=ceiling)
    return box, trials


def augment(d, box, band):
    """Add just the missing arcs below the reduced-cost threshold.

    Start from actual membership so an already enlarged lattice never gets
    duplicate arcs. Rebuild the geometry in the solver's canonical order.
    The regular domain check subsequently verifies all omissions again.
    """
    rec = box['leaves'][0]
    intervals = common.boxof(rec)
    price = common.unpack(d, box['prices'][rec['price']])
    bound, pi = d.evaluate(d.costs(intervals), price, intervals)
    assert bound == rec['bound']
    penalty = d.penalty(price)
    omit = np.full(d.n, d.cut, np.int64)
    for group, ids, (_, high) in zip(d.groups, d.gnets, intervals):
        ratio = d.sigma[group]
        if (high+1)*ratio.numerator < d.cut*ratio.denominator:
            omit[ids] = 10**16
    gap = int(band*T)
    candidate_rows = np.flatnonzero(omit-pi < gap)
    additions = []
    for i in candidate_rows:
        x, y = np.abs(d.net[i]-d.site).T//4
        u, v = np.maximum(x, y), np.minimum(x, y)
        distance = u*A+v*(D-A)
        missing = (distance+penalty[:d.m]-pi[i] < gap)
        end = d.begin[i+1] if i+1 < d.n else len(d.i)
        missing[d.j[d.begin[i]:end]] = False
        ids = np.flatnonzero(missing)
        if len(ids):
            assert np.all(distance[ids] >= d.cut)
            additions.append((np.full(len(ids), i, np.int64), ids, u[ids], v[ids], distance[ids]))
    before = len(d.i)
    if additions:
        arrays = [np.concatenate([old]+[r[k] for r in additions])
                  for k, old in enumerate((d.i, d.j, d.x, d.y, d.raw))]
        order = np.lexsort((arrays[1], arrays[0]))
        d.i, d.j, d.x, d.y, d.raw = [a[order] for a in arrays]
        assert np.all(np.diff(d.i*d.m+d.j) > 0)
        d.begin = np.searchsorted(d.i, np.arange(d.n))
        d.gidx = [np.flatnonzero(d.g[d.i] == g) for g in d.groups]
        base = geometry.straight(d.full)
        d.zero = np.maximum(d.raw, base[np.minimum(d.x, geometry.R), np.minimum(d.y, geometry.R)])
        d.init_reach()
        d.recovery_sparse = True
    return dict(scanned_nets=len(candidate_rows), extra_arcs=len(d.i)-before,
                affected_nets=len(additions), original_arcs=before)


def propose(board, setup, raw, work, details):
    """Persist the first feasible assignment for the ordinary routing arms."""
    start = time.perf_counter()
    d = setup(board)
    box, trials = shortlist(d)
    details.update(narrow=True, lp_trials=trials, attempts=[], proof_eligible=False)
    if box is None:
        return None
    details.update(selected_ceiling=box['selected_ceiling'], lp_runs=box['lp_runs'],
                   lp_seconds=box['seconds'])
    save(work/'local_box.z', box)
    for index, band in enumerate(BANDS):
        tick = time.perf_counter()
        if index:
            # Each band starts at the same base geometry and LP prices.
            d = setup(board)
        assert box['datasets'] == d.data
        trial = augment(d, box, band)
        plan = cold.solve_plan(d, box, common.Tight(d), limit=MIP_SECONDS, band=band)
        trial.update(band=band, limit_s=MIP_SECONDS, seconds=time.perf_counter()-tick,
                     status=plan['status'], candidate=plan.get('candidate'), arcs=plan['arcs'])
        details['attempts'].append(trial)
        save(work/'attempts.json', details['attempts'])
        print('RECOVERY ASSIGNMENT', board, trial, flush=True)
        if 'candidate' not in plan:
            continue
        file = raw/'plan_0.json'
        if file.exists():
            raise ValueError('Refusing to overwrite an existing assignment')
        # The bound is local to one candidate box, not a global lower bound.
        plan['local_lower'] = plan.pop('lb')
        plan['restricted_only'] = True
        save(file, plan)
        packed = get(file)
        digest = hashlib.sha256(json.dumps([packed['site'], packed['cost']]).encode()).hexdigest()
        save(raw/'prefix.json', dict(b=board, arm='recovery', source='narrow', restricted=True,
             plan_sha=digest, prefix_s=time.perf_counter()-start, value=plan['candidate'],
             status=plan['status'], lp=box['lp_runs'], mip=plan['nodes'], arcs=plan['arcs']))
        return file
    return None
