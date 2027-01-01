"""V29 reserve: only after an incomplete equal-budget primary portfolio.

Remove an obstruction patch, route the missing nets first, and restore the
original placement before the next trial. No previous problem's paths enter
the candidate list. Every extra native call is accounted independently.
"""

import numpy as np

from routing import path_metrics as pm
from routing.input_validation import require
from routing.solver import SCHEDULE, make_grid, top, unique


def blockers(candidates, take, missing):
    trial = [(i, r) for i, r in candidates if i in missing]
    rows = list(take) + trial
    hits = {}
    if trial and take:
        pairs = pm.conflicts([r for _, r in rows], np.asarray([i for i, _ in rows]))
        for a, b in pairs:
            if a < len(take) <= b:
                hits.setdefault(b - len(take), []).append(rows[a][0])
    return hits


def feedback(run, cols, take):
    selected = dict(take)
    n = run.n
    missing = [i for i in range(n) if i not in selected]
    require(missing, "복구 대상이 없습니다.")
    hit = blockers(cols, take, set(missing))
    focus = np.zeros(n)
    focus[missing] = 30
    for values in hit.values():
        for v in values:
            focus[v] += 3
    # ACORN pressure uses a disposable grid; start from physical obstacles only.
    grid = make_grid(run.case)
    args = (grid.ctypes.data, run.case.width // 4, run.case.height // 4)
    rays = np.zeros((n, 13), np.int32)
    if take:
        rays[list(selected)] = pm.arr(list(selected.values()))
    site = run.site.copy()
    lengths = run.cost.copy()
    for i, r in take:
        run.lib.place(*args, rays[i].ctypes.data, 1)
        site[i] = r["m1"][0]
        lengths[i] = sum(pm.parts(r)[2])
    center = (site + run.micro) * 0.5
    jobs, target = pm._jobs(site, run.micro, run.cost)
    lo = np.zeros(n)
    hi = np.minimum(2900.0, run.cost + 160.0)
    tlo, thi = lo.copy(), hi.copy()
    included = np.ones(n, bool)
    included[missing] = False
    for g, sigma in run.case.sigma.items():
        mask = run.group == g
        used = mask & included
        a = max(target[mask].min(), target[mask].max() / (1 + sigma))
        tlo[mask], thi[mask] = a, a * (1 + sigma)
        lo[mask] = lengths[used].max() / (1 + sigma) if used.any() else a
        hi[mask] = lengths[used].min() * (1 + sigma) if used.any() else a * (1 + sigma)
    rng = np.random.default_rng(run.feedback_seed)
    extra, turns = [], []
    rest = missing
    size = min(n, 96)
    for turn in range(10):
        protected = unique(rest + missing + np.flatnonzero(focus > 0.01).tolist())
        dd = np.linalg.norm(run.micro[:, None] - run.micro[protected][None, :], axis=2).min(axis=1)
        dm = np.linalg.norm(center[:, None] - center[protected][None, :], axis=2).min(axis=1)
        priority = focus * 80 - np.minimum(dd, dm) + rng.random(n) * 160
        patch = unique(rest + missing + top(priority).tolist())[:size]
        for i in patch:
            if i in selected:
                run.lib.place(*args, rays[i].ctypes.data, -1)
        out = np.zeros((n, 13), np.int32)
        active = np.zeros(n, np.int32)
        metrics = np.zeros((n, 3))
        priority = focus + rng.random(n) * (turn % 4 + 1)
        order = sorted(patch, key=lambda j: -priority[j])
        for i in order:
            if turn % 3 == 0:
                low, high = lo[i], hi[i]
            elif turn % 3 == 1:
                low, high = tlo[i], thi[i]
            else:
                low, high = min(tlo[i], lo[i]), max(thi[i], hi[i])
            if run.group[i] not in run.case.sigma:
                high = max(run.cost[i] + 450, high)
            active[i] = run.lib.flex_wire(
                *args, jobs[i].ctypes.data, out[i].ctypes.data, run.scratch.ctypes.data,
                int(rng.integers(4096)), 0, float(low), float(high), 0.0,
                int(turn % 2 == 0), metrics[i].ctypes.data,
            )
        rows = pm._pack(run.names, out)
        extra.extend((i, rows[i]) for i in order if active[i])
        failed = [i for i in order if not active[i]]
        run.lib.remove_routes(*args, n, out.ctypes.data, active.ctypes.data)
        for i in patch:
            if i in selected:
                run.lib.place(*args, rays[i].ctypes.data, 1)
        focus *= 0.7
        focus[failed] += 7
        rest = sorted(failed)
        turns.append(dict(calls=len(order), blocked=failed))
    return extra, dict(
        calls=10 * size, missing=missing, blockers=sum(map(len, hit.values())),
        seed=run.feedback_seed, turns=turns,
    )


def fixed_tail(run):
    """Original fixed C4 arm shares the first two passes with B and C."""
    rng = np.random.default_rng(run.seed)
    # Do not inherit the final local congestion probe's temporary obstacles.
    run.grid = make_grid(run.case)
    run.gargs = (run.grid.ctypes.data, run.case.width // 4, run.case.height // 4)
    for i, (pad, lam, exact) in enumerate(SCHEDULE):
        order = rng.permutation(run.n)
        seeds = rng.integers(0, 4096, size=run.n)
        if i >= 2:
            yield run.run_pass(run.home, order, seeds, pad, lam, exact)

