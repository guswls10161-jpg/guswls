"""Finite route selection. Missing columns always cost more than any fully legal assignment."""

import math
import time
from collections import defaultdict

import highspy as hs
import numpy as np
from scipy.sparse import coo_matrix

from . import path_metrics
from .path_metrics import facts, partial_eval, routekey


def solve(case, cols, warm=None, require_all=False):
    tick = time.perf_counter()
    n = len(case.term)
    names = list(case.term)
    ix, rows, L, T, V = facts(case, cols)
    m = len(cols)
    groups = list(case.sigma)
    assert all(names[i] == r["netname"] for i, r in cols)
    # Per-net shifts. A missing net consumes no C4 and no layer resources.
    # Missing columns cannot be exported. They let us diagnose a partial solution.
    floor = np.full(n, np.inf)
    np.minimum.at(floor, ix, V)
    floor[~np.isfinite(floor)] = 0
    delta = V - floor[ix]
    peak = np.zeros(n)
    np.maximum.at(peak, ix, delta)
    penalty = math.ceil(peak.sum()) + 100
    allow = not require_all and (warm is None or len(warm) < n)
    dm = n if allow else 0
    total = m + dm + len(groups)
    obj = np.r_[delta, np.full(dm, penalty), np.zeros(len(groups))]
    lower = np.zeros(total)
    upper = np.r_[np.ones(m + dm), np.full(len(groups), float(max(T) + 1))]
    bynet = [[] for _ in names]
    sites = defaultdict(list)
    boxes = defaultdict(list)
    for j, (i, r) in enumerate(cols):
        bynet[i].append(j)
        x, y = r["m1"][0]
        sites[x, y].append(j)
        for a in (0, 152, 304):
            for b in (0, 152, 304):
                boxes[x - a, y - b].append(j)
    R = []
    J = []
    X = []
    lb = []
    ub = []

    def row(ids, maxval, vals=None, minval=-np.inf):
        R.extend([len(lb)] * len(ids))
        J.extend(ids)
        X.extend([1.0] * len(ids) if vals is None else vals)
        lb.append(minval)
        ub.append(maxval)

    for i, js in enumerate(bynet):
        row(js + ([m + i] if allow else []), 1, None, 1)
    for js in sites.values():
        if len(set(ix[js])) > 1:
            row(js, 1)
    for js in boxes.values():
        if len(set(ix[js])) > 6:
            row(js, 6)
    for i, name in enumerate(names):
        g = name.split("_")[0]
        if g not in case.sigma:
            continue
        pos = m + dm + groups.index(g)
        js = bynet[i]
        row(
            js + [pos] + ([m + i] if allow else []),
            np.inf,
            list(T[js]) + [-1] + ([upper[pos]] if allow else []),
            0,
        )
        row(js + [pos], 0, list(T[js]) + [-(1 + case.sigma[g])])
    for j, key in enumerate(path_metrics.LAYERS):
        limit = case.cfg["routing"]["rho"][key.upper()]
        if limit is not None:
            row(range(m), 0, L[:, j] - limit * T)
    pairs = path_metrics.conflicts(rows, ix)
    for pair in pairs:
        row(pair, 1)
    Z = coo_matrix((X, (R, J)), shape=(len(lb), total)).tocsr()
    h = hs.Highs()
    cap = 90 if require_all else (2 if n < 200 else 4 if n < 750 else 8)
    for k, v in dict(
        output_flag=False,
        threads=1,
        random_seed=2801,
        time_limit=float(cap),
        mip_max_nodes=10000 if require_all else 2048,
        mip_abs_gap=1e-7,
        mip_rel_gap=1e-10,
        mip_feasibility_tolerance=1e-8,
    ).items():
        if h.setOptionValue(k, v) != hs.HighsStatus.kOk:
            raise RuntimeError(f"HiGHS 설정 오류 {k}")
    h.addCols(
        total,
        obj,
        lower,
        upper,
        0,
        np.zeros(total + 1, np.int32),
        np.zeros(0, np.int32),
        np.zeros(0),
    )
    h.addRows(len(lb), np.array(lb), np.array(ub), Z.nnz, Z.indptr, Z.indices, Z.data)
    h.changeColsIntegrality(m + dm, np.arange(m + dm, dtype=np.int32), np.ones(m + dm, np.uint8))
    assert h.getNumCol() == total and h.getNumRow() == len(lb)
    if warm:
        lookup = {(i, routekey(r)): j for j, (i, r) in enumerate(cols)}
        ids = [lookup[i, routekey(r)] for i, r in warm]
        wid = set(ix[ids])
        wi = np.array(ids + ([m + i for i in range(n) if i not in wid] if allow else []), np.int32)
        h.setSolution(len(wi), wi, np.ones(len(wi)))
    start = time.perf_counter()
    h.run()
    u = h.getInfo()
    log = dict(
        columns=m,
        conflicts=len(pairs),
        limit_s=cap,
        status=h.modelStatusToString(h.getModelStatus()),
        solver_s=time.perf_counter() - start,
        seconds=time.perf_counter() - tick,
        nodes=int(u.mip_node_count),
        dual=float(u.mip_dual_bound) if np.isfinite(u.mip_dual_bound) else None,
        penalty=penalty,
    )
    if u.primal_solution_status == 2:
        sel = np.flatnonzero(np.array(h.getSolution().col_value[:m]) > 0.5)
        take = [cols[j] for j in sel[np.argsort(ix[sel])]]
    else:
        take = warm or []
    if warm and (
        len(warm) > len(take)
        or (len(warm) == len(take) and partial_eval(n, warm)[1] <= partial_eval(n, take)[1] + 1e-6)
    ):
        take = warm
    log["missing"] = n - len(take)
    return take, log
