"""Common initial C4 assignment and local reassignment.

Fast expert rerouting and fallback solver. New optimality proofs are made by
precision.gateway; expert retries use only the current validated anchor.
"""

import time
from collections import Counter, defaultdict

import highspy as hs
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix

from .input_validation import require
from .path_metrics import octile
from .spacing_checks import windows


def check_sites(case, sites):
    selected = set(map(tuple, sites))
    require(
        len(sites) == len(selected) == len(case.term) and selected.issubset(set(case.c4)),
        "초기 배정의 C4 중복 또는 누락입니다.",
    )
    require(
        max(Counter(b for pt in selected for b in windows(pt)).values()) <= 6,
        "초기 C4 배정이 밀도 제한을 초과했습니다.",
    )


def restricted(c4, home, choices, costs, cap, node_limit):
    """Open specified nets and lock the rest. Without a seed open every net."""
    if home is None:
        require(set(choices) == set(range(len(choices))), "초기 C4 후보가 누락됐습니다.")
        occupied = set()
    else:
        opened = set(int(home[i]) for i in choices)
        occupied = set(map(int, home)) - opened
    placed = Counter(b for j in occupied for b in windows(c4[j]))
    columns = []
    matrix = defaultdict(list)
    obj = []
    warm = []
    for i, options in choices.items():
        for j in options:
            if j in occupied:
                continue
            boxes = list(windows(c4[j]))
            if any(placed[b] >= 6 for b in boxes):
                continue
            k = len(columns)
            if home is not None and j == home[i]:
                warm.append(k)
            columns.append((i, j))
            obj.append(float(costs[i][j]))
            matrix["net", i].append(k)
            matrix["pad", j].append(k)
            for b in boxes:
                matrix["box", b].append(k)
    require(home is None or len(warm) == len(choices), "초기 C4 배정이 후보 목록에서 누락됐습니다.")
    require(all(matrix["net", i] for i in choices), "연결 가능한 C4 후보가 없는 전선입니다.")
    r, jx, lb, ub = [], [], [], []
    for (kind, ident), seq in matrix.items():
        limit = 6 - placed[ident] if kind == "box" else 1
        if kind != "net" and len(seq) <= limit:
            continue
        r.extend([len(lb)] * len(seq))
        jx.extend(seq)
        lb.append(1 if kind == "net" else -np.inf)
        ub.append(limit)
    m = len(columns)
    h = hs.Highs()
    options = dict(
        output_flag=False,
        threads=1,
        random_seed=30,
        time_limit=float(cap),
        mip_max_nodes=node_limit,
        mip_rel_gap=1e-5,
    )
    for k, val in options.items():
        require(h.setOptionValue(k, val) == hs.HighsStatus.kOk, "HiGHS 설정 오류")
    z = coo_matrix((np.ones(len(r)), (r, jx)), shape=(len(lb), m)).tocsr()
    h.addCols(
        m,
        np.array(obj),
        np.zeros(m),
        np.ones(m),
        0,
        np.zeros(m + 1, np.int32),
        np.zeros(0, np.int32),
        np.zeros(0),
    )
    h.addRows(len(lb), np.array(lb), np.array(ub), z.nnz, z.indptr, z.indices, z.data)
    h.changeColsIntegrality(m, np.arange(m, dtype=np.int32), np.ones(m, np.uint8))
    if warm:
        h.setSolution(len(warm), np.array(warm, np.int32), np.ones(len(warm)))
    h.run()
    info = h.getInfo()
    candidate = home.copy() if home is not None else np.full(len(choices), -1, dtype=int)
    if info.primal_solution_status == 2:
        for k in np.flatnonzero(np.array(h.getSolution().col_value) > 0.5):
            i, j = columns[k]
            candidate[i] = j
    require((candidate >= 0).all(), "3×3 밀도 조건에 맞는 초기 C4 배정을 찾지 못했습니다.")
    return candidate, dict(
        status=h.modelStatusToString(h.getModelStatus()),
        variables=m,
        nodes=int(info.mip_node_count),
    )


def initial(case, micro, c4, group, anchor_sites=None):
    start = time.perf_counter()
    if anchor_sites is not None:
        check_sites(case, anchor_sites)
        target = _targets(case, micro, anchor_sites, group)
        return anchor_sites, target, dict(source="verified_C4", seconds=time.perf_counter() - start)
    # Every 3×3 block loses exactly one diagonal mod 3. Weight nets with skew
    # constraints since assigning them too far pulls an entire group's floor up.
    delta = abs(micro[:, None, :] - c4[None, :, :])
    dist = octile(delta)
    del delta
    weight = dist + dist**2 / 1700 + np.maximum(0, 80 - dist) * 1.15
    skew = np.isin(group, list(case.sigma))
    weight[skew] += 120 * (dist[skew] / 300) ** 5
    color = (c4 // 152).sum(axis=1) % 3
    best, best_score = None, np.inf
    for k in range(3):
        allowed = np.flatnonzero(color != k)
        if len(allowed) < len(micro):
            continue
        rows, indices = linear_sum_assignment(weight[:, allowed])
        home = allowed[indices]
        raw = dist[rows, home]
        score = raw.copy()
        for key, sigma in case.sigma.items():
            ids = group == key
            score[ids] = np.maximum(score[ids], raw[ids].max() / (1 + sigma))
        if score.sum() < best_score:
            best, best_score = home, float(score.sum())
    # A sparse CSV may have a legal solution even when *all three* periodic
    # masks discard too many pads. The unconstrained assignment is used only
    # to add edges. HiGHS still has to satisfy every original density window.
    source = "periodic+HiGHS"
    if best is None:
        _, provisional = linear_sum_assignment(weight)
        source = "sparse+HiGHS"
    else:
        provisional = best
    # Restrict the web MILP to nearby pads. Never lose the feasible warm assignment.
    choices = {}
    costs = {}
    for i in range(len(micro)):
        nearest = np.argsort(dist[i], kind="stable")[:8 if best is not None else 24]
        opts = [int(j) for j in nearest if dist[i, j] < 2750]
        choices[i] = list(dict.fromkeys([int(provisional[i])] + opts))
        costs[i] = weight[i]
    home, log = restricted(case.c4, best, choices, costs, cap=6.0,
                           node_limit=1 if best is not None else 128)
    home = _tighten(dist, group, case.sigma, home)
    site = c4[home]
    check_sites(case, site)
    target = _targets(case, micro, site, group)
    return site, target, dict(source=source, seconds=time.perf_counter() - start, **log)


def _targets(case, micro, site, group):
    raw = octile(abs(site - micro))
    target = np.maximum(raw, 76.0)
    for key, sigma in case.sigma.items():
        ids = group == key
        target[ids] = np.maximum(target[ids], (target[ids].max() + 12) / (1 + sigma))
    require((target <= 2900).all(), "이번 초기 배정은 2,900 µm 웹 탐색 범위를 넘습니다.")
    # Unknown boards have no pre-certified ray budget. Their physical search uses
    # relaxed length windows and measures every candidate directly.
    return target


def _tighten(dist, group, sigma, occupied):
    """Refine skew on the occupied C4 set. Permutation preserves density."""
    ix = np.arange(len(occupied))
    dm = dist[:, occupied]
    best = ix.copy()
    score = np.inf
    floor = np.zeros(len(ix))
    limits = np.ones(len(ix))
    skew = np.zeros(len(ix), bool)
    masks = [(group == g, s) for g, s in sigma.items()]
    for mask, s in masks:
        limits[mask] = 1 + s
        skew |= mask
    candidate = best
    for step in range(5):
        actual = np.maximum(dm[ix, candidate], 76.0)
        base = np.zeros(len(ix))
        for mask, s in masks:
            base[mask] = (actual[mask].max() + 12) / (1 + s)
        v = np.maximum(base, actual).sum()
        if v < score:
            score, best, floor = v, candidate, base
        if step == 4:
            break
        if step == 0:
            value = dm + np.maximum(0.0, 76 - dm)
            value[skew] = 64 * np.power(dm[skew] / 250, 5) + value[skew] * 0.25
        else:
            upper = (floor * limits)[:, None]
            value = np.maximum(dm, floor[:, None]) + 0.0001 * dm
            value[skew] += 10 * np.maximum(0, dm[skew] - upper[skew] + (4, 24, 44)[step - 1])
            value[~skew] += np.maximum(0, 76.0 - dm[~skew])
        _, candidate = linear_sum_assignment(value)
    return occupied[best]
