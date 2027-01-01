"""Paired fixed-C4 repair with negotiated, evaporating congestion. No file I/O.
The local four-layer ray search uses an ACORN-inspired pressure mechanism."""

import time

import numpy as np

from . import path_metrics
from .native_router import native


def propose(
    case,
    grid,
    take,
    site,
    target,
    ids,
    attempts,
    seed,
    on,
    *,
    region=None,
    micro=None,
    lo=None,
    hi=None,
):
    """Closed probes first; then open only the specified neighbourhood.
    Site changes are limited to recovering non-injective partial assignments.
    Caller must deduplicate, solve compatible combinations and fully verify.
    Input grid must hold only original terminal obstacles, not take routes."""
    tick = time.perf_counter()
    width = int(case.width) // 4
    height = int(case.height) // 4
    assert grid.shape == (4, height + 19, width + 19, 2) and grid.dtype == np.uint16
    # Caller owns a disposable trial grid. No other consumer reuses it after this call.
    field = np.zeros(grid.shape, np.float32)
    b = (grid.ctypes.data, width, height)
    pd = (width, height, field.ctypes.data)
    q = router = native()
    names = list(case.term)
    n = len(names)
    target = np.array(target, float)
    ids = [int(i) for i in ids]
    assert attempts > 0 and 0 < len(ids) == len(set(ids)) and all(0 <= i < n for i in ids)
    active = dict(take)
    assert len(active) == len(take)
    site = np.array(site, int)
    micro = np.asarray(micro if micro is not None else list(case.term.values()), int)
    assert site.shape == micro.shape == (n, 2) and target.shape == (n,)
    assert not np.any(site % 4) and not np.any(micro % 4)
    base = np.zeros((n, 13), np.int32)
    occupied = set()
    oldlength = target.copy()
    if take:
        base[list(active)] = path_metrics.arr(list(active.values()))
    for i, r in take:
        router.place(*b, base[i].ctypes.data, 1)
        site[i] = r["m1"][0]
        occupied.add(tuple(site[i]))
        oldlength[i] = sum(path_metrics.parts(r)[2])
    # Fixed assigned C4 for every wire except a missing net whose site was
    # taken by a different net in the previous partial solution.
    pending = []
    fix = []
    for i in range(n):
        if i in active:
            continue
        if tuple(site[i]) in occupied:
            pending.append(i)
        else:
            occupied.add(tuple(site[i]))
    if pending:
        c4 = np.asarray(case.c4)
        for i in pending:
            for j in np.argsort(path_metrics.octile(np.abs(c4 - micro[i])), kind="stable"):
                if tuple(c4[j]) not in occupied:
                    site[i] = c4[j]
                    occupied.add(tuple(site[i]))
                    fix.append(int(i))
                    break
    group = np.array([x.split("_")[0] for x in names])
    low = np.zeros(n)
    high = np.minimum(3000.0, target + 170.0)
    low2 = low.copy()
    high2 = high.copy()
    included = np.zeros(n, bool)
    included[list(active)] = True
    for name, sigma in case.sigma.items():
        mask = group == name
        used = mask & included
        v = target[mask]
        if len(v) == 0:
            continue
        a = max(v.min(), v.max() / (1 + sigma))
        low2[mask] = a
        high2[mask] = a * (1 + sigma)
        low[mask] = oldlength[used].max() / (1 + sigma) if used.any() else a
        high[mask] = oldlength[used].min() * (1 + sigma) if used.any() else a * (1 + sigma)
    if lo is not None:
        low = np.array(lo, float)
    if hi is not None:
        high = np.array(hi, float)
    # 10% evaporation after two negotiation rounds. Deposit diluted history
    # without repeatedly scanning the entire map. Own-wire deposits are absent
    # when the route is sampled, eliminating self-repulsion.
    history = {i: [] for i in ids}
    rows = []
    counters = []
    attempts = int(attempts)
    seed = int(seed)
    scratch = np.empty((16384, 5), np.int32)
    job = np.zeros(7, np.int32)
    results = np.zeros((1, 13), np.int32)
    for it in range((attempts + len(ids) - 1) // len(ids)):
        if it == 1:
            for i in ids:
                if i in active:
                    router.place(*b, base[i].ctypes.data, -1)
        # Rebuild from the last k completed rounds, skipping the current
        # wire below. OFF does the same pressure accounting as ON.
        if it:
            field.fill(0.0)
            for i in ids:
                for j, r in history[i]:
                    q.deposit(*pd, r.ctypes.data, float(0.9 ** (max(0, it - 1) - max(0, j - 1))))
        # Soft avoidance only. A terminal in the box must remain connectable.
        if region is not None:
            x0, y0, x1, y1 = region
            field[:, 9 + y0 // 4 : 10 + y1 // 4, 9 + x0 // 4 : 10 + x1 // 4, :] += 12.0
        counts = np.zeros(5, float)
        hits = 0
        calls = 0
        for index, i in enumerate(ids):
            if it * len(ids) + index >= attempts:
                break
            if it == 0 and i in active:
                router.place(*b, base[i].ctypes.data, -1)
            for j, r in history[i]:
                q.deposit(*pd, r.ctypes.data, -float(0.9 ** (max(0, it - 1) - max(0, j - 1))))
            job[:2] = site[i] // 4
            job[2:4] = micro[i] // 4
            raw = it % 9
            a, h = (low2[i], high2[i]) if raw in (2, 5, 8) else (low[i], high[i])
            lower = max(0.0, min(3400.0, a))
            upper = max(lower, min(3400.0, h))
            lam = (0.0, 0.15, 0.0, 0.05, 0.30, 0.0, 0.60, 0.10, 1.0)[raw]
            detail = np.zeros(5, float)
            ok = q.sample(
                *b,
                job.ctypes.data,
                results.ctypes.data,
                scratch.ctypes.data,
                (seed + 59 * i + 199 * it) % 4096,
                lower,
                upper,
                lam,
                field.ctypes.data,
                int(on),
                detail.ctypes.data,
            )
            counts += detail
            calls += 1
            if it == 0 and i in active:
                router.place(*b, base[i].ctypes.data, 1)
            for j, r in history[i]:
                q.deposit(*pd, r.ctypes.data, float(0.9 ** (max(0, it - 1) - max(0, j - 1))))
            if ok:
                r = path_metrics._pack([names[i]], results)[0]
                assert r["m1"][0] == site[i].tolist() and r["m4"][-1] == micro[i].tolist()
                rows.append((i, r))
                hits += 1
                history[i].append((it, results[0].copy()))
        counters.append(
            dict(
                attempts=calls,
                hits=hits,
                tests=int(counts[0]),
                sampled=int(counts[1]),
                pressured=int(counts[2]),
                raw_heat=round(counts[3], 6),
                best_heat=round(counts[4], 6),
            )
        )
    assert sum(a["attempts"] for a in counters) == attempts
    stats = {
        name: sum(c[name] for c in counters)
        for name in ["attempts", "hits", "tests", "sampled", "pressured"]
    }
    stats.update(
        ids=ids,
        seed=seed,
        on=bool(on),
        source="negotiated_ray_search",
        rounds=counters,
        changed_sites=fix,
        seconds=time.perf_counter() - tick,
    )
    return rows, stats
