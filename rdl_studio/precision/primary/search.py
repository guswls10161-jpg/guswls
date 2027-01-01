"""The primary strategy search, consuming only the current invocation's raw plan.

Port of the team's A/B/C trial, native four-layer ray router, negotiated
pressure and HiGHS recombination. The optimization proof is a separate stage.
Generated paths are never loaded through the public-board cache.
"""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from routing import congestion_repair, path_metrics as pm, path_selection, spacing_checks
from routing.c4_assignment import check_sites
from routing.input_validation import check_route, load_case, require, verify_case
from routing.native_router import native
from routing.solver import SCHEDULE, make_grid, top, unique




def _seed(name):
    return int(sha256(name.encode()).hexdigest()[:8], 16)


def _boxes(site):
    x, y = map(int, site)
    return [(x - a, y - b) for a in (0, 152, 304) for b in (0, 152, 304)]


def _columns(pools):
    """Include the valid portions of incomplete passes; remove duplicates."""
    seen = set()
    for pool in pools:
        for i, r in pool:
            key = i, pm.routekey(r)
            if key not in seen and check_route(r):
                seen.add(key)
                yield i, r


def _checked(case, cols, warm=None, *, require_all=False):
    if not cols:
        return [], dict(status="no candidates", columns=0, missing=len(case.term)), None
    selected, log = path_selection.solve(case, cols, warm, require_all=require_all)
    stats = None
    if len(selected) == len(case.term):
        try:
            stats = verify_case(case, [r for _, r in selected])
        except ValueError as exc:
            log["rejected"] = str(exc)
            selected = warm or []
            if len(selected) == len(case.term):
                stats = verify_case(case, [r for _, r in selected])
    log.update(
        missing=len(case.term) - len(selected),
        partial_cost=sum(pm.cost(r) for _, r in selected),
        objective=stats["objective"] if stats else None,
    )
    return selected, log, stats


class Trial:
    def __init__(self, case, plan, board_name, decision=None, *, mode=None, seed=None):
        self.case = case
        # Archived, precommitted trials can still be replayed offline.
        self.arm = None
        if mode is None:
            from .selection import METHODS, verify_decision
            self.arm = verify_decision(case, decision)
            mode = METHODS[self.arm]
        self.mode = mode
        self.region, self.incumbent = None, []
        self.names = list(case.term)
        self.n = n = len(self.names)
        self.marked = np.zeros(n, bool)
        self.k = min(n, 2 * min(32, max(1, n // 4)))
        # In the research harness public IDs had a 'p' prefix. Only the RNG
        # uses that ID; neither the policy nor the allocator sees it here.
        tag = ("p" + board_name if board_name.startswith(("small_", "medium_", "large_"))
               else board_name)
        self.seed = _seed("capture28/" + tag)
        self.repair_seed = _seed("v28/" + tag) % 1000000
        self.feedback_seed = _seed("v28/" + tag + "/feedback")
        if seed is not None:
            self.seed = seed
            self.repair_seed = seed % 1000000
            self.feedback_seed = seed
        self.c4 = np.array(case.c4, dtype=np.int64)
        self.micro = np.asarray(list(case.term.values()), dtype=np.int64)
        self.site = np.asarray(plan["site"])
        self.cost = np.asarray(plan["cost"], dtype=float)
        require(np.array_equal(self.micro, plan["micro"]), "배정과 입력 전선이 다릅니다.")
        require(
            self.site.shape == (n, 2) and self.site.dtype.kind in "iu"
            and self.cost.shape == (n,) and np.isfinite(self.cost).all()
            and np.all(self.cost > 0) and np.all(self.cost < 3000),
            "정밀 배정의 단자 또는 목표 길이가 잘못됐습니다.",
        )
        check_sites(case, self.site)
        self.group = np.array([s.split("_")[0] for s in self.names])
        self.job, self.target = pm._jobs(self.site, self.micro, self.cost)
        self.lo, self.hi = self.limits(0)
        lookup = {point: index for index, point in enumerate(case.c4)}
        self.home = np.array([lookup[tuple(v)] for v in self.site])
        self.mid = (self.site + self.micro) * 0.5
        self.tree = cKDTree(self.mid)
        density = self.tree.query_ball_point(self.mid, 152, return_length=True) - 1
        self.geo = (
            density * 2 + self.target / 28
            + np.maximum(0, self.target - pm.octile(abs(self.site - self.micro))) * 0.2
        )
        self.geo += np.where(self.hi - self.target < 3, 10, 0)
        self.near = {}
        self.grid = make_grid(case)
        self.gargs = (self.grid.ctypes.data, case.width // 4, case.height // 4)
        self.lib = native()
        self.scratch = np.empty((16384, 5), np.int32)

    def limits(self, pad):
        lo = np.zeros(self.n)
        hi = np.minimum(2990.0, self.target + 180)
        for group, sigma in self.case.sigma.items():
            ids = self.group == group
            v = self.target[ids]
            start = max(v.min(), v.max() / (1 + sigma)) + pad
            lo[ids], hi[ids] = start, start * (1 + sigma)
        require(
            np.all(lo >= 0) and np.all(hi >= lo) and np.all(hi <= 3500),
            "정밀 탐색 길이 범위를 벗어났습니다.",
        )
        return lo, hi

    def neighbors(self, ids, k):
        return self.tree.query(self.mid[ids], min(self.n, k))[1].ravel().tolist()

    def nearby(self, i):
        if i not in self.near:
            dist = pm.octile(abs(self.c4 - self.micro[i]))
            ids = np.flatnonzero((dist < self.hi[i] + 24) & (dist > 32))
            rank = np.maximum(dist[ids], self.lo[i]) + 0.04 * abs(dist[ids] - self.target[i])
            self.near[i] = dist, ids[np.argsort(rank, kind="stable")]
        return self.near[i]

    def joint(self):
        """B: alternatives in a geometric patch, accepted only via the path MILP."""
        hot = top(self.geo + self.marked * 1e6)
        pick = unique(self.neighbors(hot[:max(2, self.k // 6)], 6) + hot.tolist())[:self.k]
        opened = set(self.home[pick])
        occupied = set(self.home) - opened
        alt = {}
        for i in pick:
            opts = [j for j in self.nearby(i)[1] if j not in occupied and j != self.home[i]]
            swap = next((j for j in opts if j in opened), None)
            if swap is not None:
                opts = unique([opts[0], swap] + opts)
            alt[i] = opts[:4]
        return alt

    def reassign(self, fail, over, step):
        """C: reopen the most blocked/expensive patch; preserve the other sites."""
        start = time.perf_counter()
        hot = top(fail * 1e5 + over * 2 + self.geo + self.marked * 1e6)
        core = hot[:max(3, self.k // 5)]
        patch = unique(core.tolist() + self.neighbors(core, 6) + hot.tolist())[:self.k]
        occupied = set(self.home) - set(self.home[patch])
        remain = Counter(b for j in occupied for b in _boxes(self.c4[j]))
        variables, objective = [], []
        buckets = defaultdict(list)
        for i in patch:
            dist, seq = self.nearby(i)
            seq = [
                j for j in seq if j not in occupied
                and (j == self.home[i] or all(remain[b] < 6 for b in _boxes(self.c4[j])))
            ]
            for j in unique([self.home[i]] + seq[:16]):
                idx = len(variables)
                variables.append((i, j))
                buckets["net", i].append(idx)
                buckets["pad", j].append(idx)
                for box in _boxes(self.c4[j]):
                    buckets["box", box].append(idx)
                if j == self.home[i]:
                    value = self.target[i] + fail[i] * 125 + over[i] * 0.9
                else:
                    value = max(dist[j], self.lo[i]) + (2.0 + (step % 3) * 1.5)
                objective.append(value)
        rows, col, lower, upper = [], [], [], []
        for (kind, item), ids in buckets.items():
            bound = 6 - remain[item] if kind == "box" else 1
            if kind != "net" and len(ids) <= bound:
                continue
            col.extend(ids)
            rows.extend([len(lower)] * len(ids))
            upper.append(bound)
            lower.append(1 if kind == "net" else -np.inf)
        matrix = coo_matrix(
            (np.ones(len(col)), (rows, col)), shape=(len(upper), len(variables))
        ).tocsr()
        result = milp(
            objective, integrality=1, bounds=Bounds(0, 1),
            constraints=LinearConstraint(matrix, lower, upper),
            options={"node_limit": 256, "time_limit": 1.0},
        )
        sites = self.home.copy()
        if result.x is not None:
            for idx in np.flatnonzero(result.x > 0.5):
                i, j = variables[idx]
                sites[i] = j
        check_sites(self.case, self.c4[sites])
        return sites, dict(
            status=int(result.status), nodes=int(getattr(result, "mip_node_count", 0) or 0),
            patch=patch, seconds=time.perf_counter() - start,
        )

    def run_pass(self, sites, order, seeds, pad, lam, exact):
        jobs = self.job.copy()
        jobs[:, :2] = self.c4[sites] // 4
        lo, hi = self.limits(pad)
        out = np.zeros((self.n, 13), np.int32)
        active = np.zeros(self.n, np.int32)
        metrics = np.zeros((self.n, 3))
        for i, z in zip(order, seeds):
            active[i] = self.lib.flex_wire(
                *self.gargs, jobs[i].ctypes.data, out[i].ctypes.data,
                self.scratch.ctypes.data, int(z), 0, float(lo[i]), float(hi[i]),
                lam, int(exact and self.home[i] == sites[i]), metrics[i].ctypes.data,
            )
        selected = np.flatnonzero(active)
        self.lib.remove_routes(*self.gargs, self.n, out.ctypes.data, active.ctypes.data)
        require(not active.any(), "임시 경로를 배선 격자에서 제거하지 못했습니다.")
        rows = pm._pack(self.names, out)
        return [(int(i), rows[i]) for i in selected]

    def passes(self):
        rng = np.random.default_rng(self.seed)
        alt = self.joint() if self.mode == "alternate" else {}
        fail, extra, blocked = np.zeros((3, self.n))
        groups, logs, warm = [], [], []
        for step, (pad, lam, exact) in enumerate(SCHEDULE):
            start = time.perf_counter()
            order = rng.permutation(self.n)
            seeds = rng.integers(0, 4096, size=self.n)
            sites = self.home.copy()
            change = {}
            if step >= 2:
                if self.mode == "alternate":
                    for i, options in alt.items():
                        if len(options) > step - 2:
                            sites[i] = options[step - 2]
                elif self.mode == "reassign":
                    sites, change = self.reassign(fail, extra, step)
                if self.mode in ("priority", "reassign"):
                    # P: use failure pressure from previous passes at fixed C4.
                    order = top(fail * 12 + np.minimum(extra, 100) / 50
                                + self.marked * 4 + np.argsort(order) / self.n)
                elif self.mode in ("avoid", "fixed") and self.arm is None:
                    order = top(self.marked * 1e5 + self.geo + np.argsort(order) / self.n)
            avoid = self.mode == "avoid" and step in (2, 3, 4) and self.region is not None
            if avoid:
                x0,y0,x1,y1 = map(int, self.region)
                mask = self.grid[1:3, 9+y0//4:10+y1//4, 9+x0//4:10+x1//4]
                mask += 1
            try:
                rows = self.run_pass(sites, order, seeds, pad, lam, exact)
            finally:
                if avoid:
                    mask -= 1
            groups.append(rows)
            # Only the undisturbed prefix trials offered warm starts in the original.
            if (self.mode not in ("alternate", "reassign") or step < 2) and len(rows) == self.n:
                complete = [r for _, r in rows]
                if all(map(check_route, complete)):
                    try:
                        verified = spacing_checks.verify(self.case, complete)
                    except ValueError:
                        pass
                    else:
                        warm.append((verified["objective"], rows))
            missing = np.ones(self.n, bool)
            extra *= 0.5
            for i, r in rows:
                missing[i] = False
                extra[i] += min(150, max(0, pm.cost(r) - self.cost[i]))
            blocked += missing
            fail = fail * 0.62 + missing
            logs.append(dict(
                step=step + 1, blocked=int(missing.sum()), calls=self.n, avoided=avoid,
                first=[self.names[int(i)] for i in order[:8]],
                changed_sites=int((sites != self.home).sum()), assignment=change,
                seconds=time.perf_counter() - start,
            ))
        first = min(warm, key=lambda item: item[0])[1] if warm else None
        return list(_columns(groups)), first, blocked, logs

    def execute(self):
        pool, warm, blocked, logs = self.passes()
        if self.incumbent:
            pool = list(_columns([self.incumbent, pool]))
            if len(self.incumbent) == self.n:
                warm = self.incumbent
        take, before, _ = _checked(self.case, pool, warm)
        selected = dict(take)
        missing = [i for i in range(self.n) if i not in selected]
        scores = self.geo + blocked * 13 + self.marked * 1e5
        for i, r in take:
            scores[i] += max(0, pm.cost(r) - self.cost[i]) * 2
        order = top(scores).tolist()
        goals = unique(missing + order)[:max(4, self.k // 6)]
        ids = unique(missing + goals + self.neighbors(goals, 5) + order)[:self.k]
        # The native congestion grid encodes at most one bend per net.
        # Longer imports remain exact candidate paths in both MILPs.
        encodable = [(i,r) for i,r in take if sum(len(r[k])-2 for k in pm.LAYERS) <= 1]
        proposals, info = congestion_repair.propose(
            self.case, self.grid, encodable, self.site, self.target, ids, 9 * self.k,
            self.repair_seed, True, region=self.region if self.mode == "avoid" else None,
        )
        cols = list(_columns([pool, proposals]))
        result, after, stats = _checked(self.case, cols, take)
        calls = sum(t["calls"] for t in logs) + info["attempts"]
        require(calls == 6 * self.n + 9 * self.k, "배선 호출 수가 일치하지 않습니다.")
        primary_calls = calls
        reserve = None
        if stats is None:
            from .reserve import feedback, fixed_tail

            additions, reserve = feedback(self, cols, result)
            calls += reserve["calls"]
            cols = list(_columns([cols, additions]))
            result, reserve["milp"], stats = _checked(self.case, cols, result)
            if stats is None:
                forced, reserve["hard"], stats = _checked(self.case, cols, require_all=True)
                if stats is not None:
                    result = forced
                elif self.arm != "A" and self.mode not in ("fixed", "priority"):
                    cols = list(_columns([cols, *fixed_tail(self)]))
                    reserve["fixed_calls"] = 4 * self.n
                    calls += reserve["fixed_calls"]
                    forced, reserve["fixed"], stats = _checked(self.case, cols, require_all=True)
                    if stats is not None:
                        result = forced
        routes = [r for _, r in result]
        if stats is None:
            stats = dict(
                valid=False, objective=None, objective_pair=None,
                length=float(sum(sum(pm.parts(r)[2]) for r in routes)),
                bends=int(sum(pm.parts(r)[3] for r in routes)),
                checks=["미연결 전선으로 전체 검산 보류"],
            )
        assigned = dict(result)
        digest = sha256(
            self.site.astype("<i4").tobytes() + self.cost.astype("<f8").tobytes()
        ).hexdigest()
        return dict(
            **stats, calls=calls, mode=self.mode, focus=[], routes=routes,
            missing=[s for i, s in enumerate(self.names) if i not in assigned],
            details=dict(
                signature=self.case.signature, seed=self.seed, passes=logs,
                primary_calls=primary_calls, reserve_calls=calls - primary_calls,
                reserve=reserve,
                assignment=dict(source="fresh_prefix", digest=digest),
                first_milp=before, final_milp=after, congestion=info,
                trial_failures={
                    self.names[i]: int(v) for i, v in enumerate(blocked) if v
                },
                changed_sites=[self.names[i] for i, r in result if r["m1"][0] != self.site[i].tolist()],
                arm=self.arm, incumbent_paths=len(self.incumbent), soft_region=self.region,
            ),
        )


def route(problem_dir, plan, board_name, decision):
    """Solve with the caller's newly generated plan. No portfolio or cache access."""
    if not __debug__:
        raise RuntimeError("배선 검증에는 Python 기본 검사가 필요합니다.")
    start = time.perf_counter()
    if not isinstance(plan, dict):
        plan = json.loads(Path(plan).read_bytes())
    case = load_case(problem_dir)
    result = Trial(case, plan, str(board_name), decision).execute()
    result["seconds"] = time.perf_counter() - start
    result["details"]["decision"] = decision
    return result

