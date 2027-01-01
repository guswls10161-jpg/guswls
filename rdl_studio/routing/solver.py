"""Six-pass physical search, route selection and congestion-guided repair.

Only this module sends jobs into the C candidate generator. It never accepts
user-provided route coordinates as native state or direct C function arguments.
"""

import hashlib
import math
import time

import numpy as np
from scipy.spatial import cKDTree

from . import c4_assignment, path_selection, path_metrics, congestion_repair
from .native_router import native
from .input_validation import check_route, load_case, require, verify_case
from .solver_contract import MODES

SCHEDULE = (
    (0, 0.0, True),
    (0, 0.05, True),
    (0, 0.25, False),
    (8, 0.05, True),
    (32, 0.25, True),
    (64, 1.0, False),
)


def unique(seq):
    return list(dict.fromkeys(int(i) for i in seq))


def top(v):
    return np.argsort(-v, kind="stable")


def make_grid(case):
    w, h = case.width // 4, case.height // 4
    grid = np.zeros((4, h + 19, w + 19, 2), np.uint16)
    for layer, pts, rv, rw in [(0, case.c4, 28, 26), (3, case.micro, 20, 18)]:
        x, y = (np.array(pts) // 4 + 9).T
        for dx in range(-rv // 4, rv // 4 + 1):
            for dy in range(-rv // 4, rv // 4 + 1):
                dist = 16 * (dx * dx + dy * dy)
                if dist < rv * rv:
                    grid[layer, y + dy, x + dx, 1] = 32768
                if dist < rw * rw:
                    grid[layer, y + dy, x + dx, 0] = 32768
    return grid


def normalize_region(box, case):
    if box is None:
        return None
    require(
        isinstance(box, (list, tuple))
        and len(box) == 4
        and all(type(x) in (int, float) and math.isfinite(x) for x in box),
        "선택 영역 좌표는 x1, y1, x2, y2가 필요합니다.",
    )
    x0, x1 = sorted((box[0], box[2]))
    y0, y1 = sorted((box[1], box[3]))
    require(
        0 <= x0 <= x1 <= case.width and 0 <= y0 <= y1 <= case.height,
        "선택 영역이 설계판을 벗어났습니다.",
    )
    return [int(x0), int(y0), math.ceil(x1), math.ceil(y1)]


class Search:
    def __init__(self, case, mode, focus, seed, region, anchor=None):
        self.case, self.mode, self.seed = case, mode, seed
        self.names = list(case.term)
        self.n = len(self.names)
        self.k = min(self.n, 2 * min(32, max(1, self.n // 4)))
        self.region = normalize_region(region, case)
        require(
            focus is None
            or (
                isinstance(focus, (list, tuple))
                and all(isinstance(s, str) and s in case.term for s in focus)
            ),
            "표시한 전선 ID를 확인하세요.",
        )
        self.micro = np.array(list(case.term.values()))
        self.c4 = np.array(case.c4)
        self.groups = np.array([s.split("_")[0] for s in self.names])
        anchor_sites = None
        if anchor is not None:
            # Keep the visible C4 assignment. Do not feed (possibly arbitrary
            # multi-bend) uploaded path vertices to the native ray generator.
            verify_case(case, anchor)
            positions = {r["netname"]: r["m1"][0] for r in anchor}
            anchor_sites = np.array([positions[name] for name in self.names], dtype=int)
        self.site, self.target, self.plan = c4_assignment.initial(
            case, self.micro, self.c4, self.groups, anchor_sites
        )
        self.plan["anchored"] = anchor is not None
        self.plan["digest"] = hashlib.sha256(
            self.site.astype("<i4").tobytes() + self.target.astype("<f8").tobytes()
        ).hexdigest()
        self.job, _ = path_metrics._jobs(self.site, self.micro, self.target)
        self.t = self.target
        self.lo, self.hi = self.limits(0)
        index = {p: j for j, p in enumerate(case.c4)}
        self.home = np.array([index[tuple(v)] for v in self.site])
        self.mid = (self.site + self.micro) * 0.5
        self.tree = cKDTree(self.mid)
        count = self.tree.query_ball_point(self.mid, 152, return_length=True) - 1
        self.geo = (
            count * 2
            + self.t / 28
            + np.maximum(0, self.t - path_metrics.octile(abs(self.site - self.micro))) * 0.2
        )
        self.geo += np.where(self.hi - self.t < 3, 10, 0)
        self.marked = np.zeros(self.n, bool)
        if mode != "baseline":
            self.marked = np.isin(self.names, focus or [])
            if self.region and not self.marked.any():
                x0, y0, x1, y1 = self.region
                for pts in (self.micro, self.mid, self.site):
                    self.marked |= (
                        (x0 <= pts[:, 0])
                        & (pts[:, 0] <= x1)
                        & (y0 <= pts[:, 1])
                        & (pts[:, 1] <= y1)
                    )
                if not self.marked.any():
                    self.marked[self.tree.query([(x0 + x1) / 2, (y0 + y1) / 2])[1]] = True
        if mode == "avoid" and self.region is None:
            # A text-only request can still identify a net or a congested patch.
            i = top(self.geo + self.marked * 1e5)[0]
            x, y = self.mid[i].astype(int).tolist()
            self.region = [
                max(0, x - 48),
                max(0, y - 48),
                min(case.width, x + 48),
                min(case.height, y + 48),
            ]
            self.marked[i] = True
        self.grid = make_grid(case)
        self.gargs = (self.grid.ctypes.data, case.width // 4, case.height // 4)
        self.scratch = np.empty((16384, 5), np.int32)
        self.lib = native()
        self.near_cache = {}

    def limits(self, pad):
        lo = np.zeros(self.n)
        hi = np.minimum(2990.0, self.t + 180.0)
        for key, sigma in self.case.sigma.items():
            mask = self.groups == key
            vals = self.t[mask]
            a = max(vals.min(), vals.max() / (1 + sigma)) + pad
            lo[mask], hi[mask] = a, min(3400.0, a * (1 + sigma))
        require((0 <= lo).all() and (lo <= hi).all() and (hi <= 3400).all(), "배선 길이 범위 오류")
        return lo, hi

    def neighbors(self, indices):
        return self.tree.query(self.mid[indices], min(self.n, 6))[1].ravel().tolist()

    def nearby(self, i):
        if i not in self.near_cache:
            dist = path_metrics.octile(abs(self.c4 - self.micro[i]))
            options = np.flatnonzero((dist < self.hi[i] + 24) & (dist > 32))
            rank = np.maximum(dist[options], self.lo[i]) + 0.04 * abs(dist[options] - self.t[i])
            self.near_cache[i] = (dist, options[np.argsort(rank, kind="stable")].tolist())
        return self.near_cache[i]

    def patch(self, scores):
        hot = top(scores + self.marked * 1e6)
        core = hot[: max(1, self.k // 5)]
        return unique(
            hot[self.marked[hot]].tolist() + core.tolist() + self.neighbors(core) + hot.tolist()
        )[: self.k]

    def alternate(self):
        # Alternative sites need not be mutually compatible until the route MILP.
        patch = self.patch(self.geo)
        opened = set(self.home[patch])
        occupied = set(self.home) - opened
        alt = {}
        for i in patch:
            opts = [j for j in self.nearby(i)[1] if j not in occupied and j != self.home[i]]
            swap = next((j for j in opts if j in opened), None)
            if swap is not None:
                opts = unique([opts[0], swap] + opts)
            alt[i] = opts[:4]
        return alt

    def reassign(self, fail, extra, step):
        patch = self.patch(fail * 1e5 + extra * 2 + self.geo)
        choices, costs = {}, {}
        occupied = set(self.home) - set(self.home[patch])
        for i in patch:
            dist, opts = self.nearby(i)
            choices[i] = unique([self.home[i]] + [j for j in opts if j not in occupied][:16])
            costs[i] = {j: max(dist[j], self.lo[i]) + 2.0 + (step % 3) * 1.5 for j in choices[i]}
            # Marked nets get a soft incentive to test another C4 site.
            costs[i][self.home[i]] = (
                self.t[i] + fail[i] * 125 + extra[i] * 0.9 + self.marked[i] * 35
            )
        sites, log = c4_assignment.restricted(self.case.c4, self.home, choices, costs, 1.0, 256)
        c4_assignment.check_sites(self.case, self.c4[sites])
        log["patch"] = [self.names[i] for i in patch]
        return sites, log

    def run_pass(self, sites, order, seeds, pad, lam, exact, avoid):
        jobs = self.job.copy()
        jobs[:, :2] = self.c4[sites] // 4
        lo, hi = self.limits(pad)
        out = np.zeros((self.n, 13), np.int32)
        active = np.zeros(self.n, np.int32)
        met = np.zeros((self.n, 3))
        if avoid:
            x0, y0, x1, y1 = self.region
            mask = self.grid[1:3, 9 + y0 // 4 : 10 + y1 // 4, 9 + x0 // 4 : 10 + x1 // 4]
            mask += 1
        for i, z in zip(order, seeds):
            active[i] = self.lib.flex_wire(
                *self.gargs,
                jobs[i].ctypes.data,
                out[i].ctypes.data,
                self.scratch.ctypes.data,
                int(z),
                0,
                float(lo[i]),
                float(hi[i]),
                lam,
                0,  # fallback search has no prescribed target-cost witness
                met[i].ctypes.data,
            )
        selected = np.flatnonzero(active)
        self.lib.remove_routes(*self.gargs, self.n, out.ctypes.data, active.ctypes.data)
        if avoid:
            mask -= 1
        rows = path_metrics._pack(self.names, out)
        return [(int(i), rows[i]) for i in selected if check_route(rows[i])]

    def execute(self):
        rng = np.random.default_rng(self.seed)
        alt = self.alternate() if self.mode == "alternate" else {}
        fail = np.zeros(self.n)
        extra = np.zeros(self.n)
        blocked = np.zeros(self.n)
        pool, passes, seen = [], [], set()
        for step, (pad, lam, exact) in enumerate(SCHEDULE):
            order = rng.permutation(self.n)
            seeds = rng.integers(0, 4096, size=self.n)
            sites = self.home.copy()
            log = {}
            avoid = step in (2, 3, 4) and self.mode == "avoid"
            if step >= 2:
                if self.mode == "alternate":
                    for i, options in alt.items():
                        if len(options) > step - 2:
                            sites[i] = options[step - 2]
                if self.mode == "reassign":
                    sites, log = self.reassign(fail, extra, step)
                if self.mode in ("priority", "reassign"):
                    order = top(
                        fail * 12
                        + np.minimum(extra, 100) / 50
                        + self.marked * 4
                        + np.argsort(order) / self.n
                    )
                elif self.mode in ("fixed", "avoid"):
                    order = top(self.marked * 1e5 + self.geo + np.argsort(order) / self.n)
            rows = self.run_pass(sites, order, seeds, pad, lam, exact, avoid)
            missing = np.ones(self.n, bool)
            extra *= 0.5
            for i, r in rows:
                missing[i] = False
                extra[i] += min(150, max(0, path_metrics.cost(r) - self.target[i]))
                key = (i, path_metrics.routekey(r))
                if key not in seen:
                    pool.append((i, r))
                    seen.add(key)
            blocked += missing
            fail = fail * 0.62 + missing
            passes.append(
                dict(
                    pass_number=step + 1,
                    first=[self.names[i] for i in order[:8]],
                    blocked=int(missing.sum()),
                    avoided=avoid,
                    changed_sites=int((sites != self.home).sum()),
                    reassign=log,
                )
            )
        if pool:
            take, first_log = path_selection.solve(self.case, pool)
        else:
            take, first_log = [], {"columns": 0, "status": "no candidates"}
        available = dict(take)
        missing = [i for i in range(self.n) if i not in available]
        scores = self.geo + blocked * 13 + self.marked * 1e5
        for i, r in take:
            scores[i] += max(0, path_metrics.cost(r) - self.target[i]) * 2
        order = top(scores).tolist()
        goals = unique(missing + order)[: max(4, self.k // 6)]
        ids = unique(
            missing + [i for i in order if self.marked[i]] + goals + self.neighbors(goals) + order
        )[: self.k]
        proposals, info = congestion_repair.propose(
            self.case,
            self.grid,
            take,
            self.site,
            self.t,
            ids,
            9 * self.k,
            self.seed % 1000000,
            True,
            region=self.region if self.mode == "avoid" else None,
        )
        for i, r in proposals:
            key = (i, path_metrics.routekey(r))
            if key not in seen and check_route(r):
                pool.append((i, r))
                seen.add(key)
        if pool:
            selected, final_log = path_selection.solve(self.case, pool, take)
        else:
            selected, final_log = take, first_log
        # The first solution remains available if final reassembly fails validation.
        rejection = None
        stats = {}
        for trial in (selected, take):
            if len(trial) != self.n:
                selected = trial
                break
            try:
                stats = verify_case(self.case, [r for _, r in trial])
                selected = trial
                break
            except ValueError as err:
                rejection = str(err)
        available = dict(selected)
        routes = [r for _, r in selected]
        missing = [name for i, name in enumerate(self.names) if i not in available]
        if not stats:
            stats = dict(
                valid=False,
                objective=None,
                length=float(sum(sum(path_metrics.parts(r)[2]) for r in routes)),
                bends=int(sum(path_metrics.parts(r)[3] for r in routes)),
                checks=["미연결 전선으로 전체 검산 보류" if missing else "최종 검산 실패"],
            )
        changed = [self.names[i] for i, r in selected if r["m1"][0] != self.site[i].tolist()]
        details = dict(
            assignment=self.plan,
            passes=passes,
            first_milp=first_log,
            final_milp=final_log,
            soft_region=self.region,
            local_nets=[self.names[i] for i in ids],
            congestion=dict(
                calls=info["attempts"], candidates=info["hits"], pressure=info["pressured"]
            ),
            changed_sites=changed,
            rejected=rejection,
            seed=self.seed,
            trial_failures={self.names[i]: int(v) for i, v in enumerate(blocked) if v},
            signature=self.case.signature,
        )
        return dict(
            routes=routes,
            missing=missing,
            calls=len(SCHEDULE) * self.n + info["attempts"],
            mode=self.mode,
            focus=[self.names[i] for i in np.flatnonzero(self.marked)],
            details=details,
            **stats,
        )


def solve(problem_dir, mode="baseline", focus=None, seed=30, region=None, anchor=None):
    """Generate candidates and choose a route set. See README.md for the output contract."""
    if not __debug__:
        raise RuntimeError("배선기는 Python 최적화 옵션 -O를 사용할 수 없습니다.")
    start = time.perf_counter()
    require(mode in MODES, "배선 전략을 확인하세요.")
    require(type(seed) is int and 0 <= seed < 2**32, "시드는 32비트 음이 아닌 정수여야 합니다.")
    search = Search(load_case(problem_dir), mode, focus, seed, region, anchor)
    result = search.execute()
    result["seconds"] = time.perf_counter() - start
    return result
