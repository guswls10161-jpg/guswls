"""CPU-side V20 proof search, with unchanged V17 certificate format and verifier."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter as clock

import numpy as np
from .rules import Policy

HOME = Path(__file__).resolve().parents[1]
SOLVER = HOME / "bounds"
sys.path.insert(0, str(SOLVER))
import certify as cert
import proof15 as exact
from steering import BranchGuide

if not __debug__:
    raise RuntimeError("Integer proof checks require Python assertions")
if any(Path(module.__file__).resolve().parent != SOLVER for module in (cert, exact)):
    raise ImportError("V17 proof modules required")

BASE_CUTS, HALF = exact.cuts, exact.half
S = exact.S
COUNT = exact.COUNT
TRACE_KEYS = ("proof_lp children cuts guided_branches guided_contests changed_branches "
              "proof_fallbacks fallback_lp fallback_children cut_rounds changed_rounds "
              "changed_cuts cut_candidates basis_rows parity_rows cut_stops pool_rounds "
              "branch_program_splits branch_program_changes").split()


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


class Guide(BranchGuide):
    """Rank eligible physical rows, then delegate both children to V17."""

    def __init__(self, z, A, payload, session):
        super().__init__(z, A, payload)
        self.session = session
        self.cap = session.rule.cap
        self.log.update(cap=self.cap, branch_program=session.policy["branch"])

    def choose(self, ids, quality, x):
        tic = clock()
        eligible = int(np.count_nonzero(quality * (1 + self.cap) >= quality[0]))
        base = int(ids[0] + self.n)
        if eligible < 2:
            self.session.branch_s += clock() - tic
            return 0, ((base, 1, 0, 1.), None)
        A = self.rows[ids[:eligible] + self.n]
        x = np.asarray(x)
        w = np.clip(np.minimum(x, 1-x), 0, .5)
        mass = np.maximum(A @ w, 1e-12)
        occ = A @ x
        risk = (A @ (w * self.risk)) / mass
        data = dict(q=quality[:eligible]/quality[0], f=2*abs(occ - np.rint(occ)),
                    m=1-np.exp(-mass), d=1-np.exp(-.25*(A @ (w > 1e-7))),
                    g=risk, l=(A @ (w*self.long))/mass, a=(A @ (w*self.thin))/mass,
                    p=1-np.exp(-2*mass*risk))
        raw = self.session.rule.branch(data)
        score = data["q"] * (1 + self.cap * (.5 + .5*np.tanh(raw)))
        pick = int(np.argmax(score))
        self.session.branch_s += clock() - tic
        trace = dict(rows=(ids[:eligible]+self.n).tolist(), raw=raw.tolist(),
                     features={k: v.tolist() for k, v in data.items()})
        return pick, ((base, eligible, pick, float(data["q"][pick])), trace)

    def record(self, chosen, decision, counts):
        base, trace = decision
        super().record(chosen, base, counts)
        counts["branch_program_splits"] += 1
        counts["branch_program_changes"] += int(base[0] != chosen)
        if trace is not None:
            self.log["decisions"][-1].update(trace)


class Progress:
    def __init__(self):
        self.initial = self.last = None
        self.stalled = 0
        self.k = 0

    def advance(self, gap):
        if self.initial is None:
            self.initial = max(1e-6, gap)
        elif self.last-gap < max(1e-6, .0001*self.initial):
            self.stalled += 1
        else:
            self.stalled = 0
        self.last = gap


class Session:
    def __init__(self, folder, policy):
        self.folder = Path(folder).resolve()
        self.policy = policy
        self.rule = Policy.from_json(policy)
        self.cut_s = self.branch_s = 0.
        self.events = []
        self.summary = {}
        self.pool = None
        self.target = None

    def guide(self, z, A, payload):
        return (Guide(z, A, payload, self) if self.rule.branch is not None
                else BranchGuide(z, A, payload))

    def rank(self, lp, candidates, progress, stage, limit):
        """Candidates are complete (word, integer coefficients, integer limit) tuples."""
        if not candidates:
            return []
        x = np.asarray(lp.getSolution().col_value)
        rows = np.stack([row for _, row, _ in candidates])
        rhs = np.asarray([b for _, _, b in candidates])
        viol = rows @ x - rhs
        norms = np.sqrt(np.maximum(1, np.einsum("ij,ij->i", rows, rows)))
        efficacy = viol/norms
        ctr = len(candidates)
        den = np.array([word[0] for word, _, _ in candidates])
        terms = np.array([len(word[1]) for word, _, _ in candidates])
        features = dict(e=efficacy/max(1e-12, efficacy.max()), v=np.minimum(1., viol),
                        s=1/np.sqrt(np.maximum(1, np.count_nonzero(rows, axis=1))),
                        d=2./den, t=1/np.sqrt(terms),
                        r=np.full(ctr, min(1., progress.k/self.rule.rounds)),
                        g=np.full(ctr, np.clip(progress.last/progress.initial, 0., 1.)),
                        f=np.full(ctr, np.mean((x > 1e-6) & (x < 1-1e-6))))
        raw = self.rule.cut(features)
        score = .4*features["e"] + np.tanh(raw)
        # A bounded confidence gate controls the size of the retained subset.
        amount = min(ctr, max(1, math.ceil(limit*(.80 + .20*np.tanh(raw.mean())))))
        chosen = np.argsort(-score, kind="stable")[:amount]
        ref = np.argsort(-features["e"], kind="stable")[:amount]
        changed = not np.array_equal(chosen, ref)
        diff = len(set(chosen)-set(ref))
        COUNT["cut_rounds"] += 1
        COUNT["cut_candidates"] += ctr
        COUNT["changed_rounds"] += int(changed)
        COUNT["changed_cuts"] += diff
        COUNT["pool_rounds"] += int(stage.startswith("pool"))
        COUNT["parity_rows" if stage.endswith("parity") else "basis_rows"] += amount
        got = [candidates[i] for i in chosen]
        self.events.append(dict(stage=stage, k=progress.k, limit=limit,
                                stalled=progress.stalled, gap=progress.last,
                                features={k: a.tolist() for k, a in features.items()},
                                raw=raw.tolist(), selected=chosen.tolist(),
                                efficacy_only=ref.tolist(), changed=diff,
                                batch_sha256=digest([word for word, _, _ in got])))
        return got

    def separate(self, lp, A, rhs, nets, n, progress, gap, pool=False):
        tic = clock()
        r = self.rule
        progress.advance(gap)
        k = progress.k
        if k >= r.rounds or progress.stalled >= r.patience:
            COUNT["cut_stops"] += 1
            self.cut_s += clock() - tic
            return []
        # Sparse basis cuts first. One short parity batch after each group of
        # basis rounds. The pool starts with parity and uses the same scorer.
        parity = pool or (k+1) % (1+r.switch) == 0
        prefix = "pool_" if pool else "first_"
        got = []
        if parity:
            limit = r.limit if pool else min(3, r.limit)
            candidates = HALF(lp, A, rhs, nets, n, limit=limit+4,
                              tries=12 if pool else 5, rnd=251+k*13)
            got = self.rank(lp, candidates, progress, prefix+"parity", limit)
        if not got:
            candidates = BASE_CUTS(lp, A, rhs, r.limit+4, r.scan)
            if not candidates:
                candidates = BASE_CUTS(lp, A, rhs, r.limit+4, max(90, 3*r.scan))
            got = self.rank(lp, candidates, progress, prefix+"basis", r.limit)
        self.cut_s += clock() - tic
        progress.k += 1
        return got

    def pool_cuts(self, h, A, rhs, nets, n, limit=14, tries=12, rnd=251):
        # V17 restarts each pool, including the fallback, with seed 251.
        if rnd == 251:
            self.pool = Progress()
        if self.target is None:
            self.target = cert.upper(*cert.get(self.folder/"target.json")["pair"])
        return self.separate(h, A, rhs, nets, n, self.pool,
                             self.target/exact.T - h.getObjectiveValue(), pool=True)

    def search(self, z, iters=40, budget=0, verbose=False):
        d = z.d
        A, rhs = exact.base(z)
        if len(np.unique(z.i)) < d.n:
            return dict(empty=True), z.ub*exact.K
        h = exact.plainLP(A, rhs, d.n, z.x/S)
        cg = []
        progress = Progress()
        goal = exact.threshold(z.ub)
        for k in range(iters+1):
            y, bad = exact.run(h)
            gap = z.ub/exact.T - h.getObjectiveValue()
            if bad or k >= iters or gap < 1e-6:
                break
            got = self.separate(h, A, rhs, z.i, d.n, progress, gap)
            if not got:
                break
            A, rhs = exact.push(h, A, rhs, got)
            cg.append([word for word, _, _ in got])
        p = exact.price14(y, d.n)
        lb = exact.duel(z, A, rhs, p)
        x = np.asarray(h.getSolution().col_value)
        tree = dict(cg=cg, p=exact.encode(p), v=lb,
                    frac=int(np.count_nonzero((x > .00001) & (x < .99999))))
        if budget and lb < goal and not bad:
            tree, lb = exact.solve_tree(h, z, A, rhs, tree, p, lb, goal, budget)
        return tree, lb

    def commit(self):
        totals = Counter()
        for k in cert.todo(self.folder):
            for rec in cert.get(self.folder/"proof"/f"{k}.z")["trace"]:
                totals.update(rec["counts"])
        if totals["cut_rounds"] != len(self.events):
            raise RuntimeError("Inconsistent telemetry or reused proof")
        self.summary = {key: totals[key] for key in TRACE_KEYS}
        self.summary.update(board=self.folder.name, policy=self.policy,
                            cut_s=self.cut_s, branch_s=self.branch_s,
                            open=cert.unclosed(self.folder), events=self.events)
        dest = (self.folder/"cuts20.json").resolve()
        if dest.parent != self.folder or dest.exists():
            raise FileExistsError(dest)
        tmp = dest.with_name(f"cuts20.{os.getpid()}.tmp")
        with tmp.open("x", encoding="utf-8") as out:
            json.dump(self.summary, out, allow_nan=False, separators=(",", ":"))
        tmp.replace(dest)


@contextmanager
def online(folder, policy):
    """Call within one isolated, single-threaded proof worker per board."""
    session = Session(folder, policy)
    if not session.folder.is_relative_to(HOME):
        raise ValueError("All proof output must remain in V20")
    old = exact.search, cert.half, cert.cuts, cert.BranchGuide
    try:
        if session.rule.cut is not None:
            exact.search = session.search
            cert.half = session.pool_cuts
            # pool_cuts has already tried the basis backup, or chose to stop.
            cert.cuts = lambda *args, **kwargs: []
        if session.rule.branch is not None:
            cert.BranchGuide = session.guide
        yield session
        session.commit()
    finally:
        exact.search, cert.half, cert.cuts, cert.BranchGuide = old


@lru_cache(maxsize=2)
def _region(folder, key, k):
    """Cache input geometry only. No LP basis, cuts or proof imported from disk."""
    d, c, geo = cert.init(folder)
    if not 0 <= k < len(c["leaves"]) or c["leaves"][k]["bound"] >= c["ub"]:
        raise ValueError(f"Inactive training region {k}")
    z = exact.instance(d, c, k, geo)
    if len(np.unique(z.i)) != d.n:
        raise ValueError("Training region has no complete endpoint assignment")
    A, rhs = exact.base(z)
    return z, A, rhs


def _branch_credit(root, initial, goal):
    """Fraction of gap closed by both children at each visited split."""
    rewards = []

    def visit(node, parent):
        bound = max(parent, node.get("v", parent))
        if "row" in node:
            child = [node[t] for t in ("no", "yes")]
            gains = [max(0., min(1., (t.get("v", bound)-bound)/max(1, goal-bound)))
                     for t in child]
            rewards.append(.6*min(gains) + .2*sum(gains))
            for t in child:
                visit(t, bound)

    visit(root, initial)
    return sum(rewards) / max(1, len(rewards))


def probe(folder, policy, k=0, rounds=6, children=6):
    """Short training rollout. Never writes. V17 control uses the same rollout caps."""
    tic = clock()
    session = Session(folder, policy)
    folder = session.folder
    if (type(rounds) is not int or not 0 <= rounds <= 45
            or type(children) is not int or not 0 <= children <= 750 or children % 2):
        raise ValueError("Invalid training budget")
    payload = (folder/"guide.json").read_bytes()
    key = tuple(hashlib.sha256((folder/name).read_bytes()).digest()
                for name in ("partition.z", "target.json"))
    z, A, rhs = _region(folder, key, k)
    n, goal = z.d.n, exact.threshold(z.ub)
    root = A, rhs
    start = clock()
    COUNT.clear()
    lp = exact.plainLP(A, rhs, n, z.x/S)
    progress = Progress()
    cg = []
    iterations = 0
    for j in range(rounds+1):
        y, bad = exact.run(lp)
        iterations += int(lp.getInfo().simplex_iteration_count)
        if j == 0:
            initial = exact.duel(z, A, rhs, exact.price14(y, n))
        gap = z.ub/exact.T - lp.getObjectiveValue()
        if bad or gap < 1e-6 or j == rounds:
            break
        if session.rule.cut is not None:
            got = session.separate(lp, A, rhs, z.i, n, progress, gap)
        else:
            got = BASE_CUTS(lp, A, rhs, 10, 60) or BASE_CUTS(lp, A, rhs, 10, 500)
        if not got:
            break
        A, rhs = exact.push(lp, A, rhs, got)
        cg.append([word for word, _, _ in got])
    p = exact.price14(y, n)
    bound = cut_bound = exact.duel(z, A, rhs, p)
    tree = dict(cg=cg, p=exact.encode(p), v=bound)
    credit = 0.
    if children and bound < goal and not bad:
        guide = session.guide(z, A, payload)
        tree, bound = exact.solve_tree(lp, z, A, rhs, tree, p, bound, goal, children, guide=guide)
        credit = _branch_credit(tree["bb"], cut_bound, goal)
    stop = clock()
    # Check the actual integer rows and signed dual (including every split).
    B, limits = exact.verifycuts(z, cg, root)
    assert not (B != A[len(root[1]):]).nnz
    assert np.array_equal(limits, rhs[len(root[1]):])
    value = exact.branchcheck(z, A, rhs, tree.get("bb", tree),
                              np.zeros(len(rhs)-n, np.int64), cut_bound, [])
    assert min(goal, value) == min(goal, bound)
    initial_gap = max(0, goal-initial)
    pending = max(0, goal-bound)
    rel = min(1., pending / max(1, initial_gap))
    # Deterministic until the caller optionally includes a capped time penalty.
    work = ((COUNT["proof_lp"]-1) + .04*COUNT["cuts"])/max(1, rounds+children)
    loss = .01 + rel + .12*int(pending > 0) + .08*work + .15*(1-credit)*int(pending > 0)
    return dict(board=folder.name, k=k, loss=loss, closed=bound >= goal,
                gap=pending/S, initial_gap=initial_gap/S, residual=rel,
                cut_gap=max(0, goal-cut_bound)/S, bound=bound, threshold=goal,
                branch_credit=credit, work=work, setup_s=start-tic,
                seconds=stop-start, check_s=clock()-stop, root_iterations=iterations,
                cut_s=session.cut_s, branch_s=session.branch_s, rounds=len(cg),
                **{key: COUNT[key] for key in TRACE_KEYS})


def replay(folder):
    """Check recorded candidate scores and executed branch choices without solving LPs."""
    folder = Path(folder).resolve()
    summary = cert.get(folder/"cuts20.json")
    assert folder.name == summary["board"]
    if (folder/"policy.json").is_file():
        assert cert.get(folder/"policy.json") == summary["policy"]
    guide_hash = hashlib.sha256((folder/"guide.json").read_bytes()).hexdigest()
    rule = Policy.from_json(summary["policy"])
    seen = Counter()
    for event in summary["events"]:
        features = {key: np.asarray(v) for key, v in event["features"].items()}
        raw = rule.cut(features)
        np.testing.assert_array_equal(raw, event["raw"])
        assert set(features) == set("evsdtrgf")
        assert all(a.shape == raw.shape and np.all((a >= 0.) & (a <= 1.))
                   for a in features.values())
        assert event["stage"] in ("first_basis", "first_parity", "pool_basis", "pool_parity")
        limit = min(3, rule.limit) if event["stage"] == "first_parity" else rule.limit
        assert event["limit"] == limit
        size = min(len(raw), max(1, math.ceil(limit*(.80+.20*np.tanh(np.mean(raw))))))
        score = .4*features["e"] + np.tanh(raw)
        picked = np.argsort(-score, kind="stable")[:size].tolist()
        control = np.argsort(-features["e"], kind="stable")[:size].tolist()
        assert (picked, control) == (event["selected"], event["efficacy_only"])
        assert len(set(picked)-set(control)) == event["changed"]
        seen["changed_rounds"] += int(picked != control)
        seen["cut_candidates"] += len(raw)
        seen["cut_rounds"] += 1
        seen["changed_cuts"] += event["changed"]
        seen["pool_rounds"] += int(event["stage"].startswith("pool"))
        seen["parity_rows" if event["stage"].endswith("parity") else "basis_rows"] += size
    archived = folder/"abandoned"/"proof"
    proof = archived if archived.is_dir() else folder/"proof"
    totals = Counter()
    for k in cert.todo(folder):
        record = cert.get(proof/f"{k}.z")
        assert k == record["k"]
        for trace in record["trace"]:
            totals.update(trace["counts"])
            if rule.branch is None or "steering" not in trace:
                continue
            steering = trace["steering"]
            assert guide_hash == steering["guide_sha256"]
            assert rule.cap == steering["cap"]
            assert summary["policy"]["branch"] == steering["branch_program"]
            for row in steering["decisions"]:
                changed = int(row["math_row"] != row["actual_row"])
                if row["eligible"] == 1:
                    assert not changed and row["original_rank"] == 1 and "raw" not in row
                else:
                    data = {key: np.asarray(v) for key, v in row["features"].items()}
                    raw = rule.branch(data)
                    np.testing.assert_array_equal(row["raw"], raw)
                    assert set(data) == set("qfmdglap")
                    assert len(raw) == len(set(row["rows"])) == row["eligible"]
                    assert row["rows"][0] == row["math_row"]
                    assert data["q"][0] == 1 and (data["q"]*(1+rule.cap) >= 1-1e-12).all()
                    score = data["q"]*(1 + rule.cap*(.5+.5*np.tanh(raw)))
                    rank = int(np.argmax(score))
                    assert (row["actual_row"], row["original_rank"], row["relative_math_score"]) == (
                        row["rows"][rank], rank+1, data["q"][rank])
                seen["branch_program_splits"] += 1
                seen["branch_program_changes"] += changed
    assert all(summary[key] == totals[key] for key in TRACE_KEYS)
    keys = ("cut_rounds changed_rounds changed_cuts cut_candidates pool_rounds basis_rows "
            "parity_rows branch_program_splits branch_program_changes").split()
    assert all(summary[key] == seen[key] for key in keys)
    if rule.cut is not None:
        assert seen["basis_rows"] + seen["parity_rows"] == totals["cuts"]
    return {key: seen[key] for key in keys}
