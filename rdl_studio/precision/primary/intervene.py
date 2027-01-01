"""Shared physical repair for raw jobs and expert interventions.

Warm starts are paths, not just endpoints. A previously checked solution is a
feasible MILP incumbent. An incomplete trace never receives that privilege.
"""
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from routing import c4_assignment, path_metrics as pm
from routing.input_validation import load_case, require, verify_case
from routing.solver import normalize_region
from routing.solver_contract import MODES, _check_partial
from .search import Trial


def route_digest(rows):
    return sha256(json.dumps(rows, ensure_ascii=False, allow_nan=False,
                             separators=(",", ":")).encode()).hexdigest()


def assignment_digest(plan):
    return sha256(np.asarray(plan["site"], dtype="<i4").tobytes()
                  + np.asarray(plan["cost"], dtype="<f8").tobytes()).hexdigest()


def start_plan(case, anchor):
    micro = np.asarray(list(case.term.values()), dtype=np.int64)
    if anchor:
        verify_case(case, anchor)
        lookup = {r["netname"]: r for r in anchor}
        ordered = [lookup[name] for name in case.term]
        return dict(micro=micro.tolist(), site=[list(map(int, r["m1"][0])) for r in ordered],
                    cost=[pm.cost(r) for r in ordered]), "verified_routes"
    group = np.array([s.split("_")[0] for s in case.term])
    site, target, log = c4_assignment.initial(case, micro, np.asarray(case.c4), group)
    # A heuristic target is not an exact witness. Encode an integral grid
    # budget instead of interpreting a fractional target as diagonal steps.
    return dict(micro=micro.tolist(), site=site.tolist(),
                cost=(4*np.ceil(target/4)).tolist()), log["source"]


def run_repair(problem_dir, plan, board, mode="priority", focus=(), region=None,
               warm=(), *, seed=None, source="fresh_prefix", prior=None):
    started = perf_counter()
    case = load_case(problem_dir)
    require(mode in MODES and all(n in case.term for n in focus), "복구 입력 오류")
    if not isinstance(plan, dict):
        plan = json.loads(Path(plan).read_bytes())
    trial = Trial(case, plan, str(board), mode=mode, seed=seed)
    selected = set(focus)
    trial.marked[:] = [n in selected for n in trial.names]
    trial.region = normalize_region(region, case)
    rows = list(warm)
    if rows:
        verify_case(case, rows)
        by_name = {r["netname"]: r for r in rows}
        trial.incumbent = [(i, by_name[n]) for i, n in enumerate(trial.names)]
        require(all(r["m1"][0] == trial.site[i].tolist() for i,r in trial.incumbent),
                "보존 경로와 시작 단자가 다릅니다.")
    if prior:
        # Partial traces are candidates only. Validate the data contract before
        # indexing them, and never use them as a certified warm incumbent.
        _check_partial(case, prior)
        lookup = {name:i for i,name in enumerate(trial.names)}
        require(not rows and len(prior) < len(lookup)
                and len(set(r["netname"] for r in prior)) == len(prior), "부분 배선 목록 오류")
        for row in prior:
            name = row["netname"]
            require(name in lookup and tuple(row["m1"][0]) in case.c4
                    and tuple(row["m4"][-1]) == tuple(case.term[name])
                    and all(row[a][-1] == row[b][0] for a,b in zip(pm.LAYERS,pm.LAYERS[1:]))
                    and all((p != q and (p[0]==q[0] or p[1]==q[1] or abs(p[0]-q[0])==abs(p[1]-q[1])))
                            for layer in pm.LAYERS for p,q in zip(row[layer],row[layer][1:])),
                    "부분 배선의 좌표가 입력과 다릅니다.")
            compact = sum(len(row[k])-2 for k in pm.LAYERS) <= 1
            if compact and (mode in ("reassign","alternate") or
                            trial.site[lookup[name]].tolist() == row["m1"][0]):
                trial.incumbent.append((lookup[name], row))
    if trial.region:
        a,b,x,y = trial.region
        if not selected:
            for points in (trial.micro, trial.mid, trial.site):
                trial.marked |= ((points[:,0] >= a) & (points[:,1] >= b)
                                 & (points[:,0] <= x) & (points[:,1] <= y))
            if not trial.marked.any():
                trial.marked[int(trial.tree.query([(a+x)/2, (b+y)/2])[1])] = True
    if mode == "avoid" and trial.region is None:
        i = int(np.argmax(trial.marked*1e5 + trial.geo))
        x,y = map(int, trial.mid[i])
        trial.region = [max(0,x-48), max(0,y-48), min(case.width,x+48), min(case.height,y+48)]
    if mode == "baseline":
        trial.marked[:] = False
        focus = ()
    result = trial.execute()
    result.update(focus=list(focus), seconds=perf_counter() - started)
    details = result["details"]
    details.pop("arm", None)
    details.update(engine="precision_repair", incumbent_paths=len(rows),
                   partial_candidates=len(trial.incumbent) if prior else 0, starting_route_sha=route_digest(rows if prior is None else prior),
                   assignment=dict(source=source, digest=assignment_digest(plan), anchored=bool(rows)))
    if not result["valid"]:
        details["resume_plan"] = {key:plan[key] for key in ("micro","site","cost")}
    if rows:
        details["retained_paths"] = sum(by_name[r["netname"]] == r for r in result["routes"])
    return result


def solve(problem_dir, mode="priority", focus=None, seed=30, region=None, anchor=None,
          resume_plan=None, partial=None):
    case = load_case(problem_dir)
    if resume_plan is None:
        plan, source = start_plan(case, anchor)
    else:
        require(not anchor, "완성 경로와 미완성 배정을 함께 입력할 수 없습니다.")
        plan, source = resume_plan, "resumed_plan"
    return run_repair(problem_dir, plan, case.signature, mode, focus or (), region,
                      anchor or (), seed=seed, source=source, prior=partial)

