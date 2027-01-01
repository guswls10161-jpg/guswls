"""Optional destructive-input tests run entirely in memory against a fresh job.

Run with the Studio Python interpreter, -s -B -m precision.primary.stress JOB.
No candidate written by these synthetic branch fixtures reaches the API or DB.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import routing

from . import decide, route
from .selection import METHODS, choose
from .search import Trial, _columns, _checked
from .reserve import feedback


def reject(action, error, message):
    try:
        action()
    except error:
        return
    raise AssertionError(message)


def check(job):
    raw = job / "public" / "raw"
    [path] = sorted(p for p in raw.iterdir() if p.is_dir())
    b = path.name
    problem = job / "data/ASK_competition" / b.split("_")[0] / ("instance_" + b) / "problem"
    assert {f.name for f in problem.iterdir()} == {
        "C4_candidate.csv", "micro_bump.csv", f"input_{b}.yaml"
    }
    plan = json.loads((path / "plan_0.json").read_bytes())
    receipt = json.loads((path / "receipt.json").read_bytes())
    assert receipt["hashes"]["plan_0.json"] == sha256((path / "plan_0.json").read_bytes()).hexdigest()
    for f in problem.iterdir():
        assert receipt["raw_inputs"][f.name] == sha256(f.read_bytes()).hexdigest()

    decision = decide(problem)
    reject(lambda: decide(problem, require_qwen=True), RuntimeError, "GPU required but ignored")
    changed = dict(decision, arm="B" if decision["arm"] == "A" else "A")
    reject(lambda: route(problem, plan, b, changed), ValueError, "tampered decision accepted")
    wrong = dict(plan, site=[plan["site"][0]] * len(plan["site"]))
    reject(lambda: route(problem, wrong, b, decision), ValueError, "duplicate C4 accepted")
    branches = []
    for pos, arm in enumerate(METHODS):
        # Test dispatch under controlled scores only. Not a learned-policy metric.
        fixture = np.eye(3)[pos].tolist()
        mock = dict(
            decision, graph=fixture, arm=arm, mode=METHODS[arm],
            combined=choose(fixture)[1], policy="branch coverage fixture",
        )
        candidate = route(problem, plan, b, mock)
        routing.validate_result(problem, candidate, mode=METHODS[arm])
        assert candidate["valid"]
        branches.append(dict(
            arm=arm, calls=candidate["calls"], cost=candidate["objective"],
            hits=candidate["details"]["congestion"]["hits"],
        ))
    assert len({r["calls"] for r in branches}) == 1

    trial = Trial(routing.load_case(problem), plan, b, decision)
    cols, warm, _, _ = trial.passes()
    take, _, _ = _checked(trial.case, cols, warm)
    assert len(take) == trial.n
    # Exercise the reserve through a fresh missing-wire case, with every path
    # for net 0 removed. Recovering it now requires new native calls.
    partial = [(i, r) for i, r in take if i != 0]
    remaining = [(i, r) for i, r in cols if i != 0]
    recovered, evidence = feedback(trial, remaining, partial)
    enriched = list(_columns([remaining, recovered]))
    found, _, audit = _checked(trial.case, enriched, partial)
    assert audit and audit["valid"] and len(found) == trial.n
    assert evidence["calls"] == 10 * min(96, trial.n)
    return dict(
        test="branch coverage and missing-wire injection only",
        board=b, arms=branches, rejected=["missing_qwen", "arm", "c4"],
        recovered=len(found), reserve_calls=evidence["calls"],
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("This check requires Python without -O.")
    parser = argparse.ArgumentParser()
    parser.add_argument("job", type=Path, help="a fresh small_1 proof job")
    print(json.dumps(check(parser.parse_args().job), indent=2))

