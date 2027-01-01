"""Check a finished nine-board run without calling a solver or a neural model.

Run from the Studio root:
    python -B -m precision.audit_cli --jobs PATH --inputs ASK_competition --report OUT.json

The verifier replays the generated certificates in isolated Python processes.
Only after every input, route, lower bound, and receipt passes does it open the
organizer's nine summary.json files. It never needs any reference route, C4
table, historical proof, or predetermined target score.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

import routing


WEIGHTS = {"small": Fraction(2, 30), "medium": Fraction(3, 30), "large": Fraction(5, 30)}
BOARDS = tuple(f"{size}_{i}" for size in WEIGHTS for i in (1, 2, 3))
PROOF_SCALE = 10**11
WORKER = Path(__file__).resolve().parent / "kernel" / "worker.py"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "Duplicate JSON key")
    return obj


def read(path, *, decimal=False):
    require(path.is_file() and not path.is_symlink(), f"Missing or linked file: {path}")
    return json.loads(
        path.read_bytes(), object_pairs_hook=unique,
        parse_float=Decimal if decimal else float,
    )


def sha(path):
    require(path.is_file() and not path.is_symlink(), f"Missing or linked file: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(obj, *, sort=False):
    raw = json.dumps(obj, sort_keys=sort, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def instance(base, board):
    return base / board.split("_")[0] / f"instance_{board}"


def input_hashes(path, board):
    return {n: sha(path / n) for n in (f"input_{board}.yaml", "micro_bump.csv", "C4_candidate.csv")}


def measure(routes):
    """Count changes of direction within a layer. No floating point summation."""
    axial = diagonal = bends = 0
    for route in routes:
        for layer in ("m1", "m2", "m3", "m4"):
            prev = None
            points = route[layer]
            for (x, y), (u, v) in zip(points, points[1:]):
                require(all(i == int(i) and i % 4 == 0 for i in (x, y, u, v)), "Off-grid point")
                dx, dy = int(u - x), int(v - y)
                step = max(abs(dx), abs(dy))
                require(step and (not dx*dy or abs(dx) == abs(dy)), "Invalid segment")
                direction = dx // step, dy // step
                bends += int(prev is not None and direction != prev)
                prev = direction
                if dx and dy:
                    diagonal += step
                else:
                    axial += step
    return [axial + 25 * bends, diagonal], bends


def ticks(pair):
    # Rounded to 0.0001 um, using 2*sqrt(2)*b for exact half-unit comparisons.
    a, b = pair
    return 10000*a + (math.isqrt(8*(10000*b)**2) + 1)//2


def highest_cheaper_tick(pair):
    """Upper envelope of ALL strictly cheaper grid costs, independent of kernel threshold().

    Each feasible cost is n + q*sqrt(32), n,q nonnegative integers. For every
    possible q take the greatest n strictly below the witness, then round the
    resulting cost DOWN in proof units. A strictly larger integer lower bound
    rules out this entire superset of feasible alternatives.
    """
    a, b = pair
    require(type(a) is int and type(b) is int and a >= 0 and b >= 0 and b % 4 == 0, "Bad cost pair")
    q0 = b // 4
    ceiling = a + 6*q0
    best = -1
    for q in range(math.isqrt(ceiling**2 // 32) + 1):
        k = q0 - q
        t = math.isqrt(32*k*k)
        n = a + (t if k > 0 else -t-1)
        if n >= 0:
            best = max(best, n*PROOF_SCALE + math.isqrt(32*(q*PROOF_SCALE)**2))
    return best


def verify_packet(base, board, inputs):
    """Bind the original primal and proof before mathematical replay."""
    require(not any((base.parent / name).exists() for name in
                    ("recovery", "recovery.json", "repair.json", "raw_failure.json")),
            "Recovery and interrupted jobs are ineligible for global certification")
    raw, fixed = base / "raw" / board, base / "fixed" / board
    receipt = read(raw / "receipt.json")
    require(receipt["board"] == board and receipt["raw_inputs"] == inputs, "Wrong input receipt")
    expected = {"prefix.json", "plan_0.json", "route.json", "partition.z", "physical.json"}
    require(set(receipt["hashes"]) == expected, "Missing primal evidence")
    for name in expected:
        require(sha(raw / name) == receipt["hashes"][name], f"Primal mismatch: {name}")
        if name != "physical.json":
            require(sha(fixed / name) == receipt["hashes"][name], f"Proof input mismatch: {name}")
    audit, metric, replay, prefix, physical, gen, plan = (
        read(fixed / name) for name in ("audit.json", "metric.json", "replay.json",
        "prefix.json", "physical.json", "generate.json", "plan_0.json")
    )
    require(replay["sigma_eps"] == receipt["sigma_eps"] == "1/1000000000", "Wrong ratio tolerance")
    require(replay["metric_sha"] == sha(fixed / "metric.json"), "Metric digest mismatch")
    require(metric["audit_sha"] == sha(fixed / "audit.json"), "Audit digest mismatch")
    require(metric["route_sha"] == physical["route_sha"] == sha(fixed / "route.json"), "Route digest mismatch")
    require(prefix == receipt["plan"] and prefix["b"] == audit["b"] == board, "Wrong board")
    require(not prefix.get("restricted") and not plan.get("restricted_only") and
            prefix["arm"] == "raw", "Restricted assignment presented as a full problem")
    require(receipt["calls"] == physical["wire_calls"], "Physical call count mismatch")
    require(all(x["board"] == board for x in (metric, replay, physical, gen, plan)), "Board mismatch")
    require(all(x["arm"] == "fixed" for x in (metric, replay, physical, gen)), "Wrong proof arm")
    require(physical["valid"] and physical["strict"] and physical["seed"] == 151, "Invalid primal")
    require(gen["math_branch"] and not gen["open"] and not metric["guided"], "Incomplete proof search")
    policy = read(WORKER.parent / "cut_rules.json")[board[-1]]
    require(read(fixed / "policy.json") == read(fixed / "cuts20.json")["policy"] == policy,
            "Cut policy differs from the pinned mathematical arm")
    require(prefix["plan_sha"] == hashlib.sha256(json.dumps([plan["site"], plan["cost"]]).encode()).hexdigest(),
            "Endpoint plan mismatch")
    result = replay["result"]
    evidence = result["evidence"]
    expected |= {"guide.json", "policy.json", "cuts20.json", "audit.json", "generate.json",
                 "target.json", "details.json"}
    for d, g in [("", gen)] + ([("abandoned/", gen["abandoned"])] if "abandoned" in gen else []):
        active = g["active"]
        require(len(set(active)) == len(active) and all(type(k) is int and k >= 0 for k in active),
                "Invalid active region list")
        files = {f"proof/{k}.z" for k in active}
        actual = {"proof/" + p.name for p in (fixed / d / "proof").glob("*.z")}
        require(actual == files, "Missing or unexpected proof region")
        expected.update(d + name for name in files)
        if (fixed / d / "union.z").exists():
            expected.add(d + "union.z")
    if (fixed / "bind.json").exists():
        expected.add("bind.json")
    require(set(evidence) == expected, "Incomplete proof evidence list")
    for name in expected:
        require((fixed / name).resolve().is_relative_to(fixed.resolve()), "Redirected evidence")
        require(evidence[name] == sha(fixed / name), f"Proof digest mismatch: {name}")
    require(result["full"] is True and audit["full"] is True and metric["full"] is True, "Partial proof")
    require(audit["unresolved"] == [] and result["counts"] == audit["counts"], "Unresolved proof")
    require(audit["raw_lb"] >= audit["threshold"], "Open lower bound")
    witness = audit["witness"]
    require(witness == physical["witness"], "Physical witness mismatch")
    require(result["objective"] == metric["objective"] == witness["objective"], "Proof cost mismatch")
    a, q = witness["objective_n"], witness["objective_q"]
    require(read(fixed / "target.json")["pair"] == [a, q], "Cost target mismatch")
    pair = [a, 4*q]
    return pair, audit, metric, prefix, physical


def replay_worker(job, board):
    env = {k: v for k, v in os.environ.items() if k.upper() in (
        "PATH", "SYSTEMROOT", "TEMP", "TMP", "WINDIR", "USERPROFILE", "LOCALAPPDATA", "APPDATA"
    )}
    env.update(PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONNOUSERSITE="1")
    start = time.perf_counter()
    p = subprocess.run([sys.executable, "-B", "-s", "-X", "utf8", str(WORKER), "replay",
                        str(job), board], cwd=job, env=env, capture_output=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    require(p.returncode == 0, "Certificate replay failed: " + (p.stdout + p.stderr)[-1400:].decode("utf-8", "replace"))
    return time.perf_counter() - start


def audited_route(problem, doc):
    require(doc["valid"] is True and not doc.get("missing"), "Incomplete candidate")
    checks = routing.audit(problem, doc["routes"])
    pair, bends = measure(doc["routes"])
    require(checks["valid"] and checks["bends"] == bends, "Candidate failed physical audit")
    require(pair == checks["objective_pair"] == doc["objective_pair"], "Wrong objective pair")
    require(abs(doc["objective"] - checks["objective"]) < 1e-6, "Wrong candidate cost")
    return pair


def verify_primary(job, board, hashes, primary, require_qwen):
    """Check the historical two-arm receipt without importing a model."""
    details = primary["details"]
    decision = details["decision"]
    expected = hashlib.sha256(b"".join(bytes.fromhex(v) for v in hashes.values())).hexdigest()
    require(decision["input_sha256"] == expected, "AI decision is from a different input")
    plan = read(job / "public" / "raw" / board / "plan_0.json")
    packed = b"".join(struct.pack("<ii", x, y) for x, y in plan["site"])
    packed += b"".join(struct.pack("<d", cost) for cost in plan["cost"])
    assignment = details["assignment"]
    require(assignment["source"] == "fresh_prefix" and
            assignment["digest"] == hashlib.sha256(packed).hexdigest(), "Wrong AI starting plan")
    require(decision["graph_models"] == 5 and len(bytes.fromhex(decision["graph_sha256"])) == 32,
            "GraphSAGE digest missing")
    has_qwen = decision["qwen"] is not None
    require(has_qwen or not require_qwen, "Expected Qwen inference")
    if has_qwen:
        require(decision["prompt_orders"] == ["ABC", "BCA", "CAB"] and
                len(bytes.fromhex(decision["qwen_sha256"])) == 32, "Incomplete Qwen evidence")
    combined = [0.0, 0.0, 0.0]
    for name in (("graph", "qwen") if has_qwen else ("graph",)):
        v = decision[name]
        require(len(v) == 3 and all(map(math.isfinite, v)), "Invalid policy logits")
        mean = sum(v)/3
        dev = max(1e-10, math.sqrt(sum((x - mean)**2 for x in v)/3))
        combined = [a + (x - mean)/dev for a, x in zip(combined, v)]
    require(len(decision["combined"]) == 3 and
            all(abs(x-y) < 1e-8 for x, y in zip(combined, decision["combined"])), "Wrong combined logits")
    pick = max(range(3), key=combined.__getitem__)
    require("ABC"[pick] == decision["arm"] == details["arm"] and decision["sw"] == "on" and
            ("fixed", "alternate", "reassign")[pick] == decision["mode"] == primary["mode"],
            "AI arm or congestion switch mismatch")
    return dict(primary_arm=decision["arm"], graph_sha256=decision["graph_sha256"],
                qwen_sha256=decision["qwen_sha256"], qwen_used=has_qwen, strategy_sha256=digest(decision))


def verify_selection(job, board, hashes, final, pair, prefix, physical, require_qwen=False):
    """Verify both generations of receipts without synthesizing an unused arm."""
    details = final["details"]
    problem = instance(job / "data" / "ASK_competition", board) / "problem"
    require(details["failures"] == [] and details["assignment"]["source"] == "fresh_prefix" and
            details["assignment"]["digest"] == prefix["plan_sha"], "Unexpected fallback or assignment")
    math_route = read(job / "public" / "fixed" / board / "route.json")
    require(audited_route(problem, final) == pair, "Final candidate is not the certified cost")
    require(abs(details["mathematical"] - final["objective"]) < 1.e-6, "Wrong mathematical cost")
    if details.get("pipeline") == "verification_recovery":
        require(not require_qwen, "--require-qwen applies only to legacy two-arm jobs")
        require("primary" not in details and "decision" not in details and
                not (job / "primary.json").exists() and not (job / "decision.json").exists(),
                "Unexpected legacy strategy in a strict run")
        require(details["chosen"] == "mathematical" and final["routes"] == math_route,
                "Final route differs from the mathematical witness")
        require(final["calls"] == physical["wire_calls"], "Wrong total wire calls")
        require(set(details["timings"]) == {"raw", "prove", "replay"},
                "Unexpected execution stage in a strict run")
        return dict(pipeline="verification_recovery", chosen="mathematical")

    # A missing pipeline marker alone cannot downgrade a new receipt. Both
    # original strategy files and their bindings must be present and valid.
    require("pipeline" not in details, "Unknown solver receipt format")
    primary = read(job / "primary.json")
    strategy = verify_primary(job, board, hashes, primary, require_qwen)
    require(details["decision"] == primary["details"]["decision"] == read(job / "decision.json"),
            "Reported strategy differs from the precommitted one")
    require(final["calls"] == primary["calls"] + physical["wire_calls"], "Wrong total wire calls")
    first = audited_route(problem, primary)
    require(not routing.Length(*first) < routing.Length(*pair), "A cheaper AI route contradicts the proof")
    if math_route != final["routes"]:
        require(routing.audit(problem, math_route)["objective_pair"] == pair, "Invalid certificate route")
    chosen = "primary" if first == pair else "mathematical"
    require(details["chosen"] == chosen and
            final["routes"] == (primary["routes"] if first == pair else math_route), "Wrong final selection")
    return dict(pipeline="legacy_primary", chosen=chosen, primary_pair=first, primary_optimal=pair == first,
                primary_ticks=ticks(first), primary_calls=primary["calls"], secondary_calls=physical["wire_calls"],
                primary_seconds=primary["seconds"], strategy_seconds=details["decision"]["seconds"], **strategy)


def check_job(job, board, source, require_qwen=False):
    job = job.resolve()
    instance_dir = instance(job / "data" / "ASK_competition", board)
    problem = instance_dir / "problem"
    hashes = input_hashes(instance(source, board) / "problem", board)
    require({p.name for p in problem.iterdir()} == set(hashes), "Solver input must be exactly three files")
    require({p.name for p in instance_dir.iterdir()} == {"problem"}, "Extra solver inputs")
    require(input_hashes(problem, board) == hashes, "Solver inputs differ from original files")
    pair, audit, metric, prefix, physical = verify_packet(job / "public", board, hashes)
    final = read(job / "result.json")
    selection = verify_selection(job, board, hashes, final, pair, prefix, physical, require_qwen)
    details = final["details"]
    proof = final["proof"]
    require(proof["verified"] is True and proof["archived"] is False and proof["board"] == board,
            "Expected a new proof")
    require(proof["gap"] == proof["unresolved"] == 0 and proof["exact_pair"] == pair, "Nonzero gap")
    require(proof["route_sha"] == digest(final["routes"]) and proof["input_sha"] == digest(hashes, sort=True),
            "Reported input or final route hash mismatch")
    require(proof["audit_sha"] == metric["audit_sha"] and proof["proof_lp"] == metric["proof_lp"]
            and proof["children"] == metric["children"], "Wrong proof statistics")
    require(proof["replay_sha"] == sha(job / "public" / "fixed" / board / "replay.json") and
            proof["witness_sha"] == metric["route_sha"], "Wrong replay or witness hash")
    require(abs(proof["lower_bound"] - final["objective"]) < 1e-6 and
            abs(proof["objective"] - final["objective"]) < 1e-6, "Wrong reported bound")
    cheaper = highest_cheaper_tick(pair)
    require(audit["raw_lb"] > cheaper, "The raw lower bound fails independent lattice separation")
    seconds = replay_worker(job, board)
    require(verify_packet(job / "public", board, hashes) == (pair, audit, metric, prefix, physical),
            "Evidence changed during replay")
    require(input_hashes(problem, board) == hashes, "Solver inputs changed during replay")
    print(f"PASS {board}   replay {seconds:.2f} s", flush=True)
    return dict(
        board=board, input_sha256=hashes, route_sha256=proof["route_sha"], audit_sha256=metric["audit_sha"],
        replay_sha256=sha(job / "public" / "fixed" / board / "replay.json"),
        final_pair=pair, final_ticks=ticks(pair), lower_bound_scale=PROOF_SCALE,
        raw_lb=audit["raw_lb"], highest_cheaper_tick=cheaper, unresolved=0, gap=0,
        wire_calls=physical["wire_calls"], prefix_lp=prefix["lp"],
        prefix_nodes=prefix["mip"], solve_wall_seconds=final["seconds"],
        stage_wall_seconds=details["timings"], proof_cuts=metric["proof_cuts"],
        proof_lp=metric["proof_lp"], branch_children=metric["children"], prefix_seconds=prefix["prefix_s"],
        physical_seconds=physical["physical_s"], proof_seconds=metric["proof_s"],
        independent_replay_seconds=seconds, **selection,
    )


def fmt(value):
    with localcontext() as ctx:
        ctx.prec = 60
        return format(Decimal(value.numerator) / Decimal(value.denominator), ".12f")


def score(rows, source):
    require([r["board"] for r in rows] == list(BOARDS), "Expected nine different boards")
    totals = {"final": Fraction(0)}
    if all("primary_ticks" in row for row in rows):
        totals["primary"] = Fraction(0)
    for row in rows:
        board = row["board"]
        path = instance(source, board) / "solution" / "summary.json"
        ref = read(path, decimal=True)
        meta = ref["metrics"]
        value = meta["objective"] * 10000
        require(ref["feasible"] and ref["total_violations"] == 0 and meta["eta"] == 25, "Bad organizer summary")
        require(value > 0 and value == int(value) and
                10000*(meta["total_routing_length"] + 25*meta["total_bends"]) == value, "Bad benchmark cost")
        weight = WEIGHTS[board.split("_")[0]]
        row.update(benchmark_ticks=int(value), summary_sha256=sha(path), weight=str(weight))
        for name in totals:
            points = Fraction(100) - Fraction(50*row[name + "_ticks"], int(value))
            row[name + "_score"] = fmt(points)
            totals[name] += weight*points
    return {name: {"score": fmt(val), "fraction": str(val)} for name, val in totals.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--require-qwen", action="store_true",
                        help="legacy two-arm receipts only, require a complete three-prompt record")
    args = parser.parse_args()
    require(__debug__, "Python assertions must be enabled")
    require(args.report.suffix == ".json", "Supply a .json report name")
    table = args.report.with_suffix(".csv")
    for dest in (args.report, table):
        require(not dest.exists(), f"Existing report: {dest}")
    def verify(board):
        try:
            return check_job(args.jobs / board, board, args.inputs, args.require_qwen)
        except Exception as e:
            raise RuntimeError(f"Verification failed for {board}: {e}") from e
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(verify, BOARDS))
    totals = score(rows, args.inputs)
    report = dict(status="PASS", verified=len(rows), cost_scale=10000, totals=totals, boards=rows)
    if "primary" in totals:
        report.update(primary_optimal=sum(r["primary_optimal"] for r in rows),
                      qwen_used=sum(r["qwen_used"] for r in rows))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    fields = ("board", "pipeline", "weight", "benchmark_ticks", "final_ticks", "final_score",
              "chosen", "gap", "unresolved", "wire_calls", "solve_wall_seconds",
              "prefix_lp", "prefix_nodes", "proof_lp", "proof_cuts", "branch_children",
              "prefix_seconds", "physical_seconds",
              "proof_seconds", "independent_replay_seconds", "raw_lb", "highest_cheaper_tick")
    if any("primary_ticks" in r for r in rows):
        fields += ("primary_ticks", "primary_score", "primary_optimal", "primary_arm", "qwen_used",
                   "primary_calls", "secondary_calls", "strategy_seconds", "primary_seconds")
    with table.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow(dict(board="Weighted total", **{k+"_score":v["score"] for k,v in totals.items()}))
    with args.report.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)
    print("Verified", len(rows), "boards.", json.dumps(totals))


if __name__ == "__main__":
    main()
