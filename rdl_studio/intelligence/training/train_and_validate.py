"""Nightly adaptation of two solver selectors from completed, opted-in experiments.
Use python -B -m intelligence.training.train_and_validate. The web queue releases the GPU before this job starts.
"""

from __future__ import annotations
from collections import Counter
from contextlib import closing, contextmanager
import json, os, time, uuid
import numpy as np
from ..checkpoint_registry import CHOICES, active, bank_dir, put, read, sha
from .continual import Pool, MIN_COVERAGE, MIN_HOLDOUT
from .ranker import digest

# These constants are fixed before held-out inference. No checkpoint selection
# or hyperparameter tuning on the validation boards.
Q_STEPS = 3
G_STEPS = 12


def manifest(pool):
    """Group by geometry, not chat rows. Repeated interactions cannot cross splits."""
    with closing(pool.connect()) as conn:
        rows = conn.execute(
            """SELECT sample,geom,board,data FROM pairs WHERE eligible=1
            ORDER BY stamp DESC,sample LIMIT 1024"""
        ).fetchall()
    split = {"train": {}, "holdout": {}}
    used = set()
    for sample, geom, key, data in rows:
        if geom in used:
            continue
        val = int(geom[:8], 16) % 3 == 0
        dst = split["holdout" if val else "train"]
        if len(dst) >= (24 if val else 48):
            continue
        used.add(geom)
        dst[geom] = (key, sample, json.loads(data))
    if (
        len(used) < MIN_COVERAGE
        or len(split["holdout"]) < MIN_HOLDOUT
        or len(split["train"]) < 8
    ):
        return None
    return dict(intake=digest(split), **split)


def record(fields, trials):
    pairs = [t["pair"] for t in trials if t["pair"]]
    risk = {}
    for t in trials:
        for name, (ok, _, _) in t["entries"].items():
            if name in CHOICES:
                risk[CHOICES.index(name)] = int(not ok)
    return dict(**fields, pairs=pairs, trials=trials, risk=risk)


def materialize(pool, part):
    records = {}
    for geom, (board, sample, data) in part.items():
        with np.load(pool.root / "boards" / (board + ".npz"), allow_pickle=False) as f:
            fields = dict(f)
            fields["summary"] = fields["summary"].item()
        records[geom] = record(fields, [data])
    return records


def standardized(row):
    x = np.asarray(row, float)
    if not np.isfinite(x).all():
        raise ArithmeticError("nonfinite score")
    return (x - x.mean()) / max(float(x.std()), 0.001)


def select(scores, board):
    """Compare only options measured on the *same* geometry, C4 and budget."""
    trial = board["trials"][0]
    entries = board.get("all_entries", trial["entries"])
    options = [m for m in CHOICES if m in entries]
    mode = max(options, key=lambda m: scores[CHOICES.index(m)])
    good, missing, cost = entries[mode]
    base = entries["baseline"]
    chosen = base if base[0] and (not good or base[2] < cost) else entries[mode]
    if not good and not base[0] and base[1] < missing:
        chosen = base
    return dict(mode=mode, valid=good, cost=cost, missing=missing, retained=chosen)


def compare(rows, prior, held):
    pairs = hits = 0
    improvements = worse = ties = recovered = regressed = 0
    valid_now = valid_prev = 0
    ratios = []
    oldcost = []
    newcost = []
    moved = 0
    choices = Counter()
    for k, r in held.items():
        for i, j, sign, weight in r["pairs"]:
            pairs += 1
            hits += int(sign * (rows[k][i] - rows[k][j]) > 0)
        a, b = select(prior[k], r), select(rows[k], r)
        choices[b["mode"]] += 1
        moved += int(a["mode"] != b["mode"])
        valid_prev += a["valid"]
        valid_now += b["valid"]
        if a["valid"] and b["valid"]:
            oldcost.append(a["cost"])
            newcost.append(b["cost"])
        va, ma, ca = a["retained"]
        vb, mb, cb = b["retained"]
        if va and vb:
            ratios.append((ca - cb) / ca)
            if ca > cb + 1e-5:
                improvements += 1
            elif cb > ca + 1e-5:
                worse += 1
            else:
                ties += 1
        elif va:
            regressed += 1
        elif vb:
            recovered += 1
        else:
            worse += int(mb > ma)
            improvements += int(mb < ma)
            ties += int(ma == mb)
    return dict(
        n=len(rows),
        strict_pairs=pairs,
        pair_accuracy=hits / pairs if pairs else None,
        choices=dict(choices),
        changed=moved,
        valid=valid_now,
        before_valid=valid_prev,
        common_valid=len(oldcost),
        old_cost_sum=sum(oldcost),
        new_cost_sum=sum(newcost),
        retained_wins=improvements,
        retained_losses=worse,
        retained_ties=ties,
        retained_recoveries=recovered,
        retained_regressions=regressed,
        mean_retained_cost_saving_fraction=sum(ratios) / len(ratios) if ratios else None,
    )


def fusion(a, b):
    return {k: (standardized(a[k]) + standardized(b[k])) / 2 for k in a}


def gate(report):
    """The batch gate is deliberately conservative for unlabeled guests."""
    z = report["joint"]
    if z["n"] < MIN_HOLDOUT or z["strict_pairs"] < MIN_HOLDOUT:
        return False, "별도 평가 자료 부족"
    for m in ("qwen", "graph", "joint"):
        d = report[m]
        if d["retained_regressions"] or d["valid"] < d["before_valid"] or d["retained_losses"]:
            return False, "별도 평가에서 성능 하락 · 기존 모델 유지"
        if (
            d["pair_accuracy"] is None
            or d["pair_accuracy"] < report[m + "_before"]["pair_accuracy"]
        ):
            return False, "비교 예측 정확도 하락 · 기존 모델 유지"
    if z["retained_wins"] + z["retained_recoveries"] < 2:
        return False, "기본 배선 대비 추가 개선 근거 부족 · 기존 모델 유지"
    return True, "별도 검산 비교 통과 · 두 전략 모델 갱신"


def fit(root, train, held, intake, synthetic=False):
    from .finetune import Language, Graph, torch
    from ..graph import predict

    started = time.monotonic()
    if set(train) & set(held) or len(train) < 8 or len(held) < MIN_HOLDOUT:
        raise ValueError("split failed")
    if not all(r["pairs"] for r in train.values()):
        raise ValueError("non-informative training record")
    parent, weights = active()
    version = "m" + uuid.uuid4().hex[:16]
    dest = root / "candidates" / version
    dest.mkdir(parents=True)
    payload = dict(
        version=version,
        intake=intake,
        source="synthetic" if synthetic else "consent",
        parent=weights,
        train_count=len(train),
        holdout_count=len(held),
        train=list(train),
        holdout=list(held),
        train_pairs=sum(len(r["pairs"]) for r in train.values()),
    )
    torch.manual_seed(31)
    q = Language()
    print("Qwen loaded; copied and checked tensors:", q.w.verified, flush=True)
    g = Graph({**train, **held})
    for k, r in {**train, **held}.items():
        old, _ = predict(r["x"], r["e"], r["g"])
        np.testing.assert_allclose(old, g.score(k).tolist(), atol=0.0001)
        q.cache(k, r["summary"])

    def scores(module):
        return {k: module.score(k).tolist() for k in held}

    print(
        "Verified graph parity and exact frozen prefixes",
        len(train) + len(held),
        flush=True,
    )
    qb, gb = scores(q), scores(g)
    logs = {}
    for name, mod, steps in [("graph", g, G_STEPS), ("qwen", q, Q_STEPS)]:
        history = []
        for i in range(steps):
            stat = mod.cycle(train)
            history.append(stat)
            print(name, i + 1, stat, flush=True)
        changed = mod.save(dest)
        if changed == 0:
            raise ArithmeticError("unchanged checkpoint")
        logs[name] = dict(history=history, changed=changed)
    qn, gn = scores(q), scores(g)
    old, new = fusion(qb, gb), fusion(qn, gn)
    report = {
        k: compare(now, then, held)
        for k, now, then in [
            ("qwen_before", qb, qb),
            ("graph_before", gb, gb),
            ("joint_before", old, old),
            ("qwen", qn, qb),
            ("graph", gn, gb),
            ("joint", new, old),
            ("qwen_update_only", fusion(qn, gb), old),
            ("graph_update_only", fusion(qb, gn), old),
        ]
    }
    ok, why = gate(report)
    if synthetic:
        ok = False
        why = "합성 검증 전용 · 운영 모델 분리. " + (
            why if "유지" in why else "개별 검증 기록 참조"
        )
    digests = dict(
        gnn=sha(dest / "gnn.npz"), qwen=sha(dest / "adapter/adapter_model.safetensors")
    )
    payload.update(
        log=logs,
        sha256=digests,
        scores_before=dict(qwen=qb, graph=gb),
        scores_after=dict(qwen=qn, graph=gn),
        metrics=report,
        approved=ok,
        decision=why,
        seconds=time.monotonic() - started,
        peak_gib=torch.cuda.max_memory_reserved() / 2**30,
    )
    put(dest / "metrics.json", payload)
    brief = dict(
        version=version,
        intake=intake,
        decision=why,
        approved=ok,
        train=len(train),
        holdout=len(held),
        sha256=digests,
    )
    if ok:
        put(root / "active.json", brief)
    put(root / "last.json", brief)
    print("Final", brief, flush=True)
    return payload


@contextmanager
def exclusive(root):
    # Native file locks release even on an interrupted reboot.
    with (root / "train.lock").open("a+b") as f:
        f.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def main():
    pool = Pool(bank_dir().parent)
    with exclusive(pool.root):
        data = manifest(pool)
        if not data or data["intake"] == read(pool.root / "last.json").get("intake"):
            print("No new independent validation split")
            return
        fit(
            pool.root,
            materialize(pool, data["train"]),
            materialize(pool, data["holdout"]),
            data["intake"],
            synthetic=os.environ.get("RDL_STUDY_ONLY") == "1",
        )


if __name__ == "__main__":
    main()
