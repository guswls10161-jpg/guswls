"""Incremental paired ranking, with immutable base models and idempotent updates."""

import hashlib
import json
import math
import sqlite3
from contextlib import closing
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.special import expit

MODES = ("fixed", "priority", "reassign", "alternate", "avoid")
ALL = MODES + ("baseline",)
FEATURES = 20
HIDDEN = 12


def encode(x):
    return json.dumps(
        x,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
        default=lambda a: a.tolist(),
    )


def digest(x):
    return hashlib.sha256(encode(x).encode()).hexdigest()


def vector(board, indices, context, region):
    """No route labels or chat tokens. A future similar board can reuse this policy."""
    idx = [2, 4, 5, 7, 9, 10, 11, 13]
    summary = board.features[:, idx]
    average = summary.mean(axis=0)
    if indices:
        neighborhood = summary[indices].mean(axis=0)
    else:
        neighborhood = average
    area = 0
    if region:
        x, y, a, b = region
        area = abs((a - x) * (b - y)) / (board.width * board.height)
    n = len(board.names)
    values = np.r_[
        average,
        neighborhood - average,
        n / 902,
        len(indices) / n,
        area,
        min(1, int(context.get("missing") or 0) / 3),
    ]
    return np.clip(values, -2.0, 2.0)


def initial():
    rng = np.random.default_rng(30)
    return dict(
        w1=rng.normal(0, 0.20, size=(FEATURES, HIDDEN)),
        b1=np.zeros(HIDDEN),
        w2=np.zeros((HIDDEN, len(MODES))),
        b2=np.zeros(len(MODES)),
    )


def forward(model, x):
    h = np.tanh(x @ model["w1"] + model["b1"])
    raw = h @ model["w2"] + model["b2"]
    return h, 1.5 * np.tanh(raw / 1.5)


def examples(outcomes):
    """Completion outranks invalid attempts. Invalid objective values are ignored."""
    entries = {}
    for o in outcomes:
        mode = o["mode"]
        if mode not in ALL or mode in entries:
            continue
        missing = int(o["missing"])
        valid = bool(o["valid"]) and not missing
        cost = float(o["objective"]) if valid else None
        if missing < 0 or (valid and (not math.isfinite(cost) or cost <= 0)):
            raise ValueError("검산한 결과와 비용을 확인해 주세요.")
        entries[mode] = [valid, missing, cost]
    pairs = []
    for a, b in combinations(sorted(entries), 2):
        va, ma, ca = entries[a]
        vb, mb, cb = entries[b]
        if va != vb:
            target, weight = float(va), 1.0
        elif va and vb:
            if abs(ca - cb) <= 1e-5:
                target, weight = 0.5, 0.12
            else:
                target = float(ca < cb)
                weight = min(0.85, 0.25 + 0.10 * math.log1p(abs(ca - cb)))
        elif ma != mb:
            target, weight = float(ma < mb), 0.35
        else:
            # Both infeasible at the same level provide no preference signal.
            continue
        pairs.append([ALL.index(a), ALL.index(b), target, weight])
    return entries, pairs


def optimize(weights, batch):
    """Small, deterministic replay. The first item is the newly verified comparison."""
    rows = np.array([row["x"] for row in batch])
    base = np.array([row["prior"] for row in batch])
    mass = (
        np.array([1.0] + [0.35 / (len(batch) - 1)] * (len(batch) - 1))
        if len(batch) > 1
        else np.ones(1)
    )
    for _ in range(5):
        h, f = forward(weights, rows)
        score = np.column_stack([f + base, np.zeros(len(rows))])
        grad = np.zeros_like(score)
        for j, row in enumerate(batch):
            for a, b, target, confidence in row["pairs"]:
                delta = expit(score[j, a] - score[j, b]) - target
                delta *= mass[j] * confidence / len(row["pairs"])
                grad[j, a] += delta
                grad[j, b] -= delta
        outer = grad[:, :-1] * (1 - (f / 1.5) ** 2)
        inner = (outer @ weights["w2"].T) * (1 - h**2)
        for key, g in dict(
            w1=rows.T @ inner, b1=inner.sum(0), w2=h.T @ outer, b2=outer.sum(0)
        ).items():
            if not np.isfinite(g).all():
                raise ValueError("학습 기울기를 확인해 주세요.")
            weights[key] -= 0.08 * np.clip(g, -1.0, 1.0)
            np.clip(weights[key], -1.5, 1.5, out=weights[key])


class Ranker:
    """SQLite stores small versioned weights only; never loads pickle or model uploads."""

    def __init__(self, state_dir):
        self.db = Path(state_dir) / "ranker.sqlite3"
        with closing(self.connect()) as db, db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS snapshots(
                       rev INTEGER PRIMARY KEY, event TEXT UNIQUE, sample TEXT UNIQUE,
                       model TEXT, example TEXT, audit TEXT)"""
            )
            db.execute("CREATE TABLE IF NOT EXISTS seen(event TEXT PRIMARY KEY)")
            db.execute(
                "INSERT OR IGNORE INTO snapshots(rev, model) VALUES(0, ?)", (encode(initial()),)
            )

    def connect(self):
        return sqlite3.connect(self.db, timeout=10)

    @staticmethod
    def current(db):
        rev, data = db.execute(
            "SELECT rev, model FROM snapshots ORDER BY rev DESC LIMIT 1"
        ).fetchone()
        return rev, {k: np.array(v) for k, v in json.loads(data).items()}

    def revision(self):
        with closing(self.connect()) as db:
            return db.execute("SELECT MAX(rev) FROM snapshots").fetchone()[0]

    def scores(self, x):
        with closing(self.connect()) as db:
            rev, weights = self.current(db)
        return rev, forward(weights, x)[1]

    def learn(self, event_id, advice, outcomes):
        entries, pairs = examples(outcomes)
        x = np.asarray(advice["features"], dtype=float)
        prior = np.array([advice["prior"][k] for k in MODES], dtype=float)
        if x.shape != (FEATURES,) or not np.isfinite(x).all() or not np.isfinite(prior).all():
            raise ValueError("학습 입력을 확인해 주세요.")
        item = dict(x=x, prior=prior, pairs=pairs)
        sample = digest([advice["board_hash"], advice["focus"], advice.get("region"), entries])
        event = str(event_id)
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            rev, model = self.current(db)
            duplicate = not db.execute(
                "INSERT OR IGNORE INTO seen VALUES(?)", (event,)
            ).rowcount
            duplicate |= bool(
                db.execute("SELECT 1 FROM snapshots WHERE sample=?", (sample,)).fetchone()
            )
            if duplicate or not pairs:
                return dict(
                    updated=False,
                    revision=rev,
                    pairs=len(pairs),
                    reason=(
                        "이미 반영한 실험" if duplicate else "비교 가능한 전략 쌍이 없습니다."
                    ),
                )
            replay = [
                json.loads(v[0])
                for v in db.execute(
                    "SELECT example FROM snapshots WHERE rev > 0 ORDER BY rev DESC LIMIT 24"
                )
            ]
            before = forward(model, x)[1]
            start = digest(model)
            optimize(model, [item] + replay)
            after = forward(model, x)[1]
            final = digest(model)
            if final == start:
                return dict(
                    updated=False,
                    revision=rev,
                    pairs=len(pairs),
                    reason="가중치 변화가 없습니다.",
                )
            strict = sum(p[2] != 0.5 for p in pairs)
            audit = dict(
                updated=True,
                revision=rev + 1,
                pairs=len(pairs),
                strict=strict,
                replay=len(replay),
                before_hash=start,
                after_hash=final,
                delta=dict(zip(MODES, (after - before).round(7).tolist())),
                reason=(
                    "유효성·미연결 수·비용 순위 반영"
                    if strict
                    else "동률 결과로 점수 차이 보정"
                ),
            )
            db.execute(
                "INSERT INTO snapshots VALUES(?,?,?,?,?,?)",
                (rev + 1, event, sample, encode(model), encode(item), encode(audit)),
            )
            return audit
