"""Consent-only paired feedback for the two slow selectors.

Each UI trial stores a *measured* relative preference. Neither private chat
nor the selected wire IDs become model targets. Inference never loads a
candidate until release; the incumbent can be recovered via active.json.
"""

from contextlib import closing
import json
import os
from pathlib import Path
from ..worker_runtime import worker_environment
import sqlite3
import subprocess
import sys
import time
import uuid
import numpy as np

from ..checkpoint_registry import CHOICES, bank_dir, put, read
from ..graph import Board
from .ranker import digest, examples

MIN_COVERAGE = 12
MIN_HOLDOUT = 4


def pack(board):
    # Grouping keys ignore filename, YAML comments, net labels and row order.
    pos = board.coords.astype(np.int64)
    geom = digest([board.width, board.height, sorted(map(tuple, pos.tolist()))])
    return geom, dict(
        x=board.features, e=board.neighbors, g=board.groups, summary=board.summary
    )


def measurement(rows):
    if not rows or len(rows) != 3 or rows[0]["mode"] != "baseline":
        raise ValueError("three-way comparison required")
    if (
        len({r["mode"] for r in rows}) != 3
        or len(
            {
                (
                    r["calls"],
                    r["details"]["seed"],
                    r["details"]["assignment"]["digest"],
                    r["details"]["signature"],
                )
                for r in rows
            }
        )
        != 1
    ):
        raise ValueError("settings differ")
    out = []
    for r in rows:
        if r["calls"] <= 0 or (r["valid"] and (r["missing"] or len(r["checks"]) != 2)):
            raise ValueError("unverified route")
        out.append(
            dict(
                mode=r["mode"],
                valid=r["valid"],
                objective=r["objective"] if r["valid"] else None,
                missing=len(r["missing"]),
            )
        )
    entries, _ = examples(out)
    a, b = rows[1]["mode"], rows[2]["mode"]
    if a not in CHOICES or b not in CHOICES:
        return entries, None
    va, ma, ca = entries[a]
    vb, mb, cb = entries[b]
    if not va and not vb:
        return entries, None
    if va and vb and abs(ca - cb) <= 1e-5:
        return entries, None
    sign = 1 if va and (not vb or ca < cb) else -1
    # A cost win matters less than recovering a valid layout.
    weight = 1.0 if va != vb else min(0.85, 0.25 + 0.1 * np.log1p(abs(ca - cb)))
    return entries, [CHOICES.index(a), CHOICES.index(b), sign, float(weight)]


class Pool:
    def __init__(self, root):
        self.root = bank_dir(root)
        (self.root / "boards").mkdir(exist_ok=True, parents=True)
        self.db = self.root / "pairs.sqlite3"
        self.running = False
        with closing(self.connect()) as db, db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS pairs (
                sample TEXT UNIQUE, event TEXT UNIQUE, geom TEXT, board TEXT,
                eligible INTEGER, data TEXT, stamp INTEGER)"""
            )

    def connect(self):
        return sqlite3.connect(self.db, timeout=10)

    def status(self):
        with closing(self.connect()) as db:
            events, elig, boards = db.execute(
                """SELECT count(*),coalesce(sum(eligible),0),
            count(distinct case when eligible=1 then geom end) from pairs"""
            ).fetchone()
        summary = read(self.root / "last.json")
        current = read(self.root / "active.json")
        return dict(
            events=events,
            eligible=elig,
            boards=boards,
            active=current.get("version", "기본"),
            candidate=summary.get("version"),
            decision=summary.get("decision", "검증 사례 수집 중"),
            running=self.running,
        )

    def collect(self, eid, path, advice, results):
        from routing import load_case

        board = Board.load(path)
        if board.signature != advice["board_hash"] or [r["mode"] for r in results[1:]] != [
            advice["expert"],
            advice["ai"],
        ]:
            raise ValueError("선택한 보드와 비교 결과가 일치하지 않습니다.")
        entries, pair = measurement(results)
        if results[0]["details"]["signature"] != load_case(path).signature:
            raise ValueError("비교에 사용한 기판이 일치하지 않습니다.")
        geom, fields = pack(board)
        # Reordering comments/IDs cannot create duplicate labels for one result.
        sample = digest([geom, sorted([tuple(v) for v in board.coords.tolist()]), entries])
        blob = dict(
            pair=pair,
            entries=entries,
            mode=advice["expert"],
            focus=digest([advice.get("focus"), advice.get("region")]),
            traces=[digest(r["routes"]) for r in results],
            calls=results[0]["calls"],
            assignment=results[0]["details"]["assignment"]["digest"],
            seed=results[0]["details"]["seed"],
        )
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute(
                "SELECT 1 FROM pairs WHERE event=? OR sample=?", (eid, sample)
            ).fetchone():
                return dict(stored=False, eligible=False, reason="이미 기록한 비교입니다.")
            fn = self.root / "boards" / (board.signature + ".npz")
            if pair and not fn.exists():
                temp = fn.with_name(uuid.uuid4().hex + ".npz")
                np.savez_compressed(temp, **fields)
                temp.replace(fn)
            db.execute(
                "INSERT INTO pairs VALUES (?,?,?,?,?,?,?)",
                (
                    sample,
                    eid,
                    geom,
                    board.signature,
                    int(bool(pair)),
                    json.dumps(blob, allow_nan=False),
                    int(time.time()),
                ),
            )
        return dict(
            stored=True,
            eligible=bool(pair),
            reason=(
                "전략 모델 학습 후보"
                if pair
                else "정책 기록만 저장 · 다른 전략, 동률 또는 두 결과 모두 무효"
            ),
        )

    def cycle(self, qwen):
        # Caller serializes this job with the physical solver and inference.
        if self.running:
            return {"decision": "학습 중"}
        state = self.status()
        if not qwen.enabled or state["boards"] < MIN_COVERAGE:
            return {"decision": "GPU 또는 학습 자료 대기"}
        from .train_and_validate import manifest

        pending = manifest(self)
        if not pending or read(self.root / "last.json").get("intake") == pending["intake"]:
            return {"decision": "새 학습 자료 또는 별도 검증 기판 대기"}
        self.running = True
        env = worker_environment(self.root, training=True)
        previous = read(self.root / "active.json")
        try:
            qwen.close()
            with (self.root / "train.log").open("ab") as log:
                subprocess.run(
                    [
                        env.get("RDL_GPU_PYTHON") or sys.executable,
                        "-B",
                        "-u",
                        "-m",
                        "intelligence.training.train_and_validate",
                    ],
                    cwd=Path(__file__).resolve().parents[2],
                    stdout=log,
                    stderr=log,
                    env=env,
                    check=True,
                    timeout=5400,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            info = read(self.root / "last.json")
        except (OSError, subprocess.SubprocessError):
            info = dict(decision="학습 오류 · 기존 가중치 보존")
            put(self.root / "last.json", info)
        finally:
            try:
                changed = previous != read(self.root / "active.json")
                if changed:
                    try:
                        from ..graph import _weights

                        _weights()
                        if not qwen.warmup():
                            raise RuntimeError("cannot load candidate")
                    except (OSError, KeyError, ValueError, RuntimeError):
                        # Even on GPU failure, a valid GraphSAGE must stay available.
                        qwen.close()
                        put(self.root / "active.json", previous)
                        info = dict(
                            read(self.root / "last.json"),
                            approved=False,
                            decision="신규 모델 로드 실패 · 이전 가중치 복구",
                        )
                        put(self.root / "last.json", info)
                        qwen.warmup()
                else:
                    qwen.warmup()
            finally:
                self.running = False
        return info
