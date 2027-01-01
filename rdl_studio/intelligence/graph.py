"""Inference-only, pickle-free NumPy port of the team's five GraphSAGE selectors.

The input is the raw board. No actual allocation or routed path enters this model.
"""

import csv
from collections import OrderedDict
from copy import deepcopy
import hashlib
from io import BytesIO, StringIO
from threading import Lock
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml
from .checkpoint_registry import active
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree
from scipy.special import expit


@lru_cache(maxsize=2)
def _verified_weights(path, expected, modified_ns, size):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError("GraphSAGE 가중치 검증에 실패했습니다.")
    with np.load(BytesIO(content), allow_pickle=False) as bank:
        return dict(bank)


def _weight_version():
    folder, digests = active()
    path = folder / "gnn.npz"
    stat = path.stat()
    return path, digests["gnn"], stat.st_mtime_ns, stat.st_size


def _weights():
    return _verified_weights(*_weight_version())


# Read the inputs on every request. Reuse only derived graph features and
# scores, never a prompt, route, chat session, or a mutable view of the cache.
_boards = OrderedDict()
_cache_lock = Lock()
_cache_limit = 8


def predict(raw, neighbors, group):
    w = _weights()
    n_group = np.bincount(group).astype(np.float32)
    norm = np.clip((raw - w["mean"]) / w["std"], -5, 5)

    def linear(x, key, seed, activate=True):
        y = x @ w[key + ".weight"][seed].T + w[key + ".bias"][seed]
        return y * expit(y) if activate else y

    out = []
    for seed in range(5):
        x = linear(norm, "enc", seed)
        for j in range(2):
            means = np.zeros((len(n_group), 24), dtype=np.float32)
            np.add.at(means, group, x)
            means /= n_group[:, None]
            messages = np.hstack([x, x[neighbors].mean(axis=1), means[group]])
            x = x + linear(messages, f"layers.{j}", seed)
        pooled = np.r_[x.mean(axis=0), x.max(axis=0)]
        z = linear(pooled, "out.0", seed)
        out.append(linear(z, "out.2", seed, activate=False))
    out = np.asarray(out, dtype=float)
    return out[:, :3].mean(axis=0), expit(out[:, 3:]).mean(axis=0)


@dataclass
class Board:
    names: list
    coords: np.ndarray
    width: int
    height: int
    summary: str
    stats: dict
    features: np.ndarray
    logits: np.ndarray
    risk: np.ndarray
    signature: str
    neighbors: np.ndarray
    groups: np.ndarray

    @classmethod
    def load(cls, path, *, scores=True):
        """Read the backend's validated official problem files only."""
        path = Path(path)
        inputs = [p for p in path.iterdir() if p.suffix.lower() in (".yaml", ".yml")]
        if len(inputs) != 1:
            raise ValueError("문제 설정 YAML 파일이 하나 필요합니다.")
        csv_files = {p.name.lower(): p for p in path.iterdir() if p.suffix.lower() == ".csv"}
        data = [
            p.read_bytes()
            for p in (inputs[0], csv_files["micro_bump.csv"], csv_files["c4_candidate.csv"])
        ]
        fingerprint = hashlib.sha256()
        for content in data:
            fingerprint.update(hashlib.sha256(content).digest())
        signature = fingerprint.hexdigest()
        key = cls, signature, _weight_version() if scores else None
        with _cache_lock:
            cached = _boards.get(key)
            if cached is not None:
                _boards.move_to_end(key)
        if cached is not None:
            return deepcopy(cached)
        board = cls._from_bytes(signature, *data, scores=scores)
        with _cache_lock:
            _boards[key] = deepcopy(board)
            if len(_boards) > _cache_limit:
                _boards.popitem(last=False)
        return board

    @classmethod
    def _from_bytes(cls, signature, settings, bumps, candidates, *, scores=True):
        config = yaml.safe_load(settings.decode("utf-8-sig"))

        def table(raw):
            with StringIO(raw.decode("utf-8-sig"), newline="") as f:
                return list(csv.DictReader(f))

        rows = [r for r in table(bumps) if r["group"] != "dummy"]
        groups = [r["group"] for r in rows]
        names = [r["group"] + "_" + r["micro_id"] for r in rows]
        n = len(rows)
        w, h = int(config["layout"]["W"]), int(config["layout"]["H"])
        xy = np.array([[int(r["micro_x"]), int(r["micro_y"])] for r in rows])
        c = np.array([[int(r["C4_x"]), int(r["C4_y"])] for r in table(candidates)])
        if not 1 <= n <= 1200 or not n <= len(c) <= 5000 or min(w, h) < 1 or max(w, h) > 10000:
            raise ValueError("배선판의 크기와 전선 수를 확인해 주세요.")
        if n != config["signal"]["N"] or len(set(names)) != n:
            raise ValueError("전선 개수나 이름이 일치하지 않습니다.")
        if (c < 0).any() or (c > [w, h]).any():
            raise ValueError("C4 좌표가 보드 범위를 벗어납니다.")

        # Repeat the last real neighbor for a small demonstrator (<9 signals) only.
        def query(tree, k):
            rank = np.minimum(np.arange(1, k + 1), tree.n)
            return tree.query(xy, k=rank)

        d, ne = query(cKDTree(c), 6)
        pop = np.bincount(ne[:, 0], minlength=len(c))
        demand = pop[ne[:, 0]]
        tree = cKDTree(xy)
        cnt = [tree.query_ball_point(xy, r, return_length=True) - 1 for r in (48, 152, 304)]
        nbr, ids = query(tree, 9)
        labels, g = np.unique(groups, return_inverse=True)
        g = g.reshape(-1)
        neighbors = ids[:, 1:]
        same = (g[neighbors] == g[:, None]).mean(1)
        crowded = (ne[neighbors, 0] == ne[:, 0, None]).mean(1)
        border = np.min(np.c_[xy, [w, h] - xy], 1)
        sigma = config["routing"].get("sigma") or {}
        tol = np.array(
            [sigma.get(u) if sigma.get(u) is not None else 1.0 for u in groups], float
        )
        rho = config["routing"]["rho"]["M1"]
        rho = 1.0 if rho is None else float(rho)
        lookup = np.zeros((w // 152 + 5, h // 152 + 5))
        tile = c[ne[:, 0]] // 152
        np.add.at(lookup, (tile[:, 0], tile[:, 1]), 1)
        pressure = np.rint(uniform_filter(lookup, 3, mode="constant") * 9)[
            tile[:, 0], tile[:, 1]
        ]
        raw = np.column_stack(
            [
                xy[:, 0] / w,
                xy[:, 1] / h,
                np.minimum(border / 480, 1),
                cnt[0] / 4,
                cnt[1] / 22,
                cnt[2] / 52,
                nbr[:, 8] / 300,
                d[:, 0] / 110,
                (d[:, 1] - d[:, 0]) / 152,
                demand / 7,
                pressure / 30,
                same,
                crowded,
                tol,
                np.full(n, rho),
                np.full(n, n / 902),
                np.bincount(g)[g] / n,
            ]
        ).astype("float32")
        if not np.isfinite(raw).all():
            raise ValueError("좌표와 설계 파라미터를 확인해 주세요.")
        logits, risk = predict(raw, neighbors, g) if scores else (None, None)
        # Keep the original Qwen LoRA summary and solver prompt exactly aligned.
        msg = (
            f"{n} nets, {len(c)} pads, {len(labels)} groups. Layer 1 share limit {rho:.3f}. "
            f"Length-limited fraction {np.mean(tol < 1):.3f}, min tolerance {tol.min():.3f}. "
            f"Mean neighbors within 48/152/304 um {cnt[0].mean():.2f}/{cnt[1].mean():.2f}/{cnt[2].mean():.2f}; peak at 152/304 um {cnt[1].max()}/{cnt[2].max()}. "
            f"Fraction near edge {np.mean(border <= 304):.3f}. Neighbor same-group ratio {same.mean():.3f}. "
            f"If nearest C4 requested: distinct pads {sum(pop > 0)}, peak demand {max(pop)}, shared fraction {np.mean(demand > 1):.3f}, "
            f"mean demand in 3x3 window {pressure.mean():.2f}, peak {pressure.max()} vs capacity 6. "
            f"Average nearest distance {d[:, 0].mean():.2f} um, gap to next candidate {(d[:, 1] - d[:, 0]).mean():.2f} um."
        )
        stats = dict(
            nets=n,
            pads=len(c),
            groups=len(labels),
            peak_demand=int(max(pop)),
            competing_nets=int(sum(demand > 1)),
            neighbors_152=round(float(cnt[1].mean()), 2),
            max_neighbors_152=int(cnt[1].max()),
            rho=rho,
        )
        return cls(
            names,
            xy,
            w,
            h,
            msg,
            stats,
            raw,
            logits,
            risk,
            signature,
            neighbors,
            g,
        )
