"""The web boundary. Only parsed, bounded ASK boards can reach the native code."""

import csv
import hashlib
import json
import math
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

import shapely as sh
import yaml

from . import exact_geometry, same_net_check, spacing_checks

SPEC = {
    "delta": 4,
    "d_micro": 24,
    "d_C4": 40,
    "d_via": 8,
    "sc": {"micro": 48, "C4": 152},
    "sc_via": {"micro": 20, "C4": 28, "via": 12},
    "sc_wire": {"micro": 18, "C4": 26, "via": 10, "wire": 8},
}
CHECKS = ["Shapely 연속 거리·배선 규칙 통과", "정수 기하·동일 전선·목적함수 검산 통과"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


class Loader(yaml.SafeLoader):
    def compose_node(self, parent, index):
        if self.check_event(yaml.AliasEvent):
            raise ValueError("YAML 별칭을 사용할 수 없습니다.")
        self.depth = getattr(self, "depth", 0) + 1
        self.total = getattr(self, "total", 0) + 1
        require(self.depth <= 12 and self.total <= 2048, "YAML 구조가 너무 복잡합니다.")
        result = super().compose_node(parent, index)
        self.depth -= 1
        return result

    def construct_mapping(self, node, deep=False):
        data = super().construct_mapping(node, deep)
        require(
            all(type(k) is str for k in data) and len(node.value) == len(data),
            "YAML 키가 중복되거나 올바르지 않습니다.",
        )
        return data


def _size(path, maximum):
    require(
        path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= maximum,
        f"{path.name} 파일이 없거나 크기가 허용 범위를 벗어납니다.",
    )


def _rows(file, names, limit):
    _size(file, 4 * 1024**2)
    with file.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f, strict=True)
        header = next(rows, [])
        require(
            len(names) == len(header) and set(header) == set(names),
            f"{file.name}의 열을 확인하세요. {', '.join(names)}",
        )
        for line, row in enumerate(rows, 2):
            require(line <= limit + 1, f"{file.name}의 행 수가 너무 많습니다.")
            if not row:
                continue
            require(
                len(row) == len(header) and all(0 < len(v) <= 48 for v in row),
                f"{file.name} {line}행 형식이 올바르지 않습니다.",
            )
            rec = dict(zip(header, row))
            yield [rec[key] for key in names]


def _point(x, y, w, h):
    require(
        re.fullmatch(r"[0-9]{1,6}", x) and re.fullmatch(r"[0-9]{1,6}", y),
        "좌표는 음이 아닌 정수여야 합니다.",
    )
    xx, yy = int(x), int(y)
    require(
        0 <= xx <= w and 0 <= yy <= h and xx % 4 == yy % 4 == 0,
        f"좌표 ({xx}, {yy})가 배선판 또는 4 µm 격자를 벗어납니다.",
    )
    return xx, yy


def _bound(v, lo, hi):
    return type(v) in (float, int) and lo <= v <= hi and math.isfinite(v)


class Case:
    def __init__(self, folder):
        root = Path(folder)
        configs = [f for f in root.iterdir() if f.suffix.lower() in {".yaml", ".yml"}]
        require(len(configs) == 1, "문제 설정 YAML 한 개가 필요합니다.")
        config = configs[0]
        _size(config, 65536)
        self.cfg = cfg = yaml.load(config.read_text("utf-8-sig"), Loader=Loader)
        objectives = ["routing_length (minimization)", "num_bends (minimization)"]
        require(
            cfg.get("schema_version", 1) == 1
            and cfg.get("objectives", objectives) in (objectives, objectives[::-1])
            and set(cfg["routing"]) == {"rho", "sigma"},
            "ASK 배선 문제의 목적함수 또는 제약 형식을 확인하세요.",
        )
        self.width, self.height = w, h = cfg["layout"]["W"], cfg["layout"]["H"]
        require(
            all(type(v) is int and 304 <= v <= 10000 and v % 4 == 0 for v in (w, h)),
            "배선판 크기는 각 축 304 ~ 10,000 µm인 4의 배수여야 합니다.",
        )
        self.eta = cfg["eta"]
        require(
            cfg["layout"]["L"] == 4 and self.eta == 25 and cfg["spec"] == SPEC,
            "지원하는 설계 규격은 ASK 4층 배선, 4 µm 격자, 꺾임 비용 25입니다.",
        )
        require(
            (cfg["placement"]["q"], cfg["placement"]["p"]) == (3, 6),
            "C4 밀도 규칙은 3×3 영역당 최대 6개입니다.",
        )
        sig = cfg["signal"]
        require(type(sig["K"]) is int and 1 <= sig["K"] <= 64, "그룹 수가 올바르지 않습니다.")
        counts = {f"G{i}": sig[f"G{i}"] for i in range(1, sig["K"] + 1)}
        require(
            all(type(v) is int and v > 0 for v in counts.values())
            and type(sig["N"]) is int
            and sig["N"] == sum(counts.values()) <= 1200,
            "신호선 수와 그룹 수를 확인하세요. 최대 1,200개를 지원합니다.",
        )
        rho, skew = cfg["routing"]["rho"], cfg["routing"]["sigma"]
        require(
            set(rho) == {"M1", "M2", "M3", "M4"} and set(skew).issubset(counts),
            "routing의 층별·그룹별 제한값을 확인하세요.",
        )
        for g in counts:
            skew.setdefault(g, None)
        self.rho = rho["M1"]
        require(
            _bound(self.rho, 0.0, 1.0)
            and all(v is None or _bound(v, 0.0, 1.0) for v in [*rho.values(), *skew.values()]),
            "층별 비율과 그룹별 편차는 0 ~ 1 범위 또는 null이어야 합니다. M1은 필수입니다.",
        )
        self.sigma = {k: v for k, v in skew.items() if v is not None}
        self.limits = {k: Fraction(str(v)) for k, v in {**rho, **skew}.items() if v is not None}

        self.term, self.micro, self.c4 = {}, [], []
        for group, ident, x, y in _rows(
            root / "micro_bump.csv", ("group", "micro_id", "micro_x", "micro_y"), 50000
        ):
            pt = _point(x, y, w, h)
            self.micro.append(pt)
            if group != "dummy":
                name = group + "_" + ident
                require(
                    group in counts
                    and re.fullmatch(r"[A-Za-z0-9_-]{1,24}", ident)
                    and name not in self.term,
                    "중복된 전선 또는 올바르지 않은 그룹·전선 번호입니다.",
                )
                self.term[name] = pt
        require(
            Counter(name.split("_")[0] for name in self.term) == counts,
            "micro_bump.csv와 YAML의 그룹별 전선 수가 다릅니다.",
        )
        require(
            len(set(self.micro)) == len(self.micro)
            and len({(x % 48, y % 48) for x, y in self.micro}) == 1,
            "마이크로 범프 위치가 중복되거나 48 µm 배치 격자에 맞지 않습니다.",
        )
        ids = set()
        for ident, x, y in _rows(root / "C4_candidate.csv", ("candidate_id", "C4_x", "C4_y"), 5000):
            require(ident not in ids, "C4 후보 ID가 중복됐습니다.")
            ids.add(ident)
            self.c4.append(_point(x, y, w, h))
        require(
            len(set(self.c4)) == len(self.c4) >= len(self.term),
            "C4 후보가 부족하거나 중복됐습니다.",
        )
        exact_geometry.density(set(), self.c4)
        self.bumps = {0: self.c4, 3: self.micro}
        self.trees = {j: sh.STRtree(sh.points(a)) for j, a in self.bumps.items()}
        # Independent of a filename, comments, or a change in the YAML's key order.
        # Includes terminal order, dummy obstacles, C4, board geometry and constraints.
        params = [w, h, list(self.term.items()), self.micro, self.c4, rho, skew]
        self.signature = hashlib.sha256(
            json.dumps(params, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()


def load_case(problem_dir):
    try:
        return Case(problem_dir)
    except (
        yaml.YAMLError,
        csv.Error,
        KeyError,
        TypeError,
        IndexError,
        AttributeError,
        UnicodeError,
        RecursionError,
        OverflowError,
        OSError,
    ) as exc:
        raise ValueError(
            "ASK 문제 YAML 및 CSV 두 개의 파일 형식과 필수 항목을 확인하세요."
        ) from exc


def validate_input(problem_dir):
    c = load_case(problem_dir)
    nets = [dict(netname=name, x=x, y=y) for name, (x, y) in c.term.items()]
    return dict(
        width=c.width,
        height=c.height,
        nets=nets,
        c4=[list(v) for v in c.c4],
        groups=dict(Counter(k.split("_")[0] for k in c.term)),
        signature=c.signature,
        rho=c.cfg["routing"]["rho"],
        sigma=c.cfg["routing"]["sigma"],
    )


def check_route(r):
    for j, key in enumerate(exact_geometry.LAYERS):
        pts = tuple(tuple(p) for p in r[key])
        if same_net_check.check(pts, 22 if j == 0 else 6, 14 if j == 3 else 6):
            return False
    return True


def verify_case(c, routes):
    require(type(routes) is list and len(routes) == len(c.term), "전선 개수가 일치하지 않습니다.")
    normalized = []
    total_vertices = 0
    total_cells = 0
    for r in routes:
        require(type(r) is dict and set(r) == {"netname", *exact_geometry.LAYERS}, "배선 JSON 형식 오류")
        require(type(r["netname"]) is str and r["netname"] in c.term, "전선 이름 오류")
        nr = {"netname": r["netname"]}
        for layer in exact_geometry.LAYERS:
            require(
                type(r[layer]) is list and 2 <= len(r[layer]) <= 100,
                "한 층에 2개 이상, 100개 이하의 경로점이 필요합니다.",
            )
            nr[layer] = [list(exact_geometry.point(p, c.width, c.height)) for p in r[layer]]
            total_vertices += len(nr[layer])
            for a, b in zip(nr[layer], nr[layer][1:]):
                # Bound the number of spatial index entries created by a long
                # diagonal path, before allocating the all-net clearance index.
                total_cells += (abs(a[0] - b[0]) // 64 + 2) * (abs(a[1] - b[1]) // 64 + 2)
            require(total_vertices <= 64000 and total_cells <= 700000,
                    "배선 경로가 웹 검산 가능한 크기를 초과했습니다.")
        require(check_route(nr), "동일 전선의 자기 간격 또는 꺾임 규칙을 위반했습니다.")
        normalized.append(nr)
    routes = normalized
    a = exact_geometry.polylines(routes, c.width, c.height, c.term, set(c.micro), set(c.c4), c.limits)
    b = spacing_checks.verify(c, routes)
    require(abs(float(a["objective"]) - b["objective"]) < 1e-5, "교차 검산 결과가 다릅니다.")
    return dict(
        length=float(a["length"]),
        objective=float(a["objective"]),
        objective_pair=[a["objective_n"], 4*a["objective_q"]],
        bends=int(a["bends"]),
        valid=True,
        checks=CHECKS.copy(),
        m1_fraction=float(a["m1_fraction"]),
        peak_density=int(a["peak_density"]),
        skew=a["groups"],
    )


def audit(problem_dir, routes):
    try:
        return verify_case(load_case(problem_dir), routes)
    except (TypeError, AttributeError, KeyError, IndexError, OverflowError) as exc:
        raise ValueError("배선 경로 JSON의 필드와 정수 좌표를 확인하세요.") from exc
