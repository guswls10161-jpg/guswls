"""Recompute new cases from the three input files. Existing projects are untouched."""

import hashlib
import shutil
import routing
from storage.projects import (
    SAMPLES,
    digest,
    finish,
    folder,
    new_doc,
    record,
    save,
    step,
)
from .attachments import check
from .precision_run import from_raw_inputs
from .job_queue import launch
from .components import SEED
from pathlib import Path
from .result_selection import imported, summary
from .routing_gateway import run
from .conversation import chat


def new_case(name, kind, src, inputs, routes, extras=None, prompt="", blocking=False):
    check(
        len(inputs) == 3
        and {"micro_bump.csv", "C4_candidate.csv"} <= inputs.keys()
        and all(Path(n).name == n for n in inputs)
        and sum(n.endswith((".yaml", ".yml")) for n in inputs) == 1,
        "좌표 CSV 두 개와 문제 YAML이 필요합니다.",
    )
    c = new_doc(name, kind, src)
    path = folder(c)
    path.mkdir(parents=True)
    try:
        for n, b in inputs.items():
            (path / n).write_bytes(b)
        c["meta"] = routing.validate_input(path)
        if routes is not None:
            c["best"] = imported(path, routes, "imported")
        raw = {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(path.iterdir())
        }
        record(c, "입력 검증 완료", sha256=raw, source=src)
        # A previous public route/bound is never an input to a new calculation.
        # Existing project records can still show archived evidence as such.
        c["proof"] = None
        if routes is not None:
            c["precision"] = {"status": "imported"}
            record(
                c,
                "사용자가 첨부한 배선 검산 · 새 탐색 및 증명 생략",
                result=summary(c["best"]),
                route_sha=digest(routes),
            )
        else:
            c["stage"] = "원본 배선 계산 대기 중"
    except Exception:
        shutil.rmtree(path.parent)
        raise
    save(c, True)
    if blocking:
        prepare(c, extras, prompt)
    else:
        launch(
            c, prepare, extras, prompt,
            precision=routes is None and not (extras or prompt),
        )
    return c["id"]


def sample(k, blocking=False):
    check(k in samples(), "공개 문제 이름이 올바르지 않습니다.")
    p = SAMPLES / k
    return new_case(
        k.replace("_", " ").title()[:-1] + "0" + k[-1],
        "sample",
        k,
        {f.name: f.read_bytes() for f in p.iterdir() if f.suffix in (".yaml", ".csv")},
        None,
        blocking=blocking,
    )


def samples():
    return [s + "_" + str(i) for s in ["small", "medium", "large"] for i in [1, 2, 3]]


def prepare(c, files, prompt):
    from intelligence.graph import Board

    board = Board.load(folder(c), scores=False)
    c["diagnosis"] = dict(counts=board.stats)
    record(c, "입력 기판의 단자와 전선 확인", counts=board.stats)
    if not c["best"]:
        from_raw_inputs(c)
    if not c["best"]:
        # Nonregular boards, worker errors or no usable prefix. A single
        # bounded run uses exactly the same physical repair as expert edits.
        step(c, "일반 단자 배정 후 경로 복구 및 이중 검산 중")
        candidate = run(folder(c), "priority")
        c["best"] = candidate
        trial = dict(mode=candidate["mode"],valid=candidate["valid"],
                     missing=len(candidate["missing"]),objective=candidate["objective"],
                     calls=candidate["calls"],seconds=candidate["seconds"],
                     input_sha=c["meta"]["signature"],route_sha=digest(candidate["routes"]),
                     assignment=candidate["details"]["assignment"]["source"],seed=SEED)
        c["initial_search"] = dict(trials=[trial],calls=trial["calls"],
                                   elapsed_s=trial["seconds"],selected=trial["mode"])
        stage = "검산 통과" if candidate["valid"] else "미완성"
        c["precision"]["steps"].append(dict(label="일반 배정 및 경로 복구",status=stage,
                                            **{k:trial[k] for k in ("valid","missing","objective","calls","seconds")}))
        c["precision"].update(selected="repair",summary="일반 단자 배정 및 경로 복구 · "+stage)
        record(c,"일반 배정 및 복구 검산",**c["initial_search"])
    record(
        c,
        "초기 경로 검산",
        result=summary(c["best"]),
        seed=c["best"].get("details", {}).get("seed"),
        route_sha=digest(c["best"]["routes"]),
    )
    if files or prompt:
        chat(c, prompt, [], None, files or [])
    else:
        finish(c)
