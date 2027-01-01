"""RDL Studio local web app; one worker owns the routing queue and the policy."""

import csv
import io
import json
import os
import re
import threading
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from .guest_access import boundary
from .workspace_recovery import continuity
from workflows.background_tasks import services
from routing import parts as route_parts
from workflows import attachments as att
from workflows.attachments import check
from workflows.application import (
    MODES,
    PRECISION_POOL,
    SCHEDULER,
    advisor,
    chat,
    compare,
    launch,
    mini,
    new_case,
    prepare,
    sample,
    samples,
)
from storage.projects import (
    DATA,
    DB,
    ROOT,
    SAMPLES,
    folder,
    initialize,
    listing,
    load,
    lock,
    now,
    packed,
    save,
)


@asynccontextmanager
async def lifespan(app):
    initialize()
    if os.getenv("RDL_PREHEAT", "1") == "1":
        threading.Thread(target=advisor.warmup, daemon=True).start()
    try:
        with services():
            try:
                yield
            finally:
                # CPU jobs can still need a turn on the GPU queue.
                PRECISION_POOL.shutdown(wait=True)
    finally:
        SCHEDULER.shutdown(wait=True)
        advisor.close()


app = FastAPI(
    title="RDL Studio",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)
app.middleware("http")(boundary)
app.include_router(continuity)


@app.exception_handler(KeyError)
async def missing(req, exc):
    return JSONResponse({"detail": "분석 기록을 찾을 수 없습니다."}, status_code=404)


@app.exception_handler(ValueError)
async def bad(req, exc):
    return JSONResponse({"detail": str(exc)[:240]}, status_code=422)


@app.get("/api/status")
def status():
    cases = listing()
    if not cases and os.getenv("RDL_SAMPLE", "1") == "1":
        with lock:
            if not listing():
                # The browser polls the job. Do not hold the DB lock or the
                # HTTP request open during the full assignment and proof.
                sample("small_1")
            cases = listing()
    return dict(
        cases=cases,
        advisor={**advisor.status(), "repair_learning":os.getenv("RDL_REPAIR_LEARNING", "1")=="1"},
        modes=MODES,
        samples=samples(),
        db=os.getenv("RDL_DB_LABEL", DB.dialect.name),
    )


@app.get("/api/health")
def health(request: Request):
    with DB.connect() as con:
        con.exec_driver_sql("SELECT 1")
    details = {"status": "ok", "database": DB.dialect.name, "instance": "rdl-studio"}
    if (
        request.url.hostname in ("127.0.0.1", "localhost")
        and request.query_params.get("models") == "1"
    ):
        status = advisor.status()
        details.update(
            model=status.get("model", ""),
            qwen=status.get("qwen", ""),
            gpu=status.get("device", ""),
            verified=status.get("verified", 0),
            training=False, pipeline="verification_recovery",
            repair_learning=os.getenv("RDL_REPAIR_LEARNING", "1") == "1",
            hour=int(os.getenv("RDL_TRAIN_HOUR", "3")),
            boards=status.get("continual", {}).get("samples", 0),
        )
    return details


@app.get("/api/cases/{cid}")
def detail(cid: str):
    return mini(load(cid))


@app.get("/api/cases/{cid}/routes")
def routes(cid: str, ver: str = "best"):
    c = load(cid)
    r = c.get(ver) if ver in ("best", "reference") else None
    if re.fullmatch("[0-9a-f]{32}-[012]", ver):
        rec = next((a for a in c["experiments"] if a["id"] == ver[:-2]), None)
        if rec:
            r = rec["results"][int(ver[-1])]
    if not r:
        raise HTTPException(404, "배선 결과가 없습니다.")
    return r["routes"]


def get_free(cid):
    c = load(cid)
    if c["status"] in ("running", "queued"):
        raise HTTPException(409, "진행 중인 계산이 끝나면 다시 시도해 주세요.")
    return c


@app.post("/api/samples/{k}")
def add(k: str):
    if len(listing()) >= 100:
        raise ValueError("분석이 100개에 도달했습니다.")
    return dict(id=sample(k))


@app.post("/api/cases/{cid}/retry")
def retry(cid: str):
    with lock:
        c = get_free(cid)
        check(not c.get("best"), "기존 배선을 보존했습니다. 의견을 다시 입력해 주세요.")
        c.update(status="queued", stage="다시 계산 중")
        save(c)
        launch(c, prepare, [], None, precision=True)
    return {"id": cid}


def process(cid, name, prompt, focus_json, mark_json, parts):
    try:
        files, extras, routes = att.split(parts)
        focus = json.loads(focus_json)
        mark = json.loads(mark_json)
    except (
        UnicodeError,
        csv.Error,
        zipfile.BadZipFile,
        RuntimeError,
        RecursionError,
        json.JSONDecodeError,
        NotImplementedError,
    ):
        raise ValueError("첨부파일 인코딩 또는 데이터 형식이 올바르지 않습니다.")
    check(
        type(focus) is list
        and len(focus) <= 1200
        and all(type(x) is str and len(x) < 50 for x in focus),
        "전선 선택 오류",
    )
    check(len(prompt) <= 3000, "의견은 3,000자까지 입력할 수 있습니다.")
    if not cid or files or routes is not None:
        if len(listing()) >= 100:
            raise ValueError("이 작업실에는 최대 100개의 분석을 저장할 수 있습니다.")
        if cid:
            # Coordinate replacement is a new project; never mutate the reference board.
            prev = load(cid)
            changed_rules = any(k.endswith((".yaml", ".yml")) for k in files)
            for f in folder(prev).iterdir():
                if f.suffix in (".csv", ".yaml", ".yml"):
                    if changed_rules and f.suffix != ".csv":
                        continue
                    files.setdefault(
                        "input_board.yaml" if f.suffix != ".csv" else f.name,
                        f.read_bytes(),
                    )
            name = name or prev["name"] + " · 수정"
        check(
            len(files) == 3,
            "새 문제에는 micro_bump.csv, C4_candidate.csv, YAML이 모두 필요합니다. 이미지와 전선 목록은 배선 화면에서 첨부할 수 있어요.",
        )
        return new_case(
            name or "사용자 배선", "upload", "files", files, routes, extras, prompt
        )
    check(prompt or extras or focus, "의견을 입력하거나 전선을 선택해 주세요.")
    with lock:
        c = get_free(cid)
        check(c.get("best"), "먼저 초기 배선을 실행해 주세요.")
        att.bounds(mark, c["meta"])
        c.update(status="queued", stage="의견 분석 대기 중", time=now())
        save(c)
        launch(c, chat, prompt, focus, mark, extras)
    return cid


@app.post("/api/messages")
async def upload(request: Request):
    async with request.form(
        max_files=12, max_fields=6, max_part_size=512 * 1024
    ) as form:
        parts = []
        for f in form.getlist("files"):
            check(
                isinstance(f, UploadFile) and f.filename and 0 < f.size <= 10 * att.M,
                "파일은 각각 10MB까지 첨부할 수 있습니다.",
            )
            parts.append((Path(f.filename.replace("\\", "/")).name, await f.read()))
        args = [str(form.get(k, "")).strip() for k in ("cid", "name", "text")]
        args[1] = args[1][:46]
        cid = await run_in_threadpool(
            process,
            *args,
            str(form.get("focus", "[]")),
            str(form.get("mark", "null")),
            parts,
        )
    return {"id": cid}


@app.post("/api/cases/{cid}/compare/{pid}")
def compare_now(cid: str, pid: str, learn: bool = False):
    with lock:
        c = get_free(cid)
        check(
            c["proposal"] and c["proposal"]["id"] == pid
            and c["proposal"].get("pipeline") == "verification_recovery",
            "이전 제안은 다시 요청해 주세요. 이미 실행한 제안은 재사용할 수 없습니다.",
        )
        c.update(status="queued", stage="동일 조건 비교 대기 중", time=now())
        save(c)
        launch(c, compare, learn)
    return {"id": cid}


@app.get("/api/cases/{cid}/asset/{tid}/{name}")
def get_asset(cid: str, tid: str, name: str):
    if (
        not re.fullmatch("[a-f0-9]{32}", cid)
        or not re.fullmatch("[a-f0-9]{32}", tid)
        or not re.fullmatch(r"[0-9]{1,2}\.(png|csv)", name)
    ):
        raise HTTPException(404)
    load(cid)
    p = DATA / cid / tid / name
    if not p.is_file():
        raise HTTPException(404)
    return FileResponse(p, filename=name if name.endswith(".csv") else None)


def file(raw, name, media="application/octet-stream"):
    return Response(
        raw,
        media_type=media,
        headers={"Content-Disposition": 'attachment; filename="' + name + '"'},
    )


def zipped(entries):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for k, v in entries:
            z.writestr(k, v)
    return buf.getvalue()


@app.get("/api/samples/{k}/files")
def sample_zip(k: str):
    check(k in samples(), "문제 이름 오류")
    return file(
        zipped(
            [
                (p.name, p.read_bytes())
                for p in (SAMPLES / k).iterdir()
                if p.suffix in (".yaml", ".csv")
            ]
        ),
        k + ".zip",
        "application/zip",
    )


@app.get("/api/cases/{cid}/export/{kind}")
def export(cid: str, kind: str):
    c = load(cid)
    b = c["best"]
    check(b, "먼저 배선을 계산해 주세요.")
    if kind == "map":
        return file(att.map_png(c), "board.png", "image/png")
    if kind == "log":
        return file(packed(c), "experiment.json", "application/json")
    if kind == "routes":
        check(b["valid"], "미완성 배선은 제출할 수 없습니다.")
        return file(packed(b["routes"]), "routing_result.json", "application/json")
    if kind == "csv":
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["netname", "length_um", "bends", "objective"])
        for r in b["routes"]:
            _, _, lengths, bends = route_parts(r)
            s = sum(lengths)
            w.writerow([r["netname"], round(s, 6), bends, round(s + 25 * bends, 6)])
        return file(buf.getvalue(), "nets.csv", "text/csv")
    if kind == "archive":
        rows = [("problem/" + p.name, p.read_bytes()) for p in folder(c).iterdir()]
        rows.append(("experiment.json", packed(c)))
        if b["valid"]:
            rows.append(("solution/routing_result.json", packed(b["routes"])))
        for t in c["turns"]:
            for a in t.get("attachments", []):
                rows.append(
                    ("attachments/" + a["file"], (DATA / cid / a["file"]).read_bytes())
                )
        return file(zipped(rows), "rdl-experiment.zip", "application/zip")
    raise HTTPException(404)


web = ROOT / "web" / "out"
if web.exists():
    app.mount("/", StaticFiles(directory=web, html=True), name="ui")
