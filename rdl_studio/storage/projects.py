import hashlib
import json
import os
import threading
import time
import uuid
from contextvars import ContextVar
from pathlib import Path

from sqlalchemy import (
    Column,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    insert,
    select,
    update,
)

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(os.getenv("RDL_DATA", ROOT / "state")).resolve()
BASE.mkdir(exist_ok=True, parents=True)
SAMPLES = ROOT / "samples"
DATA = BASE / "cases"
DATA.mkdir(exist_ok=True)
DB = create_engine(
    os.getenv("DATABASE_URL", f"sqlite:///{BASE.as_posix()}/studio.db"),
    pool_pre_ping=True,
)
meta = MetaData()
owner = ContextVar("workspace", default="offline")
recovery = Table(
    "workspace_recovery",
    meta,
    Column("owner", String(64), primary_key=True),
    Column("digest", String(64), unique=True, nullable=False),
)
table = Table(
    "projects",
    meta,
    Column("id", String(32), primary_key=True),
    Column("owner", String(64), nullable=False, index=True),
    Column("pending", String(32), nullable=True, index=True),
    Column("doc", Text, nullable=False),
    Column("brief", Text, nullable=False),
)
lock = threading.RLock()


def now():
    return int(time.time() * 1000)


def uid():
    return uuid.uuid4().hex


def packed(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def digest(obj):
    return hashlib.sha256(packed(obj).encode()).hexdigest()


def folder(c):
    return DATA / c["id"] / "problem"


def brief(c):
    return dict(
        id=c["id"],
        name=c["name"],
        kind=c["kind"],
        time=c["time"],
        status=c["status"],
        n=len(c.get("meta", {}).get("nets", [])),
        valid=(c.get("best") or {}).get("valid"),
        count=len(c["experiments"]),
        input=c["input"],
    )


def save(c, new=False):
    from storage import private_files as objects

    dirty = bool(objects.BASE_URL and (new or c["status"] in ("done", "error")))
    columns = dict(doc=packed(c), brief=packed(brief(c)))
    if dirty:
        columns["pending"] = uid()
    with lock, DB.begin() as con:
        q = (
            insert(table).values(id=c["id"], owner=owner.get())
            if new
            else update(table).where(
                table.c.id == c["id"], table.c.owner == owner.get()
            )
        )
        if con.execute(q.values(**columns)).rowcount == 0:
            raise KeyError(c["id"])
    if dirty:
        objects.wake.set()


def load(cid):
    with DB.connect() as con:
        s = con.execute(
            select(table.c.doc).where(table.c.id == cid, table.c.owner == owner.get())
        ).scalar_one_or_none()
    if s is None:
        raise KeyError(cid)
    return json.loads(s)


def listing():
    with DB.connect() as con:
        rows = (
            con.execute(select(table.c.brief).where(table.c.owner == owner.get()))
            .scalars()
            .all()
        )
    return sorted(map(json.loads, rows), key=lambda x: -x["time"])


def initialize():
    meta.create_all(DB)
    with DB.connect() as con:
        entries = con.execute(select(table.c.owner, table.c.brief)).all()
    for workspace, raw in entries:
        b = json.loads(raw)
        if b["status"] in ("done", "error"):
            continue
        token = owner.set(workspace)
        try:
            c = load(b["id"])
            c.update(
                status="done" if c.get("best") else "error",
                stage="재시작으로 중단됐습니다. 마지막 검산 결과를 보존했습니다.",
            )
            record(c, "재시작 감지 · 중단된 계산 확인 필요")
            save(c)
        finally:
            owner.reset(token)


def new_doc(name, kind, src):
    return dict(
        id=uid(),
        name=name,
        kind=kind,
        input=src,
        time=now(),
        status="queued",
        stage="입력 데이터 확인 중",
        turns=[],
        experiments=[],
        best=None,
        reference=None,
        events=[],
        proposal=None,
    )


def record(c, what, **data):
    c["events"].append(dict(at=now(), title=what, **data))


def step(c, what):
    c.update(stage=what, status="running")
    save(c)


def finish(c):
    c.update(status="done", stage="", time=now())
    save(c)
