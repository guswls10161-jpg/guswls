"""Optional cross-host recovery. The invite still gates all public endpoints."""

import hashlib
import secrets
import re
from fastapi import APIRouter, Request, Response, HTTPException
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from sqlalchemy import select, delete, insert
from storage.projects import DB, lock, owner, recovery
from .guest_access import workspace_cookie

continuity = APIRouter(prefix="/api/continuity")


@continuity.post("/export")
def issue():
    raw = b"RDL-STUDIO-PRIVATE-" + secrets.token_urlsafe(32).encode("ascii")
    digest = hashlib.sha256(raw).hexdigest()
    with lock, DB.begin() as conn:
        conn.execute(delete(recovery).where(recovery.c.owner == owner.get()))
        conn.execute(insert(recovery).values(owner=owner.get(), digest=digest))
    return Response(
        raw + b"\n",
        media_type="application/octet-stream",
        headers={"Content-Disposition": 'attachment; filename="rdl-workspace.rdlkey"'},
    )


def lookup(raw):
    with DB.connect() as conn:
        return conn.execute(
            select(recovery.c.owner).where(
                recovery.c.digest == hashlib.sha256(raw).hexdigest()
            )
        ).scalar_one_or_none()


@continuity.post("/restore")
async def restore(request: Request):
    if int(request.headers.get("content-length", "0")) > 1024:
        raise HTTPException(413, "개인 복구 파일만 선택하세요.")
    raw = (await request.body()).strip()
    who = None
    if re.fullmatch(rb"RDL-STUDIO-PRIVATE-[a-zA-Z0-9_-]{43}", raw):
        who = await run_in_threadpool(lookup, raw)
    if not who:
        raise HTTPException(
            403, "올바른 복구 파일이 아닙니다. 가장 최근에 저장한 파일을 확인하세요."
        )
    response = JSONResponse({"ok": True})
    workspace_cookie(response, request, who)
    return response
