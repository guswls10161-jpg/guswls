"""No accounts. An invite opens a separate browser workspace, not a shared session."""

import hashlib, hmac, os, secrets, time, re
from pathlib import Path
from collections import deque, defaultdict
from urllib.parse import urlsplit
from fastapi.responses import JSONResponse, RedirectResponse
from storage.projects import BASE, owner, ROOT


def secret(name):
    fn = BASE / name
    if not fn.exists():
        with fn.open("x", encoding="ascii") as f:
            f.write(secrets.token_urlsafe(32))
    return fn.read_text(encoding="ascii").strip()


KEY = secret("session.key").encode()
INVITE = secret("invite.key")
EDGE = Path(os.getenv("RDL_EDGE_FILE", ROOT / "runtime" / "edge.txt"))
local = set(os.getenv("RDL_HOSTS", "localhost,127.0.0.1,testserver").split(","))
hits = defaultdict(deque)


def charge(key, count, interval=60):
    now = time.monotonic()
    q = hits[key]
    while q and q[0] <= now - interval:
        q.popleft()
    if len(q) >= count:
        return False
    q.append(now)
    if len(hits) > 4096:
        for k in list(hits):
            if not hits[k] or hits[k][-1] < now - 3600:
                del hits[k]
    return True


def sign(s):
    return hmac.new(KEY, s.encode("ascii"), "sha256").hexdigest()


def workspace_cookie(resp, request, ident):
    here = request.url.hostname in local
    resp.set_cookie(
        "rdl-studio" if here else "__Host-rdl-studio",
        ident + "." + sign(ident),
        max_age=180 * 86400,
        httponly=True,
        secure=not here,
        samesite="lax",
        path="/",
    )


def fail(reason, status):
    return JSONResponse(
        {"detail": reason},
        status_code=status,
        headers={
            "Cache-Control": "private, no-store",
            "Referrer-Policy": "no-referrer",
        },
    )


async def boundary(request, call_next):
    host = request.url.hostname or ""
    here = host in local
    if here and ("cf-ray" in request.headers or "cf-connecting-ip" in request.headers):
        return fail("도메인을 확인해 주세요.", 403)
    if not here:
        try:
            edge = EDGE.read_text(encoding="ascii").strip()
        except OSError:
            edge = ""
        if not edge or host != edge:
            return fail("등록된 접속 주소를 확인하세요.", 403)
    path = request.url.path
    name = "rdl-studio" if here else "__Host-rdl-studio"
    value = request.cookies.get(name, "")
    ident, _, mac = value.partition(".")
    valid = bool(
        re.fullmatch(r"[0-9a-f]{48}(?:[0-9a-f]{16})?", ident)
        and re.fullmatch("[0-9a-f]{64}", mac)
        and hmac.compare_digest(mac, sign(ident))
    )
    join = path.startswith("/join/")
    if join:
        supplied = path[6:]
        if request.method != "GET" or not hmac.compare_digest(
            supplied.encode(), INVITE.encode()
        ):
            return fail("이 초대 링크를 사용할 수 없습니다.", 404)
    if not valid and not (here or join):
        return fail("팀에서 받은 초대 링크로 열어 주세요.", 403)
    if not valid:
        if not here and not charge("joins", 60):
            return fail("잠시 후 접속해 주세요.", 429)
        ident = secrets.token_hex(24)
    # Original identities use 48 hex digits, restored identities carry a signed workspace digest.
    who = ident if len(ident) == 64 else hashlib.sha256(ident.encode()).hexdigest()
    if request.method not in ("GET", "HEAD"):
        origin = request.headers.get("origin")
        if origin and (
            urlsplit(origin).netloc != request.headers.get("host")
            or (not here and urlsplit(origin).scheme != "https")
        ):
            return fail("다른 사이트의 요청입니다.", 403)
        if request.headers.get("x-rdl") != "studio":
            return fail("작업실에서 실행해 주세요.", 403)
        size = request.headers.get("content-length")
        # A tunnel may omit Content-Length on an empty POST. Accept that
        # representation only for bodyless actions and check the actual stream.
        if size is None and request.method == "POST" and re.fullmatch(
            r"/api/(?:samples/[a-z]+_[0-9]+|cases/[a-f0-9]{32}/(?:retry|compare/[a-f0-9]{32})|continuity/export)",
            path,
        ):
            async for chunk in request.stream():
                if chunk:
                    return fail("이 요청에는 첨부 파일을 보낼 수 없습니다.", 413)
            size = "0"
        if not size or not size.isdigit() or len(size) > 9 or int(size) > 24 * 1024**2:
            return fail("전송 용량은 최대 24MB입니다.", 413)
        if not here and (not charge(who, 15) or not charge("writes", 70)):
            return fail("실험 요청이 많습니다. 잠시 후 다시 시도하세요.", 429)
    elif not here and not charge("r" + who, 480):
        return fail("잠시 후 다시 열어 주세요.", 429)
    token = owner.set(who)
    try:
        response = (
            RedirectResponse("/", status_code=303) if join else await call_next(request)
        )
    finally:
        owner.reset(token)
    if (
        not valid
        and "set-cookie" not in response.headers
        and (join or path == "/" or path.startswith("/api/"))
    ):
        workspace_cookie(response, request, ident)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Cache-Control"] = "private, no-store"
    return response
