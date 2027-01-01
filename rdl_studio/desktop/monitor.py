"""Private read-only checks for the local desktop panel. Never return a token or project content."""

import ctypes
from ctypes import wintypes
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import http.cookiejar
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import time
import urllib.request

from config.settings import LOCAL, SETTINGS, STATE, RUNTIME
from operations import processes as ops


def number(path):
    try:
        return int(path.read_text("ascii").strip())
    except (OSError, ValueError):
        return 0


def alive(pid):
    if not pid:
        return False
    if os.name != "nt":
        return True
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    api.OpenProcess.restype = wintypes.HANDLE
    api.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
    ]
    api.CloseHandle.argtypes = [wintypes.HANDLE]
    h = api.OpenProcess(0x1000, False, pid)
    if not h:
        return False
    try:
        n = wintypes.DWORD(4096)
        name = ctypes.create_unicode_buffer(n.value)
        if not api.QueryFullProcessImageNameW(h, 0, name, ctypes.byref(n)):
            return False
        return Path(name.value).parent == Path(sys.executable).parent and Path(
            name.value
        ).name.lower() in ("python.exe", "pythonw.exe")
    finally:
        api.CloseHandle(h)


def local_json():
    try:
        obj = json.loads(ops.get(LOCAL + "/api/health?models=1", 2) or "{}")
        if obj.get("instance") == "rdl-studio" and obj.get("status") == "ok":
            return obj
    except (ValueError, OSError, AttributeError):
        pass
    return {}


def invite():
    if not ops.SHARE.exists():
        return None
    try:
        domain = ops.EDGE.read_text(encoding="ascii").strip()
        link = ops.INVITE.read_text(encoding="utf-8-sig").splitlines()[0]
        key = (STATE / "invite.key").read_text("ascii").strip()
        if (
            re.fullmatch(r"[a-z0-9-]+\.trycloudflare\.com", domain)
            and re.fullmatch(r"[A-Za-z0-9_-]{30,128}", key)
            and link == "https://" + domain + "/join/" + key
        ):
            return domain, link
    except (OSError, ValueError, IndexError):
        pass
    return None


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def public_check():
    # Only contact the current tunnel. Never follow arbitrary redirects or create a project.
    pair = invite()
    if not pair:
        return {"ok": False, "description": "초대 주소가 아직 준비되지 않았습니다."}
    domain, link = pair
    try:
        cookies = http.cookiejar.CookieJar()
        client = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            NoRedirect(),
            urllib.request.HTTPCookieProcessor(cookies),
        )
        try:
            with client.open(link, timeout=7):
                raise ValueError("unexpected response")
        except urllib.error.HTTPError as exc:
            with exc:
                if exc.code != 303 or exc.headers.get("Location") != "/":
                    raise ValueError("unexpected redirect")
        with client.open("https://" + domain + "/api/health", timeout=7) as response:
            body = json.loads(response.read(4096))
            if (
                body.get("instance") != "rdl-studio"
                or body.get("status") != "ok"
                or pair != invite()
            ):
                raise ValueError("wrong service")
        return {"ok": True, "description": "초대 링크로 외부 접속을 확인했습니다."}
    except Exception:
        return {
            "ok": False,
            "description": "외부 접속을 확인하지 못했습니다. 연결 상태를 확인한 뒤 다시 시도하세요.",
        }


def counts(database):
    # Only status totals. No user names, messages, network addresses or files.
    query = "SELECT count(*) FROM projects WHERE brief::json->>'status' IN ('queued','running')"
    try:
        if database == "supabase":
            from operations import database_config

            if not database_config.DBFILE.is_file():
                return -1
            import psycopg

            with psycopg.connect(
                host="127.0.0.1",
                port=55441,
                user="rdl_api",
                dbname="postgres",
                password=database_config.config()["APP_SECRET"],
                connect_timeout=2,
                options="-c default_transaction_read_only=on -c statement_timeout=1200",
            ) as db:
                return db.execute(query).fetchone()[0]
        if database == "sqlite":
            with closing(
                sqlite3.connect(
                    (STATE / "studio.db").as_uri() + "?mode=ro", uri=True, timeout=0.5
                )
            ) as db:
                return db.execute(query.replace("brief::json", "brief")).fetchone()[0]
    except Exception:
        pass
    return -1


def snapshot():
    cfg = SETTINGS
    database = cfg["database"]["mode"]
    supervisor = alive(number(ops.PID))
    share = ops.SHARE.exists()
    ready = {}
    try:
        ready = json.loads((RUNTIME / "web_ready.json").read_text("utf8"))
    except (OSError, ValueError):
        pass
    with ThreadPoolExecutor(max_workers=4) as pool:
        http = pool.submit(local_json)
        storage = (
            pool.submit(ops.get, "http://127.0.0.1:55442/status", 1.4)
            if database == "supabase"
            else None
        )
        metrics = (
            pool.submit(
                ops.get, f"http://127.0.0.1:{cfg['sharing']['metrics_port']}/ready", 1.4
            )
            if share
            else None
        )
        conn = pool.submit(counts, database) if supervisor else None
        health = http.result()
        jobs = conn.result() if conn else -1
        bucket = storage is None or storage.result() is not None
        tunnel = metrics is not None and metrics.result() is not None
    same = (
        supervisor
        and alive(ready.get("pid", 0))
        and ready.get("port") == cfg["server"]["port"]
    )
    live = bool(health) and same
    link = invite() if live and tunnel and share else None
    uptime = max(0, int(time.time() - ready.get("time", time.time()))) if live else 0
    gpu = health.get("qwen", "") if live else ""
    return dict(
        url=LOCAL,
        supervisor=supervisor,
        live=live,
        foreign=bool(health) and not same,
        port=cfg["server"]["port"],
        mode=database,
        stopping=ops.STOP.exists() and supervisor,
        reloading=ops.RELOAD.exists() and supervisor,
        uptime=uptime,
        worker=ready.get("pid", 0) if live else 0,
        jobs=jobs,
        storage=bucket,
        db=bool(health) and health.get("database", "") or "",
        gpu=gpu,
        device=health.get("gpu", ""),
        verified=health.get("verified", 0),
        gpu_enabled=cfg["model"]["mode"] != "cpu",
        training_enabled=cfg["learning"]["enabled"],
        pipeline=health.get("pipeline", "") if live else "",
        repair_learning=live and health.get("repair_learning") is True,
        boards=health.get("boards", 0) if live else 0,
        sharing=share,
        tunnel=bool(link),
        host=link[0] if link else "",
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["public"]:
        print(json.dumps(public_check()))
    elif sys.argv[1:] == ["copy"]:
        # Only the visible operator can request the invite via this short-lived local pipe.
        link = invite()
        if not link:
            sys.exit(1)
        print(link[1])
    else:
        print(json.dumps(snapshot()))
