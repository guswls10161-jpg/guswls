"""Keep the HTTP worker, local storage and optional tunnel independent of one another."""

import json
import logging
from logging.handlers import RotatingFileHandler
import os
import socket
import time

from config.settings import ROOT, PORT, LOGS, RUNTIME, SETTINGS, load
from . import database
from .cloudflare_tunnel import Tunnel, invalidate
from .model_runtime import environment
from .processes import (
    PID,
    SHARE,
    STOP,
    RELOAD,
    WEB_STOP,
    PYTHON,
    alive,
    launch,
    setup,
    write,
)

log = logging.getLogger("studio.supervisor")


def start_server(db):
    # The supervisor retains its own listening ports and database. Each replacement
    # worker gets a fresh snapshot of the model, solver and learning settings.
    updated = load()
    if (
        any(updated[key] != SETTINGS[key] for key in ("database", "sharing"))
        or updated["server"]["port"] != PORT
    ):
        raise RuntimeError("Restart required for database or port changes")
    SETTINGS.update(updated)
    env, plan = environment(db)
    log.info("Starting web/API on %s, %s", PORT, plan["reason"] or "Qwen + verified repair")
    WEB_STOP.unlink(missing_ok=True)
    return launch(
        [str(PYTHON), "-B", "-s", "-X", "utf8", "-u", str(ROOT / "run_all.py"), "web"],
        "web",
        env,
    )


def run():
    setup()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        handlers=[
            RotatingFileHandler(
                LOGS / "supervisor.log",
                encoding="utf8",
                maxBytes=1_000_000,
                backupCount=3,
            )
        ],
    )
    lock = socket.socket()
    if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
        lock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    try:
        lock.bind(("127.0.0.1", PORT + 1))
    except OSError:
        log.warning(
            "Another supervisor or application is using the guard port %s", PORT + 1
        )
        return
    if alive():
        log.error(
            "Another RDL Studio is already listening on this port. No processes changed."
        )
        return
    STOP.unlink(missing_ok=True)
    RELOAD.unlink(missing_ok=True)
    write(PID, str(os.getpid()))
    tunnel = Tunnel()
    server = None
    db = None
    last_check = 0
    next_try = 0
    ready = False
    try:
        invalidate(
            "공유 준비 중"
            if SHARE.is_file()
            else "공유가 꺼져 있습니다. share.cmd로 시작하세요."
        )
        while not STOP.exists():
            now = time.monotonic()
            if not SHARE.exists() and tunnel.proc:
                tunnel.stop()
            if RELOAD.exists():
                if server and server.poll() is None:
                    log.info("Reloading web worker. Keeping active tunnel.")
                    WEB_STOP.touch()
                    server.wait()
                server = None
                RELOAD.unlink(missing_ok=True)
                ready = False
                next_try = 0
            if server and server.poll() is not None:
                log.warning(
                    "Web worker exited with %s. See logs/web.log", server.returncode
                )
                server = None
                ready = False
                next_try = now + 5
            if now >= next_try:
                try:
                    if db is None or (
                        now - last_check > 45
                        and (not database.healthy() or (server and not alive()))
                    ):
                        db = database.start()
                        last_check = now
                        log.info("Database ready: %s", database.MODE)
                    elif now - last_check > 45:
                        last_check = now
                    if server is None:
                        with socket.socket() as sock:
                            if sock.connect_ex(("127.0.0.1", PORT)) == 0:
                                raise RuntimeError(f"Port {PORT} already in use")
                        server = start_server(db)
                    if alive():
                        if not ready:
                            ready = True
                            log.info("Web and database ready on %s", PORT)
                            write(
                                RUNTIME / "web_ready.json",
                                json.dumps(
                                    {
                                        "pid": server.pid,
                                        "port": PORT,
                                        "database": database.MODE,
                                        "metrics_port": SETTINGS["sharing"][
                                            "metrics_port"
                                        ],
                                        "time": time.time(),
                                    }
                                ),
                            )
                        try:
                            tunnel.tick()
                        except Exception as exc:
                            log.warning(
                                "Tunnel retry: %s. See logs/tunnel.log",
                                type(exc).__name__,
                            )
                            next_try = now + 10
                    else:
                        ready = False
                except Exception as exc:
                    log.error(
                        "Starting database/web failed (%s). See database.log and web.log.",
                        type(exc).__name__,
                    )
                    next_try = now + 12
            time.sleep(2)
    finally:
        try:
            tunnel.stop()
            if server and server.poll() is None:
                WEB_STOP.touch()
                server.wait()
            if STOP.is_file():
                database.stop()
        finally:
            for f in (PID, STOP, WEB_STOP, RELOAD, RUNTIME / "web_ready.json"):
                f.unlink(missing_ok=True)
            lock.close()
            log.info("Stopped")
