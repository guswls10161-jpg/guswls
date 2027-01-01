"""Exercise desktop controls in an isolated CPU-only copy. No external sharing.

Run from the Studio folder with runtime/python/python.exe -B -s -m tests.desktop_sandbox.
The sandbox and logs remain under runtime for inspection. No process is killed.
"""

import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

from config.settings import ROOT, SETTINGS


def choose_port():
    # The supervisor also binds PORT+1. Never use the operator's configured ports.
    reserved = {
        SETTINGS["server"]["port"],
        SETTINGS["server"]["port"] + 1,
        SETTINGS["sharing"]["metrics_port"],
        3131,
        3141,
        39441,
        55441,
        55442,
    }
    for _ in range(100):
        port = 41000 + secrets.randbelow(7000)
        if reserved.intersection((port, port + 1, port + 2)):
            continue
        try:
            with (
                socket.socket() as web,
                socket.socket() as guard,
                socket.socket() as metrics,
            ):
                for offset, sock in enumerate((web, guard, metrics)):
                    sock.bind(("127.0.0.1", port + offset))
                return port
        except OSError:
            continue
    raise RuntimeError("No available loopback port group")


def make_copy(port):
    if not (ROOT / "desktop/control.py").is_file():
        raise RuntimeError("desktop/control.py is required")
    area = Path(tempfile.mkdtemp(prefix="desktop_check_", dir=ROOT / "runtime"))
    print("Sandbox:", area, flush=True)
    for name in ("runtime", "state", "appdata"):
        (area / name).mkdir()
    for name in ("run_all.py", "routing_worker.py", "config/studio.toml"):
        (area / name).parent.mkdir(exist_ok=True)
        shutil.copyfile(ROOT / name, area / name)
    for package in (
        "api",
        "config",
        "desktop",
        "diagnostics",
        "intelligence",
        "operations",
        "routing",
        "storage",
        "workflows",
    ):
        for src in (ROOT / package).rglob("*"):
            if not src.is_file() or "tests" in src.parts or src.is_symlink():
                continue
            if src.suffix not in {".py", ".json", ".npz", ".dll", ".safetensors"}:
                continue
            dest = area / src.relative_to(ROOT)
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(src, dest)
    (area / "config/local.toml").write_text(
        f"[server]\nport = {port}\n[sharing]\nmetrics_port = {port + 2}\n"
        "[database]\nmode = 'sqlite'\n[model]\nmode = 'cpu'\n[learning]\nenabled = false\n",
        encoding="utf8",
    )
    return area


def wait_for(predicate, explanation, timeout=90):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            value = predicate()
            if value:
                return value
        except (OSError, ValueError):
            pass
        time.sleep(0.35)
    raise TimeoutError(explanation)


def main():
    port = choose_port()
    area = make_copy(port)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.upper().startswith(
            ("RDL_", "SUPABASE_", "CLOUDFLARE_", "TUNNEL_", "PYTHON")
        )
        and k.upper() != "DATABASE_URL"
    }
    env.update(
        APPDATA=str(area / "appdata"),
        LOCALAPPDATA=str(area / "appdata"),
        RDL_SAMPLE="0",
        RDL_PREHEAT="0",
        PYTHONUTF8="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    python = [sys.executable, "-B", "-s", "-X", "utf8"]
    proc = dict(
        cwd=area, env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
    )
    # Refuse to start any controller unless module discovery resolves to the copy.
    preflight = (
        "from config.settings import ROOT, PORT, SETTINGS; from pathlib import Path; "
        "from importlib.util import find_spec; "
        "assert ROOT == Path.cwd().resolve(); "
        "assert Path(find_spec('desktop.control').origin).resolve() == ROOT / 'desktop/control.py'; "
        f"assert PORT == {port}; "
        "assert SETTINGS['database']['mode'] == 'sqlite' and SETTINGS['model']['mode'] == 'cpu'"
    )
    subprocess.run(python + ["-c", preflight], **proc, check=True, timeout=15)
    ready = area / "runtime/web_ready.json"
    supervisor = area / "runtime/supervisor.pid"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def control(action):
        if action not in {"start", "reload", "stop"}:
            raise ValueError(action)
        subprocess.run(
            python + ["-m", "desktop.control", action], **proc, check=True, timeout=190
        )

    def worker():
        stamp = json.loads(ready.read_text("utf8"))
        if stamp["port"] != port or stamp["database"] != "sqlite":
            raise AssertionError("Wrong port or database")
        with opener.open(
            f"http://127.0.0.1:{port}/api/health?models=1", timeout=2
        ) as r:
            status = json.load(r)
        if (
            status.get("instance") != "rdl-studio"
            or status.get("status") != "ok"
            or status.get("database") != "sqlite"
            or status.get("training")
            or status.get("qwen") == "ready"
        ):
            raise AssertionError("Unexpected sandbox health")
        if (area / "state/sharing.enabled").exists() or (
            area / "runtime/public_host.txt"
        ).exists():
            raise AssertionError("Sharing must stay disabled")
        return stamp["pid"]

    def stopped():
        with socket.socket() as sock:
            sock.settimeout(1)
            return (
                not (supervisor.exists() or ready.exists())
                and sock.connect_ex(("127.0.0.1", port)) != 0
            )

    if not stopped():
        raise RuntimeError("Sandbox port is no longer free")
    try:
        control("start")
        first = wait_for(worker, "Local web worker did not start")
        owner = supervisor.read_text("utf8")
        control("reload")
        wait_for(lambda: worker() != first, "Reload did not replace the web worker")
        if owner != supervisor.read_text("utf8"):
            raise AssertionError("Reload replaced the supervisor")
        if not (area / "state/studio.db").is_file():
            raise AssertionError("No sandbox SQLite file")
        control("stop")
        wait_for(stopped, "Supervisor or worker is still active")
    finally:
        # Emergency graceful shutdown is confined to this run's own request file.
        if supervisor.exists():
            (area / "runtime/stop.request").touch()
            wait_for(stopped, "Sandbox shutdown still pending")
    print(f"PASS: start -> reload -> stop on 127.0.0.1:{port} (CPU, SQLite, private)")


if __name__ == "__main__":
    main()
