"""Local-only process helpers shared by supervision, diagnostics and start/stop."""

from pathlib import Path
import json, sys, subprocess, urllib.request, uuid
from config.settings import ROOT, RUNTIME, LOGS, STATE, LOCAL

STOP = RUNTIME / "stop.request"
RELOAD = RUNTIME / "reload.request"
PID = RUNTIME / "supervisor.pid"
WEB_STOP = RUNTIME / "stop_web.request"
INVITE = ROOT / "team_invite.txt"
EDGE = RUNTIME / "public_host.txt"
SHARE = STATE / "sharing.enabled"
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
PYTHON = Path(sys.executable)
if PYTHON.name.lower() == "pythonw.exe":
    PYTHON = PYTHON.with_name("python.exe")


def setup():
    for d in (RUNTIME, LOGS, STATE):
        d.mkdir(parents=True, exist_ok=True)


def write(path, value, encoding="utf8"):
    tmp = path.with_suffix("." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(value, encoding=encoding)
    tmp.replace(path)


def launch(args, name, env=None):
    setup()
    log = LOGS / (name + ".log")
    if log.is_file() and log.stat().st_size > 4 * 1024 * 1024:
        log.replace(log.with_suffix(".previous.log"))
    with log.open("ab") as f:
        return subprocess.Popen(
            args,
            cwd=ROOT,
            env=env,
            creationflags=HIDDEN,
            stdin=subprocess.DEVNULL,
            stdout=f,
            stderr=f,
        )


def get(url, timeout=3):
    try:
        client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with client.open(url, timeout=timeout) as r:
            if r.status == 200:
                return r.read(4096)
    except (ValueError, OSError):
        pass
    return None


def probe(url):
    return get(url) is not None


def alive():
    try:
        return (
            json.loads(get(LOCAL + "/api/health") or "{}").get("instance")
            == "rdl-studio"
        )
    except (ValueError, TypeError):
        return False


def start_supervisor():
    pythonw = PYTHON.with_name("pythonw.exe")
    launch(
        [
            str(pythonw if pythonw.is_file() else PYTHON),
            "-s",
            "-B",
            "-X",
            "utf8",
            str(ROOT / "run_all.py"),
            "supervise",
        ],
        "startup",
    )
