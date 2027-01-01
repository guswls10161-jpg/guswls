"""Optional private Supabase stack. SQLite is the portable default."""

from config.settings import SETTINGS, ROOT
from .processes import LOGS, HIDDEN, setup, launch, probe
from . import database_config
import os, shutil, subprocess, time

MODE = SETTINGS["database"]["mode"]
STORAGE = "http://127.0.0.1:55442/status"


def docker_cmd():
    distro = SETTINGS["database"].get("wsl_distribution", "").strip()
    if distro:
        if os.name != "nt" or not shutil.which("wsl.exe"):
            raise RuntimeError("The configured local database requires WSL")
        return ["wsl.exe", "-d", distro, "-u", "root", "--exec", "docker"]
    if shutil.which("docker"):
        return ["docker"]
    if os.name == "nt" and shutil.which("wsl.exe"):
        return ["wsl.exe", "--", "docker"]
    raise RuntimeError("Docker or a WSL Docker engine is required for Supabase")


def invoke(args, timeout=30):
    setup()
    with (LOGS / "database.log").open("ab") as out:
        return (
            subprocess.run(
                args,
                cwd=ROOT,
                creationflags=HIDDEN,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=out,
                timeout=timeout,
            ).returncode
            == 0
        )


def compose(action):
    docker = docker_cmd()
    if not invoke(docker + ["version", "--format", "{{.Server.Version}}"]):
        if docker[0] != "wsl.exe" or action == "stop":
            raise RuntimeError("Start Docker and see runtime/logs/database.log")
        wsl = docker[:-1]
        if not invoke(wsl + ["which", "dockerd"]):
            raise RuntimeError("Docker Engine missing in configured WSL")
        engine = launch(wsl + ["dockerd", "--log-level=warn"], "docker_engine")
        for _ in range(30):
            time.sleep(2)
            if invoke(docker + ["version", "--format", "{{.Server.Version}}"]):
                break
            if engine.poll() is not None:
                raise RuntimeError("Docker startup exited. See runtime/logs/docker_engine.log")
        else:
            raise RuntimeError("Docker startup timeout")
    opts = (
        ["up", "-d", "--wait", "--wait-timeout", "140"]
        if action == "start"
        else ["stop"]
    )
    if not invoke(
        docker
        + [
            "compose",
            "--env-file",
            "state/supabase.env",
            "-f",
            "operations/supabase.yaml",
        ]
        + opts,
        600,
    ):
        raise RuntimeError("Supabase startup failed. See runtime/logs/database.log")


def start():
    if MODE == "sqlite":
        return {"RDL_DB_LABEL": "SQLite · 로컬"}
    if MODE == "external":
        if not os.getenv("DATABASE_URL"):
            raise RuntimeError("Set DATABASE_URL for external mode")
        return {
            key: os.environ[key]
            for key in (
                "DATABASE_URL",
                "RDL_STORE_KEY",
                "RDL_STORE_URL",
                "RDL_DB_LABEL",
            )
            if key in os.environ
        }
    database_config.config()
    compose("start")
    database_config.init_db()
    return database_config.app_env()


def healthy():
    return MODE != "supabase" or probe(STORAGE)


def stop():
    if MODE == "supabase" and (ROOT / "state/supabase.env").is_file():
        compose("stop")
