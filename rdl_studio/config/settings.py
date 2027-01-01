"""Read local settings before importing any database or model module."""

from pathlib import Path
import os
import tomllib

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime"
STATE = ROOT / "state"
LOGS = RUNTIME / "logs"


def load():
    with (ROOT / "config/studio.toml").open("rb") as f:
        cfg = tomllib.load(f)
    local = ROOT / "config/local.toml"
    if local.is_file():
        with local.open("rb") as f:
            for section, values in tomllib.load(f).items():
                if section not in cfg or not set(values) <= set(cfg[section]):
                    raise ValueError(f"Unknown local setting in {section}")
                cfg[section].update(values)
    if cfg["database"]["mode"] not in ("sqlite", "supabase", "external"):
        raise ValueError("database.mode: sqlite, supabase, external")
    if cfg["model"]["mode"] not in ("auto", "cpu", "gpu"):
        raise ValueError("model.mode: auto, cpu, gpu")
    if not 0 <= cfg["learning"]["hour"] <= 23:
        raise ValueError("learning.hour must be 0..23")
    port = cfg["server"]["port"]
    metrics = cfg["sharing"]["metrics_port"]
    if (
        not 1024 <= port <= 65534
        or not 1024 <= metrics <= 65535
        or metrics in (port, port + 1)
    ):
        raise ValueError("Invalid or overlapping web and tunnel metrics ports")
    return cfg


def resolve(value):
    return (ROOT / Path(os.path.expandvars(value)).expanduser()).resolve()


SETTINGS = load()
PORT = SETTINGS["server"]["port"]
LOCAL = f"http://127.0.0.1:{PORT}"
