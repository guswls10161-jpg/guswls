"""Immutable checkpoint paths. Only an accepted manifest is visible to inference."""

import hashlib
import json
import os
import re
import uuid
from pathlib import Path

WEIGHTS = Path(__file__).resolve().parent / "weights"
ROOT = WEIGHTS.parents[1]
ORIGINAL = {
    "gnn": "e301877303944b83b42627595aae4cfde742b288b067060f0d89cbaaa6af86eb",
    "qwen": "9d415490851d85bb2b81e9bd7c6ccb8df9e35067b1d366e9cb01c841e15a0c3a",
}
CHOICES = ("fixed", "alternate", "reassign")


def put(path, obj):
    tmp = path.with_suffix("." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8"
    )
    os.replace(tmp, path)


def read(path):
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bank_dir(policy_root=None):
    if policy_root is None:
        policy_root = Path(os.getenv("RDL_DATA", ROOT / "state")) / "policy"
    return Path(os.getenv("RDL_CHECKPOINT_DIR") or Path(policy_root) / "continual").resolve()


def active():
    root = bank_dir()
    entry = read(root / "active.json")
    if not entry:
        return WEIGHTS, ORIGINAL
    if entry.get("approved") is not True:
        raise ValueError("model not approved")
    version = entry["version"]
    if not re.fullmatch("m[0-9a-f]{16}", version):
        raise ValueError("bad model version")
    folder = root / "candidates" / version
    if (folder / "adapter/adapter_config.json").read_bytes() != (
        WEIGHTS / "adapter/adapter_config.json"
    ).read_bytes():
        raise ValueError("adapter config changed")
    return folder, entry["sha256"]
