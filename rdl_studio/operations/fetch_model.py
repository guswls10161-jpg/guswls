"""Fetch only the pinned Qwen3-8B public data files. Never load remote code."""

import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

revision = "b968826d9c46dd6066d109eabc6255188de91218"
files = json.loads(
    Path(__file__).with_name("qwen_files.json").read_text(encoding="utf8")
)


def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(root, check=False):
    root.mkdir(exist_ok=True, parents=True)
    for name, checksum in files.items():
        dest = root / name
        print(name, flush=True)
        if dest.exists():
            if sha(dest) != checksum:
                raise ValueError(
                    f"Unexpected checksum for {name}. Keep existing weights separate from this revision."
                )
            continue
        if check:
            raise ValueError(f"Missing {name}")
        part = dest.with_suffix(dest.suffix + ".partial")
        for attempt in range(5):
            try:
                pos = part.stat().st_size if part.exists() else 0
                if pos and sha(part) == checksum:
                    break
                req = urllib.request.Request(
                    f"https://huggingface.co/Qwen/Qwen3-8B/resolve/{revision}/{name}",
                    headers={"Range": f"bytes={pos}-"} if pos else {},
                )
                with urllib.request.urlopen(req, timeout=180) as resp:
                    append = bool(
                        pos
                        and resp.status == 206
                        and resp.headers.get("Content-Range", "").startswith(
                            f"bytes {pos}-"
                        )
                    )
                    with part.open("ab" if append else "wb") as out:
                        while data := resp.read(4 * 1024 * 1024):
                            out.write(data)
                if sha(part) == checksum:
                    break
                part.unlink()
                raise IOError("SHA-256 mismatch")
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(2 + attempt * 2)
        part.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("target", type=Path)
    p.add_argument("--verify", action="store_true")
    opt = p.parse_args()
    fetch(opt.target, opt.verify)
