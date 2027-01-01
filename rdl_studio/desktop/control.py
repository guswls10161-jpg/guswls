"""Local-only operator actions for the Windows app. All service changes use run_all.py."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tomllib

from config import settings
from operations import processes as ops

ACTIONS = (
    "start",
    "stop",
    "reload",
    "share",
    "unshare",
    "enable-autostart",
    "disable-autostart",
)
OPTIONS = {
    "gpu-on": ("model", "mode", '"auto"'),
    "gpu-off": ("model", "mode", '"cpu"'),
    "training-on": ("learning", "enabled", "true"),
    "training-off": ("learning", "enabled", "false"),
}


def edit_option(text, section, key, value):
    # Only two fields are editable. Preserve any other settings and comments.
    lines = text.splitlines(keepends=True)
    start = next(
        (
            i
            for i, line in enumerate(lines)
            if re.fullmatch(r"\s*\[" + section + r"\]\s*(?:#.*)?", line.rstrip())
        ),
        None,
    )
    if start is None:
        out = text.rstrip() + f"\n\n[{section}]\n{key} = {value}\n"
    else:
        end = next(
            (
                i
                for i in range(start + 1, len(lines))
                if lines[i].lstrip().startswith("[")
            ),
            len(lines),
        )
        for i in range(start + 1, end):
            if re.match(r"^\s*" + key + r"\s*=", lines[i]):
                part = lines[i].partition("#")
                lines[i] = (
                    f"{key} = {value}"
                    + (("  #" + part[2].rstrip()) if part[1] else "")
                    + "\n"
                )
                break
        else:
            lines[start] = lines[start].rstrip() + "\n"
            lines.insert(start + 1, f"{key} = {value}\n")
        out = "".join(lines)
    new = tomllib.loads(out)
    old = tomllib.loads(text)
    old.setdefault(section, {})[key] = tomllib.loads("value=" + value)["value"]
    if new != old:
        raise ValueError("설정 파일 형식을 확인해 주세요.")
    return out


def service(action):
    if action not in ACTIONS:
        raise ValueError("지원하지 않는 작업입니다.")
    cmd = [
        str(ops.PYTHON),
        "-s",
        "-B",
        "-X",
        "utf8",
        "-u",
        str(settings.ROOT / "run_all.py"),
        action,
        "--no-browser",
    ]
    return subprocess.call(cmd, cwd=settings.ROOT, creationflags=ops.HIDDEN)


def update_option(action):
    if action not in OPTIONS:
        raise ValueError("알 수 없는 옵션입니다.")
    live = ops.alive()
    if live and not ops.PID.exists():
        raise RuntimeError("다른 폴더에서 실행한 서버입니다.")
    if action == "gpu-on":
        from operations.model_runtime import free_gpu

        memory, cap = free_gpu()
        if memory is None or cap < 8 or memory < 17408:
            raise RuntimeError("GPU 여유 메모리 17 GiB와 BF16 지원을 확인하세요.")
    target = settings.ROOT / "config/local.toml"
    old = target.read_text(encoding="utf-8") if target.exists() else ""
    new = edit_option(old, *OPTIONS[action])
    if old == new:
        return 0
    ops.write(target, new)
    try:
        settings.load()
        if live and service("reload") != 0:
            raise RuntimeError("설정을 적용하지 못해 원래 설정을 복구했습니다.")
    except Exception:
        if target.read_text(encoding="utf-8") == new:
            ops.write(target, old)
        raise
    print("설정을 적용했습니다." if live else "다음에 시작할 때 적용합니다.")
    return 0


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=(*ACTIONS, *OPTIONS))
    action = cli.parse_args().action
    ops.setup()
    try:
        if action in OPTIONS:
            return update_option(action)
        if action == "unshare":
            result = service(action)
            if result == 0 and ops.PID.exists():
                import time
                from operations.cloudflare_tunnel import METRICS

                for _ in range(12):
                    if not ops.probe(f"http://127.0.0.1:{METRICS}/ready"):
                        break
                    time.sleep(0.5)
            return result
        return service(action)
    except (OSError, RuntimeError, ValueError) as exc:
        print(str(exc)[:180], file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
