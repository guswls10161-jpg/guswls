"""One entry point for operators. CPU/GPU and web modules are loaded on demand."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import webbrowser

ROOT = Path(__file__).resolve().parent
PORTABLE = ROOT / "runtime/python/python.exe"


def wait_until(predicate, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.6)
    return False


def main():
    os.chdir(ROOT)
    if (
        os.name == "nt"
        and PORTABLE.is_file()
        and Path(sys.executable).resolve().parent != PORTABLE.parent
    ):
        return subprocess.call(
            [
                str(PORTABLE),
                "-B",
                "-s",
                "-X",
                "utf8",
                str(Path(__file__).resolve()),
                *sys.argv[1:],
            ]
        )
    from operations.processes import (
        PID,
        STOP,
        RELOAD,
        SHARE,
        EDGE,
        INVITE,
        LOCAL,
        LOGS,
        alive,
        setup,
        start_supervisor,
        write,
    )

    cli = argparse.ArgumentParser(description="RDL Studio")
    cli.add_argument(
        "command",
        nargs="?",
        default="start",
        choices=[
            "start",
            "share",
            "unshare",
            "reload",
            "stop",
            "status",
            "check",
            "test",
            "enable-autostart",
            "disable-autostart",
            "supervise",
            "web",
        ],
    )
    cli.add_argument("--no-browser", action="store_true")
    args = cli.parse_args()
    mode = args.command
    setup()
    if mode == "supervise":
        from operations.supervisor import run

        run()
        return 0
    if mode == "web":
        from operations.web_server import serve

        serve()
        return 0
    if mode in ("status", "check"):
        from diagnostics.health_check import report

        return report(deep=mode == "check")
    if mode == "test":
        return subprocess.call(
            [
                sys.executable,
                "-s",
                "-B",
                "-m",
                "pytest",
                "-q",
                "tests",
                "routing",
                "intelligence/tests",
            ]
        )
    if mode in ("enable-autostart", "disable-autostart"):
        if os.name != "nt":
            cli.error("Automatic sign-in startup is a Windows feature")
        return subprocess.call(
            [
                "powershell.exe",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(ROOT / "operations/windows_startup.ps1"),
            ]
            + (["-Remove"] if mode.startswith("disable") else [])
        )
    if mode in ("unshare", "stop"):
        SHARE.unlink(missing_ok=True)
        EDGE.unlink(missing_ok=True)
        write(INVITE, "공유가 꺼져 있습니다. share.cmd로 시작하세요.\n", "utf-8-sig")
        if mode == "unshare":
            print("외부 공유를 해제했습니다. 로컬 작업은 유지됩니다.")
            return 0
        if PID.is_file():
            STOP.touch()
            if not wait_until(lambda: not PID.exists(), 150):
                print("정리 중이거나 서버 상태 확인이 필요합니다.", LOGS)
                return 1
        print("작업실을 종료했습니다. 저장 기록은 유지됩니다.")
        return 0
    if alive() and not PID.exists():
        cli.error(
            "이 포트를 다른 작업실이 이미 사용합니다. config/local.toml에서 port를 바꿔 주세요."
        )
    if mode == "reload":
        # Detect incompatible plugin changes before stopping a working server.
        from diagnostics.health_check import modules, check_recovery
        from config.settings import SETTINGS, PORT

        try:
            modules()
            check_recovery()
            stamp = LOGS.parent / "web_ready.json"
            if PID.is_file() and stamp.exists():
                last = json.loads(stamp.read_text(encoding="utf8"))
                if (
                    last.get("port") != PORT
                    or last.get("database", SETTINGS["database"]["mode"])
                    != SETTINGS["database"]["mode"]
                    or last.get("metrics_port", SETTINGS["sharing"]["metrics_port"])
                    != SETTINGS["sharing"]["metrics_port"]
                ):
                    cli.error(
                        "DB나 포트를 변경할 때는 stop.cmd 실행 후 start.cmd로 다시 시작하세요."
                    )
        except Exception as exc:
            cli.error(
                f"교체 전 검사 실패. 기존 서버를 유지합니다. {type(exc).__name__} {exc}"
            )
    if mode == "share":
        from operations.cloudflare_tunnel import verified_binary

        if not verified_binary():
            cli.error("Cloudflare 실행 파일을 확인하세요. run_all.py check")
        SHARE.touch()
    if mode == "reload" and alive() and PID.exists():
        before = (
            (LOGS.parent / "web_ready.json").stat().st_mtime_ns
            if (LOGS.parent / "web_ready.json").is_file()
            else 0
        )
        RELOAD.touch()
        if not wait_until(
            lambda: (
                (LOGS.parent / "web_ready.json").is_file()
                and (LOGS.parent / "web_ready.json").stat().st_mtime_ns > before
                and not RELOAD.exists()
            ),
            180,
        ):
            print("모듈 갱신 대기 중입니다.", LOGS)
            return 1
    elif not alive():
        print("저장소와 웹 작업실을 준비하는 중입니다.", flush=True)
        start_supervisor()
    if not wait_until(alive, 180):
        print("시작 지연 또는 오류입니다. check_status.cmd와 로그를 확인하세요.", LOGS)
        return 1
    print("이 PC에서 열기", LOCAL)
    if mode == "share":

        def ready():
            try:
                host = EDGE.read_text(encoding="ascii").strip()
                return bool(host) and INVITE.read_text(encoding="utf-8-sig").startswith(
                    "https://" + host + "/join/"
                )
            except OSError:
                return False

        if wait_until(ready, 115):
            print("초대 파일 첫 줄 전체를 팀에만 공유하세요.", INVITE)
            if not args.no_browser and hasattr(os, "startfile"):
                os.startfile(str(INVITE))
        else:
            print("연결을 계속 시도합니다. runtime/logs/tunnel.log를 확인하세요.")
            return 1
    elif not args.no_browser:
        webbrowser.open(LOCAL)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
