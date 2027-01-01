"""Read-only checks. Never invoke a live conversation, invite, model load or DB write."""

import json, os
from pathlib import Path
from config.settings import SETTINGS, ROOT, LOCAL, LOGS
from config.plugins import get_solver, resolve_target
from operations.processes import SHARE, EDGE, INVITE, get, PID
from operations import model_runtime, database, cloudflare_tunnel


def modules():
    entries = SETTINGS["modules"]
    get_solver(entries["solver"])
    resolve_target(entries["advisor"])
    from intelligence.chat.policy_loader import load_policy

    policy = load_policy(entries["dialogue"])
    policy.compose({"message": "안녕하세요", "context": {}}, "social")
    return " / ".join(entries.values())


def check_recovery():
    from intelligence.recovery import Recovery
    from precision.primary.intervene import run_repair
    from precision.kernel.motif import scan
    from config.settings import STATE

    state = Recovery(STATE / "policy/repairs")
    if not callable(scan) or not callable(run_repair) or not state.status()["available"]:
        raise ValueError("Recovery unavailable")
    check = state.analyze(ROOT / "samples/small_1", {"failure":"missing_plan", "valid":False})
    if check["action"] != "narrow" or check["verified"]:
        raise ValueError("Recovery contract")
    return "조건부 단자 배정 · 실패 분석 · 검산 기록"


def test_core():
    from routing import load_case
    from precision.gateway import solve

    kernel = ROOT / "precision/kernel"
    if not callable(solve) or not all(
        (kernel / name).is_file() for name in ("worker.py", "phases.py", "cut_rules.json", "motif.py", "narrow.py", "recovery_worker.py")
    ):
        raise ValueError("precision engine")
    inputs = {
        load_case(ROOT / "samples" / f"{size}_{index}").signature
        for size in ("small", "medium", "large") for index in (1, 2, 3)
    }
    if len(inputs) != 9:
        raise ValueError("public boards")
    return "정밀 배선·증명 모듈 및 원본 9개 입력 확인"


def weight_check(path):
    from operations.fetch_model import sha, files

    for name, digest in files.items():
        if sha(path / name) != digest:
            raise ValueError(name)
    return f"Qwen3-8B · {len(files)}개 파일 검증"


def report(deep=False):
    failures = []

    def show(level, title, detail):
        print(f"[{level}] {title}  {detail}", flush=True)
        if level == "FAIL":
            failures.append(title)

    def check(title, fn, hint):
        try:
            show("OK", title, fn())
        except Exception as exc:
            show("FAIL", title, f"{type(exc).__name__} · {hint}")

    print("RDL Studio   ", ROOT, flush=True)
    try:
        result = json.loads(get(LOCAL + "/api/health?models=1") or "{}")
    except ValueError:
        result = {}
    live = result.get("instance") == "rdl-studio" and result.get("status") == "ok"
    if live:
        show("OK", "웹 서버", LOCAL + " · " + str(result.get("database")))
        if result.get("model"):
            show(
                "INFO", "실행 중인 모델", result["model"] + " · Qwen " + result["qwen"]
            )
    elif PID.exists():
        show(
            "FAIL",
            "웹 서버",
            "시작 중이거나 응답 없음 · runtime/logs/web.log, supervisor.log",
        )
    else:
        show("INFO", "웹 서버", "정지 · start.cmd")
    db = SETTINGS["database"]["mode"]
    if live and not database.healthy():
        show("FAIL", "저장소", db + " · runtime/logs/database.log")
    else:
        show("OK" if live else "INFO", "저장 방식", db)
    web = (ROOT / "web/out/index.html").is_file() and (ROOT / "web/out/_next").is_dir()
    show(
        "OK" if web else "FAIL",
        "웹 화면",
        "web/out" if web else "web/README.md 빌드 방법 확인",
    )
    check(
        "모듈", modules, "config/studio.toml 또는 config/local.toml의 modules 항목 확인"
    )
    check(
        "실패 진단과 복구",
        check_recovery,
        "intelligence/recovery.py 및 precision/kernel 확인",
    )
    check("배선과 검산", test_core, "precision, routing 및 samples 확인")
    plan = model_runtime.plan()
    # Available VRAM excludes the running model's own allocations.
    if live and result.get("qwen") == "ready":
        show("OK", "Qwen 장치", result.get("gpu", "GPU"))
    else:
        show(
            ("FAIL" if plan["mode"] == "gpu" else "INFO") if plan["reason"] else "OK",
            "시작 조건",
            ("규칙 분석 · " + plan["reason"] if plan["reason"] else "Qwen + 복구 진단"),
        )
    if plan["reason"] and not (live and result.get("qwen") == "ready"):
        show("INFO", "대화 모델", "대기 · state/policy/qwen.log 및 GPU 여유 메모리 확인")
    if live:
        show("INFO", "검산 사례 학습", f"동의한 개선만 반영 · {result.get('boards',0)}건"
             if result.get("repair_learning") else "꺼짐")
    if SHARE.exists():
        show(
            "OK" if EDGE.exists() and live else "INFO",
            "외부 공유",
            INVITE.name
            if EDGE.exists() and live
            else "연결 대기 · runtime/logs/tunnel.log",
        )
    else:
        show("INFO", "외부 공유", "꺼짐 · share.cmd")
    if os.name == "nt":
        startup = (
            Path(os.getenv("APPDATA", ""))
            / "Microsoft/Windows/Start Menu/Programs/Startup/RDL Studio.lnk"
        )
        show(
            "INFO",
            "Windows 로그인 시 실행",
            "바로가기 있음" if startup.exists() else "미등록 · enable_autostart.cmd",
        )
    if deep:
        show(
            "OK" if cloudflare_tunnel.verified_binary() else "FAIL",
            "Cloudflare",
            "runtime/cloudflared.exe",
        )
        print("모델 본체 파일을 읽고 있습니다.", flush=True)
        check(
            "모델 본체",
            lambda: weight_check(Path(plan["weights"])),
            "models/Qwen3-8B 무결성 확인",
        )
    print("로그 폴더", LOGS)
    return int(bool(failures))
