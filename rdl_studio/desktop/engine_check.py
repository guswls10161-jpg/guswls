"""One-shot CPU diagnostics for the desktop monitor. No web server or DB."""

from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

SAMPLE = Path(__file__).resolve().parents[1] / "samples" / "small_1"


def check_recovery():
    from intelligence.recovery import Recovery
    from routing import load_case

    # Exercise a missing-wire diagnosis without reading live history or loading a GPU.
    case = load_case(SAMPLE)
    failed = dict(valid=False, missing=[next(iter(case.term))], details=dict(signature=case.signature))
    with TemporaryDirectory(prefix="rdl-recovery-check-") as folder:
        analysis = Recovery(folder).analyze(SAMPLE, failed)
        if (analysis["action"] != "priority" or analysis["verified"] is not False
                or analysis["evidence"]["missing"] != 1 or not analysis["message"]):
            return False, "미연결 예제의 진단 결과 확인 필요"
    return True, "미연결 예제 · 우선 복구 제안"


def check_routing():
    from precision.primary.intervene import solve
    from routing import validate_result
    from routing.native_router import LIBRARY

    # A status check must never trigger a compiler or replace the live DLL.
    if not LIBRARY.is_file():
        return False, "네이티브 배선기 파일 없음"
    raw = solve(SAMPLE, mode="priority", seed=30)
    result = validate_result(SAMPLE, raw, mode="priority", seed=30)
    if result["details"].get("engine") != "precision_repair":
        return False, "복구 엔진 식별값 확인 필요"
    plan = result["details"]["final_milp"]
    if not plan["columns"] or plan["status"] not in {"Optimal", "Time limit reached"}:
        return False, "HiGHS 경로 선택 실패"
    if not result["valid"] or result["missing"] or len(result["checks"]) != 2:
        return False, "배선 연결 또는 검산 실패"
    return True, f"HiGHS · {len(result['routes'])}개 배선 이중 검산"


def diagnose():
    started = time.perf_counter()
    report = {"pipeline": "verification_recovery"}
    for name, check, failure in (
        ("recovery", check_recovery, "기판 또는 복구 진단 모듈 확인"),
        ("routing", check_routing, "HiGHS 또는 경로 복구 엔진 확인"),
    ):
        try:
            ok, detail = check()
        except Exception:
            ok, detail = False, failure
        report[name] = ok
        report[name + "_detail"] = detail
    report["seconds"] = round(time.perf_counter() - started, 3)
    return report


if __name__ == "__main__":
    # These limits apply only to the dedicated diagnostic process.
    sys.dont_write_bytecode = True
    os.environ.update(
        OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1"
    )
    with redirect_stdout(sys.stderr):
        report = diagnose()
    print(json.dumps(report, allow_nan=False))
