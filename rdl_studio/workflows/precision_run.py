"""Keep a valid solution independent of proof and model availability."""
import logging
from time import monotonic

from storage.projects import folder, record, step
from .job_queue import analyze_in_order
from .optimality import checked


def from_raw_inputs(c):
    started = monotonic()
    path = folder(c)
    def progress(text):
        if text != c.get("stage"):
            record(c, text, elapsed_s=round(monotonic() - started, 3))
            step(c, text)

    progress("CSV·YAML로 정밀 단자 배정 준비 중")
    result = None
    try:
        from precision.gateway import solve
        candidate = solve(path, progress=progress, diagnose=analyze_in_order)
        if candidate is None:
            status = "unsupported"
        elif candidate.get("valid"):
            progress("계산한 경로와 검증 기록 최종 대조 중")
            result = checked(path, candidate, c["meta"]["signature"])
            status = "proved" if result.get("proof") else "feasible"
        else:
            result = candidate
            status = "incomplete"
    except Exception:
        logging.exception("Precision run for %s failed", c["id"])
        status = "failed"

    info = c["precision"] = dict(status=status,pipeline="verification_recovery",
                                 elapsed_s=round(monotonic()-started,3),steps=[])
    c["proof"] = None
    if result is None:
        text = ("정밀 배정을 지원하지 않는 입력입니다." if status == "unsupported"
                else "정밀 계산 또는 검산을 마치지 못했습니다.")
        info["steps"].append(dict(label="정밀 배정 및 검산",status="중단",reason=text))
        record(c,text,**info)
        return
    c["best"] = result
    c["proof"] = result.get("proof")
    details = result["details"]
    report = details.get("report") or {}
    info.update(selected=details["chosen"], math_cost=details.get("mathematical"),
                qwen=bool(report.get("qwen")), steps=details["steps"],
                failures=details["failures"], proof_s=details["timings"].get("prove"),
                replay_s=details["timings"].get("replay"))
    if report:
        c["diagnosis"]["analysis"] = report
    message = {"proved":"배선 검산과 전역 최적성 확인을 완료했습니다.",
               "feasible":"설계 제약을 통과했습니다. 전역 최적성은 미확인입니다.",
               "incomplete":f"복구 후에도 {len(result['missing'])}개 전선이 연결되지 않았습니다."}[status]
    if details["chosen"] != "mathematical":
        cause = info["steps"][0].get("reason", "")
        action = " → ".join(x["label"] for x in info["steps"][1:] if x["label"] != "실패 원인 분석")
        message = f"{cause} → {action}. {message}"
    info["summary"] = message
    record(c,message,proof=c["proof"],**info)

