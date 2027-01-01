"""Recheck the saved wire paths before applying consented corrections."""
import logging
import os
import routing
from storage.projects import digest, finish, folder, now, record, step, uid
from precision.primary.intervene import assignment_digest, start_plan
from .attachments import check
from .components import SEED, advisor, MODES
from .result_selection import better, summary
from .routing_gateway import run


def compare(c, learn=False):
    p, prev = c["proposal"], c["best"]
    path = folder(c)
    case = routing.load_case(path)
    key = digest(prev["routes"])
    check(p.get("pipeline") == "verification_recovery" and key == p["starting_route_sha"]
          and case.signature == c["meta"]["signature"], "시작 배선이 바뀌었습니다. 다시 제안해 주세요.")
    fid, focus, region = p["id"], p["focus"], p["region"]
    step(c, "보존 경로와 검산 기록 대조 중")
    resume = None
    if prev["valid"]:
        audit = routing.audit(path, prev["routes"])
        check(audit["objective_pair"] == prev["objective_pair"], "보관한 경로의 비용이 다릅니다.")
        plan, source = start_plan(case, prev["routes"])
    else:
        resume = prev.get("details", {}).get("resume_plan")
        plan, source = (resume,"resumed_plan") if resume else start_plan(case, None)
    start = assignment_digest(plan)
    anchor = prev["routes"] if prev["valid"] else None
    preserved = dict(prev, mode="baseline", calls=0, seconds=0, focus=[],
                     details=dict(signature=case.signature, seed=SEED, starting_route_sha=key,
                                  trial_failures=prev.get("details",{}).get("trial_failures",{}),
                                  assignment=dict(source=source,digest=start,anchored=bool(anchor))))
    results = [preserved]
    for i,mode in enumerate((p["expert"], p["ai"]),1):
        step(c, f"{i}/2 · {MODES[mode]} 적용 후 경로 재조합 및 검산 중")
        candidate = run(path,mode,focus,region,anchor,partial=None if anchor else prev["routes"],
                        resume_plan=resume)
        d = candidate["details"]
        check(d.get("engine")=="precision_repair" and d.get("starting_route_sha")==key
              and d["assignment"]["digest"]==start and d["signature"]==case.signature
              and (not anchor or d["incumbent_paths"]==len(anchor)),
              "시작 배선 또는 복구 엔진이 달라 비교를 중단했습니다.")
        results.append(candidate)
    check(routing.load_case(path).signature==case.signature,"비교 중 입력이 변경되었습니다.")
    winner = min(range(3), key=lambda i: better(results[i]))
    top = results[winner]
    if prev.get("proof") or c.get("proof"):
        check(not better(top) < better(prev), "전역 하한과 충돌하여 반영을 중단했습니다.")
    adopt = bool(winner and top["valid"] and better(top) < better(prev))
    eid = digest([case.signature,key,start,SEED,sorted(focus),region,top["mode"]])
    record(c,"보존 경로에서 두 가지 수정 검산",seed=SEED,turn=fid,
           calls=[r["calls"] for r in results], starting_route_sha=key,
           route_sha=[digest(r["routes"]) for r in results], outcomes=[summary(r) for r in results])
    learning = dict(updated=False, revision=p["revision"], reason="학습 미동의",consent=learn is True)
    if learn is True:
        if os.getenv("RDL_REPAIR_LEARNING","1") != "1":
            learning.update(reason="운영 설정에서 개선 사례 학습이 꺼져 있습니다.")
        elif not adopt:
            learning.update(reason="검산된 개선이 없어 사례 학습에서 제외했습니다.")
        else:
            step(c, "검산된 개선 사례의 중복 및 학습 조건 확인 중")
            try:
                learning.update(advisor.recovery.learn(eid,path,preserved,top["mode"],top,
                                                      focus=focus,region=region))
            except Exception:
                logging.exception("Failed to store improvement")
                learning.update(reason="학습 오류 · 검산한 배선은 유지했습니다.")
    if adopt:
        c["best"] = top
        c["proof"] = None
    rec = dict(id=fid,at=now(),pipeline=p["pipeline"],before=summary(prev),focus=focus,
               region=region,mark=p["mark"],results=results,adopted=adopt,winner=winner,
               event_id=eid,model=p["model"],policy_revision=p["revision"],report=p.get("report"),
               scores={},learning=learning,seed=SEED,starting_assignment=start,starting_route_sha=key)
    c["experiments"].append(rec)
    record(c,"비교 완료",turn=fid,adopted=adopt,learning=learning,retained=summary(c["best"]))
    if adopt:
        title = "전문가 제안" if winner==1 else "복구 제안"
        body = f"{title}을 검산하고 반영했습니다. 비용은 {top['objective']:,.4f}입니다."
        if prev["valid"]:
            body += f" 기존보다 {prev['objective']-top['objective']:,.4f} 낮아졌습니다."
    elif prev.get("proof"):
        body = f"두 제안을 검산하고 증명된 최적해를 유지했습니다. 비용은 {prev['objective']:,.4f}입니다."
    else:
        body = "개선된 유효 배선을 찾지 못해 기존 경로를 그대로 유지했습니다."
    if learn:
        body += " " + learning["reason"]
    c["turns"].append(dict(role="assistant",id=uid(),at=now(),text=body,
                           model="정밀 경로 복구 · 이중 검산",experiment=fid))
    c["proposal"] = None
    finish(c)
