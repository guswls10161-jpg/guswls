"""Turn messages and selections into case-local context and optional proposals."""

import math
from storage.projects import DATA, digest, finish, folder, now, record, step, uid
from .attachments import bounds, check, evidence
from .components import MODES, advisor


def chat(c, prompt, focus, mark, files):
    c["proposal"] = None
    step(c, "전선 좌표와 첨부 자료 확인 중")
    case = c["meta"]
    b = c["best"]
    ids = {x["netname"] for x in case["nets"]}
    region = bounds(mark, case)
    if region and (region[0] >= region[2] or region[1] >= region[3]):
        region = None
    turnid = uid()
    attachments = []
    if files:
        path = DATA / c["id"] / turnid
        path.mkdir()
        attachments = evidence(c, path, files)
    for f in attachments:
        focus = focus + f.get("focus", [])
        if f.get("region") and not region:
            region = f["region"]
    focus = list(dict.fromkeys(focus))
    check(all(n in ids for n in focus), "현재 도면에 없는 전선입니다.")
    if not prompt:
        if focus:
            prompt = "선택한 전선의 배선 순서를 우선해서 다시 배선해 봐."
        else:
            prompt = "현재 배선의 유효성과 개선할 곳을 설명해 줘."
    history = [
        dict(role=r["role"], content=r["text"][:600], topic=r.get("topic"))
        for r in c["turns"][-12:]
    ]
    context = dict(
        valid=b["valid"],
        incumbent=b,
        recovery_summary=(c.get("precision") or {}).get("summary"),
        proven=bool((b.get("proof") or {}).get("verified")),
        reference_objective=(
            c["reference"]["objective"]
            if (c.get("reference") or {}).get("valid")
            else None
        ),
        missing=len(b["missing"]),
        objective=b["objective"],
        length=b["length"],
        bends=b["bends"],
        region=region,
        history=history,
        attachments=[a["note"] for a in attachments],
    )
    context["routes"] = {
        r["netname"]: {
            "C4": r["m1"][0],
            "끝점": r["m4"][-1],
            "길이": round(
                sum(
                    math.dist(a, z)
                    for layer in ("m1", "m2", "m3", "m4")
                    for a, z in zip(r[layer], r[layer][1:])
                ),
                3,
            ),
        }
        for r in b["routes"]
    }
    if c["experiments"]:
        last = c["experiments"][-1]
        context["comparison"] = [
            dict(
                구분=label,
                방식=MODES.get(r["mode"],"보관 배선"),
                유효=r["valid"],
                비용=round(r["objective"], 4) if r["valid"] else None,
                미연결=len(r["missing"]),
            )
            for label, r in zip(["보존 경로", "전문가", "복구 제안"], last["results"])
        ]
        context["learned"] = last.get("learning",{}).get("updated",False)
    turn = dict(
        role="user",
        id=turnid,
        text=prompt,
        at=now(),
        focus=focus,
        mark=mark,
        attachments=attachments,
        region=region,
    )
    c["turns"].append(turn)
    step(c, "메시지를 읽고 답변을 준비하는 중")
    advice = advisor.advise(folder(c), prompt, focus=focus, context=context)
    turn["topic"] = advice.get("classifier", {}).get("topic", "board")
    region = advice.get("region", region)
    if region and not mark:
        mark = dict(
            kind="box", points=[region[:2], region[2:]], layers=["m1", "m2", "m3", "m4"]
        )
        turn.update(mark=mark, region=region)
    final_focus = list(
        dict.fromkeys(focus + [n for n in advice.get("focus", []) if n in ids])
    )
    turn["focus"] = final_focus
    run_intent = advice.get("intent", "run") == "run"
    evidence_keys = ("reason", "report", "classifier", "counts")
    record(
        c,
        "의견 분석",
        turn=turnid,
        model=advice["model"],
        revision=advice["revision"],
        expert=advice["expert"],
        alternative=advice["ai"],
        scores=advice["scores"],
        intent=advice.get("intent"),
        evidence={k: advice.get(k) for k in evidence_keys},
    )
    if run_intent:
        c["proposal"] = dict(
            id=turnid,
            pipeline="verification_recovery",
            report=advice.get("report"),
            starting_route_sha=digest(b["routes"]),
            focus=final_focus,
            region=region,
            mark=mark,
            expert=advice["expert"],
            ai=advice["ai"],
            model=advice["model"],
            scores=advice["scores"],
            revision=advice["revision"],
            advice=advice,
        )
    text = str(advice["reply"])
    if any(a["kind"] == "image" and "region" not in a for a in attachments):
        text = (
            "첨부 이미지는 참고용으로 저장했어요. 자동 좌표를 적용하려면 내려받은 배선도에 빨간색으로 영역을 표시해 주세요.\n"
            + text
        )
    c["turns"].append(
        dict(
            role="assistant",
            text=text,
            topic=turn["topic"],
            model=advice["model"],
            at=now(),
            id=uid(),
            replyTo=turnid,
        )
    )
    finish(c)
