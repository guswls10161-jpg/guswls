"""Build board-specific context and reserve verified claims for the application's records."""

import re
from . import dialogue
from .intent import _clean

LABELS = {
    "fixed": "C4 고정",
    "priority": "막힌 전선 우선",
    "reassign": "C4 재배정",
    "alternate": "대체 단자 탐색",
    "avoid": "영역 우회",
}
DETAILS = {
    "fixed": "C4를 유지하고 표시한 전선부터 연결합니다.",
    "priority": "C4는 고정한 채 막힌 전선과 표시한 전선을 먼저 배선합니다.",
    "reassign": "혼잡과 실패를 반영해 C4를 다시 배정합니다.",
    "alternate": "주변의 다른 C4 후보와 배선 경로를 함께 비교합니다.",
    "avoid": "표시 영역을 지나는 비용을 높여 우회를 유도합니다. 통과를 금지하지는 않습니다.",
}


def _korean_reply(text):
    """Filter corrupt model output both at the API boundary and in old history."""
    return bool(
        isinstance(text, str)
        and len(re.findall(r"[가-힣]", text)) >= 2
        and not re.search(r"(.)\1{7,}|(.{2,36}?)\2{5,}|�|<\|", text)
    )


def _optimality(ctx):
    cost, ref = ctx.get("objective"), ctx.get("reference_objective")
    if ctx.get("valid") is False or ctx.get("missing"):
        return (
            "현재 배선은 모든 제약을 통과하지 못했습니다. 먼저 유효한 배선을 확보해야 합니다."
        )
    if ctx.get("proven") and ctx.get("valid") and cost is not None:
        return (
            f"현재 기판의 배선은 비용 {cost:,.4f}로 팀이 검증한 전역 최적해입니다. "
            "검산을 통과했고 증명된 비용 하한에 도달했습니다. 단자 위치나 제약이 바뀌면 새로 검증해야 합니다."
        )
    if cost is not None and ref is not None and cost > ref + 1e-6:
        return (
            "현재 배선은 전역 최적해가 아닙니다. 같은 기판에서 검산을 통과한 "
            f"이전 최고 해의 비용은 {ref:,.2f}로 현재 비용 {cost:,.2f}보다 "
            f"{cost - ref:,.2f} 낮습니다."
        )
    return (
        "현재 입력에는 확인된 전역 최적성 증명이 없습니다. 설계 제약을 모두 "
        "통과해도 더 낮은 비용의 경로가 없다고 단정할 수 없습니다."
    )


def _context(board, data, focus, region):
    history = [
        dict(
            role=h.get("role"), content=_clean(h.get("content", ""), 380), topic=h.get("topic")
        )
        for h in (data.get("history") or [])[-12:]
        if isinstance(h, dict)
        and h.get("role") in ("assistant", "user")
        and (h["role"] != "assistant" or _korean_reply(h.get("content")))
    ]
    return {
        "전체 전선 수": board.stats["nets"],
        "전체 C4 후보 수": board.stats["pads"],
        "신호 그룹 수": board.stats["groups"],
        "미연결 전선 수": data.get("missing"),
        "설계 제약 통과": data.get("valid"),
        "최적성 증명 확인": bool(data.get("proven")),
        "목적함수": round(data["objective"], 4) if data.get("objective") is not None else None,
        "꺾임 수": data.get("bends"),
        "전체 길이 µm": round(data["length"], 4) if data.get("length") is not None else None,
        "가장 가까운 C4 후보가 겹치는 전선 수 (배정 전 가정)": board.stats["competing_nets"],
        "표시된 전선 수": len(focus),
        "표시 전선 일부": focus[:16],
        "표시 구역(µm)": region,
        "첨부 자료 처리 요약": [_clean(a, 100) for a in (data.get("attachments") or [])[:8]],
        "이전 대화": history,
        "선택한 전선의 실제 경로 정보(최대 8개)": {
            k: data["routes"][k] for k in focus[:8] if k in data.get("routes", {})
        },
        "직전 검증의 실측값": data.get("comparison", []),
        "실패와 복구 기록": data.get("recovery_summary"),
        "직전 검증 학습 반영": data.get("learned"),
    }


def _fallback(board, ctx, preferred, message):
    missing, objective = ctx.get("missing"), ctx.get("objective")
    if re.search(r"최적(?!화)|최소\s*비용|더\s*좋은\s*해", message):
        return _optimality(ctx)
    if re.search(r"(학습|파인튜닝|가중치)", message):
        return (
            "동의한 비교에서 검산을 통과하고 기존 결과를 개선한 수정만 복구 제안에 반영합니다. "
            "질문 원문은 학습하지 않으며 같은 사례는 한 번만 반영합니다."
        )
    if re.search(r"(목적함수|규칙|제약|평가)", message):
        return (
            "모든 전선이 연결되고 설계 제약을 통과해야 합니다. 유효한 해끼리는 "
            "총 길이(µm) + 25 × 꺾임 수를 비교하며 낮을수록 좋습니다."
            + (
                f" 현재 비용은 {objective:,.3f}입니다."
                if objective is not None and not missing
                else ""
            )
        )
    status = f"전선 {len(board.names):,}개, C4 후보 {board.stats['pads']:,}개입니다."
    if missing is not None:
        status += f" 미연결은 {int(missing)}개입니다."
    if objective is not None and not missing:
        status += f" 현재 비용은 {objective:,.3f}입니다."
    return (
        status + " "
        "전선을 표시하고 ‘여기부터 다시 배선해 줘’라고 입력하면 비교 전략을 준비합니다."
    )


def answer_chat(
    *, board, context, message, result, model, topic, clarification, storage, preferred, request
):
    reply = result.get("reply")
    if clarification:
        reply, model = clarification, "전선·영역 확인"
    elif storage:
        topic, model = "board", "작업실 · 저장과 학습 기준"
        reply = (
            "질문과 답변은 이 작업실의 DB에 저장돼요. 대화 원문으로 모델을 훈련하지는 않아요. "
            "공동 학습에 동의하면 검산 후 개선이 확인된 수정 사례만 반영해요. "
            "기존 배선과 동률이거나 실패한 제안은 학습에서 제외해요."
        )
    elif topic == "board" and "proven" in context and "최적성 판단 근거" in request["context"]:
        reply, model = (
            _optimality(context),
            ("검산값 · 최적성 증명" if context["proven"] else "검산값 · 증명 여부"),
        )
    elif topic == "social" and not _korean_reply(reply):
        if dialogue.GREETING.fullmatch(dialogue.compact(message)):
            reply = "안녕하세요! 반가워요."
        else:
            reply = "지금은 대화 모델의 답변을 받지 못했어요. 잠시 후 다시 말씀해 주세요."
        model = "대화 모델 대기 · 기본 안내"
    elif not _korean_reply(reply):
        reply = _fallback(board, context, preferred, message)
        model = "검산값 · 규칙 답변"
    if (
        not clarification
        and not storage
        and topic == "board"
        and context.get("comparison")
        and re.search(r"(이번|직전|방금|지난|지난번|비교|실험|결과|최저|가장 낮)", message)
        and re.search(r"(얼마|비용|전략|결과|승자|최저|가장 낮|어느|누가)", message)
        and not re.search(r"(왜|이유|원인|다음|원리)", message)
    ):
        valid = [x for x in context["comparison"] if x["유효"]]
        if valid:
            low = min(x["비용"] for x in valid)
            leaders = [x["구분"] + "(" + x["방식"] + ")" for x in valid if x["비용"] == low]
            reply = (
                "직전 실험의 최저 비용은 "
                + format(low, ",.4f")
                + "입니다. "
                + ", ".join(leaders)
                + (" 공동 최저입니다." if len(leaders) > 1 else " 전략이 가장 낮았습니다.")
            )
        else:
            reply = "직전 실험에서는 세 전략 모두 검산을 통과하지 못해 유효한 비용을 비교할 수 없습니다."
        model = "실험 기록 · 검산값 조회"
    return reply, model, topic


def proposal(*, focus, region, expert, preferred, alternative, reason, inferred):
    target = (
        f"선택한 전선 {len(focus):,}개를"
        if focus
        else ("표시한 영역을" if region else "전체 배선을")
    )
    detail = DETAILS[expert]
    if not focus and not region:
        if expert == "fixed":
            detail = "C4는 고정하고 혼잡한 전선부터 연결합니다."
        elif expert == "priority":
            detail = "C4는 고정하고 막히거나 우회가 긴 전선부터 연결합니다."
    reply = (
        f"{target} 대상으로 ‘{LABELS[expert]}’ 전략을 준비했습니다. "
        f"{detail}\n{reason}\n‘{LABELS[alternative]}’ 전략을 대안으로 두고 "
        "현재 배선을 보존한 채 두 수정을 같은 복구 엔진으로 검산합니다."
    )
    if inferred:
        x1, y1, x2, y2 = region
        reply += f"\n왼쪽 아래를 원점으로 ({x1}, {y1})~({x2}, {y2}) µm 영역을 사용합니다."
    return reply
