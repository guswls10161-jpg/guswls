"""Interpret the user’s request and propose a check using current board evidence."""
from pathlib import Path
import re
import numpy as np

from .chat import dialogue
from .chat.intent import _clean, _resolve_ids, _parse, _text_box, _bounds
from .chat.answers import _context, _optimality, answer_chat, proposal
from .chat.qwen_client import Qwen
from .graph import Board
from .recovery import Recovery

MODES = ("fixed","priority","reassign","alternate","avoid")

class Advisor:
    def __init__(self, state_dir):
        root = Path(state_dir).resolve()
        root.mkdir(parents=True, exist_ok=True)
        self.qwen = Qwen(root)
        self.recovery = Recovery(root / "repairs", qwen=self.qwen)

    def warmup(self):
        self.qwen.warmup()
        return self.status()

    def close(self):
        self.qwen.close()

    def status(self):
        gpu = self.qwen.state == "ready"
        info = self.recovery.status()
        return dict(
            model="Qwen3-8B · 복구 분석" if gpu else "복구 분석 · CPU",
            revision=info["revision"], qwen=self.qwen.state, error=self.qwen.error,
            continual=info, **self.qwen.details,
        )

    def advise(self, problem_dir, message, focus=None, context=None):
        board = Board.load(problem_dir, scores=False)
        context = context or {}
        message = _clean(message, 3000)
        focus, unknown = _resolve_ids(message, focus or [], board.names)
        index = {name: i for i, name in enumerate(board.names)}
        indices = [index[k] for k in focus]
        region = context.get("region")
        inferred = False
        if not region and not indices:
            region = _text_box(board, message)
            inferred = bool(region)
        explicit, match = _parse(message)
        cue = dialogue.hint(message)
        storage = dialogue.storage_question(message) and not dialogue.ACTION.search(
            dialogue.compact(message)
        )
        if cue == "social" or dialogue.is_information(message) or storage:
            explicit, match = "chat", None
        # Recognize concise editing instructions but leave unrelated wording
        # ("점심 메뉴를 바꿔줘") to the language model's topic decision.
        command = explicit == "run" and bool(
            cue == "board"
            or indices
            or region
            or re.search(
                r"단자|재할당|우회|먼저연결|후보.*(?:동시|고려)|막힌|혼잡|여기부터",
                dialogue.compact(message),
            )
        )
        optimal = re.search(r"최적(?!화)|최소\s*비용|더\s*좋은\s*해", message)
        if context.get("proven") and optimal and match is None:
            explicit = "chat"
        req = dict(
            message=message,
            context=_context(board, context, focus, region),
            intent_override=explicit,
            routing_command=command,
            fact_only=storage or bool(optimal and "proven" in context and explicit != "run"),
        )
        if optimal:
            req["context"]["최적성 판단 근거"] = _optimality(context)
        result = self.qwen.infer(req) if not unknown else {}
        if not isinstance(result, dict) or result.get("code", "F") not in tuple("ABCDEF"):
            result = {}
        topic = (
            result.get("topic")
            or cue
            or ("board" if optimal or explicit == "run" or focus or region else "social")
        )
        if topic == "social":
            explicit, match = "chat", None
        code = result.get("code", "F")
        intent = explicit or ("chat" if code == "F" else "run")
        expert = match or dict(zip("ABCDE", MODES)).get(code, "priority")
        clarification = None
        if unknown:
            clarification = (
                "도면에 없는 전선입니다. " + ", ".join(unknown[:5]) + " 번호를 확인해 주세요."
            )
        if expert == "avoid" and not region and intent == "run":
            if indices:
                region = _bounds(board, indices)
                inferred = True
            else:
                clarification = "우회할 구역을 도면에 표시하거나 대상 전선 번호를 알려 주세요."
        if clarification:
            intent = "chat"
            topic = "board"
        measured = indices
        if region and not indices:
            low, high = np.array(region).reshape(2, 2)
            measured = np.flatnonzero(
                ((board.coords >= low) & (board.coords <= high)).all(axis=1)
            ).tolist()
        model = ("Qwen3-8B · 일상 대화" if topic == "social" else "Qwen3-8B · 배선 설명") if result else "검산 기록 · CPU"
        report = None
        if intent == "run":
            allowed = tuple(m for m in MODES if m != expert and (m != "avoid" or region))
            report = self.recovery.analyze(problem_dir, context.get("incumbent") or
                dict(valid=bool(context.get("valid")), missing=[], routes=[], details={}),
                allowed=allowed, focus=focus, region=region)
            alternative = report["action"]
            if alternative not in allowed:
                raise ValueError("허용되지 않은 복구 제안입니다.")
            reason = report["message"]
            reply = proposal(focus=focus,region=region,expert=expert,preferred=None,
                             alternative=alternative,reason=reason,inferred=inferred)
            model = ("검산 사례 · 복구 제안" if report["learned"] else
                     "Qwen3-8B · 복구 분석" if report.get("qwen") else "복구 제안 · 근거 확인")
        else:
            alternative = None
            reason = ""
            reply, model, topic = answer_chat(
                board=board, context=context, message=message, result=result,
                model=model, topic=topic, clarification=clarification,
                storage=storage, preferred=None, request=req)
        return dict(
            expert=expert, ai=alternative, intent=intent, focus=focus, region=region,
            reply=reply, reason=reason, model=model, report=report,
            revision=report["revision"] if report else self.recovery.status()["revision"], scores={},
            counts=dict(board.stats,selected=len(focus),measured=len(measured)),
            classifier=dict(mode=code if result else None, explicit=match, intent=explicit,
                            topic=topic, topic_prediction=result.get("topic_prediction")),
            board_hash=board.signature)
