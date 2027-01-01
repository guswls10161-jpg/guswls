"""Reproduce the original greeting failure without loading another GPU worker."""

from pathlib import Path
from unittest.mock import patch
import json
import os

import pytest
from intelligence import Advisor
from intelligence.chat.intent import _clean
from intelligence.chat import dialogue

SMALL = Path(__file__).resolve().parents[2] / "samples/small_1"


@pytest.fixture
def advisor(tmp_path):
    with patch.dict(os.environ, RDL_QWEN_DIR=""):
        a = Advisor(tmp_path)
        yield a
        a.close()


@pytest.mark.parametrize(
    "msg", ["ㅎㅇㅎㅇ", "안녕!", "내가 방금 뭐라고 인사했어?", "점심 메뉴 추천해줘"]
)
def test_daily_no_physical_stats(advisor, msg):
    c = dict(
        objective=37889.673,
        valid=True,
        proven=True,
        missing=0,
        history=[
            dict(role="user", content="전선 개수는?", topic="board"),
            dict(role="assistant", content="전선 100개입니다.", topic="board"),
            dict(role="user", content="안녕", topic="social"),
            dict(role="assistant", content="반가워요", topic="social"),
        ],
    )
    with patch.object(
        advisor.qwen,
        "infer",
        return_value=dict(logits=[0.0, 1.0, 2.0], topic="social", code="F", reply="반가워요!"),
    ) as infer:
        a = advisor.advise(SMALL, msg, context=c)
    assert a["intent"] == "chat" and a["model"].endswith("일상 대화")
    req = infer.call_args.args[0]
    assert req["message"] == msg
    dialogue_only = dialogue.compose(req, "social")
    assert "37889" not in str(dialogue_only)
    if "인사" not in msg:
        assert dialogue_only[-2] == {"role": "assistant", "content": "반가워요"}
        assert "전선 100개" not in str(dialogue_only)
    else:
        assert (
            "안녕" in dialogue_only[-1]["content"]
            and "반가워요" not in dialogue_only[-1]["content"]
        )
    assert "목적함수" not in str(dialogue_only)


def test_speaker_grounding():
    h = [
        dict(role="user", content="오늘 발표라서 좀 떨려"),
        dict(role="assistant", content="시험 때문이구나."),
    ]
    req = dict(message="내가 왜 떨린다고 했지?", context={"이전 대화": h})
    msgs = dialogue.compose(req, "social")
    assert "발표" in msgs[-1]["content"] and "시험" not in str(msgs)
    assert "이유" in msgs[0]["content"]
    assert dialogue.topic_for(req["message"], req["context"], "B") == "social"


def test_topic_returns_to_board_and_back():
    ctx = {"이전 대화": [{"role": "assistant", "topic": "board", "content": "검증 결과"}]}
    assert dialogue.topic_for("좀 더 쉽게 설명해 줘", ctx, "C") == "board"
    assert dialogue.topic_for("ㅎㅇㅎㅇ", ctx, "B") == "social"
    assert dialogue.topic_for("C4가 뭔데?", {}, "A") == "board"
    assert dialogue.topic_for("좋아하는 음식 추천해줘", ctx, "A") == "social"
    assert _clean("ㅎㅇㅎㅇ", 30) == "ㅎㅇㅎㅇ"


def test_script_boundary():
    assert dialogue.korean_only("안녕!")
    assert dialogue.CJK.search("안녕하세요! 뭐든지可以")
    assert not dialogue.CJK.search("안녕! 😊 오늘은 C4랑 RDL을 볼게요.")
    assert not dialogue.korean_only("중국어로 번역해 줘")
    assert not dialogue.korean_only("日本語로 설명해줘")
    assert not dialogue.korean_only("한자로 적어 줘")


def test_selective_context():
    req = {
        "message": "목적함수 공식을 알려줘",
        "context": {
            "목적함수": 37889.673,
            "미연결 전선 수": 0,
            "이전 대화": [],
            "직전 검증의 실측값": [{"비용": 123}],
            "총길이": 3900,
        },
    }
    actual = json.dumps(dialogue.compose(req, "board"), ensure_ascii=False)
    assert "37889.673" in actual and "25 ×" in actual
    assert "직전 검증의 실측값" not in actual and "미연결" not in actual


def test_proposal_not_allowed_for_unrelated_requests(advisor):
    with patch.object(
        advisor.qwen,
        "infer",
        return_value=dict(
            logits=[0.0, 1.0, 2.0], topic="social", code="F", reply="한식은 어때요?"
        ),
    ):
        a = advisor.advise(SMALL, "저녁 메뉴를 다른 걸로 바꿔줘")
        assert a["intent"] == "chat"
    a = advisor.advise(SMALL, "C4를 고정한다는 뜻이 뭔지 설명해 줘")
    assert a["intent"] == "chat"
    a = advisor.advise(SMALL, "C4를 고정하고 다시 배선해 줘")
    assert a["intent"] == "run" and a["expert"] == "fixed"


def test_cpu_greeting_and_proof(advisor):
    c = dict(valid=True, missing=0, proven=True, objective=37889.673)
    a = advisor.advise(SMALL, "ㅎㅇㅎㅇ", context=c)
    assert a["intent"] == "chat" and "비용" not in a["reply"]
    assert "Qwen" not in a["model"]
    a = advisor.advise(SMALL, "이 기판 최적해가 맞아?", context=c)
    assert "전역 최적해" in a["reply"] and "검산값" in a["model"]


@pytest.mark.parametrize(
    "question",
    [
        "여기 채팅에 쓴 질문이 그대로 모델 학습에 쓰여?",
        "내 대화는 어디에 저장돼?",
        "질문한 거 DB에 쌓이는 거야?",
    ],
)
def test_authoritative_storage_answer(advisor, question):
    with patch.object(
        advisor.qwen,
        "infer",
        return_value=dict(topic="social", code="F", reply="저장되지 않아요", logits=[1, 2, 3]),
    ):
        a = advisor.advise(SMALL, question)
    assert a["intent"] == "chat" and a["model"] == "작업실 · 저장과 학습 기준"
    assert "DB에 저장" in a["reply"] and "동의" in a["reply"]
    assert "저장되지 않아요" not in a["reply"]
