"""Choose one of the original three physical search strategies from raw input."""

from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from intelligence.checkpoint_registry import active
from intelligence.graph import Board
from routing.input_validation import load_case, require

METHODS = {"A": "fixed", "B": "alternate", "C": "reassign"}


def standardize(scores):
    a = np.asarray(scores, dtype=float)
    require(a.shape == (3,) and np.isfinite(a).all(), "전략 점수 형식 오류")
    return (a - a.mean()) / max(1e-10, a.std())


def choose(graph, language=None):
    score = standardize(graph)
    if language is not None:
        score += standardize(language)
    return "ABC"[int(np.argmax(score))], score.tolist()


def decide(problem_dir, qwen=None, require_qwen=False):
    """Precommit using a fresh GraphSAGE pass and a fresh three-order Qwen pass.

    qwen is the app's already-managed Qwen client. The CLI can request a strict
    run requiring the GPU. No paths, assignments, target costs, board names,
    historical actions or scores are inputs to this function.
    """
    begin = perf_counter()
    path = Path(problem_dir)
    case = load_case(path)
    cfg = next(p for p in path.iterdir() if p.suffix.lower() in (".yaml", ".yml"))
    raw = [p.read_bytes() for p in (cfg, path / "micro_bump.csv", path / "C4_candidate.csv")]
    signature = sha256(b"".join(sha256(b).digest() for b in raw)).hexdigest()
    _, versions = active()
    # Recompute scores even if this board has already been opened in the UI.
    board = Board._from_bytes(signature, *raw)
    require(active()[1] == versions, "예측 도중 학습 모델이 변경되었습니다. 다시 실행하세요.")
    graph_s = perf_counter() - begin
    prompt = {"rank_only": True, "summary": board.summary}
    response = qwen.infer(prompt) if qwen is not None else {}
    lang = response.get("logits")
    if require_qwen and lang is None:
        raise RuntimeError("Qwen 전략 추론이 필요하지만 GPU 응답이 없습니다.")
    model = response.get("qwen_sha256")
    if lang is not None:
        require(model == versions["qwen"], "현재 활성 가중치와 Qwen 추론 기록이 다릅니다.")
    action, combined = choose(board.logits, lang)
    return {
        "signature": case.signature,
        "input_sha256": signature,
        "summary_sha256": sha256(board.summary.encode("utf8")).hexdigest(),
        "arm": action,
        "mode": METHODS[action],
        "sw": "on",
        "graph": board.logits.tolist(),
        "graph_risk": board.risk.tolist(),
        "graph_sha256": versions["gnn"],
        "graph_models": 5,
        "qwen": lang,
        "qwen_sha256": model,
        "prompt_orders": ["ABC", "BCA", "CAB"] if lang is not None else [],
        "combined": combined,
        "policy": "Qwen3-8B LoRA + GraphSAGE" if lang is not None else "GraphSAGE only",
        "graph_s": graph_s,
        "seconds": perf_counter() - begin,
    }


def verify_decision(case, decision):
    """Reject a prediction for a different layout or a changed selected arm."""
    require(decision["signature"] == case.signature, "전략 예측과 문제 입력이 다릅니다.")
    arm, scores = choose(decision["graph"], decision["qwen"])
    require(
        decision["arm"] == arm
        and decision["mode"] == METHODS[arm]
        and decision["sw"] == "on"
        and np.allclose(decision["combined"], scores, rtol=0, atol=1e-9),
        "원본 특성으로 정한 전략과 요청한 실행이 다릅니다.",
    )
    return arm

