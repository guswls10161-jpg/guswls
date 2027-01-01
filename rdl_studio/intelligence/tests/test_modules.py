"""Regression checks for live local inference and offline graph fixtures."""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import json
import shutil
import subprocess
import sys

import pytest

from intelligence import graph
from intelligence.chat.policy_loader import load_policy
from intelligence.checkpoint_registry import WEIGHTS, sha, ORIGINAL
from intelligence.worker_runtime import worker_environment

ROOT = Path(__file__).resolve().parents[2]
SMALL = ROOT / "samples/small_1"


def test_custom_dialogue_module(monkeypatch, tmp_path):
    mod = tmp_path / "local_policy.py"
    mod.write_text(
        'from intelligence.chat.dialogue import topic_for\n'
        'def compose(req, topic):\n'
        '    return [{"role":"system","content":"Brief."}, {"role":"user","content":req["message"]}]\n',
        encoding="utf8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("RDL_DIALOGUE_MODULE", "local_policy")
    policy = load_policy()
    assert policy.topic_for("ㅎㅇ", {}, "B") == "social"
    assert policy.compose({"message": "ㅎㅇ"}, "social")[0]["content"] == "Brief."
    assert load_policy("intelligence.chat.dialogue").name == "intelligence.chat.dialogue"


def test_reject_invalid_policies(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(ValueError):
        load_policy("../invalid")
    (tmp_path / "invalid_functions.py").write_text("def compose(req):pass", encoding="utf8")
    with pytest.raises(TypeError, match="compose"):
        load_policy("invalid_functions")
    (tmp_path / "invalid_output.py").write_text(
        'def compose(req,topic):return []\n'
        'def topic_for(text,ctx,prediction):return "run"\n',
        encoding="utf8",
    )
    bad = load_policy("invalid_output")
    with pytest.raises(ValueError, match="topic_for"):
        bad.topic_for("", {}, "A")
    with pytest.raises(ValueError, match="compose"):
        bad.compose({}, "social")


def test_worker_paths_without_loading_weights(monkeypatch, tmp_path):
    monkeypatch.delenv("RDL_DIALOGUE_MODULE", raising=False)
    monkeypatch.setenv("RDL_CHECKPOINT_DIR", str(tmp_path))
    monkeypatch.setenv("RDL_STORE_KEY", "test-storage-secret")
    monkeypatch.setenv("DATABASE_URL", "test-database-secret")
    env = worker_environment(tmp_path)
    assert "RDL_STORE_KEY" not in env and "DATABASE_URL" not in env
    for path, cmd in [
        (ROOT, ["-m", "intelligence.chat.qwen_worker"]),
        (tmp_path, [str(ROOT / "intelligence/chat/qwen_worker.py")]),
    ]:
        result = subprocess.run(
            [sys.executable, "-B", *cmd, "--check"],
            cwd=path,
            env=env,
            capture_output=True,
            timeout=20,
            check=True,
        )
        report = json.loads(result.stdout)
        assert report["recovery_enabled"] and report["dialogue_module"] == "intelligence.chat.dialogue"
        assert not report["weights_verified"] and not report["gpu_loaded"]


def test_offline_weight_integrity():
    assert sha(WEIGHTS / "gnn.npz") == ORIGINAL["gnn"]
    assert sha(WEIGHTS / "adapter" / "adapter_model.safetensors") == ORIGINAL["qwen"]


def test_chat_and_diagnostics_never_call_a_selector(monkeypatch):
    from intelligence.chat import qwen_worker

    monkeypatch.setattr(qwen_worker, "torch", SimpleNamespace(inference_mode=nullcontext), raising=False)
    worker = object.__new__(qwen_worker.Worker)
    worker.policy = load_policy("intelligence.chat.dialogue")
    classes = []

    def predict(prompt, question, count):
        classes.append(count)
        return [0.0] * (count-1) + [1.0]

    worker.logits = predict
    worker.answer = lambda *_: "반가워요!"
    assert worker.infer({"rank_only": True}) == {"unsupported": True}
    social = worker.infer({"message": "안녕!", "context": {}})
    assert social["reply"] == "반가워요!" and "logits" not in social
    assert classes == [3]
    question = worker.infer({"message": "C4가 뭐야?", "context": {}})
    assert question["topic"] == "board" and question["code"] == "F"
    assert classes == [3, 3, 6]
    result = worker.infer({"recovery": {"stage": "physical", "counts": {"전선 수": 100},
                                        "checks": ["priority", "spacing"]}})
    assert result == {"check": "spacing"} and classes == [3, 3, 6, 2]


def test_caching_invalidates_on_content_and_weights(monkeypatch, tmp_path):
    source = tmp_path / "board"
    shutil.copytree(SMALL, source)
    graph._boards.clear()
    original = graph.predict
    count = 0

    def observe(*args):
        nonlocal count
        count += 1
        return original(*args)

    monkeypatch.setattr(graph, "predict", observe)
    first = graph.Board.load(source)
    first.names[0] = "untrusted-change"
    first.features[:] = 0
    second = graph.Board.load(source)
    assert count == 1
    assert second.names[0] != "untrusted-change" and second.features.any()
    fn = source / "C4_candidate.csv"
    fn.write_bytes(fn.read_bytes() + b"\n")
    third = graph.Board.load(source)
    assert third.signature != first.signature and count == 2
    # Simulate a weight replacement. A stale cached prediction must not hide a broken file.
    (tmp_path / "gnn.npz").write_bytes(b"invalid")
    monkeypatch.setattr(graph, "active", lambda: (tmp_path, ORIGINAL))
    with pytest.raises(ValueError, match="GraphSAGE"):
        graph.Board.load(source)
    assert count == 3
