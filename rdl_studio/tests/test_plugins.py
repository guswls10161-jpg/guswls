"""Exercise real plugin entry points with no access to the operator database."""

from pathlib import Path
import pytest
from config.plugins import get_solver, resolve_target
from intelligence.chat.policy_loader import load_policy
from routing import validate_result


def test_switch_engine():
    path = Path(__file__).resolve().parents[1] / "samples/small_1"
    solver = get_solver("extensions.example_solver:solve")
    res = solver(
        problem_dir=path, mode="baseline", focus=[], seed=30, region=None, anchor=None
    )
    assert res["details"]["implementation"] == "example_solver"
    res["proof"] = {"invalid": True}
    assert "proof" not in validate_result(path, res, mode="baseline", seed=30)
    res["details"]["signature"] = "wrong"
    with pytest.raises(ValueError):
        validate_result(path, res, mode="baseline", seed=30)


def test_switch_dialogue():
    policy = load_policy("extensions.example_dialogue")
    topic = policy.topic_for("안녕하세요", {}, "A")
    assert topic == "social"
    assert (
        "필요할 때만"
        in policy.compose({"message": "안녕하세요", "context": {}}, topic)[0]["content"]
    )


def test_bad_plugin_contracts():
    with pytest.raises(ValueError):
        resolve_target("../bad:path")
    with pytest.raises(TypeError):
        get_solver("extensions.example_dialogue:compose")
    with pytest.raises(TypeError):
        load_policy("extensions.example_solver")
