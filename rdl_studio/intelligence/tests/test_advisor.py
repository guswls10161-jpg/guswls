"""Live advisor guardrails and separately exercised legacy offline fixtures."""

import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

from intelligence import Advisor
from intelligence.chat.answers import _korean_reply
from intelligence.graph import Board
from intelligence.training.ranker import FEATURES, MODES, Ranker, examples

HERE = Path(__file__).parent
SAMPLES = HERE.parents[1] / "samples"
SMALL = SAMPLES / "small_1"
REFS = json.loads((HERE / "strategy_references.json").read_text(encoding="utf8"))


class TestGraph(unittest.TestCase):
    def test_public_inputs_match_original(self):
        for name, expected in REFS.items():
            with self.subTest(name=name):
                board = Board.load(SAMPLES / name)
                np.testing.assert_allclose(board.logits, expected["graph"], atol=2e-5)
                np.testing.assert_allclose(board.risk, expected["risk"], atol=2e-5)


class TestAdvisor(unittest.TestCase):
    def test_corrupt_chat_cannot_reach_display_or_context(self):
        for text in ("!" * 240, "현재 배선" + "!" * 50, "연결" * 50, "hello", "", None):
            self.assertFalse(_korean_reply(text))
        self.assertTrue(_korean_reply("배선에 성공했습니다."))
        broken = dict(logits=[1.0, 0.0, 1.0], code="F", reply="!" * 240)
        ctx = dict(
            valid=True,
            missing=0,
            objective=100.0,
            reference_objective=88.0,
            history=[dict(role="assistant", content=broken["reply"])],
        )
        with patch.object(self.advisor.qwen, "infer", return_value=broken) as infer:
            a = self.advisor.advise(SMALL, "현재 결과가 최적이 맞아?", context=ctx)
        self.assertNotIn("Qwen", a["model"])
        self.assertEqual(infer.call_args.args[0]["context"]["이전 대화"], [])
        self.assertIn("12.00", a["reply"])
        self.assertIn("최적해가 아닙니다", a["reply"])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        with patch.dict(os.environ, RDL_QWEN_DIR=""):
            self.advisor = Advisor(self.temp.name)
        self.addCleanup(self.advisor.close)

    def test_user_intent(self):
        cases = [
            ("선택한 전선 C4 고정하고 먼저 다시 배선해 줘", "fixed"),
            ("이 전선부터 배선해 줘", "fixed"),
            ("C4를 다시 배정해 줘", "reassign"),
            ("G1_1 C4를 바꾸지 말고 막힌 전선부터 다시 연결해 줘", "priority"),
            ("G1_0001 우회해서 검증해줘", "avoid"),
            ("오른쪽 위 영역을 피해 배선해 줘", "avoid"),
            ("C4를 재배정해서 비용을 줄여줘", "reassign"),
            ("여러 후보를 동시에 고려해줘", "alternate"),
            ("이거 무슨 프로그램이야?", None),
            ("G1_9999 전선의 C4를 바꿔줘", None),
            ("아직 실행하지 말고 C4를 고정하면 어떨 것 같아?", None),
            ("근데 C4를 바꿔야 하는지 설명해 줄래?", None),
            ("우회해줘", None),
        ]
        for msg, mode in cases:
            with self.subTest(msg=msg):
                a = self.advisor.advise(SMALL, msg)
                self.assertEqual(a["intent"], "run" if mode else "chat")
                if mode is not None:
                    self.assertEqual(a["expert"], mode)
                    self.assertNotEqual(a["expert"], a["ai"])
                json.dumps(a, allow_nan=False)
        a = self.advisor.advise(SMALL, "G1_1과 G1_0002 우회해줘", focus=["G1_0003"])
        self.assertEqual(a["focus"], ["G1_0001", "G1_0002", "G1_0003"])
        self.assertEqual(a["region"], [288, 2160, 576, 2256])
        a = self.advisor.advise(SMALL, "오른쪽 위 영역을 피해 배선해 줘")
        self.assertEqual(a["region"], [1250, 2500, 2500, 5000])

    def test_advisor_never_loads_selector_or_learns_from_chat(self):
        with (patch("intelligence.graph._weight_version", side_effect=AssertionError),
              patch("intelligence.graph.predict", side_effect=AssertionError)):
            advice = self.advisor.advise(SMALL, "C4를 고정하고 다시 배선해 줘")
        self.assertFalse(hasattr(self.advisor, "pool"))
        self.assertFalse(hasattr(self.advisor, "ranker"))
        self.assertIs(self.advisor.recovery.qwen, self.advisor.qwen)
        self.assertFalse(advice["scores"])
        self.assertNotIn("qwen_scores", advice)
        self.assertNotIn("graph_scores", advice)
        self.assertFalse(advice["report"]["verified"])
        self.assertEqual(advice["report"]["action"], advice["ai"])
        self.assertEqual(self.advisor.status()["continual"]["samples"], 0)
        self.assertFalse(self.advisor.recovery.db.exists())

    def test_malformed_model_label_does_not_start_an_experiment(self):
        bad = dict(code="rank", topic="board", reply="배선을 시작했어요.")
        with patch.object(self.advisor.qwen, "infer", return_value=bad) as infer:
            reply = self.advisor.advise(SMALL, "C4")
        self.assertEqual(reply["intent"], "chat")
        self.assertNotIn("summary", infer.call_args.args[0])
        self.assertIsNone(reply["report"])
        self.assertNotIn("시작했어요", reply["reply"])

    def test_offline_ranking_and_duplicate(self):
        # Preserve the historical regression without attaching its weights to Advisor.
        root = Path(self.temp.name) / "offline"
        root.mkdir()
        ranker = Ranker(root)
        advice = dict(features=[0.1] * FEATURES, prior=dict.fromkeys(MODES, 0.0),
                      board_hash="first", focus=[], ai="alternate")
        rows = [
            dict(mode="baseline", valid=True, missing=0, objective=2000),
            dict(mode="fixed", valid=True, missing=0, objective=1900),
            dict(mode=advice["ai"], valid=False, missing=1, objective=200),
        ]
        with ThreadPoolExecutor(max_workers=4) as pool:
            updates = list(
                pool.map(lambda i: ranker.learn(str(i), advice, rows), range(4))
            )
        self.assertEqual(sum(a["updated"] for a in updates), 1)
        a = next(u for u in updates if u["updated"])
        self.assertNotEqual(a["before_hash"], a["after_hash"])
        self.assertGreater(a["delta"]["fixed"], 0)
        self.assertLess(a["delta"][advice["ai"]], 0)
        self.assertFalse(ranker.learn("0", advice, rows)["updated"])
        revision, scores = ranker.scores(np.array(advice["features"]))
        self.assertEqual(revision, 1)
        self.assertGreater(scores[MODES.index("fixed")], 0)
        np.testing.assert_array_equal(scores, Ranker(root).scores(np.array(advice["features"]))[1])
        event = ranker.learn("second", dict(advice, board_hash="other"), rows)
        self.assertEqual(event["replay"], 1)
        self.assertEqual(event["revision"], 2)
        self.assertEqual(self.advisor.status()["revision"], 0)

    def test_failures_have_no_cost_reward(self):
        a = dict(mode="fixed", valid=False, missing=1, objective=100)
        b = dict(mode="reassign", valid=False, missing=1, objective=1)
        self.assertEqual(examples([a, b])[1], [])
        a.update(valid=True, missing=0)
        self.assertEqual(examples([a, b])[1][0][2:], [1.0, 1.0])
        b.update(valid=True, missing=0, objective=100)
        self.assertEqual(examples([a, b])[1][0][2], 0.5)


@unittest.skipUnless(os.getenv("RDL_TEST_GPU") == "1", "Run with RDL_TEST_GPU=1 on an idle GPU")
class TestGPU(unittest.TestCase):
    def test_full(self):
        with tempfile.TemporaryDirectory() as directory:
            advisor = Advisor(directory)
            try:
                self.assertEqual(advisor.warmup()["qwen"], "ready")
                for stage, action in (("missing_plan", "narrow"), ("physical", "priority")):
                    review = advisor.recovery.analyze(SMALL, {"failure": stage})
                    self.assertTrue(review["qwen"])
                    self.assertFalse(review["verified"])
                    self.assertEqual(review["action"], action)
                a = advisor.advise(SMALL, "C4를 고정하고 다시 배선해 줘")
                self.assertEqual(a["expert"], "fixed")
                self.assertNotEqual(a["expert"], a["ai"])
                self.assertTrue(a["report"]["qwen"])
                self.assertFalse(a["scores"])
                a = advisor.advise(SMALL, "미연결 전선이 몇 개야?", context=dict(missing=0))
                self.assertEqual(a["intent"], "chat")
                self.assertTrue(_korean_reply(a["reply"]), a["reply"][:60])
                self.assertIn("Qwen", a["model"])
                a = advisor.advise(
                    SAMPLES / "medium_1",
                    "이거 전선 이렇게 하면 최적이 맞아?",
                    context=dict(
                        missing=0,
                        valid=True,
                        objective=138950.38060279487,
                        reference_objective=138935.9886838091,
                        bends=1,
                        length=138925.38060279487,
                    ),
                )
                self.assertIn("Qwen", a["model"])
                self.assertTrue(_korean_reply(a["reply"]), a["reply"][:60])
                self.assertIn("최적", a["reply"])
                self.assertNotIn("!!!", a["reply"])
                self.assertGreater(advisor.status()["verified"], 390)
                self.assertEqual(advisor.status()["qwen"], "ready")
            finally:
                advisor.close()


if __name__ == "__main__":
    unittest.main()
