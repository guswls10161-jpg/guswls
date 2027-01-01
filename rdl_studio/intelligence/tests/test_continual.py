"""Offline regression checks for the archived trainer. Never attach it to Advisor."""

from contextlib import closing
from copy import deepcopy
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from intelligence import Advisor
from intelligence.checkpoint_registry import put, read, active
from intelligence.training.continual import Pool, measurement
from intelligence.training.train_and_validate import gate
from routing import load_case

SMALL = Path(__file__).resolve().parents[2] / "samples" / "small_1"


def measured():
    sig = load_case(SMALL).signature
    return [
        dict(
            mode=name,
            valid=True,
            objective=cost,
            missing=[],
            checks=["a", "b"],
            calls=12,
            routes=[{"private": "path-data"}],
            details={"seed": 30, "signature": sig, "assignment": {"digest": "same"}},
        )
        for name, cost in [("baseline", 100), ("fixed", 99), ("alternate", 101)]
    ]


class TestCycle(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        env = patch.dict(
            os.environ,
            RDL_QWEN_DIR="",
            RDL_DATA=folder.name,
            RDL_CHECKPOINT_DIR=str(Path(folder.name) / "policy" / "continual"),
        )
        env.start()
        self.addCleanup(env.stop)
        self.a = Advisor(Path(folder.name) / "policy")
        self.addCleanup(self.a.close)
        self.assertFalse(hasattr(self.a, "pool"))
        self.p = Pool(Path(folder.name) / "offline")

    def test_optimality_statement_requires_proof(self):
        for proven in (True, False):
            reply = self.a.advise(
                SMALL,
                "왜 이 배선이 최적이야?",
                context=dict(valid=True, objective=95, proven=proven),
            )
            self.assertEqual(reply["intent"], "chat")
            self.assertIn("검산값", reply["model"])
            self.assertIn("전역 최적해입니다" if proven else "증명이 없습니다", reply["reply"])

    def test_empty_and_unchanged_leave_gpu_alone(self):
        q = Mock(enabled=True)
        self.p.cycle(q)
        put(self.p.root / "last.json", {"intake": "same"})
        with (
            patch.object(self.p, "status", return_value={"boards": 12}),
            patch(
                "intelligence.training.train_and_validate.manifest",
                return_value={"intake": "same"},
            ),
        ):
            self.p.cycle(q)
        q.close.assert_not_called()
        q.warmup.assert_not_called()

    def test_unbalanced_or_unverified_rejected(self):
        for field, item in [("calls", 13), ("checks", []), ("missing", ["net"])]:
            trial = measured()
            trial[-1][field] = item
            self.assertRaises(ValueError, measurement, trial)
        for field, item in [
            ("assignment", dict(digest="mismatch")),
            ("seed", 29),
            ("signature", "other"),
        ]:
            trial = measured()
            trial[-1]["details"][field] = item
            self.assertRaises(ValueError, measurement, trial)

    def test_strict_pairs_only(self):
        trial = measured()
        self.assertEqual(measurement(trial)[1][:3], [0, 1, 1])
        trial[2]["objective"] = 99
        self.assertIsNone(measurement(trial)[1])
        trial[1].update(valid=False, missing=["x"])
        self.assertEqual(measurement(trial)[1][2:], [-1, 1.0])
        trial[2].update(valid=False, missing=["y"])
        self.assertIsNone(measurement(trial)[1])
        trial = measured()
        trial[1]["mode"] = "priority"
        self.assertIsNone(measurement(trial)[1])

    def test_input_integrity_dedup_and_privacy(self):
        a = self.a.advise(SMALL, "C4를 고정해 줘")
        a.update(
            expert="fixed",
            ai="alternate",
            focus=["private-focus"],
            reply="private-chat",
        )
        rows = measured()
        self.assertTrue(self.p.collect("1", SMALL, a, rows)["eligible"])
        self.assertFalse(self.p.collect("2", SMALL, a, rows)["stored"])
        self.assertEqual(self.a.status()["revision"], 0)
        self.assertEqual(self.p.status()["boards"], 1)
        with closing(self.p.connect()) as db:
            blob = db.execute("select data from pairs").fetchone()[0]
        for forbidden in ["private-focus", "private-chat", "path-data"]:
            self.assertNotIn(forbidden, blob)
        for row in rows:
            row["details"]["signature"] = "from-another-board"
        self.assertRaises(ValueError, self.p.collect, "3", SMALL, a, rows)

    @patch("intelligence.training.train_and_validate.manifest", return_value={"intake": "new"})
    def test_runtime_failure_restores_incumbent(self, _):
        q = Mock(enabled=True)
        q.warmup.side_effect = [False, True]

        def propose(*args, **kwargs):
            put(self.p.root / "active.json", dict(version="m" + "a" * 16, approved=True))
            put(self.p.root / "last.json", dict(version="m" + "a" * 16, approved=True))

        with (
            patch.object(self.p, "status", return_value={"boards": 12}),
            patch("intelligence.training.continual.subprocess.run", side_effect=propose),
            patch("intelligence.graph._weights"),
        ):
            result = self.p.cycle(q)
        self.assertFalse(result["approved"])
        self.assertEqual(read(self.p.root / "active.json"), {})
        self.assertEqual(q.warmup.call_count, 2)
        self.assertFalse(self.p.running)
        q.warmup.side_effect = None
        with (
            patch.object(self.p, "status", return_value={"boards": 12}),
            patch(
                "intelligence.training.continual.subprocess.run",
                side_effect=subprocess.CalledProcessError(1, "mock"),
            ),
        ):
            self.assertIn("기존 가중치 보존", self.p.cycle(q)["decision"])
        self.assertEqual(q.warmup.call_count, 3)
        put(self.p.root / "active.json", dict(version="m" + "a" * 16, approved=False))
        self.assertRaises(ValueError, active)

    def test_reject_single_regression_or_insufficient_gain(self):
        win = dict(
            n=12,
            strict_pairs=12,
            retained_regressions=0,
            retained_wins=2,
            retained_losses=0,
            before_valid=12,
            valid=12,
            pair_accuracy=0.65,
            retained_recoveries=0,
        )
        metrics = {m: dict(win) for m in ("qwen", "graph", "joint")}
        metrics.update({m + "_before": dict(pair_accuracy=0.5) for m in list(metrics)})
        self.assertTrue(gate(metrics)[0])
        for name, field, item in [
            ("graph", "valid", 11),
            ("joint", "retained_wins", 1),
            ("joint", "retained_regressions", 1),
            ("qwen", "retained_losses", 1),
            ("qwen", "pair_accuracy", 0.49),
            ("joint", "n", 3),
        ]:
            trial = deepcopy(metrics)
            trial[name][field] = item
            self.assertFalse(gate(trial)[0])
