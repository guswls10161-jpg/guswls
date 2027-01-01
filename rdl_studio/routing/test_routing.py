"""Run from the package root with python -B -m unittest routing.test_routing."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from . import MODES, audit, solve, validate_input, validate_result
from .same_net_check import controls

SAMPLES = Path(__file__).resolve().parents[1] / "samples"
SMALL = SAMPLES / "small_1"
FOCUS = ["G1_0001", "G1_0002"]
BOX = [300, 2200, 600, 2400]


class TestEngine(unittest.TestCase):
    def test_public_inputs_are_raw(self):
        cases = sorted(SAMPLES.glob("*/*.yaml"))
        self.assertEqual(len(cases), 9)
        for f in cases:
            with self.subTest(sample=f.parent.name):
                self.assertEqual({x.name for x in f.parent.iterdir()},
                                 {f.name, "C4_candidate.csv", "micro_bump.csv"})
                self.assertGreater(len(validate_input(f.parent)["nets"]), 0)
        result = solve(SMALL, "baseline")
        self.assertTrue(result["valid"])
        self.assertEqual(result["details"]["assignment"]["source"], "periodic+HiGHS")
        self.assertEqual(len(audit(SMALL, result["routes"])["checks"]), 2)

    def test_invalid_inputs_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            micro, c4 = [base / fn for fn in ("micro_bump.csv", "C4_candidate.csv")]
            for path in (micro, c4):
                path.write_bytes((SMALL / path.name).read_bytes())
            config = base / "custom_name.yml"
            original = next(SMALL.glob("*.yaml")).read_bytes()
            for bad in (
                b"a: &a [*a]",
                b"!!python/object:abc {}",
                b"abc: []\nabc: 0",
                original.replace(b"W: 2500", b"W: 9999999999"),
                original.replace(b"eta: 25", b"eta: 29"),
            ):
                config.write_bytes(bad)
                with self.assertRaises(ValueError):
                    validate_input(base)
            config.write_bytes(original)
            self.assertEqual(validate_input(base)["nets"][0]["netname"], "G1_0001")
            micro.write_bytes(micro.read_bytes().replace(b"336,2208", b"336,-4", 1))
            with self.assertRaises(ValueError):
                solve(base)
        with self.assertRaises(ValueError):
            solve(SMALL, "unsupported")
        with self.assertRaises(ValueError):
            solve(SMALL, "priority", focus=["G99_0000"])
        with self.assertRaises(ValueError):
            solve(SMALL, "avoid", region=[1, 1, float("nan"), 55])

    def test_same_budget_and_effect_of_marking(self):
        results = {mode: solve(SMALL, mode, FOCUS, region=BOX) for mode in MODES}
        self.assertEqual({r["calls"] for r in results.values()}, {1050})
        self.assertEqual(len({r["details"]["assignment"]["digest"] for r in results.values()}), 1)
        for mode, result in results.items():
            with self.subTest(mode=mode):
                self.assertTrue(result["valid"])
                self.assertEqual(result["missing"], [])
                payload = json.loads(json.dumps(result, allow_nan=False))
                self.assertEqual(validate_result(SMALL, payload, mode=mode, seed=30), result)
                self.assertEqual(result["focus"], [] if mode == "baseline" else FOCUS)
                check = audit(SMALL, result["routes"])
                self.assertAlmostEqual(check["objective"], result["objective"])
        fixed = results["fixed"]
        self.assertNotEqual(fixed["routes"], results["baseline"]["routes"])
        self.assertNotEqual(fixed["routes"], solve(SMALL, "fixed")["routes"])
        self.assertEqual(fixed["routes"], solve(SMALL, "fixed", FOCUS, region=BOX)["routes"])
        self.assertEqual(set(fixed["details"]["passes"][2]["first"][:2]), set(FOCUS))
        self.assertEqual(sum(p["avoided"] for p in results["avoid"]["details"]["passes"]), 3)
        self.assertTrue(any(p["changed_sites"] for p in results["alternate"]["details"]["passes"]))

    def test_solver_boundary_is_independent_of_plugin(self):
        candidate = solve(SMALL, mode="fixed", seed=11)
        self.assertTrue(candidate["valid"])
        forged = dict(candidate, proof={"verified": True}, checks=["unchecked"])
        checked = validate_result(SMALL, forged, mode="fixed", seed=11)
        self.assertNotIn("proof", checked)
        self.assertEqual(checked["checks"], candidate["checks"])
        self.assertIn("proof", forged)
        for field, value in [
            ("mode", "baseline"), ("calls", 0), ("valid", "yes"), ("seconds", float("nan")),
            ("objective", candidate["objective"] + 1), ("bends", candidate["bends"] + 1),
            ("details", dict(candidate["details"], seed=12)),
            ("details", dict(candidate["details"], signature="different board")),
            ("details", dict(candidate["details"], assignment={})),
            ("missing", [candidate["routes"][0]["netname"]]),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_result(SMALL, dict(candidate, **{field: value}), mode="fixed", seed=11)

        partial = dict(candidate, valid=False, objective=None, routes=candidate["routes"][1:],
                       missing=[candidate["routes"][0]["netname"]])
        checked = validate_result(SMALL, partial, mode="fixed", seed=11)
        self.assertNotIn("objective_pair", checked)
        self.assertFalse(checked["valid"])
        with self.assertRaises(ValueError):
            validate_result(SMALL, dict(partial, objective=0))
        with self.assertRaises(ValueError):
            validate_result(SMALL, dict(partial, missing=[]))
        corrupt = deepcopy(partial)
        corrupt["routes"][0]["m1"][0][0] = -4
        with self.assertRaises(ValueError):
            validate_result(SMALL, corrupt)

    def test_anchor_preserves_c4_and_rejects_bad_paths(self):
        controls()
        original = solve(SMALL, "baseline")["routes"]
        initial = {r["netname"]: r["m1"][0] for r in original}
        result = solve(SMALL, "fixed", FOCUS, anchor=original)
        self.assertTrue(result["valid"])
        self.assertTrue(result["details"]["assignment"]["anchored"])
        self.assertEqual(initial, {r["netname"]: r["m1"][0] for r in result["routes"]})
        corrupt = deepcopy(original)
        corrupt[0]["m1"][0][0] += 1
        with self.assertRaises(ValueError):
            audit(SMALL, corrupt)
        with self.assertRaises(ValueError):
            solve(SMALL, "priority", anchor=corrupt)
        with self.assertRaises(ValueError):
            audit(SMALL, original[:-1])

    def test_unseen_coordinates_require_new_assignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for pattern in ("*.csv", "*.yaml"):
                for src in SMALL.glob(pattern):
                    (base / src.name).write_bytes(src.read_bytes())
            micro = base / "micro_bump.csv"
            rows = micro.read_text(encoding="utf-8-sig").splitlines()
            # Exchange two signal locations without moving other signal or dummy pads.
            a, b = rows[1].split(","), rows[2].split(",")
            rows[1], rows[2] = ",".join(a[:2] + b[2:]), ",".join(b[:2] + a[2:])
            micro.write_text("\n".join(rows) + "\n", encoding="utf-8")
            result = solve(base)
            self.assertEqual(result["details"]["assignment"]["source"], "periodic+HiGHS")
            self.assertEqual(result["calls"], 1050)
            if result["valid"]:
                audit(base, result["routes"])
            else:
                self.assertIsNone(result["objective"])


if __name__ == "__main__":
    unittest.main()
