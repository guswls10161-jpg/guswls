"""Measure Board.load only, with resident weights and unchanged validated files."""

import json
from pathlib import Path
import statistics
import time
import numpy as np
from intelligence.graph import Board, _boards

ROOT = Path(__file__).resolve().parents[2]


def measure(path, rounds=10):
    reference = Board.load(path)
    times = {"cold": [], "warm": []}
    for _ in range(rounds):
        _boards.clear()
        for key in times:
            start = time.perf_counter_ns()
            actual = Board.load(path)
            times[key].append((time.perf_counter_ns() - start) / 1e6)
            for field in ("signature", "names", "stats", "summary"):
                assert getattr(actual, field) == getattr(reference, field)
            for field in ("features", "neighbors", "coords", "groups", "logits", "risk"):
                np.testing.assert_array_equal(getattr(actual, field), getattr(reference, field))
    return {
        key + "_median_ms": round(statistics.median(values), 3) for key, values in times.items()
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {path.name: measure(path) for path in sorted((ROOT / "samples").glob("*_*"))},
            indent=2,
        )
    )
