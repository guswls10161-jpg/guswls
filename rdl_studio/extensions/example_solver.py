"""Minimal compatible example. Replace only solve(), preserving the interface."""

from routing.solver import solve as original


def solve(problem_dir, mode="baseline", focus=None, seed=30, region=None, anchor=None):
    result = original(
        problem_dir=problem_dir,
        mode=mode,
        focus=focus,
        seed=seed,
        region=region,
        anchor=anchor,
    )
    result["details"]["implementation"] = "example_solver"
    return result
