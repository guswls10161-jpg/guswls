"""Public routing API. Loading a verifier does not load HiGHS or native search."""

from .exact_geometry import Length
from .input_validation import audit, load_case, validate_input
from .path_metrics import parts
from .solver_contract import MODES, validate_result

__all__ = ["Length", "MODES", "audit", "load_case", "parts", "solve",
           "validate_input", "validate_result"]


def solve(problem_dir, mode="baseline", focus=None, seed=30, region=None, anchor=None):
    """Use the bundled solver. Optional replacements share this keyword interface."""
    from precision.primary.intervene import solve as route

    return route(problem_dir=problem_dir, mode=mode, focus=focus, seed=seed,
                 region=region, anchor=anchor)
