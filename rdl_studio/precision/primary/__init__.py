"""Precision physical search. Legacy experiments are loaded only on explicit replay."""


def decide(*args, **kwargs):
    """Offline historical comparisons only. Never called by the service."""
    from .selection import decide as historical
    return historical(*args, **kwargs)


def route(problem_dir, plan, board_name, decision):
    """Route a newly computed prefix plan with the precommitted decision."""
    from .search import route as compute

    return compute(problem_dir, plan, board_name, decision)


__all__ = ["decide", "route"]

