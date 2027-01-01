"""Named entry points, read solely from the operator's deployment configuration."""

from importlib import import_module
import inspect
import os
from .settings import SETTINGS


def resolve_target(target):
    module, sep, name = target.partition(":")
    if (
        not sep
        or not all(part.isidentifier() for part in module.split("."))
        or not name.isidentifier()
    ):
        raise ValueError(f"Expected package.module:name, got {target!r}")
    obj = getattr(import_module(module), name)
    if not callable(obj) or inspect.iscoroutinefunction(obj):
        raise TypeError(f"{target} must be a synchronous callable")
    return obj


def solver_target():
    return os.environ.get("RDL_SOLVER") or SETTINGS["modules"]["solver"]


def get_solver(entry=None):
    target = entry or solver_target()
    fn = resolve_target(target)
    try:
        inspect.signature(fn).bind(
            problem_dir="", mode="fixed", seed=1, focus=[], region=None, anchor=None
        )
    except TypeError as e:
        raise TypeError(f"Solver contract mismatch at {target}: {e}") from e
    return fn


def build_advisor(path):
    module = SETTINGS["modules"]
    os.environ.setdefault("RDL_DIALOGUE_MODULE", module["dialogue"])
    obj = resolve_target(module["advisor"])(path)
    for method in (
        "warmup",
        "close",
        "status",
        "advise",
    ):
        if not callable(getattr(obj, method, None)):
            raise TypeError(f"Missing advisor method {module['advisor']}.{method}")
    for method in ("analyze","learn","status"):
        if not callable(getattr(getattr(obj, "recovery", None), method, None)):
            raise TypeError(f"Missing recovery method {method}")
    return obj
