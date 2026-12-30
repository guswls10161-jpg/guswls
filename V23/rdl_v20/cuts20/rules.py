"""Bounded arithmetic programs used by the proof worker. No dynamic execution."""

import ast
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np


@lru_cache(maxsize=256)
def compile_rule(expr, names):
    if not isinstance(expr, str) or not 1 <= len(expr) <= 160:
        raise ValueError("Expected a short rule")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as error:
        raise ValueError("Invalid rule") from error
    if sum(1 for _ in ast.walk(tree)) > 48:
        raise ValueError("Too many operations")

    def compile_node(t):
        if isinstance(t, ast.Name) and len(t.id) == 1 and t.id in names:
            return lambda x: x[t.id]
        if isinstance(t, ast.BinOp) and isinstance(t.op, (ast.Add, ast.Sub, ast.Mult)):
            op = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply}[type(t.op)]
            left, right = compile_node(t.left), compile_node(t.right)
        elif (isinstance(t, ast.Call) and isinstance(t.func, ast.Name)
              and t.func.id in ("min", "max") and len(t.args) == 2 and not t.keywords):
            op = np.minimum if t.func.id == "min" else np.maximum
            left, right = map(compile_node, t.args)
        else:
            raise ValueError("Unsupported arithmetic expression")
        return lambda x: op(left(x), right(x))

    run = compile_node(tree.body)

    def evaluate(data):
        result = run(data)
        if result.shape != data[names[0]].shape or not np.isfinite(result).all():
            raise ValueError("Non-finite or malformed score")
        return result

    return evaluate


@dataclass(frozen=True)
class Policy:
    cut: object
    branch: object
    limit: int
    scan: int
    rounds: int
    cap: float
    patience: int
    switch: int

    @classmethod
    def from_json(cls, policy):
        p = {} if policy is None else policy
        if not isinstance(p, dict):
            raise ValueError("Expected a policy object")
        for flag in ("legacy_cuts", "legacy_branch"):
            if type(p.get(flag, False)) is not bool:
                raise ValueError(flag)

        def rule(field, flag, names):
            if p.get(flag) or p.get(field) is None:
                return None
            return compile_rule(p[field], names)

        def integer(key, default, low, high):
            value = p.get(key, default)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(key)
            return value

        cap = p.get("cap", .045)
        if type(cap) not in (float, int) or not math.isfinite(cap) or not 0 <= cap <= .2:
            raise ValueError("cap")
        return cls(rule("cut", "legacy_cuts", "evsdtrgf"),
                   rule("branch", "legacy_branch", "qfmdglap"),
                   integer("limit", 10, 1, 20), integer("scan", 40, 8, 120),
                   integer("rounds", 35, 8, 45), cap, integer("patience", 5, 1, 10),
                   integer("switch", 4, 1, 8))
