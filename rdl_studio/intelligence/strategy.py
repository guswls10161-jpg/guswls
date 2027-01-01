"""Combine the unchanged three learned strategies and the local search priors."""

import numpy as np
from .training.ranker import MODES, vector


def _standard(v):
    return (v - v.mean()) / max(float(v.std()), 0.001)


def _prior(board, qwen, region):
    # LoRA and GNN learned A/B/C only. Priority and avoid are new local moves.
    # They start from a discounted prior; neither receives a fabricated risk.
    z = _standard(board.logits)
    if qwen:
        z = (z + _standard(np.asarray(qwen["logits"]))) / 2
    a, b, c = z * 0.55
    return np.array([a, a * 0.45 - 0.08, c, b, -0.15 if region else -0.45])


def rank(board, result, measured, context, region, ranker, expert):
    x = vector(board, measured, context, region)
    prior = _prior(board, result, region)
    rev, residual = ranker.scores(x)
    scores = dict(zip(MODES, (prior + residual).round(7).tolist()))
    available = [k for k in MODES if k != "avoid" or region]
    ranking = sorted(available, key=scores.get, reverse=True)
    preferred = ranking[0]
    alternative = next(k for k in ranking if k != expert)
    return x, prior, rev, residual, scores, preferred, alternative
