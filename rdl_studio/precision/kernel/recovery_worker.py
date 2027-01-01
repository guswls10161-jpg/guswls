"""Conditional physical recovery. This task never produces a proof receipt."""
from hashlib import sha256
import json
import math
import struct
import time

import numpy as np
import motif
import narrow
from phases import get, raw_inputs, save, sha, SEED
import route17


def assignment_digest(plan):
    h = sha256()
    for x, y in plan['site']:
        h.update(struct.pack('<ii', x, y))
    for cost in plan['cost']:
        h.update(struct.pack('<d', cost))
    return h.hexdigest()


def objective_pair(plan):
    """Integer (axial micrometres including bends, diagonal component in um)."""
    jobs, _ = route17.unpack_jobs(np.asarray(plan['site']), np.asarray(plan['micro']),
                                  np.asarray(plan['cost'], float))
    axis = 4*jobs[:, 4].astype(np.int64)+25*jobs[:, 6]
    diagonal = 4*jobs[:, 5].astype(np.int64)
    if not np.allclose(axis+math.sqrt(2)*diagonal, plan['cost'], atol=1.e-6, rtol=0):
        raise ValueError('Assignment does not encode exact grid budgets')
    return [int(axis.sum()), int(diagonal.sum())]


def _validate(plan, board, case):
    if plan['board'] != board or plan['micro'] != [list(p) for p in case.term.values()]:
        raise ValueError('Assignment is for a different input or signal order')
    if not set(map(tuple, plan['site'])).issubset(set(case.c4)):
        raise ValueError('Assignment contains an invalid C4')
    if max(plan['cost']) >= 4000:
        raise ValueError('Assignment exceeds the physical worker budget')


def solve(job, board, setup):
    started = time.perf_counter()
    raw = job/'public/raw'/board
    if (raw/'receipt.json').exists() or (job/'public/fixed'/board).exists():
        raise ValueError('A completed primal or proof cannot be replaced by recovery')
    if not raw.resolve().is_relative_to(job) or not (job/'recovery').resolve().is_relative_to(job):
        raise ValueError('Recovery must run in this job')
    inputs = raw_inputs(board)
    if (job/'raw_inputs.json').is_file():
        if get(job/'raw_inputs.json') != dict(board=board, raw_inputs=inputs):
            raise ValueError('Input changed between raw and recovery')
    raw.mkdir(parents=True, exist_ok=True)
    work = job/'recovery'/board
    work.mkdir(parents=True, exist_ok=False)
    path = raw/'plan_0.json'
    existing = path.is_file()
    details = dict(narrow=not existing, attempts=[], swaps=[], proof_eligible=False, raw_inputs=inputs)
    result = dict(board=board, valid=False, routes=[], missing=[], calls=0, objective=None,
                  objective_pair=None, status='no_plan', plan=None, proof_eligible=False,
                  mode='existing' if existing else 'narrow', details=details)

    def finish():
        if raw_inputs(board) != inputs:
            raise ValueError('Input changed during recovery')
        result['seconds'] = time.perf_counter()-started
        save(job/'recovery.json', result)
        print('RECOVERY', board, result['mode'], result['status'], result['seconds'], flush=True)

    if not existing:
        path = narrow.propose(board, setup, raw, work, details)
        if path is None:
            return finish()
    if path.resolve().parent != raw.resolve():
        raise ValueError('Assignment file outside raw job')
    plan = get(path)
    evidence = motif.inspect(path)
    if (job/'raw_failure.json').is_file():
        failure = get(job/'raw_failure.json')
        if (failure['board'] != board or failure['raw_inputs'] != inputs or
                failure['plan_sha256'] != evidence['plan_sha256']):
            raise ValueError('Raw failure belongs to another assignment')
        details['raw_failure'] = failure
    if (raw/'prefix.json').is_file():
        digest = sha256(json.dumps([plan['site'], plan['cost']]).encode()).hexdigest()
        if get(raw/'prefix.json')['plan_sha'] != digest:
            raise ValueError('Raw endpoint assignment changed')
    if (job/'motif.json').is_file():
        if get(job/'motif.json') != evidence:
            raise ValueError('Stale fixed-budget diagnosis')
    else:
        save(job/'motif.json', evidence)
    details['motif'] = evidence
    case = route17.board(board)[0]
    _validate(plan, board, case)
    initial_pair = objective_pair(plan)
    if evidence['hits']:
        edited, swaps = motif.swap(plan, case.term, case.sigma)
        if swaps:
            if objective_pair(edited) != initial_pair:
                raise ValueError('Swap changed aggregate cost')
            path = work/'swapped.json'
            save(path, edited)
            plan = edited
            details['swaps'] = swaps
            result['mode'] = 'triplet_swap'
    details['assignment'] = dict(source=result['mode'], digest=assignment_digest(plan),
                                 plan_sha256=sha(path), objective_pair=initial_pair)
    result.update(plan=path.relative_to(job).as_posix(), status='needs_repair')
    if existing and not details['swaps']:
        # The ordinary arm already tried this assignment. Hand the exact
        # same plan to the separate repair arm instead of repeating it.
        details['strict_skipped'] = 'unchanged_assignment'
        return finish()

    remaining = motif.scan(plan)
    details['remaining_hits'] = remaining
    routes, stats = route17.play(plan, SEED, verify=True, blocked=motif.stalled(plan, remaining))
    save(work/'physical.json', stats)
    details['physical'] = {k: stats[k] for k in ('status','attempts','wire_calls','seed','fallback')}
    result['calls'] = stats['wire_calls']
    if stats['strict'] and stats['valid']:
        witness = stats['witness']
        if initial_pair != [witness['objective_n'], 4*witness['objective_q']]:
            raise ValueError('Strict route cost differs from the assignment')
        save(work/'route.json', routes)
        if sha(work/'route.json') != stats['route_sha']:
            raise ValueError('Physical route digest mismatch')
        result.update(valid=True, routes=routes, objective=stats['objective'], objective_pair=initial_pair,
                      status='valid', route_sha=stats['route_sha'])
    return finish()
