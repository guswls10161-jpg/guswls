"""Detect fixed-budget nested triples under the four-layer ASK spacing rules.

The result concerns one assignment only. It does not rule out another C4
pairing, detour, length, bend count or a solution of the complete board.
Indices always refer to the order of signal rows in the input CSV.
"""
from bisect import bisect_left
from collections import defaultdict
from decimal import Decimal, localcontext
from hashlib import sha256
import json
import math


SCOPE = ("Four 4-um grid layers, one straight positive segment per layer, "
         "fixed endpoints and per-net lengths. No match means unknown.")


def scan(plan):
    """Find one decreasing subsequence of length three per directed line.

    In grid units the transverse displacement is 2 and the diagonal budget
    is 8. All steps must advance along the main axis. The diagonals split as
    5 + 3 in one of two orders. Two nested wires of one order must overlap
    on an inner layer, so at most two such wires can fit simultaneously.
    """
    sites, micros, costs = plan['site'], plan['micro'], plan['cost']
    if plan.get('status') == 'pattern' or len(micros) != len(sites) or len(costs) != len(sites):
        raise ValueError('Expected one fixed budget and two endpoints per signal')
    for points in (sites, micros):
        if any(len(p) != 2 or any(type(x) is not int or x % 4 for x in p) for p in points):
            raise ValueError('Expected integer endpoints on the 4 um grid')
        if len(set(map(tuple, points))) != len(points):
            raise ValueError('Repeated terminal')
    lines = defaultdict(list)
    with localcontext() as ctx:
        ctx.prec = 48
        diagonal = Decimal(32).sqrt()*8
        for i, (s, t, value) in enumerate(zip(sites, micros, costs)):
            if type(value) not in (int, float, Decimal) or not math.isfinite(value) or value <= 0:
                raise ValueError('Invalid fixed cost')
            axis = int(abs(t[1]-s[1]) > abs(t[0]-s[0]))
            side = 1-axis
            ticks = abs(t[axis]-s[axis])//4
            if ticks < 8 or abs(t[side]-s[side]) != 8:
                continue
            if abs(Decimal(str(value)) - (4*(ticks-8)+diagonal)) > Decimal('0.000001'):
                continue
            sign = 1 if t[axis] > s[axis] else -1
            lines[axis, sign, s[side], t[side]].append((sign*s[axis], sign*t[axis], i))
    hits = []
    for (axis, sign, start, end), intervals in lines.items():
        ends, chains = [], []
        for _, t, i in sorted(intervals):
            k = bisect_left(ends, -t)
            chain = (chains[k-1] if k else [])+[i]
            if k == 2:
                axial = [abs(sites[j][axis]-micros[j][axis])//4-8 for j in chain]
                hits.append(dict(axis='xy'[axis], direction=sign, transverse_um=[start, end],
                                 outside_to_inside=chain, exact_axial_ticks=axial,
                                 exact_diagonal_ticks=8, in_layer_bends=0))
                break
            if k == len(ends):
                ends.append(-t)
                chains.append(chain)
            else:
                ends[k], chains[k] = -t, chain
    return hits


def inspect(path):
    blob = path.read_bytes()
    return dict(plan_sha256=sha256(blob).hexdigest(), scope=SCOPE,
                hits=scan(json.loads(blob, parse_float=Decimal)))


def swap(plan, names, constrained):
    """Reassign only a same-group unconstrained pair from a detected triple.

    Transferring integer axial ticks keeps the full diagonal budget, the C4
    set and the sum of both cost components. The result still needs routing.
    """
    groups = [name.split('_')[0] for name in names]
    if len(groups) != len(plan['site']):
        raise ValueError('Signal order mismatch')
    edited = dict(board=plan['board'], micro=plan['micro'], site=list(plan['site']),
                  cost=list(plan['cost']))
    swaps = []
    # Changing a nested pair decreases the inversion count. Bound work on
    # pathological inputs and report any remaining matches to the caller.
    for _ in range(8):
        previous = len(swaps)
        for hit in scan(edited):
            ids = hit['outside_to_inside']
            axis = 'xy'.index(hit['axis'])
            s = edited['site']
            for u, v in ((0, 2), (0, 1), (1, 2)):
                i, j = ids[u], ids[v]
                if groups[i] != groups[j] or groups[i] in constrained:
                    continue
                delta = hit['direction']*(s[j][axis]-s[i][axis])
                if delta <= 0 or delta % 4 or hit['exact_axial_ticks'][u] < delta//4:
                    continue
                s[i], s[j] = s[j], s[i]
                edited['cost'][i] -= delta
                edited['cost'][j] += delta
                swaps.append(dict(indices=[i, j], axis=hit['axis'], axial_ticks=delta//4,
                                  triple=ids))
                break
        if len(swaps) == previous:
            break
    if not swaps:
        return plan, []
    assert set(map(tuple, edited['site'])) == set(map(tuple, plan['site']))
    edited['candidate'] = math.fsum(edited['cost'])
    assert abs(edited['candidate']-math.fsum(plan['cost'])) < 1.e-6
    return edited, swaps


def stalled(plan, hits):
    """Stop repeated failed passes only while the actual triple stays fixed.

    The native router can exchange C4s, so a match on the input file alone
    is insufficient. Check the live jobs and require repeated failures.
    """
    if not hits:
        return None
    expected = []
    for hit in hits:
        ids = hit['outside_to_inside']
        states = [(i, [v//4 for v in (*plan['site'][i], *plan['micro'][i])]+[a, 8, 0])
                  for i, a in zip(ids, hit['exact_axial_ticks'])]
        expected.append((ids, states))
    consecutive = [0]*len(expected)

    def blocked(jobs, attempt, failed):
        for k, (ids, states) in enumerate(expected):
            if (any(i in failed for i in ids) and
                    all(jobs[i].tolist() == row for i, row in states)):
                consecutive[k] += 1
                if attempt >= 32 and consecutive[k] >= 8:
                    return ids
            else:
                consecutive[k] = 0
        return None
    return blocked
