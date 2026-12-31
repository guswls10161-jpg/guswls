"""Independent checks for the nine published 4-layer ASK 2027 instances.

Distances are between complete planar polylines/points on shared layers.
This is a local interpretation of the revised specification, not an official judge.
"""
from collections import Counter, defaultdict
import csv
import json
from math import dist, gcd
from pathlib import Path

import numpy as np
import shapely as sh
import yaml


ROOT = Path(__file__).resolve().parents[1]
LAYERS = ('m1', 'm2', 'm3', 'm4')
EPS = 1e-8
DIR = [(1,0), (1,1), (0,1), (-1,1), (-1,0), (-1,-1), (0,-1), (1,-1)]


def check(ok, *info):
    if not ok:
        raise ValueError(info)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def instances():
    base, = ROOT.glob('*/ASK_competition')
    for size in ('small', 'medium', 'large'):
        for i in range(1, 4):
            yield base / size / f'instance_{size}_{i}'


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)


class Case:
    def __init__(self, folder, load_reference=True):
        self.folder = folder
        self.name = folder.name.removeprefix('instance_')
        problem = folder / 'problem'
        cfg = yaml.safe_load(next(problem.glob('*.yaml')).read_text(encoding='utf8'))
        self.width, self.height = cfg['layout']['W'], cfg['layout']['H']
        self.rho, self.eta = cfg['routing']['rho']['M1'], cfg['eta']
        self.sigma = {g:v for g,v in cfg['routing']['sigma'].items() if v is not None}
        self.phi = cfg['placement']['phi']
        self.cfg = cfg
        self.c4 = [(int(r['C4_x']), int(r['C4_y'])) for r in read_rows(problem / 'C4_candidate.csv')]
        self.micro, self.term = [], {}
        for r in read_rows(problem / 'micro_bump.csv'):
            pt = int(r['micro_x']), int(r['micro_y'])
            self.micro.append(pt)
            if r['group'] != 'dummy':
                self.term[r['group'] + '_' + r['micro_id']] = pt
        if load_reference:
            self.ref = read_json(folder / 'solution/routing_result.json')
            self.metrics = read_json(folder / 'solution/summary.json')['metrics']
        check(cfg['signal']['N'] == len(self.term), 'signal count')
        check((cfg['layout']['L'],cfg['spec']['delta'],self.eta) == (4,4,25), 'unexpected config')
        check((cfg['placement']['q'],cfg['placement']['p'],cfg['spec']['sc']['C4']) == (3,6,152), 'C4 config')
        self.bumps = {0:self.c4, 3:self.micro}
        self.trees = {j:sh.STRtree(sh.points(a)) for j,a in self.bumps.items()}


def windows(pt):
    # All 3x3 windows containing this site, also counting partial boundary windows.
    x, y = pt
    for dx in (0,152,304):
        for dy in (0,152,304):
            yield x-dx, y-dy


def segment_metrics(line, case):
    directions, nodes = [], set()
    length = 0.0
    check(len(line) >= 2, 'missing path')
    for x,y in line:
        check(0 <= x <= case.width and 0 <= y <= case.height and x%4 == y%4 == 0, 'off grid',x,y)
    for p,q in zip(line,line[1:]):
        dx,dy = int(q[0]-p[0]), int(q[1]-p[1])
        scale = gcd(dx,dy)
        check(scale > 0, 'zero-length segment')
        u,v = dx//scale,dy//scale
        check((u,v) in DIR, 'invalid direction')
        directions.append(DIR.index((u,v)))
        for t in range(0,scale,4):
            node = p[0]+u*t, p[1]+v*t
            check(node not in nodes, 'node revisited', node)
            nodes.add(node)
        length += dist(p,q)
    check(tuple(line[-1]) not in nodes, 'endpoint revisited')
    turns = [(b-a)%8 for a,b in zip(directions,directions[1:])]
    check(set(turns) <= {0,1,7}, 'turn > 45 degrees')
    return length, sum(t != 0 for t in turns)


def verify(case, routes):
    names = [r['netname'] for r in routes]
    n = len(names)
    check(n == len(case.term) and set(names) == set(case.term), 'net list')
    selected = [tuple(r['m1'][0]) for r in routes]
    check(len(set(selected)) == n and set(selected) <= set(case.c4), 'C4 assignment')
    peak = max(Counter(w for pt in selected for w in windows(pt)).values())
    check(peak <= 6, 'density', peak)
    lens, bends = np.zeros((n,4)), 0
    groups = defaultdict(list)
    for i,r in enumerate(routes):
        name = names[i]
        check(tuple(r['m4'][-1]) == case.term[name], 'micro terminal', name)
        for j,key in enumerate(LAYERS):
            if j:
                check(tuple(r[key][0]) == tuple(r[LAYERS[j-1]][-1]), 'discontinuity',name,key)
            lens[i,j], b = segment_metrics(r[key],case)
            bends += b
        groups[name.split('_')[0]].append(lens[i].sum())
    for g,sigma in case.sigma.items():
        check(max(groups[g]) <= (1+sigma)*min(groups[g])+EPS, 'skew',g)
    total = float(lens.sum())
    for j,key in enumerate(LAYERS):
        lim = case.cfg['routing']['rho'][key.upper()]
        if lim is not None:
            check(lens[:,j].sum() <= lim*total+EPS, 'layer ratio', key)
        wires = np.array([sh.LineString(r[key]) for r in routes])
        vias = sh.points([r[LAYERS[k]][-1] for k in (j-1,j) if 0<=k<3 for r in routes])
        def close(tree, objects, spacing):
            return tree.query(objects, predicate='dwithin', distance=spacing-EPS)
        wt,vt = sh.STRtree(wires),sh.STRtree(vias)
        a,b = close(wt,wires,8)
        check((a == b).all(), 'wire-wire',key)
        a,b = close(vt,vias,12)
        check((a == b).all(), 'via-via incl. own',key)
        a,b = close(vt,wires,10)
        check((a == b%n).all(), 'wire-via',key)
        if j in case.bumps:
            tree = case.trees[j]
            a,b = close(tree,wires,26 if j==0 else 18)
            # Every wire must hit exactly its own bump, already checked at its endpoint.
            check(len(a) == n and len(set(a)) == n, 'wire-bump',key)
            a,b = close(tree,vias,28 if j==0 else 20)
            check(len(a) == 0, 'via-bump incl. own',key)
    return dict(length=total, bends=bends, objective=total+case.eta*bends,
                m1_pct=float(100*lens[:,0].sum()/total), peak=peak)


def baseline(case):
    result = verify(case,case.ref)
    for k,official in [('length','total_routing_length'),('bends','total_bends'),('objective','objective')]:
        check(abs(result[k]-case.metrics[official]) < 0.001, 'reference mismatch',case.name,k)
    return result


if __name__ == '__main__':
    for folder in instances():
        data = Case(folder)
        print(data.name,baseline(data),flush=True)
