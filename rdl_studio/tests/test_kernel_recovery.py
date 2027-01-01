"""Regression checks for exact-budget conflicts, sparse C4s, and proof isolation.

Each numerical process runs against temporary input copies, never a live job.
"""
import csv
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from precision.kernel import motif

ROOT = Path(__file__).resolve().parents[1]
KERNEL = ROOT / 'precision/kernel'


def nested():
    # A three-net projection of a four-layer layout. No complete assignment,
    # reference route or stored certificate is needed.
    return dict(board='large_3', site=[[7448, 5592], [7448, 5744], [7448, 6048]],
                micro=[[7440, 6336], [7440, 6240], [7440, 6144]],
                cost=[4*a + 8*math.sqrt(32) for a in (178, 116, 16)])


@pytest.mark.parametrize("axis,sign", [(0, 1), (0, -1), (1, 1), (1, -1)])
def test_nested_triplet_and_exact_swap(axis, sign):
    plan = nested()
    for key in ('site', 'micro'):
        for p in plan[key]:
            if not axis:
                p.reverse()
            if sign < 0:
                p[axis] = 10000-p[axis]
    before = json.dumps(plan)
    match, = motif.scan(plan)
    assert match['axis'] == 'xy'[axis] and match['direction'] == sign
    assert match['outside_to_inside'] == [0, 1, 2]
    assert match['exact_axial_ticks'] == [178, 116, 16]
    edited, swaps = motif.swap(plan, ['G2_1', 'G2_2', 'G2_3'], {'G1'})
    assert swaps[0]['indices'] == [0, 2] and swaps[0]['axial_ticks'] == 114
    assert edited['site'] == list(reversed(plan['site']))
    assert not motif.scan(edited)
    assert math.fsum(edited['cost']) == pytest.approx(math.fsum(plan['cost']), abs=1.e-9)
    assert json.dumps(plan) == before


def test_triplet_scope_and_group_restrictions():
    plan = nested()
    _, swaps = motif.swap(plan, ['G1_1','G1_2','G1_3'], {'G1'})
    assert not swaps
    _, swaps = motif.swap(plan, ['G1_1','G2_1','G3_1'], set())
    assert not swaps
    # An additional diagonal detour or one paid bend invalidates this proof.
    for difference in (8*(math.sqrt(2)-1), 25):
        changed = nested()
        changed['cost'][0] += difference
        assert not motif.scan(changed)
    changed = nested()
    changed['site'][0][0] += 4
    assert not motif.scan(changed)
    with pytest.raises(ValueError):
        motif.scan(dict(plan,status='pattern'))
    with pytest.raises(ValueError):
        motif.scan(dict(plan,cost=[float('nan')]*3))
    with pytest.raises(ValueError):
        motif.scan(dict(plan,site=[plan['site'][0]]*3))


def test_guard_uses_live_endpoints_and_failed_nets():
    plan = nested()
    jobs = np.asarray([[p[0]//4, p[1]//4, q[0]//4, q[1]//4, a, 8, 0]
                       for p, q, a in zip(plan['site'],plan['micro'],(178,116,16))])
    blocked = motif.stalled(plan, motif.scan(plan))
    for i in range(1,32):
        assert blocked(jobs, i, [i%3]) is None
    assert blocked(jobs, 32, [1]) == [0, 1, 2]
    jobs[[0,2],:2] = jobs[[2,0],:2]
    assert blocked(jobs, 33, [1]) is None
    jobs[[0,2],:2] = jobs[[2,0],:2]
    assert blocked(jobs, 34, [0]) is None
    assert blocked(jobs, 35, [7]) is None
    assert motif.stalled(plan, []) is None


def sandbox(tmp_path):
    folder = tmp_path/'data/ASK_competition/small/instance_small_1/problem'
    shutil.copytree(ROOT/'samples/small_1',folder)
    return folder


def child(tmp_path, args, success=True):
    env = {k:v for k,v in os.environ.items() if k.upper() not in ('PYTHONHOME','PYTHONPATH')}
    proc = subprocess.run([sys.executable, '-s', '-B', '-X', 'utf8', *args],
                          cwd=tmp_path, env=env, capture_output=True, timeout=90)
    assert (proc.returncode == 0) == success, (proc.stdout+proc.stderr).decode('utf8','replace')
    return proc


def test_real_lattice_checks_sparse_membership(tmp_path):
    sandbox(tmp_path)
    # With zero prices and a wide band, the sample has omitted pairs just
    # outside its radial cutoff. Rechecking membership is essential here.
    code = textwrap.dedent("""
        import sys
        sys.path.insert(0,sys.argv[1])
        import worker
        worker.init()
        import common, narrow, numpy as np
        d = worker.setup('small_1')
        rec = dict(intervals=[(0,len(common.minima())-1) for _ in d.groups], price=0)
        box = common.boxof(rec)
        rec['bound'] = d.evaluate(d.costs(box), np.zeros(d.m+d.w,np.int64),box)[0]
        data = dict(leaves=[rec], prices=[[]])
        band = 1300
        upper = rec['bound'] + band*common.T
        try:
            common.domain(d,rec,data,upper)
        except AssertionError as exc:
            assert exc.args[0][0] == 'small_1'
        else:
            raise AssertionError('Expected an omitted candidate')
        report = narrow.augment(d,data,band)
        assert report['extra_arcs'] > 0 and report['affected_nets'] > 0
        assert len(d.i) == report['original_arcs']+report['extra_arcs']
        assert np.all(np.diff(d.i*d.m+d.j)>0)
        checked = common.domain(d,rec,data,upper)
        assert checked.lb == rec['bound'] and len(checked.i)
        assert narrow.augment(d,data,band)['extra_arcs'] == 0
    """)
    child(tmp_path,['-c',code,str(KERNEL)])


def test_existing_unchanged_assignment_skips_repeat_and_blocks_proof(tmp_path):
    folder = sandbox(tmp_path)
    def points(name,kind):
        with (folder/name).open(encoding='utf-8-sig',newline='') as f:
            return [[int(r[kind+'_x']),int(r[kind+'_y'])] for r in csv.DictReader(f)
                    if r.get('group')!='dummy']
    micro = points('micro_bump.csv','micro')
    site = points('C4_candidate.csv','C4')[:len(micro)]
    # This is an endpoint-only test double, never a valid witness.
    plan = dict(board='small_1',site=site,micro=micro,cost=[1600]*len(micro))
    path = tmp_path/'public/raw/small_1/plan_0.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(plan),encoding='utf8')
    original = path.read_bytes()
    def run(stage,success=True):
        return child(tmp_path,[str(KERNEL/'worker.py'),stage,str(tmp_path),'small_1'],success)
    run('recover')
    doc = json.loads((tmp_path/'recovery.json').read_bytes())
    assert doc['mode']=='existing' and doc['status']=='needs_repair'
    assert not doc['valid'] and not doc['proof_eligible'] and doc['calls']==0
    assert doc['plan']=='public/raw/small_1/plan_0.json' and path.read_bytes()==original
    assert doc['details']['strict_skipped']=='unchanged_assignment'
    assert not (path.parent/'receipt.json').exists()
    for task in ('prove','replay'):
        assert b'outside the global proof' in run(task,False).stderr
