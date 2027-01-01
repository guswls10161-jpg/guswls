"""Raw mathematical arm and independent integer proof replay, each in a fresh process.

The caller supplies a private, previously empty job directory with exactly three
input files. No lookup by signature. Never resume a prefix, route or solver state.
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path
from fractions import Fraction
from functools import partial
import shutil
import sys
import time
import json

if not __debug__ or not sys.dont_write_bytecode:
    raise RuntimeError("Verification requires assertions, Python -B and no -O")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import phases as run
import motif
from phases import get, save, sha

EPS = Fraction(1, 10**9)


def setup(board):
    import common
    d = common.setup(board)
    d.sigma = {g: q + EPS for g, q in d.sigma.items()}
    return d


def init():
    run.init_worker()
    run.certificate.setup = setup
    run.prefix.setup = setup
    run.certificate.ctx.cache_clear()


def raw(job, board):
    out = job/'public/raw'/board
    out.mkdir(parents=True, exist_ok=False)
    inputs = run.raw_inputs(board)
    save(job/'raw_inputs.json', dict(board=board, raw_inputs=inputs))
    run.prefix.solve_plan = partial(run.prefix.solve_plan, limit=240)
    run.prefix.work(out)
    import route17
    assert route17.DIRECT
    route17.warmup()
    start = time.perf_counter()
    plan = get(out/'plan_0.json')
    evidence = motif.inspect(out/'plan_0.json')
    save(job/'motif.json', evidence)
    routes, stats = route17.play(plan, run.SEED, verify=True,
                                blocked=motif.stalled(plan, evidence['hits']))
    if not (stats['strict'] and stats['valid']):
        save(job/'raw_failure.json', dict(board=board, raw_inputs=inputs,
             plan_sha256=evidence['plan_sha256'], status=stats['status'],
             attempts=stats['attempts'], calls=stats['wire_calls'],
             fixed_triplet=stats.get('fixed_triplet')))
        raise ValueError('Physical witness unavailable')
    save(out/'route.json', routes)
    assert sha(out/'route.json') == stats['route_sha']
    stats['physical_s'] = time.perf_counter()-start
    save(out/'physical.json', dict(**stats, board=board, arm='raw'))
    assert run.certificate.estimate(plan) == (
        stats['witness']['objective_n'], stats['witness']['objective_q'])
    files = ('partition.z','prefix.json','route.json','plan_0.json','physical.json')
    assert inputs == run.raw_inputs(board)
    save(out/'receipt.json',dict(board=board,hashes={k:sha(out/k) for k in files},
        raw_inputs=inputs, sigma_eps=str(EPS),physical_s=stats['physical_s'],
        calls=stats['wire_calls'],plan=get(out/'prefix.json'),cost=stats['objective']))
    print('PRIMAL', board, stats['wire_calls'], stats['objective'], flush=True)


def check_raw(job,board):
    if (job/'recovery').exists() or (job/'recovery.json').exists():
        raise ValueError('Recovery is outside the global proof pipeline')
    r = job/'public/raw'/board
    receipt = get(r/'receipt.json')
    assert receipt['raw_inputs'] == run.raw_inputs(board)
    assert receipt['sigma_eps'] == str(EPS) and receipt['board'] == board
    assert set(receipt['hashes']) == {'partition.z','prefix.json','route.json','plan_0.json','physical.json'}
    assert all(sha(r/k) == h for k,h in receipt['hashes'].items())
    return r


def prove(job,board):
    r = check_raw(job,board)
    d = job/'public/fixed'/board
    d.mkdir(parents=True,exist_ok=False)
    for k in ('partition.z','plan_0.json','route.json','prefix.json'):
        shutil.copyfile(r/k,d/k)
    w = get(r/'physical.json')
    save(d/'details.json',dict(signals=None,history=w.pop('history')))
    save(d/'physical.json',dict(w,arm='fixed'))
    policy = get(ROOT/'cut_rules.json')[board[-1]]
    save(d/'policy.json',policy)
    save(d/'guide.json',dict(plan_sha=sha(d/'plan_0.json'), route_sha=sha(d/'route.json'),
        source='algorithmic routing only; binding hashes, no learned guidance'))
    import cuts20
    start_ns=time.perf_counter_ns()
    g=run.prove(d)
    a=run.certificate.audit_cert(d,write=True)
    assert a['full'] and not a['unresolved'] and a['raw_lb'] >= a['threshold']
    assert a['witness']==get(d/'physical.json')['witness']
    c,s=run.proof_counts(d,g,a)
    assert g['math_branch'] and not c['guided_branches']
    record=dict(board=board,arm='fixed',gen_s=g['gen_s'],check_s=a['check_s'],
        proof_s=g['gen_s']+a['check_s'],proof_lp=c['proof_lp'],children=c['children'],
        proof_cuts=c['cuts'],guided=c['guided_branches'],restarts=int('abandoned' in g),
        full=a['full'],objective=a['witness']['objective'],route_sha=sha(d/'route.json'),**s,
        start_ns=start_ns,pid=os.getpid(),audit_sha=sha(d/'audit.json'))
    save(d/'metric.json',record)
    print('BOUND',board,record['proof_lp'],record['proof_s'],flush=True)


def replay(job,board):
    r=check_raw(job,board)
    d=job/'public/fixed'/board
    assert 'cuts20' not in sys.modules
    result=run.verify(d,replay=True)
    old=get(d/'metric.json')
    assert old['audit_sha']==sha(d/'audit.json')
    assert old['route_sha']==sha(d/'route.json')==sha(r/'route.json')
    assert old['objective']==result['objective'] and old['full'] and result['full']
    for key in ('partition.z','plan_0.json','prefix.json'):
        assert sha(d/key)==sha(r/key)
    packet=dict(result=result,board=board,arm='fixed',metric_sha=sha(d/'metric.json'),sigma_eps=str(EPS))
    clean=d/'replay.json'
    if clean.exists():
        stored=get(clean)
        for key in ('evidence','counts','objective','full'):
            assert stored['result'][key]==result[key]
        for key in ('metric_sha','sigma_eps','board','arm'):
            assert stored[key]==packet[key]
    else:
        save(clean,packet)
    print('INDEPENDENT_CHECK',board,flush=True)


def recover(job,board):
    from recovery_worker import solve
    return solve(job, board, setup)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=['raw','prove','replay','recover'])
    parser.add_argument('jobdir',type=Path)
    parser.add_argument('board',choices=run.BOARDS)
    args=parser.parse_args()
    job=args.jobdir.resolve()
    if Path.cwd().resolve()!=job or not (job/'data/ASK_competition').is_dir():
        raise ValueError('Invalid input sandbox')
    init()
    dict(raw=raw,prove=prove,replay=replay,recover=recover)[args.task](job,args.board)

