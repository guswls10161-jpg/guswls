"""V21 CPU stages derived from V20 bench/run. All V21 branches use pure math."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import nullcontext, contextmanager
from collections import Counter
import math
import re
from functools import partial
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import zlib

HERE = Path(__file__).resolve().parent
HOME = Path.cwd().resolve()
SOLVER = HERE / 'bounds'
V20 = HERE
ARMS = ('math', 'v20', 'fixed', 'frozen', 'online')
def use_cuts(arm):
    return arm not in ('math', 'v17', 'v18')
def pure(arm):
    return arm not in ('v17','v18','v20')
BOARDS = tuple(f'{size}_{f}' for size in ('small', 'medium', 'large') for f in (1, 2, 3))
STAGES = ('raw', 'proof', 'check', 'recheck')
SEED = 151

sys.dont_write_bytecode = True
os.environ.update(PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='',
                  OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
sys.path[:0] = [str(HERE), str(SOLVER)]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get(path):
    data = path.read_bytes()
    return json.loads(zlib.decompress(data) if path.suffix == '.z' else data)


def save(path, data):
    """The worker substitutes only the V17 output functions. Proof files use V17 compression."""
    if not path.resolve().is_relative_to(HOME):
        raise ValueError(f'Invalid V21 output path {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, default=lambda x: x.tolist(), ensure_ascii=False,
                         allow_nan=False, separators=(',', ':')).encode()
    temp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    temp.write_bytes(zlib.compress(payload, 2) if path.suffix == '.z' else payload)
    temp.replace(path)


def init_worker(barrier=None):
    global latch, certificate, prefix
    latch = barrier
    try:
        src = SOLVER / 'arcs' / 'arc14.c'
        binary = src.with_name('arc14_' + sha(src)[:12] + ('.dll' if os.name == 'nt' else '.so'))
        if not binary.is_file():
            # Compiling a missing DLL would alter V17.
            raise FileNotFoundError(binary)
        import certify as certificate
        import prefix
        for module in (certificate, prefix):
            if Path(module.__file__).resolve().parent != SOLVER:
                raise ImportError(module.__file__)
            module.save = save
    except BaseException:
        if latch is not None: latch.abort()
        raise


def raw_inputs(board):
    problem = HOME / 'data/ASK_competition' / board.split('_')[0] / ('instance_' + board) / 'problem'
    return {k: sha(problem / k) for k in (f'input_{board}.yaml', 'C4_candidate.csv', 'micro_bump.csv')}


def generate(folder):
    q = get(folder / 'plan_0.json')
    w = get(folder / 'physical.json')
    assert (w['board'], w['arm'], w['seed']) == (folder.name, folder.parent.name, SEED)
    assert w['valid'] and w['strict'] and w['route_sha'] == sha(folder / 'route.json')
    if w['arm'] != 'math':
        guide = get(folder / 'guide.json')
        assert guide['route_sha'] == w['route_sha'] and guide['plan_sha'] == sha(folder / 'plan_0.json')
    pair = (w['witness']['objective_n'], w['witness']['objective_q'])
    assert pair == certificate.estimate(q)
    save(folder / 'target.json', dict(pair=pair))
    active = certificate.todo(folder)
    for k in active:
        certificate.attempt(folder, k)
    pending = certificate.unclosed(folder)
    # The original retry assumes an unsplit root. A different cut order can leave
    # a recursively split region open. In that case restart from the raw partition.
    retry = [k for k in pending if 'cg' in get(folder / 'proof' / f'{k}.z')['tree']]
    if retry and len(retry) == len(pending):
        mode = 'pool' if len(pending) > 1 else 'bb'
        if mode == 'pool':
            certificate.poolrows(folder)
        for k in retry:
            certificate.attempt(folder, k, mode, 750)
    else:
        retry = []
    pending = certificate.unclosed(folder)
    return dict(board=folder.name, arm=folder.parent.name, active=active, retry=retry, open=pending)


@contextmanager
def math_only(enabled):
    """Keep V17 search and branch scoring. Ignore physical guide.json even during retries."""
    if not enabled:
        yield
        return
    saved = certificate.BranchGuide, certificate.solve_tree
    def unguided(*args, **kwargs):
        if kwargs.get('guide') is not None or len(args)>10:
            raise RuntimeError('Learned branch attempt in a pure-math arm')
        return saved[1](*args, **kwargs)
    certificate.BranchGuide = lambda *args,**kwargs: None
    certificate.solve_tree = unguided
    try:
        yield
    finally:
        certificate.BranchGuide, certificate.solve_tree = saved

def prove(folder):
    folder = Path(folder).resolve()
    if not __debug__ or not folder.is_relative_to(HOME) or folder.name not in BOARDS:
        raise ValueError(folder)
    for path in ('generate.json','audit.json','cuts20.json','target.json','proof','abandoned','union.z'):
        if (folder/path).exists():
            raise FileExistsError(folder/path)
    with math_only(pure(folder.parent.name)):
        return _prove(folder)

def _prove(folder):
    start = time.perf_counter()
    scope = nullcontext()
    if use_cuts(folder.parent.name):
        import cuts20
        assert Path(cuts20.__file__).resolve().parent == V20/'cuts20'
        cuts20.HOME = HOME
        policy = get(folder / 'policy.json')
        parsed = cuts20.Policy.from_json(policy)
        assert parsed.cut is not None
        assert (parsed.branch is None) == pure(folder.parent.name)
        scope = cuts20.online(folder, policy)
    with scope:
        result = generate(folder)
    if result['open'] and use_cuts(folder.parent.name):
        # Only an incomplete bound triggers fallback. A failed audit remains fatal.
        # Keep every first-pass trace for cost accounting and rerun unmodified V17.
        failed = result
        backup = time.perf_counter()
        archive = folder / 'abandoned'
        archive.mkdir()
        for name in ('proof', 'union.z'):
            if (folder / name).exists():
                (folder / name).rename(archive / name)
        result = generate(folder)
        result.update(abandoned=failed, restart_s=time.perf_counter() - backup)
    if result['open']:
        raise RuntimeError(f"Unresolved regions in {folder}: {result['open']}")
    result['gen_s'] = time.perf_counter() - start
    result['math_branch'] = pure(folder.parent.name)
    save(folder / 'generate.json', result)
    return result


CUT_STATS = ('cut_rounds changed_rounds changed_cuts cut_candidates basis_rows parity_rows '
             'cut_stops pool_rounds branch_program_splits branch_program_changes cut_s branch_s').split()

def duration(value):
    assert type(value) in (int,float) and math.isfinite(value) and value >= 0
    return value

def read_attempt(folder, attempt, threshold, archive=False):
    root = folder / 'abandoned' if archive else folder
    counts, decisions, unclosed = Counter(), [], []
    assert {f.name for f in (root / 'proof').glob('*.z')} == {f'{k}.z' for k in attempt['active']}
    for k in attempt['active']:
        item = get(root / 'proof' / f'{k}.z')
        assert item['k'] == k and item['lb'] == max(t['lb'] for t in item['trace'])
        if item['lb'] < threshold:
            unclosed.append(k)
        assert item['trace'][0]['mode'] == 'first'
        assert len(item['trace']) == 1 + int(k in attempt['retry'])
        for trace in item['trace']:
            duration(trace['seconds'])
            assert all(type(x) == int and x >= 0 for x in trace['counts'].values())
            counts.update(trace['counts'])
            if 'steering' in trace:
                assert not pure(folder.parent.name)
                assert trace['steering']['guide_sha256'] == sha(folder / 'guide.json')
                decisions.extend(trace['steering']['decisions'])
    assert unclosed == attempt['open']
    assert len(decisions) == counts['guided_branches']
    assert sum(d['eligible'] > 1 for d in decisions) == counts['guided_contests']
    assert sum(d['actual_row'] != d['math_row'] for d in decisions) == counts['changed_branches']
    assert counts['fallback_lp'] <= counts['proof_lp'] and counts['fallback_children'] <= counts['children']
    assert counts['children'] % 2 == 0 and counts['children'] <= counts['proof_lp']
    if pure(folder.parent.name):
        assert not decisions
        assert all(counts[k] == 0 for k in ('guided_branches','guided_contests','changed_branches',
            'branch_program_splits','branch_program_changes','proof_fallbacks'))
    return counts

def proof_counts(folder, generator, audit):
    counts = read_attempt(folder, generator, audit['threshold'])
    assert dict(counts) == audit['counts']
    assert generator['math_branch'] == pure(folder.parent.name)
    stats = dict.fromkeys(CUT_STATS, 0)
    if use_cuts(folder.parent.name):
        import cuts20
        first = counts
        if 'abandoned' in generator:
            previous = generator['abandoned']
            assert previous['open'] and previous['active'] == generator['active']
            first = read_attempt(folder, previous, audit['threshold'], archive=True)
            counts.update(first)
        log = get(folder / 'cuts20.json')
        assert log['board'] == folder.name and log['policy'] == get(folder / 'policy.json')
        assert log['open'] == generator.get('abandoned', generator)['open']
        assert (cuts20.Policy.from_json(log['policy']).branch is None) == pure(folder.parent.name)
        for key in cuts20.TRACE_KEYS:
            assert log[key] == first[key], (folder, key, log[key], first[key])
        cuts20.replay(folder)
        stats = {key: duration(log[key]) for key in CUT_STATS}
        assert stats['changed_rounds'] <= stats['cut_rounds'] <= first['cuts']
        assert stats['changed_cuts'] <= stats['cut_candidates']
        assert stats['cut_s'] <= generator['gen_s'] and stats['branch_s'] <= generator['gen_s']
    else:
        assert 'abandoned' not in generator
    return counts, stats

def train_one(folder):
    """Fresh certificate plus first exact audit. Call from a process, never worker threads."""
    init_worker()
    folder = Path(folder).resolve()
    g = prove(folder)
    a = certificate.audit_cert(folder, write=True)
    assert a['full'] and not a['unresolved'] and a['raw_lb'] >= a['threshold']
    assert a['witness'] == get(folder / 'physical.json')['witness']
    counts, stats = proof_counts(folder, g, a)
    return dict(board=folder.name, arm=folder.parent.name, gen_s=g['gen_s'], check_s=a['check_s'],
        proof_s=g['gen_s']+a['check_s'], proof_lp=counts['proof_lp'], children=counts['children'],
        proof_cuts=counts['cuts'], proof_fallbacks=counts['proof_fallbacks'], guided=counts['guided_branches'],
        board_restarts=int('abandoned' in g), full=a['full'], objective=a['witness']['objective'],
        audit_sha=sha(folder/'audit.json'), **stats)

def evidence(folder):
    names = ['partition.z', 'prefix.json', 'plan_0.json', 'route.json', 'physical.json',
             'details.json', 'target.json', 'generate.json', 'audit.json']
    if folder.parent.name != 'math':
        names.append('guide.json')
    if use_cuts(folder.parent.name):
        names.extend(['policy.json', 'cuts20.json'])
    if (folder / 'bind.json').is_file():
        names.append('bind.json')
    if (folder / 'union.z').is_file():
        names.append('union.z')
    generator = get(folder / 'generate.json')
    names.extend(f'proof/{k}.z' for k in generator['active'])
    if 'abandoned' in generator:
        names.extend(f'abandoned/proof/{k}.z' for k in generator['abandoned']['active'])
        if (folder / 'abandoned/union.z').is_file():
            names.append('abandoned/union.z')
    return {name: sha(folder / name) for name in names}


def verify(folder, replay):
    # Neither checking process imports or installs a learned strategy.
    assert 'cuts20' not in sys.modules
    record = certificate.audit_cert(folder, write=not replay)
    assert record['full'] and not record['unresolved'] and record['raw_lb'] >= record['threshold']
    if replay:
        old = get(folder / 'audit.json')
        assert {k: v for k, v in record.items() if k != 'check_s'} == {
            k: v for k, v in old.items() if k != 'check_s'}
    result = dict(objective=record['witness']['objective'], check_s=record['check_s'],
                  counts=record['counts'], full=record['full'])
    if replay:
        result['evidence'] = evidence(folder)
    return result

