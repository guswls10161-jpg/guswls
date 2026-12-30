"""V20 CPU-only physical routing, compatible with the V17 proof handoff."""
from functools import lru_cache
from pathlib import Path
import sys
from time import perf_counter as clock

from .files import HOME, V17, MODELS, read, read_plan, sha, split, write


@lru_cache(maxsize=1)
def _runtime():
    # V18 times model loading after interpreter imports and native warmup.
    start = clock()
    from .predict import Policy
    import numpy
    import scipy
    original = sys.path[:]
    try:
        sys.path.insert(0, str(V17))
        import route17
    finally:
        sys.path[:] = original
    if (not route17.DIRECT or Path(route17.__file__).resolve().parent != V17 or
            Path(route17.native.__wrapped__.__code__.co_filename).resolve().parent != V17 / 'routing'):
        raise RuntimeError('Run with the laboratory CPU interpreter and original V17 router')
    imports_s = clock() - start

    # Guard V17's auto-builder. Never create or replace a library in the old tree.
    start = clock()
    dll = V17 / 'routing/exchange.dll'
    if any(dll.stat().st_mtime_ns < (dll.parent / name).stat().st_mtime_ns
           for name in ('exchange.c', 'rays15.c', 'repair.c')):
        raise RuntimeError('V17 requires a current, prebuilt exchange.dll')
    route17.warmup()
    native_s = clock() - start

    start = clock()
    path = MODELS / 'manifest.json'
    manifest = read(path)
    if manifest['format'] != 1 or [row['fold'] for row in manifest['folds']] != [1, 2, 3]:
        raise ValueError('Unknown CPU model format or folds')
    model = dict(name='V20 CPU GNN, greedy PPO and constant global policy', device='cpu',
                 numpy=numpy.__version__, scipy=scipy.__version__, manifest_sha=sha(path),
                 model_bytes=manifest['model_bytes'], torch=False, qwen_runtime=False)
    load_s = clock() - start
    deploy, policies = [], {}
    for info in manifest['folds']:
        start = clock()
        f = info['fold']
        if (info['training'], info['excluded']) != split(f):
            raise ValueError('Invalid fold assignment')
        brain = MODELS / f'fold{f}.npz'
        global_file = MODELS / f'fold{f}.json'
        for key, file in [('brain', brain), ('qwen', global_file)]:
            if HOME / info[key + '_path'] != file or sha(file) != info[key + '_sha']:
                raise ValueError(f'Frozen policy mismatch: {file}')
        global_policy = read(global_file)
        votes = global_policy['votes']
        if len(votes) != 4 or sum(votes) != len(info['training']) or global_policy['fold'] != f:
            raise ValueError('Wrong action histogram')
        policy = Policy(brain, info['selected'], votes)
        if policy.global_choice() != global_policy['action']:
            raise ValueError('Inconsistent majority vote')
        policies[f] = policy
        deploy.append(dict(info, load_s=clock() - start))
    metadata = dict(model=model, deploy=deploy, model_load_s=load_s, imports_s=imports_s,
                    native_s=native_s, total_s=load_s + sum(r['load_s'] for r in deploy))
    return route17, policies, metadata


def startup():
    """Return one measurement per process. Use total_s for all three model loads."""
    return _runtime()[2]


def play(folder, seed=151, arm='v20'):
    """Route a new raw assignment and emit the same physical evidence files as V18."""
    folder = Path(folder).resolve()
    if not folder.is_relative_to(HOME):
        raise ValueError('Destination must be inside V20')
    for name in ('route.json', 'physical.json', 'details.json', 'guide.json'):
        if (folder / name).exists():
            raise FileExistsError(folder / name)
    router, policies, metadata = _runtime()
    begin = clock()
    plan = read_plan(folder)
    board = plan['board']
    f = int(board[-1])
    model = metadata['deploy'][f - 1]
    if board not in model['excluded'] or board in model['training']:
        raise ValueError('Board is not held out')
    policy = policies[f]
    t = clock()
    key, graph, risk = policy.rank(plan)
    gnn_s = clock() - t
    t = clock()
    action = policy.global_choice()
    global_s = clock() - t
    records, ppo_s = [], 0.

    def decide(step, failed):
        nonlocal ppo_s
        tic = clock()
        rec = policy.act(key, graph, risk, failed, action, step)
        records.append(rec)
        ppo_s += clock() - tic
        return rec['action']

    routes, stats = router.play(plan, seed, action, risk, decide, verify=True)
    if not (routes and stats['valid'] and stats['strict'] and
            stats['ppo_actions'] == [rec['action'] for rec in records]):
        raise RuntimeError((board, seed, stats['status']))
    write(folder / 'route.json', routes)
    if sha(folder / 'route.json') != stats['route_sha']:
        raise RuntimeError('Independent route serialization hash mismatch')
    elapsed = clock() - begin
    t = clock()
    hashes = {k: model[k] for k in ('qwen_sha', 'brain_sha', 'teacher_qwen_sha', 'teacher_brain_sha')}
    guide = dict(risk=risk, qwen=action, ppo=records[-1]['action'], fold=f, **hashes,
                 plan_sha=sha(folder / 'plan_0.json'), route_sha=stats['route_sha'])
    write(folder / 'guide.json', guide)
    transfer_s = clock() - t
    pred = dict(action=action, method='constant majority', votes=policy.votes, seconds=global_s)
    signals = dict(model=model, pred=pred, records=records, risk=risk, input=None)
    write(folder / 'details.json', dict(signals=signals, history=stats.pop('history')))
    result = dict(**stats, board=board, arm=arm, main=True, n=len(risk), physical_s=elapsed,
                  qwen_s=0., rag_s=0., global_s=global_s, gnn_s=gnn_s, ppo_s=ppo_s,
                  transfer_s=transfer_s, first_n=len(stats['first_failed']),
                  second_n=len(stats['second_failed']))
    write(folder / 'physical.json', result)
    return result
