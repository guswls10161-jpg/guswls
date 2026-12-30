"""Portable Windows entry point for the V23 CPU release."""
import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
V = BASE / 'rdl_v23'
Q = V / 'qwen'
DATA = BASE / 'data' / 'ASK_competition'
BOARDS = [f'{s}_{i}' for s in ('small', 'medium', 'large') for i in (1, 2, 3)]
sys.dont_write_bytecode = True


def read(p):
    return json.loads(p.read_bytes())


def verify():
    for rel, expected in read(BASE / 'checksums.json').items():
        if hashlib.sha256((BASE / rel).read_bytes()).hexdigest() != expected:
            raise ValueError(f'File changed or corrupt: {rel}')
    stage = Q / 'adapters' / 'stage2'
    info = read(stage / 'fit.json')
    assert hashlib.sha256((stage / 'adapter_model.safetensors').read_bytes()).hexdigest() == info['post_sha']
    assert info['n_trainable'] == 1212416
    with (V / 'results/public_v23.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert sorted(r['instance'] for r in rows) == sorted(BOARDS)
    total = 0
    for r in rows:
        obj = float(r['length']) + 25 * int(r['bends'])
        score = 100 - 50 * obj / float(r['reference'])
        assert abs(obj - float(r['objective'])) < 1e-6 and abs(score - float(r['score'])) < 1e-8
        assert int(r['gap']) == 0
        total += score * dict(small=.2, medium=.3, large=.5)[r['instance'].split('_')[0]] / 3
    assert abs(total - float(read(V / 'results/package.json')['score'])) < 1e-8
    print(f'File hashes OK. Qwen LoRA {info["n_trainable"]:,} parameters. Archived weighted score {total:.12f} (9 boards).')


def prepare_data(folder, board):
    rel = Path(board.split('_')[0]) / ('instance_' + board)
    source = folder.expanduser().resolve()
    if (source / 'ASK_competition').is_dir():
        source /= 'ASK_competition'
    entries = [f'problem/input_{board}.yaml', 'problem/micro_bump.csv', 'problem/C4_candidate.csv',
               'solution/routing_result.json', 'solution/summary.json']
    checked = {}
    expected = read(BASE / 'public_inputs.json')[board]
    for name in entries:
        file = source / rel / name
        if not file.is_file():
            raise SystemExit(f'Missing {file}. Pass --data with the folder containing small, medium and large.')
        raw = file.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected[name]:
            raise SystemExit(f'Unexpected benchmark version or changed file: {file}')
        target = DATA / rel / name
        if target.exists() and target.read_bytes() != raw:
            raise SystemExit(f'Existing file differs. Please check {target}')
        checked[target] = raw
    for target, raw in checked.items():
        if not target.exists():
            target.parent.mkdir(exist_ok=True, parents=True)
            with target.open('xb') as out:
                out.write(raw)


def local_viewer(folder, board):
    # Render only the locally calculated route. No route coordinates in the shared HTML.
    summary = read(folder / 'demo.json')
    text = (V / 'report.html').read_text(encoding='utf-8')
    marker = '<script id="raw" type="application/json">'
    data, _ = json.JSONDecoder().raw_decode(text.split(marker, 1)[1])
    row, = [r for r in data['public'] if r['instance'] == board]
    routes = read(folder / 'route.json')
    if hashlib.sha256((folder / 'route.json').read_bytes()).hexdigest() != summary['route']:
        raise ValueError('Route has changed')
    lines = [[r['netname']] + [r[f'm{i}'] for i in range(1, 5)] for r in routes]
    data['routes'] = {board: lines}
    data['public'] = [dict(row, hit_seconds=summary['hit_wall_s'], proof_seconds=summary['proof_s'],
                           objective=summary['objective'], score=summary['score'],
                           proof_lp=summary['proof_lp'], children=summary['children'])]
    payload = json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    for symbol in '<>&':
        payload = payload.replace(symbol, chr(92) + 'u%04x' % ord(symbol))
    template = (V / 'dashboard23.html').read_text(encoding='utf-8')
    template = template.replace('검산한 공개 배선', '이번 실행의 배선').replace('제출 경로 JSON의 좌표를 그대로 그렸다.', '이번 실행으로 검산한 경로를 표시한다. 성능 비교 표는 기존 실험 기록이다.')
    path = folder / 'viewer.html'
    path.write_text(template.replace('__MEASURED_DATA__', payload), encoding='utf-8')
    print('Local routing viewer:', path)


def run(board):
    if sys.platform != 'win32' or sys.maxsize < 2**32:
        raise SystemExit('This routing build requires 64-bit Windows.')
    for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[name] = '1'
    sys.path[:0] = [str(V), str(BASE / 'rdl_v17')]
    import demo23
    from arcs.geometry14 import lib
    from routing.lift import native
    import policy_test
    print('Compiling/loading the local C router and verifier. The first run may take several minutes.', flush=True)
    lib()
    native()
    import lite
    print('GNN and PPO folds:', len(lite.startup()['deploy']))
    print('HEM self-test:', policy_test.test()['status'])
    demo23.init23(None)
    folder = demo23.run_board(board)
    local_viewer(folder, board)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Please rerun without -O or PYTHONOPTIMIZE.')
    parser = argparse.ArgumentParser()
    parser.add_argument('board', nargs='?', choices=BOARDS)
    parser.add_argument('--data', type=Path, default=DATA)
    args = parser.parse_args()
    verify()
    if args.board:
        prepare_data(args.data, args.board)
        run(args.board)
