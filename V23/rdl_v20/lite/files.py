"""Paths and deterministic serialization shared by the offline export and CPU runtime."""
from pathlib import Path
from hashlib import sha256
import json

HERE = Path(__file__).resolve().parent
HOME = HERE.parent
V17 = HOME.parent / 'rdl_v17'
MODELS = HERE / 'models'
BOARDS = tuple(f'{size}_{fold}' for size in ('small', 'medium', 'large') for fold in (1, 2, 3))


def split(fold):
    test = [b for b in BOARDS if b.endswith('_' + str(fold))]
    return sorted(set(BOARDS) - set(test)), test


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    if not path.resolve().is_relative_to(HOME):
        raise ValueError(f'Outside V20: {path}')
    payload = json.dumps(data, allow_nan=False, default=lambda x: x.tolist(),
                         separators=(',', ':')).encode()
    with path.open('xb') as stream:
        stream.write(payload)


def read_plan(folder):
    plan = read(folder / 'plan_0.json')
    if (folder.name not in BOARDS or plan['board'] != folder.name or
            plan['status'] != 'Optimal' or not abs(sum(plan['cost']) - plan['candidate']) < 1e-4):
        raise ValueError(f'Invalid assignment in {folder}')
    return plan
