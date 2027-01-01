"""Run the same fixed-site physical repair as Studio in an isolated process."""
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from precision.primary.intervene import run_repair
from precision.audit_cli import BOARDS, instance, read

def main():
    board, = sys.argv[1:]
    if board not in BOARDS or not __debug__:
        raise ValueError("invalid profile or assertions disabled")
    job = Path.cwd()
    problem = instance(job/'data/ASK_competition', board)/'problem'
    rec = read(job/'recovery.json')
    path = (job/rec['plan']).resolve()
    if not path.is_relative_to(job) or rec['valid']:
        raise ValueError("invalid repair scope")
    solution = run_repair(problem, path, board, source=rec['mode'])
    with Path('repair.json').open('x', encoding='utf8') as f:
        json.dump(solution, f, ensure_ascii=False, allow_nan=False, separators=(',',':'))

if __name__=='__main__':
    main()
