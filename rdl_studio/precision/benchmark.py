"""Offline replication from raw inputs only. Scoring runs separately."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path

from .audit_cli import BOARDS, instance
from .gateway import solve


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inputs',type=Path,required=True,help='ASK_competition or raw-only samples')
    ap.add_argument('--jobs',type=Path,required=True,help='new directory, must not exist')
    ap.add_argument('--workers',type=int,choices=(1,2,3,4),default=3)
    args=ap.parse_args()
    out=args.jobs.resolve()
    out.mkdir(parents=True,exist_ok=False)
    def task(b):
        p=instance(args.inputs,b)/'problem'
        if not p.is_dir():
            p=args.inputs/b
        def send(stage):
            print(b,stage,flush=True)
        result=solve(p,send,jobdir=out/b,board=b,strict=True)
        if not result.get('proof') or result['proof']['board']!=b or result['details']['failures']:
            raise RuntimeError(f'Unproved or incomplete board: {b}')
        send(f"OK {result['objective']:.6f} {result['calls']} calls")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(task, ['medium_1','large_3','large_1','medium_2','large_2','medium_3',
                                 'small_1','small_2','small_3']))
if __name__=='__main__':
    main()

