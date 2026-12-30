"""Restartable orchestration. One GPU job at a time, with CPU proofs in separate processes."""
from pathlib import Path
import sys,os,subprocess,time,json
from concurrent.futures import ThreadPoolExecutor
H=Path(__file__).resolve().parent
RT=Path(sys.executable)
GPU=Path(os.environ.get('RDL_GPU_PYTHON') or Path.home()/'anaconda3/envs/carracing/python.exe')
def task(tag,argv,gpu=False):
    t0=time.time()
    path=H/'logs'/f'{tag}.txt'
    cmd=[str(GPU if gpu else RT),'-B','-X','utf8','-u',str(H/argv[0]),*map(str,argv[1:])]
    print('START',tag,time.ctime(),flush=True)
    env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'}
    with path.open('a',encoding='utf8') as stream:
        ret=subprocess.call(cmd,cwd=H.parent,stdout=stream,stderr=subprocess.STDOUT,env=env)
    record=dict(tag=tag,script=argv,gpu=gpu,start=t0,seconds=time.time()-t0,ret=ret)
    with (H/'logs/steps.jsonl').open('a',encoding='utf8') as f:print(json.dumps(record),file=f)
    print('DONE',record,flush=True)
    if ret:raise RuntimeError(f"failed {tag}: {path}")
def qstage(n,c):
    root=H/'qwen'/('nogemma' if c else '')
    if (root/f'audit{n}.json').exists():return
    opts=['--nogemma'] if c else []
    name=('blind' if c else 'main')+str(n)
    runner='qwen/run23.py' if n==0 else 'qwen/extend23.py'
    task(name+'check',[runner,n,*opts,'--check'])
    task(name,[runner,n,*opts],True)
def cpu(n,c):
    if not (H/'qwen'/('nogemma' if c else '')/f'feedback{n}.json').is_file():
        task(('ctrl' if c else 'train')+str(n),['enrich23.py',n,c,4])
def fitting():
    assert (H/'external/decision.json').exists()
    with ThreadPoolExecutor(2) as pool:
        qstage(0,1)
        cpu(1,1)
        qstage(0,0)
        t=pool.submit(cpu,1,0)
        qstage(1,1)
        c=pool.submit(cpu,2,1)
        t.result()
        qstage(1,0)
        t=pool.submit(cpu,2,0)
        c.result()
        qstage(2,1)
        t.result()
        qstage(2,0)
    task('options',['evaluate23.py','options'])
    for suffix,opts in [('main',[]),('blind',['--nogemma'])]:
        task(suffix+'check2',['qwen/extend23.py','2','--audit',*opts])
        task(suffix+'rank',['qwen/extend23.py','rank',*opts],True)
    task('freeze',['evaluate23.py','freeze'])
def run():
    if sys.argv[1]=='fit':fitting()
    elif sys.argv[1]=='panel':
        task('official',['evaluate23.py','official'])
        task('fresh',['evaluate23.py','test'])
    else:raise ValueError(sys.argv)
if __name__=='__main__':run()
