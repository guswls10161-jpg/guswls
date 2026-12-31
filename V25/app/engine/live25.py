"""Portable V25. Single-board input validation and routing."""
import sys, time, json, hashlib, argparse
from pathlib import Path
H=Path(__file__).resolve().parent
sys.path[:0]=[str(H),str(H/'qwen25')]
def read(p):return json.loads(p.read_bytes())
def write(p,data):
    with p.open('x',encoding='utf8') as fp:json.dump(data,fp,ensure_ascii=False,indent=1,allow_nan=False)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def init(k,folder):
    import engine25 as e
    t=time.perf_counter()
    b=e.Board(k);b.out=folder
    b.setup()
    print(k,'verified',b.obj,'seconds',time.perf_counter()-t)
def execute(k,folder):
    import engine25 as e, evaluate25 as ev
    t=time.perf_counter()
    ctl=read(folder/'choices.json')
    assert ctl['observation']==digest(folder/'regions.json') and ctl['board']==k
    regs=read(folder/'regions.json')
    b=e.Board(k);b.out=folder
    assert b.rows==read(folder/'anchor.json')
    assert len(ctl['plan'])==2 and len(set(i for i,a in ctl['plan']))==2
    summary=ev.run_only(k,ctl['plan'],regs,b,folder/'steps')
    inc,s24=ev.original(k)
    files=[inc,folder/'anchor.json']
    for item in summary['rows']:
        path=folder/'steps'/(str(item['i'])+'_'+item['arm'])/'route.json'
        if path.exists():files.append(path)
    ev.work=lambda key:folder
    combo=ev.combine(k,files,'final')
    summary.update(v24=s24,combined=combo['objective'],actions_and_blend_s=time.perf_counter()-t,
                   final='picks/final/route.json',sha=combo['route_sha'])
    write(folder/'summary.json',summary)
    return summary
