"""Common, read-only V17 imports. V18 owns all output paths."""
from pathlib import Path
import json,sys,hashlib,time,csv,os,math,statistics,collections
V=Path(__file__).resolve().parent
OLD=V.parent/'rdl_v17'
sys.path.insert(0,str(OLD))
sys.path.insert(0,str(V))
def read(p):return json.loads(p.read_bytes())
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(x,allow_nan=False,ensure_ascii=False,default=lambda t:t.tolist(),separators=(',',':')),encoding='utf8')
    tmp.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def key(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def savecsv(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def loadcsv(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def old(f,c):return OLD/'train'/f'fold{f}'/f'r{c:03d}'
def getq(b):
    from learn17 import read_plan
    return read_plan(OLD/'training'/b/'plan_0.json')
def inputs(f,c,br):
    from learn17 import prompt,train_boards
    assert set(train_boards(f))==br.boards
    mem=read(old(f,c)/'memory.json')
    assert all(x['b'] in br.boards for x in mem)
    for b in train_boards(f):
        q=getq(b);risk=br.rank(q)
        yield b,q,risk,prompt(q,risk,mem,f)
clock=time.perf_counter
