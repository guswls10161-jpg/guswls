"""Bounded auxiliary signal measured on a fold-local proof region. Never required for inference."""
from pathlib import Path
import math,statistics,hashlib,json
from functools import lru_cache
ROOT=Path(__file__).resolve().parent
@lru_cache(maxsize=3)
def calibration(f):
    path=ROOT/'calibrate'/f'fold{f}.json'
    raw=path.read_bytes();data=json.loads(raw)
    assert data['fold']==f and int(data['board'][-1])!=f and 0<int(data['cycle'])<=24
    assert {(r['qwen'],r['ppo']) for r in data['rows']}=={(i,j) for i in range(4) for j in range(4)}
    assert len(data['rows'])==16 and all(r['seconds']>=0 and r['children']>=0 for r in data['rows'])
    return data,hashlib.sha256(raw).hexdigest()
def proof_bonus(f,b,qa,pa,cycle):
    if cycle<=24:return 0.,None
    data,sha=calibration(f)
    if data['board']!=b:return 0.,None
    rows=data['rows']
    chosen=next(r for r in rows if (r['qwen'],r['ppo'])==(qa,pa))
    closed=[r for r in rows if r['closed']]
    if not closed:return 0.,sha
    if not chosen['closed']:return -.3,sha
    # Average execution time per search size, so noise alone cannot
    # separate equally large integer trees. No validation data involved.
    groups={}
    for r in closed:groups.setdefault(r['children'],[]).append(r['seconds'])
    t={k:statistics.median(v) for k,v in groups.items()}
    mid=statistics.median([r['children'] for r in closed])
    midtime=statistics.median([t[r['children']] for r in closed])
    effort=math.log((1+mid)/(1+chosen['children']))
    seconds=math.log((.05+midtime)/(.05+t[chosen['children']]))
    def clip(x):return max(-1.,min(1.,x))
    return .20*clip(effort)+.05*clip(seconds),sha
