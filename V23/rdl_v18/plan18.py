from shared import *

# Four projections and alpha / rank = 2 kept fixed as in V17.
ARM={'base':(2.5e-5,8,4),'lr1':(1e-5,8,4),'lr5':(5e-5,8,4),'lr10':(1e-4,8,4),
     'r16':(2.5e-5,16,4),'r32':(2.5e-5,32,4),'r64':(2.5e-5,64,4),
     'l12':(2.5e-5,8,12),'l24':(2.5e-5,8,24),'l36':(2.5e-5,8,36),
     'lr5r16':(5e-5,16,4),'lr5l12':(5e-5,8,12),'r16l12':(2.5e-5,16,12),
     'lr5r16l12':(5e-5,16,12)}
STEPS=(8,24,48)
PANEL=[180101,180127,180173,180233,180289]
JOINT=[180313,180367,180397,180419,180463,180503,180541,180607]
TEST=[151,251,351,451,551,180707,180773,180817,180863,180917,180983,181033,181081,181123,181163,181211,181261,181301,181397,181451]
def spec(name):
    lr,r,top=ARM[name]
    return dict(name=name,lr=lr,rank=r,alpha=2*r,top=top,params=37888*r*top,init_seed=17037)
def qpath(name,f,n):return V/'adapters'/name/f'fold{f}'/f'r{n:03d}'
def scores(rows):
    x=[r['calls'] for r in rows]
    return dict(runs=len(x),invalid=sum(not r['valid'] for r in rows),fallback=sum(r['fallback'] for r in rows),
        calls=sum(x),worst=max(x),penalty=sum(x)+.25*max(x),passes=sum(r['passes'] for r in rows),
        median=statistics.median(x),p95=sorted(x)[math.ceil(len(x)*.95)-1])
def objective(r):return (r['invalid'],r['fallback'],r['penalty'],r['passes'])
if __name__=='__main__':
    assert not (V/'protocol.json').exists()
    write(V/'protocol.json',dict(settings=[spec(n) for n in ARM],cycles=STEPS,screen=PANEL,joint=JOINT,test=TEST,
        label_source='fixed 48 V17 preference batches per training fold, including replay, parent odds re-evaluated after every cycle',
        split='Leave out matching board suffix. Use only the remaining six boards for tuning and fresh seeds at each level.',
        order='invalid, fallback, calls + .25 worst, passes. Ties prefer fewer parameters, earlier cycle, stable name.',
        qscreen='evaluate each qwen alternative on identical V17 r8 and r48 GNN/PPO/memory panels. Shortlist best cycle per arm per fold.',
        joint_rule='Cross all Q shortlists plus frozen 8B and prior Q with top two and baseline networks, evaluate on distinct seeds. Prefer trained Q on ties, then fewer parameters, earlier cycle, stable name. Also record frozen alternative.',
        stage_primary='Physical routing work, not proof time. Compare full proof and first hit after selection, no reselection.',
        primary_seed=151,creation=time.time()))
