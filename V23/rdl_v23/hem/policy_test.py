"""Exercise the hierarchical action support and the likelihood gradients.
No published layout or test instance is needed. Run after model publication.
"""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from hem23 import HIGH,LOW,N,decide,read_weights,digest,MODES
import hem23

def test():
    seed=233497
    rng=np.random.default_rng(seed)
    theta=read_weights()
    picked=set()
    diffs=[]
    # Capture the logits and choices from a rollout. Central differences probe
    # weights on the same trajectory with common random numbers.
    pick=hem23._pick
    def rollout(f,raw,w,local_seed):
        logprob=[]
        def track(z,X,rng):
            i,d=pick(z,X,rng)
            logprob.append(z[i]-np.logaddexp.reduce(z))
            return i,d
        hem23._pick=track
        try:
            actions,old,grad=decide(f,raw,4,2,False,w,'full',np.random.default_rng(local_seed))
        finally:
            hem23._pick=pick
        return sum(logprob),actions.tolist(),grad

    for n in (1,2,3,4,5,6,7,8,9,10,11,12,19,24):
        f={k:rng.random(n) for k in 'evsdtrgf'}
        for k in 'rgf':f[k][:]=rng.random()
        raw=f['s']+f['v']-f['e']
        for md in MODES[1:]:
            for parity in (True,False):
                sel,old,g=decide(f,raw,3 if parity else 4,2,parity,theta,md)
                assert 0<len(sel)<=min(3 if parity else 10,n)
                assert len(sel)==len(set(sel)) and max(sel)<n and min(sel)>=0
                if md=='low':assert len(sel)==len(old)
                if md=='pool':assert set(sel)==set(old)
                if md=='full' and not parity:picked.add(len(sel))
        # Zero weights on a pool of >=8: high prior must support exactly 8.
        neutral,_,_=decide(f,raw,4,2,False,np.zeros(N))
        assert len(neutral)==min(n,8)
        if n not in (4,8,12,19):continue
        seed+=1
        _,orders,grad=rollout(f,raw,theta,seed)
        for j in range(N):
            d=np.zeros(N);d[j]=1e-6
            u,a,_=rollout(f,raw,theta+d,seed)
            v,b,_=rollout(f,raw,theta-d,seed)
            assert a==b==orders
            diffs.append(abs((u-v)/(2*d[j])-grad[j]))
    assert max(diffs)<1e-6
    return dict(status='PASS',weights=digest(theta),count_support_on_synthetic_inputs=sorted(picked),
                dimensions=N,gradient_checks=len(diffs),max_error=max(diffs))

if __name__=='__main__':print(test())
