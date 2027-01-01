"""Enumerate attainable four-ray lengths in a homogeneous relaxation.

Coordinates use the 4 um grid, lengths use downward-rounded 1e-8 um ticks.
No route pool or solver is used. Direction ordering can be permuted because
only the sum of the four displacements matters in this relaxation.
"""
from functools import lru_cache
from math import isqrt
import numpy as np

T=10**8
AX=4*T
DG=isqrt(32*T*T)
R=130


def _limits(full,r,interior=False):
    return [
        ((7,31),(5,33)) if interior else ((7,37),(5,37)),  # M1
        ((5,7),(4,8)) if full else ((5,r),(4,r)),          # M4
        ((3,r),(3,r)),                                    # M2
        ((3,r),(3,r)),                                    # M3
    ]


def _bitsets(full,r,interior=False):
    # Bit (x+r)+(y+r)*side marks displacement (x,y). A+B <= r at any
    # retained intermediate state, hence neither coordinate can wrap.
    side=2*r+1
    states={(0,0):1 << (r+side*r)}
    dirs=((1,side),(side-1,side+1))
    for limits in _limits(full,r,interior):
        prev=states
        states={}
        for diag,((minimum,maximum),(u,v)) in enumerate(zip(limits,dirs)):
            weight=DG if diag else AX
            if maximum<r:
                # Only the first two layers have caps; here there are few
                # distinct starting lengths so direct enumeration is cheap.
                for (a,b),bits in prev.items():
                    hi=min(maximum,(AX*r-AX*a-DG*b)//weight)
                    for z in range(minimum,hi+1):
                        key=(a,b+z) if diag else (a+z,b)
                        shifted=(bits<<(u*z))|(bits>>(u*z))|(bits<<(v*z))|(bits>>(v*z))
                        states[key]=states.get(key,0)|shifted
            else:
                # For each fixed other length and direction, F(n) is the OR
                # of shifting F(n-1) one step and the previous layer's
                # S(n-minimum) by minimum steps. This is exactly the union
                # over all legal ray lengths, preserving the direction.
                other=AX if diag else DG
                du,dv=minimum*u,minimum*v
                for t in range((AX*r-weight*minimum)//other+1):
                    east=west=north=south=0
                    for n in range(minimum,(AX*r-other*t)//weight+1):
                        bits=prev.get((t,n-minimum) if diag else (n-minimum,t),0)
                        east=(east<<u)|(bits<<du)
                        west=(west>>u)|(bits>>du)
                        north=(north<<v)|(bits<<dv)
                        south=(south>>v)|(bits>>dv)
                        shifted=east|west|north|south
                        if shifted:
                            key=(t,n) if diag else (n,t)
                            states[key]=states.get(key,0)|shifted
    return states


@lru_cache(maxsize=4)
def table(full=False,interior=False):
    """table(full,interior)[x][y] for 0 <= y <= x <= 130.

    interior means that all eight adjacent C4 sites exist or that the
    boundary precludes a longer ray. The next site is 38 grid ticks
    away and a via must remain at least 7 ticks away. A diagonal ray may
    advance at most 33 ticks, since 4*sqrt(2)<7 while 5*sqrt(2)>=7.
    Empty arrays are legal.

    For paths beyond this table retain at least min(520 um, any other
    applicable lower bound) as fallback, never infer impossibility. A length
    A*AX+B*DG is rounded down by < B ticks, so when comparing to an exact
    lower threshold the lookup must allow a conservative rounding margin.
    """
    r=R
    side=2*r+1
    x,y=np.tril_indices(r+1)
    indices=(x+r)+(y+r)*side
    states=_bitsets(bool(full),r,bool(interior))
    entries=sorted((a*AX+b*DG,bits) for (a,b),bits in states.items())
    costs=np.array([q for q,_ in entries],np.int64)
    # Only store one octant, using reflection/rotation invariance.
    hits=np.empty((len(entries),len(indices)),np.uint8)
    for k,(_,bits) in enumerate(entries):
        raw=bits.to_bytes((side*side+7)//8,'little')
        hits[k]=np.unpackbits(np.frombuffer(raw,np.uint8),bitorder='little')[indices]
    hits=hits.T.copy()
    result=[[] for _ in range(r+1)]
    for i,row in zip(x,hits):
        values=costs[np.flatnonzero(row)]
        values.setflags(write=False)
        result[int(i)].append(values)
    return result
