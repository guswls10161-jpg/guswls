"""Independent, endpoint-only channel capacity cuts, all coordinates in µm.

Consider any axial displacement D > 176. If the next C4 at pitch 152
and micro at pitch 48 are present, a monotone axial route is on M2/M3
everywhere on the open interval (124,D-28) along that axis: the adjacent
vias must clear the next bumps by 28 and 20, respectively. Thus at most
two straight routes may occupy a common internal cross-section.

A route with even one bend costs >=D+25. With no bend, backward motion
costs at least 24 extra. Transverse axial motion costs >=12 and must be
cancelled by another transverse component, adding >=12*(sqrt(2)-1).
Otherwise only forward axial and diagonal motions occur. Opposite diagonal
components use equal numbers of grid ticks. To beat 32*(sqrt(2)-1) excess,
there can only be 3 ticks each way (M1 minimum 5, M4 minimum 4, M2/M3
minimum 3). This would require both middle layers diagonal and hence
D <=124+28+24=176. Thus all non-straight alternatives cost at least
D+32*(sqrt(2)-1). No completeness assumption on a route pool is needed.
"""
import csv
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np

@lru_cache(maxsize=9)
def _micros(b):
    f=Path.cwd().resolve()/'data/ASK_competition'/b.split('_')[0]/('instance_'+b)/'problem/micro_bump.csv'
    with f.open(encoding='utf-8-sig') as fp:
        return {(int(a['micro_x']),int(a['micro_y'])) for a in csv.DictReader(fp)}

def cliques(b,d,i,j):
    """Return (fixed axis 0=x or 1=y, fixed coordinate, section coordinate,
    tuple of column indices) for every nondominated common section.
    d.micro holds active net coordinates, d.site contains all candidate C4s.
    Only columns taken as straight are subject to this capacity <=2.
    """
    micro=np.asarray(d.micro)
    site=np.asarray(d.site)
    micros=_micros(b)
    sites=set(map(tuple,site.tolist()))
    i=np.asarray(i)
    j=np.asarray(j)
    result=[]
    for a in (0,1):
        intervals=defaultdict(list)
        z=1-a
        same=np.flatnonzero((micro[i,a]==site[j,a])&(np.abs(micro[i,z]-site[j,z])>176))
        for k in same:
            m,c=micro[i[k]].tolist(),site[j[k]].tolist()
            fixed=int(m[a])
            direction=1 if m[z]>c[z] else -1
            start=int(c[z])+128*direction
            end=int(m[z])-32*direction
            c[z]+=152*direction
            m[z]-=48*direction
            if tuple(m) in micros and tuple(c) in sites:
                intervals[fixed].append((min(start,end),max(start,end),int(k)))
        for fixed,ev in sorted(intervals.items()):
            starts=sorted({l for l,h,k in ev})
            for idx,t in enumerate(starts):
                live=[(h,k) for l,h,k in ev if l<=t<=h]
                if len(live)<3:continue
                if idx+1<len(starts) and min(live)[0]>=starts[idx+1]:continue
                idxs=tuple(sorted(k for h,k in live))
                if len(set(i[list(idxs)]))<3 or len(set(j[list(idxs)]))<3:continue
                result.append((a,fixed,t,idxs))
    return result
