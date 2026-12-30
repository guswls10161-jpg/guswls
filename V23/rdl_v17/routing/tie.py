"""Uncross nested equal-cost endpoint assignments, using only raw plans."""
import numpy as np
def uncross(jobs,group,names_with_skew):
    """Prefer lower squared displacement on octile ties in unconstrained groups."""
    n=len(jobs)
    valid=(jobs[:,6]==0)&(~np.isin(group,list(names_with_skew)))
    ad=np.abs(jobs[:,2:4]-jobs[:,:2]);mx=ad.max(1);mn=ad.min(1)
    valid&=(mx-mn==jobs[:,4])&(mn==jobs[:,5])
    count=0;pairs=[]
    while True:
        active=np.where(valid)[0]
        x=jobs[active]
        dx=np.abs(x[:,0,None]-x[None,:,2]);dy=np.abs(x[:,1,None]-x[None,:,3])
        d=np.minimum(dx,dy);a=np.maximum(dx,dy)-d
        sq=dx*dx+dy*dy
        gain=sq.diagonal()[:,None]+sq.diagonal()[None,:]-sq-sq.T
        ok=(gain>0)&(d+d.T==x[:,5,None]+x[None,:,5])&(a+a.T==x[:,4,None]+x[None,:,4])
        ok&=(a+d>=15)&((a>=3)|(a==0))&((d>=3)|(d==0))
        ok&=ok.T
        if not ok.any():break
        i0,j0=np.where(np.triu(ok,1))
        taken=set()
        for k in np.argsort(-gain[i0,j0],kind='stable'):
            i,j=i0[k],j0[k]
            if i in taken or j in taken:continue
            l,r=active[i],active[j]
            jobs[l,:2],jobs[r,:2]=x[j,:2],x[i,:2]
            jobs[l,4:6]=a[j,i],d[j,i];jobs[r,4:6]=a[i,j],d[i,j]
            pairs.append([int(l),int(r)]);count+=1;taken.update([i,j])
    return pairs

def divert(jobs,group,names_with_skew):
    """Move an existing diagonal detour into a congested collinear channel.

    Three overlapping straight lines may compete for the same two internal
    layers. Preserve aggregate axial and diagonal steps exactly, and keep
    the C4 set and every skew-constrained length unchanged.
    """
    eligible=(jobs[:,6]==0)&(~np.isin(group,list(names_with_skew)))
    shifts=[]
    for axis in (0,1):
        v=1-axis
        start=jobs[:,axis];end=jobs[:,axis+2]
        same=(jobs[:,v]==jobs[:,v+2])
        reach=np.abs(start-end)
        candidates=eligible&same&(jobs[:,4]+jobs[:,5]==reach)
        for i in np.flatnonzero(candidates&(jobs[:,5]>=6)&(jobs[:,5]%2==0)):
            active=candidates&(jobs[:,v]==jobs[i,v])&(jobs[:,5]==0)
            active&=(np.sign(end-start)==np.sign(end[i]-start[i]))
            active&=(np.abs(end-end[i])<=reach[i])
            rows=np.flatnonzero(active&(reach>=jobs[i,5]+18))
            if len(rows)<3:continue
            lo=np.minimum(start[rows],end[rows]);hi=np.maximum(start[rows],end[rows])
            levels=((lo[:,None]<=lo[None,:])&(hi[:,None]>lo[None,:])).sum(0)
            if levels.max()<3:continue
            pt=lo[np.argmax(levels)]
            overlap=rows[(lo<=pt)&(hi>pt)]
            j=overlap[np.argmin(np.abs(end[overlap]-end[i]))]
            d=jobs[i,5].item()
            jobs[i,4:6]+=[d,-d];jobs[j,4:6]+=[-d,d]
            shifts.append([int(i),int(j),d])
    return shifts
