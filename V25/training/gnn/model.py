"""Region network and loss from graph25.py."""
import torch
from torch import nn
from torch.nn import functional as F

class Policy(nn.Module):
    def __init__(self,edges=True):
        super().__init__(); self.edges=edges
        self.start=nn.Sequential(nn.Linear(14,32),nn.SiLU())
        self.layers=nn.ModuleList(nn.Sequential(nn.Linear(64,32),nn.SiLU(),nn.Linear(32,32)) for _ in range(2))
        self.local=nn.Linear(32,2)
        self.globalhead=nn.Sequential(nn.Linear(66,32),nn.SiLU(),nn.Linear(32,2))
    def forward(self,x,m,v):
        h=self.start(x)*v
        for layer in self.layers:
            agg=(m@h if self.edges else h)
            h=(h+layer(torch.cat((h,agg),-1)))*v
        net=self.local(h)*v
        joint=torch.cat((h.sum(-2)/v.sum(-2),h.masked_fill(v==0,-1e6).amax(-2),net.sum(-2)/v.sum(-2)),-1)
        return self.globalhead(joint),net
def loss(net,batch):
    x,m,v,y,z=batch
    p,q=net(x,m,v)
    # Within-board ranking. Tied neighborhoods supply regression targets only.
    b=y.amax(-1);a=p.amax(-1)
    targets=b[:,:,None]-b[:,None,:];diff=a[:,:,None]-a[:,None,:]
    mask=(targets.abs()>.001).float()
    rank=(F.softplus(-diff*targets.sign())*mask).sum((1,2))/mask.sum((1,2)).clamp_min(1)
    err=F.smooth_l1_loss(p,y,reduction='none').mean((1,2))
    wire=(F.smooth_l1_loss(q,z,reduction='none')*(1+3*(z.abs()>.001))*v).sum((1,2,3))/(2*v.sum((1,2,3)))
    return err+.45*rank+.65*wire
