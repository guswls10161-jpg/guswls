"""CPU relational wire classifier and on-policy PPO relay for a two-step RDL decision."""
from collections import OrderedDict
import hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .graph import arrays,graph,WireGraph,FEATURES

CONFIG=dict(version=1,gamma=.96,lam=.95,clip=.2,entropy=.02,epochs=6,kl_limit=.035,
            graph_epochs=6,graph_lr=.006,actor_lr=.002,critic_lr=.003,max_norm=1.,state_dim=26)
ACTIONS=('constrained','shuffle','longest','failed_neighbourhood')
ROOT=Path(__file__).resolve().parents[1]

def net(out):
    return nn.Sequential(nn.Linear(CONFIG['state_dim'],48),nn.Tanh(),nn.Linear(48,32),nn.Tanh(),nn.Linear(32,out))
def state_tensor(x):
    return torch.as_tensor(np.asarray(x,dtype='f4'))
def failed_ids(x,n):
    ids=np.asarray(x).reshape(-1)
    if len(ids) and (ids.dtype.kind not in 'iu' or len(ids)!=len(set(ids.tolist())) or ids.min()<0 or ids.max()>=n):
        raise ValueError('Invalid failure IDs')
    return ids.astype('i8')
def observation(g,risk,failed,qwen,step):
    x=g[0].numpy()
    n=len(x)
    risk=np.asarray(risk,float)
    if risk.shape!=(n,) or not np.all(np.isfinite(risk)&(risk>=0.)&(risk<=1.)):
        raise ValueError('GNN risk shape/range mismatch')
    ids=failed_ids(failed,n)
    if step not in (0,1) or qwen not in range(4):raise ValueError('Invalid step/strategy')
    f=x[ids] if len(ids) else np.zeros((1,x.shape[1]))
    z=risk[ids] if len(ids) else np.zeros(1)
    # Board-level, failed-neighbourhood geometry, GNN scores and Qwen context.
    features=[n/1000,x[:,3].mean(),x[:,3].std(),x[:,7].mean(),x[:,8].mean(),
              x[:,11].mean(),x[:,18].mean(),x[:,19].mean(),x[:,15].mean(),
              risk.mean(),risk.std(),risk.max(),
              len(ids)*12/n,np.log1p(len(ids))/4,f[:,3].mean(),f[:,7].mean(),
              f[:,18].mean(),f[:,19].mean(),z.mean(),z.max(),z.std(),float(step),
              *[float(qwen==a) for a in range(4)]]
    assert len(features)==CONFIG['state_dim']
    return np.asarray(features,'f4').tolist()

def gae(rewards,values):
    """A whole episode is terminal, never bootstrap into the next board."""
    if len(rewards)!=len(values) or not rewards:raise ValueError('Invalid trajectory')
    result=[0.]*len(rewards)
    prev=0.;vnext=0.
    for i in reversed(range(len(rewards))):
        delta=float(rewards[i])+CONFIG['gamma']*vnext-values[i]
        prev=delta+CONFIG['gamma']*CONFIG['lam']*prev
        result[i]=prev;vnext=values[i]
    return result,[a+v for a,v in zip(result,values)]

def optimize(model,opt,loss):
    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
    opt.zero_grad(set_to_none=True)
    loss.backward()
    grad=nn.utils.clip_grad_norm_(model.parameters(),CONFIG['max_norm'],error_if_nonfinite=True)
    opt.step()
    return float(grad)
def flat(model):
    return nn.utils.parameters_to_vector(model.parameters()).detach().clone()

class Brain:
    def __init__(self,seed:int):
        self.seed=int(seed)
        self.seed_actions(self.seed)
        # This module never changes Qwen's global CPU/GPU random stream.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            self.gnn=WireGraph()
            self.actor=net(4)
            self.critic=net(1)
            with torch.no_grad():
                self.actor[-1].weight.mul_(.3);self.actor[-1].bias.zero_()
        self.modules={'gnn':self.gnn,'actor':self.actor,'critic':self.critic}
        self.optim={k:torch.optim.Adam(m.parameters(),lr=CONFIG['graph_lr' if k=='gnn' else k+'_lr'],foreach=False)
                     for k,m in self.modules.items()}
        self.version=0
        self.boards=set()
        self._graphs=OrderedDict()
    def seed_actions(self,seed:int):
        self.rng=np.random.default_rng(int(seed))
    def _graph(self,q):
        key,m,s,t=arrays(q)
        if key not in self._graphs:
            if len(self._graphs)>=14:self._graphs.popitem(last=False)
            self._graphs[key]=graph(m,s,t)
        self._graphs.move_to_end(key)
        return key,self._graphs[key]

    @torch.no_grad()
    def rank(self,q:dict):
        z=self.gnn(self._graph(q)[1]).sigmoid().numpy().copy()
        if not np.isfinite(z).all():raise FloatingPointError('Nonfinite risks')
        return z

    @torch.no_grad()
    def act(self,q,risk,failed,qwen,step,sample):
        key,g=self._graph(q)
        x=observation(g,risk,failed,qwen,step)
        v=state_tensor(x)
        logs=F.log_softmax(self.actor(v),dim=-1)
        probs=logs.exp().double().numpy()
        probs/=probs.sum()
        if not np.isfinite(probs).all():raise FloatingPointError('Nonfinite PPO scores')
        u=float(self.rng.random()) if sample else None
        a=min(3,int(np.searchsorted(probs.cumsum(),u,side='right'))) if sample else int(np.argmax(probs))
        rec=dict(action=a,logp=float(logs[a]),value=float(self.critic(v)[0]),sample=bool(sample),uniform=u,
                 probabilities=probs.tolist(),step=int(step),qwen=int(qwen),state=x,plan_hash=key,
                 version=self.version,previous_failed=[int(i) for i in failed])
        return a,rec

    def update(self,episodes:list):
        """Update using sampled trajectories only, with all action features frozen until PPO finishes."""
        if not episodes:raise ValueError('No on-policy episodes')
        records=[];advantages=[];returns=[];rewards=[];counts={};boards=set()
        for episode in episodes:
            plan=episode['plan']
            boards.add(plan['board'])
            k,g=self._graph(plan)
            n=len(g[0])
            steps=episode['steps']
            if len(steps) not in (1,2):raise ValueError('PPO expects complete one/two-step episodes')
            vals=[];rw=[];previous=[]
            if k not in counts:counts[k]=[g,np.zeros(n),np.zeros(n)]
            _,pos,total=counts[k]
            for j,t in enumerate(steps):
                r=t['record']
                if r['version']!=self.version or not r['sample'] or k!=r['plan_hash'] or r['step']!=j:
                    raise ValueError('PPO record is stale, greedy or mismatched')
                if sorted(r['previous_failed'])!=sorted(previous):
                    raise ValueError('Inconsistent previous failure labels')
                ids=failed_ids(t['failed'],n)
                previous=ids.tolist()
                pos[ids]+=1;total+=1
                vals.append(r['value']);rw.append(float(t['reward']));records.append(r)
            aa,ret=gae(rw,vals)
            advantages.extend(aa);returns.extend(ret);rewards.extend(rw)
        xs=state_tensor([r['state'] for r in records])
        ac=torch.tensor([r['action'] for r in records],dtype=torch.int64)
        old=state_tensor([r['logp'] for r in records])
        target=state_tensor(returns)
        adv=state_tensor(advantages)
        if not torch.isfinite(adv).all():raise ValueError('Nonfinite rewards')
        if len(adv)>1 and float(adv.std(unbiased=False))>1e-6:
            adv=(adv-adv.mean())/adv.std(unbiased=False)
        with torch.no_grad():
            deltas=F.log_softmax(self.actor(xs),1).gather(1,ac[:,None]).flatten()-old
            if float(deltas.abs().max())>1e-5:raise ValueError('Old log probabilities do not match this actor')
            if not torch.allclose(self.critic(xs).flatten(),state_tensor([r['value'] for r in records]),atol=1e-5):
                raise ValueError('Rollout value estimates differ from current critic')
        before={k:flat(m) for k,m in self.modules.items()}
        ppo=[]
        for _ in range(CONFIG['epochs']):
            logits=self.actor(xs)
            logps=F.log_softmax(logits,1)
            entropy=-(logps.exp()*logps).sum(1).mean()
            lr=logps.gather(1,ac[:,None]).flatten()-old
            ratio=lr.exp()
            clipped=ratio.clamp(1-CONFIG['clip'],1+CONFIG['clip'])
            kl=(ratio-1-lr).detach().mean()
            if float(kl)>CONFIG['kl_limit']:break
            actor_loss=-torch.minimum(ratio*adv,clipped*adv).mean()-CONFIG['entropy']*entropy
            value_loss=.5*F.mse_loss(self.critic(xs).flatten(),target)
            g1=optimize(self.actor,self.optim['actor'],actor_loss)
            g2=optimize(self.critic,self.optim['critic'],value_loss)
            ppo.append(dict(policy_loss=actor_loss.item(),value_loss=value_loss.item(),entropy=entropy.item(),
                       approx_kl=kl.item(),clip_fraction=(ratio!=clipped).float().mean().item(),actor_grad=g1,value_grad=g2))
        # Aggregate labels across repeated graphs. Equal total weight for both
        # classes if present, otherwise train on the observed class only.
        p=sum(pos.sum() for _,pos,total in counts.values())
        obs=sum(total.sum() for _,pos,total in counts.values())
        lp=(.5 if obs>p else 1.)/max(1.,p)
        ln=(.5 if p>0 else 1.)/max(1.,obs-p)
        parts=[(g,state_tensor(pos*lp),state_tensor((total-pos)*ln)) for g,pos,total in counts.values()]
        losses=[]
        for _ in range(CONFIG['graph_epochs']):
            loss=0.
            for g,yes,no in parts:
                z=self.gnn(g)
                loss=loss+yes@F.softplus(-z)+no@F.softplus(z)
            losses.append(loss.item())
            optimize(self.gnn,self.optim['gnn'],loss)
        change={k:float((flat(m)-before[k]).norm()) for k,m in self.modules.items()}
        if not all(math.isfinite(v) for v in change.values()):raise FloatingPointError('Nonfinite parameters')
        self.version+=1
        self.boards.update(boards)
        return dict(version=self.version,boards=sorted(boards),episodes=len(episodes),steps=len(records),
               gnn_loss=losses,wire_observations=int(obs),failures=int(p),ppo=ppo,
               l2_change=change,mean_reward=float(np.mean(rewards)),last_adv_mean=float(adv.mean()),
               action_counts=np.bincount(ac.numpy(),minlength=4).tolist())

    def save(self,folder:Path):
        folder=Path(folder).resolve()
        if not folder.is_relative_to(ROOT):raise ValueError('V17 path required')
        folder.mkdir(parents=True,exist_ok=True)
        data=dict(weights={k:m.state_dict() for k,m in self.modules.items()},
                  adam={k:o.state_dict() for k,o in self.optim.items()},
                  rng=json.dumps(self.rng.bit_generator.state),version=self.version,seed=self.seed,
                  boards=sorted(self.boards),config=CONFIG)
        tmp=folder/'brain.partial'
        file=folder/'brain.pt'
        torch.save(data,tmp)
        tmp.replace(file)
        meta=dict(version=self.version,seed=self.seed,boards=sorted(self.boards),
                  counts={k:flat(m).numel() for k,m in self.modules.items()},
                  sha256=hashlib.sha256(file.read_bytes()).hexdigest(),actions=ACTIONS,features=FEATURES,config=CONFIG)
        tmp.write_text(json.dumps(meta,allow_nan=False,indent=2),encoding='utf8')
        tmp.replace(folder/'brain.json')
        return meta

    @classmethod
    def load(cls,folder:Path):
        folder=Path(folder)
        path=folder/'brain.pt'
        meta=json.loads((folder/'brain.json').read_bytes())
        if hashlib.sha256(path.read_bytes()).hexdigest()!=meta['sha256']:raise ValueError('Bad brain checkpoint')
        data=torch.load(path,map_location='cpu',weights_only=True)
        if data['config']!=CONFIG or data['version']!=meta['version'] or data['boards']!=meta['boards']:
            raise ValueError('Checkpoint version mismatch')
        self=cls(data['seed'])
        for k,m in self.modules.items():
            m.load_state_dict(data['weights'][k],strict=True)
            self.optim[k].load_state_dict(data['adam'][k])
        self.rng.bit_generator.state=json.loads(data['rng'])
        self.boards=set(data['boards']);self.version=data['version']
        return self
