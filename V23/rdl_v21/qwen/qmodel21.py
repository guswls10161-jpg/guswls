"""True Qwen3-8B BF16 with FP32 LoRA, trained on an autoregressive constrained categorical policy."""
import os,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from grammar21 import *
import random,math
sys.path.insert(0,str(LAB/'rdl_v18'))
from engine import Q18,torch
from torch.nn import functional as F
from contextlib import nullcontext

OUT=HOME/'results'
TEMP=1.50
BETA=.2
LR=5e-5
EPOCHS=5
CLOCK=time.perf_counter

class Author:
    def __init__(self):
        p=self.p=Q18()
        p.init_adapter(8,4)
        self.ids=[]
        for c in SYMBOLS:
            z=p.tok.encode(c,add_special_tokens=False)
            assert len(z)==1
            self.ids.append(z[0])
        assert len(set(self.ids))==len(SYMBOLS)
        assert p.cur==(8,4) and len(p.trainable)==32 and sum(x.numel() for x in p.trainable)==1212416
        self.head=p.base.lm_head.weight.detach().index_select(0,torch.tensor(self.ids)).float().cuda()
        assert torch.equal(self.head.cpu(),p.base.lm_head.weight.index_select(0,torch.tensor(self.ids)).float())
        req=p.tok.apply_chat_template([dict(role='user',content=prompt())],add_generation_prompt=True,
            enable_thinking=False,tokenize=False)
        self.question_ids=p.tok.encode(req,add_special_tokens=False)
        assert len(self.question_ids)<225
        self.width=((len(self.question_ids)+11+15)//16)*16
        self.fold=None
        self.tokens={c:i for c,i in zip(SYMBOLS,self.ids)}
    def restore(self,f):
        lock=load(LAB/'rdl_v18/locked.json')
        assert lock['protocol']==sha(LAB/'rdl_v18/protocol.json')
        meta=lock['selected'][str(f)]
        assert meta['fold']==f and meta['params']==1212416
        folder=LAB/'rdl_v18/adapters'/meta['candidate']/f'fold{f}'/f"r{meta['qcycle']:03d}"
        self.digest,secs=self.p.deploy(folder)
        assert self.digest==meta['qhash']
        self.fold=f
        self.opt=torch.optim.AdamW(self.p.trainable,lr=LR,weight_decay=0.,betas=(.9,.95),foreach=False)
        return dict(fold=f,checkpoint=folder.relative_to(LAB).as_posix(),adapter_sha=self.digest,restore_s=secs)
    def forward(self,code):
        ids=self.question_ids+[self.tokens[c] for c in code[:11]]
        # Fixed shape for identical softmax computation under generation and teacher forcing.
        ids.extend([0]*(self.width-len(ids)))
        z=self.p.base.model(inputs_embeds=self.p.embed(torch.tensor([ids])),use_cache=False).last_hidden_state
        start=len(self.question_ids)-1
        return F.linear(z[0,start:start+12].float(),self.head)
    @staticmethod
    def dist(y,pre):
        choices=allowed(pre)
        scores=y[[SYMBOLS.index(c) for c in choices]]
        return F.log_softmax(scores/TEMP,dim=-1)
    def token_lp(self,code):
        y=self.forward(code)
        return torch.stack([self.dist(y[j],code[:j])[allowed(code[:j]).index(c)] for j,c in enumerate(code)])
    def lp(self,code):
        return self.token_lp(code).sum()
    @torch.no_grad()
    def sample(self,seed):
        tic=CLOCK();code='';trace=[];rng=random.Random(seed)
        while menu:=allowed(code):
            j=len(code)
            scores=self.forward(code)[j]
            lp=self.dist(scores,code).cpu()
            if not torch.isfinite(lp).all():raise ArithmeticError('nonfinite logits')
            probs=lp.exp().tolist()
            k=rng.choices(range(len(menu)),weights=probs)[0]
            c=menu[k]
            trace.append(dict(menu=menu,chosen=c,id=self.tokens[c],prob=probs,logp=lp[k].item()))
            code+=c
        assert compile_policy(code)['legacy_branch'] and len(code)==12
        chk=self.token_lp(code).cpu()
        drift=(chk-torch.tensor([t['logp'] for t in trace])).abs().max().item()
        if drift>1e-5:raise ArithmeticError(('causal replay mismatch',drift,code))
        return dict(seed=seed,code=code,policy=compile_policy(code),steps=trace,
            logp=chk.sum().item(),replay_delta=drift,seconds=CLOCK()-tic)
    def draw(self,model,f,folder):
        assert self.fold==f
        seen=set();draws=[]
        with self.p.m.disable_adapter() if model=='base' else nullcontext():
            trainable=[n for n,p in self.p.m.named_parameters() if p.requires_grad]
            if model!='base':assert len(trainable)==32
            else:
                assert all(m.disable_adapters for m in self.p.m.modules() if hasattr(m,'lora_A'))
                assert not trainable
            for i in range(6):
                duplicates=[]
                for j in range(17):
                    row=self.sample(seed_for(f,i)+j)
                    if row['code'] not in seen:break
                    duplicates.append(row)
                else:raise RuntimeError('No unique program')
                seen.add(row['code'])
                row.update(id=f'f{f}{model}{i}',fold=f,model=model,index=i,duplicates=duplicates,
                   prompt=prompt(),prompt_ids=self.question_ids,temperature=TEMP,
                   qwen_sha=None if model=='base' else self.digest)
                print('sample',row['id'],row['code'],row['seed'],round(row['logp'],4),round(row['seconds'],3),flush=True)
                write(folder/'draws'/(row['id']+'.json'),row)
                draws.append(row)
        assert len({r['code'] for r in draws})==6
        return draws
    def update(self,pairs,reference):
        assert pairs
        p=self.p
        self.opt.zero_grad(set_to_none=True)
        scores={};weights={};n=sum(t['weight'] for t in pairs)
        for k in sorted({t[field] for t in pairs for field in ('chosen','rejected')}):
            scores[k]=self.lp(k)
        losses=[];margins=[]
        for t in pairs:
            a,b=t['chosen'],t['rejected']
            diff=(scores[a]-scores[b])-(reference[a]-reference[b])
            losses.append(-F.logsigmoid(BETA*diff)*t['weight']/n)
            margins.append(float(diff.detach()))
        value=torch.stack(losses).sum()
        value.backward()
        grad=torch.nn.utils.clip_grad_norm_(p.trainable,1.,error_if_nonfinite=True)
        assert grad>0
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        return dict(loss_pre=float(value.detach()),grad=float(grad),margins_pre=margins)
    @torch.no_grad()
    def logps(self,codes):
        return {k:float(self.lp(k)) for k in sorted(set(codes))}
    def smoke(self):
        # A single artificial preference is discarded. It never contributes to a saved adapter.
        self.restore(1)
        c1,c2=[encode_original(r) for r in load(V20/'evolution/validation/ranking.json')['1'][:2]]
        ref=self.logps([c1,c2])
        start=[x.detach().clone() for x in self.p.trainable]
        tmp=self.update([dict(chosen=c1,rejected=c2,weight=1.)],ref)
        delta=math.sqrt(sum(float((x.detach()-z).square().sum()) for x,z in zip(self.p.trainable,start)))
        assert abs(tmp['loss_pre']-math.log(2))<1e-5 and delta>0
        after=self.logps([c1,c2])
        assert after[c1]-after[c2]>ref[c1]-ref[c2],(after,ref)
        self.restore(1)
        assert self.logps([c1,c2])==ref
        with self.p.m.disable_adapter():
            zero=self.logps([c1,c2])
        assert zero!=ref
        assert self.logps([c1,c2])==ref
        print('smoke: synthetic preference discarded',tmp,delta,'verified V18 reload and disabled adapter',zero,flush=True)
        return dict(smoke=True,used_for_training=False,delta_l2=delta,update=tmp,pre=ref,post=after,base=zero,
              memory_gib=torch.cuda.max_memory_reserved()/2**30)

def baseline(out):
    tic=CLOCK()
    if (out/'baseline.json').exists():raise FileExistsError(out)
    a=Author()
    smoke=a.smoke()
    base=[];meta=[]
    for f in (1,2,3):
        meta.append(a.restore(f))
        for model in ('base','v18'):
            base.extend(a.draw(model,f,out))
    assert len(base)==36
    write(out/'baseline_info.json',dict(model=a.p.info,folds=meta,smoke=smoke,
        temperature=TEMP,question=prompt(),vocab=a.tokens,width=a.width,grammar=sha(HOME/'grammar21.py'),
        inference=sha(HOME/'qmodel21.py'),seconds=CLOCK()-tic,peak_gib=torch.cuda.max_memory_reserved()/2**30))
    write(out/'baseline.json',base)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable asserts')
    baseline(OUT)
