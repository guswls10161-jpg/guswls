"""Run one verified incremental Qwen stage and export the next cut and layout proposals."""
from pathlib import Path
import sys, argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))
from propose22 import ready, propose, torch, F, TEMP, LR, BETA, EPOCHS, CLOCK
from labels22 import *

def step(a,pairs,reference,scores):
    # The DPO objective depends on 12-symbol log probabilities only. Differentiate that
    # tiny function in CUDA FP32 (V21 rounding), then propagate through Qwen one code at a time.
    values={k:torch.tensor(v,dtype=torch.float32,device='cuda',requires_grad=True) for k,v in scores.items()}
    w=sum(p['weight'] for p in pairs)
    terms=[]
    for p in pairs:
        x,y=p['chosen'],p['rejected']
        margin=(values[x]-values[y])-(reference[x]-reference[y])
        terms.append(-F.logsigmoid(BETA*margin)*p['weight']/w)
    loss=torch.stack(terms).sum()
    coeffs=torch.autograd.grad(loss,list(values.values()))
    number=float(loss.detach())
    assert math.isclose(number,metrics(pairs,reference,scores)['loss'],abs_tol=1e-5)
    a.opt.zero_grad(set_to_none=True)
    for k,weight in zip(values,coeffs,strict=True):
        lp=a.lp(k)
        assert abs(float(lp.detach())-scores[k])<=1e-5
        lp.backward(weight.to(lp))
    grad=torch.nn.utils.clip_grad_norm_(a.p.trainable,1.,error_if_nonfinite=True)
    assert grad>0 and all(p.grad is not None for p in a.p.trainable)
    a.opt.step()
    a.opt.zero_grad(set_to_none=True)
    return dict(loss=number,grad=float(grad),pre_logps=scores,
                coefficients={k:float(v) for k,v in zip(values,coeffs,strict=True)})

def count_steps(a):
    steps={int(t['step']) for t in a.opt.state.values()}
    if not steps:return 0
    assert len(a.opt.state)==len(a.p.trainable) and len(steps)==1
    return next(iter(steps))

def restore(a,dest,digest,optimizer_sha,n):
    assert sha(dest/'adapter_model.safetensors')==digest and sha(dest/'adam.pt')==optimizer_sha
    a.digest,_=a.p.deploy(dest)
    assert a.digest==digest
    assert all(x is y for x,y in zip(a.p.trainable,a.opt.param_groups[0]['params'],strict=True))
    a.opt.load_state_dict(torch.load(dest/'adam.pt',map_location='cpu',weights_only=True))
    assert count_steps(a)==n and a.opt.param_groups[0]['lr']==LR

def fit(a,stage,pairs,files):
    dest=model_dir(stage)
    if dest.exists():raise FileExistsError(dest)
    tic=CLOCK()
    codes=programs(pairs)
    base=a.digest
    ref=a.logps(codes)
    a.opt=torch.optim.AdamW(a.p.trainable,lr=LR,weight_decay=0.,betas=(.9,.95),foreach=False)
    if stage>1:
        prev=model_dir(stage-1)
        info=load(prev/'fit.json')
        assert info['protocol_sha']==sha(HERE/'training_protocol.json')
        assert all(files[k]==v for k,v in info['files'].items())
        assert all(ref[k]==v for k,v in info['ref_logps'].items())
        restore(a,prev,info['post_sha'],info['optimizer_sha'],(stage-1)*EPOCHS)
        scores=a.logps(codes)
        assert all(scores[k]==v for k,v in info['post_logps'].items())
    else:scores=ref
    initial=a.digest
    start=[v.detach().clone() for v in a.p.trainable]
    pre=metrics(pairs,ref,scores)
    pre_scores=scores
    events=[]
    for i in range(EPOCHS):
        event=step(a,pairs,ref,scores)
        scores=a.logps(codes)
        events.append(event)
        print('stage',stage,'step',count_steps(a),'DPO',event['loss'],'->',metrics(pairs,ref,scores)['loss'],flush=True)
    post=metrics(pairs,ref,scores)
    l2=math.sqrt(sum(float((p.detach()-x).square().sum()) for p,x in zip(a.p.trainable,start,strict=True)))
    assert l2>0 and math.isfinite(l2)
    digest=a.p.export(dest)
    torch.save(a.opt.state_dict(),dest/'adam.pt')
    adam=sha(dest/'adam.pt')
    restore(a,dest,digest,adam,stage*EPOCHS)
    assert a.logps(codes)==scores and digest!=initial
    result=dict(stage=stage,protocol_sha=sha(HERE/'training_protocol.json'),files=files,pairs=pairs,
        pre=pre,post=post,ref_logps=ref,pre_logps=pre_scores,post_logps=scores,
        epochs=events,step=count_steps(a),l2=l2,pre_sha=initial,post_sha=digest,ref_sha=base,
        n_trainable=sum(x.numel() for x in a.p.trainable),lr=LR,beta=BETA,
        optimizer_sha=adam,adapter_cfg_sha=sha(dest/'adapter_config.json'),fit_s=CLOCK()-tic,
        peak_gib=torch.cuda.max_memory_reserved()/2**30)
    save(dest/'fit.json',result)
    print('DPO verified',stage,len(pairs),'pairs',len(codes),'programs','delta',l2,'fit_s',result['fit_s'],flush=True)
    return result

def train(stage):
    tic=CLOCK()
    assert load(HERE/'protocol.json')==protocol()
    assert load(HERE/'training_protocol.json')==training_protocol()
    assert (HERE/'evidence'/f'stage{stage-1}.json').is_file()
    assert (HERE/'evidence/frozen.json').is_file()
    dest=HERE/'evidence'/f'stage{stage}.json'
    if dest.exists():raise FileExistsError(dest)
    pairs,files=data(stage)
    print('DPO training boards',sorted({p['board'] for p in pairs}),'pairs',len(pairs),flush=True)
    a=ready()
    fit(a,stage,pairs,files)
    results=propose(a,stage,context(pairs))
    results.update(total_s=CLOCK()-tic,fit_sha=sha(model_dir(stage)/'fit.json'),
                   control=counterfactual(stage))
    save(dest,results)
    print('DONE',stage,'changed',results['control']['changed'],'elapsed',results['total_s'],flush=True)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable asserts')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',type=int,choices=(1,2))
    train(ap.parse_args().stage)
