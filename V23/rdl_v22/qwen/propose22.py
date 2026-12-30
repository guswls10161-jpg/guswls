"""Generate grammar-constrained programs and discretized layout genes using local Qwen3-8B."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from spec22 import *
from qmodel21 import Author,torch,F,TEMP,LR,BETA,EPOCHS,CLOCK

def ready():
    meta=protocol()
    assert (meta['cut_temp'],meta['LR'],meta['beta'],meta['epochs'])==(TEMP,LR,BETA,EPOCHS)
    assert load(INIT/'fit.json')['post_sha']==meta['init_sha']
    save(HERE/'protocol.json',meta)
    a=Author()
    a.digest,_=a.p.deploy(INIT)
    assert a.digest==meta['init_sha'] and a.p.info['name']==meta['backbone']
    assert not a.p.m.training
    return a

@torch.no_grad()
def layout(a,seed):
    rng=random.Random(seed)
    code='';trace=[]
    menu='012345'
    def norm(y):
        return F.log_softmax(y[[SYMBOLS.index(c) for c in menu]]/DESIGN_TEMP,dim=-1)
    for j in range(6):
        lp=norm(a.forward(code)[j]).cpu()
        assert torch.isfinite(lp).all()
        probs=lp.exp().tolist()
        k=rng.choices(range(6),weights=probs)[0]
        c=menu[k]
        trace.append(dict(menu=menu,chosen=c,id=a.tokens[c],prob=probs,logp=lp[k].item()))
        code+=c
    replay=a.forward(code)
    check=torch.tensor([norm(replay[j])[int(c)].item() for j,c in enumerate(code)])
    drift=(check-torch.tensor([p['logp'] for p in trace])).abs().max().item()
    assert drift<=1e-5 and len(code)==6
    return dict(code=code,genes=list(map(int,code)),steps=trace,seed=seed,replay_delta=drift,logp=check.sum().item())

def propose(a,stage,context=''):
    tic=CLOCK()
    res=[]
    for task,count in [('cut',K),('layout',D)]:
        txt=prompt() if task=='cut' else design_prompt(context)
        text=a.p.tok.apply_chat_template([dict(role='user',content=txt)],add_generation_prompt=True,
            enable_thinking=False,tokenize=False)
        ids=a.p.tok.encode(text,add_special_tokens=False)
        old=(a.question_ids,a.width)
        a.question_ids=ids
        a.width=((len(ids)+11+15)//16)*16
        if task=='cut':assert old==(a.question_ids,a.width)
        seen=set();samples=[];export=[]
        for i in range(count):
            duplicate=[]
            for j in range(64):
                seed=stage_seed(stage,task,i)+j
                s=a.sample(seed) if task=='cut' else layout(a,seed)
                if s['code'] not in seen:break
                duplicate.append(s)
            else:raise RuntimeError('duplicate proposals')
            seen.add(s['code'])
            key=('q' if task=='cut' else 'd')+str(stage)+'x'+str(i)
            s.update(id=key,duplicates=duplicate)
            samples.append(s)
            if task=='cut': export.append(dict(id=key,code=s['code'],policy=mathonly(s['code'])))
            else: export.append(dict(id=key,genes=s['genes']))
            print('generated',key,s['code'],s['seed'],round(s['logp'],4),flush=True)
        info=HERE/'evidence'/f'{task}{stage}.json'
        save(info,dict(stage=stage,task=task,prompt=txt,prompt_ids=ids,width=a.width,
                       vocab=a.tokens,qwen_sha=a.digest,samples=samples))
        p=HERE/(('gen' if task=='cut' else 'design')+str(stage)+'.json')
        save(p,export)
        res.append(dict(trace=sha(info),proposals=sha(p)))
        a.question_ids,a.width=old
    return dict(stage=stage,adapter=a.digest,model=a.p.info,outputs=res,generate_s=CLOCK()-tic,
                peak_gib=torch.cuda.max_memory_reserved()/2**30)
if __name__=='__main__':
    assert __debug__
    tic=CLOCK()
    dest=HERE/'evidence/stage0.json'
    if dest.exists():raise FileExistsError(dest)
    a=ready()
    row=propose(a,0)
    row.update(total_s=CLOCK()-tic)
    save(dest,row)
    print('DONE',row['total_s'],row['peak_gib'])
