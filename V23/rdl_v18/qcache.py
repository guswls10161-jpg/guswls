"""Frozen-prefix exact caching for preference replays. Inputs are training-fold only."""
from shared import *
from learn17 import Brain,train_boards
from lean import Policy
import torch
from safetensors.torch import save_file,load_file
C=V/'checked_prefix'
LEVELS=(4,12,24,36)
WIDTH=320
def pad(ids):
    assert ids.shape[1]<=WIDTH
    return torch.nn.functional.pad(ids,(0,WIDTH-ids.shape[1]))
def logits(p,h,i):
    return torch.nn.functional.linear(h[0,i].float(),p.head)
def full(p,inp):
    ids=p._ids(inp)
    return logits(p,p.base.model(inputs_embeds=p.embed(pad(ids)),use_cache=False).last_hidden_state,ids.shape[1]-1)
def casepath(inp):return C/(key(inp)+'.safetensors')
def dataset(f):
    evals=[]
    for n in (8,48):
        br=Brain.load(old(f,n)/'brain')
        for b,q,risk,item in inputs(f,n,br):evals.append(dict(board=b,n=n,input=item))
    batches=[]
    for i in range(1,49):
        prefs=read(old(f,i)/'preferences.json')
        assert all(row['b'] in train_boards(f) and row['cycle']<=i and row['win']!=row['lose'] for row in prefs)
        batches.append(prefs)
    return dict(f=f,probe=evals,batches=batches)
@torch.no_grad()
def populate(p,inp):
    path=casepath(inp)
    if path.exists():
        assert load_file(str(path))['h4'].shape[0]==WIDTH
        return
    ids=p._ids(inp)
    model=p.base.model
    keep={'ids':ids[0].cpu().clone()}
    def capture(k):
        def fn(module,args):
            keep[f'h{k}']=args[0][0].detach().cpu().contiguous().clone()
        return fn
    hooks=[model.layers[36-k].register_forward_pre_hook(capture(k)) for k in LEVELS[:-1]]
    out=full(p,inp)
    for h in hooks:h.remove()
    for k in LEVELS[:-1]:
        assert len(keep[f'h{k}'])==WIDTH
    keep['ref']=out.cpu()
    exact=full(p,inp)
    assert torch.isfinite(out).all() and torch.equal(exact,out),(populate.i,exact,out)
    populate.i+=1
    save_file(keep,str(path.with_suffix('.part')))
    path.with_suffix('.part').replace(path)
populate.i=0
populate.retry=0
def run():
    start=clock()
    C.mkdir(exist_ok=True)
    p=Policy()
    assert p.restore(OLD/'train/initial')==read(OLD/'train/init.json')['sha']
    p.m.eval()
    x=dataset(1)['probe'][0]['input']
    print('input',x,flush=True)
    with torch.no_grad():print('control', [full(p,x) for _ in range(4)],flush=True)
    print('backend',torch.__version__,p.base.model.training,p.base.model.layers[0].self_attn.attention_dropout,torch.get_num_threads(),flush=True)
    print('model',p.info,flush=True)
    seen=set()
    for f in (1,2,3):
        ds=dataset(f)
        write(V/'preferences'/f'f{f}.json',ds)
        for row in ds['probe']+sum(ds['batches'],[]):
            inp=row['input']
            if key(inp) not in seen:
                populate(p,inp)
                seen.add(key(inp))
                if len(seen)%40==0:print('cached',len(seen),round(clock()-start,1),flush=True)
    write(C/'ready.json',dict(keys=sorted(seen),model=p.info,seconds=clock()-start))
    print('done',len(seen),round(clock()-start,1),flush=True)
if __name__=='__main__':run()
