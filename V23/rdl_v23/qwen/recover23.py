"""Optional memory-conserving retry with identical data, objective and adapter semantics.

Use only after the original process has exited. No checkpoint or proposal is overwritten.
"""
from pathlib import Path
import os, sys, time

os.environ.setdefault("PYTORCH_ALLOC_CONF","max_split_size_mb:128,garbage_collection_threshold:0.8")
sys.path.insert(0,str(Path(__file__).resolve().parent))

import run23
from run23 import P,HOME,require,sha,save,load


def recover():
    require(len(sys.argv)>1 and sys.argv[1] in ('0','1','2','rank','held'),'invalid retry mode')
    stamp=str(time.time_ns())
    log=HOME/'retries'
    row=dict(mode=sys.argv[1],nogemma=P.NOGEMMA,hash=sha(Path(__file__)),time_ns=stamp,
             strategy='identical checkpoint and prompt, CPU saved tensors for LoRA backward',
             allocator=os.environ['PYTORCH_ALLOC_CONF'])
    if sys.argv[1] in ('1','2'):
        n=int(sys.argv[1])
        prior=P.fit_info(n-1)
        row.update(prior_adapter=prior['post_sha'],prior_adam=prior['optimizer_sha'])
        path=P.stage_dir(n)
        # A partial export never qualifies as an update. Preserve it for inspection.
        if path.is_dir() and not (path/'fit.json').exists():
            require(path.resolve().is_relative_to(HOME) and not path.is_symlink(),'unexpected export path')
            partial=path.with_name(path.name+'.partial.'+stamp)
            path.rename(partial)
            row['incomplete']=partial.name
    save(log/(stamp+'.start.json'),row)
    lp=run23.MultiPrompt.lp
    def offloaded(self,key):
        torch=self.a._torch
        if not torch.is_grad_enabled():return lp(self,key)
        with torch.autograd.graph.save_on_cpu(pin_memory=False):
            value=lp(self,key)
        return value
    run23.MultiPrompt.lp=offloaded
    try:
        run23.main()
    except Exception as exc:
        save(log/(stamp+'.end.json'),dict(ok=False,error=repr(exc)))
        raise
    save(log/(stamp+'.end.json'),dict(ok=True))


if __name__=='__main__':recover()
