"""V23 paired cut/layout authoring and incremental LoRA updates. Run with -B."""
from pathlib import Path
import argparse, math, sys, time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import protocol23 as P
from protocol23 import HOME, save, load, sha, require, policy

E=HOME/'evidence'
clock=time.perf_counter


def bootstrap():
    """Load only the local, read-only 8B backbone. No V22 save routines are used."""
    from train22 import torch, restore, step, count_steps
    from propose22 import layout
    from qmodel21 import Author, LR, BETA, EPOCHS, TEMP
    import lean
    require((LR,BETA,EPOCHS,TEMP)==(P.OPT['lr'],P.OPT['beta'],P.OPT['epochs'],1.5),'DPO constants')
    # The evidence-conditioned prompt can be longer than V22's 200-token request.
    lean.CAP_GIB=17.5
    a=Author()
    a.opt=torch.optim.AdamW(a.p.trainable,lr=LR,weight_decay=0.,betas=(.9,.95),foreach=False)
    a._torch=torch
    a._restore=restore
    a._step=step
    a._count=count_steps
    a._layout=layout
    initial=(a.question_ids,a.width)
    a.questions={}
    for key,txt in P.locked()['questions'].items():
        full=a.p.tok.apply_chat_template([dict(role='user',content=txt)],add_generation_prompt=True,
                                          enable_thinking=False,tokenize=False)
        ids=a.p.tok.encode(full,add_special_tokens=False)
        width=((len(ids)+11+15)//16)*16
        require(width<=1024,('excessive evidence prompt',key,width))
        a.questions[key]=(ids,width)
    require(a.questions['legacy']==initial,'replay prompt mismatch')
    require(a.p.info['name']=='Qwen/Qwen3-8B' and a.p.info['backbone_params']==8190735360,'wrong backbone')
    require(a.p.info['verified']==397 and not a.p.m.training,'device copy')
    return a


def restore(a,n):
    f=P.fit_info(n)
    a._restore(a,P.stage_dir(n),f['post_sha'],f['optimizer_sha'],f['step'])
    require(a.digest==f['post_sha'] and a._count(a)==f['step'],'state')
    cfg=a.opt.param_groups[0]
    require(tuple(cfg['betas'])==tuple(P.OPT['betas']) and cfg['weight_decay']==0.,'Adam options')


class MultiPrompt:
    """V22 subregion and V23 full-proof labels have separate conditioning contexts."""
    def __init__(self,a):
        self.a=a
        self.opt=a.opt
        self.p=a.p
    def lp(self,key):
        mode,code=key.split(':')
        self.a.question_ids,self.a.width=self.a.questions[mode]
        return self.a.lp(code)
    def scores(self,codes):
        with self.a._torch.no_grad():
            scores={k:float(self.lp(k)) for k in sorted(set(codes))}
        require(all(math.isfinite(x) for x in scores.values()),'nonfinite score')
        return scores


def train(a,n,pairs,files):
    torch=a._torch
    prev=P.fit_info(n-1)
    initial=P.fit_info(0)
    tic=clock()
    keys=P.programs(pairs)
    restore(a,0)
    v=MultiPrompt(a)
    # Keep the original V21 reference on V22 replay, use the V22 stage4 adapter for V23.
    ref={'legacy:'+k:s for k,s in initial['ref_logps'].items()}
    initial_logits=v.scores(keys)
    require(all(abs(initial_logits['legacy:'+k]-s)<1e-5 for k,s in initial['post_logps'].items()),
            'V22 replay logits failed numerical verification')
    ref.update({k:s for k,s in initial_logits.items() if k.startswith('gen:')})
    require(sorted(ref)==keys,'reference set mismatch')
    if n>1:
        restore(a,n-1)
        current=v.scores(keys)
        require(all(abs(current[k]-s)<1e-5 for k,s in prev['post_logps'].items()),'previous logits')
        require(all(abs(ref[k]-s)<1e-5 for k,s in prev['ref_logps'].items()),'reference changed')
        require(all(files[k]==s for k,s in prev['files'].items()),'old race changed')
    else:
        current=initial_logits
    require(a.digest==prev['post_sha'] and a._count(a)==prev['step'],'before train')
    first=current
    before=[w.detach().clone() for w in a.p.trainable]
    events=[]
    for _ in range(P.OPT['epochs']):
        event=a._step(v,pairs,ref,current)
        current=v.scores(keys)
        events.append(event)
        sub=P.summary(pairs,ref,current)
        print('stage',n,'step',a._count(a),'DPO',round(event['loss'],6),'->',
              round(sub['all']['loss'],6),'new',round(sub['new']['loss'],6),flush=True)
    l2=math.sqrt(sum(float((p.detach()-old).square().sum()) for p,old in zip(a.p.trainable,before,strict=True)))
    require(0<l2<math.inf,'LoRA did not update')
    target=P.stage_dir(n)
    require(not target.exists(),('checkpoint exists',target))
    target.mkdir(parents=True)
    digest=a.p.export(target)
    torch.save(a.opt.state_dict(),target/'adam.pt')
    adam_sha=sha(target/'adam.pt')
    count=prev['step']+P.OPT['epochs']
    require(a._count(a)==count and digest!=prev['post_sha'],'bad train step')
    a._restore(a,target,digest,adam_sha,count)
    require(current==v.scores(keys),'checkpoint reload mismatch')
    info=dict(stage=n,pairs=pairs,files=files,step=count,pre_step=prev['step'],
              pre_sha=prev['post_sha'],pre_adam_sha=prev['optimizer_sha'],post_sha=digest,
              optimizer_sha=adam_sha,adapter_cfg_sha=sha(target/'adapter_config.json'),
              ref_new_sha=P.START_SHA,ref_legacy_sha=initial['ref_sha'],reference='frozen per task',
              n_trainable=sum(t.numel() for t in a.p.trainable),l2=l2,opt=P.OPT,epochs=events,
              ref_logps=ref,pre_logps=first,post_logps=current,initial_logps=initial_logits,
              pre=P.summary(pairs,ref,first),post=P.summary(pairs,ref,current),
              fit_s=clock()-tic,script_sha=sha(Path(__file__)),protocol_sha=sha(HOME/'protocol.json'))
    save(target/'fit.json',info)
    print('saved',n,info['post_sha'],'delta L2',l2,info['fit_s'],'seconds',flush=True)


def generate(a,n,mode):
    path=E/f'{mode}{n}.json'
    out=HOME/path.name
    layout=mode.startswith('design')
    target=P.LAYOUT_K if layout else P.CUT_K
    a.question_ids,a.width=a.questions[mode]
    prefix={'gen':'q','plain':'p','design':'d','designplain':'u'}[mode]
    tic=clock()
    if not path.exists() and P.NOGEMMA and mode in ('plain','designplain'):
        src=load(E/f'{"design" if layout else "gen"}{n}.json')
        require(src['prompt_ids']==a.question_ids,'control context')
        for i,t in enumerate(src['samples']):
            t['id']=f'{prefix}{n}x{i}'
        save(path,dict(src,mode=mode,seconds=0.,alias_of=src['mode']))
    if not path.exists():
        samples=[]
        seen=set()
        for i in range(target):
            dup=[]
            for j in range(64):
                s=P.seed(mode,i)+j
                t=a._layout(a,s) if layout else a.sample(s)
                if not layout:t['policy']=policy(t['code'])
                if t['code'] not in seen:break
                dup.append(t)
            else:raise RuntimeError(('no distinct proposals',mode,i))
            seen.add(t['code'])
            t.update(id=f'{prefix}{n}x{i}',duplicates=dup)
            samples.append(t)
            print('proposal',mode,t['id'],t['code'],s,round(t['logp'],4),flush=True)
        evidence=dict(stage=n,mode=mode,prompt=load(HOME/'protocol.json')['questions'][mode],
                      prompt_ids=a.question_ids,width=a.width,vocab=a.tokens,
                      adapter_sha=a.digest,seconds=clock()-tic,samples=samples)
        save(path,evidence)
    evidence=load(path)
    require(evidence['adapter_sha']==a.digest and evidence['prompt_ids']==a.question_ids,'stale generation')
    cols=('id','genes') if layout else ('id','code','policy')
    export=[{k:t[k] for k in cols} for t in evidence['samples']]
    save(out,export)
    return dict(trace=sha(path),output=sha(out),seconds=evidence['seconds'])


def run_stage(n,check=False):
    from audit23 import audit_stage
    tic=clock()
    if not n:
        cfg=P.protocol()
        if not check:save(HOME/'protocol.json',cfg)
        print('Control:' if P.NOGEMMA else 'Gemma context:',cfg['questions']['gen'],flush=True)
    else:
        P.locked()
        for i in range(n):audit_stage(i)
        pairs,files=P.dataset(n)
        print('pairs',len(pairs),'program-prompt combinations',len(P.programs(pairs)),flush=True)
    if check:return
    path=E/f'stage{n}.json'
    if not path.exists():
        a=bootstrap()
        reused=False
        if n and not (P.stage_dir(n)/'fit.json').is_file():
            train(a,n,pairs,files)
        else:
            reused=bool(n)
            restore(a,n)
        outputs={k:generate(a,n,k) for k in P.MODES}
        save(path,dict(stage=n,model=a.p.info,outputs=outputs,adapter=a.digest,
                       fit_sha=sha(P.stage_dir(n)/'fit.json'),protocol_sha=sha(HOME/'protocol.json'),
                       total_s=clock()-tic,resumed_adapter=reused,
                       peak_gib=a._torch.cuda.max_memory_reserved()/2**30,
                       script_sha=sha(Path(__file__))))
    print('stage verified',n,audit_stage(n,commit=True),flush=True)


def scoring(codes):
    """Hold all options fixed. Compare the three adapters under each evidence setting."""
    a=bootstrap()
    results={}; reference={}
    for n in range(3):
        restore(a,n)
        for mode in ('gen','plain'):
            label=mode+str(n)
            a.question_ids,a.width=a.questions[mode]
            values={}
            with a._torch.no_grad():
                for code in sorted(set(codes)):
                    lp=a.token_lp(code)
                    values[code]=dict(logp=float(lp.sum()),tokens=lp.tolist())
            results[label]=sorted([dict(code=c,logp=x['logp'],policy=policy(c)) for c,x in values.items()],
                                  key=lambda t:(-t['logp'],t['code']))
            reference[label]=dict(adapter=a.digest,mode=mode,width=a.width,
                                  prompt_ids=a.question_ids,scores=values)
            print('scored',label,len(codes),'top',results[label][0],flush=True)
    return results,reference


def rank(check=False):
    from audit23 import audit_stage,audit_rank
    tic=clock()
    for i in range(3):audit_stage(i)
    path=P.MASTER/'options.json'
    codes=load(path)
    require(isinstance(codes,list) and codes and all(policy(c) for c in codes),'options')
    if check:return
    if not (HOME/'rank.json').exists():
        require(not (E/'rank.json').exists(),'rank evidence already exists')
        rows,evidence=scoring(codes)
        save(E/'rank.json',dict(options_sha=sha(path),protocol_sha=sha(HOME/'protocol.json'),
                               scores=evidence,script_sha=sha(Path(__file__)),seconds=clock()-tic))
        save(HOME/'rank.json',rows)
    print('ranking verified',audit_rank(),flush=True)


def held(check=False):
    from audit23 import audit_stage, audit_rank, holdout_records
    for n in range(3):audit_stage(n)
    audit_rank()
    rows=holdout_records()
    codes=P.programs(rows)
    available={k:{p['code']:p['logp'] for p in v} for k,v in load(HOME/'rank.json').items()}
    missing=sorted(set(codes)-set(available['gen0']))
    print('held-out codes requiring inference',len(missing),flush=True)
    if check:return
    path=E/'held.json'
    if not path.exists():
        extra=scoring(missing)[1] if missing else {}
        save(path,dict(options_sha=sha(P.MASTER/'options.json'),holdout_sha=sha(P.MASTER/'holdout.json'),
                       extra=extra,rank_sha=sha(HOME/'rank.json')))
    from audit23 import audit_held
    print('held out',audit_held(commit=True)['summary'],flush=True)


def main():
    require(__debug__,'assertions required')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=('0','1','2','rank','held'))
    ap.add_argument('--check',action='store_true',help='validate inputs offline, no training')
    ap.add_argument('--nogemma',action='store_true',help='Independent control, no retrieved context or Gemma labels')
    args=ap.parse_args()
    if args.mode=='rank':rank(args.check)
    elif args.mode=='held':held(args.check)
    else:run_stage(int(args.mode),args.check)


if __name__=='__main__':main()
