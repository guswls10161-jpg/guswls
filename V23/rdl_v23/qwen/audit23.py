"""Offline CPU verification of the V23 author, DPO logs and matched controls."""
import math,sys
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import protocol23 as P
from protocol23 import HOME,require,load,sha,save,policy

E=HOME/'evidence'


def close(a,b):
    return math.isclose(a,b,abs_tol=1e-5,rel_tol=1e-7)


def numerical_replay(a,b):
    """CPython 3.12+ uses compensated float summation; old CUDA Python does not."""
    if type(a) is not type(b):return False
    if isinstance(a,float):return math.isclose(a,b,rel_tol=5e-13,abs_tol=1e-14)
    if isinstance(a,dict):return a.keys()==b.keys() and all(numerical_replay(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(numerical_replay(x,y) for x,y in zip(a,b))
    return a==b


def compare(left,right,layout=False):
    """Compare first draws, not post-dedup outputs whose seeds may differ."""
    rows=[]
    for x,y in zip(left,right,strict=True):
        require(x['seed']==y['seed'],'unmatched seeds')
        a,b=x['code'],y['code']
        t=dict(seed=x['seed'],before=a,after=b,changed=a!=b)
        if not layout:
            t.update(order_changed=a[:7]!=b[:7],limit_changed=a[7]!=b[7],controls_changed=a[7:]!=b[7:])
        rows.append(t)
    return dict(n=len(rows),changed=sum(x['changed'] for x in rows),first_draws=rows)


def verify_fit(n):
    f=P.fit_info(n)
    if n==0:return None
    require(f['protocol_sha']==sha(HOME/'protocol.json'),'fit protocol')
    prev=P.fit_info(n-1)
    require(f['stage']==n and f['pre_step']==prev['step'] and f['pre_sha']==prev['post_sha']
            and f['pre_adam_sha']==prev['optimizer_sha'] and f['pre_sha']!=f['post_sha'],'continuity')
    require(f['ref_new_sha']==P.START_SHA and f['ref_legacy_sha']==P.fit_info(0)['ref_sha'],'reference')
    require(0<f['l2']<math.inf and f['opt']==P.OPT and f['n_trainable']==1212416,'trainable')
    pairs,files=P.dataset(n)
    require(numerical_replay(pairs,f['pairs']) and files==f['files'],'invalid train evidence')
    keys=P.programs(pairs)
    ref=f['ref_logps']
    for k in ('ref_logps','pre_logps','post_logps','initial_logps'):
        require(sorted(f[k])==keys and all(math.isfinite(x) for x in f[k].values()),k)
    for k,s in prev['post_logps'].items():
        require(close(s,f['pre_logps'][k if n>1 else 'legacy:'+k]),'prior checkpoint logits')
    for k,s in P.fit_info(0)['ref_logps'].items():
        require(close(s,ref['legacy:'+k]),'old reference')
    for k in keys:
        if k.startswith('gen:'):
            require(close(f['initial_logps'][k],ref[k]),'new reference')
    if n==1:require(f['pre_logps']==f['initial_logps'],'initial training scores')
    if n==2:
        require(all(close(ref[k],x) for k,x in prev['ref_logps'].items()),'stage1 reference scores')
    for phase in ('pre','post'):
        require(numerical_replay(P.summary(pairs,ref,f[phase+'_logps']),f[phase]),phase)
    require(len(f['epochs'])==P.OPT['epochs'] and f['epochs'][0]['pre_logps']==f['pre_logps'],'epochs')
    beta=P.OPT['beta']
    mass=sum(t['weight'] for t in pairs)
    require(abs(mass-1.)<1e-8,'total mass')
    require(close(sum(t['weight'] for t in pairs if t['stage']==0),P.LEGACY),'replay mass')
    for event in f['epochs']:
        stats=P.metrics(pairs,ref,event['pre_logps'])
        require(close(stats['loss'],event['loss']) and 0<event['grad']<math.inf,'loss/grad')
        derivative=Counter()
        for p,d in zip(pairs,stats['margins'],strict=True):
            coeff=beta*p['weight']/mass/(1+math.exp(beta*d))
            derivative[p['chosen']]-=coeff
            derivative[p['rejected']]+=coeff
        require(sorted(event['coefficients'])==keys,'gradient keys')
        require(all(abs(v-derivative[k])<1e-6 for k,v in event['coefficients'].items()),'DPO gradient')
    return dict(pairs=len(pairs),new=f['post']['new']['pairs'],latest=f['post']['latest']['pairs'],
                new_boards=f['post']['new']['board_count'],step=f['step'],old_step=f['pre_step'],
                before=f['pre'],after=f['post'],l2=f['l2'],fit_s=f['fit_s'],
                adapter=f['post_sha'],adam=f['optimizer_sha'])


def first(rows):
    return [(r['duplicates']+[r])[0] for r in rows]


def audit_stage(n,commit=False):
    cfg=P.locked()
    meta=load(E/f'stage{n}.json')
    require(meta['protocol_sha']==sha(HOME/'protocol.json') and meta['stage']==n,'stage header')
    require(meta['fit_sha']==sha(P.stage_dir(n)/'fit.json'),'fit hash')
    require(meta['adapter']==P.fit_info(n)['post_sha'],'proposal adapter')
    require(meta['model']['verified']==397 and meta['model']['backbone_params']==8190735360,'backbone')
    training=verify_fit(n)
    contrasts={}
    draws={}
    gt={}
    for mode in P.MODES:
        ev=E/f'{mode}{n}.json'
        out=HOME/ev.name
        item=load(ev)
        require(meta['outputs'][mode]['trace']==sha(ev) and meta['outputs'][mode]['output']==sha(out),
                'proposal or trace hash')
        require(item['stage']==n and item['mode']==mode and item['adapter_sha']==meta['adapter'],'trace label')
        require(item['prompt']==cfg['questions'][mode] and len(item['prompt_ids'])+11<=item['width'],'prompt')
        require(set(item['vocab'])==set(P.SYMBOLS) and len(set(item['vocab'].values()))==len(P.SYMBOLS),'vocabulary')
        layout=mode.startswith('design')
        require(len(item['samples'])==(P.LAYOUT_K if layout else P.CUT_K),'proposal count')
        seen=set()
        rows=load(out)
        for i,(t,r) in enumerate(zip(item['samples'],rows,strict=True)):
            for j,z in enumerate(t['duplicates']+[t]):
                require(z['seed']==P.seed(mode,i)+j,'seed')
                code=P.verify_sample(z,mode,item['vocab'])
                require((code in seen)==(j<len(t['duplicates'])),'dedup')
            seen.add(code)
            cols=['id','genes'] if layout else ['id','code','policy']
            require(r=={k:t[k] for k in cols},'exported policy')
        draws[mode]=first(item['samples'])
        gt[mode]=item
        if n:
            old=load(E/f'{mode}0.json')
            require(all(item[k]==old[k] for k in ['prompt','prompt_ids','width','vocab']),'control mismatch')
            contrasts[mode+'_vs_stage0']=compare(first(old['samples']),draws[mode],layout)
    contrasts['gemma_cut']=compare(draws['plain'],draws['gen'])
    contrasts['gemma_layout']=compare(draws['designplain'],draws['design'],True)
    report=dict(valid=True,stage=n,training=training,adapter=meta['adapter'],
                changes=contrasts,total_s=meta['total_s'],peak_gib=meta['peak_gib'],
                stage_sha=sha(E/f'stage{n}.json'))
    path=HOME/f'audit{n}.json'
    if commit:save(path,report)
    require(load(path)==report,'audit mismatch')
    return dict(stage=n,changes={k:v['changed'] for k,v in contrasts.items()},
                elapsed=meta['total_s'],peak_gib=meta['peak_gib'])


def verify_grid(grid,codes):
    require(set(grid)=={f'{m}{i}' for m in ('gen','plain') for i in range(3)},'2x3 arms')
    result={}
    for label,record in grid.items():
        n=int(label[-1])
        source=load(E/f'{label}.json')
        require(record['adapter']==source['adapter_sha']==P.fit_info(n)['post_sha'],'rank model')
        require(all(record[k]==source[k] for k in ['width','mode','prompt_ids']),'rank prompt')
        require(set(record['scores'])==set(codes),'rank choices')
        logits={}
        for code,item in record['scores'].items():
            policy(code)
            require(len(item['tokens'])==12 and all(x<=0 for x in item['tokens'])
                    and abs(item['logp']-sum(item['tokens']))<4e-5,'invalid rank likelihood')
            logits[code]=item['logp']
        for t in source['samples']:
            if t['code'] in logits:require(close(t['logp'],logits[t['code']]),'generated vs ranked')
        if n and record['mode']=='gen':
            for key,score in P.fit_info(n)['post_logps'].items():
                role,code=key.split(':')
                if role=='gen' and code in logits:require(close(score,logits[code]),'ranked vs trained')
        result[label]=logits
    return result


def audit_rank():
    evidence=load(E/'rank.json')
    require(evidence['options_sha']==sha(P.MASTER/'options.json') and
            evidence['protocol_sha']==sha(HOME/'protocol.json'),'option set or context changed')
    grid=verify_grid(evidence['scores'],load(P.MASTER/'options.json'))
    expected={label:sorted([dict(code=c,logp=v,policy=policy(c)) for c,v in scores.items()],
                           key=lambda x:(-x['logp'],x['code'])) for label,scores in grid.items()}
    require(load(HOME/'rank.json')==expected,'rank export')
    return {k:v[0]['code'] for k,v in expected.items()}


def holdout_records():
    rows=load(P.MASTER/'holdout.json')
    require(isinstance(rows,list) and rows,'empty holdout')
    train={t['board'] for t in P.fit_info(2)['pairs']}
    seen=set()
    for t in rows:
        board=t['board']
        require(board not in train and not board.startswith(('t0','t1')),'overlap')
        require(t.get('split','holdout') not in ('train','fit'),'split')
        a,b=t['chosen'],t['rejected']
        require(a!=b and policy(a) and policy(b),'holdout pair')
        require(math.isfinite(t['slow_s']) and 0<t['fast_s']<t['slow_s'],'times')
        key=(board,tuple(sorted((a,b))))
        require(key not in seen,'duplicate validation pair')
        seen.add(key)
    return rows


def audit_held(commit=False):
    audit_rank()
    data=load(E/'held.json')
    for key,name in [('options_sha','options'),('holdout_sha','holdout'),('rank_sha','rank')]:
        require(data[key]==sha((HOME if name=='rank' else P.MASTER)/(name+'.json')),'held lineage')
    rows=holdout_records()
    grid={k:{t['code']:t['logp'] for t in v} for k,v in load(HOME/'rank.json').items()}
    missing=set(P.programs(rows))-set(grid['gen0'])
    if missing:
        extra=verify_grid(data['extra'],missing)
        for label in grid:grid[label].update(extra[label])
    summary={}; details={}
    for key,scores in grid.items():
        count=Counter(); wins=Counter(); vals=[]
        for t in rows:
            a,b=t['chosen'],t['rejected']
            delta=scores[a]-scores[b]
            count[t['board']]+=1
            wins[t['board']]+=float(delta>0)+.5*(delta==0)
            vals.append(dict(board=t['board'],chosen=a,rejected=b,margin=delta,correct=delta>0))
        summary[key]=dict(pairs=len(rows),boards=len(count),preferred=sum(v['correct'] for v in vals),
            ties=sum(v['margin']==0 for v in vals),
            mean_margin=sum(v['margin'] for v in vals)/len(vals),
            board_accuracy=sum(wins[k]/n for k,n in count.items())/len(count))
        details[key]=vals
    report=dict(summary=summary,details=details,source_sha=sha(E/'held.json'))
    if commit:save(HOME/'held.json',report)
    require(load(HOME/'held.json')==report,'held output')
    return report


if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    upto=int(next((k for k in sys.argv[1:] if k!='--nogemma'),'2'))
    for stage in range(upto+1):print(audit_stage(stage))
    if (HOME/'rank.json').is_file():print('rank',audit_rank())
    if (HOME/'held.json').is_file():print('held',audit_held()['summary'])
