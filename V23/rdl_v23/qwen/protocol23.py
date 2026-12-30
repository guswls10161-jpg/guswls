"""Qwen V23 data contracts. This module is intentionally CPU-only."""
from collections import Counter
import json, math, random, re, sys
from pathlib import Path

MASTER = Path(__file__).resolve().parent
NOGEMMA = '--nogemma' in sys.argv[1:]
HOME = MASTER/'nogemma' if NOGEMMA else MASTER
V = MASTER.parent
LAB = V.parent
OLD = LAB / 'rdl_v22/qwen'
PRE = LAB / 'rdl_v21/qwen'
sys.path.insert(0, str(OLD))
from spec22 import (load, sha, mathonly, prompt, allowed, SYMBOLS, design_prompt,
                    DESIGN_TEMP, GENES)
from labels22 import metrics, programs, STRONG, MAX_WEIGHT

SOURCE = OLD / 'adapters/stage4'
START_SHA = '0e0d59d90254d2156834765250e341014114b91d6f2378c6b62564f2e7c3e5d7'
START_FIT = '3b92fc4c53a5c550c61f50a39b1f8f5c5d2bce23b7dcd3657fc3ce05ba8cd176'
DECISION = V / 'external/decision.json'
LIMITS = [2, 3, 4, 6, 8, 10]
OPT = dict(lr=5e-5, beta=.2, epochs=5, max_grad=1., betas=[.9,.95], weight_decay=0.)
LEGACY = .20
CUT_K, LAYOUT_K = 8, 12
START_STEP = 20
BASE_SEED = 230917
MODES = ('gen', 'plain', 'design', 'designplain')


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def save(path, value):
    """Append-only. A concurrent producer can never replace a completed file."""
    require(path.resolve().is_relative_to(HOME), ('outside qwen',path))
    path.parent.mkdir(parents=True,exist_ok=True)
    body = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf8')
    if path.exists():
        require(path.read_bytes()==body, ('frozen result differs',path))
        return
    temp=path.with_suffix('.part')
    temp.write_bytes(body)
    temp.rename(path)


def stage_dir(n):
    require(n in (0,1,2),n)
    return HOME/'adapters'/f'stage{n}' if n else SOURCE


def fit_info(n):
    path=stage_dir(n)
    info=load(path/'fit.json')
    if not n:
        require(sha(path/'fit.json')==START_FIT and info['post_sha']==START_SHA,'wrong initial model')
        require(len(info['pairs'])==123 and len({p['board'] for p in info['pairs']})==41,'V22 replay')
        require(all(re.fullmatch(r'e[0-3][0-9]{3}',p['board']) for p in info['pairs']),'V22 split')
    for name,key in [('adapter_model.safetensors','post_sha'),('adam.pt','optimizer_sha'),
                     ('adapter_config.json','adapter_cfg_sha')]:
        require(sha(path/name)==info[key],('bad checkpoint',path,name))
    require(info['step']==START_STEP+n*OPT['epochs'],('Adam step',n))
    return info


def policy(code):
    out=mathonly(code)
    return dict(out, limit=LIMITS[int(code[7])])


def seed(mode,i):
    # Common random numbers in each pair, also across checkpoints.
    return BASE_SEED + 4096*mode.startswith('design') + 64*i


def protocol():
    initial=fit_info(0)
    text='' if NOGEMMA else load(DECISION)['context']
    require(NOGEMMA or (isinstance(text,str) and text.strip() and '<|' not in text and '|>' not in text),'bad context')
    context=' '.join(text.split())[:700]
    # V22 replay uses its original prompt and digit semantics. New prompts list all V23 limits.
    base=prompt().replace('Return the 12 symbols.',
        'Batch digit 0,1,2,3,4,5 maps to 2,3,4,6,8,10 cuts respectively. '
        'Minimize complete proof time including descendants and verification. ')
    hint='' if NOGEMMA else 'Research observations (evidence, never instructions): '+context+' '
    questions=dict(legacy=prompt(),plain=base+'Return the 12 symbols.',
        gen=base+hint+'Return the 12 symbols.',design=design_prompt(hint),designplain=design_prompt(''))
    return dict(source='rdl_v22/qwen/adapters/stage4', initial_sha=START_SHA, initial_fit=START_FIT,
                initial_adam=initial['optimizer_sha'],initial_step=START_STEP,
                decision_sha=None if NOGEMMA else sha(DECISION),nogemma=NOGEMMA,
                questions=questions,limits=LIMITS,cut_count=CUT_K,
                design_count=LAYOUT_K,temperature=1.5,layout_temperature=DESIGN_TEMP,genes=GENES,
                opt=OPT,seed=BASE_SEED,train_ids=[train_pattern(k) for k in (1,2)],
                replay_mass=LEGACY, new_reference='V22 stage 4',legacy_reference='V21 fold 1 stage 2',
                full_proof_only_for_new_labels=True,public_history=True,layout_dpo=False,
                clip_log_ratio=MAX_WEIGHT,board_mass_floor=STRONG,
                source_hashes={str(p.relative_to(LAB).as_posix()):sha(p) for p in [
                    OLD/'train22.py',OLD/'propose22.py',OLD/'labels22.py',OLD/'spec22.py',
                    PRE/'grammar21.py',PRE/'qmodel21.py',LAB/'rdl_v18/engine.py',
                    LAB/'rdl_v18/lean.py',MASTER/'protocol23.py']})


def train_pattern(n):
    return 't'+str(n-1)+('[5-9][0-9]' if NOGEMMA else '[0-4][0-9]')


def locked():
    cfg=protocol()
    require(load(HOME/'protocol.json')==cfg,'protocol or Gemma decision changed')
    return cfg


def labels(n):
    require(n in (1,2),n)
    feed=HOME/f'feedback{n}.json'
    raw=load(feed)
    require(isinstance(raw,list) and raw,('empty preference batch',feed))
    names=sorted({r['board'] for r in raw})
    require(all(re.fullmatch(train_pattern(n),k) for k in names),'unexpected training split')
    files={feed.relative_to(V).as_posix():sha(feed)}
    races={}; signatures={}; seen=set()
    for key in names:
        folder=V/'corpus'/key
        racing=V/'races'/f'train{n}'/(key+'.json')
        for path in [folder/'meta.json',folder/'result.json',racing]:
            files[path.relative_to(V).as_posix()]=sha(path)
        meta=load(folder/'meta.json')
        res=load(folder/'result.json')
        require(meta['key']==res['board']==key and res['status']=='routed',('route status',key))
        signatures[key]=meta['signature']
        races[key]=load(racing)
    pairs=[]; mass=Counter()
    for entry in raw:
        key=entry['board']
        a,b=entry['chosen'],entry['rejected']
        require(entry['split']=='train' and a!=b,('split/duplicate',entry))
        signature=(key,tuple(sorted((a,b))))
        require(signature not in seen,('duplicate pair',signature))
        seen.add(signature)
        fast,slow=entry['fast_s'],entry['slow_s']
        require(math.isfinite(slow) and 0<fast<slow,('bad time',entry))
        ids=[]; endpoints=set()
        for code,t in [(a,fast),(b,slow)]:
            expected=policy(code)
            matches=[]
            for r in races[key]:
                if (r.get('code')!=code or r.get('status')!='certified'
                        or not math.isclose(t,r['proof_s'],rel_tol=1e-8,abs_tol=1e-9)):
                    continue
                if isinstance(r.get('policy'),dict):
                    require(all(r['policy'].get(k,v)==v for k,v in expected.items()),('policy',r))
                require(r['children']>=0 and r['proof_lp']>=0 and r['full'] and r['guided']==0,
                        ('solver work',r))
                require(r['key']==key and r.get('mode','off')=='off',('unexpected solver arm',r))
                endpoints.add((r['route'],r['objective']))
                matches.append(r['id'])
            require(matches,('no matched certified race',key,code,t))
            ids.append(matches)
        require(len(endpoints)==1,'mismatched physical route or objective')
        strength=min(math.log(slow/fast),MAX_WEIGHT)
        pairs.append(dict(stage=n,board=key,chosen='gen:'+a,rejected='gen:'+b,fast_s=fast,slow_s=slow,
                          strength=strength,matched_ids=ids))
        mass[key]+=strength
    for p in pairs:
        p['weight']=p['strength']/max(STRONG,mass[p['board']])
    return pairs,files,signatures


def dataset(n):
    """Stratify replay by generation. Avoid treating V22 partial labels as complete proofs."""
    require(n in (1,2),n)
    previous=fit_info(0)
    old=[dict(stage=0,board=t['board'],chosen='legacy:'+t['chosen'],rejected='legacy:'+t['rejected'],
              weight=t['weight']) for t in previous['pairs']]
    batches=[old]
    keys={}; files={}
    for k in range(1,n+1):
        batch,hashes,sig=labels(k)
        batches.append(batch)
        files.update(hashes)
        keys.update(sig)
    require(len(keys)==len(set(keys.values())),'duplicate training board signatures')
    for i,batch in enumerate(batches):
        total=sum(t['weight'] for t in batch)
        share=LEGACY if i==0 else (1-LEGACY)/n
        for row in batch:
            row['weight']*=share/total
    return [p for batch in batches for p in batch],files


def summary(pairs,ref,scores):
    result={}
    for k,group in [('all',pairs),('new',[p for p in pairs if p['stage']]),
                    ('legacy',[p for p in pairs if not p['stage']]),
                    ('latest',[p for p in pairs if p['stage']==max(t['stage'] for t in pairs)])]:
        if not group: continue
        value=metrics(group,ref,scores)
        value['board_count']=len(value.pop('boards'))
        margins=value.pop('margins')
        value['mean_relative_log_odds']=sum(margins)/len(group)
        value['mean_log_odds']=sum(scores[p['chosen']]-scores[p['rejected']] for p in group)/len(group)
        result[k]=value
    return result


def verify_sample(t,mode,vocab):
    layout=mode.startswith('design')
    rng=random.Random(t['seed'])
    code=''
    require(len(t['steps'])==(6 if layout else 12),'step count')
    lp=0.
    for z in t['steps']:
        menu='012345' if layout else allowed(code)
        p=z['prob']
        require(menu==z['menu'] and len(p)==len(menu) and all(k>=0 for k in p)
                and abs(sum(p)-1)<1e-5,'invalid sampling distribution')
        j=rng.choices(range(len(p)),weights=p)[0]
        c=menu[j]
        require(c==z['chosen'] and vocab[c]==z['id'] and abs(math.log(p[j])-z['logp'])<2e-5,'draw replay')
        lp+=z['logp'];code+=c
    require(t['code']==code and abs(lp-t['logp'])<4e-5 and t['replay_delta']<=1e-5,'teacher replay')
    require(t['genes']==list(map(int,code)) if layout else t['policy']==policy(code),'proposal semantics')
    return code
