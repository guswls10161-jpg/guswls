"""Portable deterministic checks and numerical DPO definitions, no GPU imports."""
from pathlib import Path
import re,sys,collections
sys.path.insert(0,str(Path(__file__).resolve().parent))
from spec22 import *

TRAIN_IDS=r'e[0-2][0-9]{3}'
STRONG=math.log(1.20)
MAX_WEIGHT=math.log(4.)
BETA=protocol()['beta']

def training_protocol():
    return dict(sha=sha(HERE/'protocol.json'),labels_sha=sha(HERE/'labels22.py'),train_sha=sha(HERE/'train22.py'),
        allowed_board_ids=TRAIN_IDS,board_mass_floor=STRONG,max_pair_weight=MAX_WEIGHT,
        weights='clipped log(slow_s/fast_s) per pair divided by max(sum over board, log(1.2)), then normalized globally',
        optimizer=dict(name='AdamW',betas=[.9,.95],weight_decay=0.,clip=1.),
        schedule='One full batch per epoch. Accumulate exact chain rule by program. Keep fixed reference and replay.',
        control='V21 stage2 fold1, same prompts, temperatures and seed schedules. Compare first draws before deduplication.',
        design='Prompt adds up to three distinct high-contrast training layouts and the largest observed timing ratio. No direct DPO on layout tokens.')

def data(stage):
    board_sums=collections.Counter()
    pairs=[]
    files={}
    for n in range(1,stage+1):
        file=HERE/f'feedback{n}.json'
        batch=load(file)
        assert isinstance(batch,list) and batch, file
        files[file.name]=sha(file)
        for t in batch:
            board=t['board']
            if not re.fullmatch(TRAIN_IDS,board):raise ValueError(('not synthetic training',board))
            a,b=t['chosen'],t['rejected']
            if a==b:raise ValueError(('duplicate choices',a,b))
            for code in (a,b):mathonly(code)
            slow,fast=t['slow_s'],t['fast_s']
            assert math.isfinite(slow) and math.isfinite(fast) and 0<fast<slow
            genes=t.get('genes')
            if genes is not None:
                assert isinstance(genes,list) and len(genes)==6 and all(type(k)==int and k in range(6) for k in genes)
            strength=min(math.log(slow/fast),MAX_WEIGHT)
            assert strength>0
            board_sums[board]+=strength
            pairs.append(dict(stage=n,board=board,chosen=a,rejected=b,fast_s=fast,slow_s=slow,
                              strength=strength,genes=genes))
    for p in pairs:p['weight']=p['strength']/max(board_sums[p['board']],STRONG)
    return pairs,files

def context(pairs):
    ranked=sorted(pairs,key=lambda x:-x['slow_s']/x['fast_s'])
    top=ranked[0]
    designs=list(dict.fromkeys(''.join(map(str,p['genes'])) for p in ranked if p['genes'] is not None))[:3]
    msg=f"On training problems the largest slow to fast timing ratio was {top['slow_s']/top['fast_s']:.3f}."
    if designs:
        msg+=' Layouts with observed timing contrasts included '+', '.join(designs)+'. Use different combinations.'
    return msg

def programs(pairs):
    return sorted({p[k] for p in pairs for k in ('chosen','rejected')})

def metrics(pairs,ref,current):
    mass=sum(p['weight'] for p in pairs)
    margins=[]
    raw=0
    loss=0.
    for p in pairs:
        a,b=p['chosen'],p['rejected']
        d=(current[a]-current[b])-(ref[a]-ref[b])
        margins.append(d)
        raw+=int(current[a]>current[b])
        x=-BETA*d
        loss+=(max(0,x)+math.log1p(math.exp(-abs(x))))*p['weight']/mass
    return dict(loss=loss,raw_preferred=raw,relative_positive=sum(x>0 for x in margins),
                pairs=len(pairs),boards=sorted(set(p['board'] for p in pairs)),margins=margins)

def model_dir(stage):
    return HERE/'adapters'/f'stage{stage}'

def first_draw(r):
    return (r['duplicates']+[r])[0]

def counterfactual(stage):
    frozen=load(HERE/'evidence'/f'frozen{stage}.json')
    updated=load(HERE/'evidence'/f'cut{stage}.json')
    assert all(updated[k]==frozen[k] for k in ('stage','task','prompt','prompt_ids','vocab','width'))
    rows=[]
    for a,b in zip(frozen['samples'],updated['samples'],strict=True):
        x,y=first_draw(a),first_draw(b)
        assert x['seed']==y['seed']
        rows.append(dict(seed=x['seed'],frozen=x['code'],adapted=y['code'],changed=x['code']!=y['code'],
            cut_changed=mathonly(x['code'])['cut']!=mathonly(y['code'])['cut'],
            control_changed=x['code'][7:]!=y['code'][7:]))
    return dict(n=len(rows),changed=sum(t['changed'] for t in rows),cut_changed=sum(t['cut_changed'] for t in rows),
                control_changed=sum(t['control_changed'] for t in rows),first_draws=rows)
