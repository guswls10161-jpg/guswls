"""Append a documented ID-only amendment after zero reliable pairs in the first 48 control layouts.

Run this entry point for updates 1 and 2, rank, held, and their audits in both arms.
All prior prompts, stage-0 checkpoints, temperatures, grammar and optimizer remain unchanged.
"""
import sys,re
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import protocol23 as P
from protocol23 import HOME,V,load,save,sha,require

EXTRA=HOME/'amendment.json'
INITIAL_LABELS=P.labels
INITIAL_PATTERN=P.train_pattern


def expanded(n):
    require(n in (1,2),'stage split')
    # t0200-219 + t1200-219 retrieval, t0250-269 + t1250-269 blind.
    extension='t'+str(n-1)+'2'+('[56]' if P.NOGEMMA else '[01]')+'[0-9]'
    return '(?:'+INITIAL_PATTERN(n)+'|'+extension+')'


def verify_amendment(commit=False):
    cfg=P.locked()
    require([INITIAL_PATTERN(k) for k in (1,2)]==cfg['train_ids'],'protocol scope')
    original=load(HOME/'audit0.json')
    require(original['valid'] and original['adapter']==P.START_SHA,'stage0 checkpoint')
    report=dict(reason='0 eligible full-proof pairs in the initial 48 direct control layouts. '
        'Add 20 hard training-only augmentations per condition and update. '
        'This is a disclosed adaptive training extension, not a change to the test set.',
        nogemma=P.NOGEMMA,stage0=sha(HOME/'audit0.json'),protocol=sha(HOME/'protocol.json'),
        original_ids=cfg['train_ids'],amended_ids=[expanded(n) for n in (1,2)],
        source=sha(Path(__file__)),runner=sha(P.MASTER/'run23.py'),
        labels=sha(P.MASTER/'protocol23.py'),freeze='original prompts, seed, 80/20 mass and thresholds')
    if commit:save(EXTRA,report)
    if EXTRA.exists():require(report==load(EXTRA),'changed amendment')
    return report


def expanded_labels(n):
    # Never change the protocol function / persisted manifest. Broaden the validator
    # only during the original label reader. These CLI entry points are single-threaded.
    require(P.train_pattern is INITIAL_PATTERN,'nested validation')
    P.train_pattern=expanded
    try:
        pairs,files,keys=INITIAL_LABELS(n)
    finally:
        P.train_pattern=INITIAL_PATTERN
    require(EXTRA.exists(),'amendment missing')
    files[EXTRA.relative_to(V).as_posix()]=sha(EXTRA)
    for key in keys:
        require(re.fullmatch(expanded(n),key),'training split')
    return pairs,files,keys


def install(commit=False):
    verify_amendment(commit)
    P.labels=expanded_labels


def main():
    require(__debug__,'assertions required')
    require(len(sys.argv)>1,'mode: amend | 1 | 2 | rank | held')
    mode=sys.argv[1]
    require(mode in ('amend','1','2','rank','held'),'invalid extension mode')
    install(commit='--audit' not in sys.argv)
    if mode=='amend':
        print(load(EXTRA))
    elif '--audit' in sys.argv:
        from audit23 import audit_stage,audit_rank,audit_held
        require(EXTRA.exists(),'no amendment')
        upto=int(mode) if mode in ('1','2') else 2
        for n in range(upto+1):print(audit_stage(n))
        if (HOME/'rank.json').is_file():print('rank',audit_rank())
        if (HOME/'held.json').is_file():print('held',audit_held()['summary'])
    elif '--recover' in sys.argv:
        sys.argv.remove('--recover')
        from recover23 import recover
        recover()
    else:
        from run23 import main as run_stage
        run_stage()


if __name__=='__main__': main()
