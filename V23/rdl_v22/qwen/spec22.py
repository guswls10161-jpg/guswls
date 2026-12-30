"""Precommitted proposal grammar, identifiers, and reproducibility settings."""
from pathlib import Path
import json,math,sys,random
HERE=Path(__file__).resolve().parent
LABROOT=HERE.parents[1]
PREV=LABROOT/'rdl_v21/qwen'
sys.path.insert(0,str(PREV))
from grammar21 import load,sha,prompt,compile_policy,allowed,SYMBOLS
INIT=PREV/'results/fold1/stage2'
K=8
D=12
DESIGN_TEMP=2.
GENES=['group dispersion','edge bias','clustering','anisotropy','cluster overlap','density']
def mathonly(code):
    return {k:v for k,v in compile_policy(code).items() if k not in ('branch','cap')}
def save(p,obj):
    assert p.resolve().is_relative_to(HERE)
    p.parent.mkdir(parents=True,exist_ok=True)
    raw=json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':'),default=lambda t:t.tolist()).encode()
    if p.exists():
        if p.read_bytes()!=raw:raise FileExistsError(p)
        return
    tmp=p.with_suffix('.part')
    tmp.write_bytes(raw)
    tmp.replace(p)
def stage_seed(stage,task,index):
    assert stage>=0 and task in ('layout','cut')
    return 220341+stage*10000+int(task=='layout')*5000+index*64
def design_prompt(context):
    return ('Propose a challenging yet physically routable four-layer redistribution layout for discriminating '
        'optimization methods. Use six ordinal controls in order: '+', '.join(GENES)+'. '
        'Each control ranges from 0 (low) to 5 (high). Vary the six control values to create diverse designs. '
        +context+' Return just the six digits.')
def protocol():
    return dict(backbone='Qwen/Qwen3-8B',init=INIT.relative_to(LABROOT).as_posix(),
         init_sha=sha(INIT/'adapter_model.safetensors'),freeze_reason='Use first numbered V21 adapter by convention before synthetic runs',
         public_overlap=True,cut_prompt=prompt(),design_prompt=design_prompt(''),fields=GENES,
         cut_temp=1.50,design_temp=DESIGN_TEMP,cut_count=K,design_count=D,
         grammar_sha=sha(PREV/'grammar21.py'),inference_sha=sha(PREV/'qmodel21.py'),spec_sha=sha(HERE/'spec22.py'),
         proposal_sha=sha(HERE/'propose22.py'),LR=5e-5,beta=.2,epochs=5,seed=stage_seed(0,'cut',0),
         DPO='Use original fold1 stage2 adapter as fixed reference. Restore V22 Adam state and replay earlier synthetic preferences after round 1.',
         no_online_llm=True)
