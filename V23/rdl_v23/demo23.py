from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from contest23 import *
from datetime import datetime
import argparse
def run_board(b):
    import lite
    from arcs import score17
    from hem23 import activate
    start=time.perf_counter()
    lock=get(H/'models/locked23.json')
    for rel,digest in lock['sha256'].items():
        if rel in ['rdl_v23/hem/model.json','rdl_v23/hem/hem23.py','rdl_v23/engine/run.py',
                   'rdl_v23/qwen/rank.json','rdl_v23/qwen/gen2.json','rdl_v23/contest23.py']:
            assert sha(H.parent/rel)==digest
    sel=lock['stages']['retrieval2']['selected']
    generated={v['code'] for v in get(H/'qwen/gen2.json')}
    top=next(r for r in get(H/'qwen/rank.json')['gen2'] if r['code'] in generated)
    assert top==sel and program(sel['code'])==sel['policy']
    g=H/'demo'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')/'full'/b
    g.mkdir(parents=True)
    raw=run.raw_inputs(b)
    lite.startup()
    import route17
    lite.HOME=lite.files.HOME=H
    route17.MAX_ATTEMPTS=1500
    before=time.perf_counter()
    pre=run.prefix.work(g)
    assert pre['status']=='Optimal'
    lite.play(g,seed=151,arm='full')
    assert get(g/'physical.json')['strict']
    hit=time.perf_counter()-before
    save(g/'policy.json',sel['policy'])
    with activate('full') as trace:
        proof=run.train_one(g)
    assert proof['full'] and proof['guided']==0
    second=run.certificate.audit_cert(g,write=False)
    assert second['full'] and not second['unresolved'] and second['raw_lb']>=second['threshold']
    geo=score17.audit(H.parent/'data/ASK_competition'/b.split('_')[0]/('instance_'+b),g/'route.json')
    assert geo['objective']==proof['objective']==second['witness']['objective'] and raw==run.raw_inputs(b)
    out=dict(code=sel['code'],board=b,raw=raw,route=geo['sha256'],score=geo['score'],objective=geo['objective'],
             hit_wall_s=hit,proof_s=proof['proof_s'],children=proof['children'],proof_lp=proof['proof_lp'],
             trace=dict(trace),all_wall_s=time.perf_counter()-start,gap=0)
    save(g/'demo.json',out)
    print(out);print(g);return g
if __name__=='__main__':
    cli=argparse.ArgumentParser(description='Recompute one original public board without reusing saved routes or proof files.')
    cli.add_argument('board',choices=run.BOARDS,default='small_1',nargs='?')
    choice=cli.parse_args().board
    init23(None)
    run_board(choice)
