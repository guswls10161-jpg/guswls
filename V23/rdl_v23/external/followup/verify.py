"""Offline provenance and decision replay. Does not load either language model."""
from __future__ import annotations
import sys, collections, argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from plan import (H,E,ORIG,TRACES,load,save,digest,lock,FIXED,GemmaCPU)
from targeted import CTRL,ask,ranking,PROMPT
from inventory import choose,TREES,slug
from export import package,checked

def block(event,args):
    if event in ('socket.connect','subprocess.Popen','urllib.Request'):raise PermissionError(event)

def counter(arm,start,end,screen):
    records=[load(TRACES/f'{arm[0]}{i}.json') for i in range(start,end+1)]
    rows=[r for r in screen if r['arm']==arm and start<=int(Path(r['search']).stem[1:])<=end]
    repos=[v for x in records for v in x['repos']]
    retained=[x for x in load(H/'profiles.json')['profiles'] if x['arm']==arm and start<=int(Path(x['search']).stem[1:])<=end]
    return dict(query_attempts=len(records),query_errors=sum('error' in x for x in records),
        empty_searches=sum(not x['repos'] and 'error' not in x for x in records),
        listed_hits=len(repos),distinct_repos=len(set(x['name'].lower() for x in repos)),
        inspected_trees=len({r['repo'] for r in rows}),inspected_files=sum('path' in r for r in rows),
        parser_accepts=sum('method' in r for r in rows),profiles=len(retained),
        geometry_points=sum(len(r['points']) for r in retained),
        screening=dict(collections.Counter(r['reason'] for r in rows)))

def verify():
    sys.addaudithook(block)
    assert digest(E/'decision.json')==ORIG
    assert load(H/'protocol.json')==lock()
    assert load(H/'targeted_protocol.json')['prompt']==PROMPT
    model=GemmaCPU()
    old=[]
    for r in range(2):
        q=model.choose(r,old)
        for j,w in enumerate(q,1):
            hit=load(TRACES/f'g{r*2+j}.json')
            assert hit['query']==w and hit['arm']=='gemma'
            old.append(hit)
    for j,q in enumerate(ask(model),5):
        hit=load(TRACES/f'g{j}.json')
        assert hit['query']==q and hit['arm']=='gemma'
    for j,q in enumerate([*FIXED[0],*FIXED[1],*CTRL],1):
        hit=load(TRACES/f'f{j}.json')
        assert hit['query']==q and hit['arm']=='fixed'
    shortlist=load(H/'shortlist.json')
    excluded=set(lock()['excluded_repos'])|{v['name'].lower() for rows in shortlist.values() for v in rows}
    for arm in ('gemma','fixed'):
        assert shortlist[arm]==choose(arm,lock())
        res=[load(TRACES/f'{arm[0]}{i}.json') for i in [5,6]]
        assert load(H/'targeted.json')[arm]==ranking(res,excluded)
    checked_files=0
    for file in sorted(TREES.glob('*_retrieval_v2.json')):
        doc=load(file)
        assert file.name.startswith(slug(doc['repository']))
        for group in ('licenses','datasets','notes'):
            for item in doc[group]:
                checked(item)
                checked_files+=1
    summary,screen=package()
    assert summary==load(H/'profiles.json') and screen==load(H/'screen.json')
    origins=set()
    for r in summary['profiles']:
        assert r['split']=='transfer_only'
        assert 20<=len(r['points'])<=1000 and len(set(map(tuple,r['points'])))==len(r['points'])
        assert all(0<=x<=1 and 0<=y<=1 for x,y in r['points'])
        assert r['repo'].split('/')[0].lower() not in origins
        origins.add(r['repo'].split('/')[0].lower())
    generation=[load(p) for p in sorted([*TRACES.glob('query*.json'),*TRACES.glob('hardware*.json')])]
    return dict(status='PASS',parent_decision_sha256=ORIG,profiles_sha256=digest(H/'profiles.json'),
        checked_blobs=checked_files,model_calls=len(generation),accepted_query_pairs=3,
        inference_seconds=sum(r['seconds'] for r in generation),
        corrective={arm:counter(arm,1,4,screen) for arm in ('fixed','gemma')},
        hardware={arm:counter(arm,5,6,screen) for arm in ('fixed','gemma')},
        combined={arm:counter(arm,1,6,screen) for arm in ('fixed','gemma')})

def sealed():
    paths=[*H.glob('*.py'),*H.glob('*.md'),*[p for p in H.glob('*.json') if p.name!='audit.json'],
        *TRACES.glob('*.json'),*TRACES.glob('server*.log'),*TREES.glob('*.json')]
    return {p.relative_to(H).as_posix():digest(p) for p in sorted(paths)}
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seal',action='store_true')
    args=parser.parse_args()
    report=verify()
    if args.seal:save(H/'audit.json',dict(report=report,sha256=sealed()))
    elif (H/'audit.json').exists():assert load(H/'audit.json')==dict(report=report,sha256=sealed())
    print(report['status'],report['profiles_sha256'],report['combined'])
