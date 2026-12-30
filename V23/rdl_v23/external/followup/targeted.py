"""Paired supplemental search dedicated to original routed PCB projects.
The first corrective round surfaced many software fixtures, so constrain both data arms
to hardware queries, rejecting software-only repositories by their metadata.
"""
import sys, json,re, time, urllib.request as http
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from plan import (H, E, ORIG, TRACES, ALLOWED, GemmaCPU, digest, obj, packed, string,
                  valid, search, DAY, save, load, cf)
from inventory import fetch_tree, acquire
CTRL=['KiCad breakout','KiCad keyboard']
PROMPT=(
    'Improve discovery of reusable geometric samples for an electronic routing experiment. '
    'Your previous searches for interposer layout geometry and KiCad server boards yielded zero IC matches and many irrelevant software projects. '
    'Now return two complementary new queries that should find original, already routed physical hardware boards with many vias or tracks. '
    'For each, use KiCad plus exactly one common, specific electronic product keyword. '
    'Choose two different kinds of actual hardware, not a server, a package, software, protocols, projects by name or vendor names. '
    'Avoid general words like PCB, hardware or board. Only letters or digits. English only. No operators, punctuation or filters. '
    'Examples will not be supplied. Return JSON only.'
)
def ask(model):
    for i in range(3):
        p=TRACES/f'hardware{i}.json'
        body=dict(model='gemma4-12b-cpu',messages=[dict(role='user',content=PROMPT)],
            response_format=dict(type='json_schema',json_schema=dict(name='hardware',strict=True,
                schema=obj(first=string,second=string))),temperature=.35,seed=237101+i,max_tokens=70)
        if not p.exists():
            req=http.Request(model.url+'/v1/chat/completions',data=packed(body).encode(),headers={'Content-Type':'application/json'})
            t0=time.monotonic()
            with model.http.open(req,timeout=360) as r:a=json.load(r)
            save(p,dict(request=body,response=a,seconds=time.monotonic()-t0,at=DAY()))
        trace=load(p)
        assert trace['request']==body
        x=json.loads(trace['response']['choices'][0]['message']['content'])
        qs=[x[k].strip() for k in ('first','second')]
        if len(set(v.lower() for v in qs))==2 and all(re.fullmatch(r'KiCad [A-Za-z0-9]+',z,re.I) and valid(z) for z in qs):
            return qs
    raise ValueError('no usable hardware keywords')
def ranking(records,excluded):
    keep=[]
    for query in records:
        rows=[]
        for rank,x in enumerate(query['repos'],1):
            low=x['name'].lower()
            if x['fork'] or low in excluded or x['license'] not in ALLOWED or not 50<=x['kb']<=100000:continue
            s=(x['name']+' '+x['description']).lower()
            if re.search(r'mcp|software|tools?|plugin|tutorial|example|cheatsheet|library|libraries|generator|parser|viewer|template|utilities|collection of|footprint|kicad[-_ ]lib|symbol',s):continue
            score=0
            if re.search(r'pcb|routing|routed',s):score+=2
            if re.search(r'custom|my own|open.?source|my first|i designed|designed by|daughterboard|designed in',s):score+=2
            if re.search(r'keyboard|controller|hardware|board|converter|module|sensor|mechanical|monitor|tester',s):score+=1
            if 'firmware' in s:score-=1
            rows.append(dict(**x,rank=rank,source=query['id'],query=query['query'],score=score))
        keep.append(sorted(rows,key=lambda r:(-r['score'],r['rank'])))
    ordered={}
    for i in range(30):
        for by in keep:
            if i<len(by):ordered.setdefault(by[i]['name'].lower(),by[i])
    return list(ordered.values())[:4]
def main():
    assert digest(E/'decision.json')==ORIG
    lock=load(H/'protocol.json')
    extra=H/'targeted_protocol.json'
    params=dict(trigger='Initial corrective arm collected many software fixtures, no IC pin benchmark usable; fixed query fourth hit HTTP rate limit.',
                fixed=CTRL,prompt=PROMPT,max_trees_per_arm=4,queries_per_arm=2)
    if not extra.exists():save(extra,params)
    assert load(extra)==params
    with GemmaCPU() as model:dynamic=ask(model)
    excluded=set(lock['excluded_repos'])|{v['name'].lower() for rows in load(H/'shortlist.json').values() for v in rows}
    selected={}
    for arm,qs in [('fixed',CTRL),('gemma',dynamic)]:
        records=[search(arm,5+i,q) for i,q in enumerate(qs)]
        selected[arm]=ranking(records,excluded)
    if not (H/'targeted.json').exists():save(H/'targeted.json',selected)
    assert load(H/'targeted.json')==selected
    repos=list(dict.fromkeys(r['name'] for rows in selected.values() for r in rows))
    with cf.ThreadPoolExecutor(2) as pool:
        rows=list(pool.map(lambda r:fetch_tree(r,lock),repos))
        list(pool.map(acquire,[(r['repository'],lock) for r in rows if r['licenses'] and r['datasets']]))
    assert digest(E/'decision.json')==ORIG
if __name__=='__main__':main()
