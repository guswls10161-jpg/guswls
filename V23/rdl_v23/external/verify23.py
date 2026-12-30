"""Offline reconstruction, no model load, network calls or mutable previous version inputs."""
from __future__ import annotations
import sys, re, json, hashlib, urllib.parse, argparse
from collections import Counter
from pathlib import Path
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
from gemma23 import Local, assess, queries, followups, evidence, decision, digest, WEIGHTS, REV, NAME
from catalog23 import BASE,ROOT,OUT,flat,summary,asset,options,load,save,sha,safe_query

def offline(event,args):
    if event in ('subprocess.Popen','socket.connect','urllib.Request'):raise PermissionError('No calls during replay')

def topical(record):
    # Approximate lexical coverage, never counted as validated external training boards.
    words=(record['title']+' '+record.get('abstract','')).lower()
    eda=re.search(r'chiplet|interposer|silicon|redistribution layer|flip[ -]chip|rdl routing|micro[ -]?bump|c4 bump|electronic design automation|printed circuit|基板|芯片|布線|布线|中介层|集成电路|반도체|배선',words)
    solve=re.search(r'cutting plane|cut[ -]selection|select(ing)? cuts|cut separator|절단평면|割平面|割选择',words)
    if eda or solve:return 'eda' if eda else 'cuts'
    return 'other'

def gauge(logs):
    root_records=list(flat(logs[:9]).values())
    by_url={r['url'].lower().rstrip('/'):r for r in root_records}
    topical_urls={u:topical(r) for u,r in by_url.items()}
    domains={urllib.parse.urlsplit(u).hostname for u,kind in topical_urls.items() if kind!='other'}
    known={r['url'].lower().rstrip('/') for r in load(ROOT/'rdl_v22/external/catalog.json').values()}
    return dict(counts=dict(Counter(topical_urls.values())),domains=sorted(domains),
        topical_urls_not_in_v22=sum(v!='other' and u not in known for u,v in topical_urls.items()),
        note='Lexical screen on titles and snippets. Candidate URLs are not independent source designs or proven useful examples.')

def run(full=False):
    sys.addaudithook(offline)
    frozen=load(H/'summary.json')
    report=load(H/'decision.json')
    local=Local()
    # Do not enter the context manager; these API-like calls only validate cached requests.
    diag=assess(local)
    replay={}
    for arm in ('fixed','gemma'):
        logs=[]
        for i in range(3):
            calls=BASE[i] if arm=='fixed' else queries(local,i,logs,diag)
            for j,(tool,q) in enumerate(calls):
                file=OUT/f'{arm[0]}{3*i+j+1:02}.json'
                data=load(file)
                assert data['arm']==arm and data['id']==file.stem and not data['parent']
                assert tool==data['tool'] and q==data['query'] and safe_query(q)
                logs.append(data)
        if arm=='gemma':
            links=followups(local,logs)
        else:
            choices=options(logs)
            links=[]
            for lane in (('tree','hf'),('cites','related')):
                k=next((k for k,(t,_) in choices.items() if t in lane and k not in links),None)
                if k:links.append(k)
            links+=[k for k in choices if k not in links][:2-len(links)]
        assert len(links)==2
        for n,k in enumerate(links,10):
            file=OUT/f'{arm[0]}{n}.json'
            data=load(file)
            assert data['parent']==k and data['arm']==arm and data['id']==file.stem
            assert asset(flat(logs)[k])==(data['tool'],data['query'])
            logs.append(data)
        for rec in logs:
            if rec['status']!='error':assert re.fullmatch('[0-9a-f]{64}',rec['response_sha256'])
            assert len(rec['results'])<=10
            for j,r in enumerate(rec['results'],1):
                assert r['id']==rec['id']+'-'+str(j) and r['url'].startswith('https://')
        assert summary(logs)==frozen[arm]
        replay[arm]=gauge(logs)
    selected=evidence(local,logs)
    pred=decision(local,selected,diag)
    pred['generated_at']=report['generated_at']
    assert pred==report
    live=flat(logs)[report['source']]
    assert live['url']==report['source_url'] and live['title']==report['source_title']
    assert len(report['context'])<=600 and 'Evidence:' in report['context']
    calls=[]
    for file in sorted(OUT.glob('agent_*.json')):
        r=load(file)
        assert (r['model'],r['revision'],r['sha256'])==(NAME,REV,WEIGHTS)
        choice=r['response']['choices'][0]
        if r['validated']:assert json.loads(choice['message']['content'])==r['parsed']
        calls.append(dict(key=file.stem,accepted=r['validated'],seconds=r['seconds'],usage=r['response']['usage']))
    assert sum(c['accepted'] for c in calls)==7
    if full:assert digest(H/'gemma.gguf')==WEIGHTS
    return dict(status='PASS',locked_model=WEIGHTS,model_rehashed=full,live_source=live['id'],
        agent_calls=calls,lexical_screen=replay)

def manifest():
    sources=[*OUT.glob('*.json'),*OUT.glob('server_*.log'),*H.glob('*.py'),*(H/n for n in (
        'decision.json','summary.json','sx.yml','runtime-lock.json','sx_install.json','README.md'))]
    return {p.relative_to(H).as_posix():digest(p) for p in sorted(sources) if p.is_file()}
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seal',action='store_true')
    parser.add_argument('--deep',action='store_true')
    args=parser.parse_args()
    report=run(args.deep)
    if args.seal:
        save(H/'audit.json',dict(report=report,hashes=manifest()))
    elif (H/'audit.json').exists():
        saved=load(H/'audit.json')
        assert saved['hashes']==manifest()
        saved['report']['model_rehashed']=args.deep
        assert saved['report']==report
    print(json.dumps(report,ensure_ascii=False,indent=2))
