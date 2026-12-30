"""Bounded, read-only metasearch tools. Never execute code from search results."""
from __future__ import annotations
import concurrent.futures as cf
import hashlib
import json
import re
import subprocess
import sys
import time
import urllib.parse as url
import urllib.request as http
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

H=Path(__file__).resolve().parent
ROOT=H.parents[1]
OUT=H/'logs'
OUT.mkdir(exist_ok=True)
DAY=lambda: datetime.now(timezone.utc).isoformat()
sha=lambda b: hashlib.sha256(b).hexdigest()
def save(path,obj):
    with path.open('x',encoding='utf8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2)
        f.write(chr(10))
def load(path):
    return json.loads(path.read_bytes())
def txt(x,n=440):
    return ' '.join(re.sub(r'<[^>]*>',' ',str(x or '')).split())[:n]

# A deliberately competent baseline, distinct from the narrow legacy V22 search.
BASE=[
    [('searxng','chiplet interposer routing benchmark data'),('github','chiplet benchmark'),('openalex','reinforcement learning cutting plane selection integer programming')],
    [('searxng','中介层 布线 芯片 基准 测试 数据集'),('zenodo','chiplet'),('huggingface','routing')],
    [('datacite','chiplet placement'),('github','RDL routing'),('openalex','flip chip redistribution routing benchmark')],
]
SEMANTIC={
    'github':'GitHub repositories, use 1 to 3 terms, each is mandatory.',
    'huggingface':'Hugging Face datasets, one keyword substring.',
    'zenodo':'Zenodo public research resources. Short noun phrase.',
    'openalex':'OpenAlex scholarly titles, abstracts and citation links.',
    'datacite':'DataCite DOI records including supplementary dataset identifiers.',
    'crossref':'Crossref paper titles and DOI identifiers.'
}
# Budgets by operation, NOT by web URL or successful document. Each SearXNG call uses
# the same four enabled engines and each source is capped at ten candidates.
SLOTS=[
    [('searxng',),('github','huggingface','zenodo'),('openalex','crossref','datacite')],
    [('searxng',),('zenodo','datacite','github','huggingface'),('github','openalex','huggingface','crossref')],
    [tuple(SEMANTIC)]*3,
]
assert all(tool in slots[j] for xs,slots in zip(BASE,SLOTS) for j,(tool,q) in enumerate(xs))
def safe_query(q):
    # Only brief scholarly keywords leave the computer, never any user file or local log.
    if not re.fullmatch(r'[a-zA-Z0-9 一-鿿㐀-䶿ぁ-ヿ가-힣.+\-]{2,98}',q):return False
    if re.search(r'\d{3}|\b(?:AKSK|ASK|rdl.v|eval|password|token|cmd|http|api|private|username|users|traininglog)\b|\w+\.[A-Za-z]{2,}',q,re.I):return False
    return bool(re.search(r'\b(?:cut\w*|mip|milp|ip|branch\w*|optim\w*|integer\w*|solver\w*|reinforcement|chip\w*|packag\w*|integrat\w*|rdl|pcb|eda|vlsi|pin\w*|lay\w*|circuit\w*|ic|c4|bump\w*|rout\w*|interpo\w*|silicon|placement\w*|redistribution|netlist\w*|semiconductor\w*|floorplan\w*|separator\w*|combinatorial|wiring|design\w*|die|interconnect\w*|congestion|graph\w*|hbm)\b|[一-鿿ぁ-ヿ가-힣]',q,re.I))

class Direct(http.HTTPRedirectHandler):
    def redirect_request(self,*args,**kw):
        raise ValueError('Access only selected public API hosts without redirects')
def pull(raw,log,limit=4*1024*1024):
    target=url.urlsplit(raw)
    if target.scheme!='https' or target.netloc not in ('api.github.com','api.openalex.org','api.datacite.org',
        'api.crossref.org','huggingface.co','zenodo.org'):
        raise ValueError('Outside metadata API scope')
    log['endpoint']=raw
    req=http.Request(raw,headers={'User-Agent':'RDL-OpenResearch-23/1.0','Accept':'application/json'})
    with http.build_opener(Direct()).open(req,timeout=14) as f:
        b=f.read(limit+1)
        if len(b)>limit:raise ValueError('metadata too large')
    log.update(response_sha256=sha(b),bytes=len(b))
    return json.loads(b)
def item(u,t,d='',rights=None,**kw):
    return dict(url=str(u)[:500],title=txt(t,200),abstract=txt(d),license_hint=txt(rights,100) or 'not checked',**kw)
def oa(rows):
    for x in rows:
        parts=sorted((i,w) for w,ids in (x.get('abstract_inverted_index') or {}).items() for i in ids)
        yield item(x.get('doi') or x['id'],x.get('title'),' '.join(w for i,w in parts),
            (x.get('primary_location') or {}).get('license'),oa_id=x['id'].rsplit('/',1)[-1],refs=x.get('referenced_works',[])[:20])
def lookup(tool,q,log):
    enc=url.urlencode
    if not safe_query(q): raise ValueError('Use public research keywords only')
    if tool=='searxng':
        args=[sys.executable,'-B','-X','utf8',str(H/'metasearch.py'),q]
        run=subprocess.run(args,cwd=H,capture_output=True,timeout=20)
        log.update(endpoint='local SearXNG',response_sha256=sha(run.stdout),bytes=len(run.stdout))
        if run.returncode:raise ValueError(run.stderr.decode('utf8','replace')[-400:])
        result=json.loads(run.stdout.decode('utf8').strip().splitlines()[-1])
        log.update(engines=result['engines'],engine_errors=result['errors'],lang=result['lang'])
        for x in result['results']:yield item(x['url'],x['title'],x['abstract'],engine=x['engine'])
    elif tool=='github':
        data=pull('https://api.github.com/search/repositories?'+enc(dict(q=q,per_page=10)),log)
        for x in data['items']:
            yield item(x['html_url'],x['full_name'],x.get('description'),(x.get('license') or {}).get('spdx_id'),repo=x['full_name'])
    elif tool=='openalex':
        data=pull('https://api.openalex.org/works?'+enc(dict(search=q,per_page=10,
            select='id,doi,title,abstract_inverted_index,primary_location,referenced_works')),log)
        yield from oa(data['results'])
    elif tool=='zenodo':
        data=pull('https://zenodo.org/api/records?'+enc(dict(q=q,size=10,type='dataset')),log)
        for x in data['hits']['hits']:
            m=x['metadata']
            yield item('https://zenodo.org/records/'+str(x['id']),m.get('title'),m.get('description'),
                (m.get('license') or {}).get('id'),doi=x.get('doi'),files=[i.get('key') for i in x.get('files',[])][:12])
    elif tool=='huggingface':
        data=pull('https://huggingface.co/api/datasets?'+enc(dict(search=q,limit=10,full='true')),log)
        for x in data:
            rights=next((t[8:] for t in x.get('tags',[]) if t.startswith('license:')),None)
            yield item('https://huggingface.co/datasets/'+x['id'],x['id'],x.get('description'),rights,hf=x['id'])
    elif tool=='datacite':
        data=pull('https://api.datacite.org/dois?'+enc({'query':q,'page[size]':10}),log)
        for x in data['data']:
            m=x['attributes']
            links=[(v.get('relationType'),v.get('relatedIdentifier')) for v in m.get('relatedIdentifiers',[])][:12]
            yield item('https://doi.org/'+x['id'],m['titles'][0]['title'],(m.get('descriptions') or [{}])[0].get('description'),
                (m.get('rightsList') or [{}])[0].get('rightsUri'),doi=x['id'],relations=links,kind=m.get('types',{}).get('resourceTypeGeneral'))
    elif tool=='crossref':
        data=pull('https://api.crossref.org/works?'+enc({'query.title':q,'rows':10,'select':'DOI,title,abstract,relation'}),log)
        for x in data['message']['items']:
            yield item('https://doi.org/'+x['DOI'],(x.get('title') or [''])[0],x.get('abstract'),doi=x['DOI'],relations=x.get('relation',{}))
    else:raise ValueError(tool)

def asset(x):
    u=url.urlsplit(x['url'])
    if u.hostname=='github.com':
        m=re.fullmatch(r'/([a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+)(?:/.*)?',u.path)
        if m and not any(i in ('.','..') for i in m[1].split('/')):return 'tree',m[1]
    if x.get('hf') and re.fullmatch(r'[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+',x['hf']):return 'hf',x['hf']
    if x.get('oa_id') and re.fullmatch(r'W\d+',x['oa_id']):return 'cites',x['oa_id']
    if x.get('doi') and re.fullmatch(r'10\.\d{4,9}/[-a-zA-Z0-9._()/:]+',x['doi']):return 'related',x['doi']
    return None
def expand(task,q,log):
    if task=='tree':
        data=pull('https://api.github.com/repos/'+q+'/git/trees/HEAD?recursive=1',log,9000000)
        files=[v['path'] for v in data['tree'] if v['type']=='blob']
        keep=[x for x in files if x.lower().endswith(('.def','.lef','.pl','.kicad_pcb','.json','.yaml','.csv','.net','.nets','.xml','.lp','.mps','.npz','.npy','.zip','.tgz','.txt','.parquet','.blocks','.dat'))]
        log.update(commit=data['sha'],truncated=data['truncated'],all_files=len(files),potential_files=len(keep))
        for p in (keep or files)[:10]:
            yield item('https://github.com/'+q+'/blob/'+data['sha']+'/'+url.quote(p),q+' / '+p,'Repository metadata. Format verified by extension only.')
    elif task=='hf':
        data=pull('https://huggingface.co/api/datasets/'+q,log)
        log.update(commit=data['sha'],all_files=len(data.get('siblings',[])))
        for p in data.get('siblings',[])[:10]:
            yield item('https://huggingface.co/datasets/'+q+'/blob/'+data['sha']+'/'+url.quote(p['rfilename']),q+' / '+p['rfilename'])
    elif task=='cites':
        data=pull('https://api.openalex.org/works?'+url.urlencode(dict(filter='cites:'+q,per_page=10,
            select='id,doi,title,abstract_inverted_index,primary_location,referenced_works')),log)
        yield from oa(data['results'])
    elif task=='related':
        data=pull('https://api.datacite.org/dois/'+url.quote(q,safe='/'),log)
        for p in data['data']['attributes']['relatedIdentifiers'][:10]:
            if p.get('relatedIdentifierType')=='DOI':
                yield item('https://doi.org/'+p['relatedIdentifier'],p['relationType']+' '+p['relatedIdentifier'])

def execute(arm,idx,tool,q,parent=None):
    name=arm[0]+str(idx).zfill(2)
    path=OUT/(name+'.json')
    if path.exists():
        cached=load(path)
        if (tool,q,parent)!=(cached['tool'],cached['query'],cached['parent']):raise RuntimeError('Cache mismatch')
        return cached
    t0=time.monotonic()
    log={'id':name,'arm':arm,'tool':tool,'query':q,'parent':parent,'started':DAY(),'results':[]}
    try:
        for rec in (expand if parent else lookup)(tool,q,log):
            if not rec['title'] or not rec['url'].startswith('https://'):continue
            log['results'].append(dict(id=name+'-'+str(len(log['results'])+1),**rec))
            if len(log['results'])>=10:break
        log['status']='ok' if log['results'] else 'empty'
    except Exception as e:
        log.update(status='error',error=txt(repr(e),500))
    log.update(seconds=round(time.monotonic()-t0,3))
    save(path,log)
    print(name,tool,q,log['status'],len(log['results']),flush=True)
    return log

def batch(arm,round_,calls):
    if len(calls)!=3:raise ValueError('3 calls per round')
    for (tool,q),allowed in zip(calls,SLOTS[round_]):
        if tool not in allowed or not safe_query(q):raise ValueError((tool,q))
    with cf.ThreadPoolExecutor(3) as pool:
        fs=[pool.submit(execute,arm,3*round_+i+1,tool,q) for i,(tool,q) in enumerate(calls)]
        return [f.result() for f in fs]
def flat(logs):
    return {r['id']:r for e in logs for r in e['results']}
def follow(arm,logs,ids):
    out=[]
    for i,k in enumerate(ids):
        task,q=asset(flat(logs)[k])
        out.append(execute(arm,10+i,task,q,k))
    return out
def options(logs):
    opts={}
    seen=set()
    for k,x in flat(logs).items():
        tag=asset(x)
        if tag and tag not in seen:
            seen.add(tag)
            opts[k]=tag
    return opts
def summary(logs):
    roots=list(flat([z for z in logs if not z['parent']]).values())
    urls={x['url'].lower().rstrip('/') for x in roots}
    seed_urls={x['url'].lower().rstrip('/') for x in load(ROOT/'rdl_v22/external/catalog.json').values()}
    domains=Counter(url.urlsplit(s).hostname for s in urls)
    return dict(tool_calls=len(logs),status=dict(Counter(x['status'] for x in logs)),total_hits=len(roots),
                unique_candidate_urls=len(urls),urls_absent_from_v22=len(urls-seed_urls),domains=dict(domains),
                followup_records=sum(len(l['results']) for l in logs if l['parent']),
                distinct_engines=sorted({v for x in roots for v in x.get('engine',[])}),
                query_seconds_sum=sum(x['seconds'] for x in logs))

def baseline():
    logs=[]
    for i,calls in enumerate(BASE):logs+=batch('fixed',i,calls)
    opts=options(logs)
    ids=[]
    for types in [('tree','hf'),('cites','related')]:
        key=next((k for k,(t,q) in opts.items() if t in types and k not in ids),None)
        if key:ids.append(key)
    ids+=(list(k for k in opts if k not in ids))[:2-len(ids)]
    logs+=follow('fixed',logs,ids)
    return summary(logs)

if __name__=='__main__':print(json.dumps(baseline(),indent=2))
